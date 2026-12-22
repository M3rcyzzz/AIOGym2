"""GPU-batched multi-category training arena for AIO M.4 / M.4.2 direct RL.

All physics, costs, and observation assembly run in pure PyTorch (FP32) with zero
CPU-GPU synchronizations inside `step()` and exact exogenous cloning via `fork(groups)`
at the intervention boundary.

Seed bands are strictly partitioned to prevent leakage across train / dev / eval:
    - Train : [M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX] = [10_000_000, 799_999_999]
    - Dev   : M4_DEV_SEED_BASE                       = 850_000_000+
    - Eval  : M4_EVAL_SEED_BASE                      = 950_000_000+

Structural, scale, and mechanistic OOD split (hard-enforced in `sample_ticket`):
    - Training compositional networks (`thermal`, `header`, `hx_recycle`,
      `parallel_utility`, `quality_inv`) ONLY sample `z in (2, 3, 4, 5)` and
      `topology in ('line', 'ring', 'star', 'islands')`.
    - `topology == 'tree'` and `z >= 6` are strictly held out for OOD evaluation.
    - `HflashMechArena` (`hflash_mech`, alias `HflashPretrainArena`) draws from ALL 34
      Hflash `split="train", heldout=False, include_contrib=False` mechanistic ODE/DAE plants
      (15 `core_suite` + 3 `modern_suite` + 16 `pretrain_suite`), strictly disjoint from all
      20 frozen Hflash evaluation families (14 `mech-heldout` + 6 `mech-industrial`) and aliases.
    - Held-out evaluation physics (`IndependentTanks`, `PairRig`) are never sampled.
"""
from __future__ import annotations

import math
import random
from typing import Any, Optional

import torch

from aio.m4.hflash_arena import (
    ABLATE_HOLDOUT_LINEAR_FAMILIES,
    COMPOSITIONAL_MECH_FAMILIES,
    COMPOSITIONAL_TRAIN_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_Z,
    FROZEN_EVAL_PLANTS,
    HFLASH_LINEAR_FAMILIES,
    HFLASH_MECH_DEV_IN_DIST_PLANTS,
    HFLASH_PRETRAIN_DIMS,
    HFLASH_PRETRAIN_ONLY_PLANTS,
    HFLASH_PRETRAIN_PLANTS,
    HFLASH_TRAIN_MECH_PLANTS,
    HflashCompositionalArena,
    HflashLinearArena,
    HflashPretrainArena,
    _assert_not_frozen_mech_token,
    compositional_mech_dims,
)
from hflash.plants.compositional.networks import (
    ALL_NET_TOPOLOGIES,
    COMPOSITIONAL_CLASSES,
    COMPOSITIONAL_FAMILIES,
    F_PRIOR,
    F_REC,
    F_SPEC,
    NET_MODES,
    OOD_NET_TOPOLOGIES,
    TRAIN_NET_TOPOLOGIES,
    TRAIN_NET_Z,
    HeaderBufferNetwork,
    HeatExchangerRecycleNet,
    ParallelUtilityNetwork,
    QualityInventoryNet,
    ThermalNetwork,
)
from hflash.plants.physical_field import (
    PHYSICAL_REGIMES,
    PRIORS,
    PhysicalField,
)

# ---------------------------------------------------------------------------
# Strict seed-band isolation constants
# ---------------------------------------------------------------------------
M4_TRAIN_SEED_MIN: int = 10_000_000
M4_TRAIN_SEED_MAX: int = 799_999_999
M4_DEV_SEED_BASE: int = 850_000_000
M4_EVAL_SEED_BASE: int = 950_000_000

# ---------------------------------------------------------------------------
# Legacy Field shapes, regimes & histories (100% backward compatible with v4_balanced)
# ---------------------------------------------------------------------------
SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
    (4, 3),
    (8, 5),
    (12, 5),
    (24, 10),
    (48, 20),
)
WEIGHTS: tuple[float, ...] = (0.12, 0.06, 0.06, 0.15, 0.15, 0.11, 0.13, 0.12, 0.10)

REGIMES: tuple[str, ...] = (
    "ordinary",
    "slow",
    "long_deadtime",
    "inverse",
    "inventory",
    "correlated",
    "cascade",
    "coupled",
    "nonlinear",
    "outage",
    "quiet",
    "boundary_quiet",
    "zone",
    "shift",
    "zoh_quant",
    "stiction",
)
HISTORIES: tuple[str, ...] = ("random", "quiet", "pi", "joint", "confounded_pi")

_HFLASH_PRETRAIN_SET: frozenset[str] = frozenset(HFLASH_PRETRAIN_PLANTS)

__all__ = [
    "F_REC",
    "F_SPEC",
    "F_PRIOR",
    "M4_TRAIN_SEED_MIN",
    "M4_TRAIN_SEED_MAX",
    "M4_DEV_SEED_BASE",
    "M4_EVAL_SEED_BASE",
    "SHAPES",
    "WEIGHTS",
    "REGIMES",
    "PHYSICAL_REGIMES",
    "HISTORIES",
    "PRIORS",
    "TRAIN_NET_Z",
    "TRAIN_NET_TOPOLOGIES",
    "OOD_NET_TOPOLOGIES",
    "ALL_NET_TOPOLOGIES",
    "NET_MODES",
    "COMPOSITIONAL_FAMILIES",
    "COMPOSITIONAL_CLASSES",
    "FROZEN_EVAL_PLANTS",
    "HFLASH_PRETRAIN_PLANTS",
    "HFLASH_PRETRAIN_DIMS",
    "FF_TIMING_STRATA",
    "ARCHIVE_ORDER_REGIMES",
    "Field",
    "PhysicalField",
    "FeedforwardTimingEnv",
    "ArchiveOrderShiftEnv",
    "CrossLoopHeaderEnv",
    "ThermalNetwork",
    "HeaderBufferNetwork",
    "HeatExchangerRecycleNet",
    "ParallelUtilityNetwork",
    "QualityInventoryNet",
    "HflashPretrainArena",
    "HflashLinearArena",
    "CVCoordinateScaleWrapper",
    "compositional_dims",
    "sample_ticket",
    "build_env",
]


def _fork_env(self: Any, groups: int) -> None:
    """Replicate all per-plant batched tensors across `groups` sibling rollouts.

    `self.b` intentionally stays at the base plant count `B` while every tensor's
    batch axis grows from `B` to `B * groups` via contiguous `repeat_interleave`,
    matching the shared-archive layout expected by `aio.m4.rl`.
    """
    g = int(groups)
    if g < 1:
        raise ValueError(f"groups must be >= 1, got {groups}")
    if g == 1:
        return
    if self.groups != 1:
        raise ValueError("one fork per context")
    for name, val in list(vars(self).items()):
        if isinstance(val, torch.Tensor):
            setattr(self, name, val.repeat_interleave(g, dim=0))
    self.groups = g


def compositional_dims(family: str, z: int) -> tuple[int, int]:
    """Return exact `(C, M)` channel counts for any compositional network family at scale `z`."""
    z_i = int(z)
    if family == "thermal":
        return 2 * z_i, 3 * z_i + 1
    if family == "parallel_utility":
        return z_i + 2, 2 * z_i + 1
    if family in ("header", "hx_recycle", "quality_inv"):
        return 2 * z_i, 2 * z_i + 1
    raise ValueError(f"Unsupported compositional family: {family!r}")


# ===========================================================================
# 1. Field: Legacy GPU-batched 16-regime synthetic process arena (v4_balanced)
# ===========================================================================
class Field:
    """Batched direct-control training environment covering 16 industrial regimes.

    Produces causal observations `(B, W+1, C+M, 10)`, optional archive `(B, K, W+1, C+M, 10)`,
    public `spec (B, C+M, 6)`, and `prior (B, C, M, 3)`. All dynamics and costs run in FP32
    with zero CPU-GPU synchronizations inside `step()`.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        c: int,
        m: int,
        seed: int,
        device: Any,
        regime: str,
        steps: int,
        prior: str = "full",
        history: str = "random",
        rate: float = 0.22,
        archive_k: Optional[int] = None,
    ) -> None:
        if regime not in REGIMES:
            raise ValueError(f"Unsupported regime: {regime!r}")
        if history not in HISTORIES:
            raise ValueError(f"Unsupported history: {history!r}")
        if prior not in PRIORS:
            raise ValueError(f"Unsupported prior: {prior!r}")
        if b < 1 or c < 1 or m < 1 or steps < 1:
            raise ValueError("b, c, m, steps must be positive integers")

        win = int(cfg.window)
        k_arch = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
        if k_arch < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arch}")

        dev = torch.device(device)
        self.b = int(b)
        self.c = int(c)
        self.m = int(m)
        self.win = win
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)
        self.regime = regime
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.prior_mode = prior
        self.history_kind = history

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.hist = torch.zeros(self.b, self.w + 1, self.c + self.m, F_REC, device=dev, dtype=torch.float32)
        self.dt = (u(self.b) * math.log(120.0) - 0.4).exp()

        # Pure input transfer delay & dynamic circular buffer allocation.
        if regime == "long_deadtime":
            max_delay = min(32, max(16, self.steps // 4))
            self.length = max(36, max_delay + 4)
            self.delay = (8 + (u(self.b, self.m) * (max_delay - 7)).long()).clamp(max=max_delay)
            self.tau = 2.0 + u(self.b, self.m) * 6.0
        elif regime == "slow":
            self.length = 13
            self.delay = (u(self.b, self.m) * 12).long()
            self.tau = 1.2 + u(self.b, self.m) * 7.0
        else:
            self.length = 13
            self.delay = (u(self.b, self.m) * 3).long()
            self.tau = 1.2 + u(self.b, self.m) * 4.2

        self.alpha = -torch.expm1(-1.0 / self.tau)
        self.fast_a = -torch.expm1(-4.0 / self.tau)
        self.inner = (0.3 + 0.4 * u(self.b, self.m)) if regime == "cascade" else (zero(self.b, self.m) + 1.0)
        self.inv = (0.6 + 0.7 * u(self.b, self.m)) if regime == "inverse" else zero(self.b, self.m)
        self.stick = (0.04 + 0.10 * u(self.b, self.m)) if regime == "stiction" else zero(self.b, self.m)

        # Random axis relabeling; private indices are never exposed in public observations.
        self.mix = (u(self.b, self.c, 1) * self.m).long()
        keys = u(self.b, self.m).argsort(dim=1)
        if self.c >= self.m:
            self.mix[:, : self.m, 0] = keys
        j_ix = torch.arange(self.m, device=dev)
        prim = self.mix == j_ix[None, None, :]
        open_edge = prim | (u(self.b, self.c, self.m) < min(1.0, 2.0 / self.m))
        mult = torch.where(prim, 1.0, 0.24)
        self.gain = (
            open_edge
            * mult
            * (0.63 + 0.79 * u(self.b, self.c, self.m))
            * torch.where(u(self.b, self.c, self.m) < 0.5, 1.0, -1.0)
        )
        if regime == "coupled" and min(self.c, self.m) > 1:
            base_c = torch.tensor([[1.0, 0.84], [0.90, 1.0]], device=dev, dtype=torch.float32)
            self.gain[:, :2, :2] = base_c * (1.0 + 0.1 * u(self.b, 1, 1))

        known = torch.ones_like(self.gain)
        if prior == "primary_only":
            known = prim.float()
        elif prior == "mixed":
            known = (u(self.b, self.c, self.m) < 0.65).float()
        elif prior == "none":
            known = zero(self.b, self.c, self.m)
        self.prior = torch.stack(
            (
                torch.where(known.bool(), (self.gain != 0).float(), torch.ones_like(known)),
                self.gain.sign() * known,
                known,
            ),
            dim=-1,
        )

        self.rate = float(rate) * (0.77 + 0.43 * u(self.b, self.m))
        self.move_weight = 0.018 + 0.048 * u(self.b, 1)
        self.q = zero(self.b, self.m)
        self.a = zero(self.b, self.m)
        self.prev_move = zero(self.b, self.m)
        self.buf = zero(self.b, self.length, self.m)
        self.pole = zero(self.b, self.m)
        self.fast_pole = zero(self.b, self.m)
        self.stock = zero(self.b, self.c)
        self.target = zero(self.b, self.c)
        self.integral = (u(self.b, self.c) < 0.55).float() if regime == "inventory" else zero(self.b, self.c)
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        read_prob = 0.80 if regime == "stiction" else 0.65
        self.read = (u(self.b, self.m) < read_prob).float()
        self.mob = zero(self.b, self.m) + 1.0
        self.role = zero(self.b, self.m) + (0.5 if regime == "cascade" else 1.0)
        self.zmask = zero(self.b, self.c)
        if regime == "zone" and self.c > 1:
            self.zmask[:, -1] = 1.0
        self.price = zero(self.b, self.m)
        self.weights = 1.0 + 3.0 * self.zmask

        cm = zero(self.b, self.c)
        mm = zero(self.b, self.m)
        self.spec = torch.cat(
            (
                torch.stack((cm - 2.2, cm + 2.2, cm + 0.15, self.weights, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + self.move_weight, mm, self.price), dim=-1),
            ),
            dim=1,
        )

        self.zoh_period = (4 + (u(self.b, self.c) * 5.0).long()).clamp(4, 8)
        self.zoh_phase = (u(self.b, self.c) * self.zoh_period.float()).long()
        self.quant_step = 0.02 + 0.08 * u(self.b, self.c)
        self.zoh_y = zero(self.b, self.c)

        self.load = zero(self.b, self.c)
        self.y = zero(self.b, self.c)
        self.phys = zero(self.b, self.c)
        self.sensor = zero(self.b, self.c)
        self.time = 0
        self.ptr = 0

        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        self.snap = zero(self.b, self.c + self.m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, self.c :, 5] = self.read
        self.snap[:, self.c :, 7] = 1.0
        self.snap[:, self.c :, 8] = 1.0
        self.snap[:, self.c :, 9] = self.role

        if regime == "boundary_quiet":
            noise_scale = 0.0005 + 0.0025 * u(self.b, 1, 1)
        else:
            noise_scale = 0.001 + 0.015 * u(self.b, 1, 1)
        self.noise = torch.randn(self.b, self.w + self.steps + 1, self.c, generator=g, device=dev) * noise_scale

        dirs = self.gain.sign()
        self.base_pair = dirs * prim

        if regime == "boundary_quiet":
            u0_sign = torch.where(u(self.b, self.m) < 0.5, 1.0, -1.0)
            u0 = u0_sign * (0.90 + 0.07 * u(self.b, self.m))
            y_eq = (2.0 * u(self.b, self.c) - 1.0) * 0.45
            self.q = u0.clone()
            self.a = u0.clone()
            self.buf.copy_(u0[:, None, :].expand_as(self.buf))
            self.pole = u0.clone()
            self.fast_pole = u0.clone()
            self.load = y_eq - torch.bmm(self.gain, u0.unsqueeze(-1)).squeeze(-1)
            self.phys = y_eq.clone()
            self.target = y_eq.clone()
            self._record(zero(self.b, self.m), 0)
            self.hist[:, 0] = self.snap
            zero_cmd = zero(self.b, self.m)
            for k in range(self.w):
                self._advance(zero_cmd)
                self._record(zero_cmd, k + 1)
                self.hist[:, k + 1] = self.snap
            self.time = 0
            self.goal1 = y_eq.clone()
            self.goal2 = y_eq.clone()
            self.load1 = self.load.clone()
        else:
            self._record(zero(self.b, self.m), 0)
            self.hist[:, 0] = self.snap
            renew_p = 0.08 if regime == "long_deadtime" else 0.14
            renew = u(self.b, self.w, self.m) < renew_p
            idx = (torch.arange(1, self.w + 1, device=dev)[None, :, None] * renew).cummax(dim=1).values
            req = (u(self.b, self.w + 1, self.m) * 2.0 - 1.0) * 0.49
            req[:, 0] = 0.0
            req = req.gather(1, idx)
            if history == "quiet" or regime == "quiet":
                req.zero_()
            if history == "joint" or regime == "correlated":
                req = req[:, :, :1].expand(-1, -1, self.m).clone()
            if k_arch > 0 and history not in ("quiet", "confounded_pi") and regime != "quiet":
                stale = u(self.b, 1, 1) < 0.22
                recent_start = self.w - win
                req[:, recent_start:] = torch.where(
                    stale, req[:, recent_start : recent_start + 1], req[:, recent_start:]
                )

            base = self.base_pair.transpose(1, 2)
            sp = u(self.b, 1, self.m) * 0.45 - 0.225

            if history == "confounded_pi" and regime != "quiet":
                # Per-episode anti-shortcut legacy controller mix (#420):
                #   45% disturbance-dominated closed-loop PI (true sign, randomized kp/ki)
                #   30% mis-wired / reversed-sign legacy controller (clamped safe range, bipolar SP)
                #   25% open-loop manual/operator step pulses + uncorrelated setpoint chatter
                conf_mode_u = u(self.b, 1)
                conf_is_true = conf_mode_u < 0.45
                conf_is_rev = (conf_mode_u >= 0.45) & (conf_mode_u < 0.75)
                self.confound_mode = torch.where(
                    conf_is_true[:, 0],
                    torch.zeros(self.b, device=dev, dtype=torch.long),
                    torch.where(
                        conf_is_rev[:, 0],
                        torch.ones(self.b, device=dev, dtype=torch.long),
                        torch.full((self.b,), 2, device=dev, dtype=torch.long),
                    ),
                )

                d_renew = u(self.b, self.w, self.c) < 0.14
                d_idx = (torch.arange(1, self.w + 1, device=dev)[None, :, None] * d_renew).cummax(dim=1).values
                d_amp = torch.where(conf_is_true, 0.85, torch.where(conf_is_rev, 0.22, 0.22))
                d_raw = (u(self.b, self.w + 1, self.c) * 2.0 - 1.0) * d_amp[:, :, None]
                d_raw[:, 0] = 0.0
                d_hist = d_raw.gather(1, d_idx)

                sp_renew_p = torch.where(conf_is_true, 0.03, torch.where(conf_is_rev, 0.09, 0.16))
                sp_renew = u(self.b, self.w, self.c) < sp_renew_p[:, :, None]
                sp_idx = (torch.arange(1, self.w + 1, device=dev)[None, :, None] * sp_renew).cummax(dim=1).values
                sp_amp = torch.where(conf_is_true, 0.06, torch.where(conf_is_rev, 0.42, 0.38))
                sp_raw = (u(self.b, self.w + 1, self.c) * 2.0 - 1.0) * sp_amp[:, :, None]
                sp_raw[:, 0] = 0.0
                sp_hist = sp_raw.gather(1, sp_idx)

                m_renew = u(self.b, self.w, self.m) < 0.14
                m_idx = (torch.arange(1, self.w + 1, device=dev)[None, :, None] * m_renew).cummax(dim=1).values
                m_raw = (u(self.b, self.w + 1, self.m) * 2.0 - 1.0) * 0.20
                m_raw[:, 0] = 0.0
                man_q = m_raw.gather(1, m_idx).clamp(-0.92, 0.92)

                kp_true = 0.24 + 0.28 * u(self.b, 1)
                ki_true = 0.025 + 0.055 * u(self.b, 1)
                kp_rev = 0.10 + 0.14 * u(self.b, 1)
                ki_rev = 0.04 + 0.07 * u(self.b, 1)

                prev_sig = zero(self.b, self.m)
                for k in range(self.w):
                    self.load = d_hist[:, k]
                    self.target = sp_hist[:, k]
                    err_h = self.target - self.y
                    sig = torch.bmm(base, err_h.unsqueeze(-1)).squeeze(-1)
                    move_true = kp_true * (sig - prev_sig) + ki_true * sig
                    raw_rev = -(kp_rev * (sig - prev_sig) + ki_rev * sig)
                    move_rev = (self.q + raw_rev).clamp(-0.18, 0.18) - self.q
                    move_man = man_q[:, k] - self.q
                    move = torch.where(conf_is_true, move_true, torch.where(conf_is_rev, move_rev, move_man))
                    prev_sig = sig
                    f = (move / self.rate).clamp(-1.0, 1.0)
                    self._advance(f)
                    self._record(f, k + 1)
                    self.hist[:, k + 1] = self.snap
            else:
                for k in range(self.w):
                    if history == "pi" and regime != "quiet":
                        if k % 17 == 0:
                            self.target = torch.bmm(self.gain, (req[:, k] + sp[:, 0]).unsqueeze(-1)).squeeze(-1)
                        move = 0.35 * torch.bmm(base, (self.target - self.y).unsqueeze(-1)).squeeze(-1)
                    else:
                        move = req[:, k] - self.q
                    f = (move / self.rate).clamp(-1.0, 1.0)
                    self._advance(f)
                    self._record(f, k + 1)
                    self.hist[:, k + 1] = self.snap

            self.time = 0
            if history == "confounded_pi" and regime != "quiet":
                self.goal1 = (
                    torch.bmm(self.gain, ((2.0 * u(self.b, self.m) - 1.0) * 0.50).unsqueeze(-1)).squeeze(-1)
                    + self.load
                ).clamp(-1.2, 1.2)
                self.goal2 = (
                    torch.bmm(self.gain, ((2.0 * u(self.b, self.m) - 1.0) * 0.50).unsqueeze(-1)).squeeze(-1)
                    + self.load
                ).clamp(-1.2, 1.2)
                self.load1 = (self.load + (u(self.b, self.c) - 0.5) * 0.40).clamp(-0.65, 0.65)
            else:
                self.goal1 = torch.bmm(self.gain, ((2.0 * u(self.b, self.m) - 1.0) * 0.59).unsqueeze(-1)).squeeze(-1)
                self.goal2 = torch.bmm(self.gain, ((2.0 * u(self.b, self.m) - 1.0) * 0.59).unsqueeze(-1)).squeeze(-1)
                self.load1 = (u(self.b, self.c) - 0.5) * 0.48
            if regime == "quiet":
                self.goal1.zero_()
                self.goal2.zero_()
                self.load1.zero_()
            if regime == "zone":
                self.goal1[:, -1] = 0.0
                self.goal2[:, -1] = 0.0

        self.lost = (u(self.b, self.m) < 0.4).float()
        self.target = self.goal1
        self.snap[:, : self.c, 3] = self.target
        self.hist[:, -1] = self.snap
        self.dead.zero_()

        self.archive: Optional[torch.Tensor] = None
        if k_arch > 0:
            chunks = [self.hist[:, j * win : (j + 1) * win + 1] for j in range(k_arch)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = self.hist[:, -win - 1 :].clone()

    def _advance(self, f: torch.Tensor) -> None:
        self.q = (self.q + f * self.rate * self.mob).clamp(-1.0, 1.0)
        gap = self.q - self.a
        if self.regime == "stiction":
            stuck = gap.abs() < self.stick
            slip_target = self.q - 0.35 * self.stick * gap.sign()
            moved = self.a + self.inner * (slip_target - self.a)
            self.a = torch.where(stuck, self.a, moved).clamp(-1.0, 1.0)
        else:
            self.a = self.a + self.inner * gap

        self.buf[:, self.ptr % self.length] = self.a
        ue = self.buf.gather(1, ((self.ptr - self.delay) % self.length).unsqueeze(1)).squeeze(1)
        self.pole = self.pole + self.alpha * (ue - self.pole)
        self.fast_pole = self.fast_pole + self.fast_a * (ue - self.fast_pole)
        z = self.pole + self.inv * (self.pole - self.fast_pole)
        y = torch.bmm(self.gain, z.unsqueeze(-1)).squeeze(-1) + self.load
        self.stock = 0.986 * self.stock + 0.083 * y
        self.phys = y + self.integral * (self.stock - y)
        if self.regime == "nonlinear":
            self.phys = 1.28 * torch.tanh(0.91 * self.phys)
        self.time += 1
        self.ptr += 1

    def _record(self, a: torch.Tensor, index: int) -> None:
        c = self.c
        raw_y = self.phys + self.noise[:, index]
        if self.regime == "zoh_quant":
            q_y = torch.round(raw_y / self.quant_step) * self.quant_step
            if index == 0:
                self.zoh_y = q_y
            else:
                refresh = ((index + self.zoh_phase) % self.zoh_period) == 0
                self.zoh_y = torch.where(refresh, q_y, self.zoh_y)
            self.y = self.zoh_y
        else:
            self.y = raw_y
        self.snap[:, :c, 0] = self.y
        self.snap[:, :c, 3] = self.target
        self.snap[:, c:, 0] = self.q
        self.snap[:, c:, 3] = a
        self.snap[:, c:, 4] = (self.q - self.a) * self.read
        self.snap[:, c:, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.read
        self.snap[:, c:, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        t = self.time
        prev_dead = self.dead
        valid = (~prev_dead)[:, None] * self.mob
        a0 = self.a
        q0 = self.q
        active = (~prev_dead).float()
        req = act * valid
        self._advance(req)

        err = self.phys - self.target
        off = (err.abs() - self.spec[:, : self.c, 2] * self.zmask).relu()
        move = (self.a - a0).abs() / self.rate
        change = (self.q - q0).abs() / self.rate
        loss = (
            (self.weights * off.square()).mean(1)
            + self.move_weight[:, 0] * move.square().mean(1)
            + 0.018 * change.mean(1)
        )
        viol_vec = torch.maximum((self.phys.abs() - 2.2).relu(), off * self.zmask)
        num_fail_now = ~torch.isfinite(loss)
        trip = (self.phys.abs() > 2.6).any(1) | num_fail_now
        newtrip = trip & (~prev_dead)
        new_num_fail = num_fail_now & (~prev_dead)
        new_proc_trip = ((self.phys.abs() > 2.6).any(1) & (~num_fail_now)) & (~prev_dead)
        self.dead = prev_dead | trip
        self.last_max_viol = viol_vec.amax(dim=1) * active
        self.last_any_viol = ((viol_vec > 0.0).any(dim=1) | trip) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(active)
        raw_op = torch.nan_to_num(loss * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.last_new_process_trip = new_proc_trip.float()
        self.last_new_numeric_fail = new_num_fail.float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * active + post_ev

        if t + 1 == self.steps // 3:
            self.load = self.load1
        if t + 1 == self.steps // 2 and self.regime in ("shift", "inverse", "zone"):
            self.target = self.goal2
        if self.regime == "outage":
            if t + 1 == self.steps // 4:
                self.mob = 1.0 - self.lost
            if t + 1 == (3 * self.steps) // 4:
                self.mob = torch.ones_like(self.mob)

        self._record(req, self.w + t + 1)
        _spec_ok = err.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * active
        self.last_spec_all_in_band = _spec_ok.all(1).float() * active
        metrics = torch.stack(
            (
                off.mean(1) * active,
                (self.a - a0).abs().sum(1) * active,
                newtrip.float(),
                active,
                (err.abs() <= 0.15).float().mean(1) * active,
                (self.q - q0).abs().sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 2. Training Ticket Sampler (`v4_balanced` & `v42_full`) & Factory
# ===========================================================================
def _choose_prior(rng: random.Random, progress: float, blind_boost: bool = False) -> str:
    """Sample from 4 prior tiers (`full`, `primary_only`, `mixed`, `none`) with ~35% `primary_only` (#418)."""
    if progress < 0.08:
        weights = (0.35, 0.35, 0.15, 0.15) if not blind_boost else (0.25, 0.35, 0.20, 0.20)
    elif blind_boost:
        weights = (0.20, 0.35, 0.20, 0.25)
    else:
        weights = (0.30, 0.35, 0.20, 0.15)
    return rng.choices(PRIORS, weights=weights, k=1)[0]


def _apply_primary_only_prior(env: Any, family: str) -> None:
    """Mask off-diagonal active CV-MV pairs to `[1, 0, 0]` while keeping primary pairs `[1, sign, 1]` (#418).

    Inactive / DV channels (where an entire CV row or MV column has `possible == 0`) strictly
    retain `[0, 0, 1]` so padding/DV semantics are preserved 100%.
    """
    p = env.prior
    if family in COMPOSITIONAL_CLASSES:
        b_sz, c_dim, m_dim = p.shape[:3]
        prim_mask = torch.zeros((b_sz, c_dim, m_dim), device=p.device, dtype=torch.bool)
        idx = torch.arange(min(c_dim, m_dim), device=p.device)
        prim_mask[:, idx, idx] = True
        known_prim = prim_mask & (p[..., 1].abs() > 0.5) & (p[..., 2] > 0.5)
        new_p = torch.zeros_like(p)
        new_p[..., 0] = 1.0
        new_p[..., 1] = torch.where(known_prim, p[..., 1], torch.zeros_like(p[..., 1]))
        new_p[..., 2] = known_prim.to(p.dtype)
        env.prior = new_p
        env.prior_mode = "primary_only"
        return

    # HflashPretrainArena / general padded or DV-bearing environments:
    row_active = p[..., 0].amax(dim=-1, keepdim=True) > 0.5
    col_active = p[..., 0].amax(dim=-2, keepdim=True) > 0.5
    active_edge = row_active & col_active
    declared_link = active_edge & (p[..., 1].abs() > 0.5) & (p[..., 2] > 0.5)
    unknown_active = active_edge & (~declared_link)

    new_p = p.clone()
    new_p[..., 0] = torch.where(unknown_active, torch.ones_like(p[..., 0]), p[..., 0])
    new_p[..., 1] = torch.where(unknown_active, torch.zeros_like(p[..., 1]), p[..., 1])
    new_p[..., 2] = torch.where(unknown_active, torch.zeros_like(p[..., 2]), p[..., 2])
    env.prior = new_p
    env.prior_mode = "primary_only"


def _make_compositional_ticket(
    rng: random.Random,
    fam: str,
    z: int,
    progress: float,
    env_seed: int,
    *,
    category: str = "compositional",
    stress_prob: float = 0.50,
) -> dict[str, Any]:
    if fam not in COMPOSITIONAL_FAMILIES:
        raise ValueError(f"Unsupported compositional family: {fam!r}")
    if z not in TRAIN_NET_Z:
        raise ValueError(f"Training z={z} violates hard train/OOD split {TRAIN_NET_Z}")
    topo = rng.choice(TRAIN_NET_TOPOLOGIES)
    assert topo in TRAIN_NET_TOPOLOGIES and topo not in OOD_NET_TOPOLOGIES
    mode = rng.choice(NET_MODES)
    stress = rng.random() < stress_prob
    prior = _choose_prior(rng, progress)
    c, m = compositional_dims(fam, z)
    return dict(
        family=fam,
        category=category,
        c=c,
        m=m,
        z=z,
        topology=topo,
        mode=mode,
        stress=stress,
        prior=prior,
        regime=f"{fam}_{topo}_{mode}{'_stress' if stress else ''}",
        seed=env_seed,
    )


FF_TIMING_STRATA: tuple[str, ...] = (
    "too_late",
    "exact",
    "wait_short",
    "wait_long",
    "decoy_zero",
    "unidentifiable",
)


class FeedforwardTimingEnv:
    """Cheap GPU-vectorized upstream-DV feedforward timing arena (#462).

    Separates an exogenous upstream disturbance stream `w_ext` into TWO strictly causal queues:
      1. **Sensor clock & comm delay path (`d_sens`)**: upstream sensor observes
         `w_ext[t - d_sens]` with randomized clock hold, stale/bad-quality drops (`ok=0`),
         and mild gain/offset distortion. Unreceived data is strictly invisible.
      2. **Physical transport queue (`d_trans`)**: downstream CV receives `g_dv @ w_ext[t - d_trans]`
         through an independent transport delay + first-order mixing lag, while MV acts through
         `d_mv` + direct/inner-SP actuator dynamics and randomized authority.

    Effective feedforward lead `eff_lead = (d_trans - d_sens) - d_mv` spans all 6 strata:
      `too_late (<0)`, `exact (0)`, `wait_short (1..3)`, `wait_long (4..9)`,
      `decoy_zero (g_dv=0)`, and `unidentifiable (no pre-handover DV event)`.
    Read-only DV rows strictly carry `weight=0.0`, `zone=0.0`, and `prior[..., 0]=0.0` (#453/#457).
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        c_ctrl: int = 1,
        n_dv: int = 1,
        m: int = 1,
        seed: int = 10_000_001,
        device: Any = "cpu",
        steps: int = 64,
        prior: str = "full",
        archive_k: Optional[int] = None,
        strata_mode: str = "mixed",
    ) -> None:
        if int(b) < 1 or int(c_ctrl) < 1 or int(n_dv) < 1 or int(m) < 1 or int(steps) < 8:
            raise ValueError("FeedforwardTimingEnv requires positive b, c_ctrl, n_dv, m and steps >= 8")
        if prior not in PRIORS:
            raise ValueError(f"Unsupported prior: {prior!r}")

        win = int(cfg.window)
        k_arc = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        dev = torch.device(device)
        self.b = int(b)
        self.c_ctrl = int(c_ctrl)
        self.n_dv = int(n_dv)
        self.c = c = self.c_ctrl + self.n_dv
        self.m = int(m)
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.prior_mode = str(prior)
        self.strata_mode = str(strata_mode)
        self._buf_pad = 24

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def nrm(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=g, device=dev, dtype=torch.float32)

        def z(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        # Assign each unit to one of the 6 explicit timing strata (#462)
        if strata_mode in FF_TIMING_STRATA:
            stratum_id = torch.full((self.b,), FF_TIMING_STRATA.index(strata_mode), device=dev, dtype=torch.long)
        else:
            # Stratified cyclic assignment + shuffle so every batch covers all 6 strata cleanly
            base_s = torch.arange(self.b, device=dev, dtype=torch.long) % len(FF_TIMING_STRATA)
            perm = torch.argsort(u(self.b))
            stratum_id = base_s[perm]
        self.stratum_id = stratum_id

        # Physical parameters: dt, lag alpha, MV deadtime, sensor comm delay, transport delay
        self.dt = (1.0 + 3.0 * u(self.b)).clamp(0.5, 5.0)
        self.alpha = (0.15 + 0.55 * u(self.b, self.c_ctrl)).clamp(0.05, 0.80)
        self.role = torch.where(u(self.b, self.m) < 0.45, z(self.b, self.m) + 0.5, z(self.b, self.m) + 1.0)
        self.rate = (0.14 + 0.14 * u(self.b, self.m)).clamp(0.08, 0.35)
        self.act_lag = (0.35 + 0.45 * u(self.b, self.m)).clamp(0.20, 0.90)

        # MV deadtime d_mv in {1..4}; for too_late ensure d_mv >= 2 so eff_lead < 0 with d_trans >= 0
        d_mv_raw = (1 + (u(self.b, self.m) * 4.0).floor().clamp(0, 3)).long()
        is_too_late = stratum_id == 0
        d_mv_raw[:, 0] = torch.where(is_too_late, d_mv_raw[:, 0].clamp_min(2), d_mv_raw[:, 0])
        self.d_mv = d_mv_raw  # (b, m)

        # Sensor comm delay d_sens in {0, 1, 2}
        self.d_sens = (u(self.b, self.n_dv) * 3.0).floor().clamp(0, 2).long()

        # Effective lead eff_lead = (d_trans - d_sens) - d_mv[:, 0] for primary DV 0
        eff_lead = torch.zeros(self.b, self.n_dv, device=dev, dtype=torch.long)
        tl_val = -(1 + (u(self.b) * 2.0).floor().clamp(0, 1).long())  # -1 or -2
        tl_val = torch.maximum(tl_val, -(self.d_mv[:, 0] + self.d_sens[:, 0]))
        ws_val = 1 + (u(self.b) * 3.0).floor().clamp(0, 2).long()  # 1..3
        wl_val = 4 + (u(self.b) * 6.0).floor().clamp(0, 5).long()  # 4..9
        un_val = (u(self.b) * 7.0).floor().clamp(0, 6).long()  # 0..6
        dc_val = (u(self.b) * 8.0).floor().clamp(0, 7).long()
        el0 = torch.where(
            stratum_id == 0,
            tl_val,
            torch.where(
                stratum_id == 1,
                torch.zeros_like(tl_val),
                torch.where(
                    stratum_id == 2,
                    ws_val,
                    torch.where(
                        stratum_id == 3,
                        wl_val,
                        torch.where(stratum_id == 4, dc_val, un_val),
                    ),
                ),
            ),
        )
        eff_lead[:, 0] = el0
        if self.n_dv > 1:
            eff_lead[:, 1:] = (-1 + (u(self.b, self.n_dv - 1) * 9.0).floor().clamp(0, 8).long())

        self.d_trans = (self.d_sens + self.d_mv[:, :1] + eff_lead).clamp(0, self._buf_pad - 2)
        self.eff_lead = (self.d_trans - self.d_sens) - self.d_mv[:, :1]  # exact achieved lead

        # MV -> CV gain matrix (randomized signs & magnitudes, guaranteed nonzero diagonal/primary)
        mv_sgn = torch.where(u(self.b, self.c_ctrl, self.m) < 0.5, z(self.b, self.c_ctrl, self.m) + 1.0, z(self.b, self.c_ctrl, self.m) - 1.0)
        mv_mag = 0.55 + 0.55 * u(self.b, self.c_ctrl, self.m)
        self.g_mv = mv_sgn * mv_mag
        if self.c_ctrl > 1 and self.m > 1:
            # Make off-diagonal weaker than primary loops for well-conditioned controllability
            eye = torch.eye(self.c_ctrl, self.m, device=dev, dtype=torch.float32)[None]
            self.g_mv = torch.where(eye > 0.5, self.g_mv, 0.35 * self.g_mv)

        # DV -> CV coupling gain: randomized +/- for strata 0,1,2,3,5; EXACT 0.0 for decoy_zero (stratum 4)!
        dv_sgn = torch.where(u(self.b, self.c_ctrl, self.n_dv) < 0.5, z(self.b, self.c_ctrl, self.n_dv) + 1.0, z(self.b, self.c_ctrl, self.n_dv) - 1.0)
        dv_mag = 0.35 + 0.40 * u(self.b, self.c_ctrl, self.n_dv)
        g_dv = dv_sgn * dv_mag
        is_decoy = (stratum_id == 4)[:, None, None]
        g_dv = torch.where(is_decoy, torch.zeros_like(g_dv), g_dv)
        if self.n_dv > 1:
            # Extra DV channels have 50% chance of being irrelevant decoy meters
            dec_extra = (u(self.b, 1, self.n_dv - 1) < 0.5)
            g_dv[:, :, 1:] = torch.where(dec_extra, torch.zeros_like(g_dv[:, :, 1:]), g_dv[:, :, 1:])
        self.g_dv = g_dv

        # Upstream sensor clock period, mild gain/bias distortion, noise, and occasional stale dropouts
        self.sens_period = torch.where(u(self.b, self.n_dv) < 0.72, torch.ones(self.b, self.n_dv, device=dev, dtype=torch.long), (2 + (u(self.b, self.n_dv) * 2.0).floor().clamp(0, 1)).long())
        self.sens_gain = 0.88 + 0.24 * u(self.b, self.n_dv)
        self.sens_bias = (u(self.b, self.n_dv) * 2.0 - 1.0) * 0.03

        # Spec & Prior (strictly zero weight + zero possible_link on read-only DV rows!)
        cv_tol = 0.06 + 0.04 * u(self.b, self.c_ctrl)
        cv_spec = torch.stack(
            (
                z(self.b, self.c_ctrl) - 1.6,
                z(self.b, self.c_ctrl) + 1.6,
                cv_tol,
                z(self.b, self.c_ctrl) + 1.0,
                z(self.b, self.c_ctrl),
                z(self.b, self.c_ctrl),
            ),
            dim=-1,
        )
        dv_spec = torch.stack(
            (
                z(self.b, self.n_dv) - 1.6,
                z(self.b, self.n_dv) + 1.6,
                z(self.b, self.n_dv) + 0.20,
                z(self.b, self.n_dv),  # weight == 0.0 (read-only DV!)
                z(self.b, self.n_dv),
                z(self.b, self.n_dv),
            ),
            dim=-1,
        )
        mv_spec = torch.stack(
            (
                z(self.b, self.m) - 1.0,
                z(self.b, self.m) + 1.0,
                self.rate,
                z(self.b, self.m) + 0.02,
                z(self.b, self.m),
                z(self.b, self.m),
            ),
            dim=-1,
        )
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)

        # Build prior: DV rows [c_ctrl:c] ALWAYS [0, 0, 1] (possible_link=0, read-only!)
        pr = torch.zeros(self.b, c, self.m, F_PRIOR, device=dev, dtype=torch.float32)
        pr[:, c_ctrl:, :, 2] = 1.0  # confirmed no MV link to read-only upstream DV
        mv_sign_mat = self.g_mv.sign()
        if prior == "none":
            pr[:, : self.c_ctrl, :, 0] = 1.0
        elif prior == "primary_only":
            pr[:, : self.c_ctrl, :, 0] = 1.0
            for j in range(min(self.c_ctrl, self.m)):
                pr[:, j, j, 1] = mv_sign_mat[:, j, j]
                pr[:, j, j, 2] = 1.0
        elif prior == "mixed":
            pr[:, : self.c_ctrl, :, 0] = 1.0
            known = (u(self.b, self.c_ctrl, self.m) < 0.65).float()
            pr[:, : self.c_ctrl, :, 1] = mv_sign_mat * known
            pr[:, : self.c_ctrl, :, 2] = known
        else:
            pr[:, : self.c_ctrl, :, 0] = 1.0
            pr[:, : self.c_ctrl, :, 1] = mv_sign_mat
            pr[:, : self.c_ctrl, :, 2] = 1.0
        self.prior = pr

        # Build full exogenous upstream stream `w_ext` (prehistory + post-handover shift)
        total_len = self.w + self.steps + self._buf_pad + 8
        w_ext = z(self.b, self.n_dv, total_len)
        sens_drop = torch.zeros(self.b, self.n_dv, self.w + self.steps + 2, device=dev, dtype=torch.bool)

        # Randomized pre-handover probes: order (MV-first vs DV-first), amplitude, duration, gap
        mv_first = u(self.b) < 0.5
        pre_span = max(24, self.w - 22)
        half_pre = max(12, pre_span // 2)
        t_slot1 = (4 + (u(self.b) * float(max(1, half_pre - 14))).floor()).long()
        t_slot2 = (half_pre + 2 + (u(self.b) * float(max(1, pre_span - half_pre - 14))).floor()).long()
        t_mv_pre = torch.where(mv_first, t_slot1, t_slot2)
        t_dv_pre = torch.where(mv_first, t_slot2, t_slot1)
        dur_mv_pre = (3 + (u(self.b) * 5.0).floor().clamp(0, 4)).long()
        dur_dv_pre = (3 + (u(self.b) * 6.0).floor().clamp(0, 5)).long()
        amp_mv_pre = (0.35 + 0.45 * u(self.b, self.m)) * torch.where(u(self.b, self.m) < 0.5, z(self.b, self.m) + 1.0, z(self.b, self.m) - 1.0)
        amp_dv_pre = (0.40 + 0.45 * u(self.b, self.n_dv)) * torch.where(u(self.b, self.n_dv) < 0.5, z(self.b, self.n_dv) + 1.0, z(self.b, self.n_dv) - 1.0)

        # Inject pre-handover DV pulse for all strata EXCEPT unidentifiable (stratum 5)!
        has_dv_hist = (stratum_id != 5)
        for i_u in range(self.b):
            if bool(has_dv_hist[i_u].item()):
                t0 = int(t_dv_pre[i_u].item()) + self._buf_pad
                d0 = int(dur_dv_pre[i_u].item())
                for j_dv in range(self.n_dv):
                    t_j = min(t0 + j_dv * 2, self.w - 16 + self._buf_pad)
                    w_ext[i_u, j_dv, t_j : t_j + d0] = amp_dv_pre[i_u, j_dv]

        # Post-handover upstream event covering all 8 arrival phases modulo refresh!
        max_arr = max(8, min(self.steps - 18, 24))
        t_detect = (u(self.b) * float(max_arr)).floor().clamp(0, max_arr - 1).long()
        post_amp = (0.35 + 0.45 * u(self.b, self.n_dv)) * torch.where(u(self.b, self.n_dv) < 0.5, z(self.b, self.n_dv) + 1.0, z(self.b, self.n_dv) - 1.0)
        post_dur = (8 + (u(self.b) * float(max(1, self.steps - 8))).floor()).long()
        self.t_detect = t_detect
        self.post_amp = post_amp
        for i_u in range(self.b):
            # Sensor detects at episode tick `t_detect[i_u]`, so w_ext jumps at `w + t_detect - d_sens`!
            for j_dv in range(self.n_dv):
                td_j = int(t_detect[i_u].item()) + (0 if j_dv == 0 else int((j_dv * 3) % max(1, max_arr)))
                t_ext = self.w + td_j - int(self.d_sens[i_u, j_dv].item()) + self._buf_pad
                t_ext = max(self.w - 4 + self._buf_pad, t_ext)
                w_ext[i_u, j_dv, t_ext : min(total_len, t_ext + int(post_dur[i_u].item()))] = post_amp[i_u, j_dv]
                # Occasional 1..2-tick stale sensor drop (never hiding the exact detection tick for strata 0..3)
                if float(u(1).item()) < 0.25:
                    t_drop = self.w + min(self.steps - 2, td_j + 6)
                    sens_drop[i_u, j_dv, t_drop : min(sens_drop.shape[2], t_drop + 2)] = True

        self.w_ext = w_ext
        self.sens_drop = sens_drop
        self.cv_noise = nrm(self.b, self.w + self.steps + 2, self.c_ctrl) * 0.005
        self.dv_noise = nrm(self.b, self.w + self.steps + 2, self.n_dv) * 0.006

        # Occasional partial MV outage when m >= 2 (randomized authority!)
        self.outage_mv = torch.full((self.b,), -1, device=dev, dtype=torch.long)
        self.outage_t0 = torch.full((self.b,), self.steps + 10, device=dev, dtype=torch.long)
        self.outage_t1 = torch.full((self.b,), self.steps + 10, device=dev, dtype=torch.long)
        if self.m >= 2:
            has_out = u(self.b) < 0.20
            self.outage_mv = torch.where(has_out, (1 + (u(self.b) * float(self.m - 1)).floor().clamp(0, self.m - 2)).long(), self.outage_mv)
            t0_o = (4 + (u(self.b) * float(max(1, self.steps // 3))).floor()).long()
            self.outage_t0 = torch.where(has_out, t0_o, self.outage_t0)
            self.outage_t1 = torch.where(has_out, t0_o + max(6, self.steps // 3), self.outage_t1)

        # Dynamic states
        self.q = z(self.b, self.m)
        self.a = z(self.b, self.m)
        self.inner_i = z(self.b, self.m)
        self.mv_ring = z(self.b, self.m, self._buf_pad)
        self.y_phys = z(self.b, self.c_ctrl)
        self.target = z(self.b, self.c_ctrl)
        self.mob = z(self.b, self.m) + 1.0
        self.dv_held = z(self.b, self.n_dv)
        self.dv_age = z(self.b, self.n_dv)
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.time = 0

        self.last_max_viol = z(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = z(self.b)
        self.last_new_process_trip = z(self.b)
        self.last_new_numeric_fail = z(self.b)
        self.last_new_auth_exit = z(self.b)
        self.last_raw_op_cost = z(self.b)
        self.last_post_event_cost = z(self.b)
        self.last_spec_in_band_frac = z(self.b) + 1.0
        self.last_spec_all_in_band = z(self.b) + 1.0

        self.snap = z(self.b, c + self.m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = 1.0
        self.snap[:, c:, 7] = 1.0
        self.snap[:, c:, 8] = 1.0
        self.snap[:, c:, 9] = self.role

        # Pre-handover rollout generating causal archive + recent history
        full_hist = z(self.b, self.w + 1, c + self.m, F_REC)
        zero_act = z(self.b, self.m)
        self._record(zero_act, 0)
        full_hist[:, 0] = self.snap

        for k in range(self.w):
            # Step pulse on MV during [t_mv_pre, t_mv_pre + dur_mv_pre), return to 0 after!
            in_mv = (k >= t_mv_pre) & (k < t_mv_pre + dur_mv_pre)
            q_des = torch.where(in_mv[:, None], amp_mv_pre, torch.zeros_like(amp_mv_pre))
            act_k = ((q_des - self.q) / self.rate).clamp(-1.0, 1.0)
            self._advance_tick(act_k, k)
            self._record(act_k, k + 1)
            full_hist[:, k + 1] = self.snap

        # Compute true public receipt tick (accounting for sensor clock hold & stale drops; #465 comment)
        # First episode tick t >= t_detect where primary DV 0 updates cleanly: (w + t) % sens_period == 0 & ~sens_drop.
        actual_rec = torch.full((self.b,), -1, device=dev, dtype=torch.long)
        for i_u in range(self.b):
            td0 = int(t_detect[i_u].item())
            per0 = int(self.sens_period[i_u, 0].item())
            for t_k in range(td0, self.steps):
                abs_t = self.w + t_k
                if (abs_t % per0) == 0 and (not bool(sens_drop[i_u, 0, min(abs_t, sens_drop.shape[2] - 1)].item())):
                    actual_rec[i_u] = t_k
                    break
        self.actual_receipt_tick = actual_rec
        rec_delay = torch.where(actual_rec >= 0, actual_rec - t_detect, torch.zeros_like(t_detect))
        self.actual_eff_lead = torch.where(
            actual_rec >= 0,
            self.eff_lead[:, 0] - rec_delay,
            torch.full_like(self.eff_lead[:, 0], -999),
        )

        self.time = 0
        self.dead.zero_()
        self.archive: Optional[torch.Tensor] = None
        if k_arc > 0:
            chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = full_hist[:, -win - 1 :].clone()
        else:
            self.hist = full_hist.clone()

    def fork(self, groups: int) -> None:
        _fork_env(self, groups)

    def event_strata_counts(self) -> dict[str, int]:
        """Return unique base-plant feedforward event counts stratified by nominal lead regime (#462, #465).

        Deduplicates across RLOO forks via `[:: self.groups]` so calling before or after `fork(g)`
        always reports the exact `self.b` base-unit strata counts.
        """
        sid = self.stratum_id[:: self.groups].detach().cpu()
        return {name: int((sid == idx).sum().item()) for idx, name in enumerate(FF_TIMING_STRATA)}

    def effective_lead_summary(self, refresh: int = 8) -> dict[str, Any]:
        """Report nominal strata, actual public-receipt effective lead, and slow-refresh residual lead (#465)."""
        step = max(1, int(self.groups))
        sid = self.stratum_id[::step].detach().cpu()
        td = self.t_detect[::step].detach().cpu()
        rec = self.actual_receipt_tick[::step].detach().cpu()
        nom_lead = self.eff_lead[::step, 0].detach().cpu()
        act_lead = self.actual_eff_lead[::step].detach().cpu()
        active_ev = (sid < 4)  # physical coupling + historical evidence

        def _classify_leads(leads: torch.Tensor, received_mask: torch.Tensor) -> dict[str, int]:
            out = dict(too_late=0, exact=0, wait_short=0, wait_long=0, never_received=0)
            for i in range(int(sid.numel())):
                if not bool(active_ev[i].item()):
                    continue
                if not bool(received_mask[i].item()):
                    out["never_received"] += 1
                    continue
                lv = int(leads[i].item())
                if lv < 0:
                    out["too_late"] += 1
                elif lv == 0:
                    out["exact"] += 1
                elif lv <= 3:
                    out["wait_short"] += 1
                else:
                    out["wait_long"] += 1
            return out

        rec_ok = rec >= 0
        ref_k = max(1, int(refresh))
        next_ref = ((rec + ref_k - 1) // ref_k) * ref_k
        slow_lead = torch.where(rec_ok, nom_lead - (next_ref - td), torch.full_like(nom_lead, -999))
        return dict(
            n_base_units=int(sid.numel()),
            nominal_strata_counts=self.event_strata_counts(),
            decoy_zero_count=int((sid == 4).sum().item()),
            unidentifiable_count=int((sid == 5).sum().item()),
            active_with_history_count=int(active_ev.sum().item()),
            late_receipt_count=int((active_ev & rec_ok & (rec > td)).sum().item()),
            never_received_count=int((active_ev & (~rec_ok)).sum().item()),
            positive_lead_lost_count=int((active_ev & rec_ok & (nom_lead > 0) & (act_lead <= 0)).sum().item()),
            exact_became_late_count=int((active_ev & rec_ok & (nom_lead == 0) & (act_lead < 0)).sum().item()),
            actual_receipt_lead_counts=_classify_leads(act_lead, rec_ok),
            slow_refresh_residual_lead_counts=_classify_leads(slow_lead, rec_ok),
        )

    def _advance_tick(self, req: torch.Tensor, abs_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_cur = self.q.shape[0]
        dev = self.q.device
        ar = torch.arange(n_cur, device=dev)

        # Actuator / inner-loop SP update
        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        a_old = self.a
        is_inner = self.role < 0.75
        err_in = self.q - self.a
        v_in = 0.78 * err_in + self.inner_i
        raw_in = v_in.clamp(-1.0, 1.0)
        self.inner_i = torch.where(
            is_inner,
            (self.inner_i + 0.18 * err_in + 0.25 * (raw_in - v_in)).clamp(-1.0, 1.0),
            torch.zeros_like(self.inner_i),
        )
        a_inner = (self.a + 0.50 * (raw_in - self.a)).clamp(-1.0, 1.0)
        a_direct = (self.a + self.act_lag * (self.q - self.a)).clamp(-1.0, 1.0)
        self.a = torch.where(is_inner, a_inner, a_direct)
        travel = (self.a - a_old).abs()

        # Shift MV delay ring and read strictly causal lagged MV `a[t - d_mv]`
        self.mv_ring = torch.cat((self.a[:, :, None], self.mv_ring[:, :, :-1]), dim=2)
        d_mv_idx = self.d_mv.clamp(0, self._buf_pad - 1)
        mv_eff = torch.gather(self.mv_ring, 2, d_mv_idx[:, :, None]).squeeze(-1)  # (N, m)

        # Read strictly causal lagged upstream disturbance `w_ext[t - d_trans]`
        t_idx = (abs_k + self._buf_pad) - self.d_trans  # (N, n_dv)
        dv_eff = torch.stack(
            [self.w_ext[ar, j, t_idx[:, j]] for j in range(self.n_dv)],
            dim=1,
        )  # (N, n_dv)

        # First-order downstream CV dynamics
        drive = torch.bmm(self.g_mv, mv_eff[:, :, None]).squeeze(-1) + torch.bmm(self.g_dv, dv_eff[:, :, None]).squeeze(-1)
        self.y_phys = (self.alpha * self.y_phys + (1.0 - self.alpha) * drive).clamp(-3.5, 3.5)

        cv_lo = self.spec[:, : self.c_ctrl, 0]
        cv_hi = self.spec[:, : self.c_ctrl, 1]
        peak_viol = torch.maximum((cv_lo - self.y_phys).relu(), (self.y_phys - cv_hi).relu()).amax(dim=1)
        any_trip = (self.y_phys.abs() > 2.4).any(dim=1)
        return peak_viol, any_trip, travel

    def _record(self, action: torch.Tensor, abs_k: int) -> None:
        n_cur = self.q.shape[0]
        dev = self.q.device
        ar = torch.arange(n_cur, device=dev)
        k_cl = min(abs_k, self.cv_noise.shape[1] - 1)

        # Controlled CVs
        y_meas = self.y_phys + self.cv_noise[:, k_cl]
        self.snap[:, : self.c_ctrl, 0] = y_meas
        self.snap[:, : self.c_ctrl, 1] = 1.0
        self.snap[:, : self.c_ctrl, 2] = 0.0
        self.snap[:, : self.c_ctrl, 3] = self.target

        # Upstream read-only DV sensors: strictly causal `w_ext[abs_k - d_sens]` + clock hold + stale drops
        s_idx = (abs_k + self._buf_pad) - self.d_sens
        w_sens = torch.stack([self.w_ext[ar, j, s_idx[:, j]] for j in range(self.n_dv)], dim=1)
        raw_dv = self.sens_gain * w_sens + self.sens_bias + self.dv_noise[:, k_cl]
        fresh = (abs_k % self.sens_period) == 0
        dropped = self.sens_drop[:, :, min(abs_k, self.sens_drop.shape[2] - 1)]
        upd = fresh & (~dropped)
        self.dv_held = torch.where(upd, raw_dv, self.dv_held)
        self.dv_age = torch.where(upd, torch.zeros_like(self.dv_age), (self.dv_age + self.dt[:, None]).clamp_max(60.0))
        dv_ok = (~dropped).float()
        dv_out = torch.where(dropped, torch.zeros_like(self.dv_held), self.dv_held)

        self.snap[:, self.c_ctrl : self.c, 0] = dv_out
        self.snap[:, self.c_ctrl : self.c, 1] = dv_ok
        self.snap[:, self.c_ctrl : self.c, 2] = self.dv_age
        self.snap[:, self.c_ctrl : self.c, 3] = dv_out  # read-only DV has ref=val when ok, 0 when dropped (#457)

        # MVs
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = action
        self.snap[:, self.c :, 4] = self.q - self.a
        self.snap[:, self.c :, 6] = (self.a.abs() > 0.985).float() * self.a.sign()
        self.snap[:, self.c :, 8] = self.mob
        self.snap[:, self.c :, 9] = self.role

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32)
        t = self.time
        prev_dead = self.dead
        live = (~prev_dead).float()
        q0 = self.q

        pre_mob = self.snap[:, self.c :, 8].clone()
        post_mob = torch.ones_like(self.mob)
        if self.m >= 2:
            in_out = (t >= self.outage_t0) & (t < self.outage_t1) & (self.outage_mv >= 0)
            if bool(in_out.any().item()):
                mv_idx = torch.arange(self.m, device=act.device)[None, :]
                is_mv = in_out[:, None] & (mv_idx == self.outage_mv[:, None])
                post_mob = torch.where(is_mv, torch.zeros_like(post_mob), post_mob)
        eff_mob = pre_mob * post_mob
        self.mob = post_mob

        req = act * live[:, None] * eff_mob
        peak_viol, any_trip, travel = self._advance_tick(req, self.w + t)

        err = self.y_phys - self.target
        tol = self.spec[:, : self.c_ctrl, 2]
        move_norm = travel / self.rate
        cmd_norm = (self.q - q0).abs() / self.rate
        track_loss = err.square().mean(dim=1)
        viol_pen = 4.0 * peak_viol.square()
        act_loss = 0.02 * move_norm.square().mean(dim=1) + 0.01 * cmd_norm.mean(dim=1)

        op_term = (track_loss + viol_pen + act_loss) * live
        num_fail_now = ~torch.isfinite(op_term)
        bad_all = any_trip | num_fail_now
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        raw_op = torch.nan_to_num(op_term, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.last_new_process_trip = (any_trip & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(live)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev

        cost = op_term + 0.5 * newtrip.float() + self.dead.float() * 3.0

        self.time += 1
        self._record(req, self.w + self.time)
        spec_ok = err.abs() <= tol
        self.last_spec_in_band_frac = spec_ok.float().mean(dim=1) * live
        self.last_spec_all_in_band = spec_ok.all(dim=1).float() * live
        metrics = torch.stack(
            (
                err.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                self.last_spec_all_in_band,
                (self.q - q0).abs().sum(dim=1) * live,
            ),
            dim=1,
        )
        return cost, metrics


ARCHIVE_ORDER_REGIMES: tuple[str, ...] = (
    "fast_to_slow",
    "slow_to_fast",
    "unchanged",
    "last_calm_or_confounded",
    "last_poor_quality",
    "unannounced_post_switch",
)


class ArchiveOrderShiftEnv:
    """Vectorized regime-order and archive-recency training arena (#472).

    Generates all six regime-transition cases from the exact same base plant family
    (supporting both single-loop `1 CV + 1 DV + 1 MV` and multi-branch shared-header
    `c_ctrl CV + n_dv DV + m MV`), with:
      - Randomized physical switch tick `t_switch` decoupled from archive chunk boundaries
        (~15% boundary-aligned, ~85% off-boundary shifted),
      - Mixed physical control periods `dt in {1, 2, 5, 10}` s,
      - Calm recent window `[k_arc*W, (k_arc+1)*W)` so only archived history carries
        regime-order evidence at handover,
      - Strict read-only DV contract (`weight=0.0`, `prior[..., 0]=0.0`) and causal
        post-handover arrival across all `refresh` phases.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        c_ctrl: int = 1,
        n_dv: int = 1,
        m: int = 1,
        seed: int = 10_000_001,
        device: Any = "cpu",
        steps: int = 64,
        prior: str = "full",
        archive_k: Optional[int] = None,
        regime_mode: str = "mixed",
    ) -> None:
        if int(b) < 1 or int(c_ctrl) < 1 or int(n_dv) < 1 or int(m) < 1 or int(steps) < 8:
            raise ValueError("ArchiveOrderShiftEnv requires positive b, c_ctrl, n_dv, m and steps >= 8")
        if prior not in PRIORS:
            raise ValueError(f"Unsupported prior: {prior!r}")

        win = int(cfg.window)
        k_arc = int(getattr(cfg, "archive", 2)) if archive_k is None else int(archive_k)
        if k_arc < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arc}")

        dev = torch.device(device)
        self.b = int(b)
        self.c_ctrl = int(c_ctrl)
        self.n_dv = int(n_dv)
        self.c = c = self.c_ctrl + self.n_dv
        self.m = int(m)
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.prior_mode = str(prior)
        self.regime_mode = str(regime_mode)
        self._buf_pad = 24

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def nrm(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=g, device=dev, dtype=torch.float32)

        def z(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        if regime_mode in ARCHIVE_ORDER_REGIMES:
            rid = torch.full((self.b,), ARCHIVE_ORDER_REGIMES.index(regime_mode), device=dev, dtype=torch.long)
        else:
            base_r = torch.arange(self.b, device=dev, dtype=torch.long) % len(ARCHIVE_ORDER_REGIMES)
            rid = base_r[torch.argsort(u(self.b))]
        self.regime_id = rid

        # Mix multiple physical control periods dt in {1, 2, 5, 10} s (#472)
        dt_pool = torch.tensor([1.0, 2.0, 5.0, 10.0], device=dev, dtype=torch.float32)
        dt_idx = (u(self.b) * float(len(dt_pool))).floor().clamp(0, len(dt_pool) - 1).long()
        self.dt = dt_pool[dt_idx]

        self.alpha = (0.15 + 0.40 * u(self.b, self.c_ctrl)).clamp(0.10, 0.65)
        self.role = torch.where(u(self.b, self.m) < 0.35, z(self.b, self.m) + 0.5, z(self.b, self.m) + 1.0)
        self.rate = (0.16 + 0.10 * u(self.b, self.m)).clamp(0.10, 0.30)
        self.act_lag = (0.55 + 0.40 * u(self.b, self.m)).clamp(0.45, 0.98)

        # MV deadtime d_mv in {1, 2, 3}; fast DV delay L_fast in {d_mv, d_mv+1}, slow L_slow in {d_mv+6..d_mv+9}
        self.d_mv = (1 + (u(self.b, self.m) * 3.0).floor().clamp(0, 2)).long()
        d_mv0 = self.d_mv[:, :1]
        l_fast = (d_mv0 + (u(self.b, self.n_dv) * 2.0).floor().clamp(0, 1).long()).clamp(1, 5)
        l_slow = (d_mv0 + 6 + (u(self.b, self.n_dv) * 4.0).floor().clamp(0, 3).long()).clamp(7, self._buf_pad - 3)
        start_fast_unch = (u(self.b, 1) < 0.5).expand(-1, self.n_dv)
        l_unch = torch.where(start_fast_unch, l_fast, l_slow)
        l_alt = torch.where(start_fast_unch, l_slow, l_fast)

        is_f2s = (rid == 0)[:, None]
        is_s2f = (rid == 1)[:, None]
        is_unann = (rid == 5)[:, None]

        # Delay in earlier archive (`d_trans_1`), later archive (`d_trans_2`), and post-handover (`d_trans_post`)
        self.d_trans_1 = torch.where(is_f2s, l_fast, torch.where(is_s2f, l_slow, l_unch))
        self.d_trans_2 = torch.where(is_f2s, l_slow, torch.where(is_s2f, l_fast, l_unch))
        self.d_trans_post = torch.where(is_unann, l_alt, self.d_trans_2)

        # Randomized switch tick decoupled from chunk boundaries (~15% exact boundary, ~85% off-boundary)
        arc_span = max(win, k_arc * win)
        if k_arc >= 2:
            seg_min = max(14, int(0.60 * win))
            lo_sw = seg_min
            hi_sw = max(lo_sw + 1, arc_span - seg_min)
            raw_sw = (lo_sw + (u(self.b) * float(hi_sw - lo_sw + 1)).floor()).long().clamp(lo_sw, hi_sw)
            on_bnd = u(self.b) < 0.15
            bnd_tick = torch.full((self.b,), win * (k_arc - 1), device=dev, dtype=torch.long)
            self.t_switch = torch.where(on_bnd, bnd_tick, raw_sw)
            self.boundary_aligned = on_bnd
        else:
            self.t_switch = torch.full((self.b,), max(8, arc_span // 2), device=dev, dtype=torch.long)
            self.boundary_aligned = torch.zeros(self.b, device=dev, dtype=torch.bool)

        # Positive/randomized MV and DV gains (shared-header load split when c_ctrl >= 2)
        mv_sgn = torch.where(u(self.b, self.c_ctrl, self.m) < 0.5, z(self.b, self.c_ctrl, self.m) + 1.0, z(self.b, self.c_ctrl, self.m) - 1.0)
        mv_mag = 0.75 + 0.35 * u(self.b, self.c_ctrl, self.m)
        self.g_mv = mv_sgn * mv_mag
        if self.c_ctrl > 1 and self.m > 1:
            eye = torch.eye(self.c_ctrl, self.m, device=dev, dtype=torch.float32)[None]
            self.g_mv = torch.where(eye > 0.5, self.g_mv, 0.28 * self.g_mv)
        dv_sgn = torch.where(u(self.b, self.c_ctrl, self.n_dv) < 0.5, z(self.b, self.c_ctrl, self.n_dv) + 1.0, z(self.b, self.c_ctrl, self.n_dv) - 1.0)
        dv_mag = 0.65 + 0.35 * u(self.b, self.c_ctrl, self.n_dv)
        self.g_dv = dv_sgn * dv_mag

        # Spec & Prior (strict read-only DV contract: weight=0.0, prior[...,0]=0.0)
        cv_tol = 0.04 + 0.03 * u(self.b, self.c_ctrl)
        cv_spec = torch.stack(
            (z(self.b, self.c_ctrl) - 1.2, z(self.b, self.c_ctrl) + 1.2, cv_tol, z(self.b, self.c_ctrl) + 1.0, z(self.b, self.c_ctrl), z(self.b, self.c_ctrl)),
            dim=-1,
        )
        dv_spec = torch.stack(
            (z(self.b, self.n_dv) - 1.2, z(self.b, self.n_dv) + 1.2, z(self.b, self.n_dv) + 0.08, z(self.b, self.n_dv), z(self.b, self.n_dv), z(self.b, self.n_dv)),
            dim=-1,
        )
        mv_spec = torch.stack(
            (z(self.b, self.m) - 1.0, z(self.b, self.m) + 1.0, self.rate, z(self.b, self.m) + 0.02, z(self.b, self.m), z(self.b, self.m)),
            dim=-1,
        )
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)

        pr = torch.zeros(self.b, c, self.m, F_PRIOR, device=dev, dtype=torch.float32)
        pr[:, self.c_ctrl :, :, 2] = 1.0
        mv_sign_mat = self.g_mv.sign()
        if prior == "none":
            pr[:, : self.c_ctrl, :, 0] = 1.0
        elif prior == "primary_only":
            pr[:, : self.c_ctrl, :, 0] = 1.0
            for j in range(min(self.c_ctrl, self.m)):
                pr[:, j, j, 1] = mv_sign_mat[:, j, j]
                pr[:, j, j, 2] = 1.0
        elif prior == "mixed":
            pr[:, : self.c_ctrl, :, 0] = 1.0
            known = (u(self.b, self.c_ctrl, self.m) < 0.70).float()
            pr[:, : self.c_ctrl, :, 1] = mv_sign_mat * known
            pr[:, : self.c_ctrl, :, 2] = known
        else:
            pr[:, : self.c_ctrl, :, 0] = 1.0
            pr[:, : self.c_ctrl, :, 1] = mv_sign_mat
            pr[:, : self.c_ctrl, :, 2] = 1.0
        self.prior = pr

        # Build exogenous upstream disturbance `w_ext` and MV pre-probe schedule
        total_len = self.w + self.steps + self._buf_pad + 8
        w_ext = z(self.b, self.n_dv, total_len)
        mv_plan = z(self.b, self.m, self.w + 2)
        dv_bad = torch.zeros(self.b, self.n_dv, self.w + self.steps + 2, device=dev, dtype=torch.bool)

        def _place_probe(
            i_u: int,
            seg_lo: int,
            seg_hi: int,
            confound: bool = False,
            poor_dv: bool = False,
            skip_all: bool = False,
        ) -> None:
            if skip_all or (seg_hi - seg_lo) < 12:
                return
            span = seg_hi - seg_lo
            dur = min(4, max(2, span // 8))
            amp_d = float(0.22 + 0.16 * u(1).item()) * (1.0 if float(u(1).item()) < 0.5 else -1.0)
            amp_m = float(0.22 + 0.16 * u(1).item()) * (1.0 if float(u(1).item()) < 0.5 else -1.0)
            if confound:
                # Simultaneous DV + MV motion so individual delay is unidentifiable
                t0 = seg_lo + max(2, min(span - dur - 8, int(float(u(1).item()) * max(1, span - dur - 10))))
                w_ext[i_u, :, t0 + self._buf_pad : t0 + self._buf_pad + dur] = amp_d
                mv_plan[i_u, :, t0 : min(self.w, t0 + dur)] = amp_m
                return
            mid = seg_lo + span // 2
            dv_first = float(u(1).item()) < 0.5
            s1_lo, s1_hi = seg_lo + 2, max(seg_lo + 4, mid - dur - 2)
            s2_lo, s2_hi = mid + 2, max(mid + 4, seg_hi - dur - 6)
            t1 = s1_lo + int(float(u(1).item()) * max(1, s1_hi - s1_lo))
            t2 = s2_lo + int(float(u(1).item()) * max(1, s2_hi - s2_lo))
            t_d, t_m = (t1, t2) if dv_first else (t2, t1)
            w_ext[i_u, :, t_d + self._buf_pad : t_d + self._buf_pad + dur] = amp_d
            mv_plan[i_u, :, t_m : min(self.w, t_m + dur)] = amp_m
            if poor_dv:
                # Corrupted / dropped DV telemetry during the newest archive segment!
                dv_bad[i_u, :, max(0, t_d - 1) : min(dv_bad.shape[2], t_d + dur + 6)] = True

        for i_u in range(self.b):
            r_i = int(rid[i_u].item())
            t_sw = int(self.t_switch[i_u].item())
            arc_end = k_arc * win if k_arc >= 1 else max(16, win - 16)
            # Segment 1: always clean informative probe before t_switch
            _place_probe(i_u, 0, min(t_sw, arc_end))
            # Segment 2: depends on regime (calm/confounded/poor_quality vs clean informative)
            if r_i == 3:
                is_calm = float(u(1).item()) < 0.5
                _place_probe(i_u, min(t_sw, arc_end), arc_end, confound=(not is_calm), skip_all=is_calm)
            elif r_i == 4:
                _place_probe(i_u, min(t_sw, arc_end), arc_end, poor_dv=True)
            else:
                _place_probe(i_u, min(t_sw, arc_end), arc_end)

        # Post-handover upstream step covering all refresh phases modulo 8
        max_arr = max(8, min(self.steps - 18, 16))
        t_detect = (u(self.b) * float(max_arr)).floor().clamp(0, max_arr - 1).long()
        post_amp = (0.20 + 0.16 * u(self.b, self.n_dv)) * torch.where(
            u(self.b, self.n_dv) < 0.5, z(self.b, self.n_dv) + 1.0, z(self.b, self.n_dv) - 1.0
        )
        self.t_detect = t_detect
        self.post_amp = post_amp
        for i_u in range(self.b):
            t_ext = self.w + int(t_detect[i_u].item()) + self._buf_pad
            w_ext[i_u, :, t_ext:] = post_amp[i_u, :, None]

        self.w_ext = w_ext
        self.dv_bad = dv_bad
        self.cv_noise = nrm(self.b, self.w + self.steps + 2, self.c_ctrl) * 0.002
        self.dv_noise = nrm(self.b, self.w + self.steps + 2, self.n_dv) * 0.002

        # Dynamic states
        self.q = z(self.b, self.m)
        self.a = z(self.b, self.m)
        self.inner_i = z(self.b, self.m)
        self.mv_ring = z(self.b, self.m, self._buf_pad)
        self.y_phys = z(self.b, self.c_ctrl)
        self.target = z(self.b, self.c_ctrl)
        self.mob = z(self.b, self.m) + 1.0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.time = 0

        self.last_max_viol = z(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = z(self.b)
        self.last_new_process_trip = z(self.b)
        self.last_new_numeric_fail = z(self.b)
        self.last_new_auth_exit = z(self.b)
        self.last_raw_op_cost = z(self.b)
        self.last_post_event_cost = z(self.b)
        self.last_spec_in_band_frac = z(self.b) + 1.0
        self.last_spec_all_in_band = z(self.b) + 1.0

        self.snap = z(self.b, c + self.m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = 1.0
        self.snap[:, c:, 7] = 1.0
        self.snap[:, c:, 8] = 1.0
        self.snap[:, c:, 9] = self.role

        full_hist = z(self.b, self.w + 1, c + self.m, F_REC)
        zero_act = z(self.b, self.m)
        self._record(zero_act, 0)
        full_hist[:, 0] = self.snap
        for k in range(self.w):
            q_des = mv_plan[:, :, k]
            act_k = ((q_des - self.q) / self.rate).clamp(-1.0, 1.0)
            self._advance_tick(act_k, k)
            self._record(act_k, k + 1)
            full_hist[:, k + 1] = self.snap

        self.time = 0
        self.dead.zero_()
        self.archive: Optional[torch.Tensor] = None
        if k_arc > 0:
            chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = full_hist[:, -win - 1 :].clone()
        else:
            self.hist = full_hist.clone()

    def fork(self, groups: int) -> None:
        _fork_env(self, groups)

    def regime_counts(self) -> dict[str, int]:
        rid = self.regime_id[:: self.groups].detach().cpu()
        return {name: int((rid == idx).sum().item()) for idx, name in enumerate(ARCHIVE_ORDER_REGIMES)}

    def _active_d_trans(self, abs_k: int) -> torch.Tensor:
        if abs_k >= self.w:
            return self.d_trans_post
        before = (abs_k < self.t_switch)[:, None]
        return torch.where(before, self.d_trans_1, self.d_trans_2)

    def _advance_tick(self, req: torch.Tensor, abs_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_cur = self.q.shape[0]
        dev = self.q.device
        ar = torch.arange(n_cur, device=dev)

        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        a_old = self.a
        is_inner = self.role < 0.75
        err_in = self.q - self.a
        v_in = 0.78 * err_in + self.inner_i
        raw_in = v_in.clamp(-1.0, 1.0)
        self.inner_i = torch.where(
            is_inner,
            (self.inner_i + 0.18 * err_in + 0.25 * (raw_in - v_in)).clamp(-1.0, 1.0),
            torch.zeros_like(self.inner_i),
        )
        a_inner = (self.a + 0.50 * (raw_in - self.a)).clamp(-1.0, 1.0)
        a_direct = (self.a + self.act_lag * (self.q - self.a)).clamp(-1.0, 1.0)
        self.a = torch.where(is_inner, a_inner, a_direct)
        travel = (self.a - a_old).abs()

        self.mv_ring = torch.cat((self.a[:, :, None], self.mv_ring[:, :, :-1]), dim=2)
        d_mv_idx = self.d_mv.clamp(0, self._buf_pad - 1)
        mv_eff = torch.gather(self.mv_ring, 2, d_mv_idx[:, :, None]).squeeze(-1)

        d_tr = self._active_d_trans(abs_k)
        t_idx = (abs_k + self._buf_pad) - d_tr
        dv_eff = torch.stack([self.w_ext[ar, j, t_idx[:, j]] for j in range(self.n_dv)], dim=1)

        drive = torch.bmm(self.g_mv, mv_eff[:, :, None]).squeeze(-1) + torch.bmm(self.g_dv, dv_eff[:, :, None]).squeeze(-1)
        self.y_phys = (self.alpha * self.y_phys + (1.0 - self.alpha) * drive).clamp(-3.5, 3.5)

        cv_lo = self.spec[:, : self.c_ctrl, 0]
        cv_hi = self.spec[:, : self.c_ctrl, 1]
        peak_viol = torch.maximum((cv_lo - self.y_phys).relu(), (self.y_phys - cv_hi).relu()).amax(dim=1)
        any_trip = (self.y_phys.abs() > 2.4).any(dim=1)
        return peak_viol, any_trip, travel

    def _record(self, action: torch.Tensor, abs_k: int) -> None:
        k_cl = min(abs_k, self.cv_noise.shape[1] - 1)
        self.snap[:, : self.c_ctrl, 0] = self.y_phys + self.cv_noise[:, k_cl]
        self.snap[:, : self.c_ctrl, 1] = 1.0
        self.snap[:, : self.c_ctrl, 2] = 0.0
        self.snap[:, : self.c_ctrl, 3] = self.target

        w_now = self.w_ext[:, :, abs_k + self._buf_pad] + self.dv_noise[:, k_cl]
        bad = self.dv_bad[:, :, min(abs_k, self.dv_bad.shape[2] - 1)]
        dv_out = torch.where(bad, torch.zeros_like(w_now), w_now)
        dv_ok = (~bad).float()
        self.snap[:, self.c_ctrl : self.c, 0] = dv_out
        self.snap[:, self.c_ctrl : self.c, 1] = dv_ok
        self.snap[:, self.c_ctrl : self.c, 2] = torch.where(bad, self.dt[:, None] * 6.0, torch.zeros_like(dv_out))
        self.snap[:, self.c_ctrl : self.c, 3] = dv_out

        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = action
        self.snap[:, self.c :, 4] = self.q - self.a
        self.snap[:, self.c :, 6] = (self.a.abs() > 0.985).float() * self.a.sign()
        self.snap[:, self.c :, 8] = self.mob
        self.snap[:, self.c :, 9] = self.role

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32)
        prev_dead = self.dead
        live = (~prev_dead).float()
        q0 = self.q
        req = act * live[:, None] * self.mob
        peak_viol, any_trip, travel = self._advance_tick(req, self.w + self.time)

        err = self.y_phys - self.target
        tol = self.spec[:, : self.c_ctrl, 2]
        move_norm = travel / self.rate
        cmd_norm = (self.q - q0).abs() / self.rate
        oob_excess = (err.abs() - tol).relu()
        track_loss = err.square().mean(dim=1) + 2.5 * oob_excess.square().mean(dim=1)
        viol_pen = 4.0 * peak_viol.square()
        act_loss = 0.02 * move_norm.square().mean(dim=1) + 0.01 * cmd_norm.mean(dim=1)

        op_term = (track_loss + viol_pen + act_loss) * live
        num_fail_now = ~torch.isfinite(op_term)
        bad_all = any_trip | num_fail_now
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        raw_op = torch.nan_to_num(op_term, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.last_new_process_trip = (any_trip & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(live)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev

        cost = op_term + 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.time += 1
        self._record(req, self.w + self.time)
        spec_ok = err.abs() <= tol
        self.last_spec_in_band_frac = spec_ok.float().mean(dim=1) * live
        self.last_spec_all_in_band = spec_ok.all(dim=1).float() * live
        metrics = torch.stack(
            (
                err.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                self.last_spec_all_in_band,
                (self.q - q0).abs().sum(dim=1) * live,
            ),
            dim=1,
        )
        return cost, metrics


WORK_ORDER_MODES: tuple[str, ...] = ("soft_tradeoff", "strict_delivery", "mixed")


class CrossLoopHeaderEnv:
    """Vectorized sparse-graph 2-hop cross-loop training arena (#477).

    Header `Y0` is driven by master valve `V0`, all `n_br` branch valves `V1..V_{n_br}` with
    randomized asymmetric (and occasional equal-gain) coupling gains, and direct upstream
    disturbance `D`. Each branch `Y_j` (`j=1..n_br`) is driven ONLY by its own valve `V_j`
    and `D[k - L_j]` — strictly preserving the sparse physical graph (`prior[1:, 0, 0] == 0`,
    `prior[j, k!=j, 0] == 0`).

    Archive holds an upstream DV pulse revealing branch delays `L_1..L_{n_br}`; recent window
    holds independent valve pulses revealing header gains; post-handover step on `D` requires
    master valve `V0` to coordinate with whichever branch moves immediately.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        n_branches: int = 2,
        seed: int = 10_000_077,
        device: Any = "cpu",
        steps: int = 48,
        archive_k: Optional[int] = None,
        work_order: Any = "mixed",
        cv_price: float = 0.0,
    ) -> None:
        if int(b) < 1 or int(n_branches) < 2 or int(steps) < 8:
            raise ValueError("CrossLoopHeaderEnv requires b >= 1, n_branches >= 2, steps >= 8")
        if isinstance(work_order, str):
            wo = str(work_order).strip().lower()
            if wo not in WORK_ORDER_MODES:
                raise ValueError(f"work_order must be one of {WORK_ORDER_MODES}, got {work_order!r}")
        else:
            wo = "custom"
        self.work_order_mode = wo
        win = int(cfg.window)
        k_arc = max(1, int(getattr(cfg, "archive", 1))) if archive_k is None else int(archive_k)
        dev = torch.device(device)

        self.b = int(b)
        self.n_branches = int(n_branches)
        self.c_ctrl = 1 + self.n_branches
        self.n_dv = 1
        self.c = self.c_ctrl + 1
        self.m = 1 + self.n_branches
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self._buf_pad = 24

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def z(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        dt_pool = torch.tensor([1.0, 2.0, 5.0], device=dev, dtype=torch.float32)
        self.dt = dt_pool[(u(self.b) * 3.0).floor().clamp(0, 2).long()]
        self.rate = torch.full((self.b, self.m), 0.20, device=dev, dtype=torch.float32)

        # Randomized asymmetric branch->header gains (+ ~15% equal-gain symmetry drills!)
        g_br = (0.08 + 0.72 * u(self.b, self.n_branches))
        is_eq = (u(self.b) < 0.15)
        eq_val = (0.25 + 0.25 * u(self.b, 1)).expand(-1, self.n_branches)
        self.g_br_to_hdr = torch.where(is_eq[:, None], eq_val, g_br)
        self.is_equal_gain = is_eq
        self.f_dv_to_hdr = (0.25 + 0.35 * u(self.b))

        # Branch lags: at least one fast (2..4) and one slow (8..12), randomized permutation across branches
        lags = torch.zeros((self.b, self.n_branches), device=dev, dtype=torch.long)
        for i_u in range(self.b):
            lf = int(2 + int(float(u(1).item()) * 3))
            ls = int(8 + int(float(u(1).item()) * 4))
            vals = [lf] + [ls] * (self.n_branches - 1)
            if self.n_branches > 2:
                for jj in range(1, self.n_branches - 1):
                    vals[jj] = lf if float(u(1).item()) < 0.45 else ls
            perm = torch.argsort(u(self.n_branches)).tolist()
            lags[i_u] = torch.tensor([vals[p] for p in perm], device=dev, dtype=torch.long)
        self.branch_lags = lags

        # Sparse physical prior: Header Y0 sees ALL valves [1,1,1]; Branch Y_j sees ONLY V_j [0..1..0]; D sees [0..0]
        pr = torch.zeros((self.b, self.c, self.m, F_PRIOR), device=dev, dtype=torch.float32)
        pr[:, 0, :, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        for j_b in range(self.n_branches):
            pr[:, 1 + j_b, 1 + j_b, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, :, :, 2] = 1.0  # confirmed zeros on all non-adjacent sparse edges
        self.prior = pr

        wo_in = bool(getattr(cfg, "work_order_input", False))
        if wo == "strict_delivery":
            self.strict_delivery_cv = torch.ones((self.b, self.c_ctrl), device=dev, dtype=torch.bool)
        elif wo == "soft_tradeoff":
            self.strict_delivery_cv = torch.zeros((self.b, self.c_ctrl), device=dev, dtype=torch.bool)
        elif wo == "custom":
            t_wo = torch.as_tensor(work_order, device=dev, dtype=torch.bool)
            if t_wo.ndim == 1 and t_wo.shape[0] == self.c_ctrl:
                self.strict_delivery_cv = t_wo[None, :].expand(self.b, self.c_ctrl).clone()
            elif t_wo.ndim == 2 and t_wo.shape == (self.b, self.c_ctrl):
                self.strict_delivery_cv = t_wo.clone()
            else:
                raise ValueError(
                    f"Explicit per-CV work_order must have shape ({self.c_ctrl},) or ({self.b}, {self.c_ctrl}), got {tuple(t_wo.shape)}"
                )
        else:
            # Separate sub-generator preserves exact plant RNG stream across work-order modes (#482/#488).
            g_ord = torch.Generator(device=dev).manual_seed((int(seed) ^ 0x51A70482) & ((1 << 63) - 1))
            if wo_in and self.c_ctrl > 1:
                # 25% all-soft, 50% within-unit selective per-CV strict subset, 25% all-strict (#488).
                u_mode = torch.rand(self.b, generator=g_ord, device=dev)
                scores = torch.rand((self.b, self.c_ctrl), generator=g_ord, device=dev)
                ranks = torch.argsort(scores, dim=1)
                k_sel = torch.randint(1, self.c_ctrl, (self.b,), generator=g_ord, device=dev)
                pos = torch.arange(self.c_ctrl, device=dev)[None, :].expand(self.b, self.c_ctrl)
                sel_cv = torch.zeros((self.b, self.c_ctrl), device=dev, dtype=torch.bool)
                sel_cv.scatter_(1, ranks, pos < k_sel[:, None])
                all_strict = u_mode >= 0.75
                mixed_unit = (u_mode >= 0.25) & (u_mode < 0.75)
                self.strict_delivery_cv = torch.where(
                    all_strict[:, None],
                    torch.ones((self.b, self.c_ctrl), device=dev, dtype=torch.bool),
                    torch.where(
                        mixed_unit[:, None],
                        sel_cv,
                        torch.zeros((self.b, self.c_ctrl), device=dev, dtype=torch.bool),
                    ),
                )
            else:
                unit_strict = torch.rand(self.b, generator=g_ord, device=dev) < 0.5
                self.strict_delivery_cv = unit_strict[:, None].expand(self.b, self.c_ctrl).clone()
        self.strict_delivery = self.strict_delivery_cv.all(dim=1)
        self.strict_delivery_any = self.strict_delivery_cv.any(dim=1)

        z_c = z(self.b, self.c_ctrl)
        z_d = z(self.b, 1)
        z_m = z(self.b, self.m)
        p_cv = z_c + float(cv_price)
        strict_col = self.strict_delivery_cv.float()
        # Column 5 is ALWAYS linear economic price; dedicated column 6 exposes per-CV strict_band
        # strictly when `cfg.work_order_input=True` (F_SPEC_V2=7), never colliding with price (#486/#488).
        if wo_in:
            cv_spec = torch.stack((z_c - 1.0, z_c + 1.0, z_c + 0.02, z_c + 1.0, z_c, p_cv, strict_col), dim=-1)
            dv_spec = torch.stack((z_d - 1.0, z_d + 1.0, z_d + 0.05, z_d, z_d, z_d, z_d), dim=-1)
            mv_spec = torch.stack((z_m - 1.0, z_m + 1.0, self.rate, z_m + 0.02, z_m, z_m, z_m), dim=-1)
        else:
            cv_spec = torch.stack((z_c - 1.0, z_c + 1.0, z_c + 0.02, z_c + 1.0, z_c, p_cv), dim=-1)
            dv_spec = torch.stack((z_d - 1.0, z_d + 1.0, z_d + 0.05, z_d, z_d, z_d), dim=-1)
            mv_spec = torch.stack((z_m - 1.0, z_m + 1.0, self.rate, z_m + 0.02, z_m, z_m), dim=-1)
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)

        total_len = self.w + self.steps + self._buf_pad + 8
        self.d_stream = z(self.b, total_len)
        self.q_trace = z(self.b, self.m, total_len)
        self.z_trace = z(self.b, self.c_ctrl, total_len)

        step_sgn = torch.where(u(self.b) < 0.5, torch.ones(self.b, device=dev), -torch.ones(self.b, device=dev))
        self.step_amp = (0.18 + 0.08 * u(self.b)) * step_sgn
        has_arc_pulse = u(self.b) >= 0.15  # 15% unidentifiable no-archive-pulse drills
        self.has_archive_pulse = has_arc_pulse

        arc_end = k_arc * win
        for i_u in range(self.b):
            if bool(has_arc_pulse[i_u].item()) and arc_end >= 24:
                td = int(4 + float(u(1).item()) * max(1, min(arc_end - 22, win // 2)))
                dur = min(6, max(3, win // 16))
                self.d_stream[i_u, self._buf_pad + td : self._buf_pad + td + dur] = 0.20 * (1.0 if float(u(1).item()) < 0.5 else -1.0)
            # Independent recent-window valve pulses in randomized order so header gains are identifiable
            v_order = torch.argsort(u(self.m)).tolist()
            slot_step = max(6, (win - 12) // max(1, self.m))
            for idx_o, v_idx in enumerate(v_order):
                tv = arc_end + 4 + idx_o * slot_step
                if tv + 4 < self.w - 4:
                    self.q_trace[i_u, v_idx, self._buf_pad + tv : self._buf_pad + tv + min(5, max(2, slot_step // 2))] = 0.20
            self.d_stream[i_u, self._buf_pad + self.w :] = self.step_amp[i_u]

        ar = torch.arange(self.b, device=dev)
        for k in range(self.w):
            q_lag = self.q_trace[:, :, self._buf_pad + k - 2]
            d_hdr = self.d_stream[:, self._buf_pad + k - 2]
            z0 = q_lag[:, 0] + (self.g_br_to_hdr * q_lag[:, 1:]).sum(dim=1) + self.f_dv_to_hdr * d_hdr
            self.z_trace[:, 0, self._buf_pad + k] = z0
            for j_b in range(self.n_branches):
                d_b = self.d_stream[ar, self._buf_pad + k - self.branch_lags[:, j_b]]
                self.z_trace[:, 1 + j_b, self._buf_pad + k] = q_lag[:, 1 + j_b] + d_b

        full_hist = z(self.b, self.w + 1, self.c + self.m, F_REC)
        for k in range(self.w + 1):
            y_k = 0.8 * self.z_trace[:, :, self._buf_pad + k - 1] + 0.2 * self.z_trace[:, :, self._buf_pad + k - 2]
            q_p = self.q_trace[:, :, self._buf_pad + k - 1]
            q_p2 = self.q_trace[:, :, self._buf_pad + k - 2]
            req_f = ((q_p - q_p2) / 0.20).clamp(-1.0, 1.0)
            d_k = self.d_stream[:, self._buf_pad + k]
            full_hist[:, k, : self.c_ctrl, 0] = y_k
            full_hist[:, k, : self.c_ctrl, 1] = 1.0
            full_hist[:, k, self.c_ctrl, 0] = d_k
            full_hist[:, k, self.c_ctrl, 1] = 1.0
            full_hist[:, k, self.c_ctrl, 3] = d_k
            full_hist[:, k, self.c :, 0] = q_p
            full_hist[:, k, self.c :, 1] = 1.0
            full_hist[:, k, self.c :, 3] = req_f
            full_hist[:, k, self.c :, 5] = 1.0
            full_hist[:, k, self.c :, 7] = 1.0
            full_hist[:, k, self.c :, 8] = 1.0
            full_hist[:, k, self.c :, 9] = 1.0

        self.q = self.q_trace[:, :, self._buf_pad + self.w - 1].clone()
        self.snap = full_hist[:, -1].clone()
        self.started_in_band = (self.snap[:, : self.c_ctrl, 0].abs() <= 0.02 + 1e-7).all(dim=1)
        self.time = 0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.mob = torch.ones((self.b, self.m), device=dev, dtype=torch.float32)
        self.last_max_viol = z(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = z(self.b)
        self.last_new_process_trip = z(self.b)
        self.last_new_numeric_fail = z(self.b)
        self.last_new_auth_exit = z(self.b)
        self.last_raw_op_cost = z(self.b)
        self.last_post_event_cost = z(self.b)
        self.last_spec_in_band_frac = z(self.b) + 1.0
        self.last_spec_all_in_band = z(self.b) + 1.0
        self.archive: Optional[torch.Tensor] = None
        if k_arc > 0:
            chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = full_hist[:, -win - 1 :].clone()
        else:
            self.hist = full_hist.clone()

    def fork(self, groups: int) -> None:
        _fork_env(self, groups)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32).clamp(-1.0, 1.0)
        prev_dead = self.dead
        live = (~prev_dead).float()
        abs_k = self.w + self.time
        n_cur = self.q.shape[0]
        ar = torch.arange(n_cur, device=act.device)
        q0 = self.q
        req = act * live[:, None] * self.mob
        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        travel = (self.q - q0).abs()
        self.q_trace[:, :, self._buf_pad + abs_k] = self.q

        q_lag = self.q_trace[:, :, self._buf_pad + abs_k - 2]
        d_hdr = self.d_stream[:, self._buf_pad + abs_k - 2]
        z0 = q_lag[:, 0] + (self.g_br_to_hdr * q_lag[:, 1:]).sum(dim=1) + self.f_dv_to_hdr * d_hdr
        self.z_trace[:, 0, self._buf_pad + abs_k] = z0
        for j_b in range(self.n_branches):
            d_b = self.d_stream[ar, self._buf_pad + abs_k - self.branch_lags[:, j_b]]
            self.z_trace[:, 1 + j_b, self._buf_pad + abs_k] = q_lag[:, 1 + j_b] + d_b

        y_next = 0.8 * self.z_trace[:, :, self._buf_pad + abs_k] + 0.2 * self.z_trace[:, :, self._buf_pad + abs_k - 1]
        tol = self.spec[:, : self.c_ctrl, 2]
        oob_excess = (y_next.abs() - tol).relu()
        oob_any = (y_next.abs() > tol + 1e-7).any(dim=1)
        peak_viol = (y_next.abs() - 1.0).relu().amax(dim=1)
        any_trip = (y_next.abs() > 2.0).any(dim=1)
        # Per-CV strict delivery surcharge applies ONLY to designated strict CVs (`spec_cv[..., 6] == 1.0`)
        # when the unit is identifiable and arrived in-band at handover (#482/#488). Soft CVs retain
        # normal tracking/OOB/hard-limit loss; product-band excursion never escalates into a plant trip.
        enforced_cv = self.strict_delivery_cv & (self.has_archive_pulse & self.started_in_band)[:, None]
        has_strict_cv = enforced_cv.any(dim=1).float()
        enforced_f = enforced_cv.float()
        strict_denom = enforced_f.sum(dim=1).clamp_min(1.0)
        strict_oob_any = ((y_next.abs() > tol + 1e-7) & enforced_cv).any(dim=1).float()
        strict_oob_ex = oob_excess * enforced_f
        strict_pen = has_strict_cv * (
            0.04 * strict_oob_any
            + 20.0 * strict_oob_ex.sum(dim=1) / strict_denom
            + 200.0 * strict_oob_ex.square().sum(dim=1) / strict_denom
        )
        op_term = (
            y_next.square().mean(dim=1)
            + 4.0 * oob_excess.square().mean(dim=1)
            + 4.0 * peak_viol.square()
            + strict_pen
            + 0.02 * (travel / self.rate).square().mean(dim=1)
            + 0.01 * (travel / self.rate).mean(dim=1)
        ) * live
        num_fail_now = ~torch.isfinite(op_term)
        bad_all = any_trip | num_fail_now
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        self.last_new_process_trip = (any_trip & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(live)
        self.last_raw_op_cost = torch.nan_to_num(op_term, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        self.last_post_event_cost = 0.5 * newtrip.float() + self.dead.float() * 3.0
        cost = op_term + 0.5 * newtrip.float() + self.dead.float() * 3.0

        self.time += 1
        nxt_k = self.w + self.time
        d_nxt = self.d_stream[:, self._buf_pad + nxt_k]
        self.snap[:, : self.c_ctrl, 0] = y_next
        self.snap[:, : self.c_ctrl, 1] = 1.0
        self.snap[:, self.c_ctrl, 0] = d_nxt
        self.snap[:, self.c_ctrl, 1] = 1.0
        self.snap[:, self.c_ctrl, 3] = d_nxt
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 1] = 1.0
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 5] = 1.0
        self.snap[:, self.c :, 7] = 1.0
        self.snap[:, self.c :, 8] = self.mob
        self.snap[:, self.c :, 9] = 1.0

        spec_ok = y_next.abs() <= tol
        self.last_spec_in_band_frac = spec_ok.float().mean(dim=1) * live
        self.last_spec_all_in_band = spec_ok.all(dim=1).float() * live
        metrics = torch.stack(
            (
                y_next.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                self.last_spec_all_in_band,
                travel.sum(dim=1) * live,
            ),
            dim=1,
        )
        return cost, metrics


def _sample_v42_full(
    rng: random.Random,
    progress: float,
    env_seed: int,
    shapes_mode: str,
    *,
    mech_pool: tuple[str, ...] = HFLASH_PRETRAIN_PLANTS,
) -> dict[str, Any]:
    """Sample one ticket from Mercy's full 6-slice industrial training distribution (`v42_full`):

      20% Single-loop & basic control (`PhysicalField` 1x1..2x2, randomized u_eq)
      20% Arbitrary-dim MIMO & coupling (`PhysicalField` 4x3..48x20, randomized u_eq)
      25% Compositional mechanistic (16% across all 5 families) + Hflash mechanistic ODE/DAE (9%)
      15% Direct-vs-SP & field anomalies (`PhysicalField` cascade/outage/stiction/zoh_quant/delayed_lab)
      10% Economic dispatch, changeover, inventory & delayed quality (`PhysicalField` + `quality_inv` + `parallel_utility`)
      10% Low-info, causal-confounding, wrong-archive & boundary-quiet drills (`wrong_archive_prob=0.25`)
    """
    u_cat = rng.random()

    # Slice 1 (20%): Single-loop & basic control
    if u_cat < 0.20:
        c, m = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2)), weights=(0.48, 0.14, 0.14, 0.24), k=1)[0]
        reg = rng.choices(
            ("ordinary", "slow", "long_deadtime", "long_deadtime_64", "inverse", "inventory", "multi_rate"),
            weights=(0.22, 0.14, 0.13, 0.12, 0.13, 0.13, 0.13),
            k=1,
        )[0]
        hist = rng.choices(HISTORIES, weights=(0.52, 0.06, 0.20, 0.07, 0.15), k=1)[0]
        return dict(
            family="physical_field",
            category="single_loop",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            randomize_u_eq=True,
            wrong_archive_prob=0.0,
            seed=env_seed,
        )

    # Slice 2 (20%): Arbitrary-dim MIMO & coupling
    if u_cat < 0.40:
        if shapes_mode == "micro":
            c, m = rng.choices(((2, 2), (4, 3)), weights=(0.45, 0.55), k=1)[0]
        else:
            c, m = rng.choices(
                ((4, 3), (8, 5), (12, 5), (24, 10), (48, 20)),
                weights=(0.24, 0.24, 0.22, 0.18, 0.12),
                k=1,
            )[0]
        reg = rng.choices(
            ("coupled", "correlated", "shift", "zone", "outage", "ordinary", "slow"),
            weights=(0.20, 0.13, 0.18, 0.15, 0.13, 0.12, 0.09),
            k=1,
        )[0]
        hist = rng.choices(HISTORIES, weights=(0.48, 0.06, 0.16, 0.14, 0.16), k=1)[0]
        return dict(
            family="physical_field",
            category="mimo",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress, blind_boost=True),
            history=hist,
            randomize_u_eq=True,
            wrong_archive_prob=0.0,
            seed=env_seed,
        )

    # Slice 3 (25%): Compositional mechanistic (16%) + Hflash pretrain_suite ODEs (9%)
    if u_cat < 0.56:
        fam = rng.choices(
            COMPOSITIONAL_FAMILIES,
            weights=(0.24, 0.20, 0.20, 0.18, 0.18),
            k=1,
        )[0]
        z_choices = (2, 3) if shapes_mode == "micro" else TRAIN_NET_Z
        z = rng.choice(z_choices)
        return _make_compositional_ticket(
            rng, fam, z, progress, env_seed, category="compositional", stress_prob=0.50
        )

    if u_cat < 0.65:
        if shapes_mode == "micro":
            pool_names = tuple(p for p in mech_pool if HFLASH_PRETRAIN_DIMS[p][1] <= 6)
            if not pool_names:
                pool_names = mech_pool
        else:
            pool_names = mech_pool
        plant_name = rng.choice(pool_names)
        assert plant_name in _HFLASH_PRETRAIN_SET and plant_name not in FROZEN_EVAL_PLANTS
        c, m = HFLASH_PRETRAIN_DIMS[plant_name]
        hist = rng.choices(("mixed", "random", "pi", "quiet"), weights=(0.55, 0.20, 0.15, 0.10), k=1)[0]
        return dict(
            family="hflash_mech",
            category="hflash_mech",
            plant_name=plant_name,
            c=c,
            m=m,
            regime=f"hflash_{plant_name}",
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )

    # Slice 4 (15%): Direct-vs-SP & field anomalies
    if u_cat < 0.80:
        if shapes_mode == "micro":
            c, m = rng.choices(
                ((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)),
                weights=(0.22, 0.12, 0.12, 0.27, 0.27),
                k=1,
            )[0]
        else:
            c, m = rng.choices(
                ((1, 1), (2, 1), (1, 2), (2, 2), (4, 3), (8, 5)),
                weights=(0.18, 0.10, 0.10, 0.22, 0.22, 0.18),
                k=1,
            )[0]
        reg = rng.choices(
            ("cascade", "outage", "stiction", "zoh_quant", "delayed_lab", "nonlinear"),
            weights=(0.22, 0.18, 0.18, 0.16, 0.16, 0.10),
            k=1,
        )[0]
        hist = rng.choices(HISTORIES, weights=(0.40, 0.06, 0.20, 0.08, 0.26), k=1)[0]
        return dict(
            family="physical_field",
            category="direct_sp_anomaly",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress, blind_boost=True),
            history=hist,
            randomize_u_eq=True,
            wrong_archive_prob=0.0,
            seed=env_seed,
        )

    # Slice 5 (10%): Economic dispatch, changeover, inventory & delayed quality
    if u_cat < 0.90:
        if rng.random() < 0.60:
            if shapes_mode == "micro":
                c, m = rng.choices(((2, 1), (2, 2), (4, 3)), weights=(0.20, 0.40, 0.40), k=1)[0]
            else:
                c, m = rng.choices(
                    ((2, 1), (2, 2), (4, 3), (8, 5), (12, 5)),
                    weights=(0.14, 0.24, 0.26, 0.20, 0.16),
                    k=1,
                )[0]
            reg = rng.choices(
                ("econ_dispatch", "shift", "zone", "inventory"),
                weights=(0.40, 0.20, 0.20, 0.20),
                k=1,
            )[0]
            hist = rng.choices(HISTORIES, weights=(0.48, 0.06, 0.22, 0.10, 0.14), k=1)[0]
            return dict(
                family="physical_field",
                category="econ_quality",
                c=c,
                m=m,
                regime=reg,
                prior=_choose_prior(rng, progress),
                history=hist,
                randomize_u_eq=True,
                wrong_archive_prob=0.0,
                econ_pricing=(reg == "econ_dispatch"),
                seed=env_seed,
            )
        fam = rng.choice(("quality_inv", "parallel_utility"))
        z_choices = (2, 3) if shapes_mode == "micro" else TRAIN_NET_Z
        z = rng.choice(z_choices)
        return _make_compositional_ticket(
            rng, fam, z, progress, env_seed, category="econ_quality", stress_prob=0.45
        )

    # Slice 6 (10%): Low-info, causal-confounding, wrong-archive & boundary-quiet drills
    c, m = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)), weights=(0.36, 0.12, 0.12, 0.22, 0.18), k=1)[0]
    drill = rng.choices(("quiet", "boundary_quiet", "confound", "low_info"), weights=(0.22, 0.28, 0.30, 0.20), k=1)[0]
    if drill == "quiet":
        reg, hist, prior = "quiet", "quiet", _choose_prior(rng, progress)
    elif drill == "boundary_quiet":
        reg, hist, prior = "boundary_quiet", "quiet", _choose_prior(rng, progress)
    elif drill == "confound":
        reg = rng.choice(("ordinary", "coupled", "slow", "inverse"))
        hist = "confounded_pi"
        prior = _choose_prior(rng, progress, blind_boost=True)
    else:
        reg, hist, prior = "ordinary", "quiet", "none"
    return dict(
        family="physical_field",
        category="calm_confound",
        c=c,
        m=m,
        regime=reg,
        prior=prior,
        history=hist,
        randomize_u_eq=True,
        wrong_archive_prob=0.25,
        seed=env_seed,
    )


_V46_HFLASH100_PROFILES: tuple[str, ...] = ("v46_hflash100",)
_V46_HARD_MECH_PLANTS: frozenset[str] = frozenset(
    {
        "heat_rxn",
        "multidelay_col",
        "exothermic_cstr_direct",
        "plantwide_dual_train",
        "district_cooling_6z",
        "column",
        "ph",
        "petlyuk_dwcol",
    }
)
_V45_CONTROL_PROFILES: tuple[str, ...] = (
    "v45_control",
    "v45_control_high16",
    "v45_control_34only",
    "v45_control_base16",
)
_V45_ABLATE_PROFILES: tuple[str, ...] = (
    "v45_ablate_00",
    "v45_ablate_01",
    "v45_ablate_10",
    "v45_ablate_11",
)
_V45_ALL_PROFILES: tuple[str, ...] = (
    _V46_HFLASH100_PROFILES + ("v45_universal",) + _V45_CONTROL_PROFILES + _V45_ABLATE_PROFILES
)


def profile_catalog_spec(mix_profile: str) -> dict[str, Any]:
    """Return the declarative catalog-coverage specification for a training mix profile (#552).

    Main profiles cover all 34 eligible Hflash split='train' mechanistic plants and all 14 linear
    families; `v46_hflash100` runs 100% on canonical Hflash `ProcessBatch` (zero bolted-on envs).
    """
    prof = str(mix_profile)
    if prof == "v46_hflash100":
        return dict(
            mix_profile=prof,
            profile_version="v46_hflash100/v1-pure-processbatch-100pct",
            excluded_mech=(),
            excluded_linear=(),
            exclusion_reason="",
            require_full_mech=True,
            require_full_linear=True,
            pure_processbatch=True,
            nominal_hflash_linear_share=0.48,
            nominal_hflash_mech_share=0.40,
            nominal_hflash_comp_share=0.12,
        )
    if prof == "v45_control":
        return dict(
            mix_profile=prof,
            profile_version="v45_control/v2-hflash74-mech34",
            excluded_mech=(),
            excluded_linear=(),
            exclusion_reason="",
            require_full_mech=True,
            require_full_linear=True,
            nominal_hflash_linear_share=0.38,
            nominal_hflash_mech_share=0.36,
        )
    if prof == "v45_control_high16":
        return dict(
            mix_profile=prof,
            profile_version="v45_control_high16/v1-ablate-hflash74-mech16",
            excluded_mech=HFLASH_MECH_DEV_IN_DIST_PLANTS,
            excluded_linear=(),
            exclusion_reason=(
                "Issue #552 2x2 paired attribution cell (high-share, legacy pretrain_suite-16 pool): "
                "excludes the 18 core/modern train plants to isolate Hflash share expansion from plant coverage."
            ),
            require_full_mech=False,
            require_full_linear=True,
            nominal_hflash_linear_share=0.38,
            nominal_hflash_mech_share=0.36,
        )
    if prof == "v45_control_34only":
        return dict(
            mix_profile=prof,
            profile_version="v45_control_34only/v1-ablate-legacyshare-mech34",
            excluded_mech=(),
            excluded_linear=(),
            exclusion_reason="",
            require_full_mech=True,
            require_full_linear=True,
            nominal_hflash_linear_share=0.156,
            nominal_hflash_mech_share=0.0702,
        )
    if prof == "v45_control_base16":
        return dict(
            mix_profile=prof,
            profile_version="v45_control_base16/v1-ablate-legacyshare-mech16",
            excluded_mech=HFLASH_MECH_DEV_IN_DIST_PLANTS,
            excluded_linear=(),
            exclusion_reason=(
                "Issue #552 2x2 paired attribution cell (legacy-share, legacy pretrain_suite-16 pool): "
                "excludes the 18 core/modern train plants to reproduce legacy share without econ_dispatch drift."
            ),
            require_full_mech=False,
            require_full_linear=True,
            nominal_hflash_linear_share=0.156,
            nominal_hflash_mech_share=0.0702,
        )
    if prof == "v45_universal":
        return dict(
            mix_profile=prof,
            profile_version="v45_universal/v2-mech34",
            excluded_mech=(),
            excluded_linear=(),
            exclusion_reason="",
            require_full_mech=True,
            require_full_linear=True,
            nominal_hflash_linear_share=0.156,
            nominal_hflash_mech_share=0.0702,
        )
    if prof in ("v45_ablate_00", "v45_ablate_01"):
        return dict(
            mix_profile=prof,
            profile_version=f"{prof}/v2-mech34",
            excluded_mech=(),
            excluded_linear=tuple(HFLASH_LINEAR_FAMILIES),
            exclusion_reason="Issue #502 2x2 causal ablation cell with Hflash linear axis disabled.",
            require_full_mech=True,
            require_full_linear=False,
            nominal_hflash_linear_share=0.0,
            nominal_hflash_mech_share=0.0702,
        )
    if prof in ("v45_ablate_10", "v45_ablate_11"):
        return dict(
            mix_profile=prof,
            profile_version=f"{prof}/v2-mech34",
            excluded_mech=(),
            excluded_linear=ABLATE_HOLDOUT_LINEAR_FAMILIES,
            exclusion_reason=(
                "Issue #502 2x2 causal ablation cell holding out 3 linear mother families "
                "for unseen mother-family generalization audit."
            ),
            require_full_mech=True,
            require_full_linear=False,
            nominal_hflash_linear_share=0.156,
            nominal_hflash_mech_share=0.0702,
        )
    if prof in ("v42_full", "v43_ff", "v44_ff_order"):
        return dict(
            mix_profile=prof,
            profile_version=f"{prof}/v2-mech34",
            excluded_mech=(),
            excluded_linear=tuple(HFLASH_LINEAR_FAMILIES),
            exclusion_reason="Legacy pre-v4.5 profile without Hflash linear MIMO slice.",
            require_full_mech=True,
            require_full_linear=False,
            nominal_hflash_linear_share=0.0,
            nominal_hflash_mech_share=0.09 if prof == "v42_full" else 0.0702,
        )
    if prof in ("v4_balanced", "synth_only", "field_only"):
        return dict(
            mix_profile=prof,
            profile_version=f"{prof}/v1-synthetic",
            excluded_mech=HFLASH_TRAIN_MECH_PLANTS,
            excluded_linear=tuple(HFLASH_LINEAR_FAMILIES),
            exclusion_reason="Legacy synthetic-only profile without Hflash native arenas.",
            require_full_mech=False,
            require_full_linear=False,
            nominal_hflash_linear_share=0.0,
            nominal_hflash_mech_share=0.0,
        )
    raise ValueError(f"Unsupported mix_profile: {mix_profile!r}")


def _build_v46_work_order_cfg(
    *,
    partition_family: str,
    partition_topology: str,
    quiet: bool,
    seed: int,
    step: int,
) -> dict[str, Any]:
    """Build a declarative, JSON-serializable `WorkOrderRecipe` dict for `v46_hflash100` (#558).

    Partitioned by `(partition_family, partition_topology)` first, capability-driven across
    `direct_actuator` / `built_in_sp` / `outer_pi_sp` / `mixed`, and enforces bumpless quiet
    zero-drift (`auth_event_prob=0.0`, `delay=0`, `period=1`) whenever `quiet=True`.
    Uses an isolated deterministic sub-RNG so upstream ticket selection draws stay bit-identical.
    """
    if quiet:
        return dict(
            partition_family=str(partition_family),
            partition_topology=str(partition_topology),
            split="train",
            wiring_modes=["all_direct", "all_sp", "mixed_direct_sp"],
            period_ticks_choices=[1],
            delay_ticks_choices=[0],
            in_flight_policies=["ordered_pipelined"],
            zero_delta_policy="no_send",
            ti_mult_range=[1.0, 1.0],
            kp_gain_frac_range=[0.35, 0.55],
            auth_event_prob=0.0,
            auth_loss_dur_s_range=[30.0, 90.0],
            slow_sensor_prob=0.0,
            slow_sensor_period_s_range=[30.0, 120.0],
            readback_modes=["normal"],
            readback_delay_ticks_choices=[1],
            readback_stale_period_ticks=0,
            expose_role_to_policy=True,
        )
    rng_wo = random.Random(
        ((int(seed) * 0x9E3779B97F4A7C15) ^ (int(step) * 0xBF58476D1CE4E5B9) ^ 0x558A1001)
        & ((1 << 63) - 1)
    )
    period_choices = rng_wo.choices(([1], [1, 2], [1, 2, 4]), weights=(0.40, 0.35, 0.25), k=1)[0]
    delay_choices = rng_wo.choices(([0], [0, 1], [0, 1, 2]), weights=(0.40, 0.35, 0.25), k=1)[0]
    return dict(
        partition_family=str(partition_family),
        partition_topology=str(partition_topology),
        split="train",
        wiring_modes=["all_direct", "all_sp", "mixed_direct_sp"],
        period_ticks_choices=list(period_choices),
        delay_ticks_choices=list(delay_choices),
        in_flight_policies=["ordered_pipelined", "single_in_flight"],
        zero_delta_policy="no_send",
        ti_mult_range=[0.7, 1.6],
        kp_gain_frac_range=[0.30, 0.55],
        auth_event_prob=0.20,
        auth_loss_dur_s_range=[20.0, 60.0],
        slow_sensor_prob=0.15,
        slow_sensor_period_s_range=[20.0, 80.0],
        readback_modes=["normal", "none", "stale", "delayed"],
        readback_delay_ticks_choices=[1, 2, 3],
        readback_stale_period_ticks=0,
        expose_role_to_policy=True,
    )


def sample_ticket(
    seed: int,
    step: int,
    iters: int,
    shapes_mode: str = "mixed",
    mix_profile: str = "v4_balanced",
    fixed: str = "",
) -> tuple[dict[str, Any], int]:
    """Deterministically sample a training ticket and exploration noise seed.

    Enforces hard train/OOD, zero-leakage, and seed-band isolation:
        - `desc["seed"]` and `action_seed` are strictly in `[M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX]`.
        - Compositional networks ONLY sample `z in (2,3,4,5)` and
          `topology in ('line', 'ring', 'star', 'islands')` (NEVER `tree`, NEVER `z >= 6`).
        - `hflash_mech` ONLY samples eligible Hflash `split="train"` plants (NEVER frozen eval plants or aliases).
        - Never samples held-out evaluation families (`IndependentTanks`, `PairRig`).
    """
    if shapes_mode not in ("micro", "mixed", "siso"):
        raise ValueError(f"Unsupported shapes_mode: {shapes_mode!r}")
    if mix_profile not in ("v4_balanced", "v42_full", "v43_ff", "v44_ff_order", "synth_only", "field_only") + _V45_ALL_PROFILES:
        raise ValueError(f"Unsupported mix_profile: {mix_profile!r}")

    rng = random.Random(int(seed) * 1_000_003 + int(step))
    progress = float(step) / float(max(1, int(iters)))
    env_seed = rng.randint(M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX)
    action_seed = rng.randint(M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX)

    # Fixed-shape debug / compile mode.
    if fixed:
        if fixed == "cross_loop" or fixed.startswith("cross_loop:"):
            n_br = 2
            if ":" in fixed:
                n_br = int(fixed.split(":", 1)[1])
            desc = dict(
                family="cross_loop_header",
                category="cross_loop_header",
                c=2 + n_br,
                n_branches=n_br,
                m=1 + n_br,
                regime="cross_loop_sparse",
                work_order="soft_tradeoff" if mix_profile in _V45_CONTROL_PROFILES else "mixed",
                prior="full",
                history="randomized_branch_archive",
                seed=env_seed,
            )
            return desc, action_seed
        if fixed == "archive_order" or fixed.startswith("archive_order:"):
            c_ctrl, n_dv, m = 1, 1, 1
            if ":" in fixed:
                parts = fixed.split(":")[1:]
                if len(parts) >= 1 and "x" in parts[0]:
                    c_s, m_s = parts[0].split("x", 1)
                    c_ctrl, m = int(c_s), int(m_s)
                if len(parts) >= 2:
                    n_dv = int(parts[1])
            desc = dict(
                family="archive_order_shift",
                category="archive_order_shift",
                c=c_ctrl + n_dv,
                c_ctrl=c_ctrl,
                n_dv=n_dv,
                m=m,
                regime="archive_order_mixed",
                prior=_choose_prior(rng, progress),
                history="randomized_regime_probes",
                seed=env_seed,
            )
            return desc, action_seed
        if fixed == "ff_timing" or fixed.startswith("ff_timing:"):
            c_ctrl, n_dv, m = 1, 1, 1
            if ":" in fixed:
                parts = fixed.split(":")[1:]
                if len(parts) >= 1 and "x" in parts[0]:
                    c_s, m_s = parts[0].split("x", 1)
                    c_ctrl, m = int(c_s), int(m_s)
                if len(parts) >= 2:
                    n_dv = int(parts[1])
            desc = dict(
                family="feedforward_timing",
                category="feedforward_timing",
                c=c_ctrl + n_dv,
                c_ctrl=c_ctrl,
                n_dv=n_dv,
                m=m,
                regime="ff_timing_mixed",
                prior=_choose_prior(rng, progress),
                history="randomized_probes",
                seed=env_seed,
            )
            return desc, action_seed
        if ":" in fixed:
            fam, arg_str = fixed.split(":", 1)
            if fam == "hflash_linear":
                c_s, m_s = arg_str.strip().lower().split("x", 1)
                c, m = int(c_s), int(m_s)
                desc = dict(
                    family="hflash_linear",
                    category="hflash_linear",
                    c=c,
                    m=m,
                    regime=f"hflash_linear_{c}x{m}",
                    prior=_choose_prior(rng, progress),
                    history="cold_start",
                    seed=env_seed,
                )
                if mix_profile == "v46_hflash100":
                    desc["independent_readback"] = True
                    desc["independent_readback_modes"] = ["normal", "none", "stale", "delayed"]
                    desc["work_order_cfg"] = _build_v46_work_order_cfg(
                        partition_family="linear:mix",
                        partition_topology=f"{c}x{m}",
                        quiet=False,
                        seed=seed,
                        step=step,
                    )
                return desc, action_seed
            if fam == "hflash":
                plant_name = arg_str.strip()
                _assert_not_frozen_mech_token(plant_name)
                if plant_name in FROZEN_EVAL_PLANTS or plant_name not in _HFLASH_PRETRAIN_SET:
                    raise ValueError(f"Forbidden or unknown fixed hflash plant: {plant_name!r}")
                c, m = HFLASH_PRETRAIN_DIMS[plant_name]
                desc = dict(
                    family="hflash_mech",
                    category="hflash_mech",
                    plant_name=plant_name,
                    c=c,
                    m=m,
                    regime=f"hflash_{plant_name}",
                    prior=_choose_prior(rng, progress),
                    history="mixed",
                    seed=env_seed,
                )
                if mix_profile == "v46_hflash100":
                    desc["work_order_cfg"] = _build_v46_work_order_cfg(
                        partition_family=f"mech:{plant_name}",
                        partition_topology=f"{c}x{m}",
                        quiet=False,
                        seed=seed,
                        step=step,
                    )
                return desc, action_seed
            z = int(arg_str)
            if fam not in COMPOSITIONAL_FAMILIES:
                raise ValueError(f"Unsupported fixed family: {fixed!r}")
            desc = _make_compositional_ticket(rng, fam, z, progress, env_seed)
            return desc, action_seed
        c_str, m_str = fixed.lower().split("x", 1)
        c, m = int(c_str), int(m_str)
        if mix_profile == "v46_hflash100":
            desc = dict(
                family="hflash_linear",
                category="hflash_linear",
                c=c,
                m=m,
                regime=f"hflash_linear_{c}x{m}",
                prior=_choose_prior(rng, progress),
                history=("cold_start" if rng.random() < 0.38 else "mixed"),
                exclude_families=(),
                independent_readback=True,
                independent_readback_modes=["normal", "none", "stale", "delayed"],
                work_order_cfg=_build_v46_work_order_cfg(
                    partition_family="linear:mix",
                    partition_topology=f"{c}x{m}",
                    quiet=False,
                    seed=seed,
                    step=step,
                ),
                seed=env_seed,
            )
            return desc, action_seed
        use_phys = mix_profile == "v42_full"
        reg = rng.choice(PHYSICAL_REGIMES if use_phys else REGIMES)
        hist = "quiet" if reg in ("quiet", "boundary_quiet") else rng.choices(
            HISTORIES, weights=(0.52, 0.08, 0.16, 0.08, 0.16), k=1
        )[0]
        desc = dict(
            family="physical_field" if use_phys else "field",
            category="single_loop" if (c <= 2 and m <= 2) else "mimo",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        if use_phys:
            desc["randomize_u_eq"] = True
        return desc, action_seed

    # -----------------------------------------------------------------------
    # 100% Canonical Hflash (`ProcessBatch`) mainline profile (`v46_hflash100`):
    # ZERO bolted-on external envs (no PhysicalField, no legacy Field, no FeedforwardTimingEnv,
    # no ArchiveOrderShiftEnv, no CrossLoopHeaderEnv, no off-ProcessBatch compositional nets).
    #   48% HflashLinearArena (all 14 linear MIMO families 1x1..48x20 + native quiet/boundary_quiet,
    #       confounded_pi, dv_sens_delay ff_timing, sparse_header & archive_regime_shift)
    #   40% HflashMechArena (ALL 34 split="train" ODE/DAE plants + quiet/confounded_pi/archive_shift)
    #   12% HflashCompositionalArena (5 variable-topology pure-control conservation ODE networks
    #       compiled natively into ProcessBatch via build_compositional_batch)
    # -----------------------------------------------------------------------
    if mix_profile == "v46_hflash100":
        rng_u = random.Random(int(seed) * 73856093 + int(step) * 19349663 + 0x46100F1A)
        u_main = rng.random()
        cold_u = rng_u.random()

        if shapes_mode == "siso":
            c_s, m_s = rng.choices(((1, 1), (2, 1)), weights=(0.65, 0.35), k=1)[0]
            s_mode = rng.choices(("broad", "quiet", "confounded_pi", "ff_timing"), weights=(0.55, 0.15, 0.15, 0.15), k=1)[0]
            if s_mode == "quiet":
                is_bq = rng.random() < 0.50
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear_quiet",
                        c=c_s,
                        m=m_s,
                        linear_family=("boundary_park" if is_bq else None),
                        quiet=True,
                        regime=("hflash_boundary_quiet" if is_bq else "hflash_quiet"),
                        prior=_choose_prior(rng, progress),
                        history="quiet",
                        mask_history=False,
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family=("linear:boundary_park" if is_bq else "linear:quiet"),
                            partition_topology=f"{c_s}x{m_s}",
                            quiet=True,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            if s_mode == "ff_timing":
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear_ff_timing",
                        c=2,
                        m=1,
                        dv_sens_delay_max=8,
                        family_opts={"ff_timing": True},
                        regime="hflash_ff_timing_2x1",
                        prior=_choose_prior(rng, progress),
                        history="mixed",
                        mask_history=False,
                        wrong_archive_prob=0.10,
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal", "none", "stale", "delayed"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family="linear:ff_timing",
                            partition_topology="2x1",
                            quiet=False,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            hist_s = "confounded_pi" if s_mode == "confounded_pi" else ("cold_start" if cold_u < 0.30 else "mixed")
            return (
                dict(
                    family="hflash_linear",
                    category="hflash_linear",
                    c=c_s,
                    m=m_s,
                    regime=f"hflash_linear_{c_s}x{m_s}",
                    prior=_choose_prior(rng, progress, blind_boost=(s_mode == "confounded_pi")),
                    history=hist_s,
                    mask_history=(hist_s == "mixed" and 0.30 <= cold_u < 0.55),
                    wrong_archive_prob=(0.20 if s_mode == "confounded_pi" else 0.10),
                    exclude_families=(),
                    independent_readback=True,
                    independent_readback_modes=["normal", "none", "stale", "delayed"],
                    work_order_cfg=_build_v46_work_order_cfg(
                        partition_family=f"linear:{s_mode}",
                        partition_topology=f"{c_s}x{m_s}",
                        quiet=False,
                        seed=seed,
                        step=step,
                    ),
                    seed=env_seed,
                ),
                action_seed,
            )

        # 1) 48% HflashLinearArena (all 14 linear MIMO families + native absorbed mechanisms)
        if u_main < 0.48:
            u_lin = u_main / 0.48
            if u_lin < (30.0 / 48.0):
                if shapes_mode == "micro":
                    c_lin, m_lin = rng.choices(
                        ((1, 1), (2, 1), (2, 2), (4, 2), (6, 3), (8, 4)),
                        weights=(0.14, 0.10, 0.14, 0.24, 0.22, 0.16),
                        k=1,
                    )[0]
                else:
                    lin_shapes = (
                        (1, 1), (2, 1), (2, 2), (4, 2), (6, 3), (8, 4), (9, 4),
                        (12, 5), (12, 6), (16, 7), (20, 8), (24, 10), (32, 14), (48, 20),
                    )
                    lg = 0.4 + 0.6 * progress
                    lin_weights = (
                        0.05, 0.04, 0.05, 0.06, 0.08, 0.08, 0.07,
                        0.15, 0.09, 0.09, 0.07, 0.15 * lg, 0.09 * lg, 0.11 * lg,
                    )
                    c_lin, m_lin = rng.choices(lin_shapes, weights=lin_weights, k=1)[0]
                lin_prior = rng.choices(("none", "primary_only", "mixed", "full"), weights=(0.36, 0.24, 0.20, 0.20), k=1)[0]
                if cold_u < 0.38:
                    lin_hist, lin_mask = "cold_start", False
                elif cold_u < 0.60:
                    lin_hist, lin_mask = "mixed", True
                elif cold_u < 0.72:
                    lin_hist, lin_mask = "confounded_pi", False
                else:
                    lin_hist, lin_mask = "mixed", False
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear",
                        c=c_lin,
                        m=m_lin,
                        regime=f"hflash_linear_{c_lin}x{m_lin}",
                        prior=lin_prior,
                        history=lin_hist,
                        mask_history=lin_mask,
                        dv_sens_delay_max=(6 if rng_u.random() < 0.45 else 0),
                        wrong_archive_prob=(0.12 if (lin_hist != "cold_start" and not lin_mask) else 0.0),
                        archive_regime_shift=(lin_hist == "mixed" and not lin_mask and rng_u.random() < 0.18),
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal", "none", "stale", "delayed"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family="linear:mix",
                            partition_topology=f"{c_lin}x{m_lin}",
                            quiet=False,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            if u_lin < (36.0 / 48.0):
                # 6% native quiet & boundary_quiet on canonical ProcessBatch
                q_shapes = ((1, 1), (2, 1), (2, 2), (4, 2), (8, 4)) if shapes_mode == "micro" else ((1, 1), (2, 2), (4, 2), (8, 4), (12, 5), (24, 10))
                c_q, m_q = rng.choice(q_shapes)
                is_bq = rng.random() < 0.50
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear_quiet",
                        c=c_q,
                        m=m_q,
                        linear_family=("boundary_park" if is_bq else None),
                        quiet=True,
                        regime=(f"hflash_boundary_quiet_{c_q}x{m_q}" if is_bq else f"hflash_quiet_{c_q}x{m_q}"),
                        prior=_choose_prior(rng, progress),
                        history="quiet",
                        mask_history=False,
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family=("linear:boundary_park" if is_bq else "linear:quiet"),
                            partition_topology=f"{c_q}x{m_q}",
                            quiet=True,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            if u_lin < (40.0 / 48.0):
                # 4% native confounded_pi + wrong-archive interference on canonical ProcessBatch
                cf_shapes = ((1, 1), (2, 2), (4, 2), (6, 3)) if shapes_mode == "micro" else ((1, 1), (2, 2), (4, 2), (6, 3), (12, 5))
                c_cf, m_cf = rng.choice(cf_shapes)
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear_confound",
                        c=c_cf,
                        m=m_cf,
                        regime=f"hflash_confounded_pi_{c_cf}x{m_cf}",
                        prior=_choose_prior(rng, progress, blind_boost=True),
                        history="confounded_pi",
                        mask_history=False,
                        wrong_archive_prob=0.22,
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal", "none", "stale", "delayed"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family="linear:confound",
                            partition_topology=f"{c_cf}x{m_cf}",
                            quiet=False,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            if u_lin < (44.0 / 48.0):
                # 4% native measurable DV feedforward timing (all 6 strata via dv_sens_delay + P["dead"])
                ff_shapes = ((2, 1), (4, 2), (6, 3)) if shapes_mode == "micro" else ((2, 1), (4, 2), (6, 3), (12, 5))
                c_ff, m_ff = rng.choice(ff_shapes)
                return (
                    dict(
                        family="hflash_linear",
                        category="hflash_linear_ff_timing",
                        c=c_ff,
                        m=m_ff,
                        dv_sens_delay_max=8,
                        family_opts={"ff_timing": True},
                        regime=f"hflash_ff_timing_{c_ff}x{m_ff}",
                        prior=_choose_prior(rng, progress),
                        history="mixed",
                        mask_history=False,
                        wrong_archive_prob=0.10,
                        exclude_families=(),
                        independent_readback=True,
                        independent_readback_modes=["normal", "none", "stale", "delayed"],
                        work_order_cfg=_build_v46_work_order_cfg(
                            partition_family="linear:ff_timing",
                            partition_topology=f"{c_ff}x{m_ff}",
                            quiet=False,
                            seed=seed,
                            step=step,
                        ),
                        seed=env_seed,
                    ),
                    action_seed,
                )
            # 4% native sparse cross-loop header + multi-segment archive regime shift on ProcessBatch
            sh_shapes = ((4, 3), (6, 4)) if shapes_mode == "micro" else ((4, 3), (6, 4), (10, 5), (12, 5))
            c_sh, m_sh = rng.choice(sh_shapes)
            return (
                dict(
                    family="hflash_linear",
                    category="hflash_linear_sparse_header",
                    c=c_sh,
                    m=m_sh,
                    dv_sens_delay_max=6,
                    family_opts={"sparse_header": True},
                    regime=f"hflash_sparse_header_{c_sh}x{m_sh}",
                    prior=_choose_prior(rng, progress),
                    history="mixed",
                    mask_history=False,
                    archive_regime_shift=True,
                    wrong_archive_prob=0.15,
                    exclude_families=(),
                    independent_readback=True,
                    independent_readback_modes=["normal", "none", "stale", "delayed"],
                    work_order_cfg=_build_v46_work_order_cfg(
                        partition_family="linear:sparse_header",
                        partition_topology=f"{c_sh}x{m_sh}",
                        quiet=False,
                        seed=seed,
                        step=step,
                    ),
                    seed=env_seed,
                ),
                action_seed,
            )

        # 2) 40% HflashMechArena (ALL 34 split="train" ODE/DAE plants)
        if u_main < 0.88:
            mech_source = HFLASH_PRETRAIN_PLANTS
            if shapes_mode == "micro":
                pool_names = tuple(p for p in mech_source if HFLASH_PRETRAIN_DIMS[p][1] <= 6) or mech_source
            else:
                pool_names = mech_source
            mech_weights = [1.6 if p in _V46_HARD_MECH_PLANTS else 1.0 for p in pool_names]
            plant_name = rng.choices(pool_names, weights=mech_weights, k=1)[0]
            assert plant_name in _HFLASH_PRETRAIN_SET and plant_name not in FROZEN_EVAL_PLANTS
            c_m, m_m = HFLASH_PRETRAIN_DIMS[plant_name]
            hist = rng.choices(("mixed", "random", "pi", "confounded_pi", "quiet"), weights=(0.44, 0.16, 0.12, 0.16, 0.12), k=1)[0]
            is_q_mech = hist == "quiet"
            desc = dict(
                family="hflash_mech",
                category="hflash_mech",
                plant_name=plant_name,
                c=c_m,
                m=m_m,
                regime=f"hflash_{plant_name}",
                prior=_choose_prior(rng, progress, blind_boost=(hist == "confounded_pi")),
                history=hist,
                quiet=is_q_mech,
                dv_delay_max=8,
                wrong_archive_prob=(0.0 if is_q_mech else 0.10),
                archive_regime_shift=(not is_q_mech and hist != "confounded_pi" and rng_u.random() < 0.15),
                industrial_drift=(not is_q_mech and rng_u.random() < 0.45),
                work_order_cfg=_build_v46_work_order_cfg(
                    partition_family=f"mech:{plant_name}",
                    partition_topology=f"{c_m}x{m_m}",
                    quiet=is_q_mech,
                    seed=seed,
                    step=step,
                ),
                seed=env_seed,
            )
            if (not is_q_mech) and cold_u < 0.26:
                desc["history"] = "cold_start"
                desc["wrong_archive_prob"] = 0.0
                desc["archive_regime_shift"] = False
            elif (not is_q_mech) and cold_u < 0.40:
                desc["mask_history"] = True
                desc["wrong_archive_prob"] = 0.0
                desc["archive_regime_shift"] = False
            return desc, action_seed

        # 3) 12% HflashCompositionalArena (5 variable-topology pure-control ProcessBatch conservation networks)
        cfam = rng.choices(COMPOSITIONAL_MECH_FAMILIES, weights=(0.24, 0.20, 0.20, 0.18, 0.18), k=1)[0]
        topo = rng.choice(COMPOSITIONAL_TRAIN_TOPOLOGIES)
        z_c = rng.choice((2, 3) if shapes_mode == "micro" else COMPOSITIONAL_TRAIN_Z)
        c_cp, m_cp = compositional_mech_dims(cfam, z_c, topo)
        hist_c = rng.choices(("mixed", "confounded_pi", "quiet", "cold_start"), weights=(0.46, 0.18, 0.12, 0.24), k=1)[0]
        is_q_c = hist_c == "quiet"
        desc_c = dict(
            family="hflash_comp",
            category="hflash_comp",
            comp_family=cfam,
            topology=topo,
            z=z_c,
            c=c_cp,
            m=m_cp,
            regime=f"hflash_comp_{cfam}_{topo}_{z_c}z",
            prior=_choose_prior(rng, progress, blind_boost=(hist_c == "confounded_pi")),
            history=hist_c,
            quiet=is_q_c,
            dv_delay_max=8,
            wrong_archive_prob=(0.0 if (is_q_c or hist_c == "cold_start") else 0.10),
            archive_regime_shift=(not is_q_c and hist_c not in ("cold_start", "confounded_pi") and rng_u.random() < 0.15),
            industrial_drift=(not is_q_c and rng_u.random() < 0.40),
            work_order_cfg=_build_v46_work_order_cfg(
                partition_family=f"comp:{cfam}",
                partition_topology=f"{z_c}z_{topo}",
                quiet=is_q_c,
                seed=seed,
                step=step,
            ),
            seed=env_seed,
        )
        if hist_c not in ("quiet", "cold_start") and cold_u < 0.18:
            desc_c["mask_history"] = True
            desc_c["wrong_archive_prob"] = 0.0
            desc_c["archive_regime_shift"] = False
        return desc_c, action_seed

    # Dedicated Hflash-first pure-control distribution (`v45_control` and paired 16-plant cell `v45_control_high16`):
    # Makes Hflash native (14-family linear MIMO + mechanistic ODE/DAE plants) the primary training
    # backbone (74% total), while keeping compact pure-control drills (26%) and strictly eliminating
    # economic pricing & commercial work-order bloat:
    #   38% HflashLinearArena (14 linear MIMO families across 1x1..48x20, cold/masked/mixed history)
    #   36% HflashMechArena (ALL 34 split="train" ODE/DAE plants in `v45_control`; legacy 16 in `v45_control_high16`)
    #   10% Compositional conservation networks (pure control)
    #   10% PhysicalField single-loop / quiet / deadtime-64 / multi-rate / delayed-lab / confound drills
    #    6% Structural edge drills (2% feedforward_timing, 2% archive_order_shift, 2% cross_loop_header)
    if mix_profile in ("v45_control", "v45_control_high16") and shapes_mode != "siso":
        u_ctrl = rng.random()
        rng_c = random.Random(int(seed) * 73856093 + int(step) * 19349663 + 0x45C01D)
        cold_u = rng_c.random()

        # 1) 38% Hflash 14-family linear MIMO (full 1x1..48x20 scale spectrum)
        if u_ctrl < 0.38:
            if shapes_mode == "micro":
                c_lin, m_lin = rng.choices(
                    ((1, 1), (2, 1), (2, 2), (4, 2), (6, 3), (8, 4)),
                    weights=(0.14, 0.10, 0.14, 0.24, 0.22, 0.16),
                    k=1,
                )[0]
            else:
                lin_shapes = (
                    (1, 1),
                    (2, 1),
                    (2, 2),
                    (4, 2),
                    (6, 3),
                    (8, 4),
                    (9, 4),
                    (12, 5),
                    (12, 6),
                    (16, 7),
                    (20, 8),
                    (24, 10),
                    (32, 14),
                    (48, 20),
                )
                lg = 0.4 + 0.6 * progress
                lin_weights = (
                    0.05,
                    0.04,
                    0.05,
                    0.06,
                    0.08,
                    0.08,
                    0.07,
                    0.15,
                    0.09,
                    0.09,
                    0.07,
                    0.10 * lg,
                    0.06 * lg,
                    0.06 * lg,
                )
                c_lin, m_lin = rng.choices(lin_shapes, weights=lin_weights, k=1)[0]
            lin_prior = rng.choices(("none", "primary_only", "mixed", "full"), weights=(0.28, 0.28, 0.22, 0.22), k=1)[0]
            lin_hist = "cold_start" if cold_u < (1.0 / 3.0) else "mixed"
            lin_mask = (1.0 / 3.0) <= cold_u < (2.0 / 3.0)
            return (
                dict(
                    family="hflash_linear",
                    category="hflash_linear",
                    c=c_lin,
                    m=m_lin,
                    regime=f"hflash_linear_{c_lin}x{m_lin}",
                    prior=lin_prior,
                    history=lin_hist,
                    mask_history=lin_mask,
                    exclude_families=(),
                    seed=env_seed,
                ),
                action_seed,
            )

        # 2) 36% Hflash mechanistic ODE/DAE plants (all 34 in `v45_control`; legacy 16 in `v45_control_high16`)
        if u_ctrl < 0.74:
            mech_source = (
                HFLASH_PRETRAIN_ONLY_PLANTS
                if mix_profile == "v45_control_high16"
                else HFLASH_PRETRAIN_PLANTS
            )
            if shapes_mode == "micro":
                pool_names = tuple(p for p in mech_source if HFLASH_PRETRAIN_DIMS[p][1] <= 6)
                if not pool_names:
                    pool_names = mech_source
            else:
                pool_names = mech_source
            plant_name = rng.choice(pool_names)
            assert plant_name in _HFLASH_PRETRAIN_SET and plant_name not in FROZEN_EVAL_PLANTS
            c_m, m_m = HFLASH_PRETRAIN_DIMS[plant_name]
            hist = rng.choices(("mixed", "random", "pi", "quiet"), weights=(0.55, 0.20, 0.15, 0.10), k=1)[0]
            desc = dict(
                family="hflash_mech",
                category="hflash_mech",
                plant_name=plant_name,
                c=c_m,
                m=m_m,
                regime=f"hflash_{plant_name}",
                prior=_choose_prior(rng, progress),
                history=hist,
                dv_delay_max=8,
                seed=env_seed,
            )
            if cold_u < 0.15:
                desc["history"] = "cold_start"
            elif cold_u < 0.30:
                desc["mask_history"] = True
            return desc, action_seed

        # 3) 10% Compositional multi-unit conservation networks (pure control)
        if u_ctrl < 0.84:
            fam = rng.choices(COMPOSITIONAL_FAMILIES, weights=(0.24, 0.20, 0.20, 0.18, 0.18), k=1)[0]
            z_choices = (2, 3) if shapes_mode == "micro" else TRAIN_NET_Z
            z = rng.choice(z_choices)
            return _make_compositional_ticket(
                rng, fam, z, progress, env_seed, category="compositional", stress_prob=0.50
            ), action_seed

        # 4) 10% Physical-time single-loop, quiet-plant, long-deadtime-64, multi-rate & confound drills
        if u_ctrl < 0.94:
            if rng.random() < 0.40:
                c_p, m_p = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)), weights=(0.36, 0.12, 0.12, 0.22, 0.18), k=1)[0]
                drill = rng.choices(("quiet", "boundary_quiet", "confound", "low_info"), weights=(0.22, 0.28, 0.30, 0.20), k=1)[0]
                if drill == "quiet":
                    reg, hist, prior = "quiet", "quiet", _choose_prior(rng, progress)
                elif drill == "boundary_quiet":
                    reg, hist, prior = "boundary_quiet", "quiet", _choose_prior(rng, progress)
                elif drill == "confound":
                    reg, hist, prior = rng.choice(("ordinary", "coupled", "slow", "inverse")), "confounded_pi", _choose_prior(rng, progress, blind_boost=True)
                else:
                    reg, hist, prior = "ordinary", "quiet", "none"
                return (
                    dict(
                        family="physical_field",
                        category="calm_confound",
                        c=c_p,
                        m=m_p,
                        regime=reg,
                        prior=prior,
                        history=hist,
                        randomize_u_eq=True,
                        wrong_archive_prob=0.20,
                        seed=env_seed,
                    ),
                    action_seed,
                )
            if shapes_mode == "micro":
                c_p, m_p = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)), weights=(0.30, 0.12, 0.12, 0.26, 0.20), k=1)[0]
            else:
                c_p, m_p = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2), (4, 3), (8, 5)), weights=(0.26, 0.10, 0.10, 0.22, 0.18, 0.14), k=1)[0]
            reg = rng.choices(
                ("ordinary", "slow", "long_deadtime", "long_deadtime_64", "inverse", "inventory", "multi_rate", "cascade", "outage", "stiction", "zoh_quant", "delayed_lab", "zone"),
                weights=(0.10, 0.07, 0.08, 0.10, 0.07, 0.07, 0.10, 0.09, 0.08, 0.07, 0.06, 0.06, 0.05),
                k=1,
            )[0]
            hist = rng.choices(HISTORIES, weights=(0.46, 0.06, 0.20, 0.08, 0.20), k=1)[0]
            cat_p = "single_loop" if (c_p <= 2 and m_p <= 2) else "direct_sp_anomaly"
            return (
                dict(
                    family="physical_field",
                    category=cat_p,
                    c=c_p,
                    m=m_p,
                    regime=reg,
                    prior=_choose_prior(rng, progress, blind_boost=(cat_p != "single_loop")),
                    history=hist,
                    randomize_u_eq=True,
                    wrong_archive_prob=0.0,
                    seed=env_seed,
                ),
                action_seed,
            )

        # 5) 6% Compact structural edge drills (2% ff_timing, 2% archive_order_shift, 2% cross_loop_header)
        u_edge = (u_ctrl - 0.94) / 0.06
        if u_edge < (1.0 / 3.0):
            c_ctrl, n_dv, m_e = rng.choices(
                ((1, 1, 1), (1, 2, 1), (2, 1, 2)) if shapes_mode == "micro" else ((1, 1, 1), (1, 2, 1), (2, 1, 2), (2, 2, 2)),
                weights=(0.55, 0.25, 0.20) if shapes_mode == "micro" else (0.45, 0.25, 0.15, 0.15),
                k=1,
            )[0]
            return (
                dict(
                    family="feedforward_timing",
                    category="feedforward_timing",
                    c=c_ctrl + n_dv,
                    c_ctrl=c_ctrl,
                    n_dv=n_dv,
                    m=m_e,
                    regime="ff_timing_mixed",
                    prior=_choose_prior(rng, progress),
                    history="randomized_probes",
                    seed=env_seed,
                ),
                action_seed,
            )
        if u_edge < (2.0 / 3.0):
            c_ctrl, n_dv, m_e = rng.choices(((1, 1, 1), (2, 1, 2)), weights=(0.65, 0.35), k=1)[0]
            return (
                dict(
                    family="archive_order_shift",
                    category="archive_order_shift",
                    c=c_ctrl + n_dv,
                    c_ctrl=c_ctrl,
                    n_dv=n_dv,
                    m=m_e,
                    regime="archive_order_mixed",
                    prior=_choose_prior(rng, progress),
                    history="randomized_regime_probes",
                    seed=env_seed,
                ),
                action_seed,
            )
        n_br = rng.choices((2, 3, 4), weights=(0.50, 0.30, 0.20), k=1)[0]
        return (
            dict(
                family="cross_loop_header",
                category="cross_loop_header",
                c=2 + n_br,
                n_branches=n_br,
                m=1 + n_br,
                regime="cross_loop_sparse",
                work_order="soft_tradeoff",
                prior="full",
                history="randomized_branch_archive",
                seed=env_seed,
            ),
            action_seed,
        )

    # M.4.3 / M.4.4 / M.4.5 opt-in feedforward-timing, archive-order & cross-loop overlay (#462, #467, #472, #477):
    # Uses an INDEPENDENT RNG stream (`rng_ff`) so:
    #   1) Works across ALL shapes modes (`siso` = 1 CV + 1 read-only DV + 1 MV, `micro`, `mixed`)!
    #   2) On the non-replaced steps, the primary `rng` stream is 100% UNTOUCHED, guaranteeing
    #      exact 1-to-1 base ticket pairing across `v42_full`, `v44_ff_order`, `v45_universal`, and all 4
    #      `v45_ablate_*` cells (exact identical `hflash_mech`, compositional, and single-loop steps!).
    if mix_profile in ("v43_ff", "v44_ff_order") + _V45_ALL_PROFILES:
        rng_ff = random.Random(int(seed) * 2_654_435_761 + int(step) * 37 + (0x462F if mix_profile == "v43_ff" else 0x472A))
        u_ov = rng_ff.random()
        ff_thresh = 0.15 if mix_profile == "v43_ff" else 0.08
        ao_thresh = 0.15 if mix_profile == "v43_ff" else 0.15
        cl_thresh = 0.15 if mix_profile == "v43_ff" else (0.15 if shapes_mode == "siso" else 0.22)
        if u_ov < ff_thresh:
            if shapes_mode == "siso":
                c_ctrl, n_dv, m = 1, 1, 1
            elif shapes_mode == "micro":
                c_ctrl, n_dv, m = rng_ff.choices(((1, 1, 1), (1, 2, 1), (2, 1, 2)), weights=(0.55, 0.25, 0.20), k=1)[0]
            else:
                c_ctrl, n_dv, m = rng_ff.choices(
                    ((1, 1, 1), (1, 2, 1), (2, 1, 2), (2, 2, 2)),
                    weights=(0.45, 0.25, 0.15, 0.15),
                    k=1,
                )[0]
            desc = dict(
                family="feedforward_timing",
                category="feedforward_timing",
                c=c_ctrl + n_dv,
                c_ctrl=c_ctrl,
                n_dv=n_dv,
                m=m,
                regime="ff_timing_mixed",
                prior=_choose_prior(rng_ff, progress),
                history="randomized_probes",
                seed=env_seed,
            )
            return desc, action_seed
        if u_ov < ao_thresh:
            if shapes_mode == "siso":
                c_ctrl, n_dv, m = 1, 1, 1
            else:
                c_ctrl, n_dv, m = rng_ff.choices(((1, 1, 1), (2, 1, 2)), weights=(0.65, 0.35), k=1)[0]
            desc = dict(
                family="archive_order_shift",
                category="archive_order_shift",
                c=c_ctrl + n_dv,
                c_ctrl=c_ctrl,
                n_dv=n_dv,
                m=m,
                regime="archive_order_mixed",
                prior=_choose_prior(rng_ff, progress),
                history="randomized_regime_probes",
                seed=env_seed,
            )
            return desc, action_seed
        if u_ov < cl_thresh:
            n_br = rng_ff.choices((2, 3, 4), weights=(0.50, 0.30, 0.20), k=1)[0]
            desc = dict(
                family="cross_loop_header",
                category="cross_loop_header",
                c=2 + n_br,
                n_branches=n_br,
                m=1 + n_br,
                regime="cross_loop_sparse",
                work_order="soft_tradeoff" if mix_profile in _V45_CONTROL_PROFILES else "mixed",
                prior="full",
                history="randomized_branch_archive",
                seed=env_seed,
            )
            return desc, action_seed

    # Field-only / synth-only ablation profiles, or SISO-only mode.
    if mix_profile in ("field_only", "synth_only") or shapes_mode == "siso":
        use_phys = mix_profile in ("v42_full", "v43_ff", "v44_ff_order") + _V45_ALL_PROFILES
        if shapes_mode == "siso":
            c, m = (1, 1)
            reg_pool: tuple[str, ...] = (
                (
                    "ordinary",
                    "ordinary",
                    "slow",
                    "long_deadtime",
                    "long_deadtime_64",
                    "multi_rate",
                    "inverse",
                    "inventory",
                    "nonlinear",
                    "cascade",
                    "outage",
                    "quiet",
                    "boundary_quiet",
                    "shift",
                    "zoh_quant",
                    "stiction",
                    "delayed_lab",
                )
                if use_phys
                else (
                    "ordinary",
                    "ordinary",
                    "slow",
                    "long_deadtime",
                    "inverse",
                    "inventory",
                    "nonlinear",
                    "cascade",
                    "outage",
                    "quiet",
                    "boundary_quiet",
                    "shift",
                    "zoh_quant",
                    "stiction",
                )
            )
        elif shapes_mode == "micro":
            c, m = rng.choices(SHAPES[:5], weights=(0.35, 0.10, 0.10, 0.27, 0.18), k=1)[0]
            reg_pool = REGIMES
        else:
            c, m = rng.choices(SHAPES, weights=WEIGHTS, k=1)[0]
            reg_pool = REGIMES
        reg = rng.choice(reg_pool)
        if reg in ("quiet", "boundary_quiet"):
            hist = "quiet"
            cat = "calm_confound"
        else:
            hist = rng.choices(HISTORIES, weights=(0.50, 0.08, 0.17, 0.08, 0.17), k=1)[0]
            cat = "single_loop" if (c <= 2 and m <= 2) else "mimo"
        desc = dict(
            family="physical_field" if use_phys else "field",
            category=cat,
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        if use_phys:
            desc["randomize_u_eq"] = True
        return desc, action_seed

    # Full M.4.2 6-slice industrial training distribution (preserved bit-identically).
    # For `v43_ff`, `v44_ff_order`, `v45_universal`, and the 4 `v45_ablate_*` 2x2 cells (#502),
    # all non-overlay steps reach here with the EXACT SAME `rng` state so `hflash_mech`,
    # compositional networks, single-loop, anomaly, econ, and calm/confound shares stay 100% FIXED!
    if mix_profile in ("v42_full", "v43_ff", "v44_ff_order") + _V45_ALL_PROFILES:
        legacy_mech_pool = (
            HFLASH_PRETRAIN_ONLY_PLANTS
            if mix_profile == "v45_control_base16"
            else HFLASH_PRETRAIN_PLANTS
        )
        desc = _sample_v42_full(rng, progress, env_seed, shapes_mode, mech_pool=legacy_mech_pool)
        if mix_profile in ("v43_ff", "v44_ff_order") + _V45_ALL_PROFILES and desc.get("family") == "hflash_mech":
            desc["dv_delay_max"] = 8
        if mix_profile in _V45_ALL_PROFILES:
            if mix_profile in _V45_CONTROL_PROFILES:
                # Pure control optimizer profiles: strip economic pricing without silently rewriting
                # Slice 5 into `category="mimo"` (preventing #552's unintended drift into hflash_linear!).
                if desc.get("regime") == "econ_dispatch" or desc.get("econ_pricing"):
                    desc = dict(desc, regime="zone", econ_pricing=False)
            use_linear = mix_profile in (
                "v45_universal",
                "v45_control",
                "v45_control_high16",
                "v45_control_34only",
                "v45_control_base16",
                "v45_ablate_10",
                "v45_ablate_11",
            )
            use_cold = mix_profile in (
                "v45_universal",
                "v45_control",
                "v45_control_high16",
                "v45_control_34only",
                "v45_control_base16",
                "v45_ablate_01",
                "v45_ablate_11",
            )
            holdout_fams = ABLATE_HOLDOUT_LINEAR_FAMILIES if mix_profile in _V45_ABLATE_PROFILES else ()
            rng_c = random.Random(int(seed) * 73856093 + int(step) * 19349663 + 0x45C01D)
            cold_u = rng_c.random()
            # Slice 2 MIMO slot (20% of base -> 15.6% total): swap ONLY this slot to HflashLinearArena
            # when `use_linear=True`, leaving `hflash_mech` & compositional slices 100% undiluted!
            if desc.get("family") == "physical_field" and desc.get("category") == "mimo":
                if use_linear:
                    if mix_profile in ("v45_universal",) + _V45_CONTROL_PROFILES:
                        # Production universal mix: broad 11-shape `(4x2..48x20)` + randomized prior
                        # + 1/3 true t=0 `cold_start`, 1/3 mid-run `mask_history`, 1/3 full `mixed`.
                        rng_lin = random.Random(int(seed) * 1_140_071_481 + int(step) * 53 + 0x45A10)
                        if shapes_mode == "micro":
                            c_lin, m_lin = rng_lin.choices(((4, 2), (6, 3), (8, 4)), weights=(0.45, 0.35, 0.20), k=1)[0]
                        else:
                            lin_shapes = (
                                (4, 2),
                                (6, 3),
                                (8, 4),
                                (9, 4),
                                (12, 5),
                                (12, 6),
                                (16, 7),
                                (20, 8),
                                (24, 10),
                                (32, 14),
                                (48, 20),
                            )
                            lg = 0.4 + 0.6 * progress
                            lin_weights = (0.06, 0.09, 0.09, 0.08, 0.16, 0.10, 0.10, 0.08, 0.11 * lg, 0.07 * lg, 0.06 * lg)
                            c_lin, m_lin = rng_lin.choices(lin_shapes, weights=lin_weights, k=1)[0]
                        lin_prior = rng_lin.choices(("none", "primary_only", "mixed", "full"), weights=(0.30, 0.30, 0.20, 0.20), k=1)[0]
                        lin_hist = "cold_start" if cold_u < (1.0 / 3.0) else "mixed"
                        lin_mask = (1.0 / 3.0) <= cold_u < (2.0 / 3.0)
                    else:
                        # #509/#512: In 2x2 factorial ablation profiles (`v45_ablate_*`), preserve the EXACT
                        # `(c, m)` shape and `prior` from Slice 2 so `00/10` and `01/11` have identical shapes,
                        # priors, batch sizes (`effective_batch_micro`), MVs, and slots; Axis 2 masks ONLY
                        # post-takeover history visibility (`mask_history=True`) without altering the incumbent!
                        c_lin, m_lin = int(desc["c"]), int(desc["m"])
                        lin_prior = str(desc["prior"])
                        lin_hist = "mixed"
                        lin_mask = bool(use_cold and cold_u < 0.50)
                    desc = dict(
                        family="hflash_linear",
                        category="hflash_linear",
                        c=c_lin,
                        m=m_lin,
                        regime=f"hflash_linear_{c_lin}x{m_lin}",
                        prior=lin_prior,
                        history=lin_hist,
                        mask_history=lin_mask,
                        exclude_families=holdout_fams,
                        seed=env_seed,
                    )
                elif use_cold and cold_u < 0.50:
                    desc["cold_start_mask"] = True
            elif desc.get("family") == "hflash_mech" and use_cold:
                # #512: NEVER overwrite `desc["history"]` when masking history so `00/01` and `10/11`
                # always execute the exact same incumbent (`mixed`/`random`/`pi`/`quiet`) up to takeover!
                if mix_profile in ("v45_universal",) + _V45_CONTROL_PROFILES:
                    if cold_u < 0.15:
                        desc["history"] = "cold_start"
                    elif cold_u < 0.30:
                        desc["mask_history"] = True
                elif cold_u < 0.50:
                    desc["mask_history"] = True
        return desc, action_seed

    # ------------------------------------------------------------------
    # Legacy M.4 5-category balanced mix ("v4_balanced", 100% preserved):
    #   22% Single-loop
    #   18% Complex dynamics & anomalies
    #   25% Multivariable MIMO
    #   25% Compositional mechanistic networks (15% Thermal + 10% Header)
    #   10% Calm / boundary-quiet / low-info / causal-confounding drills
    # ------------------------------------------------------------------
    u_cat = rng.random()

    if u_cat < 0.22:
        c, m = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2)), weights=(0.50, 0.15, 0.15, 0.20), k=1)[0]
        reg = rng.choices(
            (
                "ordinary",
                "slow",
                "long_deadtime",
                "inverse",
                "inventory",
                "quiet",
                "boundary_quiet",
                "zoh_quant",
                "stiction",
            ),
            weights=(0.24, 0.14, 0.14, 0.12, 0.10, 0.06, 0.06, 0.07, 0.07),
            k=1,
        )[0]
        hist = "quiet" if reg in ("quiet", "boundary_quiet") else rng.choices(
            HISTORIES, weights=(0.54, 0.07, 0.18, 0.06, 0.15), k=1
        )[0]
        desc = dict(
            family="field",
            category="single_loop",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        return desc, action_seed

    if u_cat < 0.40:
        shape_pool = ((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)) if shapes_mode == "micro" else (
            (1, 1), (2, 1), (1, 2), (2, 2), (4, 3), (8, 5)
        )
        shape_w = (0.24, 0.12, 0.12, 0.26, 0.26) if shapes_mode == "micro" else (
            0.20, 0.10, 0.10, 0.22, 0.22, 0.16
        )
        c, m = rng.choices(shape_pool, weights=shape_w, k=1)[0]
        reg = rng.choices(
            ("long_deadtime", "inverse", "nonlinear", "outage", "cascade", "stiction", "zoh_quant"),
            weights=(0.18, 0.14, 0.13, 0.14, 0.15, 0.13, 0.13),
            k=1,
        )[0]
        hist = rng.choices(HISTORIES, weights=(0.38, 0.06, 0.18, 0.10, 0.28), k=1)[0]
        desc = dict(
            family="field",
            category="complex_anomaly",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress, blind_boost=True),
            history=hist,
            seed=env_seed,
        )
        return desc, action_seed

    if u_cat < 0.65:
        if shapes_mode == "micro":
            c, m = rng.choices(((2, 2), (4, 3)), weights=(0.45, 0.55), k=1)[0]
        else:
            c, m = rng.choices(
                ((4, 3), (8, 5), (12, 5), (24, 10), (48, 20)),
                weights=(0.24, 0.24, 0.22, 0.18, 0.12),
                k=1,
            )[0]
        reg = rng.choices(
            ("coupled", "shift", "zone", "outage", "ordinary", "correlated", "slow", "cascade"),
            weights=(0.16, 0.16, 0.13, 0.12, 0.15, 0.09, 0.10, 0.09),
            k=1,
        )[0]
        hist = rng.choices(HISTORIES, weights=(0.50, 0.06, 0.16, 0.14, 0.14), k=1)[0]
        desc = dict(
            family="field",
            category="mimo",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        return desc, action_seed

    if u_cat < 0.90:
        fam = "thermal" if u_cat < 0.80 else "header"
        z_choices = (2, 3) if shapes_mode == "micro" else TRAIN_NET_Z
        z = rng.choice(z_choices)
        desc = _make_compositional_ticket(rng, fam, z, progress, env_seed, category="compositional")
        return desc, action_seed

    c, m = rng.choices(((1, 1), (2, 1), (1, 2), (2, 2), (4, 3)), weights=(0.38, 0.12, 0.12, 0.22, 0.16), k=1)[0]
    drill = rng.choices(("quiet", "boundary_quiet", "confound", "low_info"), weights=(0.25, 0.30, 0.30, 0.15), k=1)[0]
    if drill == "quiet":
        reg, hist, prior = "quiet", "quiet", _choose_prior(rng, progress)
    elif drill == "boundary_quiet":
        reg, hist, prior = "boundary_quiet", "quiet", _choose_prior(rng, progress)
    elif drill == "confound":
        reg = rng.choice(("ordinary", "coupled", "slow", "inverse"))
        hist = "confounded_pi"
        prior = _choose_prior(rng, progress, blind_boost=True)
    else:
        reg, hist, prior = "ordinary", "quiet", "none"
    desc = dict(
        family="field",
        category="calm_confound",
        c=c,
        m=m,
        regime=reg,
        prior=prior,
        history=hist,
        seed=env_seed,
    )
    return desc, action_seed


def build_env(
    cfg: Any,
    desc: dict[str, Any],
    batch: int,
    steps: int,
    device: Any,
    archive_k: Optional[int] = None,
) -> (
    Field
    | PhysicalField
    | ThermalNetwork
    | HeaderBufferNetwork
    | HeatExchangerRecycleNet
    | ParallelUtilityNetwork
    | QualityInventoryNet
    | HflashPretrainArena
    | HflashLinearArena
    | HflashCompositionalArena
    | FeedforwardTimingEnv
    | ArchiveOrderShiftEnv
    | CrossLoopHeaderEnv
):
    """Construct a training arena environment from a ticket dict produced by `sample_ticket`."""
    family = str(desc.get("family", "field"))
    k_arc = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)

    if family == "cross_loop_header":
        wo_req = str(desc.get("work_order", "mixed"))
        # Legacy F_SPEC=6 models cannot observe strict_delivery; keep default 'mixed' on
        # soft_tradeoff unless work_order_input=True or explicitly overridden by caller (#486).
        if wo_req == "mixed" and not bool(getattr(cfg, "work_order_input", False)):
            wo_req = "soft_tradeoff"
        return CrossLoopHeaderEnv(
            cfg,
            b=int(batch),
            n_branches=int(desc.get("n_branches", 2)),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            archive_k=max(1, k_arc),
            work_order=wo_req,
            cv_price=float(desc.get("cv_price", 0.0)),
        )

    if family == "archive_order_shift":
        return ArchiveOrderShiftEnv(
            cfg,
            b=int(batch),
            c_ctrl=int(desc.get("c_ctrl", 1)),
            n_dv=int(desc.get("n_dv", 1)),
            m=int(desc["m"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            prior=str(desc.get("prior", "full")),
            archive_k=k_arc,
            regime_mode=str(desc.get("regime_mode", "mixed")),
        )

    if family == "feedforward_timing":
        return FeedforwardTimingEnv(
            cfg,
            b=int(batch),
            c_ctrl=int(desc.get("c_ctrl", 1)),
            n_dv=int(desc.get("n_dv", 1)),
            m=int(desc["m"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            prior=str(desc.get("prior", "full")),
            archive_k=k_arc,
            strata_mode=str(desc.get("strata_mode", "mixed")),
        )

    if family == "field":
        return Field(
            cfg,
            b=int(batch),
            c=int(desc["c"]),
            m=int(desc["m"]),
            seed=int(desc["seed"]),
            device=device,
            regime=str(desc["regime"]),
            steps=int(steps),
            prior=str(desc.get("prior", "full")),
            history=str(desc.get("history", "random")),
            rate=float(desc.get("rate", 0.22)),
            archive_k=k_arc,
        )
    if family == "physical_field":
        wrong_p = float(desc.get("wrong_archive_prob", 0.0)) if k_arc >= 1 else 0.0
        env = PhysicalField(
            cfg,
            b=int(batch),
            c=int(desc["c"]),
            m=int(desc["m"]),
            seed=int(desc["seed"]),
            device=device,
            regime=str(desc["regime"]),
            steps=int(steps),
            prior=str(desc.get("prior", "full")),
            history=str(desc.get("history", "random")),
            rate=float(desc.get("rate", 0.22)),
            dt_override=desc.get("dt_override", None),
            substeps=int(desc.get("substeps", 4)),
            randomize_u_eq=bool(desc.get("randomize_u_eq", True)),
            archive_k=k_arc,
            wrong_archive_prob=wrong_p,
        )
        if bool(desc.get("cold_start_mask", False)):
            env.hist = env.hist[:, -1:].expand_as(env.hist).clone()
            env.archive = None
        return env
    if family in COMPOSITIONAL_CLASSES:
        cls = COMPOSITIONAL_CLASSES[family]
        req_prior = str(desc.get("prior", "full"))
        init_prior = "full" if req_prior == "primary_only" else req_prior
        extra_kw: dict[str, Any] = {}
        if family == "thermal" and bool(desc.get("priority_conflict_mix", False)):
            extra_kw["priority_conflict_mix"] = True
        env = cls(
            cfg,
            b=int(batch),
            z=int(desc["z"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            topology=str(desc["topology"]),
            mode=str(desc.get("mode", "mixed")),
            prior=init_prior,
            stress=bool(desc.get("stress", False)),
            archive_k=k_arc,
            work_order=desc.get("work_order", "mixed"),
            **extra_kw,
        )
        if req_prior == "primary_only":
            _apply_primary_only_prior(env, family)
        return env
    if family == "hflash_linear":
        req_prior = str(desc.get("prior", "full"))
        init_prior = "full" if req_prior == "primary_only" else req_prior
        env = HflashLinearArena(
            cfg,
            b=int(batch),
            dims=(int(desc["c"]), int(desc["m"])),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            prior=init_prior,
            history=str(desc.get("history", "cold_start")),
            mask_history=bool(desc.get("mask_history", False)),
            archive_k=k_arc,
            family=desc.get("linear_family", None),
            quiet=bool(desc.get("quiet", False)),
            dv_sens_delay_max=int(desc.get("dv_sens_delay_max", 0)),
            family_opts=desc.get("family_opts", None),
            wrong_archive_prob=float(desc.get("wrong_archive_prob", 0.0)),
            archive_regime_shift=bool(desc.get("archive_regime_shift", False)),
            exclude_families=tuple(desc.get("exclude_families", ())),
            independent_readback=bool(desc.get("independent_readback", False)),
            independent_readback_modes=desc.get("independent_readback_modes", None),
            work_order_cfg=desc.get("work_order_cfg", None),
        )
        if req_prior == "primary_only":
            _apply_primary_only_prior(env, family)
        return env
    if family == "hflash_mech":
        req_prior = str(desc.get("prior", "full"))
        init_prior = "full" if req_prior == "primary_only" else req_prior
        env = HflashPretrainArena(
            cfg,
            b=int(batch),
            plant_name=str(desc["plant_name"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            prior=init_prior,
            history=str(desc.get("history", "mixed")),
            mask_history=bool(desc.get("mask_history", False)),
            archive_k=k_arc,
            dv_delay_max=int(desc.get("dv_delay_max", 0)),
            quiet=bool(desc.get("quiet", False)),
            wrong_archive_prob=float(desc.get("wrong_archive_prob", 0.0)),
            archive_regime_shift=bool(desc.get("archive_regime_shift", False)),
            industrial_drift=bool(desc.get("industrial_drift", False)),
            work_order_cfg=desc.get("work_order_cfg", None),
        )
        if req_prior == "primary_only":
            _apply_primary_only_prior(env, family)
        return env
    if family == "hflash_comp":
        req_prior = str(desc.get("prior", "full"))
        init_prior = "full" if req_prior == "primary_only" else req_prior
        env = HflashCompositionalArena(
            cfg,
            b=int(batch),
            comp_family=str(desc.get("comp_family", "thermal")),
            n_zones=int(desc.get("z", 3)),
            topology=str(desc.get("topology", "line")),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            prior=init_prior,
            history=str(desc.get("history", "mixed")),
            mask_history=bool(desc.get("mask_history", False)),
            archive_k=k_arc,
            dv_delay_max=int(desc.get("dv_delay_max", 8)),
            quiet=bool(desc.get("quiet", False)),
            wrong_archive_prob=float(desc.get("wrong_archive_prob", 0.0)),
            archive_regime_shift=bool(desc.get("archive_regime_shift", False)),
            industrial_drift=bool(desc.get("industrial_drift", False)),
            work_order_cfg=desc.get("work_order_cfg", None),
        )
        if req_prior == "primary_only":
            _apply_primary_only_prior(env, family)
        return env
    if family == "hflash_plant":
        # Generic zero-plant-name-branching entry point for any Hflash Plant / HflashWorkOrder (#558).
        req_prior = str(desc.get("prior", "full"))
        init_prior = "full" if req_prior == "primary_only" else req_prior
        wo_obj = desc.get("work_order", None)
        if wo_obj is not None:
            env = HflashPretrainArena.from_work_order(
                cfg,
                wo_obj,
                steps=int(steps),
                device=device,
                prior=init_prior,
                history=str(desc.get("history", "cold_start")),
                mask_history=bool(desc.get("mask_history", False)),
                archive_k=k_arc,
                quiet=bool(desc.get("quiet", False)),
                wrong_archive_prob=float(desc.get("wrong_archive_prob", 0.0)),
                archive_regime_shift=bool(desc.get("archive_regime_shift", False)),
                industrial_drift=bool(desc.get("industrial_drift", False)),
                plant_name=desc.get("plant_name", None),
            )
        else:
            plant_obj = desc.get("plant", None)
            if plant_obj is None:
                p_factory = desc.get("plant_factory", None)
                if not callable(p_factory):
                    raise ValueError(
                        "family='hflash_plant' requires one of desc['work_order'], desc['plant'], or callable desc['plant_factory']"
                    )
                p_kwargs = dict(desc.get("plant_kwargs", {}) or {})
                plant_obj = p_factory(**p_kwargs)
            env = HflashPretrainArena(
                cfg,
                b=int(batch),
                plant_name=desc.get("plant_name", None),
                seed=int(desc.get("seed", 0)),
                device=device,
                steps=int(steps),
                prior=init_prior,
                history=str(desc.get("history", "mixed")),
                mask_history=bool(desc.get("mask_history", False)),
                archive_k=k_arc,
                dv_delay_max=int(desc.get("dv_delay_max", 0)),
                quiet=bool(desc.get("quiet", False)),
                wrong_archive_prob=float(desc.get("wrong_archive_prob", 0.0)),
                archive_regime_shift=bool(desc.get("archive_regime_shift", False)),
                industrial_drift=bool(desc.get("industrial_drift", False)),
                work_order_cfg=desc.get("work_order_cfg", None),
                plant=plant_obj,
            )
        if req_prior == "primary_only":
            _apply_primary_only_prior(env, family)
        return env
    raise ValueError(f"Unsupported training arena family: {family!r}")


class CVCoordinateScaleWrapper:
    """Input-only per-unit, per-CV coordinate reparameterization wrapper for RL training (#490).

    Draws log-uniform per-unit, per-CV coordinate scale factors `s_{b,c} in [scale_min, scale_max]`
    from a separate deterministic sub-RNG and multiplies ONLY controlled-CV coordinate inputs:
      - `hist / archive / snap`: CV cols 0 (`pv`) and 3 (`ref`)
      - `spec`: CV cols 0 (`lo`), 1 (`hi`) clamped to `[-16, 16]` and col 2 (`tol`) clamped to `[1e-6, 16]`
    Physical plant dynamics, RL rewards/costs, targets, valve rates, read-only DVs, MV inputs,
    weights, zones, prices, work orders, and failure/trip events remain 100% IDENTICAL.
    """

    def __init__(
        self,
        env: Any,
        *,
        seed: int,
        scale_min: float = 0.25,
        scale_max: float = 4.0,
    ) -> None:
        s_lo = float(scale_min)
        s_hi = float(scale_max)
        if not (math.isfinite(s_lo) and math.isfinite(s_hi) and 0.0 < s_lo <= s_hi):
            raise ValueError(f"Invalid CV scale range: [{scale_min}, {scale_max}]")
        self._env = env
        self.scale_min = s_lo
        self.scale_max = s_hi
        c = int(env.c)
        b = int(env.b)
        dev = env.spec.device
        dtype = env.spec.dtype
        # Identify controlled CVs (weight > 0 or zone > 0.5); keep read-only DVs / padded slots at scale 1.0
        ctrl_mask = (env.spec[:, :c, 3] > 0.0) | (env.spec[:, :c, 4] > 0.5)
        if math.isclose(s_lo, s_hi, rel_tol=0.0, abs_tol=1e-12):
            s = torch.full((b, c), s_lo, device=dev, dtype=dtype)
        else:
            g_sc = torch.Generator(device=dev).manual_seed((int(seed) ^ 0x4905CA1E) & ((1 << 63) - 1))
            log_lo, log_hi = math.log(s_lo), math.log(s_hi)
            u_sc = torch.rand((b, c), generator=g_sc, device=dev, dtype=dtype)
            s = torch.exp(log_lo + (log_hi - log_lo) * u_sc)
        self._cv_scale = torch.where(ctrl_mask, s, torch.ones((b, c), device=dev, dtype=dtype))
        self._sync_tensors()

    def _scale_records(self, x: torch.Tensor) -> torch.Tensor:
        c = int(self._env.c)
        out = x.clone()
        sc = self._cv_scale.to(device=out.device, dtype=out.dtype)
        if out.ndim == 3:
            # (B, C+M, F_REC)
            out[:, :c, 0] = out[:, :c, 0] * sc
            out[:, :c, 3] = out[:, :c, 3] * sc
        elif out.ndim == 4:
            # (B, W+1, C+M, F_REC)
            out[:, :, :c, 0] = out[:, :, :c, 0] * sc[:, None, :]
            out[:, :, :c, 3] = out[:, :, :c, 3] * sc[:, None, :]
        elif out.ndim == 5:
            # (B, K, W+1, C+M, F_REC)
            out[:, :, :, :c, 0] = out[:, :, :, :c, 0] * sc[:, None, None, :]
            out[:, :, :, :c, 3] = out[:, :, :, :c, 3] * sc[:, None, None, :]
        else:
            raise ValueError(f"Unexpected record tensor rank {out.ndim}")
        return out

    def _scale_spec(self, sp: torch.Tensor) -> torch.Tensor:
        c = int(self._env.c)
        out = sp.clone()
        sc = self._cv_scale.to(device=out.device, dtype=out.dtype)
        out[:, :c, 0] = (out[:, :c, 0] * sc).clamp(-16.0, 16.0)
        out[:, :c, 1] = (out[:, :c, 1] * sc).clamp(-16.0, 16.0)
        out[:, :c, 2] = (out[:, :c, 2] * sc).clamp(1e-6, 16.0)
        return out

    def _sync_tensors(self) -> None:
        self.hist = self._scale_records(self._env.hist)
        self.archive = self._scale_records(self._env.archive) if getattr(self._env, "archive", None) is not None else None
        self.snap = self._scale_records(self._env.snap)
        self.spec = self._scale_spec(self._env.spec)

    def fork(self, groups: int) -> None:
        self._env.fork(groups)
        g = int(groups)
        if g > 1:
            self._cv_scale = self._cv_scale.repeat_interleave(g, dim=0)
        self._sync_tensors()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cost, metrics = self._env.step(action)
        self.snap = self._scale_records(self._env.snap)
        if getattr(self._env, "dynamic_spec", False):
            self.spec = self._scale_spec(self._env.spec)
        return cost, metrics

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

