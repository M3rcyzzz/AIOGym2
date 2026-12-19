"""GPU-batched 5-category training arena for AIO M.4 direct RL.

All physics, costs, and observation assembly run in pure PyTorch (FP32) with zero
CPU-GPU synchronizations inside `step()` and exact exogenous cloning via `fork(groups)`
at the intervention boundary.

Seed bands are strictly partitioned to prevent leakage across train / dev / eval:
    - Train : [M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX] = [10_000_000, 799_999_999]
    - Dev   : M4_DEV_SEED_BASE                       = 850_000_000+
    - Eval  : M4_EVAL_SEED_BASE                      = 950_000_000+

Structural & scale OOD split (hard-enforced in `sample_ticket`):
    - Training compositional networks (`ThermalNetwork`, `HeaderBufferNetwork`) ONLY
      sample `z in (2, 3, 4, 5)` and `topology in ('line', 'ring', 'star', 'islands')`.
    - `topology == 'tree'` and `z >= 6` are strictly held out for OOD evaluation.
"""
from __future__ import annotations

import math
import random
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Feature dimensions & strict seed-band isolation constants
# ---------------------------------------------------------------------------
F_REC: int = 10
F_SPEC: int = 6
F_PRIOR: int = 3

M4_TRAIN_SEED_MIN: int = 10_000_000
M4_TRAIN_SEED_MAX: int = 799_999_999
M4_DEV_SEED_BASE: int = 850_000_000
M4_EVAL_SEED_BASE: int = 950_000_000

# ---------------------------------------------------------------------------
# Field shapes, regimes, histories, priors & compositional split constants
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
PRIORS: tuple[str, ...] = ("full", "none", "mixed")

TRAIN_NET_Z: tuple[int, ...] = (2, 3, 4, 5)
TRAIN_NET_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands")
OOD_NET_TOPOLOGIES: tuple[str, ...] = ("tree",)
ALL_NET_TOPOLOGIES: tuple[str, ...] = ("line", "ring", "star", "islands", "tree")
NET_MODES: tuple[str, ...] = ("direct", "inner", "mixed")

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
    "HISTORIES",
    "PRIORS",
    "TRAIN_NET_Z",
    "TRAIN_NET_TOPOLOGIES",
    "OOD_NET_TOPOLOGIES",
    "ALL_NET_TOPOLOGIES",
    "NET_MODES",
    "Field",
    "ThermalNetwork",
    "HeaderBufferNetwork",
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


def _build_laplacian(
    b: int,
    z: int,
    topology: str,
    u_fn: Any,
    lo: float,
    span: float,
    device: Any,
) -> torch.Tensor:
    """Build a symmetric graph Laplacian `L = A - diag(A.sum(-1))` of shape `(b, z, z)`."""
    adj = torch.zeros(b, z, z, device=device, dtype=torch.float32)
    if topology != "islands":
        for j in range(z - 1):
            if topology == "star":
                i = 0
            elif topology == "tree":
                i = j // 2
            else:
                i = j
            w = lo + span * u_fn(b)
            adj[:, i, j + 1] = w
            adj[:, j + 1, i] = w
        if topology == "ring" and z > 2:
            w = lo + span * u_fn(b)
            adj[:, 0, -1] = w
            adj[:, -1, 0] = w
    return adj - torch.diag_embed(adj.sum(dim=-1))


# ===========================================================================
# 1. Field: Upgraded GPU-batched multi-regime synthetic process arena
# ===========================================================================
class Field:
    """Batched direct-control training environment covering 16 industrial regimes.

    Produces causal observations `(B, W+1, C+M, 10)`, optional archive `(B, 1, W+1, C+M, 10)`,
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
    ) -> None:
        if regime not in REGIMES:
            raise ValueError(f"Unsupported regime: {regime!r}")
        if history not in HISTORIES:
            raise ValueError(f"Unsupported history: {history!r}")
        if prior not in PRIORS:
            raise ValueError(f"Unsupported prior: {prior!r}")
        if b < 1 or c < 1 or m < 1 or steps < 1:
            raise ValueError("b, c, m, steps must be positive integers")

        dev = torch.device(device)
        self.b = int(b)
        self.c = int(c)
        self.m = int(m)
        self.w = int(cfg.window) * (1 + int(cfg.archive))
        self.regime = regime
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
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
            # Sample non-trivial deadtime in [8, max_delay] so early braking is essential.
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
        if prior == "mixed":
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

        # Un-timestamped multi-rate ZOH + coarse quantization parameters (used when regime == "zoh_quant").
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

        # Boundary-quiet starts in exact steady-state equilibrium near ±0.90..±0.97 with calm disturbance.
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
            if cfg.archive and history not in ("quiet", "confounded_pi") and regime != "quiet":
                # Some recent windows are naturally quiet while archive windows hold informative moves.
                stale = u(self.b, 1, 1) < 0.22
                req[:, cfg.window :] = torch.where(stale, req[:, cfg.window : cfg.window + 1], req[:, cfg.window :])

            base = self.base_pair.transpose(1, 2)
            sp = u(self.b, 1, self.m) * 0.45 - 0.225

            if history == "confounded_pi" and regime != "quiet":
                # Unmeasured load disturbances actively rejected by closed-loop PI create
                # causal-inversion (reverse-sign) passive correlation between valve and PV.
                d_renew = u(self.b, self.w, self.c) < 0.11
                d_idx = (torch.arange(1, self.w + 1, device=dev)[None, :, None] * d_renew).cummax(dim=1).values
                d_raw = (u(self.b, self.w + 1, self.c) * 2.0 - 1.0) * 0.42
                d_raw[:, 0] = 0.0
                d_hist = d_raw.gather(1, d_idx)
                sp_nudge = (u(self.b, self.w // 29 + 1, self.c) * 2.0 - 1.0) * 0.14
                prev_sig = zero(self.b, self.m)
                for k in range(self.w):
                    self.load = d_hist[:, k]
                    if k % 29 == 0:
                        self.target = sp_nudge[:, k // 29]
                    err_h = self.target - self.y
                    sig = torch.bmm(base, err_h.unsqueeze(-1)).squeeze(-1)
                    move = 0.30 * (sig - prev_sig) + 0.22 * sig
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
                # Keep prehistory load continuous at takeover and sample reachable goals.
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

        self.archive: torch.Tensor | None = None
        if cfg.archive:
            self.archive = self.hist[:, None, : cfg.window + 1].clone()
            self.hist = self.hist[:, -cfg.window - 1 :].clone()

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
        valid = (~self.dead)[:, None] * self.mob
        a0 = self.a
        q0 = self.q
        active = (~self.dead).float()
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
        trip = (self.phys.abs() > 2.6).any(1)
        newtrip = trip & (~self.dead)
        self.dead = self.dead | trip
        cost = loss * active + 0.5 * newtrip.float() + self.dead.float() * 3.0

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
# 2. ThermalNetwork: Multi-zone shared-cooling energy balance (C=2z, M=3z+1)
# ===========================================================================
class ThermalNetwork:
    """Procedural energy balances for multi-zone thermal loads & a shared cooling header.

    For `z >= 2` zones: `C = 2z` (`[air_0..z-1, store_0..z-1]`), `M = 3z + 1`
    (`[local_heat_0..z-1, cool_valve_0..z-1, store_heat_0..z-1, shared_speed]`).
    Training sampler strictly restricts to `z in (2,3,4,5)` and non-tree topologies;
    `tree` and `z >= 6` are held out for OOD structural & scale evaluation.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
    ) -> None:
        if z < 2 or topology not in ALL_NET_TOPOLOGIES:
            raise ValueError(f"Invalid thermal network z={z}, topology={topology!r}")
        if mode not in NET_MODES or prior not in PRIORS:
            raise ValueError(f"Invalid mode={mode!r} or prior={prior!r}")
        if b < 1 or steps < 1:
            raise ValueError("b and steps must be positive integers")

        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 3 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.w = int(cfg.window) * (1 + int(cfg.archive))

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 5.0 + 10.0 * u(self.b)
        self.air_cap = 85.0 + 150.0 * u(self.b, self.n)
        self.mass_cap = 145.0 + 340.0 * u(self.b, self.n)
        self.ka = 0.22 + 0.37 * u(self.b, self.n)
        self.km = 0.11 + 0.26 * u(self.b, self.n)
        self.kx = 0.16 + 0.26 * u(self.b, self.n)
        self.L = _build_laplacian(self.b, self.n, topology, u, 0.045, 0.085, dev)

        self.air = zero(self.b, self.n)
        self.mass = zero(self.b, self.n)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = (0.007 + 0.009 * u(self.b, m)) * self.dt[:, None]
        self.can_read = (u(self.b, m) > 0.23).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (15.0 + 34.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.nominal = 1.06 + 0.15 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.fault = zero(self.b, m)
        self.fault[:, self.n : 2 * self.n] = (u(self.b, self.n) < 0.3).float()
        self.load = zero(self.b, self.n)
        self.heat = 0.18 + 0.23 * u(self.b, self.n)

        self.target = zero(self.b, c)
        self.goal1 = (u(self.b, c) - 0.5) * 0.68
        self.goal2 = (u(self.b, c) - 0.5) * 0.64
        self.zmask = zero(self.b, c)
        self.zmask[:, self.n :] = 1.0
        self.weight = 1.0 - 0.60 * self.zmask
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        self.spec = torch.cat(
            (
                torch.stack((cm - 2.0, cm + 2.0, cm + 0.15, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, mm), dim=-1),
            ),
            dim=1,
        )

        # Only local signs are disclosed; remote valves steal cooling when header binds.
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            for i in (j, self.n + j):
                sgn[:, i, j] = 1.0
                sgn[:, i, self.n + j] = -1.0
                sgn[:, i, 2 * self.n + j] = 1.0
        known = (sgn != 0).float()
        visibility = u(self.b, c, m)
        if prior == "none":
            known.zero_()
        elif prior == "mixed":
            known = known * (visibility < 0.65).float()
        self.prior = torch.stack((torch.ones_like(known), sgn * known, known), dim=-1)

        self.limit = zero(self.b, 1) + 1.0
        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005
        self.hist = zero(self.b, self.w + 1, c + m, F_REC)

        self._record(self.q, 0)
        self.hist[:, 0] = self.snap
        plateaus = u(self.b, self.w // 13 + 1, m) - 0.5
        for i in range(self.w):
            f = ((plateaus[:, i // 13] - self.q) / self.rate).clamp(-1.0, 1.0)
            self._flow(f)
            self._record(f, i + 1)
            self.hist[:, i + 1] = self.snap

        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        self.hist[:, -1] = self.snap
        self.dead.zero_()

        self.archive: torch.Tensor | None = None
        if cfg.archive:
            self.archive = self.hist[:, None, : cfg.window + 1].clone()
            self.hist = self.hist[:, -cfg.window - 1 :].clone()

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        h, v, w, p = self.a.split([n, n, n, 1], dim=-1)
        desired = 1.0 + 0.84 * v
        supply = self.avail * (1.0 + 0.34 * p) * n
        self.limit = torch.minimum(torch.ones_like(supply), supply / desired.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        delivered = desired * self.limit
        conv = self.kx * (self.air - self.mass)
        between = torch.bmm(self.L, self.air[:, :, None]).squeeze(-1)
        heat = 0.58 * h + 0.48 - 0.48 * delivered * (1.0 + 0.18 * self.air) + self.load
        in_air = heat + between - self.ka * self.air - conv
        in_mass = 0.37 * w - self.km * self.mass + conv
        self.air = self.air + self.dt[:, None] * in_air / self.air_cap
        self.mass = self.mass + self.dt[:, None] * in_mass / self.mass_cap

    def _record(self, req: torch.Tensor, t: int) -> None:
        self.phys = torch.cat((self.air, self.mass), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one thermal control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        active = (~self.dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        e = torch.cat((self.air, self.mass), dim=-1) - self.target
        off = (e.abs() - 0.15 * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )
        bad = (self.air.abs() > (1.45 if self.stress else 2.0)).any(1)
        trip = (~self.dead) & bad
        self.dead = self.dead | bad
        cost = loss * active + 0.5 * trip.float() + 3.0 * self.dead.float()

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.47 if self.stress else 0.78)
            self.load = self.heat * (2.0 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.load = torch.zeros_like(self.load)

        self._record(req, self.w + self.time)
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 3. HeaderBufferNetwork: Multi-unit inventory/buffer + heat-exchange cascade
#    sharing a constrained utility header (C=2z, M=2z+1)
# ===========================================================================
class HeaderBufferNetwork:
    """Compositional multi-unit buffer-tank + heat-exchange network on a shared header.

    For `z >= 2` interconnected process units:
        - `C = 2z`: tracked outlet qualities `x_0..z-1` (`zmask=0`) + zone-controlled
          normalized buffer levels `l_0..z-1 = (h - 1.0) / 0.5` (`zmask=1`).
        - `M = 2z + 1`: local feed/steam valves `u_0..z-1` (drawing from the shared
          constrained utility header), local discharge/trim valves `r_0..z-1`, and
          shared utility header pressure/supply setpoint `p`.

    Physics enforces:
        - Strict positivity of buffer holdups `h > 0` with Torricelli `sqrt(h)` outflow.
        - Exact header supply conservation `sum(f_in) <= Q_cap` (cross-unit stealing
          under header binding).
        - Exact mass & enthalpy conservation on inter-unit recycle edges (`1^T L = 0`).
        - Realistic direct vs inner-loop `q`/`a` actuator dynamics.

    Training sampler strictly restricts to `z in (2,3,4,5)` and non-tree topologies;
    `tree` and `z >= 6` are held out for OOD evaluation.
    """

    fork = _fork_env

    def __init__(
        self,
        cfg: Any,
        b: int,
        z: int,
        seed: int,
        device: Any,
        steps: int,
        topology: str = "line",
        mode: str = "mixed",
        prior: str = "full",
        stress: bool = False,
    ) -> None:
        if z < 2 or topology not in ALL_NET_TOPOLOGIES:
            raise ValueError(f"Invalid header-buffer network z={z}, topology={topology!r}")
        if mode not in NET_MODES or prior not in PRIORS:
            raise ValueError(f"Invalid mode={mode!r} or prior={prior!r}")
        if b < 1 or steps < 1:
            raise ValueError("b and steps must be positive integers")

        dev = torch.device(device)
        self.b = int(b)
        self.n = int(z)
        self.c = c = 2 * self.n
        self.m = m = 2 * self.n + 1
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.topology = topology
        self.mode = mode
        self.stress = bool(stress)
        self.w = int(cfg.window) * (1 + int(cfg.archive))

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = 3.0 + 7.0 * u(self.b)
        self.area = 20.0 + 35.0 * u(self.b, self.n)
        self.tau_x = 18.0 + 32.0 * u(self.b, self.n)
        self.k_in = 0.55 + 0.30 * u(self.b, self.n)
        self.k_trim = 0.75 + 0.30 * u(self.b, self.n)
        self.k_loss = 0.45 + 0.35 * u(self.b, self.n)
        self.k_hx = 0.15 + 0.20 * u(self.b, self.n)

        # Mass-conserving hydraulic and enthalpy-conserving recycle Laplacians.
        self.L_h = _build_laplacian(self.b, self.n, topology, u, 0.06, 0.10, dev)
        self.L_x = _build_laplacian(self.b, self.n, topology, u, 0.05, 0.09, dev)

        # Physical states: positive holdup h (nominal 1.0) and quality deviation x (nominal 0.0).
        self.h = zero(self.b, self.n) + 1.0
        self.x = zero(self.b, self.n)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.mob = zero(self.b, m) + 1.0
        self.rate = ((0.012 + 0.014 * u(self.b, m)) * self.dt[:, None]).clamp(0.06, 0.32)
        self.can_read = (u(self.b, m) > 0.20).float()
        inner = (u(self.b, m) < 0.5).float() if mode == "mixed" else (zero(self.b, m) + float(mode == "inner"))
        self.response = 1.0 - inner * torch.exp(-self.dt[:, None] / (10.0 + 25.0 * u(self.b, m)))
        self.role = 1.0 - 0.5 * inner
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)

        self.nominal = 1.05 + 0.15 * u(self.b, 1)
        self.avail = self.nominal.clone()
        self.limit = zero(self.b, 1) + 1.0
        self.fault = zero(self.b, m)
        self.fault[:, : self.n] = (u(self.b, self.n) < 0.25).float()
        self.demand_load = zero(self.b, self.n)
        self.demand_base = 0.08 + 0.08 * u(self.b, self.n)
        self.q_load = zero(self.b, self.n)
        self.q_dist_base = 0.16 + 0.18 * u(self.b, self.n)

        self.target = zero(self.b, c)
        self.goal1 = torch.cat(((u(self.b, self.n) - 0.5) * 0.64, (u(self.b, self.n) - 0.5) * 0.48), dim=1)
        self.goal2 = torch.cat(((u(self.b, self.n) - 0.5) * 0.60, (u(self.b, self.n) - 0.5) * 0.44), dim=1)
        self.zmask = zero(self.b, c)
        self.zmask[:, self.n :] = 1.0
        self.weight = 1.0 - 0.55 * self.zmask
        cm = zero(self.b, c)
        mm = zero(self.b, m)
        self.spec = torch.cat(
            (
                torch.stack((cm - 2.0, cm + 2.0, cm + 0.15, self.weight, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + 0.022, mm, mm), dim=-1),
            ),
            dim=1,
        )

        # Disclose only local valve directions; cross-unit recycle & shared header remain undisclosed.
        # Local 2x2 Jacobian is strongly full-rank (condition number ~3):
        #   - Cold feed valve j: cools outlet quality (-x_j) and fills buffer tank (+h_j)
        #   - Reboiler/boiloff trim valve n+j: heats outlet quality (+x_j) and increases boiloff/drain (-h_j)
        sgn = zero(self.b, c, m)
        for j in range(self.n):
            sgn[:, j, j] = -1.0
            sgn[:, self.n + j, j] = 1.0
            sgn[:, j, self.n + j] = 1.0
            sgn[:, self.n + j, self.n + j] = -1.0
        known = (sgn != 0).float()
        visibility = u(self.b, c, m)
        if prior == "none":
            known.zero_()
        elif prior == "mixed":
            known = known * (visibility < 0.65).float()
        self.prior = torch.stack((torch.ones_like(known), sgn * known, known), dim=-1)

        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = self.can_read
        self.snap[:, c:, 7:9] = 1.0
        self.snap[:, c:, 9] = self.role
        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, device=dev, generator=g) * 0.005
        self.hist = zero(self.b, self.w + 1, c + m, F_REC)

        self._record(self.q, 0)
        self.hist[:, 0] = self.snap
        plateaus = (u(self.b, self.w // 13 + 1, m) - 0.5) * 0.55
        for i in range(self.w):
            f = ((plateaus[:, i // 13] - self.q) / self.rate).clamp(-1.0, 1.0)
            self._flow(f)
            self._record(f, i + 1)
            self.hist[:, i + 1] = self.snap

        self.time = 0
        self.target = self.goal1
        self.snap[:, :c, 3] = self.target
        self.hist[:, -1] = self.snap
        self.dead.zero_()

        self.archive: torch.Tensor | None = None
        if cfg.archive:
            self.archive = self.hist[:, None, : cfg.window + 1].clone()
            self.hist = self.hist[:, -cfg.window - 1 :].clone()

    def _flow(self, f: torch.Tensor) -> None:
        n = self.n
        self.q = (self.q + self.rate * f * self.mob).clamp(-1.0, 1.0)
        self.a = self.a + self.response * (self.q - self.a)
        u_feed, r_trim, p_hdr = self.a.split([n, n, 1], dim=-1)

        # Shared utility header allocation: sum(f_in) <= Q_cap.
        d_req = 1.0 + 0.65 * u_feed
        q_cap = self.avail * (1.0 + 0.35 * p_hdr) * n
        self.limit = torch.minimum(torch.ones_like(q_cap), q_cap / d_req.sum(dim=-1, keepdim=True).clamp_min(1e-4))
        f_in = d_req * self.limit
        c_out = 1.0 + 0.30 * r_trim

        # 4 substeps for unconditional CFL stability across topologies and scale z.
        sub_dt = 0.25 * self.dt[:, None]
        for _ in range(4):
            h_pos = self.h.clamp_min(0.02)
            root_h = h_pos.sqrt()
            f_out = c_out * root_h
            inter_h = torch.bmm(self.L_h, root_h[:, :, None]).squeeze(-1)
            inter_x = torch.bmm(self.L_x, self.x[:, :, None]).squeeze(-1)
            dh = (f_in - f_out + inter_h - self.demand_load) / self.area
            holdup_cap = self.tau_x * h_pos.clamp(0.4, 1.8)
            dx = (
                -self.k_in * (f_in - 1.0)
                + self.k_trim * r_trim
                - self.k_loss * self.x
                + inter_x
                + self.k_hx * (h_pos - 1.0)
                + self.q_load
            ) / holdup_cap
            self.h = (self.h + sub_dt * dh).clamp(0.02, 2.50)
            self.x = (self.x + sub_dt * dx).clamp(-4.0, 4.0)

    def _record(self, req: torch.Tensor, t: int) -> None:
        l_norm = (self.h - 1.0) / 0.50
        self.phys = torch.cat((self.x, l_norm), dim=1)
        self.y = self.phys + self.noise[:, t]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = req
        self.snap[:, self.c :, 4] = (self.q - self.a) * self.can_read
        self.snap[:, self.c :, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.can_read
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one header-buffer control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        active = (~self.dead).float()
        req = act * active[:, None] * self.mob
        old = self.a
        q0 = self.q
        self._flow(req)

        l_norm = (self.h - 1.0) / 0.50
        e = torch.cat((self.x, l_norm), dim=-1) - self.target
        off = (e.abs() - 0.15 * self.zmask).relu()
        travel = (self.a - old).abs()
        move = (self.q - q0).abs()
        loss = (
            (self.weight * off.square()).mean(1)
            + 0.022 * (travel / self.rate).square().mean(1)
            + 0.018 * (move / self.rate).mean(1)
        )
        x_lim = 1.45 if self.stress else 2.0
        h_lo = 0.25 if self.stress else 0.15
        h_hi = 1.75 if self.stress else 1.85
        bad = (self.x.abs() > x_lim).any(1) | (self.h < h_lo).any(1) | (self.h > h_hi).any(1)
        trip = (~self.dead) & bad
        self.dead = self.dead | bad
        cost = loss * active + 0.5 * trip.float() + 3.0 * self.dead.float()

        self.time += 1
        if self.time == self.steps // 4:
            self.avail = self.nominal * (0.68 if self.stress else 0.84)
            self.demand_load = self.demand_base * (1.45 if self.stress else 1.0)
            self.q_load = self.q_dist_base * (1.75 if self.stress else 1.0)
            self.mob = 1.0 - self.fault
        if self.time == self.steps // 2:
            self.target = self.goal2
        if self.time == (self.steps * 3) // 4:
            self.avail = self.nominal.clone()
            self.mob = torch.ones_like(self.mob)
            self.demand_load = torch.zeros_like(self.demand_load)
            self.q_load = torch.zeros_like(self.q_load)

        self._record(req, self.w + self.time)
        metrics = torch.stack(
            (
                off.mean(1) * active,
                travel.sum(1) * active,
                trip.float(),
                active,
                (e.abs() <= 0.15).float().mean(1) * active,
                move.sum(1) * active,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 4. 5-Category Training Ticket Sampler & Factory
# ===========================================================================
def _choose_prior(rng: random.Random, progress: float, blind_boost: bool = False) -> str:
    if progress < 0.08:
        weights = (0.75, 0.15, 0.10) if not blind_boost else (0.55, 0.25, 0.20)
    elif blind_boost:
        weights = (0.40, 0.30, 0.30)
    else:
        weights = (0.55, 0.25, 0.20)
    return rng.choices(PRIORS, weights=weights, k=1)[0]


def sample_ticket(
    seed: int,
    step: int,
    iters: int,
    shapes_mode: str = "mixed",
    mix_profile: str = "v4_balanced",
    fixed: str = "",
) -> tuple[dict[str, Any], int]:
    """Deterministically sample a 5-category training ticket and exploration noise seed.

    Enforces hard train/OOD and seed-band isolation:
        - `desc["seed"]` and `action_seed` are strictly in `[M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX]`.
        - Compositional networks (`thermal`, `header`) ONLY sample `z in (2,3,4,5)` and
          `topology in ('line', 'ring', 'star', 'islands')` (NEVER `tree`, NEVER `z >= 6`).
        - Never samples held-out evaluation families (`IndependentTanks`, `PairRig`).
    """
    if shapes_mode not in ("micro", "mixed", "siso"):
        raise ValueError(f"Unsupported shapes_mode: {shapes_mode!r}")
    if mix_profile not in ("v4_balanced", "synth_only", "field_only"):
        raise ValueError(f"Unsupported mix_profile: {mix_profile!r}")

    rng = random.Random(int(seed) * 1_000_003 + int(step))
    progress = float(step) / float(max(1, int(iters)))
    env_seed = rng.randint(M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX)
    action_seed = rng.randint(M4_TRAIN_SEED_MIN, M4_TRAIN_SEED_MAX)

    # Fixed-shape debug / compile mode.
    if fixed:
        if ":" in fixed:
            fam, z_str = fixed.split(":", 1)
            z = int(z_str)
            if fam not in ("thermal", "header"):
                raise ValueError(f"Unsupported fixed family: {fixed!r}")
            if z not in TRAIN_NET_Z:
                raise ValueError(f"Training z={z} violates hard train/OOD split {TRAIN_NET_Z}")
            topo = rng.choice(TRAIN_NET_TOPOLOGIES)
            mode = rng.choice(NET_MODES)
            stress = rng.random() < 0.5
            prior = _choose_prior(rng, progress)
            c, m = (2 * z, 3 * z + 1) if fam == "thermal" else (2 * z, 2 * z + 1)
            desc = dict(
                family=fam,
                category="compositional",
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
            return desc, action_seed
        c_str, m_str = fixed.lower().split("x", 1)
        c, m = int(c_str), int(m_str)
        reg = rng.choice(REGIMES)
        hist = "quiet" if reg in ("quiet", "boundary_quiet") else rng.choices(
            HISTORIES, weights=(0.52, 0.08, 0.16, 0.08, 0.16), k=1
        )[0]
        desc = dict(
            family="field",
            category="single_loop" if (c <= 2 and m <= 2) else "mimo",
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        return desc, action_seed

    # Field-only / synth-only ablation profiles, or SISO-only mode.
    if mix_profile in ("field_only", "synth_only") or shapes_mode == "siso":
        if shapes_mode == "siso":
            c, m = (1, 1)
            reg_pool = (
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
            family="field",
            category=cat,
            c=c,
            m=m,
            regime=reg,
            prior=_choose_prior(rng, progress),
            history=hist,
            seed=env_seed,
        )
        return desc, action_seed

    # ------------------------------------------------------------------
    # Default M.4 from-scratch 5-category balanced mix ("v4_balanced"):
    #   22% Single-loop
    #   18% Complex dynamics & anomalies
    #   25% Multivariable MIMO
    #   25% Compositional mechanistic networks (15% Thermal + 10% Header)
    #   10% Calm / boundary-quiet / low-info / causal-confounding drills
    # ------------------------------------------------------------------
    u_cat = rng.random()

    if u_cat < 0.22:
        # Category 1 (~22%): Single-loop & small-loop precision (prevents regression vs PI).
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
        # Category 2 (~18%): Complex dynamics & industrial anomalies.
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
        # Category 3 (~25%): Multivariable MIMO scale & coupling.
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
        # Category 4 (~25%): Compositional mechanistic networks from scratch.
        #   ~15% ThermalNetwork (0.65..0.80) + ~10% HeaderBufferNetwork (0.80..0.90)
        fam = "thermal" if u_cat < 0.80 else "header"
        z_choices = (2, 3) if shapes_mode == "micro" else TRAIN_NET_Z
        z = rng.choice(z_choices)
        topo = rng.choice(TRAIN_NET_TOPOLOGIES)
        mode = rng.choice(NET_MODES)
        stress = rng.random() < 0.50
        prior = _choose_prior(rng, progress)
        c, m = (2 * z, 3 * z + 1) if fam == "thermal" else (2 * z, 2 * z + 1)
        desc = dict(
            family=fam,
            category="compositional",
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
        return desc, action_seed

    # Category 5 (~10%): Calm, boundary-quiet, uninformative-history & causal-confounding drills.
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
        # Uninformative quiet prehistory with unknown prior: teaches calibrated caution.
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
) -> Field | ThermalNetwork | HeaderBufferNetwork:
    """Construct a training arena environment from a ticket dict produced by `sample_ticket`."""
    family = desc.get("family", "field")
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
        )
    if family == "thermal":
        return ThermalNetwork(
            cfg,
            b=int(batch),
            z=int(desc["z"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            topology=str(desc["topology"]),
            mode=str(desc.get("mode", "mixed")),
            prior=str(desc.get("prior", "full")),
            stress=bool(desc.get("stress", False)),
        )
    if family == "header":
        return HeaderBufferNetwork(
            cfg,
            b=int(batch),
            z=int(desc["z"]),
            seed=int(desc["seed"]),
            device=device,
            steps=int(steps),
            topology=str(desc["topology"]),
            mode=str(desc.get("mode", "mixed")),
            prior=str(desc.get("prior", "full")),
            stress=bool(desc.get("stress", False)),
        )
    raise ValueError(f"Unsupported training arena family: {family!r}")
