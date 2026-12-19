"""Strictly held-out evaluation environments, baselines, and benchmark suites for AIO M.4.

None of the held-out physics (`IndependentTanks`, `PairRig`) or OOD structural/scale
configurations (`topology='tree'`, `z >= 6`, `M4_DEV_SEED_BASE`, `M4_EVAL_SEED_BASE`)
are ever sampled by `aio.m4.arena.sample_ticket`.

Baselines (`hold_policy`, `BumplessPI`) use ONLY disclosed public observations and priors
(zero private plant gains, delays, topologies, or simulator states).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from aio.m4.arena import (
    F_REC,
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    Field,
    HeaderBufferNetwork,
    ThermalNetwork,
)

__all__ = [
    "IndependentTanks",
    "PairRig",
    "pairs",
    "hold_policy",
    "BumplessPI",
    "rollout_baseline",
    "tune_pi",
    "EvalCase",
    "DEV_CASES",
    "EVAL_CASES",
    "DEV_CASE_MAP",
    "EVAL_CASE_MAP",
    "make_eval_env",
]


def pairs(x: torch.Tensor) -> torch.Tensor:
    """Swap adjacent paired units `(2k, 2k+1)` along batch dimension 0."""
    if x.shape[0] % 2 != 0:
        raise ValueError(f"pairs() expects even batch size, got {x.shape[0]}")
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).reshape_as(x)


# ===========================================================================
# 1. IndependentTanks: Held-out nonlinear gravity-drained coupled vessels
# ===========================================================================
class IndependentTanks:
    """Independent nonlinear benchmark: two gravity-drained vessels on a shared header.

    Strictly evaluation-only (`fork(g)` rejects `g != 1`). Supports both `'cpu'` and `'cuda'`
    and optional archive prehistory when `cfg.archive == 1`.
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        seed: int,
        steps: int,
        inner: bool = False,
        device: Any = "cpu",
    ) -> None:
        if b < 1 or steps < 1:
            raise ValueError("b and steps must be positive integers")
        dev = torch.device(device)
        self.c = 2
        self.m = 2
        self.b = int(b)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.inner = bool(inner)
        self.w = int(cfg.window) * (1 + int(cfg.archive))

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        z = torch.zeros(self.b, 2, device=dev, dtype=torch.float32)
        o = z + 1.0
        self.q = z.clone()
        self.a = z.clone()
        self.zmask = z.clone()
        self.h = z + 1.0
        self.dt = torch.ones(self.b, device=dev, dtype=torch.float32) * 3.0
        self.valve = z.clone()
        self.i = z.clone()
        self.rate = o * 0.19
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.mob = o.clone()
        self.travel = z.clone()
        self.phys = z.clone()
        self.y = z.clone()
        self.noise = torch.randn(self.b, self.w + self.steps + 1, 2, generator=g, device=dev) * 0.007

        self.area = 6.0 + 6.0 * u(self.b, 2)
        self.k = 0.09 + 0.12 * u(self.b, 1)
        self.cap = 2.18 + 0.18 * u(self.b, 1)
        self.nom = 2.7 + u(self.b, 1) * 0.3
        self.des = 0.12 + 0.35 * u(self.b, 2)
        self.demand = 0.10 + 0.06 * u(self.b, 2)

        # Diagonal sign disclosed; off-diagonal left unknown because shared header can invert sign.
        ones_mat = torch.ones(self.b, 2, 2, device=dev, dtype=torch.float32)
        self.prior = torch.stack((ones_mat, ones_mat.clone(), ones_mat.clone()), dim=-1)
        self.prior[:, 0, 1, 1:] = 0.0
        self.prior[:, 1, 0, 1:] = 0.0

        self.spec = torch.cat(
            (
                torch.stack((z - 1.8, z + 1.8, z + 0.15, o, z, z), dim=-1),
                torch.stack((z - 1.0, z + 1.0, self.rate, z + 0.02, z, z), dim=-1),
            ),
            dim=1,
        )

        self.snap = torch.zeros(self.b, 4, F_REC, device=dev, dtype=torch.float32)
        self.snap[:, :, 1] = 1.0
        self.snap[:, 2:, 5] = 1.0
        self.snap[:, 2:, 7:9] = 1.0
        self.snap[:, 2:, 9] = 0.5 if self.inner else 1.0
        self.target = z.clone()
        self.hist = torch.zeros(self.b, self.w + 1, 4, F_REC, device=dev, dtype=torch.float32)

        self._record(z, 0)
        self.hist[:, 0] = self.snap
        cmd = z.clone()
        for t in range(self.w):
            if t % 11 == 0:
                cmd = 0.55 * (u(self.b, 2) - 0.5)
            f = ((cmd - self.q) / self.rate).clamp(-1.0, 1.0)
            self._physical(f, self.nom, 0.0)
            self._record(f, t + 1)
            self.hist[:, t + 1] = self.snap

        self.target = self.des
        self.snap[:, :2, 3] = self.des
        self.hist[:, -1] = self.snap
        self.dead.zero_()
        self.time = 0

        self.archive: torch.Tensor | None = None
        if cfg.archive:
            self.archive = self.hist[:, None, : cfg.window + 1].clone()
            self.hist = self.hist[:, -cfg.window - 1 :].clone()

    def fork(self, g: int) -> None:
        if int(g) != 1:
            raise ValueError("independent rig is evaluation only")

    def _physical(self, f: torch.Tensor, cap: torch.Tensor, demand: Any) -> None:
        self.q = (self.q + self.rate * f).clamp(-1.0, 1.0)
        tv = torch.zeros_like(self.q)
        for _ in range(4):
            if self.inner:
                error = self.q - self.a
                v = 0.94 * error + self.i
                raw = v.clamp(-1.0, 1.0)
                self.i = (self.i + 0.18 * error + 0.35 * (raw - v)).clamp(-1.0, 1.0)
            else:
                raw = self.q
            old = self.valve
            self.valve = old + 0.42 * (raw - old)
            tv = tv + (self.valve - old).abs()
            feed = 1.0 + 0.49 * self.valve
            feed = feed * torch.minimum(torch.ones_like(cap), cap / feed.sum(dim=1, keepdim=True).clamp_min(1e-4))
            self.a = (feed - 1.0) / 0.49
            root = self.h.clamp_min(0.01).sqrt()
            inter = self.k * (root.flip(1) - root)
            self.h = self.h + 0.25 * (feed - root + inter - demand) / self.area
        self.travel = tv

    def _record(self, action: torch.Tensor, t: int) -> None:
        self.phys = (self.h - 1.0) / 0.54
        self.y = self.phys + self.noise[:, t]
        self.snap[:, :2, 0] = self.y
        self.snap[:, :2, 3] = self.target
        self.snap[:, 2:, 0] = self.q
        self.snap[:, 2:, 3] = action
        self.snap[:, 2:, 4] = self.q - self.a
        self.snap[:, 2:, 6] = (self.valve.abs() > 0.985).float() * self.valve.sign()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with zero CPU syncs."""
        act = action.to(dtype=torch.float32)
        t = self.time
        live = (~self.dead).float()
        req = act * live[:, None] * self.mob
        old = self.q
        low = self.steps // 4 <= t < (self.steps * 3) // 4
        self._physical(req, self.cap if low else self.nom, self.demand if low else 0.0)

        err = ((self.h - 1.0) / 0.54 - self.target).abs()
        loss = (
            err.square().mean(1)
            + 0.02 * (self.travel / self.rate).square().mean(1)
            + 0.018 * ((old - self.q).abs() / self.rate).mean(1)
        )
        bad = ((self.h < 0.12) | (self.h > 1.95)).any(1)
        trip = bad & (~self.dead)
        self.dead = self.dead | bad
        cost = loss * live + 0.5 * trip.float() + 3.0 * self.dead.float()
        if t + 1 == (self.steps * 3) // 4:
            self.target = -0.45 * self.des
        self.time += 1
        self._record(req, self.w + self.time)
        metrics = torch.stack(
            (
                err.mean(1) * live,
                self.travel.sum(1) * live,
                trip.float(),
                live,
                (err <= 0.15).float().mean(1) * live,
                (self.q - old).abs().sum(1) * live,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 2. PairRig: Paired two-tap causal history identification diagnostic
# ===========================================================================
class PairRig:
    """Two-tap delayed paired plants with exact identical current state and quiet suffix.

    Tests genuine causal history utilization (`task in ('sign', 'delay')`,
    `where in ('recent', 'archive')`, `view in ('right', 'wrong', 'flat', 'told')`)
    with configurable `lag_pair` (e.g. `(1, 9)` or `(1, 20)`).
    """

    def __init__(
        self,
        cfg: Any,
        n: int,
        steps: int,
        seed: int,
        task: str,
        where: str,
        view: str,
        device: Any = "cpu",
        lag_pair: tuple[int, int] = (1, 9),
    ) -> None:
        if task not in ("sign", "delay"):
            raise ValueError(f"Unsupported PairRig task: {task!r}")
        if where not in ("recent", "archive"):
            raise ValueError(f"Unsupported PairRig where: {where!r}")
        if view not in ("right", "wrong", "flat", "told"):
            raise ValueError(f"Unsupported PairRig view: {view!r}")
        if n < 1 or steps < 1:
            raise ValueError("n and steps must be positive integers")
        l0, l1 = int(lag_pair[0]), int(lag_pair[1])
        if l0 < 1 or l1 < 1:
            raise ValueError(f"lag_pair entries must be >= 1, got {lag_pair!r}")

        dev = torch.device(device)
        self.b = b = 2 * int(n)
        self.c = 1
        self.m = 1
        self.dev = device
        self.groups = 1
        self.w = w = int(cfg.window)
        self.time = 0
        self.steps = int(steps)
        self.task = task
        self.where = where
        self.view = view
        self.lag_pair = (l0, l1)

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand((int(n), *shape), generator=g, device=dev, dtype=torch.float32).repeat_interleave(2, 0)

        self.sign = (
            torch.tensor([1.0, -1.0], device=dev, dtype=torch.float32).repeat(int(n))
            if task == "sign"
            else torch.ones(b, device=dev, dtype=torch.float32)
        )
        self.gain = self.sign * (0.7 + 0.6 * u())
        if task == "sign":
            self.lag = (u() * 4.0).long() + 1
            max_lag = 4
        else:
            self.lag = torch.tensor([l0, l1], device=dev, dtype=torch.long).repeat(int(n))
            max_lag = max(l0, l1)

        self.dt = u() * 9.0 + 1.0
        self.rate = q = torch.full((b, 1), 0.22, device=dev, dtype=torch.float32)
        self.q = torch.zeros_like(q)
        self.a = torch.zeros_like(q)
        self.y = torch.zeros_like(q)
        self.phys = torch.zeros_like(q)
        self.zmask = torch.zeros_like(q)
        self.mob = torch.ones_like(q)
        self.dead = torch.zeros(b, device=dev, dtype=torch.bool)

        self.buf_offset = max_lag + 2
        self.buf = torch.zeros(b, self.steps + self.buf_offset + 2, device=dev, dtype=torch.float32)
        self.target = (u(1) > 0.5).float() * 0.9 - 0.45

        self.prior = torch.zeros(b, 1, 1, 3, device=dev, dtype=torch.float32)
        self.prior[:, :, :, 0] = 1.0
        if task == "delay" or view == "told":
            self.prior[:, 0, 0, 1] = self.sign
            self.prior[:, :, :, 2] = 1.0

        spec_base = torch.tensor(
            [[-2.2, 2.2, 0.15, 1.0, 0.0, 0.0], [-1.0, 1.0, 0.22, 0.02, 0.0, 0.0]],
            device=dev,
            dtype=torch.float32,
        )
        self.spec = spec_base.unsqueeze(0).expand(b, -1, -1).clone()

        # Construct aligned causal history with exact quiet tail removing all in-flight inputs.
        quiet_tail = max_lag + 6 + int(cfg.fast) + 1
        if quiet_tail + 4 > w + 1:
            raise ValueError(
                f"cfg.window={w} too short for max_lag={max_lag} and cfg.fast={cfg.fast} "
                f"(need at least {quiet_tail + 3})"
            )
        z_rec = torch.zeros(b, w + 1, 2, F_REC, device=dev, dtype=torch.float32)
        z_rec[:, :, :, 1] = 1.0
        z_rec[:, :, 1, 7:10] = 1.0
        episode = z_rec.clone()

        r = (u((w + 4) // 4) * 2.0 - 1.0).repeat_interleave(4, dim=1)[:, : w + 1] * 0.55
        r[:, -quiet_tail:] = 0.0
        r[:, :2] = 0.0
        a = torch.zeros_like(r)
        for t in range(1, w + 1):
            a[:, t] = a[:, t - 1] + (r[:, t] - a[:, t - 1]).clamp(-0.22, 0.22)
        if float(a.diff(dim=1).abs().max()) > 0.22001:
            raise ValueError("invalid stroke in PairRig history")

        t_grid = torch.arange(w + 1, device=dev)[None, :] - self.lag[:, None]
        y = self.gain[:, None] * (
            0.68 * a.gather(1, t_grid.clamp_min(0)) + 0.32 * a.gather(1, (t_grid - 1).clamp_min(0))
        )
        episode[:, :, 0, 0] = y
        episode[:, :, 1, 0] = a
        episode[:, 1:, 1, 3] = a.diff(dim=1) / 0.22

        # Verify exact matched quiet fast suffix across both units of every pair.
        if not torch.equal(episode[:, -int(cfg.fast) - 1 :], z_rec[:, -int(cfg.fast) - 1 :]):
            raise ValueError("PairRig suffix mismatch: in-flight input leaked into fast suffix")

        if view == "wrong":
            episode = pairs(episode)
        elif view in ("flat", "told"):
            episode = z_rec.clone()

        self.archive: torch.Tensor | None = episode[:, None].clone() if where == "archive" else None
        self.hist = z_rec.clone() if where == "archive" else episode
        self.hist[:, -1, 0, 3] = self.target[:, 0]
        self.snap = self.hist[:, -1].clone()
        if not torch.equal(self.snap, pairs(self.snap)):
            raise ValueError("PairRig current input mismatch between paired units")

    def fork(self, g: int) -> None:
        if int(g) != 1:
            raise ValueError(f"PairRig is evaluation only, got groups={g}")

    def step(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with zero CPU syncs."""
        a_in = act.to(dtype=torch.float32) * self.mob * (~self.dead)[:, None].float()
        u = (self.q + a_in * self.rate).clamp(-1.0, 1.0)
        dist = (u - self.q)[:, 0].abs()
        self.time += 1
        self.buf[:, self.buf_offset + self.time] = u[:, 0]
        p = self.buf_offset + self.time - self.lag[:, None]
        self.y = self.gain[:, None] * (0.68 * self.buf.gather(1, p) + 0.32 * self.buf.gather(1, p - 1))
        self.phys = self.y
        self.snap[:, 0, 0] = self.y[:, 0]
        self.snap[:, 1, 0] = u[:, 0]
        self.snap[:, 1, 3] = a_in[:, 0]
        err = (self.target - self.y)[:, 0].abs()
        self.q = u
        self.a = u
        z = torch.zeros_like(dist)
        cost = err.square() + 0.02 * (dist / 0.22).square() + 0.018 * (dist / 0.22)
        metrics = torch.stack((err, dist, z, z + 1.0, (err <= 0.15).float(), dist), dim=-1)
        return cost, metrics


# ===========================================================================
# 3. Public-Observation Baselines: hold_policy & BumplessPI + dev tuning
# ===========================================================================
def hold_policy(env: Any, tick: int) -> torch.Tensor:
    """Zero-action hold baseline using only public MV shape."""
    return torch.zeros_like(env.q)


class BumplessPI:
    """Bumpless incremental PI using ONLY disclosed public prior and measurements.

    Zero access to private plant gains, delays, topologies, or true noise-free states.
    """

    def __init__(self, kp: float, ki: float, kick: float = 1.0) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kick = float(kick)
        self.prev: torch.Tensor | None = None

    def reset(self) -> None:
        self.prev = None

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        err = env.target - env.y
        tol = env.spec[:, : env.c, 2]
        z = err.sign() * (err.abs() - tol).relu()
        err = torch.where(env.zmask.bool(), z, err)
        sign = env.prior[:, :, :, 1]
        # Signed mixing strictly on the disclosed public prior graph.
        signal = (err[:, :, None] * sign).sum(dim=1) / sign.abs().sum(dim=1).clamp_min(1.0).sqrt()
        if self.prev is None:
            self.prev = (1.0 - self.kick) * signal
        q = (self.kp * (signal - self.prev) + self.ki * signal) / env.rate
        self.prev = signal
        return q.clamp(-1.0, 1.0)


@torch.no_grad()
def rollout_baseline(
    env: Any,
    policy_fn: Callable[[Any, int], torch.Tensor],
    steps: int | None = None,
) -> dict[str, torch.Tensor]:
    """Run a deterministic baseline policy on `env` and return episode digest metrics."""
    horizon = int(env.steps if steps is None else steps)
    b = env.q.shape[0]
    scores = env.q.new_empty(b, horizon, 7)
    for tick in range(horizon):
        act = policy_fn(env, tick)
        cost, metrics = env.step(act)
        scores[:, tick, 0] = cost
        scores[:, tick, 1:] = metrics
    x = scores.double().cpu()
    s = x.sum(dim=1)
    return dict(
        J=s[:, 0] / horizon,
        iae=s[:, 1] / horizon,
        travel=s[:, 2],
        trip=s[:, 3],
        live=s[:, 4],
        in_band=s[:, 5] / horizon,
        cmd_travel=s[:, 6],
    )


DEFAULT_PI_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.12, 0.025),
    (0.12, 0.09),
    (0.12, 0.22),
    (0.42, 0.025),
    (0.42, 0.09),
    (0.42, 0.22),
    (0.90, 0.025),
    (0.90, 0.09),
    (0.90, 0.22),
)

EXPANDED_PI_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    *(
        (p, i)
        for p in (0.04, 0.12, 0.26, 0.42, 0.70, 1.10, 1.65)
        for i in (0.01, 0.03, 0.07, 0.15, 0.30)
    ),
)


@torch.no_grad()
def tune_pi(
    cfg: Any,
    case: EvalCase | str | dict[str, Any],
    steps: int,
    dev_seed: int,
    b: int = 20,
    device: Any = "cpu",
    grid: tuple[tuple[float, float], ...] | list[tuple[float, float]] | None = None,
    expanded: bool = False,
) -> tuple[float, float]:
    """Tune `BumplessPI(kp, ki)` strictly on an independent dev seed (never eval seeds)."""
    options = grid if grid is not None else (EXPANDED_PI_GRID if expanded else DEFAULT_PI_GRID)
    best_pair = (0.0, 0.0)
    best_j = float("inf")
    for kp, ki in options:
        env = make_eval_env(cfg, case, b=b, steps=steps, seed=dev_seed, device=device)
        pi = BumplessPI(kp, ki)
        res = rollout_baseline(env, pi, steps=steps)
        j_val = float(res["J"].mean().item())
        if j_val < best_j:
            best_j = j_val
            best_pair = (float(kp), float(ki))
    return best_pair


# ===========================================================================
# 4. Benchmark Suites Covering All M.4 Pillars (Strict Dev / Eval Separation)
# ===========================================================================
@dataclass(frozen=True)
class EvalCase:
    """Declarative specification for one dev or held-out evaluation benchmark case."""

    name: str
    pillar: str
    family: str
    seed: int
    prior: str = "full"
    # Field parameters
    c: int = 1
    m: int = 1
    regime: str = "ordinary"
    history: str = "random"
    # ThermalNetwork / HeaderBufferNetwork parameters
    z: int = 2
    topology: str = "tree"
    mode: str = "mixed"
    stress: bool = False
    # IndependentTanks parameter
    inner: bool = False
    # PairRig parameters
    task: str = "sign"
    where: str = "recent"
    view: str = "right"
    lag_pair: tuple[int, int] = (1, 9)


def _build_suite(seed_base: int) -> tuple[EvalCase, ...]:
    """Build the complete multi-pillar benchmark suite anchored at `seed_base`."""
    specs: list[dict[str, Any]] = [
        # Pillar 1: Basic control
        dict(name="single", pillar="basic", family="field", c=1, m=1, regime="ordinary", prior="full", history="random"),
        dict(name="quiet", pillar="basic", family="field", c=1, m=1, regime="quiet", prior="full", history="quiet"),
        dict(name="boundary_quiet", pillar="basic", family="field", c=1, m=1, regime="boundary_quiet", prior="full", history="quiet"),
        dict(name="slow", pillar="basic", family="field", c=1, m=1, regime="slow", prior="full", history="random"),
        dict(name="long_deadtime", pillar="basic", family="field", c=1, m=1, regime="long_deadtime", prior="full", history="random"),
        dict(name="inverse", pillar="basic", family="field", c=1, m=1, regime="inverse", prior="full", history="random"),
        dict(name="inventory", pillar="basic", family="field", c=2, m=1, regime="inventory", prior="full", history="pi"),
        # Pillar 2: History adaptation (blind single-loop + paired sign/delay on recent & archive)
        dict(name="single_blind", pillar="history", family="field", c=1, m=1, regime="ordinary", prior="none", history="random", paired_with_single=True),
        dict(name="pair_sign_recent", pillar="history", family="pair", c=1, m=1, prior="none", task="sign", where="recent", view="right", lag_pair=(1, 9)),
        dict(name="pair_sign_archive", pillar="history", family="pair", c=1, m=1, prior="none", task="sign", where="archive", view="right", lag_pair=(1, 9)),
        dict(name="pair_delay_recent", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="recent", view="right", lag_pair=(1, 9)),
        dict(name="pair_delay_archive", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="archive", view="right", lag_pair=(1, 9)),
        dict(name="pair_delay20_recent", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="recent", view="right", lag_pair=(1, 20)),
        dict(name="pair_delay20_archive", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="archive", view="right", lag_pair=(1, 20)),
        # Pillar 3: Structural generalization (OOD topologies & independent nonlinear plants)
        dict(name="thermal_tree_5z_stress", pillar="structural", family="thermal", c=10, m=16, z=5, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="header_tree_5z_stress", pillar="structural", family="header", c=10, m=11, z=5, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="transfer_direct", pillar="structural", family="tank", c=2, m=2, prior="full", inner=False),
        dict(name="transfer_inner", pillar="structural", family="tank", c=2, m=2, prior="full", inner=True),
        # Pillar 4: Scale generalization (8x5 through 48x20 & OOD z=7 tree stress)
        dict(name="mix_8x5", pillar="scale", family="field", c=8, m=5, regime="shift", prior="full", history="random"),
        dict(name="big_12x5", pillar="scale", family="field", c=12, m=5, regime="ordinary", prior="full", history="random"),
        dict(name="mimo_24x10", pillar="scale", family="field", c=24, m=10, regime="shift", prior="full", history="random"),
        dict(name="mimo_48x20", pillar="scale", family="field", c=48, m=20, regime="ordinary", prior="full", history="random"),
        dict(name="thermal_tree_7z_stress", pillar="scale", family="thermal", c=14, m=22, z=7, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="header_tree_7z_stress", pillar="scale", family="header", c=14, m=15, z=7, topology="tree", mode="mixed", prior="full", stress=True),
        # Pillar 5: Anomaly & field handling
        dict(name="cascade", pillar="anomaly", family="field", c=2, m=2, regime="cascade", prior="full", history="pi"),
        dict(name="outage", pillar="anomaly", family="field", c=4, m=3, regime="outage", prior="full", history="random"),
        dict(name="zoh_quant", pillar="anomaly", family="field", c=1, m=1, regime="zoh_quant", prior="full", history="random"),
        dict(name="stiction", pillar="anomaly", family="field", c=1, m=1, regime="stiction", prior="full", history="random"),
        dict(name="coupled_confounded", pillar="anomaly", family="field", c=2, m=2, regime="coupled", prior="full", history="confounded_pi"),
    ]
    cases: list[EvalCase] = []
    for idx, raw in enumerate(specs):
        paired = raw.pop("paired_with_single", False)
        case_seed = seed_base if paired else (seed_base + idx * 100)
        cases.append(EvalCase(seed=case_seed, **raw))
    return tuple(cases)


DEV_CASES: tuple[EvalCase, ...] = _build_suite(M4_DEV_SEED_BASE)
EVAL_CASES: tuple[EvalCase, ...] = _build_suite(M4_EVAL_SEED_BASE)
DEV_CASE_MAP: dict[str, EvalCase] = {c.name: c for c in DEV_CASES}
EVAL_CASE_MAP: dict[str, EvalCase] = {c.name: c for c in EVAL_CASES}


def _resolve_case(case: EvalCase | str | dict[str, Any]) -> EvalCase:
    if isinstance(case, EvalCase):
        return case
    if isinstance(case, str):
        if case in EVAL_CASE_MAP:
            return EVAL_CASE_MAP[case]
        if case in DEV_CASE_MAP:
            return DEV_CASE_MAP[case]
        raise KeyError(f"Unknown eval case name: {case!r}")
    if isinstance(case, dict):
        d = dict(case)
        d.setdefault("name", "custom")
        d.setdefault("pillar", "custom")
        d.setdefault("seed", M4_EVAL_SEED_BASE)
        return EvalCase(**d)
    raise TypeError(f"Unsupported case specification type: {type(case)!r}")


def make_eval_env(
    cfg: Any,
    case: EvalCase | str | dict[str, Any],
    b: int,
    steps: int,
    seed: int | None = None,
    device: Any = "cpu",
    view: str | None = None,
) -> Field | ThermalNetwork | HeaderBufferNetwork | IndependentTanks | PairRig:
    """Instantiate an evaluation environment for `case` on `device`."""
    spec = _resolve_case(case)
    run_seed = spec.seed if seed is None else int(seed)

    if spec.family == "field":
        return Field(
            cfg,
            b=int(b),
            c=spec.c,
            m=spec.m,
            seed=run_seed,
            device=device,
            regime=spec.regime,
            steps=int(steps),
            prior=spec.prior,
            history=spec.history,
        )
    if spec.family == "thermal":
        return ThermalNetwork(
            cfg,
            b=int(b),
            z=spec.z,
            seed=run_seed,
            device=device,
            steps=int(steps),
            topology=spec.topology,
            mode=spec.mode,
            prior=spec.prior,
            stress=spec.stress,
        )
    if spec.family == "header":
        return HeaderBufferNetwork(
            cfg,
            b=int(b),
            z=spec.z,
            seed=run_seed,
            device=device,
            steps=int(steps),
            topology=spec.topology,
            mode=spec.mode,
            prior=spec.prior,
            stress=spec.stress,
        )
    if spec.family == "tank":
        return IndependentTanks(
            cfg,
            b=int(b),
            seed=run_seed,
            steps=int(steps),
            inner=spec.inner,
            device=device,
        )
    if spec.family == "pair":
        b_int = int(b)
        if b_int < 2 or b_int % 2 != 0:
            raise ValueError(f"PairRig requires an even batch size b >= 2, got b={b}")
        return PairRig(
            cfg,
            n=b_int // 2,
            steps=int(steps),
            seed=run_seed,
            task=spec.task,
            where=spec.where,
            view=spec.view if view is None else view,
            device=device,
            lag_pair=spec.lag_pair,
        )
    raise ValueError(f"Unsupported eval family: {spec.family!r}")
