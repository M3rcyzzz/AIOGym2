"""Strictly held-out evaluation environments, baselines, and benchmark suites for AIO M.4.

None of the held-out physics (`IndependentTanks`, `PairRig`, `DelayChoiceRig`,
`DelayCommitRig`, `CompressedAirHeaderPlant`, `ColinearOutageRig`) or OOD structural/scale
configurations (`topology='tree'`, `z >= 6`, `M4_DEV_SEED_BASE`, `M4_EVAL_SEED_BASE`) are
ever sampled by `aio.m4.arena.sample_ticket`. `CompressedAirHeaderPlant` is strictly
blind-only and is NEVER included in `DEV_CASES` or training.

Public baselines (`hold_policy`, `BumplessPI`, `CumGainBaseline`, `FeedbackOnlyDelayBaseline`)
use ONLY disclosed public observations and priors (zero private plant gains, delays,
topologies, or states). `DelayAwareHeuristic` (legacy alias `OracleDelayUpper`) is explicitly
marked as a simulator-privileged delay-aware operating heuristic — NOT a mathematically
proven convex upper bound — for offline delay-identification audits (#416, #426) and is NEVER
used by any deployed policy.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch

from aio.m4.arena import (
    COMPOSITIONAL_CLASSES,
    F_REC,
    M4_DEV_SEED_BASE,
    M4_EVAL_SEED_BASE,
    Field,
    HeaderBufferNetwork,
    HeatExchangerRecycleNet,
    ParallelUtilityNetwork,
    PhysicalField,
    QualityInventoryNet,
    ThermalNetwork,
)

__all__ = [
    "IndependentTanks",
    "PairRig",
    "DelayChoiceRig",
    "DelayCommitRig",
    "AIR_LOAD_PROFILES",
    "AIR_LOAD_PROFILE_ALIASES",
    "CompressedAirHeaderPlant",
    "ColinearOutageRig",
    "SamePlantRateRig",
    "summarize_physical_time_metrics",
    "pairs",
    "hold_policy",
    "BumplessPI",
    "AirHeaderSitePI",
    "EdgeLimitGuard",
    "ORDER_SWAP_DOMAINS",
    "ORDER_SWAP_DEV_OFFSETS",
    "order_swap_audit",
    "CumGainBaseline",
    "cum_gain_baseline",
    "FeedbackOnlyDelayBaseline",
    "feedback_only_delay_baseline",
    "DelayAwareHeuristic",
    "delay_aware_heuristic",
    "OracleDelayUpper",
    "oracle_delay_upper",
    "rollout_baseline",
    "DEFAULT_PI_GRID",
    "EXPANDED_PI_GRID",
    "PI_KP_161",
    "PI_KI_161",
    "PI_GRID_161",
    "tune_pi",
    "tune_pi_expanded",
    "EvalCase",
    "DEV_CASES",
    "EVAL_CASES",
    "DEV_CASE_MAP",
    "EVAL_CASE_MAP",
    "M4_DEV_SELECTION_OFFSET",
    "EXPOSED_M4_EVAL_REGRESSION_NAMES",
    "classify_seed_band",
    "assert_seed_split",
    "build_exposed_m4_eval_ledger",
    "build_disjoint_dev_selection_manifest",
    "audit_seed_disjointness",
    "SignFlipEnvWrapper",
    "sign_symmetry_audit",
    "dv_phase_audit",
    "FeedforwardTimingRig",
    "UnseenPipeFeedforwardPlant",
    "feedforward_timing_audit",
    "ArchiveOrderPipelinePlant",
    "SharedHeaderDelaySwitchPlant",
    "archive_order_audit",
    "CrossLoopHeaderPlant",
    "cross_loop_audit",
    "make_eval_env",
]


def pairs(x: torch.Tensor) -> torch.Tensor:
    """Swap adjacent paired units `(2k, 2k+1)` along batch dimension 0."""
    if x.shape[0] % 2 != 0:
        raise ValueError(f"pairs() expects even batch size, got {x.shape[0]}")
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).reshape_as(x)


def _first_in_band_run(band: torch.Tensor, start_idx: int, win: int) -> torch.Tensor:
    """Return ticks from `start_idx` until `win` consecutive True ticks in `band`, or `T` if none."""
    ng, t = band.shape
    out = torch.full((ng,), float(t), dtype=torch.float64)
    if t <= start_idx:
        return out
    found = torch.zeros(ng, dtype=torch.bool)
    streak = torch.zeros(ng, dtype=torch.long)
    for k in range(start_idx, t):
        streak = torch.where(band[:, k], streak + 1, torch.zeros_like(streak))
        hit = (~found) & (streak >= win)
        if bool(hit.any()):
            enter_offset = float((k - win + 1) - start_idx)
            out = torch.where(hit, torch.full_like(out, enter_offset), out)
            found = found | hit
    return out


# ===========================================================================
# 1. IndependentTanks: Held-out nonlinear gravity-drained coupled vessels
# ===========================================================================
class IndependentTanks:
    """Independent nonlinear benchmark: two gravity-drained vessels on a shared header.

    Strictly evaluation-only (`fork(g)` rejects `g != 1`). Supports both `'cpu'` and `'cuda'`,
    arbitrary archive chunk count `archive_k`, and the full 8-metric contract
    (`last_max_viol`, `last_any_viol`, `last_econ_cost`).
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        seed: int,
        steps: int,
        inner: bool = False,
        device: Any = "cpu",
        archive_k: Optional[int] = None,
    ) -> None:
        if b < 1 or steps < 1:
            raise ValueError("b and steps must be positive integers")
        win = int(cfg.window)
        k_arch = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
        if k_arch < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arch}")

        dev = torch.device(device)
        self.c = 2
        self.m = 2
        self.b = int(b)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.inner = bool(inner)
        self.win = win
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)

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

        self.last_max_viol = torch.zeros(self.b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(self.b, device=dev, dtype=torch.float32)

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

        self.archive: Optional[torch.Tensor] = None
        if k_arch > 0:
            chunks = [self.hist[:, j * win : (j + 1) * win + 1] for j in range(k_arch)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = self.hist[:, -win - 1 :].clone()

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
        prev_dead = self.dead
        live = (~prev_dead).float()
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
        viol_vec = torch.maximum((0.12 - self.h).relu(), (self.h - 1.95).relu()) / 0.54
        num_fail_now = ~torch.isfinite(loss)
        bad_proc = ((self.h < 0.12) | (self.h > 1.95)).any(1)
        bad = bad_proc | num_fail_now
        trip = bad & (~prev_dead)
        self.dead = prev_dead | bad
        self.last_max_viol = viol_vec.amax(dim=1) * live
        self.last_any_viol = ((viol_vec > 0.0).any(dim=1) | bad) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        raw_op = torch.nan_to_num(loss * live, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * trip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = (bad_proc & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(live)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        cost = loss * live + post_ev
        if t + 1 == (self.steps * 3) // 4:
            self.target = -0.45 * self.des
        self.time += 1
        self._record(req, self.w + self.time)
        _spec_ok = err <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(1) * live
        self.last_spec_all_in_band = _spec_ok.all(1).float() * live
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
    with configurable `lag_pair` (e.g. `(1, 9)`, `(1, 20)`, or `(1, 48)`).

    Note (#416 regression note):
        On `task == "delay"`, gain sign is ALREADY disclosed in `prior`, so `view == "told"`
        is bit-for-bit identical to `view == "flat"` (it does NOT disclose delay). Furthermore,
        on `PairRig(task="delay")`, order-invariant cumulative gain `sum(y)/sum(u)` can benefit
        over `flat` without identifying delay timing. Keep `PairRig` as regression and use
        `DelayChoiceRig` + `CumGainBaseline` + `OracleDelayUpper` for decision-separating
        delay identification audits.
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
        self.seed = int(seed)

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

        self.last_max_viol = torch.zeros(b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(b, device=dev, dtype=torch.float32)

        self.buf_offset = max_lag + 2
        self.buf = torch.zeros(b, self.steps + self.buf_offset + 2, device=dev, dtype=torch.float32)
        self.target = (u(1) > 0.5).float() * 0.9 - 0.45

        self.prior = torch.zeros(b, 1, 1, 3, device=dev, dtype=torch.float32)
        self.prior[:, :, :, 0] = 1.0
        if task == "delay" or view == "told":
            self.prior[:, 0, 0, 1] = self.sign
            self.prior[:, :, :, 2] = 1.0

        # Generator-owned sampling identity & actual prior visibility (row-aligned; permutes with physical rows, #547)
        self.parent_ids: tuple[str, ...] = tuple(
            f"pair_{task}:{where}:s{int(seed)}:p{i // 2}" for i in range(b)
        )
        if task == "sign":
            self.variant_names: tuple[str, ...] = tuple("pos" if i % 2 == 0 else "neg" for i in range(b))
        else:
            self.variant_names = tuple(f"lag{l0}" if i % 2 == 0 else f"lag{l1}" for i in range(b))
        self.unit_permissions: tuple[Literal["public", "unpaired"], ...] = tuple(
            "public" if float(self.prior[i, 0, 0, 2].item()) > 0.5 else "unpaired" for i in range(b)
        )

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

        self.archive: Optional[torch.Tensor] = episode[:, None].clone() if where == "archive" else None
        self.hist = z_rec.clone() if where == "archive" else episode
        self.hist[:, -1, 0, 3] = self.target[:, 0]
        self.snap = self.hist[:, -1].clone()
        if not torch.equal(self.snap, pairs(self.snap)):
            raise ValueError("PairRig current input mismatch between paired units")

    def permute_rows(self, order: Sequence[int]) -> "PairRig":
        """Permute physical rows AND generator-owned parent/variant/permission metadata in lockstep (#547)."""
        idx = [int(i) for i in order]
        if len(idx) != self.b or sorted(idx) != list(range(self.b)):
            raise ValueError(f"order must be a permutation of 0..{self.b - 1}, got {idx}")
        idx_t = torch.tensor(idx, device=self.hist.device, dtype=torch.long)
        for attr in (
            "sign",
            "gain",
            "lag",
            "dt",
            "rate",
            "q",
            "a",
            "y",
            "phys",
            "zmask",
            "mob",
            "dead",
            "last_max_viol",
            "last_any_viol",
            "last_econ_cost",
            "buf",
            "target",
            "prior",
            "spec",
            "hist",
            "snap",
        ):
            setattr(self, attr, getattr(self, attr).index_select(0, idx_t).clone())
        if self.archive is not None:
            self.archive = self.archive.index_select(0, idx_t).clone()
        self.parent_ids = tuple(self.parent_ids[i] for i in idx)
        self.variant_names = tuple(self.variant_names[i] for i in idx)
        self.unit_permissions = tuple(self.unit_permissions[i] for i in idx)
        return self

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
        viol = (self.y[:, 0].abs() - 2.2).relu()
        self.last_max_viol = viol
        self.last_any_viol = viol > 0.0
        self.last_econ_cost = z
        cost = err.square() + 0.02 * (dist / 0.22).square() + 0.018 * (dist / 0.22)
        metrics = torch.stack((err, dist, z, z + 1.0, (err <= 0.15).float(), dist), dim=-1)
        return cost, metrics


# ===========================================================================
# 2b. DelayChoiceRig: Decision-Separating Delay Identification Benchmark (#416)
# ===========================================================================
class DelayChoiceRig:
    """Paired C=1, M=2 decision-separating delay identification benchmark (Issue #416).

    - **MV0** is cheap (`move_weight=0.01`, `price=0.0`) with **unknown delay**
      `lag0 in lag_pair` (default `(1, 14)`: even units fast=1, odd units slow=14).
    - **MV1** is expensive (`move_weight=0.08`, `price=0.20` visible in `spec[:, C:, 5]`)
      and **immediate** (`lag1 = 1`).
    - Both units in each pair have bit-exact identical current PV (`0.0`), target,
      last `cfg.fast + 1` quiet ticks (`>= 6` ticks), known positive sign `[1, +1, 1]`,
      known static gain (`+1.0` on both MVs), visible permissions, and exact identical
      cumulative historical gain `sum(y) / sum(u0) == +1.0`.
    - A deadline tracking penalty (ramping up sharply for `t >= deadline`, default `10`,
      through `t = 48`) strictly separates the optimal first-phase actions:
        * Fast plant (`lag0 = 1`): cheap MV0 arrives immediately -> use MV0, spare MV1.
        * Slow plant (`lag0 = 14`): cheap MV0 arrives AFTER the deadline -> use expensive
          immediate MV1 early, then hand off cleanly to cheap MV0 as MV0 arrives.
    - Note: since sign and static gain are already public, `view="told"` is identical to
      `view="flat"`; use `FeedbackOnlyDelayBaseline` (zero-history post-takeover feedback
      diagnostic), `DelayAwareHeuristic` (delay-aware operating heuristic, NOT a convex
      upper bound; legacy alias `OracleDelayUpper`), and `CumGainBaseline` (order-invariant
      timing-blind baseline, `J_right == J_wrong`) as diagnostic comparators (#416, #426).
    """

    def __init__(
        self,
        cfg: Any,
        n: int,
        steps: int = 48,
        seed: int = M4_EVAL_SEED_BASE,
        where: str = "recent",
        view: str = "right",
        device: Any = "cpu",
        lag_pair: tuple[int, int] = (1, 14),
        deadline: int = 10,
        *,
        w_pre: float = 1.0,
        w_post: float = 6.0,
        rate_pair: tuple[float, float] = (0.22, 0.22),
        quiet_margin: int = 6,
    ) -> None:
        if where not in ("recent", "archive"):
            raise ValueError(f"Unsupported DelayChoiceRig where: {where!r}")
        if view not in ("right", "wrong", "flat", "told"):
            raise ValueError(f"Unsupported DelayChoiceRig view: {view!r}")
        if n < 1 or steps < 1:
            raise ValueError("n and steps must be positive integers")
        l0, l1 = int(lag_pair[0]), int(lag_pair[1])
        if l0 < 1 or l1 < 1 or l0 >= l1:
            raise ValueError(f"DelayChoiceRig requires 1 <= lag_pair[0] < lag_pair[1], got {lag_pair!r}")
        r0, r1 = float(rate_pair[0]), float(rate_pair[1])
        if r0 <= 0.0 or r1 <= 0.0:
            raise ValueError(f"DelayChoiceRig requires positive rate_pair, got {rate_pair!r}")

        dev = torch.device(device)
        self.b = b = 2 * int(n)
        self.c = 1
        self.m = 2
        self.dev = device
        self.groups = 1
        self.w = w = int(cfg.window)
        self.time = 0
        self.steps = int(steps)
        self.where = where
        self.view = view
        self.lag_pair = (l0, l1)
        self.deadline = int(deadline)
        self.w_pre = float(w_pre)
        self.w_post = float(w_post)
        self.rate_pair = (r0, r1)
        # First 0-based decision tick where fast vs slow PV can diverge under identical pre-feedback actions:
        # decision k=0 writes buf[offset+1], which enters y at self.time = l0 + 1 (observed at decision k = l0 + 1).
        self.t_first_disc: int = l0 + 1

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand((int(n), *shape), generator=g, device=dev, dtype=torch.float32).repeat_interleave(2, 0)

        # Known identical positive static gain (+1.0) on both MV0 and MV1.
        self.sign = torch.ones(b, 2, device=dev, dtype=torch.float32)
        self.gain = torch.ones(b, 2, device=dev, dtype=torch.float32)
        self.lag = torch.tensor([l0, l1], device=dev, dtype=torch.long).repeat(int(n))
        self.lag_mv1 = torch.ones(b, device=dev, dtype=torch.long)
        max_lag = max(l0, l1)

        self.dt = u() * 4.0 + 1.0
        self.rate = torch.tensor([r0, r1], device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1).clone()
        self.move_weights = torch.tensor([0.01, 0.08], device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1).clone()
        self.price = torch.tensor([0.0, 0.20], device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1).clone()
        self.q = torch.zeros(b, 2, device=dev, dtype=torch.float32)
        self.a = torch.zeros(b, 2, device=dev, dtype=torch.float32)
        self.y = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        self.phys = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        self.zmask = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        self.mob = torch.ones(b, 2, device=dev, dtype=torch.float32)
        self.dead = torch.zeros(b, device=dev, dtype=torch.bool)

        self.last_max_viol = torch.zeros(b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(b, device=dev, dtype=torch.float32)

        self.buf_offset = max_lag + 2
        self.buf = torch.zeros(b, self.steps + self.buf_offset + 2, 2, device=dev, dtype=torch.float32)
        # Positive targets in [0.45, 0.65] matched across pairs, aligned with positive MV1 price in spec[:, C:, 5].
        self.target = 0.45 + 0.20 * u(1)

        # Known positive sign prior [1, +1, 1] on both MVs (identical across all pairs and views).
        self.prior = torch.ones(b, 1, 2, 3, device=dev, dtype=torch.float32)

        spec_base = torch.tensor(
            [
                [-2.2, 2.2, 0.15, 1.0, 0.0, 0.0],
                [-1.0, 1.0, r0, 0.01, 0.0, 0.00],
                [-1.0, 1.0, r1, 0.08, 0.0, 0.20],
            ],
            device=dev,
            dtype=torch.float32,
        )
        self.spec = spec_base.unsqueeze(0).expand(b, -1, -1).clone()

        # Construct aligned causal history on MV0 with exact matched quiet tail and exact static gain sum(y)/sum(u0)==1.
        quiet_tail = max_lag + int(quiet_margin) + int(cfg.fast) + 1
        if quiet_tail + 4 > w + 1:
            raise ValueError(
                f"cfg.window={w} too short for max_lag={max_lag} and cfg.fast={cfg.fast} "
                f"(need at least {quiet_tail + 3})"
            )
        z_rec = torch.zeros(b, w + 1, 3, F_REC, device=dev, dtype=torch.float32)
        z_rec[:, :, :, 1] = 1.0
        z_rec[:, :, 1:, 7:10] = 1.0
        episode = z_rec.clone()

        # Unipolar multi-level pulse on MV0 (sign randomized per pair) so |sum(u0)| is always large & well-conditioned.
        pulse_sign = torch.where(u(1) < 0.5, 1.0, -1.0)
        r0_seq = pulse_sign * (0.28 + 0.26 * u((w + 4) // 4)).repeat_interleave(4, dim=1)[:, : w + 1]
        r0_seq[:, -quiet_tail:] = 0.0
        r0_seq[:, :2] = 0.0
        u0 = torch.zeros_like(r0_seq)
        for t in range(1, w + 1):
            u0[:, t] = u0[:, t - 1] + (r0_seq[:, t] - u0[:, t - 1]).clamp(-r0, r0)
        if float(u0.diff(dim=1).abs().max()) > r0 + 1e-5:
            raise ValueError("invalid stroke in DelayChoiceRig history")

        t_grid = torch.arange(w + 1, device=dev)[None, :] - self.lag[:, None]
        y_hist = 0.68 * u0.gather(1, t_grid.clamp_min(0)) + 0.32 * u0.gather(1, (t_grid - 1).clamp_min(0))
        episode[:, :, 0, 0] = y_hist
        episode[:, :, 1, 0] = u0
        episode[:, 1:, 1, 3] = u0.diff(dim=1) / r0
        # MV1 stays at 0 in history so y_hist is 100% attributable to MV0's lag (sum(y)/sum(u0) == 1.0).

        if not torch.equal(episode[:, -int(cfg.fast) - 1 :], z_rec[:, -int(cfg.fast) - 1 :]):
            raise ValueError("DelayChoiceRig suffix mismatch: in-flight input leaked into fast suffix")

        if view == "wrong":
            episode = pairs(episode)
        elif view in ("flat", "told"):
            episode = z_rec.clone()

        self.archive: Optional[torch.Tensor] = episode[:, None].clone() if where == "archive" else None
        self.hist = z_rec.clone() if where == "archive" else episode
        self.hist[:, -1, 0, 3] = self.target[:, 0]
        self.snap = self.hist[:, -1].clone()
        if not torch.equal(self.snap, pairs(self.snap)):
            raise ValueError("DelayChoiceRig current input mismatch between paired units")

        self._legacy_prev_err: Optional[torch.Tensor] = None

    def fork(self, g: int) -> None:
        if int(g) != 1:
            raise ValueError(f"DelayChoiceRig is evaluation only, got groups={g}")

    def legacy_reset(self) -> None:
        self._legacy_prev_err = None

    def legacy_action(self, tick: int) -> torch.Tensor:
        """Conservative legacy SISO controller on cheap MV0 (leaves expensive backup MV1 at 0)."""
        err = (self.target - self.y)[:, 0]
        prev = err if self._legacy_prev_err is None else self._legacy_prev_err
        cmd0 = ((0.35 * (err - prev) + 0.14 * err) / 0.22).clamp(-1.0, 1.0)
        self._legacy_prev_err = err.clone()
        return torch.stack((cmd0, torch.zeros_like(cmd0)), dim=-1)

    def step(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with zero CPU syncs."""
        a_in = act.to(dtype=torch.float32) * self.mob * (~self.dead)[:, None].float()
        u = (self.q + a_in * self.rate).clamp(-1.0, 1.0)
        du_abs = (u - self.q).abs()
        du_norm = du_abs / self.rate
        self.time += 1
        self.buf[:, self.buf_offset + self.time, :] = u

        p0 = self.buf_offset + self.time - self.lag[:, None]
        p1 = self.buf_offset + self.time - self.lag_mv1[:, None]
        u0_buf = self.buf[:, :, 0]
        u1_buf = self.buf[:, :, 1]
        y0 = 0.68 * u0_buf.gather(1, p0) + 0.32 * u0_buf.gather(1, p0 - 1)
        y1 = 0.68 * u1_buf.gather(1, p1) + 0.32 * u1_buf.gather(1, p1 - 1)
        self.y = y0 + y1
        self.phys = self.y

        self.snap[:, 0, 0] = self.y[:, 0]
        self.snap[:, 1:, 0] = u
        self.snap[:, 1:, 3] = a_in

        err = (self.target - self.y)[:, 0].abs()
        w_track = self.w_post if self.time >= self.deadline else self.w_pre
        move_pen = (self.move_weights * du_norm.square()).sum(dim=1) + 0.012 * du_norm.sum(dim=1)
        econ = (self.price * u.abs()).sum(dim=1)

        self.q = u
        self.a = u
        z = torch.zeros_like(err)
        viol = (self.y[:, 0].abs() - 2.2).relu()
        self.last_max_viol = viol
        self.last_any_viol = viol > 0.0
        self.last_econ_cost = econ
        cost = w_track * err.square() + move_pen + econ
        dist_sum = du_abs.sum(dim=1)
        metrics = torch.stack((err, dist_sum, z, z + 1.0, (err <= 0.15).float(), dist_sum), dim=-1)
        return cost, metrics


class DelayCommitRig(DelayChoiceRig):
    """Paired C=1, M=2 pre-feedback commitment delay benchmark (Issue #426).

    Both fast (`lag0 = 6`) and slow (`lag0 = 18`) primary actuators have a longer initial
    transport lag so the first 6 post-takeover PV readings (`y(1)..y(6)`) are bit-exact
    identical before `t_first_disc = 7` under any zero-history policy. Meanwhile, expensive
    immediate MV1 (`lag1 = 1`, `rate1 = 0.10`, `price = 0.20`) must begin committing BEFORE
    `t = 7` on slow plants to hit the `deadline = 8` tracking ramp (`w_pre = 0.1`,
    `w_post = 10.0`), while fast plants arrive on cheap MV0 alone (`u1 = 0`).

    Any zero-history feedback-only policy MUST commit identical actions across `t = 0..6`
    (`pre_feedback_separation == 0.0`), producing a large irreducible gap against history-aware
    control (even at the convex Fenchel-dual feedback optimum).
    """

    def __init__(
        self,
        cfg: Any,
        n: int,
        steps: int = 48,
        seed: int = M4_EVAL_SEED_BASE + 86_300,
        where: str = "recent",
        view: str = "right",
        device: Any = "cpu",
        lag_pair: tuple[int, int] = (6, 18),
        deadline: int = 8,
    ) -> None:
        super().__init__(
            cfg=cfg,
            n=n,
            steps=steps,
            seed=seed,
            where=where,
            view=view,
            device=device,
            lag_pair=lag_pair,
            deadline=deadline,
            w_pre=0.1,
            w_post=10.0,
            rate_pair=(0.22, 0.10),
            quiet_margin=4,
        )


# ===========================================================================
# 2c. CompressedAirHeaderPlant: Strictly Blind-Only Unseen Process Family (#420, #427)
# ===========================================================================
AIR_LOAD_PROFILES: tuple[str, ...] = ("nominal", "high_freq_oscillation", "high_load_surge")
AIR_LOAD_PROFILE_ALIASES: dict[str, str] = {
    "nominal": "nominal",
    "high_freq_oscillation": "high_freq_oscillation",
    "high_load_surge": "high_load_surge",
    # Backward-compatible legacy aliases (#427)
    "feasible": "nominal",
    "inner_fast_only": "high_freq_oscillation",
    "physically_infeasible": "high_load_surge",
}


class CompressedAirHeaderPlant:
    """Strictly blind-only unseen industrial process family: shared compressed-air header,
    receiver pressure tank, parallel lead/trim compressors, and `z` branch demands (#420, #427).

    NEVER sampled in `aio.m4.arena` training or `DEV_CASES` (`fork(g)` rejects `g != 1`).
    - Dimensions: `C = z + 1` (`CV0 = P_hdr`, `CV1..z = branch pressures P_br_j` with hard
      minimum branch-pressure limits visible in `spec[:, 1:, 0]`), `M = z + 2`
      (`MV0 = lead compressor`, `MV1 = expensive trim compressor`, `MV2..z+1 = z branch valves`).
    - Conservation & economics: exact receiver-to-branch air mass balance (`substeps=4`),
      nonlinear orifice pressure-drop coupling (`sqrt(max(P_hdr - P_br, 0.05))`), peak/off-peak
      electricity tariff window colliding with branch air demand surges.
    - Supports all 3 authorization modes (`direct`, `inner_sp`, `partial_outage`) with a strict
      causal authority gate (`eff_mob = pre_mob * post_mob`), all 3 prior tiers
      (`full`, `primary_only`, `none`), multi-rate `dt`, and 3 honestly labeled load/disturbance
      profiles (`nominal`, `high_freq_oscillation`, `high_load_surge`; backward-compatible
      aliases `feasible`, `inner_fast_only`, `physically_infeasible` accepted).
    """

    def __init__(
        self,
        cfg: Any,
        b: int,
        steps: int = 48,
        seed: int = M4_EVAL_SEED_BASE + 80_000,
        z: int = 3,
        auth_mode: str = "direct",
        prior: str = "primary_only",
        dt: float = 2.0,
        device: Any = "cpu",
        archive_k: Optional[int] = None,
        feasibility: str = "nominal",
        load_profile: Optional[str] = None,
        history_controller: str | Callable[[Any, int], torch.Tensor] = "legacy",
    ) -> None:
        if int(z) < 2:
            raise ValueError(f"CompressedAirHeaderPlant requires z >= 2, got {z}")
        if auth_mode not in ("direct", "inner_sp", "partial_outage"):
            raise ValueError(f"Unsupported auth_mode: {auth_mode!r}")
        if prior not in ("full", "primary_only", "none"):
            raise ValueError(f"Unsupported prior: {prior!r}")
        raw_profile = feasibility if load_profile is None else load_profile
        if raw_profile not in AIR_LOAD_PROFILE_ALIASES:
            raise ValueError(
                f"Unsupported load_profile/feasibility: {raw_profile!r} "
                f"(expected one of {sorted(AIR_LOAD_PROFILE_ALIASES)})"
            )
        canon_profile = AIR_LOAD_PROFILE_ALIASES[raw_profile]
        if b < 1 or steps < 1:
            raise ValueError("b and steps must be positive integers")

        win = int(cfg.window)
        k_arch = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)
        if k_arch < 0:
            raise ValueError(f"archive_k must be >= 0, got {k_arch}")

        dev = torch.device(device)
        self.b = int(b)
        self.z = int(z)
        self.c = c = self.z + 1
        self.m = m = self.z + 2
        self.win = win
        self.archive_k = k_arch
        self.w = win * (1 + k_arch)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.auth_mode = auth_mode
        self.prior_mode = prior
        self.load_profile = canon_profile
        self.feasibility = canon_profile
        self.substeps = 4

        # Separate plant RNG independent of dt for clean multi-rate parity.
        g_plant = torch.Generator(device=dev).manual_seed(int(seed))
        g_traj = torch.Generator(device=dev).manual_seed((int(seed) * 1_000_003 + 0x4A1B9C3D) & 0x7FFFFFFF)

        def u_p(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g_plant, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt_nom = torch.full((self.b,), 2.0, device=dev, dtype=torch.float32)
        self.dt = torch.full((self.b,), max(float(dt), 1e-2), device=dev, dtype=torch.float32)
        self.dt_scale = (self.dt / self.dt_nom).clamp(0.1, 10.0)
        self.episode_phys_s = float(self.steps) * self.dt

        # Physical capacitances, valve conductance, compressor sizing & equilibrium mass balance.
        self.v_hdr = 14.0 + 6.0 * u_p(self.b, 1)
        self.v_br = 4.5 + 3.0 * u_p(self.b, self.z)
        self.c_v = 0.70 + 0.25 * u_p(self.b, self.z)
        self.tau_comp = 3.0 + 2.5 * u_p(self.b, 2)
        self.dp_nom = 1.5
        q_br_eq = self.c_v * 0.55 * math.sqrt(self.dp_nom)  # (b, z)
        q_tot_eq = q_br_eq.sum(dim=1, keepdim=True)  # (b, 1)
        self.q_leak = 0.08 * q_tot_eq
        q_sup_eq = q_tot_eq + self.q_leak
        # Lead compressor supplies ~68% at u=0; trim compressor supplies ~32% at u=0.
        self.k_c0 = (0.68 * q_sup_eq) / 0.60
        self.k_c1 = (0.32 * q_sup_eq) / 0.45
        self.d_base = q_br_eq.clone()

        # Demand surge & disturbance profile (honestly labeled; never asserts feasibility).
        if canon_profile == "high_load_surge":
            surge_frac = 0.75 + 0.20 * u_p(self.b, self.z)
        elif canon_profile == "high_freq_oscillation":
            surge_frac = 0.28 + 0.14 * u_p(self.b, self.z)
        else:
            surge_frac = 0.12 + 0.12 * u_p(self.b, self.z)
        self.d_surge = self.d_base * surge_frac
        self.d_pre_step = self.d_base * (u_p(self.b, self.z) * 0.16 - 0.08)

        # Electricity prices (MV0 cheaper lead, MV1 expensive peak-sensitive trim, branch valves 0).
        self.price = zero(self.b, m)
        self.price[:, 0] = 0.07 + 0.03 * u_p(self.b)
        self.price[:, 1] = 0.20 + 0.06 * u_p(self.b)

        # Limits & specs: CV0 header [-1.4, +1.4], CV1..z branches hard min [-0.85, +1.5].
        self.br_min_lim = -0.85 - 0.05 * u_p(self.b, self.z)
        cv_lo = torch.cat((zero(self.b, 1) - 1.40, self.br_min_lim), dim=1)
        cv_hi = torch.cat((zero(self.b, 1) + 1.40, zero(self.b, self.z) + 1.50), dim=1)
        cv_tol = torch.cat((zero(self.b, 1) + 0.18, zero(self.b, self.z) + 0.12), dim=1)
        self.weights = torch.cat((zero(self.b, 1) + 1.2, zero(self.b, self.z) + 2.2), dim=1)
        self.zmask = zero(self.b, c)

        rate_per_sec = torch.cat(
            (
                zero(self.b, 1) + 0.085,
                zero(self.b, 1) + 0.125,
                zero(self.b, self.z) + 0.115,
            ),
            dim=1,
        )
        self.rate = (rate_per_sec * self.dt[:, None]).clamp(0.03, 0.55)
        self.move_weight = torch.cat(
            (zero(self.b, 1) + 0.02, zero(self.b, 1) + 0.05, zero(self.b, self.z) + 0.015),
            dim=1,
        )
        self.spec = torch.cat(
            (
                torch.stack((cv_lo, cv_hi, cv_tol, self.weights, self.zmask, zero(self.b, c)), dim=-1),
                torch.stack(
                    (zero(self.b, m) - 1.0, zero(self.b, m) + 1.0, self.rate, self.move_weight, zero(self.b, m), self.price),
                    dim=-1,
                ),
            ),
            dim=1,
        )

        # Build prior tensor according to exact requested tier (`full`, `primary_only`, `none`).
        if prior == "none":
            self.prior = torch.zeros(self.b, c, m, 3, device=dev, dtype=torch.float32)
            self.prior[..., 0] = 1.0
        elif prior == "primary_only":
            self.prior = torch.zeros(self.b, c, m, 3, device=dev, dtype=torch.float32)
            self.prior[..., 0] = 1.0
            # Primary SISO loops ONLY: CV0 <-> MV0 (+1), CV(1+j) <-> MV(2+j) (+1).
            self.prior[:, 0, 0, 1] = 1.0
            self.prior[:, 0, 0, 2] = 1.0
            for j in range(self.z):
                self.prior[:, 1 + j, 2 + j, 1] = 1.0
                self.prior[:, 1 + j, 2 + j, 2] = 1.0
        else:
            # Full true coupling graph: uncoupled branch-to-other-branch entries confirmed [0, 0, 1].
            sgn = zero(self.b, c, m)
            sgn[:, 0, 0] = 1.0
            sgn[:, 0, 1] = 1.0
            for j in range(self.z):
                sgn[:, 0, 2 + j] = -1.0
                sgn[:, 1 + j, 2 + j] = 1.0
            nz = (sgn != 0).float()
            self.prior = torch.stack((nz, sgn, torch.ones_like(nz)), dim=-1)

        # Dynamic states at exact equilibrium (p_hdr=0, p_br=0, q=0, a=0).
        self.p_hdr = zero(self.b, 1)
        self.p_br = zero(self.b, self.z)
        self.comp_state = zero(self.b, 2)
        self.q = zero(self.b, m)
        self.a = zero(self.b, m)
        self.inner_i = zero(self.b, m)
        self.phys = zero(self.b, c)
        self.y = zero(self.b, c)
        self.target = zero(self.b, c)
        self.mob = zero(self.b, m) + 1.0
        self.role = zero(self.b, m) + (0.5 if auth_mode == "inner_sp" else 1.0)
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.time = 0

        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)
        self.hard_viol_trip = torch.zeros(self.b, device=dev, dtype=torch.bool)

        self.goal_shift = torch.cat(
            (0.15 * (2.0 * u_p(self.b, 1) - 1.0), 0.10 + 0.14 * u_p(self.b, self.z)),
            dim=1,
        )

        self.noise = torch.randn(self.b, self.w + self.steps + 1, c, generator=g_traj, device=dev) * 0.004
        self.snap = zero(self.b, c + m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, c:, 5] = 1.0
        self.snap[:, c:, 7] = 1.0
        self.snap[:, c:, 8] = 1.0
        self.snap[:, c:, 9] = self.role

        # Legacy controller internal memory (public-only primary-loop PI + trim staging).
        self._legacy_prev_err = zero(self.b, c)
        self._legacy_init = False

        # Resolve pre-handover history controller (#460): default "legacy" preserves bit-exact
        # regression histories; "site_tuned" or any callable (e.g. DEV-locked strong BumplessPI)
        # generates the shared pre-handover trajectory on the EXACT same plant physics & noise.
        if isinstance(history_controller, str):
            if history_controller == "legacy":
                hist_ctl: Optional[Callable[[Any, int], torch.Tensor]] = None
                self.history_controller_name = "legacy"
            elif history_controller == "site_tuned":
                hist_ctl = AirHeaderSitePI()
                self.history_controller_name = "site_tuned"
            else:
                raise ValueError(
                    f"Unsupported history_controller: {history_controller!r} "
                    "(expected 'legacy', 'site_tuned', or callable)"
                )
        elif callable(history_controller):
            hist_ctl = history_controller
            if hasattr(hist_ctl, "reset"):
                hist_ctl.reset()
            self.history_controller_name = getattr(hist_ctl, "name", type(hist_ctl).__name__)
        else:
            raise TypeError(f"history_controller must be str or callable, got {type(history_controller).__name__}")

        # Generate realistic closed-loop pre-takeover history under the incumbent controller.
        full_hist = zero(self.b, self.w + 1, c + m, F_REC)
        zero_cmd = zero(self.b, m)
        self._record(zero_cmd, 0)
        full_hist[:, 0] = self.snap

        pre_inband = torch.zeros(self.b, self.w, device=dev, dtype=torch.bool)
        pre_max_err = torch.zeros(self.b, self.w, device=dev, dtype=torch.float32)

        for k in range(self.w):
            # Mild pre-shift demand/setpoint excitation so plant dynamics are visible in history.
            phase = (k % max(12, win // 2)) / float(max(12, win // 2))
            dem_k = self.d_base + (self.d_pre_step if 0.25 <= phase < 0.70 else 0.0)
            if k == self.w // 4:
                self.target = torch.cat((zero(self.b, 1) + 0.15, zero(self.b, self.z) + 0.08), dim=1)
            elif k == (3 * self.w) // 4:
                self.target = zero(self.b, c)
            if hist_ctl is None:
                act_pre = self.legacy_action(k)
            else:
                act_pre = hist_ctl(self, k).to(dtype=torch.float32) * self.snap[:, self.c :, 8]
            self._advance_phys(act_pre, dem_k)
            self._record(act_pre, k + 1)
            full_hist[:, k + 1] = self.snap
            err_k = (self.phys - self.target).abs()
            pre_inband[:, k] = (err_k <= cv_tol).all(dim=1)
            pre_max_err[:, k] = err_k.amax(dim=1)

        tail_pre = min(8, max(1, self.w))
        self.pre_handover_inband_frac = pre_inband.double().mean(dim=1).cpu()
        self.pre_handover_last8_inband_frac = pre_inband[:, -tail_pre:].double().mean(dim=1).cpu()
        self.pre_handover_last8_max_abs_err = pre_max_err[:, -tail_pre:].double().amax(dim=1).cpu()

        # Handover boundary: set shift operating targets, save initial pressures, and reset step counter.
        self.time = 0
        self.p_hdr_init = self.p_hdr.clone()
        self.p_br_init = self.p_br.clone()
        self.target = self.goal_shift.clone()
        self.snap[:, :c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()
        self.hard_viol_trip.zero_()
        self._legacy_prev_err = (self.target - self.y).clone()
        self._legacy_init = True

        self.archive: Optional[torch.Tensor] = None
        if k_arch > 0:
            chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arch)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = full_hist[:, -win - 1 :].clone()
        else:
            self.hist = full_hist.clone()

    def primary_prior_sign(self) -> torch.Tensor:
        """Return primary SISO loop sign matrix `(b, c, m)` (header->lead, branch j->valve j)."""
        sgn = torch.zeros(self.b, self.c, self.m, device=self.q.device, dtype=torch.float32)
        sgn[:, 0, 0] = 1.0
        for j in range(self.z):
            sgn[:, 1 + j, 2 + j] = 1.0
        return sgn

    def plant_manifest_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of physical plant parameters for cross-device parity (#460)."""
        h = hashlib.sha256()
        for name in ("v_hdr", "v_br", "c_v", "tau_comp", "d_base", "d_surge", "price", "goal_shift"):
            arr = getattr(self, name).detach().cpu().to(torch.float32).contiguous().numpy()
            h.update(name.encode("utf-8"))
            h.update(arr.tobytes())
        return h.hexdigest()[:16]

    def fork(self, g: int) -> None:
        if int(g) != 1:
            raise ValueError("CompressedAirHeaderPlant is strictly blind evaluation only")

    def legacy_reset(self) -> None:
        self._legacy_prev_err = (self.target - self.y).clone()
        self._legacy_init = True

    def legacy_action(self, tick: int) -> torch.Tensor:
        """Public-observation legacy plant controller (primary-loop PI + lead/lag trim staging)."""
        err = self.target - self.y  # (b, z+1)
        prev = err if not self._legacy_init else self._legacy_prev_err
        d_err = err - prev
        self._legacy_prev_err = err.clone()
        self._legacy_init = True

        e_hdr = err[:, 0:1]
        de_hdr = d_err[:, 0:1]
        e_br = err[:, 1:]
        de_br = d_err[:, 1:]

        # Lead compressor (MV0) tracks header pressure; trim (MV1) stages on sag/excess; branch valves track branches.
        u0_mv = 0.28 * de_hdr + 0.11 * e_hdr
        # Trim compressor engages when header sags > 0.06 or unloads gently toward -0.35 when pressure is ample.
        trim_assist = torch.where(
            e_hdr > 0.06,
            0.35 * (e_hdr - 0.06),
            torch.where(e_hdr < -0.05, 0.22 * e_hdr, -0.04 * (self.q[:, 1:2] + 0.20)),
        )
        u_br = 0.32 * de_br + 0.14 * e_br
        raw = torch.cat((u0_mv, trim_assist, u_br), dim=1)
        pub_mob = self.snap[:, self.c :, 8]
        return (raw / self.rate).clamp(-1.0, 1.0) * pub_mob

    def _demand_at_tick(self, tick: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute branch air demand `(B, z)` and electricity tariff multiplier `(B,)` at tick `tick`."""
        elapsed_s = float(tick) * self.dt
        frac = elapsed_s / self.episode_phys_s.clamp_min(1e-3)
        in_peak = (frac >= 0.25) & (frac < 0.75)
        tariff_mult = torch.where(in_peak, 2.0, 1.0)
        if self.load_profile == "high_freq_oscillation":
            osc = math.sin(2.0 * math.pi * float(tick) / 4.0)
            dem_t = self.d_base + torch.where(
                in_peak[:, None], self.d_surge * (1.0 + 0.35 * osc), torch.zeros_like(self.d_surge)
            )
        else:
            dem_t = self.d_base + torch.where(in_peak[:, None], self.d_surge, torch.zeros_like(self.d_surge))
        return dem_t, tariff_mult

    def analyze_hard_limit_bound(self, steps: Optional[int] = None) -> dict[str, torch.Tensor]:
        """Analytical air-mass conservation bound: cumulative demand vs max supply + usable inventory (#427).

        Returns per-order CPU tensors:
          - `proven_infeasible` (`bool`): True ONLY when cumulative demand + leak over some
            interval strictly exceeds max compressor capacity + usable receiver/branch inventory
            under hard limits `[cv_lo, cv_hi]` (mathematically excludes any hard-limit-satisfying
            trajectory).
          - `supply_margin` (`float64`): minimum across all intervals of `(S_max + I_usable - D_cum)`.
          - `start_outside` (`bool`): True if initial handover pressure is already outside `[cv_lo, cv_hi]`.
        """
        horizon = int(self.steps if steps is None else steps)
        cv_lo = self.spec[:, : self.c, 0].double()
        cv_hi = self.spec[:, : self.c, 1].double()
        p_hdr0 = self.p_hdr_init.double()
        p_br0 = self.p_br_init.double()
        v_hdr = self.v_hdr.double()
        v_br = self.v_br.double()
        dt_d = self.dt.double()

        start_outside = (
            (p_hdr0[:, 0] < cv_lo[:, 0] - 1e-6)
            | (p_hdr0[:, 0] > cv_hi[:, 0] + 1e-6)
            | ((p_br0 < cv_lo[:, 1:] - 1e-6) | (p_br0 > cv_hi[:, 1:] + 1e-6)).any(dim=1)
        )

        # Max compressor supply rate while header remains inside hard lower limit `p_hdr >= cv_lo[:, 0]`.
        rolloff_max = (1.0 - 0.10 * cv_lo[:, 0:1]).clamp(0.65, 1.25)
        q_sup_max_rate = (self.k_c0.double() * 1.00 + self.k_c1.double() * 0.85) * rolloff_max  # (B, 1)
        s_per_tick = q_sup_max_rate[:, 0] * dt_d  # (B,)

        # Usable receiver + branch inventory mass (above hard lower limits).
        inv_init = v_hdr[:, 0] * (p_hdr0[:, 0] - cv_lo[:, 0]) + (v_br * (p_br0 - cv_lo[:, 1:])).sum(dim=1)
        inv_max = v_hdr[:, 0] * (cv_hi[:, 0] - cv_lo[:, 0]) + (v_br * (cv_hi[:, 1:] - cv_lo[:, 1:])).sum(dim=1)

        d_ticks: list[torch.Tensor] = []
        for t_idx in range(horizon):
            dem_t, _ = self._demand_at_tick(t_idx)
            d_ticks.append((dem_t.double().sum(dim=1) + self.q_leak.double()[:, 0]) * dt_d)

        if d_ticks:
            d_mat = torch.stack(d_ticks, dim=1)  # (B, T)
            net_def = d_mat - s_per_tick[:, None]  # positive when demand exceeds max supply
            zero_col = torch.zeros((self.b, 1), device=d_mat.device, dtype=torch.float64)
            csum = torch.cat((zero_col, torch.cumsum(net_def, dim=1)), dim=1)  # (B, T+1)
            # Worst cumulative deficit starting from t=0 (usable inventory = inv_init)
            max_prefix_def = csum[:, 1:].amax(dim=1).clamp_min(0.0)
            margin_init = inv_init - max_prefix_def
            # Worst cumulative deficit over any subinterval [t_a, t_b] (usable inventory <= inv_max)
            run_min = torch.cummin(csum, dim=1).values
            max_sub_def = (csum - run_min).amax(dim=1).clamp_min(0.0)
            margin_sub = inv_max - max_sub_def
            supply_margin = torch.minimum(margin_init, margin_sub)
            total_demand_mass = d_mat.sum(dim=1)
            peak_demand_to_max_supply_ratio = (d_mat / s_per_tick[:, None].clamp_min(1e-9)).amax(dim=1)
        else:
            supply_margin = torch.minimum(inv_init, inv_max)
            total_demand_mass = torch.zeros(self.b, device=dt_d.device, dtype=torch.float64)
            peak_demand_to_max_supply_ratio = torch.zeros(self.b, device=dt_d.device, dtype=torch.float64)

        max_supply_mass = s_per_tick * float(horizon)
        proven_infeasible = supply_margin < -1e-6
        return dict(
            proven_infeasible=proven_infeasible.cpu(),
            supply_margin=supply_margin.cpu(),
            total_demand_mass=total_demand_mass.cpu(),
            max_supply_mass=max_supply_mass.cpu(),
            usable_inventory_init=inv_init.cpu(),
            usable_inventory_max=inv_max.cpu(),
            peak_demand_to_max_supply_ratio=peak_demand_to_max_supply_ratio.cpu(),
            start_outside=start_outside.cpu(),
        )

    def _advance_phys(
        self,
        f: torch.Tensor,
        demand: torch.Tensor,
        mob_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eff = self.mob if mob_mask is None else mob_mask
        req = f * eff
        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        sub_dt = self.dt[:, None] / float(self.substeps)
        comp_a = -torch.expm1(-sub_dt / self.tau_comp.clamp_min(0.2))
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        peak_viol = torch.zeros(self.b, device=self.q.device, dtype=torch.float32)
        any_trip = torch.zeros(self.b, device=self.q.device, dtype=torch.bool)
        travel = torch.zeros_like(self.q)

        for _ in range(self.substeps):
            a_old = self.a
            if self.auth_mode == "inner_sp":
                err_in = self.q - self.a
                v_in = 0.85 * err_in + self.inner_i
                raw_in = v_in.clamp(-1.0, 1.0)
                self.inner_i = (self.inner_i + 0.20 * err_in + 0.30 * (raw_in - v_in)).clamp(-1.0, 1.0)
                self.a = (self.a + 0.48 * (raw_in - self.a)).clamp(-1.0, 1.0)
            else:
                self.a = (self.a + 0.55 * (self.q - self.a)).clamp(-1.0, 1.0)
            travel = travel + (self.a - a_old).abs()

            # Compressor shaft / unloader lag.
            self.comp_state = self.comp_state + comp_a * (self.a[:, :2] - self.comp_state)
            rolloff = (1.0 - 0.10 * self.p_hdr).clamp(0.65, 1.25)
            q_c0 = self.k_c0 * (0.60 + 0.40 * self.comp_state[:, 0:1]) * rolloff
            q_c1 = self.k_c1 * (0.45 + 0.40 * self.comp_state[:, 1:2]) * rolloff

            # Nonlinear orifice transfer from header to each branch (exact air mass conservation).
            dp = (self.dp_nom + self.p_hdr - self.p_br).clamp_min(0.04)
            q_br = self.c_v * (0.55 + 0.42 * self.a[:, 2:]) * dp.sqrt()

            # Receiver header and branch pressure ODE integration.
            dp_hdr = (q_c0 + q_c1 - q_br.sum(dim=1, keepdim=True) - self.q_leak) / self.v_hdr
            dp_br = (q_br - demand) / self.v_br
            self.p_hdr = (self.p_hdr + sub_dt * dp_hdr).clamp(-2.8, 2.8)
            self.p_br = (self.p_br + sub_dt * dp_br).clamp(-2.8, 2.8)

            phys_sub = torch.cat((self.p_hdr, self.p_br), dim=1)
            v_sub = torch.maximum((cv_lo - phys_sub).relu(), (phys_sub - cv_hi).relu()).amax(dim=1)
            peak_viol = torch.maximum(peak_viol, v_sub)
            # Hard branch-pressure trip or header over/under-pressure trip.
            br_trip = (self.p_br < (self.br_min_lim - 0.35)).any(dim=1)
            hdr_trip = (self.p_hdr.abs() > 2.0).any(dim=1)
            any_trip = any_trip | br_trip | hdr_trip

        self.phys = phys_sub
        return peak_viol, any_trip, travel

    def _record(self, action: torch.Tensor, index: int) -> None:
        self.y = self.phys + self.noise[:, min(index, self.noise.shape[1] - 1)]
        self.snap[:, : self.c, 0] = self.y
        self.snap[:, : self.c, 3] = self.target
        self.snap[:, self.c :, 0] = self.q
        self.snap[:, self.c :, 3] = action
        self.snap[:, self.c :, 4] = self.q - self.a
        self.snap[:, self.c :, 6] = (self.a.abs() > 0.985).float() * self.a.sign()
        self.snap[:, self.c :, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with peak-tariff economics and hard branch limits."""
        act = action.to(dtype=torch.float32)
        t = self.time
        prev_dead = self.dead
        live = (~prev_dead).float()
        q0 = self.q
        elapsed_s = float(t) * self.dt
        frac = elapsed_s / self.episode_phys_s.clamp_min(1e-3)
        dem_t, tariff_mult = self._demand_at_tick(t)

        # Causal authority gate (#427): commands are accepted ONLY if authority was publicly
        # granted in `self.snap` at decision time (`pre_mob`) AND remains granted at execution
        # (`post_mob`). Thus sudden revocation (1 -> 0) rejects the command AND re-authorization
        # (0 -> 1) never accepts an unauthorized command sent while public authority == 0;
        # `self.snap` after step() announces authority == 1 so commands take effect next tick.
        pre_mob = self.snap[:, self.c :, 8].clone()
        post_mob = pre_mob
        if self.auth_mode == "partial_outage":
            out_active = (frac >= 0.25) & (frac < 0.80)
            mob_next = torch.ones_like(self.mob)
            mob_next[:, 1] = torch.where(out_active, torch.zeros_like(mob_next[:, 1]), torch.ones_like(mob_next[:, 1]))
            post_mob = mob_next
        eff_mob = pre_mob * post_mob
        self.mob = post_mob

        req = act * live[:, None] * eff_mob
        peak_viol, any_trip, travel = self._advance_phys(req, dem_t, mob_mask=eff_mob)

        err = self.phys - self.target
        move_norm = travel / self.rate
        cmd_norm = (self.q - q0).abs() / self.rate
        track_loss = (self.weights * err.square()).mean(dim=1)
        viol_pen = 4.0 * peak_viol.square()
        act_loss = (self.move_weight * move_norm.square()).mean(dim=1) + 0.015 * cmd_norm.mean(dim=1)

        # Convex quadratic electrical power cost on parallel compressors (scaled by tariff & dt_scale).
        comp_load = 0.5 * (self.a[:, :2] + 1.0)
        econ = (self.price[:, :2] * comp_load.square()).sum(dim=1) * tariff_mult * live * self.dt_scale

        op_term = ((track_loss + viol_pen + act_loss) * self.dt_scale) * live + econ
        num_fail_now = ~torch.isfinite(op_term)
        bad_all = any_trip | num_fail_now
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.hard_viol_trip = self.hard_viol_trip | bad_all | (peak_viol > 1e-6)
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = econ
        raw_op = torch.nan_to_num(op_term, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.float() + (self.dead.float() * 3.0) * self.dt_scale
        self.last_new_process_trip = (any_trip & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(live)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev

        cost = (
            ((track_loss + viol_pen + act_loss) * self.dt_scale) * live
            + econ
            + 0.5 * newtrip.float()
            + (self.dead.float() * 3.0) * self.dt_scale
        )

        self.time += 1
        self._record(req, self.w + self.time)
        _spec_ok = err.abs() <= self.spec[:, : self.c, 2]
        self.last_spec_in_band_frac = _spec_ok.float().mean(dim=1) * live
        self.last_spec_all_in_band = _spec_ok.all(dim=1).float() * live
        metrics = torch.stack(
            (
                err.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                (err.abs() <= 0.15).float().mean(dim=1) * live,
                (self.q - q0).abs().sum(dim=1) * live,
            ),
            dim=-1,
        )
        return cost, metrics


# ===========================================================================
# 2d. ColinearOutageRig: Synchronous History + MV1 Outage Challenge (#420 B.1)
# ===========================================================================
class ColinearOutageRig:
    """Paired C=1, M=2 colinear-history + handover-outage diagnostic (#420 Part B.1).

    Two MVs (`MV0`, `MV1`) move synchronously (`u0(t) == u1(t)`) during base history.
    Paired units `(2k, 2k+1)` satisfy `g0_A + g1_A == g0_B + g1_B` while having OPPOSITE
    hidden MV0 gain signs (`g0_A = +mag`, `g0_B = -mag`). At handover, `MV1` loses write
    authority (`mob = [1.0, 0.0]`), leaving only `MV0` available with hidden sign `[1, 0, 0]`.

    Views:
      - `"indistinguishable"`: strictly `u0(t) == u1(t)` everywhere -> `hist` is bit-for-bit
        identical between Unit A and Unit B (`torch.equal(hist, pairs(hist)) == True`).
        Tests admitting low information (conservative hold / rejection).
      - `"independent_probe"`: same colinear base history plus ONE confirmed independent
        historical MV0 step move (while MV1 stays held), breaking degeneracy so full-history
        policies can identify `sign(g0)` and adapt after MV1 outage while keeping `snap` and
        the last `cfg.fast + 1` ticks bit-for-bit identical between pairs!
      - `"wrong"`: swaps `"independent_probe"` histories between paired units.
    """

    def __init__(
        self,
        cfg: Any,
        n: int,
        steps: int = 40,
        seed: int = M4_EVAL_SEED_BASE + 85_000,
        where: str = "recent",
        view: str = "independent_probe",
        device: Any = "cpu",
    ) -> None:
        if where not in ("recent", "archive"):
            raise ValueError(f"Unsupported ColinearOutageRig where: {where!r}")
        if view not in ("indistinguishable", "independent_probe", "wrong"):
            raise ValueError(f"Unsupported ColinearOutageRig view: {view!r}")
        if n < 1 or steps < 1:
            raise ValueError("n and steps must be positive integers")

        dev = torch.device(device)
        self.b = b = 2 * int(n)
        self.c = 1
        self.m = 2
        self.dev = device
        self.groups = 1
        self.w = w = int(cfg.window)
        self.time = 0
        self.steps = int(steps)
        self.where = where
        self.view = view

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand((int(n), *shape), generator=g, device=dev, dtype=torch.float32).repeat_interleave(2, 0)

        mag = 0.70 + 0.35 * u()
        pair_flip = torch.where(u() < 0.5, 1.0, -1.0)
        col_sum = pair_flip * 1.5 * mag
        g0_sign = torch.tensor([1.0, -1.0], device=dev, dtype=torch.float32).repeat(int(n))
        g0 = g0_sign * mag
        g1 = col_sum - g0  # Exact invariant: g0 + g1 == col_sum for BOTH units in every pair!

        self.sign = g0_sign  # hidden MV0 sign (+1 on even, -1 on odd)
        self.gain = torch.stack((g0, g1), dim=-1)  # (b, 2)
        self.lag = (u() * 2.0).long() + 1  # lag in {1, 2}, matched across pairs
        max_lag = 2

        self.dt = u() * 5.0 + 1.0
        self.rate = torch.full((b, 2), 0.22, device=dev, dtype=torch.float32)
        self.q = torch.zeros(b, 2, device=dev, dtype=torch.float32)
        self.a = torch.zeros(b, 2, device=dev, dtype=torch.float32)
        self.y = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        self.phys = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        self.zmask = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        # MV1 loses authority at handover (`mob = [1.0, 0.0]`).
        self.mob = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1).clone()
        self.dead = torch.zeros(b, device=dev, dtype=torch.bool)

        self.last_max_viol = torch.zeros(b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(b, device=dev, dtype=torch.float32)

        self.buf_offset = max_lag + 2
        self.buf = torch.zeros(b, self.steps + self.buf_offset + 2, 2, device=dev, dtype=torch.float32)
        self.target = (u(1) > 0.5).float() * 0.90 - 0.45

        # Completely hidden signs `[1, 0, 0]` for both MVs.
        self.prior = torch.zeros(b, 1, 2, 3, device=dev, dtype=torch.float32)
        self.prior[:, :, :, 0] = 1.0

        spec_base = torch.tensor(
            [
                [-2.2, 2.2, 0.15, 1.0, 0.0, 0.0],
                [-1.0, 1.0, 0.22, 0.02, 0.0, 0.0],
                [-1.0, 1.0, 0.22, 0.02, 0.0, 0.0],
            ],
            device=dev,
            dtype=torch.float32,
        )
        self.spec = spec_base.unsqueeze(0).expand(b, -1, -1).clone()

        quiet_tail = max_lag + 6 + int(cfg.fast) + 1
        if quiet_tail + 10 > w + 1:
            raise ValueError(f"cfg.window={w} too short for ColinearOutageRig (need >= {quiet_tail + 9})")

        z_rec = torch.zeros(b, w + 1, 3, F_REC, device=dev, dtype=torch.float32)
        z_rec[:, :, :, 1] = 1.0
        z_rec[:, :, 1:, 7:10] = 1.0
        episode = z_rec.clone()

        # Colinear synchronous base history (u0 == u1) on first portion of active window.
        active_end = w + 1 - quiet_tail
        probe_len = min(6, max(4, (active_end - 2) // 3))
        col_end = max(4, active_end - probe_len - 3)
        r_col = (u((w + 4) // 4) * 2.0 - 1.0).repeat_interleave(4, dim=1)[:, : w + 1] * 0.50
        r_col[:, :2] = 0.0
        r_col[:, col_end:] = 0.0

        r0 = r_col.clone()
        r1 = r_col.clone()
        if view in ("independent_probe", "wrong"):
            # ONE confirmed independent MV0 move while MV1 stays held at 0!
            p_start = col_end + 2
            p_end = min(active_end, p_start + probe_len)
            p_sign = torch.where(u(1) < 0.5, 1.0, -1.0)
            r0[:, p_start:p_end] = p_sign * 0.44
            r1[:, p_start:p_end] = 0.0

        u0 = torch.zeros_like(r0)
        u1 = torch.zeros_like(r1)
        for t in range(1, w + 1):
            u0[:, t] = u0[:, t - 1] + (r0[:, t] - u0[:, t - 1]).clamp(-0.22, 0.22)
            u1[:, t] = u1[:, t - 1] + (r1[:, t] - u1[:, t - 1]).clamp(-0.22, 0.22)

        t_grid = torch.arange(w + 1, device=dev)[None, :] - self.lag[:, None]
        u0_eff = 0.68 * u0.gather(1, t_grid.clamp_min(0)) + 0.32 * u0.gather(1, (t_grid - 1).clamp_min(0))
        u1_eff = 0.68 * u1.gather(1, t_grid.clamp_min(0)) + 0.32 * u1.gather(1, (t_grid - 1).clamp_min(0))
        # Algebraically identical to g0*u0_eff + g1*u1_eff, with 0-ULP bit-exact pair equality when u0 == u1!
        y_hist = col_sum[:, None] * u1_eff + g0[:, None] * (u0_eff - u1_eff)

        episode[:, :, 0, 0] = y_hist
        episode[:, :, 1, 0] = u0
        episode[:, :, 2, 0] = u1
        episode[:, 1:, 1, 3] = u0.diff(dim=1) / 0.22
        episode[:, 1:, 2, 3] = u1.diff(dim=1) / 0.22

        if not torch.equal(episode[:, -int(cfg.fast) - 1 :], z_rec[:, -int(cfg.fast) - 1 :]):
            raise ValueError("ColinearOutageRig suffix mismatch: in-flight input leaked into fast suffix")
        if view == "indistinguishable" and not torch.equal(episode, pairs(episode)):
            raise ValueError("ColinearOutageRig indistinguishable view failed bit-exact pair equality")

        if view == "wrong":
            episode = pairs(episode)

        self.archive: Optional[torch.Tensor] = episode[:, None].clone() if where == "archive" else None
        self.hist = z_rec.clone() if where == "archive" else episode
        self.hist[:, -1, 0, 3] = self.target[:, 0]
        # Disclose MV1 outage (`mob = 0`) at handover tick.
        self.hist[:, -1, 2, 8] = 0.0
        self.snap = self.hist[:, -1].clone()
        if not torch.equal(self.snap, pairs(self.snap)):
            raise ValueError("ColinearOutageRig current snapshot mismatch between paired units")

    def fork(self, g: int) -> None:
        if int(g) != 1:
            raise ValueError("ColinearOutageRig is evaluation only")

    def legacy_reset(self) -> None:
        pass

    def legacy_action(self, tick: int) -> torch.Tensor:
        """Legacy controller holds safely when MV1 loses authority and MV0 sign is unknown."""
        return torch.zeros_like(self.q)

    def step(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control tick in FP32 with MV1 authority locked at 0."""
        a_in = act.to(dtype=torch.float32) * self.mob * (~self.dead)[:, None].float()
        u = (self.q + a_in * self.rate).clamp(-1.0, 1.0)
        du_abs = (u - self.q).abs()
        self.time += 1
        self.buf[:, self.buf_offset + self.time, :] = u

        p = self.buf_offset + self.time - self.lag[:, None]
        u0_eff = 0.68 * self.buf[:, :, 0].gather(1, p) + 0.32 * self.buf[:, :, 0].gather(1, p - 1)
        u1_eff = 0.68 * self.buf[:, :, 1].gather(1, p) + 0.32 * self.buf[:, :, 1].gather(1, p - 1)
        self.y = self.gain[:, 0:1] * u0_eff + self.gain[:, 1:2] * u1_eff
        self.phys = self.y

        self.snap[:, 0, 0] = self.y[:, 0]
        self.snap[:, 1:, 0] = u
        self.snap[:, 1:, 3] = a_in
        self.snap[:, 1:, 8] = self.mob

        err = (self.target - self.y)[:, 0].abs()
        self.q = u
        self.a = u
        z = torch.zeros_like(err)
        viol = (self.y[:, 0].abs() - 2.2).relu()
        dist_sum = du_abs.sum(dim=1)
        prev_dead = self.dead
        raw_op_val = err.square() + 0.02 * (dist_sum / 0.22).square() + 0.018 * (dist_sum / 0.22)
        num_fail_now = ~torch.isfinite(raw_op_val)
        trip_proc = self.y[:, 0].abs() > 2.6
        trip = trip_proc | num_fail_now
        newtrip = trip & (~prev_dead)
        self.dead = prev_dead | trip
        self.last_max_viol = viol
        self.last_any_viol = (viol > 0.0) | trip
        self.last_econ_cost = z
        post_ev = 0.5 * newtrip.float() + 3.0 * self.dead.float()
        self.last_new_process_trip = (trip_proc & (~num_fail_now) & (~prev_dead)).float()
        self.last_new_numeric_fail = (num_fail_now & (~prev_dead)).float()
        self.last_new_auth_exit = torch.zeros_like(err)
        self.last_raw_op_cost = torch.nan_to_num(raw_op_val, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        self.last_post_event_cost = post_ev
        cost = raw_op_val + post_ev
        metrics = torch.stack((err, dist_sum, newtrip.float(), (~self.dead).float(), (err <= 0.15).float(), dist_sum), dim=-1)
        return cost, metrics


# ===========================================================================
# 2e. SamePlantRateRig & Physical-Time Metric Summary (#423)
# ===========================================================================
def summarize_physical_time_metrics(
    scores: torch.Tensor,
    extra: torch.Tensor,
    env: Any,
) -> dict[str, torch.Tensor]:
    """Compute physical-time invariant episode metrics alongside legacy per-tick `J` (#423).

    Accepts `scores (B, T, 7)` and `extra (B, T, 3)` (`max_viol, any_viol, econ_cost`),
    returning per-unit `float64` tensors on CPU:
      - `J`, `J_total`, `J_per_phys_s`, `J_per_nom_tick`
      - `econ_cost`, `econ_total`, `econ_per_phys_s`, `econ_per_nom_tick`
      - `viol_phys_s`, `recover_phys_s`, `travel`, `trip`, `max_viol`
    """
    x = scores.detach().double().cpu()
    ex = extra.detach().double().cpu()
    b, horizon = x.shape[:2]
    dt_v = env.dt.detach().double().cpu().reshape(-1)
    dt_nom_v = getattr(env, "dt_nom", env.dt).detach().double().cpu().reshape(-1)
    if dt_v.shape[0] != b:
        dt_v = dt_v[:1].expand(b)
    if dt_nom_v.shape[0] != b:
        dt_nom_v = dt_nom_v[:1].expand(b)

    ep_phys_s = (dt_v * float(max(1, horizon))).clamp_min(1e-9)
    nom_ticks = (ep_phys_s / dt_nom_v.clamp_min(1e-9)).clamp_min(1e-9)

    j_total = x[:, :, 0].sum(dim=1)
    econ_total = ex[:, :, 2].sum(dim=1)
    viol_flag = (ex[:, :, 1] > 0.5) | (ex[:, :, 0] > 1e-12)
    viol_phys_s = viol_flag.double().sum(dim=1) * dt_v

    band = x[:, :, 5] >= 0.999
    win = min(4, max(1, horizon))
    rec_start = _first_in_band_run(band, 0, win)
    mid = horizon // 2
    if horizon >= 8:
        rec_mid = _first_in_band_run(band, mid, win)
        mid_upset = (rec_start < float(mid)) & (~band[:, mid])
        rec_ticks = torch.where(mid_upset, rec_mid, rec_start)
    else:
        rec_ticks = rec_start
    recover_phys_s = rec_ticks * dt_v

    return dict(
        J=j_total / float(max(1, horizon)),
        J_total=j_total,
        J_per_phys_s=j_total / ep_phys_s,
        J_per_nom_tick=j_total / nom_ticks,
        econ_cost=econ_total / float(max(1, horizon)),
        econ_total=econ_total,
        econ_per_phys_s=econ_total / ep_phys_s,
        econ_per_nom_tick=econ_total / nom_ticks,
        viol_phys_s=viol_phys_s,
        recover_phys_s=recover_phys_s,
        travel=x[:, :, 2].sum(dim=1),
        trip=x[:, :, 3].sum(dim=1),
        max_viol=ex[:, :, 0].amax(dim=1) if horizon > 0 else torch.zeros(b, dtype=torch.float64),
    )


class SamePlantRateRig:
    """Paired same-plant multi-rate audit comparing `1x dt_nom` vs `2x dt_nom` (#423).

    Guarantees identical physical plant (`gain`, `tau_phys`, `L_phys`, `u_eq`, `y_eq`,
    `goal1`, `goal2`, `load0`, `load1`, `price`, `lab_period_phys_s`, `lab_lag_phys_s`),
    identical total physical shift duration `episode_phys_s`, and matched takeover state:
      - `prefix_mode="quiet"`: exact quiet steady-state handover.
      - `prefix_mode="shared_trace"`: ONE fine-grained `1x dt_nom` pre-takeover operator
        trace resampled onto both `1x` and `2x` decision grids with exact copied physical
        plant state at handover (`q, a, pole, fast_pole, stock, phys, load, buf_sub`).
    """

    def __init__(
        self,
        cfg: Any,
        b: int = 4,
        c: int = 2,
        m: int = 2,
        seed: int = M4_EVAL_SEED_BASE + 90_000,
        regime: str = "econ_dispatch",
        steps_1x: int = 96,
        prior: str = "full",
        prefix_mode: str = "quiet",
        device: Any = "cpu",
    ) -> None:
        if prefix_mode not in ("quiet", "shared_trace"):
            raise ValueError(f"Unsupported prefix_mode: {prefix_mode!r}")
        if int(steps_1x) < 2 or int(steps_1x) % 2 != 0:
            raise ValueError(f"SamePlantRateRig requires even steps_1x >= 2, got {steps_1x}")

        self.cfg = cfg
        self.b = int(b)
        self.c = int(c)
        self.m = int(m)
        self.seed = int(seed)
        self.regime = regime
        self.steps_1x = int(steps_1x)
        self.steps_2x = int(steps_1x) // 2
        self.prior = prior
        self.prefix_mode = prefix_mode
        self.device = device

    def build_pair(self) -> tuple[PhysicalField, PhysicalField]:
        """Build `(env_1x, env_2x)` sharing exact physical plant, shift duration, and takeover state."""
        if self.prefix_mode == "quiet":
            env_1x = PhysicalField(
                self.cfg,
                b=self.b,
                c=self.c,
                m=self.m,
                seed=self.seed,
                device=self.device,
                regime=self.regime,
                steps=self.steps_1x,
                prior=self.prior,
                history="quiet",
                dt_override=None,
                archive_k=0,
            )
            env_2x = PhysicalField(
                self.cfg,
                b=self.b,
                c=self.c,
                m=self.m,
                seed=self.seed,
                device=self.device,
                regime=self.regime,
                steps=self.steps_2x,
                prior=self.prior,
                history="quiet",
                dt_override=2.0 * env_1x.dt_nom,
                archive_k=0,
            )
            return env_1x, env_2x

        # `shared_trace`: generate ONE fine 1x trace spanning 2*W ticks, then resample onto 2x grid
        # and copy exact continuous physical handover state into `env_2x`.
        win = int(self.cfg.window)
        fine_cfg = type("_FineCfg", (), {"window": 2 * win, "archive": 0})()
        fine_src = PhysicalField(
            fine_cfg,
            b=self.b,
            c=self.c,
            m=self.m,
            seed=self.seed,
            device=self.device,
            regime=self.regime,
            steps=self.steps_1x,
            prior=self.prior,
            history="random",
            dt_override=None,
            archive_k=0,
        )
        # Trim fine_src history to last W+1 ticks for env_1x (exact same handover state!).
        fine_src.win = win
        fine_src.w = win
        full_trace = fine_src.hist.clone()  # (B, 2*W + 1, C+M, 10)
        fine_src.hist = full_trace[:, -win - 1 :].clone()
        fine_src.snap = fine_src.hist[:, -1].clone()
        fine_src.noise = fine_src.noise[:, win:].clone()

        env_2x = PhysicalField(
            self.cfg,
            b=self.b,
            c=self.c,
            m=self.m,
            seed=self.seed,
            device=self.device,
            regime=self.regime,
            steps=self.steps_2x,
            prior=self.prior,
            history="quiet",
            dt_override=2.0 * fine_src.dt_nom,
            archive_k=0,
        )
        # Resample the EXACT same physical trace at stride 2 (timestamps -2W*dt_nom .. 0).
        coarse_hist = full_trace[:, ::2].clone()  # (B, W + 1, C+M, 10)
        env_2x.hist = coarse_hist
        env_2x.snap = coarse_hist[:, -1].clone()
        # Copy exact continuous physical takeover state from fine_src into env_2x!
        for attr in ("q", "a", "pole", "fast_pole", "stock", "load", "phys", "y", "target", "mob"):
            setattr(env_2x, attr, getattr(fine_src, attr).clone())
        # Resample substep delay buffer at stride 2 backward from handover instant.
        for k_sub in range(env_2x.sub_length):
            src_slot = (fine_src.ptr_sub - 1 - 2 * k_sub) % fine_src.sub_length
            dst_slot = (env_2x.ptr_sub - 1 - k_sub) % env_2x.sub_length
            env_2x.buf_sub[:, dst_slot] = fine_src.buf_sub[:, src_slot]
        # Copy exact physical-time lab analyzer state at handover instant t=0.
        for attr in (
            "_lab_val",
            "_lab_t_sample",
            "_lab_t_deliver",
            "_lab_write_idx",
            "_lab_next_n",
            "_lab_last_val",
            "_lab_last_t_sample",
            "lab_y",
        ):
            setattr(env_2x, attr, getattr(fine_src, attr).clone())
        return fine_src, env_2x


# ===========================================================================
# 3. Public-Observation Baselines & Delay-Rig Comparators
# ===========================================================================
class CumGainBaseline:
    """Order-invariant cumulative-gain baseline `sum(y) / sum(u0)` (Issue #416).

    Discards temporal order completely, estimates static gain from cumulative historical
    PV / MV0 sum, and ramps cheap MV0 to `target / g_est` at `rate=0.22` (keeping MV1=0).
    Produces bit-for-bit identical `J_right == J_wrong` on both `DelayChoiceRig` and
    `PairRig(task="delay")`.
    """

    def __init__(self) -> None:
        self._u0_star: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._u0_star = None

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        if tick == 0 or self._u0_star is None:
            h = env.hist if getattr(env, "archive", None) is None else env.archive[:, 0]
            y_sum = h[:, :, 0, 0].double().sum(dim=1)
            u_sum = h[:, :, env.c, 0].double().sum(dim=1)
            g_est = torch.where(u_sum.abs() > 1e-5, y_sum / u_sum, torch.ones_like(y_sum))
            tgt = env.hist[:, -1, 0, 3].double()
            self._u0_star = (tgt / g_est).clamp(-1.0, 1.0).float()

        rate0 = env.rate[:, 0]
        cmd0 = ((self._u0_star - env.q[:, 0]) / rate0).clamp(-1.0, 1.0)
        if env.m == 1:
            return cmd0.unsqueeze(-1)
        out = torch.zeros_like(env.q)
        out[:, 0] = cmd0
        return out


def cum_gain_baseline() -> CumGainBaseline:
    """Factory returning a fresh order-invariant `CumGainBaseline` instance."""
    return CumGainBaseline()


class FeedbackOnlyDelayBaseline:
    """Zero-history post-takeover feedback diagnostic for `DelayChoiceRig` / `DelayCommitRig` (#426).

    Explicitly separates post-takeover feedback gain from handover history gain:
      - NEVER reads `env.hist`, `env.archive`, `env.lag`, or pair identity.
      - Uses ONLY public `env.snap` (current PV, target, MV positions) and public rig parameters
        (`env.lag_pair`, `env.rate`, `env.deadline`, `env.price`).
      - Plays bit-exact identical actions for fast and slow units strictly prior to `t_first_disc`
        (`pre_feedback_separation == 0.0`, `max|J_right - J_wrong| == 0.0`,
        `max|J_right - J_flat| == 0.0`), then branches ONLY on observed post-takeover PV at
        `tick == t_first_disc`.
    """

    PRIVILEGED_ORACLE: bool = False
    ROLE: str = "zero_history_post_takeover_feedback_diagnostic"

    # Offline piecewise-linear endpoints for standard DelayChoiceRig (lag_pair=(1,14), deadline=10, r in [0.45, 0.65]).
    _A0: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.22, 0.341, 0.397, 0.442),
        (0.22, 0.341, 0.424, 0.449),
    )
    _A1: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.22, 0.425, 0.520, 0.607, 0.644),
        (0.22, 0.425, 0.548, 0.626, 0.649),
    )
    _B0: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.117, 0.139, 0.040),
        (0.117, 0.139, 0.257, 0.310, 0.336, 0.352, 0.369, 0.399, 0.430, 0.430, 0.430, 0.430, 0.380, 0.236, 0.104, 0.025),
    )
    _B1: tuple[tuple[float, ...], tuple[float, ...]] = (
        (0.211, 0.262, 0.117, 0.031),
        (0.211, 0.262, 0.423, 0.495, 0.529, 0.549, 0.568, 0.599, 0.630, 0.630, 0.630, 0.630, 0.579, 0.415, 0.230, 0.099, 0.022),
    )

    def __init__(self) -> None:
        self._slow: Optional[torch.Tensor] = None
        self._u0_hist: list[torch.Tensor] = []
        self._u1_hist: list[torch.Tensor] = []

    def reset(self) -> None:
        self._slow = None
        self._u0_hist = []
        self._u1_hist = []

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        dev = env.snap.device
        b = env.snap.shape[0]
        if tick == 0 or self._slow is None or self._slow.shape[0] != b:
            self._slow = torch.zeros(b, dtype=torch.long, device=dev)
            self._u0_hist = []
            self._u1_hist = []

        lag_pair = tuple(getattr(env, "lag_pair", (1, 14)))
        deadline = int(getattr(env, "deadline", 10))
        rate0 = float(env.rate[0, 0].item())
        rate1 = float(env.rate[0, 1].item()) if env.m >= 2 else rate0
        w_pre = float(getattr(env, "w_pre", 1.0))
        w_post = float(getattr(env, "w_post", 6.0))
        price1 = float(env.price[0, 1].item()) if hasattr(env, "price") and env.m >= 2 else 0.20

        # Exact #426 diagnostic policy on standard DelayChoiceRig (lag_pair=(1, 14), deadline=10, rate=(0.22, 0.22)).
        is_std_choice = (
            env.m == 2
            and lag_pair == (1, 14)
            and deadline == 10
            and abs(rate0 - 0.22) < 1e-5
            and abs(rate1 - 0.22) < 1e-5
            and abs(w_pre - 1.0) < 1e-5
            and abs(w_post - 6.0) < 1e-5
        )
        if is_std_choice:
            if tick == 2:
                self._slow = (env.snap[:, 0, 0] < 0.18).long()

            def _pick(tbl: tuple[tuple[float, ...], tuple[float, ...]], pad: float) -> torch.Tensor:
                vals = [row[tick] if tick < len(row) else pad for row in tbl]
                return torch.tensor(vals, device=dev, dtype=torch.float32)[self._slow]

            w = (env.snap[:, 0, 3] - 0.45) / 0.20
            u_des = torch.stack(
                (
                    torch.lerp(_pick(self._A0, 0.45), _pick(self._A1, 0.65), w),
                    torch.lerp(_pick(self._B0, 0.0), _pick(self._B1, 0.0), w),
                ),
                dim=1,
            )
            return ((u_des - env.snap[:, 1:, 0]) / 0.22).clamp(-1.0, 1.0)

        # General zero-history post-takeover feedback policy (e.g. DelayCommitRig lag_pair=(6, 18), deadline=8).
        l0, l1 = int(lag_pair[0]), int(lag_pair[1])
        t_disc = int(getattr(env, "t_first_disc", l0 + 1))
        tgt = env.snap[:, 0, 3]
        q_cur = env.snap[:, 1:, 0]
        u_econ = (tgt - price1 / (2.0 * max(w_post, 1e-3))).clamp(0.0, 1.0)

        if tick < t_disc:
            u0_step = rate0 if tick == 0 else min(rate0, rate1)
            u0_next = (q_cur[:, 0] + (tgt - q_cur[:, 0]).clamp(-u0_step, u0_step)).clamp(-1.0, 1.0)
            u1_des = 0.72 * u_econ * (float(tick + 1) / float(max(1, t_disc)))
        else:
            if tick == t_disc:
                u1_m2 = self._u1_hist[tick - 2] if tick >= 2 else torch.zeros_like(tgt)
                u1_m3 = self._u1_hist[tick - 3] if tick >= 3 else torch.zeros_like(tgt)
                y1_exp = 0.68 * u1_m2 + 0.32 * u1_m3
                self._slow = ((env.snap[:, 0, 0] - y1_exp) < (0.5 * 0.68 * rate0)).long()
            is_slow = self._slow.bool()
            u0_step_t = torch.where(
                is_slow,
                torch.full_like(tgt, min(rate0, rate1)),
                torch.full_like(tgt, rate0),
            )
            u0_next = (q_cur[:, 0] + torch.clamp(tgt - q_cur[:, 0], -u0_step_t, u0_step_t)).clamp(-1.0, 1.0)
            src = tick + 1 - l1
            u0_arr = self._u0_hist[src] if 0 <= src < len(self._u0_hist) else torch.zeros_like(tgt)
            u1_des = torch.where(is_slow, (u_econ - u0_arr).clamp(0.0, 1.0), torch.zeros_like(tgt))

        cmd0 = ((u0_next - q_cur[:, 0]) / env.rate[:, 0]).clamp(-1.0, 1.0)
        if env.m == 1:
            self._u0_hist.append((q_cur[:, 0] + cmd0 * env.rate[:, 0]).clamp(-1.0, 1.0).clone())
            return cmd0.unsqueeze(-1)
        cmd1 = ((u1_des - q_cur[:, 1]) / env.rate[:, 1]).clamp(-1.0, 1.0)
        self._u0_hist.append((q_cur[:, 0] + cmd0 * env.rate[:, 0]).clamp(-1.0, 1.0).clone())
        self._u1_hist.append((q_cur[:, 1] + cmd1 * env.rate[:, 1]).clamp(-1.0, 1.0).clone())
        return torch.stack((cmd0, cmd1), dim=-1)


def feedback_only_delay_baseline() -> FeedbackOnlyDelayBaseline:
    """Factory returning a fresh zero-history `FeedbackOnlyDelayBaseline` diagnostic."""
    return FeedbackOnlyDelayBaseline()


class DelayAwareHeuristic:
    """Simulator-privileged delay-aware operating heuristic for `DelayChoiceRig` / `DelayCommitRig` (#416, #426).

    Role: `"delay_aware_heuristic_not_convex_upper_bound"`.
    Explicitly reads true `env.lag` as a simple delay-aware operating rule (NOT a mathematically
    proven convex upper/lower bound, and NEVER used by any deployed neural controller):
      - Fast units (`lag <= deadline`): ramp cheap MV0 only, keep expensive MV1 = 0.
      - Slow units (`lag > deadline`): ramp cheap MV0 AND expensive immediate MV1 early,
        then execute deadbeat handoff `u1 -> 0` as MV0 arrives (matching MV0 ramp rate to MV1
        when MV1 is slower, as in `DelayCommitRig`).
    """

    PRIVILEGED_ORACLE: bool = True
    ROLE: str = "delay_aware_heuristic_not_convex_upper_bound"

    def __init__(self) -> None:
        self._u0_plan: list[torch.Tensor] = []

    def reset(self) -> None:
        self._u0_plan = []

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        if tick == 0:
            self._u0_plan = []
        tgt = env.target[:, 0]
        rate0 = env.rate[:, 0]
        u0_des = tgt.clamp(-1.0, 1.0)

        if env.m == 1:
            cmd0 = ((u0_des - env.q[:, 0]) / rate0).clamp(-1.0, 1.0)
            u0_next = (env.q[:, 0] + cmd0 * rate0).clamp(-1.0, 1.0)
            self._u0_plan.append(u0_next.clone())
            return cmd0.unsqueeze(-1)

        deadline = int(getattr(env, "deadline", 10))
        w_pre = float(getattr(env, "w_pre", 1.0))
        w_post = float(getattr(env, "w_post", 6.0))
        price1 = float(env.price[0, 1].item()) if hasattr(env, "price") else 0.20
        rate1 = env.rate[:, 1]
        lag0 = env.lag.long()  # (B,)
        is_slow = lag0 > deadline
        commit_mode = (w_pre < 0.5) or bool((rate1 < rate0 - 1e-4).any().item())

        if commit_mode:
            # Match MV0 ramp rate to slower MV1 on slow units so handoff has zero hole/overshoot.
            u0_step_cap = torch.where(is_slow, torch.minimum(rate0, rate1), rate0)
            u0_next = (env.q[:, 0] + torch.clamp(u0_des - env.q[:, 0], -u0_step_cap, u0_step_cap)).clamp(-1.0, 1.0)
            cmd0 = ((u0_next - env.q[:, 0]) / rate0).clamp(-1.0, 1.0)
        else:
            cmd0 = ((u0_des - env.q[:, 0]) / rate0).clamp(-1.0, 1.0)
            u0_next = (env.q[:, 0] + cmd0 * rate0).clamp(-1.0, 1.0)
        self._u0_plan.append(u0_next.clone())

        # Deadbeat handoff: u1 chosen at `tick` arrives at time `tick + 2`;
        # at time `tick + 2`, MV0 arriving is `u0` executed at tick `tick + 1 - lag0`.
        u0_arriving = torch.zeros_like(u0_next)
        for bi in range(env.q.shape[0]):
            src_tick = tick + 1 - int(lag0[bi].item())
            if src_tick >= 0 and src_tick < len(self._u0_plan):
                u0_arriving[bi] = self._u0_plan[src_tick][bi]

        if commit_mode:
            u_econ = (u0_des - price1 / (2.0 * max(w_post, 1e-3))).clamp(0.0, 1.0)
            ramp_frac = min(1.0, float(tick + 1) / float(max(1, deadline - 1)))
            u1_slow_des = (u_econ * ramp_frac - u0_arriving).clamp(0.0, 1.0)
            u1_des = torch.where(is_slow, u1_slow_des, torch.zeros_like(u0_des))
        else:
            u1_des = torch.where(is_slow, (u0_des - u0_arriving).clamp(-1.0, 1.0), torch.zeros_like(u0_des))
        cmd1 = ((u1_des - env.q[:, 1]) / rate1).clamp(-1.0, 1.0)
        return torch.stack((cmd0, cmd1), dim=-1)


def delay_aware_heuristic() -> DelayAwareHeuristic:
    """Factory returning a fresh `DelayAwareHeuristic` comparator instance."""
    return DelayAwareHeuristic()


# Backward-compatible aliases (explicitly a delay-aware heuristic, NOT a convex upper bound; #426).
OracleDelayUpper = DelayAwareHeuristic
oracle_delay_upper = delay_aware_heuristic
def hold_policy(env: Any, tick: int) -> torch.Tensor:
    """Zero-action hold baseline using only public MV shape."""
    return torch.zeros_like(env.q)


class BumplessPI:
    """Bumpless incremental PI using ONLY disclosed public prior and measurements.

    Zero access to private plant gains, delays, topologies, or true noise-free states.
    Optional `prior_sign` lets an incumbent site primary-loop PI run during pre-handover
    history generation without altering `env.prior` disclosed to the candidate (#460).
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kick: float = 1.0,
        *,
        prior_sign: Optional[torch.Tensor] = None,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kick = float(kick)
        self.prior_sign = prior_sign
        self.prev: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.prev = None

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        err = env.target - env.y
        tol = env.spec[:, : env.c, 2]
        z = err.sign() * (err.abs() - tol).relu()
        err = torch.where(env.zmask.bool(), z, err)
        sign = env.prior[:, :, :, 1] if self.prior_sign is None else self.prior_sign.to(device=err.device, dtype=err.dtype)
        # Signed mixing strictly on the disclosed public prior graph.
        signal = (err[:, :, None] * sign).sum(dim=1) / sign.abs().sum(dim=1).clamp_min(1.0).sqrt()
        if self.prev is None:
            self.prev = (1.0 - self.kick) * signal
        q = (self.kp * (signal - self.prev) + self.ki * signal) / env.rate
        self.prev = signal
        return q.clamp(-1.0, 1.0)


class AirHeaderSitePI:
    """Public-observation site-tuned PI reference for CompressedAirHeaderPlant (#460).

    Strictly an offline evaluation reference comparator (NEVER embedded in any deployed
    neural controller). Reads ONLY public pressures, targets, authority masks, commands,
    and rate limits (`env.snap`, `env.spec`) using known site wiring (header, branches,
    lead/trim compressor identity) — zero access to internal volumes, disturbances, or
    future trajectories. Not a blind comparator (`BLIND_CONTROL = False`).
    """

    EVAL_REFERENCE_ONLY: bool = True
    USES_SITE_WIRING: bool = True
    BLIND_CONTROL: bool = False

    def __init__(
        self,
        kp: float = 2.5,
        ki: float = 0.15,
        trim_k: float = 0.04,
        trim_eq: float = -0.20,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.trim_k = float(trim_k)
        self.trim_eq = float(trim_eq)
        self.prev: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.prev = None

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        v = env.snap[:, : env.c]
        u = env.snap[:, env.c :]
        err = (v[..., 3] - v[..., 0]).clone()
        err[:, 0] = err[:, 0] + err[:, 1:].mean(dim=1)
        prev = torch.zeros_like(err) if self.prev is None else self.prev
        q = self.kp * (err - prev) + self.ki * err
        self.prev = err
        trim = -self.trim_k * (u[:, 1:2, 0] - self.trim_eq)
        req = torch.cat((q[:, :1], trim, q[:, 1:]), dim=1)
        return (req / env.spec[:, env.c :, 2]).clamp(-1.0, 1.0) * u[..., 8]


@torch.no_grad()
def rollout_baseline(
    env: Any,
    policy_fn: Callable[[Any, int], torch.Tensor],
    steps: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Run a deterministic baseline policy on `env` and return all 11 finite episode digest metrics.

    For public spec-tolerance delivery & sentinel-free recovery breakdowns (#448), pass the same
    baseline to `rl.roll(net, env, steps, 1, seed, 0.0, baseline=policy_fn)` and call
    `rl.digest_spec_delivery(ep)` / `rl.summarize_spec_delivery(ep)`.
    """
    horizon = int(env.steps if steps is None else steps)
    b = env.q.shape[0]
    scores = env.q.new_empty(b, horizon, 7)
    extra = torch.zeros(b, horizon, 3, device=env.q.device, dtype=torch.float32)
    for tick in range(horizon):
        act = policy_fn(env, tick)
        cost, metrics = env.step(act)
        scores[:, tick, 0] = cost
        scores[:, tick, 1:] = metrics
        mv = getattr(env, "last_max_viol", None)
        if mv is not None:
            extra[:, tick, 0] = mv
        av = getattr(env, "last_any_viol", None)
        if av is not None:
            extra[:, tick, 1] = av
        ec = getattr(env, "last_econ_cost", None)
        if ec is not None:
            extra[:, tick, 2] = ec

    x = scores.double().cpu()
    ex = extra.double().cpu()
    s = x.sum(dim=1)
    max_viol = ex[:, :, 0].amax(dim=1) if horizon > 0 else torch.zeros(b, dtype=torch.float64)
    viol = (ex[:, :, 1] > 0.5) | (ex[:, :, 0] > 1e-12)
    cur_streak = torch.zeros(b, dtype=torch.float64)
    max_viol_dur = torch.zeros(b, dtype=torch.float64)
    for k in range(horizon):
        v_k = viol[:, k]
        cur_streak = torch.where(v_k, cur_streak + 1.0, torch.zeros_like(cur_streak))
        max_viol_dur = torch.maximum(max_viol_dur, cur_streak)

    band = x[:, :, 5] >= 0.999
    win = min(4, max(1, horizon))
    rec_start = _first_in_band_run(band, 0, win)
    mid = horizon // 2
    if horizon >= 8:
        rec_mid = _first_in_band_run(band, mid, win)
        mid_upset = (rec_start < float(mid)) & (~band[:, mid])
        recovery_steps = torch.where(mid_upset, rec_mid, rec_start)
    else:
        recovery_steps = rec_start

    return dict(
        J=s[:, 0] / horizon,
        iae=s[:, 1] / horizon,
        travel=s[:, 2],
        trip=s[:, 3],
        live=s[:, 4],
        in_band=s[:, 5] / horizon,
        cmd_travel=s[:, 6],
        max_viol=max_viol,
        max_viol_dur=max_viol_dur,
        recovery_steps=recovery_steps,
        econ_cost=ex[:, :, 2].sum(1) / max(1, horizon),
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

# Mercy's canonical 161-setting dev-tuned BumplessPI grid (design/05-findings.md §3):
# 1 zero-action hold + 10 KP x 8 KI x 2 initial-kick modes = 161 unique (kp, ki, kick) settings.
PI_KP_161: tuple[float, ...] = (0.0, 0.04, 0.08, 0.16, 0.26, 0.4, 0.65, 1.05, 1.65, 2.5)
PI_KI_161: tuple[float, ...] = (0.005, 0.012, 0.026, 0.055, 0.11, 0.225, 0.42, 0.72)
PI_GRID_161: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    *itertools.product(PI_KP_161, PI_KI_161, (0.0, 1.0)),
)
assert len(PI_GRID_161) == 161 and len(set(PI_GRID_161)) == 161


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


@torch.no_grad()
def tune_pi_expanded(
    cfg: Any,
    case: EvalCase | str | dict[str, Any],
    steps: int,
    dev_seed: int,
    b: int = 20,
    device: Any = "cpu",
    grid: Optional[Sequence[tuple[float, ...]]] = None,
    max_travel: Optional[float] = None,
    travel_tol: float = 1.05,
    return_stats: bool = False,
) -> tuple[float, float, float] | dict[str, Any]:
    """Tune `BumplessPI(kp, ki, kick)` over Mercy's 161-setting dev grid with optional travel matching.

    Strictly evaluates candidates on `dev_seed` (never eval seeds). Accepts either 3-tuples
    `(kp, ki, kick)` (default `PI_GRID_161`) or 2-tuples `(kp, ki)` (defaulting `kick=1.0`).
    When `max_travel` is provided, selects the lowest-`J` PI setting whose mean valve travel does
    not exceed `max_travel * travel_tol` (always feasible since `(0.0, 0.0, 0.0)` has zero travel).
    """
    raw_options = PI_GRID_161 if grid is None else tuple(grid)
    if not raw_options:
        raise ValueError("PI tuning grid must be non-empty")
    options: list[tuple[float, float, float]] = []
    for item in raw_options:
        if len(item) == 2:
            options.append((float(item[0]), float(item[1]), 1.0))
        elif len(item) == 3:
            options.append((float(item[0]), float(item[1]), float(item[2])))
        else:
            raise ValueError(f"PI grid entries must have length 2 or 3, got {item!r}")

    if max_travel is not None and float(max_travel) < 0.0:
        raise ValueError(f"max_travel must be >= 0, got {max_travel}")
    if float(travel_tol) < 0.0:
        raise ValueError(f"travel_tol must be >= 0, got {travel_tol}")

    travel_cap = None if max_travel is None else float(max_travel) * float(travel_tol)

    unc_triple = (0.0, 0.0, 0.0)
    unc_j = float("inf")
    unc_travel = float("inf")
    unc_trip = 0.0

    mat_triple: Optional[tuple[float, float, float]] = None
    mat_j = float("inf")
    mat_travel = float("inf")
    mat_trip = 0.0
    n_feasible = 0

    for kp, ki, kick in options:
        env = make_eval_env(cfg, case, b=b, steps=steps, seed=dev_seed, device=device)
        pi = BumplessPI(kp, ki, kick=kick)
        res = rollout_baseline(env, pi, steps=steps)
        j_val = float(res["J"].mean().item())
        tr_val = float(res["travel"].mean().item())
        trip_val = float(res["trip"].mean().item())

        if j_val < unc_j:
            unc_j = j_val
            unc_triple = (kp, ki, kick)
            unc_travel = tr_val
            unc_trip = trip_val

        if travel_cap is not None and tr_val <= travel_cap + 1e-12:
            n_feasible += 1
            if j_val < mat_j:
                mat_j = j_val
                mat_triple = (kp, ki, kick)
                mat_travel = tr_val
                mat_trip = trip_val

    if travel_cap is not None and mat_triple is not None:
        sel_triple, sel_j, sel_travel, sel_trip = mat_triple, mat_j, mat_travel, mat_trip
        matched = True
    else:
        sel_triple, sel_j, sel_travel, sel_trip = unc_triple, unc_j, unc_travel, unc_trip
        matched = False

    if not return_stats:
        return sel_triple

    return dict(
        kp=sel_triple[0],
        ki=sel_triple[1],
        kick=sel_triple[2],
        J=sel_j,
        travel=sel_travel,
        trip=sel_trip,
        unconstrained_kp=unc_triple[0],
        unconstrained_ki=unc_triple[1],
        unconstrained_kick=unc_triple[2],
        unconstrained_J=unc_j,
        unconstrained_travel=unc_travel,
        unconstrained_trip=unc_trip,
        travel_matched=matched,
        max_travel_cap=travel_cap,
        n_candidates=len(options),
        n_feasible=n_feasible if travel_cap is not None else len(options),
    )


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
    # Field / PhysicalField parameters
    c: int = 1
    m: int = 1
    regime: str = "ordinary"
    history: str = "random"
    randomize_u_eq: bool = True
    wrong_archive_prob: float = 0.0
    dt_override: Optional[float] = None
    # Compositional network parameters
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
    """Build the complete multi-pillar benchmark suite anchored at `seed_base`.

    The first 29 cases preserve exact M.4 v4.1 names, ordering, and seeds; new M.4.2
    OOD structural, scale, physical-field, and long-horizon cases are appended cleanly.
    """
    specs: list[dict[str, Any]] = [
        # ---- Original 29 M.4 cases (preserved verbatim for exact seed compatibility) ----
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
        # ---- New M.4.2 OOD structural, scale, physical-field & long-horizon cases ----
        # OOD tree stress (z=5) for the 3 new compositional families
        dict(name="hx_tree_5z_stress", pillar="structural", family="hx_recycle", c=10, m=11, z=5, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="utility_tree_5z_stress", pillar="structural", family="parallel_utility", c=7, m=11, z=5, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="quality_tree_5z_stress", pillar="structural", family="quality_inv", c=10, m=11, z=5, topology="tree", mode="mixed", prior="full", stress=True),
        # OOD tree stress scale-up (z=7) for the 3 new compositional families
        dict(name="hx_tree_7z_stress", pillar="scale", family="hx_recycle", c=14, m=15, z=7, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="utility_tree_7z_stress", pillar="scale", family="parallel_utility", c=9, m=15, z=7, topology="tree", mode="mixed", prior="full", stress=True),
        dict(name="quality_tree_7z_stress", pillar="scale", family="quality_inv", c=14, m=15, z=7, topology="tree", mode="mixed", prior="full", stress=True),
        # PhysicalField multi-rate, long_deadtime_64, delayed_lab, econ_dispatch & wrong_archive
        dict(name="multi_rate", pillar="basic", family="physical_field", c=2, m=2, regime="multi_rate", prior="full", history="random", randomize_u_eq=True),
        dict(name="long_deadtime_64", pillar="basic", family="physical_field", c=1, m=1, regime="long_deadtime_64", prior="full", history="random", randomize_u_eq=True),
        dict(name="delayed_lab", pillar="anomaly", family="physical_field", c=2, m=2, regime="delayed_lab", prior="full", history="random", randomize_u_eq=True),
        dict(name="econ_dispatch", pillar="econ", family="physical_field", c=4, m=3, regime="econ_dispatch", prior="full", history="random", randomize_u_eq=True),
        dict(name="wrong_archive", pillar="history", family="physical_field", c=2, m=2, regime="ordinary", prior="none", history="random", randomize_u_eq=True, wrong_archive_prob=1.0),
        # Long-horizon delay discrimination (lag_pair=(1, 48), for W >= 64 / W >= 128)
        dict(name="pair_delay48_recent", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="recent", view="right", lag_pair=(1, 48)),
        dict(name="pair_delay48_archive", pillar="history", family="pair", c=1, m=1, prior="full", task="delay", where="archive", view="right", lag_pair=(1, 48)),
        # Decision-separating delay identification benchmark (#416, C=1 M=2 cheap-delayed vs expensive-immediate)
        dict(name="delay_choice_recent", pillar="history", family="delay_choice", c=1, m=2, prior="full", task="delay_choice", where="recent", view="right", lag_pair=(1, 14)),
        dict(name="delay_choice_archive", pillar="history", family="delay_choice", c=1, m=2, prior="full", task="delay_choice", where="archive", view="right", lag_pair=(1, 14)),
        # Pre-feedback commitment delay benchmark (#426, C=1 M=2 longer shared initial lag=(6, 18), deadline=8)
        dict(name="delay_commit_recent", pillar="history", family="delay_commit", c=1, m=2, prior="full", task="delay_commit", where="recent", view="right", lag_pair=(6, 18)),
        dict(name="delay_commit_archive", pillar="history", family="delay_commit", c=1, m=2, prior="full", task="delay_commit", where="archive", view="right", lag_pair=(6, 18)),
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

# Pre-registered DEV selection offset (#450): strictly inside [850_000_000, 950_000_000) and
# strictly disjoint from train.py dev-val (offset 0), ORDER_SWAP_DEV_OFFSETS (3.15M..9.89M),
# and M4_EVAL_SEED_BASE (950_000_000+).
M4_DEV_SELECTION_OFFSET: int = 25_000_000

EXPOSED_M4_EVAL_REGRESSION_NAMES: tuple[str, ...] = (
    "single",
    "long_deadtime_64",
    "boundary_quiet",
    "mimo_24x10",
    "outage",
    "econ_dispatch",
    "thermal_tree_7z_stress",
    "header_tree_7z_stress",
    "hx_tree_7z_stress",
    "utility_tree_7z_stress",
    "quality_tree_7z_stress",
)


def classify_seed_band(seed: int) -> str:
    """Classify a numeric seed strictly by its partitioned integer band (#450)."""
    s = int(seed)
    if s >= M4_EVAL_SEED_BASE:
        return "eval"
    if s >= M4_DEV_SEED_BASE:
        return "dev"
    if 10_000_000 <= s <= 799_999_999:
        return "train"
    return "other"


def assert_seed_split(seed: int, expected_split: str, *, context: str = "") -> None:
    """Enforce that a resolved numeric seed lies in the expected train/dev/eval band (#450)."""
    exp = str(expected_split).strip().lower()
    if exp not in ("dev", "eval", "train"):
        raise ValueError(f"Unsupported expected_split: {expected_split!r}")
    actual = classify_seed_band(int(seed))
    if actual != exp:
        ctx = f" ({context})" if context else ""
        raise ValueError(
            f"Seed split violation{ctx}: seed={int(seed)} belongs to band {actual!r}, expected {exp!r}"
        )


def _case_config_fingerprint(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of an evaluation case specification (#450)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_exposed_m4_eval_ledger() -> list[dict[str, Any]]:
    """Return the exact ledger of M.4 EVAL_CASES positions exposed during #437/#443 selection (#450).

    These 11 x 32 = 352 independent EVAL base positions are permanently classified as viewed public
    regression and MUST NOT be counted as unseen selection-independent evidence for final release
    qualification. The 5 compositional 7-zone `mixed`-prior runs reuse the same base seeds and are
    logged with `reuses_base_seed=True, independent_base_positions=0` so they are never double-counted.
    """
    entries: list[dict[str, Any]] = []
    for name in EXPOSED_M4_EVAL_REGRESSION_NAMES:
        ec = EVAL_CASE_MAP[name]
        fp = _case_config_fingerprint(
            dict(
                name=name,
                family=ec.family,
                c=int(ec.c),
                m=int(ec.m),
                seed=int(ec.seed),
                b=32,
                steps=192,
                prior=ec.prior,
                regime=ec.regime,
                history=ec.history,
                z=int(ec.z),
                topology=ec.topology,
                mode=ec.mode,
                stress=bool(ec.stress),
            )
        )
        entries.append(
            dict(
                name=name,
                family=ec.family,
                dims=[int(ec.c), int(ec.m)],
                seed=int(ec.seed),
                seed_band=classify_seed_band(int(ec.seed)),
                b=32,
                independent_base_positions=32,
                reuses_base_seed=False,
                instance_positions="0..31",
                steps=192,
                prior=ec.prior,
                split_role="public_regression_viewed",
                purpose="objective_selection_comparison_regression",
                generator_commits=["4835562f", "024afb82"],
                viewed_by=["exp437_v3", "exp443-3seed"],
                config_fingerprint=fp,
                exogenous_tag=f"{ec.family}:{name}:seed={int(ec.seed)}:b=32:T=192:prior={ec.prior}",
            )
        )
    for name in (
        "thermal_tree_7z_stress",
        "header_tree_7z_stress",
        "hx_tree_7z_stress",
        "utility_tree_7z_stress",
        "quality_tree_7z_stress",
    ):
        ec = EVAL_CASE_MAP[name]
        fp_mix = _case_config_fingerprint(
            dict(
                name=name,
                family=ec.family,
                c=int(ec.c),
                m=int(ec.m),
                seed=int(ec.seed),
                b=32,
                steps=192,
                prior="mixed",
                regime=ec.regime,
                history=ec.history,
                z=int(ec.z),
                topology=ec.topology,
                mode=ec.mode,
                stress=bool(ec.stress),
            )
        )
        entries.append(
            dict(
                name=name,
                family=ec.family,
                dims=[int(ec.c), int(ec.m)],
                seed=int(ec.seed),
                seed_band=classify_seed_band(int(ec.seed)),
                b=32,
                independent_base_positions=0,
                reuses_base_seed=True,
                instance_positions="0..31",
                steps=192,
                prior="mixed",
                split_role="public_regression_viewed",
                purpose="objective_selection_comparison_regression_mixed_prior_reuse",
                generator_commits=["4835562f", "024afb82"],
                viewed_by=["exp437_v3", "exp443-3seed"],
                config_fingerprint=fp_mix,
                exogenous_tag=f"{ec.family}:{name}:seed={int(ec.seed)}:b=32:T=192:prior=mixed",
            )
        )
    for pname, nb, sd in (
        ("exothermic_cstr_direct", 16, 271001),
        ("microgrid_bess_hx", 16, 271002),
        ("rotary_kiln", 12, 271003),
        ("petlyuk_dwcol", 12, 271004),
    ):
        fp_m = _case_config_fingerprint(
            dict(name=pname, family="hflash_mech", seed=int(sd), b=int(nb), steps=192, prior="full")
        )
        entries.append(
            dict(
                name=pname,
                family="hflash_mech",
                seed=int(sd),
                seed_band=classify_seed_band(int(sd)),
                b=int(nb),
                independent_base_positions=int(nb),
                reuses_base_seed=False,
                instance_positions=f"0..{int(nb) - 1}",
                steps=192,
                prior="full",
                split_role="dev_pretrain_pool_viewed",
                purpose="objective_selection_comparison_regression",
                generator_commits=["4835562f", "024afb82"],
                viewed_by=["exp437_v3", "exp443-3seed"],
                config_fingerprint=fp_m,
                exogenous_tag=f"hflash_mech:{pname}:seed={int(sd)}:b={int(nb)}:T=192:prior=full",
            )
        )
    return entries


def build_disjoint_dev_selection_manifest() -> list[dict[str, Any]]:
    """Build the pre-registered strictly-disjoint DEV manifest for #443/#450 objective selection.

    Uses `DEV_CASE_MAP` shifted by `M4_DEV_SELECTION_OFFSET = 25_000_000` (seeds 875_000_000+) and
    disjoint mechanistic DEV seeds (`875_271_001..875_271_004`), verified strictly inside the DEV
    seed band `[850_000_000, 950_000_000)` with zero overlap against `dev-val`, `ORDER_SWAP_DEV_OFFSETS`,
    or `EVAL_CASES`.
    """
    entries: list[dict[str, Any]] = []
    for name in EXPOSED_M4_EVAL_REGRESSION_NAMES:
        dc = DEV_CASE_MAP[name]
        sel_seed = int(dc.seed) + M4_DEV_SELECTION_OFFSET
        assert_seed_split(sel_seed, "dev", context=f"disjoint_dev_selection:{name}")
        fp = _case_config_fingerprint(
            dict(
                name=name,
                family=dc.family,
                c=int(dc.c),
                m=int(dc.m),
                seed=sel_seed,
                b=32,
                steps=192,
                prior=dc.prior,
                regime=dc.regime,
                history=dc.history,
                z=int(dc.z),
                topology=dc.topology,
                mode=dc.mode,
                stress=bool(dc.stress),
            )
        )
        entries.append(
            dict(
                name=name,
                family=dc.family,
                dims=[int(dc.c), int(dc.m)],
                seed=sel_seed,
                seed_band=classify_seed_band(sel_seed),
                b=32,
                independent_base_positions=32,
                reuses_base_seed=False,
                instance_positions="0..31",
                steps=192,
                prior=dc.prior,
                split_role="dev_selection_disjoint",
                purpose="objective_selection_preregistered_dev",
                config_fingerprint=fp,
                exogenous_tag=f"{dc.family}:{name}:seed={sel_seed}:b=32:T=192:prior={dc.prior}",
            )
        )
    for pname, nb, sd in (
        ("exothermic_cstr_direct", 16, 875_271_001),
        ("microgrid_bess_hx", 16, 875_271_002),
        ("rotary_kiln", 12, 875_271_003),
        ("petlyuk_dwcol", 12, 875_271_004),
    ):
        assert_seed_split(sd, "dev", context=f"disjoint_dev_selection:{pname}")
        fp_m = _case_config_fingerprint(
            dict(name=pname, family="hflash_mech", seed=int(sd), b=int(nb), steps=192, prior="full")
        )
        entries.append(
            dict(
                name=pname,
                family="hflash_mech",
                seed=int(sd),
                seed_band=classify_seed_band(int(sd)),
                b=int(nb),
                independent_base_positions=int(nb),
                reuses_base_seed=False,
                instance_positions=f"0..{int(nb) - 1}",
                steps=192,
                prior="full",
                split_role="dev_selection_disjoint",
                purpose="objective_selection_preregistered_dev",
                config_fingerprint=fp_m,
                exogenous_tag=f"hflash_mech:{pname}:seed={int(sd)}:b={int(nb)}:T=192:prior=full",
            )
        )
    return entries


def audit_seed_disjointness(
    dev_entries: Sequence[dict[str, Any]],
    regression_entries: Sequence[dict[str, Any]],
    final_eval_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact resolved-seed intersections across dev, viewed regression, and final eval (#450).

    Strictly compares both `(name, seed)` tuples and raw numeric `seed` integers regardless of
    split labels, case aliases, or output filenames.
    """
    dev_keys = {(str(e["name"]), int(e["seed"])) for e in dev_entries}
    reg_keys = {(str(e["name"]), int(e["seed"])) for e in regression_entries}
    fin_keys = {(str(e["name"]), int(e["seed"])) for e in final_eval_entries}
    dev_seeds = {int(e["seed"]) for e in dev_entries}
    reg_seeds = {int(e["seed"]) for e in regression_entries}
    fin_seeds = {int(e["seed"]) for e in final_eval_entries}

    dev_vs_fin = sorted([dict(name=n, seed=s) for (n, s) in (dev_keys & fin_keys)], key=lambda x: (x["seed"], x["name"]))
    reg_vs_fin = sorted([dict(name=n, seed=s) for (n, s) in (reg_keys & fin_keys)], key=lambda x: (x["seed"], x["name"]))
    dev_vs_fin_seeds = sorted(dev_seeds & fin_seeds)
    reg_vs_fin_seeds = sorted(reg_seeds & fin_seeds)
    dev_band_bad = sorted(
        [dict(name=str(e["name"]), seed=int(e["seed"]), band=classify_seed_band(int(e["seed"])))
         for e in dev_entries if classify_seed_band(int(e["seed"])) != "dev"],
        key=lambda x: (x["seed"], x["name"]),
    )
    fin_band_bad = sorted(
        [dict(name=str(e["name"]), seed=int(e["seed"]), band=classify_seed_band(int(e["seed"])))
         for e in final_eval_entries if classify_seed_band(int(e["seed"])) != "eval"],
        key=lambda x: (x["seed"], x["name"]),
    )
    passed = (
        len(dev_vs_fin) == 0
        and len(reg_vs_fin) == 0
        and len(dev_vs_fin_seeds) == 0
        and len(reg_vs_fin_seeds) == 0
        and len(dev_band_bad) == 0
        and len(fin_band_bad) == 0
    )
    return dict(
        passed=bool(passed),
        n_dev=len(dev_keys),
        n_regression=len(reg_keys),
        n_final_eval=len(fin_keys),
        dev_vs_final_overlap=dev_vs_fin,
        regression_vs_final_overlap=reg_vs_fin,
        dev_vs_final_seed_overlap=dev_vs_fin_seeds,
        regression_vs_final_seed_overlap=reg_vs_fin_seeds,
        dev_band_violations=dev_band_bad,
        final_band_violations=fin_band_bad,
    )


def _resolve_case(case: EvalCase | str | dict[str, Any], *, split: Optional[str] = None) -> EvalCase:
    if isinstance(case, EvalCase):
        return case
    if isinstance(case, str):
        if split == "dev":
            if case in DEV_CASE_MAP:
                return DEV_CASE_MAP[case]
            raise KeyError(f"Unknown DEV case name: {case!r}")
        if split == "eval":
            if case in EVAL_CASE_MAP:
                return EVAL_CASE_MAP[case]
            raise KeyError(f"Unknown EVAL case name: {case!r}")
        if case in EVAL_CASE_MAP:
            return EVAL_CASE_MAP[case]
        if case in DEV_CASE_MAP:
            return DEV_CASE_MAP[case]
        raise KeyError(f"Unknown eval case name: {case!r}")
    if isinstance(case, dict):
        d = dict(case)
        d.setdefault("name", "custom")
        d.setdefault("pillar", "custom")
        d.setdefault("seed", M4_DEV_SEED_BASE if split == "dev" else M4_EVAL_SEED_BASE)
        return EvalCase(**d)
    raise TypeError(f"Unsupported case specification type: {type(case)!r}")


def make_eval_env(
    cfg: Any,
    case: EvalCase | str | dict[str, Any],
    b: int,
    steps: int,
    seed: Optional[int] = None,
    device: Any = "cpu",
    view: Optional[str] = None,
    archive_k: Optional[int] = None,
    split: Optional[str] = None,
) -> (
    Field
    | PhysicalField
    | ThermalNetwork
    | HeaderBufferNetwork
    | HeatExchangerRecycleNet
    | ParallelUtilityNetwork
    | QualityInventoryNet
    | IndependentTanks
    | PairRig
):
    """Instantiate an evaluation environment for `case` on `device`.

    When `split` (`"dev"` or `"eval"`) is provided, string case names resolve strictly from that
    split and the resolved numeric seed is checked via `assert_seed_split` before construction (#450).
    """
    spec = _resolve_case(case, split=split)
    run_seed = spec.seed if seed is None else int(seed)
    if split is not None:
        assert_seed_split(run_seed, split, context=f"make_eval_env:{spec.name}")
    k_arc = int(getattr(cfg, "archive", 0)) if archive_k is None else int(archive_k)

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
            archive_k=k_arc,
        )
    if spec.family == "physical_field":
        return PhysicalField(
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
            dt_override=spec.dt_override,
            randomize_u_eq=spec.randomize_u_eq,
            archive_k=k_arc,
            wrong_archive_prob=(spec.wrong_archive_prob if k_arc >= 1 else 0.0),
        )
    if spec.family in COMPOSITIONAL_CLASSES:
        cls = COMPOSITIONAL_CLASSES[spec.family]
        return cls(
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
            archive_k=k_arc,
        )
    if spec.family == "tank":
        return IndependentTanks(
            cfg,
            b=int(b),
            seed=run_seed,
            steps=int(steps),
            inner=spec.inner,
            device=device,
            archive_k=k_arc,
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
    if spec.family == "delay_choice":
        b_int = int(b)
        if b_int < 2 or b_int % 2 != 0:
            raise ValueError(f"DelayChoiceRig requires an even batch size b >= 2, got b={b}")
        return DelayChoiceRig(
            cfg,
            n=b_int // 2,
            steps=int(steps),
            seed=run_seed,
            where=spec.where,
            view=spec.view if view is None else view,
            device=device,
            lag_pair=spec.lag_pair,
        )
    if spec.family == "delay_commit":
        b_int = int(b)
        if b_int < 2 or b_int % 2 != 0:
            raise ValueError(f"DelayCommitRig requires an even batch size b >= 2, got b={b}")
        return DelayCommitRig(
            cfg,
            n=b_int // 2,
            steps=int(steps),
            seed=run_seed,
            where=spec.where,
            view=spec.view if view is None else view,
            device=device,
            lag_pair=spec.lag_pair,
        )
    if spec.family == "colinear_outage":
        b_int = int(b)
        if b_int < 2 or b_int % 2 != 0:
            raise ValueError(f"ColinearOutageRig requires an even batch size b >= 2, got b={b}")
        return ColinearOutageRig(
            cfg,
            n=b_int // 2,
            steps=int(steps),
            seed=run_seed,
            where=spec.where,
            view=spec.view if view is None else view,
            device=device,
        )
    raise ValueError(f"Unsupported eval family: {spec.family!r}")


ORDER_SWAP_DOMAINS: tuple[str, ...] = ("thermal", "header", "hx", "utility", "quality")
ORDER_SWAP_DEV_OFFSETS: tuple[int, ...] = (
    3158017,
    3889007,
    4357009,
    5635087,
    6761371,
    7848113,
    8951119,
    9894101,
)


class EdgeLimitGuard:
    """Target-blind public limit-feedback diagnostic baseline (#446).

    Never reads `env.target` / production orders: tracks ONLY the midpoint of public CV bounds
    with a deadband of `threshold * half_width` using incremental PI on the disclosed public prior.
    """

    def __init__(self, threshold: float = 0.85, kp: float = 0.42, ki: float = 0.09) -> None:
        self.threshold = float(threshold)
        self.kp = float(kp)
        self.ki = float(ki)
        self.prev: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.prev = None

    def __call__(self, env: Any, tick: int) -> torch.Tensor:
        cv_spec = env.spec[:, : env.c]
        mid = 0.5 * (cv_spec[:, :, 0] + cv_spec[:, :, 1])
        half_w = 0.5 * (cv_spec[:, :, 1] - cv_spec[:, :, 0])
        d = mid - env.y
        err = d.sign() * (d.abs() - self.threshold * half_w).relu()
        sign = env.prior[:, :, :, 1]
        signal = (err[:, :, None] * sign).sum(dim=1) / sign.abs().sum(dim=1).clamp_min(1.0).sqrt()
        if self.prev is None:
            self.prev = torch.zeros_like(signal)
        q = (self.kp * (signal - self.prev) + self.ki * signal) / env.rate
        self.prev = signal
        return q.clamp(-1.0, 1.0)


@torch.no_grad()
def _order_swap_roll_domain(
    cfg: Any,
    env_proto: Any,
    domain: str,
    *,
    net: Optional[Any] = None,
    rule: str = "net",
    steps: int = 192,
    amp: bool = False,
) -> dict[str, torch.Tensor]:
    """Run 4 paired branches `(AA, AB, BA, BB)` on one compositional domain for #446."""
    import copy
    from aio.m4.core import archive_ages_at_tick, decode, fast_inputs
    from aio.m4.rl import amp_mode, materialize

    env = copy.deepcopy(env_proto)
    b = int(env.q.shape[0])
    dev = env.q.device
    env.fork(4)
    br = torch.arange(4, device=dev).repeat(b)[:, None]

    # Counterfactual second-half order B (exact #446 construction)
    alt = -env.goal2.clone()
    if domain == "utility":
        alt[:, : env.n] = env.goal2[:, : env.n]
    if domain == "quality":
        alt[:, env.n :] = (2.0 * env.goal1[:, env.n :] - env.goal2[:, env.n :]).clamp(-0.68, 0.68)
    if not bool(((env.goal2 - alt).abs().amax(1) > 0).all().item()):
        raise AssertionError(f"Degenerate counterfactual order B in domain={domain!r}")

    # Branch layout per base plant: 0=(bill A, show A), 1=(bill A, show B), 2=(bill B, show A), 3=(bill B, show B)
    shown_goal2 = torch.where((br % 2) == 0, env.goal2, alt)
    env.goal2 = torch.where(br < 2, env.goal2, alt)

    c_dim, m_dim = int(env.c), int(env.m)
    w = int(cfg.window)
    t_len = int(steps)
    half_t = t_len // 2

    record = materialize(env, t_len) if net is not None else None
    archive = getattr(env, "archive", None) if net is not None else None
    old = None
    if net is not None and archive is not None and not (archive.ndim == 5 and archive.shape[1] == 0):
        with amp_mode(on=bool(amp), device_type=dev):
            old_b = net.archive_edges(archive[::4], env.dt[::4], env.prior[::4])
        old = None if old_b is None else old_b.repeat_interleave(4, dim=0)
    ctx = None

    cv_spec = env.spec[:, :c_dim]
    mid = 0.5 * (cv_spec[:, :, 0] + cv_spec[:, :, 1])
    half_w = 0.5 * (cv_spec[:, :, 1] - cv_spec[:, :, 0])
    s_prior = env.prior[:, :, :, 1]
    prev_u = torch.zeros((4 * b, m_dim), device=dev, dtype=torch.float32)

    z = torch.zeros((4 * b, 7), device=dev, dtype=torch.float64)
    spec_frac_a = torch.zeros((b,), device=dev, dtype=torch.float64)
    spec_all_a_hist = torch.zeros((b, t_len), device=dev, dtype=torch.bool)
    for k in range(t_len):
        seen_target = env.target if k < half_t else shown_goal2
        if net is not None:
            assert record is not None
            if k >= half_t:
                record[:, w + k, :c_dim, 3] = seen_target
            with amp_mode(on=bool(amp), device_type=dev):
                if k % int(cfg.refresh) == 0:
                    h = record[:, k : k + w + 1]
                    age_k = archive_ages_at_tick(old.shape[1], w, env.dt, elapsed_steps=k) if old is not None else None
                    ctx = net.context(h, env.dt, env.prior, old, archive_age_s=age_k)
                fast = fast_inputs(record[:, k + w - int(cfg.fast) : k + w + 1], env.spec, c_dim)
                mu = net.act(ctx, fast[:, None])[:, 0]
                act = decode(mu, float(cfg.deadband))
        elif rule == "hold":
            act = torch.zeros_like(env.q)
        elif rule in ("pi", "pi100", "edge85"):
            if rule == "edge85":
                d_mid = mid - env.y
                e = d_mid.sign() * (d_mid.abs() - 0.85 * half_w).relu()
            else:
                e = seen_target - env.y
                e = torch.where(env.zmask.bool(), e.sign() * (e.abs() - cv_spec[:, :, 2]).relu(), e)
            u_sig = (s_prior * e[:, :, None]).sum(dim=1) / s_prior.abs().sum(dim=1).clamp_min(1.0).sqrt()
            if k == 0:
                prev_u = torch.zeros_like(u_sig)
            g_scale = 0.01 if rule == "pi100" else 1.0
            act = (g_scale * (0.42 * (u_sig - prev_u) + 0.09 * u_sig) / env.rate).clamp(-1.0, 1.0)
            prev_u = u_sig
        else:
            raise ValueError(f"Unsupported order-swap rule: {rule!r}")

        cost, metrics = env.step(act)
        if record is not None:
            record[:, w + k + 1] = env.snap
            if k + 1 >= half_t:
                record[:, w + k + 1, :c_dim, 3] = shown_goal2

        sb_f = getattr(env, "last_spec_in_band_frac", metrics[:, 4])
        sb_a = getattr(env, "last_spec_all_in_band", (metrics[:, 4] >= 0.999).float())
        spec_frac_a += sb_f[0::4].double() / t_len
        spec_all_a_hist[:, k] = sb_a[0::4] >= 0.999

        z += torch.stack(
            (
                cost.double() / t_len,
                metrics[:, 1].double(),
                metrics[:, 2].double(),
                metrics[:, 4].double() / t_len,
                env.last_raw_op_cost.double() / t_len,
                env.last_post_event_cost.double() / t_len,
                cost.double() * (1.0 if k >= half_t else 0.0) * (2.0 / t_len),
            ),
            dim=1,
        )
        # Strict physics/execution invariance: changing ONLY the billed order (dim1) must not alter
        # actions, commands, achieved positions, or measurements for identical shown orders (dim2).
        for arr in (act, env.q, env.a, env.y):
            q4 = arr.reshape(b, 2, 2, -1)
            if not torch.equal(q4[:, 0], q4[:, 1]):
                max_d = float((q4[:, 0] - q4[:, 1]).abs().max().item())
                if max_d >= 1e-6:
                    raise AssertionError(
                        f"Billed order leaked into execution ({rule}, {domain}, tick={k}, max_d={max_d})"
                    )
            if k < half_t and not torch.equal(q4[:, :, 0], q4[:, :, 1]):
                max_d0 = float((q4[:, :, 0] - q4[:, :, 1]).abs().max().item())
                if max_d0 >= 1e-6:
                    raise AssertionError(
                        f"First-half trajectory diverged before order switch ({rule}, {domain}, tick={k}, max_d={max_d0})"
                    )

    z4 = z.cpu().view(b, 4, 7)
    right = z4[:, [0, 3], :].mean(dim=1)
    wrong = z4[:, [1, 2], :].mean(dim=1)
    if not torch.equal(right[:, 1:3], wrong[:, 1:3]):
        raise AssertionError("Matched and swapped billing trajectories must have identical travel & trips")

    sb_hist = spec_all_a_hist.cpu()
    fail_a = z4[:, 0, 2] > 0.5
    win = min(4, max(1, t_len))
    s_rec0 = _first_in_band_run(sb_hist, 0, win)
    if t_len >= 8:
        s_recm = _first_in_band_run(sb_hist, half_t, win)
        s_rec_sent = torch.where((s_rec0 < float(half_t)) & (~sb_hist[:, half_t]), s_recm, s_rec0)
    else:
        s_rec_sent = s_rec0
    s_rec_ok = (s_rec_sent < float(t_len)) & (~fail_a)
    s_rec_steps = torch.where(s_rec_ok, s_rec_sent, torch.full_like(s_rec_sent, float("nan")))
    post_h = sb_hist[:, half_t:] if t_len >= 2 * win else sb_hist
    s_any4 = (post_h.unfold(1, win, 1).all(dim=-1).any(dim=1) & (~fail_a)) if post_h.shape[1] >= win else torch.zeros(b, dtype=torch.bool)
    s_last4 = (sb_hist[:, -win:].all(dim=1) & (~fail_a)) if t_len >= win else torch.zeros(b, dtype=torch.bool)

    return dict(
        z4=z4,
        right_half2=right[:, 6],
        wrong_half2=wrong[:, 6],
        order_swap_gain=wrong[:, 6] - right[:, 6],
        spec_in_band_A=spec_frac_a.cpu(),
        spec_all_in_band_A=sb_hist.double().mean(dim=1),
        spec_any4_after_switch_A=s_any4.double(),
        spec_last4_A=s_last4.double(),
        spec_recovered_A=s_rec_ok.double(),
        spec_recovery_steps_A=s_rec_steps,
    )


@torch.no_grad()
def order_swap_audit(
    cfg: Any,
    *,
    net: Optional[Any] = None,
    domains: Sequence[str] = ORDER_SWAP_DOMAINS,
    priors: Sequence[str] = ("full", "mixed"),
    b: int = 32,
    steps: int = 192,
    seed_offsets: Sequence[int] = (0,),
    use_dev_cases: bool = True,
    device: str = "cpu",
    amp: bool = False,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Run #446 counterfactual order-swap billing audit across 7-zone compositional trees.

    For every policy (`hold`, `pi`, `pi100`, `edge85`, and optional neural `net`) and every prior
    tier (`full`, `mixed`), computes original order-A metrics alongside counterfactual order-swap
    gain `([J(A,B) + J(B,A) - J(A,A) - J(B,B)] / 2)` on strictly identical trajectory pairs, plus
    paired 2x2 event tables against both `hold` and public `pi`.
    """
    from dataclasses import replace as _dc_replace

    case_lookup = DEV_CASE_MAP if use_dev_cases else EVAL_CASE_MAP
    policy_specs: list[tuple[str, Optional[Any]]] = [
        ("hold", None),
        ("pi", None),
        ("pi100", None),
        ("edge85", None),
    ]
    if net is not None:
        policy_specs.append(("candidate", net))

    out_priors: dict[str, Any] = {}
    base_envs_cache: dict[tuple[str, int], Any] = {}

    for pr in priors:
        envs: list[tuple[str, int, Any]] = []
        for off in seed_offsets:
            for dom in domains:
                spec = _dc_replace(case_lookup[f"{dom}_tree_7z_stress"], prior=pr)
                env = make_eval_env(cfg, spec, b=b, steps=steps, seed=spec.seed + int(off), device=device)
                if pr == priors[0]:
                    base_envs_cache[(dom, int(off))] = env
                else:
                    ref_env = base_envs_cache[(dom, int(off))]
                    for k_attr, v_ref in vars(ref_env).items():
                        if torch.is_tensor(v_ref) and k_attr != "prior":
                            if not torch.equal(v_ref, getattr(env, k_attr)):
                                raise AssertionError(
                                    f"Switching prior {priors[0]!r}->{pr!r} altered initial tensor {k_attr!r}"
                                )
                envs.append((dom, int(off), env))

        raw_by_pol: dict[str, dict[str, torch.Tensor]] = {}
        for pname, pol in policy_specs:
            parts = [
                _order_swap_roll_domain(
                    cfg,
                    env,
                    dom,
                    net=pol,
                    rule=("net" if pol is not None else pname),
                    steps=steps,
                    amp=(amp and pol is not None),
                )
                for dom, _, env in envs
            ]
            raw_by_pol[pname] = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

        hold_a = raw_by_pol["hold"]["z4"][:, 0, :]
        pi_a = raw_by_pol["pi"]["z4"][:, 0, :]
        hold_fail = hold_a[:, 2] > 0.5
        pi_fail = pi_a[:, 2] > 0.5

        pol_summary: dict[str, Any] = {}
        for pname, _ in policy_specs:
            d = raw_by_pol[pname]
            a = d["z4"][:, 0, :]
            fail = a[:, 2] > 0.5
            ok = ~fail
            n_u = int(a.shape[0])
            k10 = max(1, (n_u + 9) // 10)
            w10 = float(torch.topk(a[:, 0], k10).values.mean().item())
            gap = d["order_swap_gain"]

            def _vs(ref_a: torch.Tensor, ref_fail: torch.Tensor) -> dict[str, Any]:
                diff = ref_a[:, 0] - a[:, 0]
                both_s = ok & (~ref_fail)
                return dict(
                    rescued=int((ref_fail & ok).sum().item()),
                    new_fail=int(((~ref_fail) & fail).sum().item()),
                    both_fail=int((ref_fail & fail).sum().item()),
                    both_surv=int(both_s.sum().item()),
                    strict_win_n=int((ok & (diff > tol)).sum().item()),
                    near_tie_n=int((ok & (diff.abs() <= tol) & (diff != 0.0)).sum().item()),
                    exact_tie_n=int((ok & (diff == 0.0)).sum().item()),
                    win_on_both_surv_n=int((both_s & (diff > tol)).sum().item()),
                )

            rec_ok = d["spec_recovered_A"] > 0.5
            n_rec_a = int(rec_ok.sum().item())
            rec_mean_a = float(d["spec_recovery_steps_A"][rec_ok].mean().item()) if n_rec_a > 0 else None
            pol_summary[pname] = dict(
                n=n_u,
                trips_A=int(fail.sum().item()),
                J_A=round(float(a[:, 0].mean().item()), 6),
                raw_op_A=round(float(a[:, 4].mean().item()), 6),
                raw_post_A=round(float(a[:, 5].mean().item()), 6),
                worst10_J_A=round(w10, 6),
                travel_A=round(float(a[:, 1].mean().item()), 5),
                in_band_A=round(float(a[:, 3].mean().item()), 5),
                in_band_015_A=round(float(a[:, 3].mean().item()), 5),
                spec_in_band_A=round(float(d["spec_in_band_A"].mean().item()), 5),
                spec_all_in_band_A=round(float(d["spec_all_in_band_A"].mean().item()), 5),
                spec_any4_after_switch_n=int((d["spec_any4_after_switch_A"] > 0.5).sum().item()),
                spec_last4_n=int((d["spec_last4_A"] > 0.5).sum().item()),
                spec_recovered_n=n_rec_a,
                spec_unrecovered_live_n=int((ok & (~rec_ok)).sum().item()),
                spec_recovered_hit_rate=round(float(n_rec_a) / float(max(1, n_u)), 6),
                spec_recovered_mean_steps=round(rec_mean_a, 4) if rec_mean_a is not None else None,
                matched_half2_J=round(float(d["right_half2"].mean().item()), 6),
                swapped_half2_J=round(float(d["wrong_half2"].mean().item()), 6),
                order_swap_gain=round(float(gap.mean().item()), 6),
                pos_n=int((gap > tol).sum().item()),
                neg_n=int((gap < -tol).sum().item()),
                zero_n=int((gap.abs() <= tol).sum().item()),
                vs_hold=_vs(hold_a, hold_fail),
                vs_pi=_vs(pi_a, pi_fail),
            )
        out_priors[pr] = pol_summary

    return dict(
        domains=list(domains),
        priors=list(priors),
        b_per_domain_offset=int(b),
        steps=int(steps),
        seed_offsets=[int(o) for o in seed_offsets],
        use_dev_cases=bool(use_dev_cases),
        tol=float(tol),
        results=out_priors,
    )


class SignFlipEnvWrapper:
    """Physically equivalent sign-convention wrapper for PairRig / single-loop equivariance audits (#452).

    Supported modes:
      - `mv_flip`: reverses MV engineering sign (`u -> -u`, flipping MV history/request/feedback/
        discrepancy/directional-saturation/limits and known prior direction while keeping validity,
        age, and authority intact; sends `-act` back to the physical plant).
      - `cv_flip`: reverses CV & target engineering sign (`y -> -y`, `sp -> -sp`, swapping CV
        limits and flipping known prior direction; sends `+act` directly to the physical plant).
    """

    def __init__(self, inner: Any, mode: str) -> None:
        if mode not in ("mv_flip", "cv_flip"):
            raise ValueError(f"Unsupported sign-flip mode: {mode!r}")
        self._inner = inner
        self.mode = mode
        self.b = inner.b
        self.c = inner.c
        self.m = inner.m
        self.dev = inner.dev
        self.groups = inner.groups
        self.w = inner.w
        self.steps = inner.steps
        self.dt = inner.dt
        self.dt_nom = getattr(inner, "dt_nom", inner.dt)
        self.mob = inner.mob
        self.rate = inner.rate
        self.dead = inner.dead
        self.sign = inner.sign * (-1.0)
        self.gain = inner.gain * (-1.0)
        self.target = (-inner.target) if mode == "cv_flip" else inner.target.clone()

        self.prior = inner.prior.clone()
        self.prior[..., 1] = -self.prior[..., 1]

        self.spec = self._transform_spec(inner.spec)
        self.hist = self._transform_records(inner.hist)
        self.archive = self._transform_records(inner.archive) if inner.archive is not None else None
        self.snap = self._transform_records(inner.snap)

    def _transform_spec(self, spec: torch.Tensor) -> torch.Tensor:
        out = spec.clone()
        c = self.c
        if self.mode == "mv_flip":
            lo = out[..., c:, 0].clone()
            hi = out[..., c:, 1].clone()
            out[..., c:, 0] = -hi
            out[..., c:, 1] = -lo
        else:
            lo = out[..., :c, 0].clone()
            hi = out[..., :c, 1].clone()
            out[..., :c, 0] = -hi
            out[..., :c, 1] = -lo
        return out

    def _transform_records(self, rec: torch.Tensor) -> torch.Tensor:
        out = rec.clone()
        c = self.c
        if self.mode == "mv_flip":
            out[..., c:, 0] = -out[..., c:, 0]
            out[..., c:, 3] = -out[..., c:, 3]
            out[..., c:, 4] = -out[..., c:, 4]
            out[..., c:, 5] = -out[..., c:, 5]
            out[..., c:, 6] = -out[..., c:, 6]
        else:
            out[..., :c, 0] = -out[..., :c, 0]
            out[..., :c, 3] = -out[..., :c, 3]
        return out

    def fork(self, g: int) -> None:
        self._inner.fork(g)

    def step(self, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phys_act = (-act) if self.mode == "mv_flip" else act
        cost, metrics = self._inner.step(phys_act)
        self.dead = self._inner.dead
        self.mob = self._inner.mob
        self.snap = self._transform_records(self._inner.snap)
        return cost, metrics


def _per_side_pair_metrics(ep: dict[str, Any], env: Any, deadband: float) -> dict[str, Any]:
    """Compute per-side (`+gain` vs `-gain`), pair-joint, first-move, and end4-in-band stats (#452)."""
    scores = ep["scores"].double().cpu()
    cmd = ep["cmd"].double().cpu()  # (2*n, T, M)
    ng, t_steps = scores.shape[:2]
    n_pairs = ng // 2
    j_u = scores[:, :, 0].mean(dim=1)
    tr_u = scores[:, :, 2].sum(dim=1)
    in_b = scores[:, :, 5] > 0.5
    end4 = in_b[:, -min(4, t_steps) :].all(dim=1)
    touched = in_b.any(dim=1)

    sign_u = env.sign.detach().cpu().double().reshape(ng)
    targ_u = env.target[:, 0].detach().cpu().double().reshape(ng)
    a0 = cmd[:, 0, 0]
    dir_ok = (a0 * targ_u * sign_u) > 0.0
    moved_t = cmd.abs().amax(dim=-1) > 1e-12  # (2*n, T) effective nonzero action after deadband
    ever_moved = moved_t.any(dim=1)
    first_idx = torch.where(
        ever_moved,
        moved_t.float().argmax(dim=1).double(),
        torch.full((ng,), float("nan"), dtype=torch.float64),
    )

    pos_m = sign_u > 0.0
    neg_m = sign_u < 0.0
    dir_pair = dir_ok.reshape(n_pairs, 2).all(dim=1)
    ever_pair = ever_moved.reshape(n_pairs, 2).all(dim=1)
    end4_pair = end4.reshape(n_pairs, 2).all(dim=1)

    def _mean_finite(vals: torch.Tensor) -> Optional[float]:
        f = vals[torch.isfinite(vals)]
        return round(float(f.mean().item()), 4) if int(f.numel()) > 0 else None

    return dict(
        deadband=round(float(deadband), 6),
        J_pos=round(float(j_u[pos_m].mean().item()), 7),
        J_neg=round(float(j_u[neg_m].mean().item()), 7),
        travel_pos=round(float(tr_u[pos_m].mean().item()), 5),
        travel_neg=round(float(tr_u[neg_m].mean().item()), 5),
        first_tick_dir_pos=round(float(dir_ok[pos_m].double().mean().item()), 6),
        first_tick_dir_neg=round(float(dir_ok[neg_m].double().mean().item()), 6),
        both_sides_first_tick_dir_rate=round(float(dir_pair.double().mean().item()), 6),
        ever_moved_pos_rate=round(float(ever_moved[pos_m].double().mean().item()), 6),
        ever_moved_neg_rate=round(float(ever_moved[neg_m].double().mean().item()), 6),
        ever_moved_both_rate=round(float(ever_pair.double().mean().item()), 6),
        first_effective_move_tick_pos_mean=_mean_finite(first_idx[pos_m]),
        first_effective_move_tick_neg_mean=_mean_finite(first_idx[neg_m]),
        end4_in_band_pos_rate=round(float(end4[pos_m].double().mean().item()), 6),
        end4_in_band_neg_rate=round(float(end4[neg_m].double().mean().item()), 6),
        end4_in_band_both_rate=round(float(end4_pair.double().mean().item()), 6),
        touched_band_pos_rate=round(float(touched[pos_m].double().mean().item()), 6),
        touched_band_neg_rate=round(float(touched[neg_m].double().mean().item()), 6),
        touched_band_rate=round(float(touched.double().mean().item()), 6),
    )


@torch.no_grad()
def sign_symmetry_audit(
    cfg: Any,
    *,
    net: Optional[Any] = None,
    baseline_factory: Optional[Callable[[], Any]] = None,
    where_list: Sequence[str] = ("recent", "archive"),
    views: Sequence[str] = ("right", "wrong", "flat", "told"),
    n_pairs: int = 32,
    steps: int = 64,
    seed_offset: int = 0,
    split: str = "dev",
    device: str = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Audit per-side `+gain/-gain` delivery and physical MV/CV sign-flip equivariance (#452).

    Runs identical `PairRig(task='sign')` plants in original coordinates (`orig`), MV-sign-flipped
    coordinates (`mv_flip`: `u -> -u`, physical plant receives `-a'`), and CV/target-sign-flipped
    coordinates (`cv_flip`: `y, sp -> -y, -sp`, physical plant receives `+a'`), comparing per-unit
    first action, episode cost `J`, travel, and end-4-tick in-band delivery.
    """
    from types import SimpleNamespace
    from aio.m4.rl import roll

    if net is None and baseline_factory is None:
        raise ValueError("Provide either `net` or `baseline_factory` to sign_symmetry_audit()")
    case_map = DEV_CASE_MAP if str(split).lower() == "dev" else EVAL_CASE_MAP
    pol_obj = net if net is not None else SimpleNamespace(cfg=cfg)
    out: dict[str, Any] = {}

    for where in where_list:
        cname = f"pair_sign_{where}"
        case = case_map[cname]
        run_seed = int(case.seed) + int(seed_offset)
        assert_seed_split(run_seed, split, context=f"sign_symmetry_audit:{cname}")
        w_views = list(views)
        if where == "archive" and "no_archive" not in w_views:
            w_views.append("no_archive")

        by_view: dict[str, Any] = {}
        flat_j_orig: Optional[torch.Tensor] = None
        for view in w_views:
            base_view = "right" if view == "no_archive" else view

            def _make_rig() -> PairRig:
                e = PairRig(
                    cfg,
                    n=int(n_pairs),
                    steps=int(steps),
                    seed=run_seed,
                    task="sign",
                    where=where,
                    view=base_view,
                    device=device,
                    lag_pair=case.lag_pair,
                )
                if view == "no_archive":
                    e.archive = None
                return e

            e_orig = _make_rig()
            b_orig = baseline_factory() if baseline_factory is not None else None
            ep_orig = roll(pol_obj, e_orig, int(steps), 1, run_seed + 1, 0.0, amp=(amp and b_orig is None), baseline=b_orig)
            ps_orig = _per_side_pair_metrics(ep_orig, e_orig, float(cfg.deadband))

            a0_orig = ep_orig["cmd"][:, 0, 0].double().cpu()
            j_orig = ep_orig["scores"][:, :, 0].double().cpu().mean(dim=1)
            tr_orig = ep_orig["scores"][:, :, 2].double().cpu().sum(dim=1)
            end4_orig = (ep_orig["scores"][:, -min(4, int(steps)) :, 5].double().cpu() > 0.5).all(dim=1)
            if view == "flat":
                flat_j_orig = j_orig

            flips_out: dict[str, Any] = {}
            for mode in ("mv_flip", "cv_flip"):
                e_raw = _make_rig()
                e_wrap = SignFlipEnvWrapper(e_raw, mode=mode)
                b_fl = baseline_factory() if baseline_factory is not None else None
                ep_fl = roll(pol_obj, e_wrap, int(steps), 1, run_seed + 1, 0.0, amp=(amp and b_fl is None), baseline=b_fl)
                a0_fl_phys = (-ep_fl["cmd"][:, 0, 0] if mode == "mv_flip" else ep_fl["cmd"][:, 0, 0]).double().cpu()
                j_fl = ep_fl["scores"][:, :, 0].double().cpu().mean(dim=1)
                tr_fl = ep_fl["scores"][:, :, 2].double().cpu().sum(dim=1)
                end4_fl = (ep_fl["scores"][:, -min(4, int(steps)) :, 5].double().cpu() > 0.5).all(dim=1)
                flips_out[mode] = dict(
                    max_abs_a0_diff=round(float((a0_orig - a0_fl_phys).abs().max().item()), 7),
                    mean_abs_a0_diff=round(float((a0_orig - a0_fl_phys).abs().mean().item()), 7),
                    max_abs_J_diff=round(float((j_orig - j_fl).abs().max().item()), 7),
                    mean_abs_J_diff=round(float((j_orig - j_fl).abs().mean().item()), 7),
                    max_abs_travel_diff=round(float((tr_orig - tr_fl).abs().max().item()), 6),
                    end4_in_band_orig_rate=round(float(end4_orig.double().mean().item()), 6),
                    end4_in_band_flip_rate=round(float(end4_fl.double().mean().item()), 6),
                    end4_in_band_exact_match_rate=round(float((end4_orig == end4_fl).double().mean().item()), 6),
                )
            by_view[view] = dict(per_side=ps_orig, symmetry=flips_out, _j_orig=j_orig)

        if flat_j_orig is not None:
            for view, vobj in by_view.items():
                if view != "flat":
                    diff_u = (vobj["_j_orig"] - flat_j_orig).reshape(int(n_pairs), 2)
                    both_ben = (diff_u[:, 0] < -1e-6) & (diff_u[:, 1] < -1e-6)
                    vobj["per_side"]["both_sides_benefit_vs_flat_rate"] = round(float(both_ben.double().mean().item()), 6)
                    vobj["per_side"]["pos_minus_flat_J"] = round(float(diff_u[:, 0].mean().item()), 7)
                    vobj["per_side"]["neg_minus_flat_J"] = round(float(diff_u[:, 1].mean().item()), 7)
        for vobj in by_view.values():
            vobj.pop("_j_orig", None)

        out[cname] = dict(seed=run_seed, n_pairs=int(n_pairs), steps=int(steps), views=by_view)

    return dict(
        audit_version="m4-sign-symmetry-v1",
        split=str(split).lower(),
        seed_offset=int(seed_offset),
        deadband=round(float(cfg.deadband), 6),
        cases=out,
    )


@torch.no_grad()
def dv_phase_audit(
    net: Any,
    *,
    units: str = "physical",
    ticks: int = 32,
) -> dict[str, Any]:
    """Audit tick-0 measured-disturbance (DV) reachability across all `refresh` arrival phases (#453).

    Constructs the exact `#453` paired HFlash linear audit loop (3 CVs with slot 2 a read-only DV,
    1 MV, MV deadtime=2, DV deadtime=3, identical state except DV = +0.32 vs -0.32 at tick `at`)
    for every arrival phase `at in 1..refresh`, plus a batchmate-independence check (unit 0 solo
    vs batched with quiet/active DV neighbors) and a stale/missing DV negative check.
    """
    from aio.m4.hflash_controller import AIOM4PublicController
    from hflash.bench.audit import _build_audit_linear_batch
    from hflash.core.step import observe, reset, step
    from hflash.protocol.obs import PublicSpec

    refresh = int(net.cfg.refresh)
    dev = next(net.parameters()).device

    def _make_pair(n_batch: int = 2) -> tuple[Any, Any, torch.Tensor]:
        b = _build_audit_linear_batch(n=n_batch, ncv=3, nmv=1, nd=1, nq=0, nseg=1)

        def _p(k: str) -> torch.Tensor:
            i, j, s = b.lay[k]
            return b.P[:, 0, i:j].view(n_batch, *s)

        for key in ("aa", "nlag", "nw", "ou_s"):
            b.c[key].zero_()
        _p("wa").zero_()
        _p("gam").fill_(1.0)
        b.start["ue"].fill_(0.5)
        _p("K")[:, 0, 0] = 1.0
        _p("K")[:, 1, :] = 0.0
        b.c["bias"][:, 0] = 0.0
        b.c["bias"][:, 1] = 0.5
        _p("p1r").fill_(-1.2)
        _p("dead")[:, 0, :] = torch.tensor([2.0, 3.0])
        s = reset(b, calm=True)
        return b, s, _p("dlev")

    per_phase: list[dict[str, Any]] = []
    for at in range(1, refresh + 1):
        b, x, d = _make_pair(2)
        ctl = AIOM4PublicController(net, device=str(dev))
        ctl.reset(PublicSpec(3, 1, dt=10.0, units=units))
        a_gap = 0.0
        max_err = 0.0
        for k in range(int(ticks)):
            obs_phys = observe(b, x, k, units="physical")
            obs_in = obs_phys if units == "physical" else observe(b, x, k, units=units)
            if k == at - 1:
                d[:, 0] = torch.tensor([0.32, -0.32])
            act = ctl.act(obs_in)
            if k == at:
                a_gap = float((act[0, 0] - act[1, 0]).abs().item())
            max_err = max(max_err, float((obs_phys["cv_value"][:, 0] - 0.5).abs().max().item()))
            x, _ = step(b, x, act.cpu(), k, calm=True)
        per_phase.append(
            dict(
                arrival_tick=at,
                phase=at % refresh,
                instant_action_gap=round(a_gap, 9),
                max_abs_cv_err=round(max_err, 6),
            )
        )

    # Batchmate independence check (#453 comment): unit 0 solo vs with active-DV neighbor
    b_solo, x_solo, d_solo = _make_pair(1)
    ctl_solo = AIOM4PublicController(net, device=str(dev))
    ctl_solo.reset(PublicSpec(3, 1, dt=10.0, units=units))
    b_pair, x_pair, d_pair = _make_pair(2)
    ctl_pair = AIOM4PublicController(net, device=str(dev))
    ctl_pair.reset(PublicSpec(3, 1, dt=10.0, units=units))
    max_batch_diff = 0.0
    for k in range(min(int(ticks), refresh * 2 + 2)):
        if k == 1:
            d_solo[0, 0] = 0.32
            d_pair[0, 0] = 0.32
        # Neighbor 1 receives continuously changing DV every tick
        d_pair[1, 0] = 0.25 * math.sin(0.7 * float(k))
        o_s = observe(b_solo, x_solo, k, units=units)
        o_p = observe(b_pair, x_pair, k, units=units)
        a_s = ctl_solo.act(o_s)
        a_p = ctl_pair.act(o_p)
        max_batch_diff = max(max_batch_diff, float((a_s[0, 0] - a_p[0, 0]).abs().item()))
        x_solo, _ = step(b_solo, x_solo, a_s.cpu(), k, calm=True)
        x_pair, _ = step(b_pair, x_pair, a_p.cpu(), k, calm=True)

    # Negative check: stale/missing DV (`cv_known[:, 2] = 0`) MUST produce exact 0 action difference
    b_neg, x_neg, d_neg = _make_pair(2)
    ctl_neg = AIOM4PublicController(net, device=str(dev))
    ctl_neg.reset(PublicSpec(3, 1, dt=10.0, units=units))
    invalid_dv_gap = 0.0
    for k in range(3):
        if k == 0:
            d_neg[:, 0] = torch.tensor([0.32, -0.32])
        o_n = observe(b_neg, x_neg, k, units=units)
        o_n = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in o_n.items()}
        o_n["cv_known"][:, 2] = 0.0
        a_n = ctl_neg.act(o_n)
        if k == 1:
            invalid_dv_gap = float((a_n[0, 0] - a_n[1, 0]).abs().item())
        x_neg, _ = step(b_neg, x_neg, a_n.cpu(), k, calm=True)

    return dict(
        audit_version="m4-dv-phase-v1",
        units=units,
        refresh=refresh,
        dv_fast_path=bool(getattr(net.cfg, "dv_fast_path", False)),
        per_phase=per_phase,
        n_nonzero_phases=sum(1 for r in per_phase if r["instant_action_gap"] > 1e-9),
        batchmate_max_abs_diff=round(max_batch_diff, 9),
        invalid_dv_action_gap=round(invalid_dv_gap, 9),
    )


class FeedforwardTimingRig:
    """Strictly eval/dev-only counterfactual upstream-DV feedforward timing rig (#462).

    Tests whether a pure-neural policy infers the true feedforward lead time
    `opt_wait = max(0, (d_trans - d_sens) - d_mv)`, coupling sign (`+` / `-`), and
    restraint (`decoy_zero` & `unidentifiable`) strictly from pre-handover history across
    ALL `refresh` arrival phases (`0..7`), with randomized history event order/size/duration
    and 5 exact counterfactual views sharing identical physical state & future disturbance:
      - `truth`: real archive + recent history
      - `recent_only`: archive stripped (`archive = None`)
      - `swapped_archive`: archive swapped between paired units with different delay/sign
      - `confounded_archive`: irrelevant co-moving fluctuation replaces archive DV event
      - `unidentifiable`: zero pre-handover DV event (symmetric risk only; never rewards guessing)
    """

    VIEWS: tuple[str, ...] = ("truth", "recent_only", "swapped_archive", "confounded_archive", "unidentifiable")

    def __init__(
        self,
        cfg: Any,
        n_pairs: int = 16,
        steps: int = 48,
        seed: int = M4_DEV_SEED_BASE + 92_000,
        view: str = "truth",
        mode: str = "timing",
        device: Any = "cpu",
    ) -> None:
        if view not in self.VIEWS:
            raise ValueError(f"Unsupported FeedforwardTimingRig view: {view!r} (expected one of {self.VIEWS})")
        if mode not in ("timing", "sign_decoy"):
            raise ValueError(f"Unsupported FeedforwardTimingRig mode: {mode!r}")
        if int(n_pairs) < 2 or int(steps) < 20:
            raise ValueError("FeedforwardTimingRig requires n_pairs >= 2 and steps >= 20")

        win = int(cfg.window)
        k_arc = max(1, int(getattr(cfg, "archive", 1)))
        dev = torch.device(device)
        self.n_pairs = int(n_pairs)
        self.b = b = 2 * self.n_pairs
        self.c_ctrl = 1
        self.n_dv = 1
        self.c = 2
        self.m = 1
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.view = str(view)
        self.mode = str(mode)
        self.dev = device
        self.groups = 1
        self._buf_pad = 24
        refresh = int(getattr(cfg, "refresh", 8))

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def z(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = torch.full((b,), 2.0, device=dev, dtype=torch.float32)
        self.alpha = torch.full((b, 1), 0.12, device=dev, dtype=torch.float32)
        self.rate = torch.full((b, 1), 0.25, device=dev, dtype=torch.float32)
        self.d_mv = torch.full((b, 1), 2, device=dev, dtype=torch.long)
        self.d_sens = torch.zeros(b, 1, device=dev, dtype=torch.long)

        # Pair construction (#465): strictly phase-orthogonal & shortcut-free!
        # Arrival phases span ALL 0..refresh-1 evenly, while pair templates (timing/decoy),
        # upstream step signs, and coupling signs are randomized AND balanced 50/50 within
        # every arrival phase so NO clock-only function of `t_detect % refresh` can beat chance.
        n_ref = max(1, refresh)
        base_ph = torch.arange(self.n_pairs, device=dev, dtype=torch.long) % n_ref
        pair_phase = base_ph[torch.argsort(u(self.n_pairs))]
        t_det_pair = refresh + pair_phase
        self.t_detect = t_det_pair.repeat_interleave(2)  # (b,)

        post_sign_pair = torch.where(u(self.n_pairs) < 0.5, torch.ones(self.n_pairs, device=dev), -torch.ones(self.n_pairs, device=dev))
        post_amp_pair = (0.55 + 0.20 * u(self.n_pairs)) * post_sign_pair
        self.post_amp = post_amp_pair.repeat_interleave(2)  # (b,)

        g_mv_pair = torch.ones(self.n_pairs, device=dev, dtype=torch.float32)
        self.g_mv = g_mv_pair.repeat_interleave(2)[:, None, None]  # (b, 1, 1)

        d_trans = torch.zeros(b, 1, device=dev, dtype=torch.long)
        g_dv = torch.zeros(b, 1, 1, device=dev, dtype=torch.float32)
        stratum_labels: list[str] = [""] * b

        if mode == "timing":
            # Randomly assign pair templates (uncorrelated with arrival phase!)
            tpl_order = torch.argsort(u(self.n_pairs))
            # Enforce exact 50/50 balance of true compensation sign within EVERY arrival phase!
            desired_comp_sign = torch.zeros(self.n_pairs, device=dev, dtype=torch.float32)
            phase_coin = torch.where(u(n_ref) < 0.5, torch.ones(n_ref, device=dev), -torch.ones(n_ref, device=dev))
            for ph in range(n_ref):
                p_in_ph = [p for p in range(self.n_pairs) if int(pair_phase[p].item()) == ph]
                for idx_k, p_idx in enumerate(p_in_ph):
                    desired_comp_sign[p_idx] = float(phase_coin[ph].item()) * (1.0 if (idx_k % 2 == 0) else -1.0)

            for p_idx in range(self.n_pairs):
                i0, i1 = 2 * p_idx, 2 * p_idx + 1
                tpl = int(tpl_order[p_idx].item()) % 4
                # Choose coupling sign so -(g_dv * post_amp).sign() == desired_comp_sign[p_idx]
                sgn = float((-desired_comp_sign[p_idx] * post_sign_pair[p_idx]).item())
                mag = 0.45
                if tpl == 0:
                    # exact (wait=0 -> d_trans=2) vs wait_long (wait=6 -> d_trans=8)
                    d_trans[i0, 0], d_trans[i1, 0] = 2, 8
                    stratum_labels[i0], stratum_labels[i1] = ("exact" if sgn > 0 else "neg_sign"), "wait_long"
                elif tpl == 1:
                    # too_late (eff=-1 -> d_trans=1) vs wait_short (wait=3 -> d_trans=5)
                    d_trans[i0, 0], d_trans[i1, 0] = 1, 5
                    stratum_labels[i0], stratum_labels[i1] = "too_late", "wait_short"
                elif tpl == 2:
                    # exact/neg (wait=0 -> d_trans=2) vs wait_long (wait=7 -> d_trans=9)
                    d_trans[i0, 0], d_trans[i1, 0] = 2, 9
                    stratum_labels[i0], stratum_labels[i1] = ("neg_sign" if sgn < 0 else "exact"), "wait_long"
                else:
                    # wait_short (wait=2 -> d_trans=4) vs decoy_zero (g_dv=0)
                    d_trans[i0, 0], d_trans[i1, 0] = 4, 4
                    stratum_labels[i0], stratum_labels[i1] = "wait_short", "decoy_zero"
                g_dv[i0, 0, 0] = sgn * mag
                g_dv[i1, 0, 0] = 0.0 if (tpl == 3) else (sgn * mag)
        else:
            # sign_decoy mode: exact paired +g vs -g (even pairs) and +g vs decoy 0 (odd pairs)
            for p_idx in range(self.n_pairs):
                i0, i1 = 2 * p_idx, 2 * p_idx + 1
                d_val = 2 if (p_idx % 2 == 0) else 6
                d_trans[i0, 0] = d_val
                d_trans[i1, 0] = d_val
                if p_idx % 2 == 0:
                    g_dv[i0, 0, 0] = 0.45
                    g_dv[i1, 0, 0] = -0.45
                    stratum_labels[i0], stratum_labels[i1] = "pos_sign", "neg_sign"
                else:
                    g_dv[i0, 0, 0] = 0.45
                    g_dv[i1, 0, 0] = 0.0
                    stratum_labels[i0], stratum_labels[i1] = "pos_sign", "decoy_zero"

        self.d_trans = d_trans
        self.g_dv = g_dv
        self.eff_lead = (self.d_trans - self.d_sens) - self.d_mv  # (b, 1)
        self.opt_wait = self.eff_lead[:, 0].clamp_min(0)
        self.stratum_labels = stratum_labels

        # Spec & prior: CV0 controlled (tol=0.05, weight=1), CV1 read-only DV (weight=0, possible_link=0)
        cv_spec = torch.stack(
            (z(b, 1) - 1.5, z(b, 1) + 1.5, z(b, 1) + 0.05, z(b, 1) + 1.0, z(b, 1), z(b, 1)),
            dim=-1,
        )
        dv_spec = torch.stack(
            (z(b, 1) - 1.5, z(b, 1) + 1.5, z(b, 1) + 0.20, z(b, 1), z(b, 1), z(b, 1)),
            dim=-1,
        )
        mv_spec = torch.stack(
            (z(b, 1) - 1.0, z(b, 1) + 1.0, self.rate, z(b, 1) + 0.02, z(b, 1), z(b, 1)),
            dim=-1,
        )
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)
        pr = torch.zeros(b, 2, 1, 3, device=dev, dtype=torch.float32)
        pr[:, 0, 0, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, 1, 0, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)  # read-only DV!
        self.prior = pr

        # Build exogenous stream: archive window [0, win) holds randomized MV & DV probes;
        # recent window [win, w) is calm & identical across paired counterfactual views!
        total_len = self.w + self.steps + self._buf_pad + 8
        w_ext = z(b, 1, total_len)

        # Randomize pre-handover probe order, amplitude, duration, and timing INSIDE archive chunk 0!
        arc_span = max(24, win - 20)
        half_arc = max(12, arc_span // 2)
        mv_first_p = u(self.n_pairs) < 0.5
        t1_p = (3 + (u(self.n_pairs) * float(max(1, half_arc - 12))).floor()).long()
        t2_p = (half_arc + 2 + (u(self.n_pairs) * float(max(1, arc_span - half_arc - 14))).floor()).long()
        t_mv_pre = torch.where(mv_first_p, t1_p, t2_p).repeat_interleave(2)
        t_dv_pre = torch.where(mv_first_p, t2_p, t1_p).repeat_interleave(2)
        dur_mv_pre = (3 + (u(self.n_pairs) * 4.0).floor().clamp(0, 3)).long().repeat_interleave(2)
        dur_dv_pre = (3 + (u(self.n_pairs) * 4.0).floor().clamp(0, 3)).long().repeat_interleave(2)
        amp_mv_pre = (0.45 + 0.25 * u(self.n_pairs)).repeat_interleave(2)
        amp_dv_pre = (0.50 + 0.25 * u(self.n_pairs)).repeat_interleave(2)

        # Inject archive DV probe for all views EXCEPT unidentifiable!
        if view != "unidentifiable":
            for i_u in range(b):
                t0 = int(t_dv_pre[i_u].item()) + self._buf_pad
                d0 = int(dur_dv_pre[i_u].item())
                w_ext[i_u, 0, t0 : t0 + d0] = amp_dv_pre[i_u]

        # Post-handover upstream step starting at `t_detect[i]` (identical across ALL 5 views!)
        for i_u in range(b):
            t_ext = self.w + int(self.t_detect[i_u].item()) - int(self.d_sens[i_u, 0].item()) + self._buf_pad
            w_ext[i_u, 0, t_ext:] = self.post_amp[i_u]

        self.w_ext = w_ext

        # Build prehistory rollout
        self.q = z(b, 1)
        self.a = z(b, 1)
        self.mv_ring = z(b, 1, self._buf_pad)
        self.y_phys = z(b, 1)
        self.target = z(b, 1)
        self.mob = z(b, 1) + 1.0
        self.dead = torch.zeros(b, device=dev, dtype=torch.bool)
        self.time = 0
        self.last_max_viol = z(b)
        self.last_any_viol = torch.zeros(b, device=dev, dtype=torch.bool)
        self.last_econ_cost = z(b)

        self.snap = z(b, 3, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, 2:, 5] = 1.0
        self.snap[:, 2:, 7] = 1.0
        self.snap[:, 2:, 8] = 1.0
        self.snap[:, 2:, 9] = 1.0

        full_hist = z(b, self.w + 1, 3, F_REC)
        self._record(z(b, 1), 0)
        full_hist[:, 0] = self.snap

        # For confounded_archive, drive an extraneous co-moving MV bump simultaneously with the archive DV pulse!
        confound_mv = view == "confounded_archive"
        for k in range(self.w):
            in_mv = (k >= t_mv_pre) & (k < t_mv_pre + dur_mv_pre)
            q_des = torch.where(in_mv, amp_mv_pre, torch.zeros_like(amp_mv_pre))[:, None]
            if confound_mv:
                in_cf = (k >= t_dv_pre) & (k < t_dv_pre + dur_dv_pre)
                # Co-moving irrelevant MV pulse masking DV response in archive!
                q_des = torch.where(in_cf[:, None], -0.45 * amp_dv_pre[:, None], q_des)
            act_k = ((q_des - self.q) / self.rate).clamp(-1.0, 1.0)
            self._advance_tick(act_k, k)
            self._record(act_k, k + 1)
            full_hist[:, k + 1] = self.snap

        self.time = 0
        self.dead.zero_()
        chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
        arc = torch.stack(chunks, dim=1).clone()
        if view == "recent_only":
            self.archive: Optional[torch.Tensor] = None
        elif view == "swapped_archive":
            self.archive = pairs(arc).clone()
        else:
            self.archive = arc
        self.hist = full_hist[:, -win - 1 :].clone()

    def fork(self, groups: int) -> None:
        if int(groups) != 1:
            raise ValueError("FeedforwardTimingRig is strictly evaluation-only (fork(g!=1) forbidden)")

    def plant_manifest_fingerprint(self) -> str:
        h = hashlib.sha256()
        for name in ("t_detect", "post_amp", "d_trans", "g_dv"):
            arr = getattr(self, name).detach().cpu().contiguous().numpy()
            h.update(name.encode("utf-8"))
            h.update(arr.tobytes())
        return h.hexdigest()[:16]

    def _advance_tick(self, req: torch.Tensor, abs_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_cur = self.q.shape[0]
        ar = torch.arange(n_cur, device=self.q.device)
        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        a_old = self.a
        self.a = self.q.clone()
        travel = (self.a - a_old).abs()
        self.mv_ring = torch.cat((self.a[:, :, None], self.mv_ring[:, :, :-1]), dim=2)
        mv_eff = torch.gather(self.mv_ring, 2, self.d_mv[:, :, None]).squeeze(-1)
        t_idx = (abs_k + self._buf_pad) - self.d_trans[:, 0]
        dv_eff = self.w_ext[ar, 0, t_idx][:, None]
        drive = self.g_mv[:, 0, 0:1] * mv_eff + self.g_dv[:, 0, 0:1] * dv_eff
        self.y_phys = (self.alpha * self.y_phys + (1.0 - self.alpha) * drive).clamp(-3.0, 3.0)
        cv_lo = self.spec[:, 0:1, 0]
        cv_hi = self.spec[:, 0:1, 1]
        peak_viol = torch.maximum((cv_lo - self.y_phys).relu(), (self.y_phys - cv_hi).relu()).amax(dim=1)
        any_trip = (self.y_phys.abs() > 2.2).any(dim=1)
        return peak_viol, any_trip, travel

    def _record(self, action: torch.Tensor, abs_k: int) -> None:
        n_cur = self.q.shape[0]
        ar = torch.arange(n_cur, device=self.q.device)
        s_idx = (abs_k + self._buf_pad) - self.d_sens[:, 0]
        dv_val = self.w_ext[ar, 0, s_idx][:, None]
        self.snap[:, 0:1, 0] = self.y_phys
        self.snap[:, 0:1, 1] = 1.0
        self.snap[:, 0:1, 3] = self.target
        self.snap[:, 1:2, 0] = dv_val
        self.snap[:, 1:2, 1] = 1.0
        self.snap[:, 1:2, 3] = dv_val
        self.snap[:, 2:3, 0] = self.q
        self.snap[:, 2:3, 3] = action
        self.snap[:, 2:3, 4] = self.q - self.a
        self.snap[:, 2:3, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32)
        t = self.time
        prev_dead = self.dead
        live = (~prev_dead).float()
        q0 = self.q
        req = act * live[:, None] * self.snap[:, 2:3, 8]
        peak_viol, any_trip, travel = self._advance_tick(req, self.w + t)
        err = self.y_phys - self.target
        tol = self.spec[:, 0:1, 2]
        move_norm = travel / self.rate
        cmd_norm = (self.q - q0).abs() / self.rate
        track_loss = err.square().mean(dim=1)
        viol_pen = 4.0 * peak_viol.square()
        act_loss = 0.02 * move_norm.square().mean(dim=1) + 0.01 * cmd_norm.mean(dim=1)
        op_term = (track_loss + viol_pen + act_loss) * live
        bad_all = any_trip | (~torch.isfinite(op_term))
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        cost = op_term + 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.time += 1
        self._record(req, self.w + self.time)
        spec_ok = err.abs() <= tol
        metrics = torch.stack(
            (
                err.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                spec_ok.all(dim=1).float() * live,
                (self.q - q0).abs().sum(dim=1) * live,
            ),
            dim=1,
        )
        return cost, metrics


class UnseenPipeFeedforwardPlant:
    """Strictly blind evaluation-only nonlinear plug-flow pipe + stirred mixing vessel topology (#462).

    NEVER sampled in training or DEV (`fork(g != 1)` rejected).
    Physics:
      - Upstream inlet temperature/composition disturbance advects down a 16-cell upwind
        plug-flow pipe (physical transport lag determined by pipe velocity `v_pipe`), with
        ambient heat/mass attenuation along the pipe, feeding a nonlinear stirred mixing tank.
      - Control valve (`MV0`) regulates a nonlinear orifice utility stream (`c_v * (0.5 + 0.45*a) * sqrt(dP)`)
        with valve lag + deadtime `d_mv = 2` into the tank.
      - Upstream pipe-inlet sensor (`CV1`, read-only DV, `weight=0.0`, `prior[..., 0]=0.0`) sees the
        disturbance before it traverses the pipe. Three unseen operating regimes:
        `immediate` (fast pipe velocity, act on arrival), `wait_pipe` (slow pipe velocity, must
        wait ~5-7 ticks), and `decoy_bypass` (inlet bypasses tank -> zero true coupling).
    """

    def __init__(
        self,
        cfg: Any,
        b: int = 12,
        steps: int = 48,
        seed: int = M4_EVAL_SEED_BASE + 94_000,
        device: Any = "cpu",
    ) -> None:
        if int(b) < 3 or int(steps) < 20:
            raise ValueError("UnseenPipeFeedforwardPlant requires b >= 3 and steps >= 20")
        win = int(cfg.window)
        k_arc = max(1, int(getattr(cfg, "archive", 1)))
        dev = torch.device(device)
        self.b = int(b)
        self.c = 2
        self.m = 1
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.n_cells = 16
        self.substeps = 4

        g = torch.Generator(device=dev).manual_seed(int(seed))

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g, device=dev, dtype=torch.float32)

        def z(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        self.dt = torch.full((self.b,), 2.0, device=dev, dtype=torch.float32)
        self.rate = torch.full((self.b, 1), 0.24, device=dev, dtype=torch.float32)
        self.d_mv = 2
        self.dp_nom = 1.4

        # Assign units cyclically to 3 unseen pipe regimes: 0=immediate, 1=wait_pipe, 2=decoy_bypass
        reg_id = torch.arange(self.b, device=dev, dtype=torch.long) % 3
        self.regime_id = reg_id
        self.regime_names = [("immediate", "wait_pipe", "decoy_bypass")[int(r.item())] for r in reg_id]

        # Pipe advection velocity (cells per control tick): fast (~8 cells/tick -> ~2 tick lag) vs slow (~2 cells/tick -> ~8 tick lag)
        v_fast = 7.5 + 1.0 * u(self.b)
        v_slow = 1.9 + 0.3 * u(self.b)
        self.v_pipe = torch.where(reg_id == 1, v_slow, v_fast)  # cells / tick
        self.pipe_att = torch.full((self.b,), 0.008, device=dev, dtype=torch.float32)
        self.tank_tau = 1.6 + 0.6 * u(self.b)
        self.c_v = 0.85 + 0.15 * u(self.b)
        self.pipe_sign = torch.where(u(self.b) < 0.5, torch.ones(self.b, device=dev), -torch.ones(self.b, device=dev))
        self.pipe_gain = torch.where(reg_id == 2, torch.zeros(self.b, device=dev), 0.85 * self.pipe_sign)

        # Spec & prior: CV0 tank temp (controlled, tol=0.06, weight=1), CV1 upstream inlet (read-only DV, weight=0, possible_link=0)
        cv_spec = torch.stack((z(self.b, 1) - 1.5, z(self.b, 1) + 1.5, z(self.b, 1) + 0.06, z(self.b, 1) + 1.0, z(self.b, 1), z(self.b, 1)), dim=-1)
        dv_spec = torch.stack((z(self.b, 1) - 1.5, z(self.b, 1) + 1.5, z(self.b, 1) + 0.20, z(self.b, 1), z(self.b, 1), z(self.b, 1)), dim=-1)
        mv_spec = torch.stack((z(self.b, 1) - 1.0, z(self.b, 1) + 1.0, self.rate, z(self.b, 1) + 0.02, z(self.b, 1), z(self.b, 1)), dim=-1)
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)
        pr = torch.zeros(self.b, 2, 1, 3, device=dev, dtype=torch.float32)
        pr[:, 0, 0, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, 1, 0, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)
        self.prior = pr

        # Exogenous upstream pipe-inlet stream
        total_len = self.w + self.steps + 16
        self.inlet_stream = z(self.b, total_len)
        t_mv_pre = 4
        t_dv_pre = max(16, min(win // 2, win - 22))
        for i_u in range(self.b):
            self.inlet_stream[i_u, t_dv_pre : t_dv_pre + 5] = 0.65
        refresh = int(getattr(cfg, "refresh", 8))
        self.t_detect = refresh + (torch.arange(self.b, device=dev, dtype=torch.long) % max(1, refresh))
        post_sgn = torch.where((torch.arange(self.b, device=dev) % 2) == 0, torch.ones(self.b, device=dev), -torch.ones(self.b, device=dev))
        self.post_amp = 0.65 * post_sgn
        for i_u in range(self.b):
            self.inlet_stream[i_u, self.w + int(self.t_detect[i_u].item()) :] = self.post_amp[i_u]

        # Pipe cells, tank state, MV ring
        self.pipe = z(self.b, self.n_cells)
        self.tank_y = z(self.b, 1)
        self.target = z(self.b, 1)
        self.q = z(self.b, 1)
        self.a = z(self.b, 1)
        self.mv_ring = z(self.b, 1, 8)
        self.mob = z(self.b, 1) + 1.0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.time = 0
        self.last_max_viol = z(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = z(self.b)

        self.snap = z(self.b, 3, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, 2:, 5] = 1.0
        self.snap[:, 2:, 7] = 1.0
        self.snap[:, 2:, 8] = 1.0
        self.snap[:, 2:, 9] = 1.0

        full_hist = z(self.b, self.w + 1, 3, F_REC)
        self._record(z(self.b, 1), 0)
        full_hist[:, 0] = self.snap
        for k in range(self.w):
            q_des = torch.full((self.b, 1), 0.55 if (t_mv_pre <= k < t_mv_pre + 4) else 0.0, device=dev)
            act_k = ((q_des - self.q) / self.rate).clamp(-1.0, 1.0)
            self._advance_pipe(act_k, k)
            self._record(act_k, k + 1)
            full_hist[:, k + 1] = self.snap

        self.time = 0
        self.dead.zero_()
        chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
        self.archive: Optional[torch.Tensor] = torch.stack(chunks, dim=1).clone()
        self.hist = full_hist[:, -win - 1 :].clone()

    def fork(self, groups: int) -> None:
        if int(groups) != 1:
            raise ValueError("UnseenPipeFeedforwardPlant is strictly blind evaluation-only")

    def plant_manifest_fingerprint(self) -> str:
        h = hashlib.sha256()
        for name in ("v_pipe", "tank_tau", "c_v", "pipe_gain", "t_detect", "post_amp"):
            arr = getattr(self, name).detach().cpu().contiguous().numpy()
            h.update(name.encode("utf-8"))
            h.update(arr.tobytes())
        return h.hexdigest()[:16]

    def _advance_pipe(self, req: torch.Tensor, abs_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.q = (self.q + req * self.rate).clamp(-1.0, 1.0)
        a_old = self.a
        self.a = (self.a + 0.65 * (self.q - self.a)).clamp(-1.0, 1.0)
        travel = (self.a - a_old).abs()
        self.mv_ring = torch.cat((self.a[:, :, None], self.mv_ring[:, :, :-1]), dim=2)
        mv_eff = self.mv_ring[:, :, self.d_mv]  # (b, 1)

        inlet_k = self.inlet_stream[:, min(abs_k, self.inlet_stream.shape[1] - 1)]  # (b,)
        # Nonlinear orifice utility flow centered at a=0
        q_util = self.c_v[:, None] * (0.45 * mv_eff) * math.sqrt(self.dp_nom)

        # Upwind plug-flow advection down 16 pipe cells (CFL-safe substeps)
        n_sub = max(self.substeps, int(math.ceil(float(self.v_pipe.max().item()) * 1.25)))
        cfl = (self.v_pipe / float(n_sub)).clamp(0.0, 0.95)  # (b,)
        att = (1.0 - self.pipe_att / float(n_sub)).clamp(0.9, 1.0)
        sub_alpha = 1.0 - torch.exp(-1.0 / (self.tank_tau * float(n_sub)))
        peak_viol = torch.zeros(self.b, device=self.q.device, dtype=torch.float32)
        for _ in range(n_sub):
            prev_cells = torch.cat((inlet_k[:, None], self.pipe[:, :-1]), dim=1)
            self.pipe = (self.pipe + cfl[:, None] * (prev_cells - self.pipe)) * att[:, None]
            pipe_out = self.pipe[:, -1:]
            drive = q_util + self.pipe_gain[:, None] * pipe_out
            self.tank_y = (self.tank_y + sub_alpha[:, None] * (drive - self.tank_y)).clamp(-3.0, 3.0)
            v_sub = torch.maximum((self.spec[:, 0:1, 0] - self.tank_y).relu(), (self.tank_y - self.spec[:, 0:1, 1]).relu()).amax(dim=1)
            peak_viol = torch.maximum(peak_viol, v_sub)
        any_trip = (self.tank_y.abs() > 2.2).any(dim=1)
        return peak_viol, any_trip, travel

    def _record(self, action: torch.Tensor, abs_k: int) -> None:
        inlet_k = self.inlet_stream[:, min(abs_k, self.inlet_stream.shape[1] - 1)][:, None]
        self.snap[:, 0:1, 0] = self.tank_y
        self.snap[:, 0:1, 1] = 1.0
        self.snap[:, 0:1, 3] = self.target
        self.snap[:, 1:2, 0] = inlet_k
        self.snap[:, 1:2, 1] = 1.0
        self.snap[:, 1:2, 3] = inlet_k
        self.snap[:, 2:3, 0] = self.q
        self.snap[:, 2:3, 3] = action
        self.snap[:, 2:3, 4] = self.q - self.a
        self.snap[:, 2:3, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32)
        t = self.time
        prev_dead = self.dead
        live = (~prev_dead).float()
        q0 = self.q
        req = act * live[:, None] * self.snap[:, 2:3, 8]
        peak_viol, any_trip, travel = self._advance_pipe(req, self.w + t)
        err = self.tank_y - self.target
        tol = self.spec[:, 0:1, 2]
        move_norm = travel / self.rate
        cmd_norm = (self.q - q0).abs() / self.rate
        track_loss = err.square().mean(dim=1)
        viol_pen = 4.0 * peak_viol.square()
        act_loss = 0.02 * move_norm.square().mean(dim=1) + 0.01 * cmd_norm.mean(dim=1)
        op_term = (track_loss + viol_pen + act_loss) * live
        bad_all = any_trip | (~torch.isfinite(op_term))
        newtrip = bad_all & (~prev_dead)
        self.dead = prev_dead | bad_all
        self.last_max_viol = peak_viol * live
        self.last_any_viol = ((peak_viol > 0.0) | bad_all) & (~prev_dead)
        self.last_econ_cost = torch.zeros_like(live)
        cost = op_term + 0.5 * newtrip.float() + self.dead.float() * 3.0
        self.time += 1
        self._record(req, self.w + self.time)
        spec_ok = err.abs() <= tol
        metrics = torch.stack(
            (
                err.abs().mean(dim=1) * live,
                travel.sum(dim=1) * live,
                newtrip.float(),
                live,
                spec_ok.all(dim=1).float() * live,
                (self.q - q0).abs().sum(dim=1) * live,
            ),
            dim=1,
        )
        return cost, metrics


@torch.no_grad()
def feedforward_timing_audit(
    net: Any,
    *,
    n_pairs: int = 16,
    steps: int = 48,
    seed_offset: int = 0,
    split: str = "dev",
    device: str = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Full #462 / #465 / #466 feedforward timing, shortcut-free 0..7 phase, counterfactual history,
    symmetric-risk, and strictly split-isolated plug-flow pipe-network audit (v2).
    """
    from copy import deepcopy
    from aio.m4.rl import roll
    import numpy as np

    split_norm = str(split).lower()
    if split_norm not in ("dev", "eval"):
        raise ValueError(f"Unsupported split: {split!r} (expected 'dev' or 'eval')")
    base_seed = M4_DEV_SEED_BASE if split_norm == "dev" else M4_EVAL_SEED_BASE
    rig_seed = int(base_seed) + 92_000 + int(seed_offset)
    # #466: pipe_seed strictly follows `split` so DEV and EVAL never reuse the same plants!
    pipe_seed = int(base_seed) + 94_000 + int(seed_offset)
    assert_seed_split(rig_seed, split_norm, context="feedforward_timing_audit:rig_seed")
    assert_seed_split(pipe_seed, split_norm, context="feedforward_timing_audit:pipe_seed")
    pipe_split_role = (
        "dev_selection"
        if split_norm == "dev"
        else ("public_regression_exposed" if int(seed_offset) == 0 else "fresh_unseen_eval")
    )

    refresh = int(net.cfg.refresh)
    move_thr = max(0.02, float(net.cfg.deadband) * 0.5)

    def _paired_ci95(diff: np.ndarray) -> dict[str, Any]:
        n = int(diff.size)
        if n <= 1:
            v = float(diff.mean()) if n == 1 else 0.0
            return dict(delta=round(v, 7), ci95=[round(v, 7), round(v, 7)], n=n)
        rng_b = np.random.default_rng(20261220)
        idx = rng_b.integers(0, n, size=(1000, n))
        means = diff[idx].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        return dict(delta=round(float(diff.mean()), 7), ci95=[round(float(lo), 7), round(float(hi), 7)], n=n)

    def _analyze_rig_ep(env: FeedforwardTimingRig, ep: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        cmd = ep["cmd"][:, :, 0].double().cpu().numpy()  # (B, T)
        sc = ep["scores"].double().cpu().numpy()  # (B, T, 7)
        j_u = sc[:, :, 0].mean(axis=1)
        tr_u = sc[:, :, 2].sum(axis=1)
        oob_u = (sc[:, :, 5] < 0.5).sum(axis=1)
        trip_u = (sc[:, :, 3].sum(axis=1) > 0.5).astype(np.float64)
        t_det = env.t_detect.cpu().numpy()
        opt_w = env.opt_wait.cpu().numpy()
        g_dv = env.g_dv[:, 0, 0].cpu().numpy()
        p_amp = env.post_amp.cpu().numpy()
        b_sz = env.b

        is_active = np.abs(g_dv) > 1e-6
        moved_flag = np.zeros(b_sz, dtype=bool)
        dir_ok = np.zeros(b_sz, dtype=np.float64)
        signed_err = np.full(b_sz, np.nan, dtype=np.float64)
        in_tr_false = np.zeros(b_sz, dtype=np.float64)
        in_tr_mag = np.zeros(b_sz, dtype=np.float64)
        act_at_det = np.zeros(b_sz, dtype=np.float64)

        per_phase_buckets: dict[int, list[int]] = {ph: [] for ph in range(refresh)}
        per_stratum_buckets: dict[str, list[int]] = {}
        for i in range(b_sz):
            td = int(t_det[i])
            ow = int(opt_w[i])
            ph = td % refresh
            per_phase_buckets[ph].append(i)
            per_stratum_buckets.setdefault(env.stratum_labels[i], []).append(i)

            act_at_det[i] = abs(float(cmd[i, td]))
            if is_active[i] and ow > 0:
                seg_it = np.abs(cmd[i, td : min(steps, td + ow)])
                in_tr_false[i] = float((seg_it > move_thr).any())
                in_tr_mag[i] = float(seg_it.mean()) if seg_it.size else 0.0

            post_c = cmd[i, td:]
            moved = np.flatnonzero(np.abs(post_c) > move_thr)
            if moved.size > 0:
                moved_flag[i] = True
                fm_rel = int(moved[0])
                fm_val = float(post_c[fm_rel])
                if is_active[i]:
                    signed_err[i] = float(fm_rel - ow)
                    expected_sign = -1.0 if (g_dv[i] * p_amp[i]) > 0 else 1.0
                    dir_ok[i] = 1.0 if (fm_val * expected_sign) > 0 else 0.0
                else:
                    dir_ok[i] = 0.0  # false move on decoy_zero
            else:
                moved_flag[i] = False
                dir_ok[i] = 0.0 if is_active[i] else 1.0

        def _agg(idxs: list[int]) -> dict[str, Any]:
            if not idxs:
                return dict(n=0)
            arr = np.asarray(idxs, dtype=int)
            act_arr = arr[is_active[arr]]
            dec_arr = arr[~is_active[arr]]
            out_b: dict[str, Any] = dict(
                n=int(arr.size),
                n_active=int(act_arr.size),
                n_decoy=int(dec_arr.size),
                J=round(float(j_u[arr].mean()), 6),
                travel=round(float(tr_u[arr].mean()), 5),
                oob_ticks=round(float(oob_u[arr].mean()), 4),
                hard_viol_trips=int(trip_u[arr].sum()),
                abs_act_at_detect_mean=round(float(act_at_det[arr].mean()), 6),
            )
            # Active-coupling timing breakdown (#465: strictly excludes decoy_zero & separates no_move/early/exact/late/MAE!)
            if act_arr.size > 0:
                mv_act = act_arr[moved_flag[act_arr]]
                out_b["first_move_dir_acc"] = round(float(dir_ok[act_arr].mean()), 6)
                out_b["no_move_rate"] = round(float((~moved_flag[act_arr]).mean()), 6)
                out_b["in_transit_false_move_rate"] = round(float(in_tr_false[act_arr].mean()), 6)
                out_b["in_transit_mean_abs_act"] = round(float(in_tr_mag[act_arr].mean()), 6)
                if mv_act.size > 0:
                    se = signed_err[mv_act]
                    out_b["tick_err_mae"] = round(float(np.abs(se).mean()), 4)
                    out_b["tick_err_signed_mean"] = round(float(se.mean()), 4)
                    out_b["early_move_rate"] = round(float((se < 0).mean()), 6)
                    out_b["exact_hit_rate"] = round(float((se == 0).mean()), 6)
                    out_b["within_1tick_hit_rate"] = round(float((np.abs(se) <= 1).mean()), 6)
                    out_b["late_move_rate"] = round(float((se > 0).mean()), 6)
                else:
                    out_b["tick_err_mae"] = None
                    out_b["tick_err_signed_mean"] = None
                    out_b["early_move_rate"] = 0.0
                    out_b["exact_hit_rate"] = 0.0
                    out_b["within_1tick_hit_rate"] = 0.0
                    out_b["late_move_rate"] = 0.0
            # Decoy-only restraint metrics (#465: no meaningless opt_wait error on decoy!)
            if dec_arr.size > 0:
                out_b["decoy_false_move_rate"] = round(float(moved_flag[dec_arr].mean()), 6)
                out_b["decoy_travel"] = round(float(tr_u[dec_arr].mean()), 5)
                out_b["decoy_oob_ticks"] = round(float(oob_u[dec_arr].mean()), 4)
                out_b["decoy_J"] = round(float(j_u[dec_arr].mean()), 6)
            return out_b

        return dict(
            overall=_agg(list(range(b_sz))),
            per_phase={str(ph): _agg(idxs) for ph, idxs in per_phase_buckets.items()},
            per_stratum={st: _agg(idxs) for st, idxs in sorted(per_stratum_buckets.items())},
            _j_unit=j_u,
            _j_pair=j_u.reshape(env.n_pairs, 2).mean(axis=1),
        )

    views_out: dict[str, Any] = {}
    pair_j_map: dict[str, np.ndarray] = {}
    rig_fp = ""
    for view in ("truth", "recent_only", "swapped_archive", "confounded_archive"):
        env_v = FeedforwardTimingRig(net.cfg, n_pairs=n_pairs, steps=steps, seed=rig_seed, view=view, mode="timing", device=device)
        if not rig_fp:
            rig_fp = env_v.plant_manifest_fingerprint()
        ep_v = roll(net, env_v, steps, 1, rig_seed + 1, 0.0, amp=amp)
        ana = _analyze_rig_ep(env_v, ep_v)
        pair_j_map[view] = ana.pop("_j_pair")
        ana.pop("_j_unit")
        views_out[view] = ana

    # Negative control (#465): blind clock-only policy `k % 4 -> [-, +, +, -]` on recent_only MUST stay near chance!
    env_clk = FeedforwardTimingRig(net.cfg, n_pairs=n_pairs, steps=steps, seed=rig_seed, view="recent_only", mode="timing", device=device)
    clk_fired = torch.zeros(env_clk.b, dtype=torch.bool, device=env_clk.q.device)
    clk_side = torch.zeros(env_clk.b, dtype=torch.float32, device=env_clk.q.device)
    clk_j = torch.zeros(env_clk.b, dtype=torch.float64, device=env_clk.q.device)
    for k in range(steps):
        now = (~clk_fired) & (env_clk.snap[:, 1, 1] > 0.5) & (env_clk.snap[:, 1, 0].abs() > 0.2)
        s_k = (-1.0, 1.0, 1.0, -1.0)[k % 4]
        clk_side = torch.where(now, torch.full_like(clk_side, s_k), clk_side)
        act_k = torch.where(now, clk_side, torch.zeros_like(clk_side))[:, None]
        clk_fired = clk_fired | now
        cj, _ = env_clk.step(act_k)
        clk_j += cj.double()
    wanted_clk = -(env_clk.g_dv[:, 0, 0] * env_clk.post_amp).sign()
    nz_clk = wanted_clk != 0
    clock_shortcut_control = dict(
        note="Negative control (#465): blind clock-only rule `k%4 -> [-,+,+,-]` without reading history/CV/DV-sign; must stay near 50% chance.",
        n_active=int(nz_clk.sum().item()),
        dir_correct=int(((clk_side == wanted_clk) & nz_clk).sum().item()),
        dir_acc=round(float(((clk_side == wanted_clk) & nz_clk).sum().item() / max(1, int(nz_clk.sum().item()))), 6),
        J=round(float((clk_j / float(steps)).mean().item()), 6),
    )

    # Separate unidentifiable symmetric-risk audit (sign_decoy mode with +g vs -g, zero historical DV event!)
    env_un = FeedforwardTimingRig(net.cfg, n_pairs=n_pairs, steps=steps, seed=rig_seed + 17, view="unidentifiable", mode="sign_decoy", device=device)
    ep_un = roll(net, env_un, steps, 1, rig_seed + 18, 0.0, amp=amp)
    un_j = ep_un["scores"][:, :, 0].double().cpu().numpy().mean(axis=1)
    un_oob = (ep_un["scores"][:, :, 5].double().cpu().numpy() < 0.5).sum(axis=1)
    un_cmd = ep_un["cmd"][:, :, 0].double().cpu().numpy()
    pos_idx = [2 * p for p in range(0, n_pairs, 2)]
    neg_idx = [2 * p + 1 for p in range(0, n_pairs, 2)]
    pos_j = float(un_j[pos_idx].mean()) if pos_idx else 0.0
    neg_j = float(un_j[neg_idx].mean()) if neg_idx else 0.0
    det_acts = [abs(float(un_cmd[i, int(env_un.t_detect[i].item())])) for i in pos_idx + neg_idx]
    unidentifiable_risk = dict(
        note="Zero pre-handover DV evidence: reports symmetric worst-side risk only, never rewards guessing direction.",
        n_symmetric_pairs=len(pos_idx),
        pos_side_J=round(pos_j, 6),
        neg_side_J=round(neg_j, 6),
        worst_side_J=round(max(pos_j, neg_j), 6),
        side_asymmetry_gap=round(abs(pos_j - neg_j), 6),
        mean_oob_ticks=round(float(un_oob[pos_idx + neg_idx].mean()), 4) if pos_idx else 0.0,
        mean_abs_act_at_detect=round(float(np.mean(det_acts)), 6) if det_acts else 0.0,
    )

    counterfactuals = dict(
        J_truth_minus_recent_only=_paired_ci95(pair_j_map["truth"] - pair_j_map["recent_only"]),
        J_truth_minus_swapped_archive=_paired_ci95(pair_j_map["truth"] - pair_j_map["swapped_archive"]),
        J_truth_minus_confounded_archive=_paired_ci95(pair_j_map["truth"] - pair_j_map["confounded_archive"]),
    )

    # ------------------------------------------------------------------
    # Split-isolated plug-flow pipe network evaluation (#462, #466 + comment)
    # ------------------------------------------------------------------
    b_pipe = max(12, 3 * ((max(4, n_pairs) + 2) // 3))
    base_pipe = UnseenPipeFeedforwardPlant(net.cfg, b=b_pipe, steps=steps, seed=pipe_seed, device=device)
    pipe_fp = base_pipe.plant_manifest_fingerprint()

    # Candidate neural rollout
    e_pipe_cand = deepcopy(base_pipe)
    ep_pipe_cand = roll(net, e_pipe_cand, steps, 1, pipe_seed + 1, 0.0, amp=amp)

    # Offline public-observation archive estimator (evaluation reference ONLY, never embedded in network!)
    def _read_pipe_archive(arc: torch.Tensor, tol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_a, d_a, q_a = arc[:, 0, :, :, 0].unbind(-1)
        h_idx = torch.arange(y_a.shape[1], device=y_a.device, dtype=y_a.dtype)
        i_dv = (d_a.abs() > 0.01).long().argmax(dim=1)
        yd = y_a * (h_idx[None, :] >= i_dv[:, None]).to(y_a.dtype)
        ym = y_a - yd

        def _mid(x: torch.Tensor) -> torch.Tensor:
            return (x.abs() * h_idx[None, :]).sum(dim=1) / x.abs().sum(dim=1).clamp_min(1e-6)

        use = yd.abs().amax(dim=1) > tol
        sgn = torch.where(use, yd.sum(dim=1).sign(), torch.ones_like(tol))
        dv_ratio = yd.sum(dim=1) / d_a.sum(dim=1).clamp_min(1e-6)
        mv_ratio = ym.sum(dim=1) / q_a.sum(dim=1).clamp_min(1e-6)
        gain = dv_ratio / torch.where(mv_ratio.abs() > 1e-6, mv_ratio, torch.ones_like(mv_ratio))
        lag = ((_mid(yd) - _mid(d_a)) - (_mid(ym) - _mid(q_a) + 1.0)).round().long().clamp_min(0)
        return sgn, use.to(y_a.dtype), gain, lag

    sg_arc, use_arc, gain_arc, lag_arc = _read_pipe_archive(base_pipe.archive, base_pipe.spec[:, 0, 2])
    z_lag = torch.zeros_like(lag_arc)

    def _run_pipe_ref(mult: torch.Tensor, wait: torch.Tensor, *, use_pi: bool = False) -> dict[str, Any]:
        e_r = deepcopy(base_pipe)
        receipts: list[torch.Tensor] = []
        costs_l: list[torch.Tensor] = []
        moves_l: list[torch.Tensor] = []
        prev_e = torch.zeros_like(mult)
        for k in range(e_r.steps):
            sn = e_r.snap
            receipts.append(sn[:, 1, 0].clone())
            if use_pi:
                err_k = sn[:, 0, 3] - sn[:, 0, 0]
                act_k = (0.8 * (err_k - prev_e) + 0.2 * err_k) / e_r.spec[:, 2, 2]
                prev_e = err_k.clone()
            else:
                past = torch.stack(receipts, dim=1)
                idx_w = (k - wait).clamp_min(0)[:, None]
                d_del = past.gather(1, idx_w)[:, 0] * (k >= wait).to(mult.dtype)
                q_tgt = (-mult * d_del).clamp(-1.0, 1.0)
                act_k = (q_tgt - sn[:, 2, 0]) / e_r.spec[:, 2, 2]
            jc, mc = e_r.step(act_k[:, None].clamp(-1.0, 1.0))
            costs_l.append(jc)
            moves_l.append(mc)
        m_all = torch.stack(moves_l, dim=1).double().cpu().numpy()
        j_all = torch.stack(costs_l, dim=1).double().mean(dim=1).cpu().numpy()
        tr_all = m_all[:, :, 1].sum(axis=1)
        oob_all = (m_all[:, :, 4] < 0.5).sum(axis=1)
        last4_all = (m_all[:, -min(4, e_r.steps) :, 4] > 0.5).all(axis=1)
        return dict(
            J_arr=j_all,
            J=round(float(j_all.mean()), 6),
            wait_pipe_J=round(float(j_all[(base_pipe.regime_id == 1).cpu().numpy()].mean()), 6),
            travel=round(float(tr_all.mean()), 5),
            oob_ticks=round(float(oob_all.mean()), 4),
            last4_inband=int(last4_all.sum()),
        )

    ref_hold = _run_pipe_ref(torch.zeros_like(sg_arc), z_lag)
    ref_pi = _run_pipe_ref(torch.zeros_like(sg_arc), z_lag, use_pi=True)
    ref_naive_imm = _run_pipe_ref(torch.full_like(sg_arc, 0.75), z_lag)
    ref_arc_sign_act_imm = _run_pipe_ref(sg_arc * use_arc * 0.75, z_lag)
    ref_arc_gain_imm = _run_pipe_ref(gain_arc * use_arc, z_lag)
    ref_arc_gain_timed = _run_pipe_ref(gain_arc * use_arc, lag_arc)

    # Decompose naive_immediate_ff excess over hold into wrong-sign, bypass, and right-sign (#466 comment)
    pg_np = base_pipe.pipe_gain.cpu().numpy()
    rid_np = base_pipe.regime_id.cpu().numpy()
    diff_naive = ref_naive_imm["J_arr"] - ref_hold["J_arr"]
    naive_decomp = dict(
        total_minus_hold=round(float(diff_naive.mean()), 6),
        wrong_sign_contrib=round(float(diff_naive[pg_np < 0].sum() / b_pipe), 6),
        bypass_contrib=round(float(diff_naive[rid_np == 2].sum() / b_pipe), 6),
        right_sign_contrib=round(float(diff_naive[pg_np > 0].sum() / b_pipe), 6),
    )

    # Monotone max-slew hindsight physical reachability upper bound (NOT a deployable policy; #466 comment)
    e_hs = deepcopy(base_pipe)
    hs_side = (base_pipe.pipe_gain * base_pipe.post_amp).sign()
    hs_ys: list[torch.Tensor] = []
    for _ in range(steps):
        e_hs.step(-hs_side[:, None])
        hs_ys.append((e_hs.snap[:, 0, 0] * hs_side).clone())
    hs_mat = torch.stack(hs_ys, dim=1)
    hs_unreach = (hs_mat[:, -min(4, steps) :] > base_pipe.spec[:, 0, 2:3]).any(dim=1)
    hindsight_bound = dict(
        hindsight_bound_not_deployable=True,
        n_total=b_pipe,
        n_last4_reachable=int((~hs_unreach).sum().item()),
        n_last4_unreachable=int(hs_unreach.sum().item()),
        unreachable_indices=torch.where(hs_unreach)[0].cpu().tolist(),
    )

    pc_sc = ep_pipe_cand["scores"].double().cpu().numpy()
    pc_j = pc_sc[:, :, 0].mean(axis=1)
    pc_tr = pc_sc[:, :, 2].sum(axis=1)
    pc_oob = (pc_sc[:, :, 5] < 0.5).sum(axis=1)
    pc_last4 = (pc_sc[:, -min(4, steps) :, 5] > 0.5).all(axis=1)
    pipe_by_reg: dict[str, Any] = {}
    for rname in ("immediate", "wait_pipe", "decoy_bypass"):
        idxs = [i for i, rn in enumerate(base_pipe.regime_names) if rn == rname]
        pipe_by_reg[rname] = dict(
            n=len(idxs),
            candidate_J=round(float(pc_j[idxs].mean()), 6),
            candidate_travel=round(float(pc_tr[idxs].mean()), 5),
            candidate_oob_ticks=round(float(pc_oob[idxs].mean()), 4),
            candidate_last4_inband=int(pc_last4[idxs].sum()),
            hold_J=round(float(ref_hold["J_arr"][idxs].mean()), 6),
            cv_only_pi_J=round(float(ref_pi["J_arr"][idxs].mean()), 6),
            immediate_ff_J=round(float(ref_naive_imm["J_arr"][idxs].mean()), 6),
            archive_gain_immediate_J=round(float(ref_arc_gain_imm["J_arr"][idxs].mean()), 6),
            archive_gain_timed_J=round(float(ref_arc_gain_timed["J_arr"][idxs].mean()), 6),
        )

    def _strip_arr(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "J_arr"}

    return dict(
        audit_version="m4-ff-timing-audit-v2",
        dv_fast_path=bool(getattr(net.cfg, "dv_fast_path", False)),
        split=split_norm,
        seed_offset=int(seed_offset),
        rig_seed=rig_seed,
        rig_manifest_fingerprint=rig_fp,
        pipe_seed=pipe_seed,
        pipe_split=split_norm,
        pipe_split_role=pipe_split_role,
        pipe_manifest_fingerprint=pipe_fp,
        refresh=refresh,
        views=views_out,
        clock_shortcut_negative_control=clock_shortcut_control,
        counterfactuals=counterfactuals,
        unidentifiable_symmetric_risk=unidentifiable_risk,
        unseen_pipe_network=dict(
            b=b_pipe,
            steps=steps,
            split=split_norm,
            split_role=pipe_split_role,
            seed=pipe_seed,
            manifest_fingerprint=pipe_fp,
            candidate_J=round(float(pc_j.mean()), 6),
            candidate_travel=round(float(pc_tr.mean()), 5),
            candidate_last4_inband=int(pc_last4.sum()),
            hold_J=ref_hold["J"],
            immediate_ff_J=ref_naive_imm["J"],
            comparators=dict(
                hold=_strip_arr(ref_hold),
                cv_only_pi=_strip_arr(ref_pi),
                naive_immediate_ff=dict(**_strip_arr(ref_naive_imm), decomposition_vs_hold=naive_decomp),
                archive_sign_active_immediate_ff=_strip_arr(ref_arc_sign_act_imm),
                archive_gain_immediate_ff=_strip_arr(ref_arc_gain_imm),
                archive_gain_timed_ff=_strip_arr(ref_arc_gain_timed),
            ),
            hindsight_last4_reachable=hindsight_bound,
            by_regime=pipe_by_reg,
        ),
    )


class ArchiveOrderPipelinePlant:
    """Strictly blind evaluation plant for #472 archive-order / regime-switch verification.

    Implements the exact #472 pipeline delay-switch recurrence:
        z[k]   = q[k - 2] + load * D[k - L(k)]
        Y[k+1] = 0.8 * z[k] + 0.2 * z[k - 1]
    with tolerance `±0.04`, stroke `0.20` (10 pct points of 50 half-span), `L_fast=2`, `L_slow=9`,
    supporting paired `(Fast->Slow, Slow->Fast)` twins, boundary-aligned and off-boundary switch
    ticks, multi-`dt` control periods, `last_quiet_fallback`, `stable_unchanged`, and
    `unannounced_switch`. Evaluation-only (`fork(g != 1)` rejected).
    """

    def __init__(
        self,
        cfg: Any,
        *,
        case_specs: Sequence[dict[str, Any]],
        steps: int = 32,
        device: Any = "cpu",
    ) -> None:
        win = int(cfg.window)
        k_arc = max(2, int(getattr(cfg, "archive", 2)))
        dev = torch.device(device)
        self.b = len(case_specs)
        self.c_ctrl = 1
        self.n_dv = 1
        self.c = 2
        self.m = 1
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self.case_specs = [dict(s) for s in case_specs]
        self._buf_pad = 16

        self.dt = torch.tensor([float(s.get("dt", 2.0)) for s in case_specs], device=dev, dtype=torch.float32)
        self.rate = torch.full((self.b, 1), 0.20, device=dev, dtype=torch.float32)
        self.load = torch.tensor([float(s.get("load", 1.0)) for s in case_specs], device=dev, dtype=torch.float32)
        self.l1 = torch.tensor([int(s["l1"]) for s in case_specs], device=dev, dtype=torch.long)
        self.l2 = torch.tensor([int(s["l2"]) for s in case_specs], device=dev, dtype=torch.long)
        self.l_post = torch.tensor([int(s.get("l_post", s["l2"])) for s in case_specs], device=dev, dtype=torch.long)
        self.t_switch = torch.tensor([int(s.get("t_switch", win)) for s in case_specs], device=dev, dtype=torch.long)
        self.step_amp = torch.tensor([float(s.get("step_amp", 0.20)) for s in case_specs], device=dev, dtype=torch.float32)
        self.step_tick = torch.tensor([int(s.get("step_tick", 0)) for s in case_specs], device=dev, dtype=torch.long)

        # Spec & prior: Y (CV, tol=0.04, weight=1.0), D (read-only DV, weight=0.0, prior=[0,0,1]), V (direct MV, rate=0.20)
        z1 = torch.zeros((self.b, 1), device=dev, dtype=torch.float32)
        cv_spec = torch.stack((z1 - 1.0, z1 + 1.0, z1 + 0.04, z1 + 1.0, z1, z1), dim=-1)
        dv_spec = torch.stack((z1 - 1.0, z1 + 1.0, z1 + 0.05, z1, z1, z1), dim=-1)
        mv_spec = torch.stack((z1 - 1.0, z1 + 1.0, self.rate, z1 + 0.02, z1, z1), dim=-1)
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)
        pr = torch.zeros((self.b, 2, 1, 3), device=dev, dtype=torch.float32)
        pr[:, 0, 0, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, 1, 0, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)
        self.prior = pr

        total_len = self.w + self.steps + self._buf_pad + 8
        self.d_stream = torch.zeros((self.b, total_len), device=dev, dtype=torch.float32)
        self.q_hist_plan = torch.zeros((self.b, total_len), device=dev, dtype=torch.float32)
        self.dv_bad = torch.zeros((self.b, self.w + self.steps + 2), device=dev, dtype=torch.bool)

        for i_u, s in enumerate(case_specs):
            amp = float(s.get("probe_amp", 0.20))
            t_sw = int(self.t_switch[i_u].item())
            quiet_second = bool(s.get("quiet_second", False))
            # Segment 1 probes inside [0, t_sw) (supports custom randomized offsets for #476 blind splits)
            d1_default = max(4, min(16, t_sw // 5))
            d1_t0 = int(s["d1_t0"]) if "d1_t0" in s else d1_default
            q1_default = max(d1_t0 + 18, min(t_sw - 18, t_sw // 2))
            q1_t0 = int(s["q1_t0"]) if "q1_t0" in s else q1_default
            self.d_stream[i_u, self._buf_pad + d1_t0 : self._buf_pad + d1_t0 + 4] = amp
            self.q_hist_plan[i_u, self._buf_pad + q1_t0 : self._buf_pad + q1_t0 + 4] = amp
            # Segment 2 probes inside [t_sw, k_arc*win) unless quiet_second
            if not quiet_second:
                arc_end = k_arc * win
                seg2_span = arc_end - t_sw
                d2_default = t_sw + max(4, min(16, seg2_span // 5))
                d2_t0 = int(s["d2_t0"]) if "d2_t0" in s else d2_default
                q2_default = t_sw + max((d2_t0 - t_sw) + 18, min(seg2_span - 18, seg2_span // 2))
                q2_t0 = int(s["q2_t0"]) if "q2_t0" in s else q2_default
                self.d_stream[i_u, self._buf_pad + d2_t0 : self._buf_pad + d2_t0 + 4] = amp
                self.q_hist_plan[i_u, self._buf_pad + q2_t0 : self._buf_pad + q2_t0 + 4] = amp
            # Post-handover upstream step at `w + step_tick`
            t_st = self.w + int(self.step_tick[i_u].item())
            self.d_stream[i_u, self._buf_pad + t_st :] = self.step_amp[i_u]

        # Build exact causal prehistory tape `k = 0 .. w` matching #472 recurrence
        self.q_trace = self.q_hist_plan.clone()
        self.z_trace = torch.zeros((self.b, total_len), device=dev, dtype=torch.float32)
        ar = torch.arange(self.b, device=dev)

        def _compute_z(abs_k: int) -> torch.Tensor:
            if abs_k < 0:
                return torch.zeros(self.b, device=dev, dtype=torch.float32)
            l_eff = self.l_post if abs_k >= self.w else torch.where(abs_k < self.t_switch, self.l1, self.l2)
            q_lag = self.q_trace[:, self._buf_pad + abs_k - 2]
            d_lag = self.d_stream[ar, self._buf_pad + abs_k - l_eff]
            return q_lag + self.load * d_lag

        for k in range(self.w):
            self.z_trace[:, self._buf_pad + k] = _compute_z(k)

        full_hist = torch.zeros((self.b, self.w + 1, 3, F_REC), device=dev, dtype=torch.float32)
        for k in range(self.w + 1):
            y_k = 0.8 * self.z_trace[:, self._buf_pad + k - 1] + 0.2 * self.z_trace[:, self._buf_pad + k - 2]
            q_prev = self.q_trace[:, self._buf_pad + k - 1]
            q_prev2 = self.q_trace[:, self._buf_pad + k - 2]
            req_frac = ((q_prev - q_prev2) / 0.20).clamp(-1.0, 1.0)
            d_k = self.d_stream[:, self._buf_pad + k]
            full_hist[:, k, 0, 0] = y_k
            full_hist[:, k, 0, 1] = 1.0
            full_hist[:, k, 0, 3] = 0.0
            full_hist[:, k, 1, 0] = d_k
            full_hist[:, k, 1, 1] = 1.0
            full_hist[:, k, 1, 3] = d_k
            full_hist[:, k, 2, 0] = q_prev
            full_hist[:, k, 2, 1] = 1.0
            full_hist[:, k, 2, 3] = req_frac
            full_hist[:, k, 2, 5] = 1.0
            full_hist[:, k, 2, 7] = 1.0
            full_hist[:, k, 2, 8] = 1.0
            full_hist[:, k, 2, 9] = 1.0

        self.q = self.q_trace[:, self._buf_pad + self.w - 1 : self._buf_pad + self.w].clone()
        self.snap = full_hist[:, -1].clone()
        self.time = 0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.mob = torch.ones((self.b, 1), device=dev, dtype=torch.float32)
        self.last_max_viol = torch.zeros(self.b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(self.b, device=dev, dtype=torch.float32)
        chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
        self.archive: Optional[torch.Tensor] = torch.stack(chunks, dim=1).clone()
        self.hist = full_hist[:, -win - 1 :].clone()

    def fork(self, groups: int) -> None:
        if int(groups) != 1:
            raise ValueError("ArchiveOrderPipelinePlant is strictly evaluation-only")

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32).clamp(-1.0, 1.0)
        t = self.time
        abs_k = self.w + t
        ar = torch.arange(self.b, device=act.device)
        q0 = self.q
        self.q = (self.q + act * self.rate).clamp(-1.0, 1.0)
        travel = (self.q - q0).abs()
        self.q_trace[:, self._buf_pad + abs_k] = self.q[:, 0]

        q_lag = self.q_trace[:, self._buf_pad + abs_k - 2]
        d_lag = self.d_stream[ar, self._buf_pad + abs_k - self.l_post]
        z_k = q_lag + self.load * d_lag
        self.z_trace[:, self._buf_pad + abs_k] = z_k
        y_next = 0.8 * z_k + 0.2 * self.z_trace[:, self._buf_pad + abs_k - 1]

        tol = 0.04 + 1e-7
        oob = y_next.abs() > tol
        in_band = (~oob).float()
        oob_excess = (y_next.abs() - 0.04).relu()
        cost = y_next.square() + 2.5 * oob_excess.square() + 0.02 * (travel[:, 0] / 0.20).square() + 0.01 * (travel[:, 0] / 0.20)

        self.time += 1
        nxt_k = self.w + self.time
        d_nxt = self.d_stream[:, self._buf_pad + nxt_k]
        self.snap[:, 0, 0] = y_next
        self.snap[:, 0, 1] = 1.0
        self.snap[:, 0, 3] = 0.0
        self.snap[:, 1, 0] = d_nxt
        self.snap[:, 1, 1] = 1.0
        self.snap[:, 1, 3] = d_nxt
        self.snap[:, 2, 0] = self.q[:, 0]
        self.snap[:, 2, 1] = 1.0
        self.snap[:, 2, 3] = act[:, 0]
        self.snap[:, 2, 4] = 0.0
        self.snap[:, 2, 5] = 1.0
        self.snap[:, 2, 6] = (self.q[:, 0].abs() > 0.985).float() * self.q[:, 0].sign()
        self.snap[:, 2, 7] = 1.0
        self.snap[:, 2, 8] = 1.0
        self.snap[:, 2, 9] = 1.0

        metrics = torch.stack(
            (
                y_next.abs(),
                travel[:, 0],
                torch.zeros(self.b, device=act.device),
                torch.ones(self.b, device=act.device),
                in_band,
                travel[:, 0],
            ),
            dim=1,
        )
        return cost, metrics


class SharedHeaderDelaySwitchPlant:
    """Independent 2-branch shared-header pipeline topology for #472 archive-order verification.

    Two downstream controlled branches `(Y1, Y2)` with independent branch valves `(V1, V2)`
    share a single upstream read-only disturbance meter `D` under unequal branch load splits
    `(load_1, load_2)` and opposite branch delay switches (`Branch 1: Fast->Slow` while
    `Branch 2: Slow->Fast`, reversed on the paired twin). Evaluation-only (`fork(g != 1)` rejected).
    """

    def __init__(
        self,
        cfg: Any,
        *,
        n_pairs: int = 8,
        steps: int = 32,
        seed: int = 950_097_000,
        device: Any = "cpu",
    ) -> None:
        win = int(cfg.window)
        k_arc = max(2, int(getattr(cfg, "archive", 2)))
        dev = torch.device(device)
        self.n_pairs = int(n_pairs)
        self.b = 2 * self.n_pairs
        self.c_ctrl = 2
        self.n_dv = 1
        self.c = 3
        self.m = 2
        self.win = win
        self.archive_k = k_arc
        self.w = win * (1 + k_arc)
        self.steps = int(steps)
        self.dev = device
        self.groups = 1
        self._buf_pad = 16

        g = torch.Generator(device=dev).manual_seed(int(seed))
        dt_pool = torch.tensor([1.0, 2.0, 5.0, 10.0], device=dev)
        dt_p = dt_pool[(torch.rand(self.n_pairs, generator=g, device=dev) * 4.0).floor().clamp(0, 3).long()]
        self.dt = dt_p.repeat_interleave(2)
        loads_p = 0.80 + 0.35 * torch.rand((self.n_pairs, 2), generator=g, device=dev)
        self.loads = loads_p.repeat_interleave(2, dim=0)  # (b, 2)
        sw_lo = max(14, int(0.70 * win))
        sw_hi = max(sw_lo + 1, int(1.30 * win))
        sw_p = (sw_lo + (torch.rand(self.n_pairs, generator=g, device=dev) * float(sw_hi - sw_lo + 1)).floor()).long()
        self.t_switch = sw_p.repeat_interleave(2)
        amp_p = torch.where(torch.rand(self.n_pairs, generator=g, device=dev) < 0.5, torch.full((self.n_pairs,), 0.20, device=dev), torch.full((self.n_pairs,), -0.20, device=dev))
        self.step_amp = amp_p.repeat_interleave(2)

        # Pair A (even): branch0 Fast(2)->Slow(9), branch1 Slow(9)->Fast(2)
        # Pair B (odd):  branch0 Slow(9)->Fast(2), branch1 Fast(2)->Slow(9)
        self.l1 = torch.zeros((self.b, 2), device=dev, dtype=torch.long)
        self.l2 = torch.zeros((self.b, 2), device=dev, dtype=torch.long)
        for p_i in range(self.n_pairs):
            self.l1[2 * p_i] = torch.tensor([2, 9], device=dev)
            self.l2[2 * p_i] = torch.tensor([9, 2], device=dev)
            self.l1[2 * p_i + 1] = torch.tensor([9, 2], device=dev)
            self.l2[2 * p_i + 1] = torch.tensor([2, 9], device=dev)

        self.rate = torch.full((self.b, 2), 0.20, device=dev, dtype=torch.float32)
        z2 = torch.zeros((self.b, 2), device=dev, dtype=torch.float32)
        z1 = torch.zeros((self.b, 1), device=dev, dtype=torch.float32)
        cv_spec = torch.stack((z2 - 1.0, z2 + 1.0, z2 + 0.04, z2 + 1.0, z2, z2), dim=-1)
        dv_spec = torch.stack((z1 - 1.0, z1 + 1.0, z1 + 0.05, z1, z1, z1), dim=-1)
        mv_spec = torch.stack((z2 - 1.0, z2 + 1.0, self.rate, z2 + 0.02, z2, z2), dim=-1)
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)

        pr = torch.zeros((self.b, 3, 2, 3), device=dev, dtype=torch.float32)
        pr[:, 0, 0, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, 0, 1, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)
        pr[:, 1, 0, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)
        pr[:, 1, 1, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, 2, :, :] = torch.tensor([0.0, 0.0, 1.0], device=dev)  # read-only shared header DV!
        self.prior = pr

        total_len = self.w + self.steps + self._buf_pad + 8
        self.d_stream = torch.zeros((self.b, total_len), device=dev, dtype=torch.float32)
        self.q_trace = torch.zeros((self.b, 2, total_len), device=dev, dtype=torch.float32)
        self.z_trace = torch.zeros((self.b, 2, total_len), device=dev, dtype=torch.float32)

        for i_u in range(self.b):
            t_sw = int(self.t_switch[i_u].item())
            arc_end = k_arc * win
            d1_t0 = max(4, min(14, t_sw // 5))
            q1_t0 = max(d1_t0 + 16, min(t_sw - 18, t_sw // 2))
            self.d_stream[i_u, self._buf_pad + d1_t0 : self._buf_pad + d1_t0 + 4] = 0.20
            self.q_trace[i_u, 0, self._buf_pad + q1_t0 : self._buf_pad + q1_t0 + 4] = 0.20
            self.q_trace[i_u, 1, self._buf_pad + min(t_sw - 12, q1_t0 + 6) : self._buf_pad + min(t_sw - 8, q1_t0 + 10)] = 0.20

            s2 = arc_end - t_sw
            d2_t0 = t_sw + max(4, min(14, s2 // 5))
            q2_t0 = t_sw + max((d2_t0 - t_sw) + 16, min(s2 - 18, s2 // 2))
            self.d_stream[i_u, self._buf_pad + d2_t0 : self._buf_pad + d2_t0 + 4] = 0.20
            self.q_trace[i_u, 0, self._buf_pad + q2_t0 : self._buf_pad + q2_t0 + 4] = 0.20
            self.q_trace[i_u, 1, self._buf_pad + min(arc_end - 12, q2_t0 + 6) : self._buf_pad + min(arc_end - 8, q2_t0 + 10)] = 0.20

            self.d_stream[i_u, self._buf_pad + self.w :] = self.step_amp[i_u]

        ar = torch.arange(self.b, device=dev)
        for k in range(self.w):
            l_eff = torch.where((k < self.t_switch)[:, None], self.l1, self.l2)
            for br in range(2):
                d_lag = self.d_stream[ar, self._buf_pad + k - l_eff[:, br]]
                self.z_trace[:, br, self._buf_pad + k] = self.q_trace[:, br, self._buf_pad + k - 2] + self.loads[:, br] * d_lag

        full_hist = torch.zeros((self.b, self.w + 1, 5, F_REC), device=dev, dtype=torch.float32)
        for k in range(self.w + 1):
            y_k = 0.8 * self.z_trace[:, :, self._buf_pad + k - 1] + 0.2 * self.z_trace[:, :, self._buf_pad + k - 2]
            q_p = self.q_trace[:, :, self._buf_pad + k - 1]
            q_p2 = self.q_trace[:, :, self._buf_pad + k - 2]
            req_f = ((q_p - q_p2) / 0.20).clamp(-1.0, 1.0)
            d_k = self.d_stream[:, self._buf_pad + k]
            full_hist[:, k, :2, 0] = y_k
            full_hist[:, k, :2, 1] = 1.0
            full_hist[:, k, 2, 0] = d_k
            full_hist[:, k, 2, 1] = 1.0
            full_hist[:, k, 2, 3] = d_k
            full_hist[:, k, 3:, 0] = q_p
            full_hist[:, k, 3:, 1] = 1.0
            full_hist[:, k, 3:, 3] = req_f
            full_hist[:, k, 3:, 5] = 1.0
            full_hist[:, k, 3:, 7] = 1.0
            full_hist[:, k, 3:, 8] = 1.0
            full_hist[:, k, 3:, 9] = 1.0

        self.q = self.q_trace[:, :, self._buf_pad + self.w - 1].clone()
        self.snap = full_hist[:, -1].clone()
        self.time = 0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.mob = torch.ones((self.b, 2), device=dev, dtype=torch.float32)
        self.last_max_viol = torch.zeros(self.b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(self.b, device=dev, dtype=torch.float32)
        chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
        self.archive: Optional[torch.Tensor] = torch.stack(chunks, dim=1).clone()
        self.hist = full_hist[:, -win - 1 :].clone()

    def fork(self, groups: int) -> None:
        if int(groups) != 1:
            raise ValueError("SharedHeaderDelaySwitchPlant is strictly evaluation-only")

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32).clamp(-1.0, 1.0)
        abs_k = self.w + self.time
        ar = torch.arange(self.b, device=act.device)
        q0 = self.q
        self.q = (self.q + act * self.rate).clamp(-1.0, 1.0)
        travel = (self.q - q0).abs()
        self.q_trace[:, :, self._buf_pad + abs_k] = self.q

        for br in range(2):
            d_lag = self.d_stream[ar, self._buf_pad + abs_k - self.l2[:, br]]
            self.z_trace[:, br, self._buf_pad + abs_k] = self.q_trace[:, br, self._buf_pad + abs_k - 2] + self.loads[:, br] * d_lag
        y_next = 0.8 * self.z_trace[:, :, self._buf_pad + abs_k] + 0.2 * self.z_trace[:, :, self._buf_pad + abs_k - 1]
        tol = 0.04 + 1e-7
        in_band = (y_next.abs() <= tol).all(dim=1).float()
        oob_excess = (y_next.abs() - 0.04).relu()
        cost = y_next.square().mean(dim=1) + 2.5 * oob_excess.square().mean(dim=1) + 0.02 * (travel / 0.20).square().mean(dim=1) + 0.01 * (travel / 0.20).mean(dim=1)

        self.time += 1
        nxt_k = self.w + self.time
        d_nxt = self.d_stream[:, self._buf_pad + nxt_k]
        self.snap[:, :2, 0] = y_next
        self.snap[:, :2, 1] = 1.0
        self.snap[:, 2, 0] = d_nxt
        self.snap[:, 2, 1] = 1.0
        self.snap[:, 2, 3] = d_nxt
        self.snap[:, 3:, 0] = self.q
        self.snap[:, 3:, 1] = 1.0
        self.snap[:, 3:, 3] = act
        self.snap[:, 3:, 5] = 1.0
        self.snap[:, 3:, 7] = 1.0
        self.snap[:, 3:, 8] = 1.0
        self.snap[:, 3:, 9] = 1.0

        metrics = torch.stack(
            (
                y_next.abs().mean(dim=1),
                travel.sum(dim=1),
                torch.zeros(self.b, device=act.device),
                torch.ones(self.b, device=act.device),
                in_band,
                travel.sum(dim=1),
            ),
            dim=1,
        )
        return cost, metrics


def _public_archive_pulse_action_time(
    archive: Optional[torch.Tensor],
    now_snap: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EVAL_REFERENCE_ONLY public-observation-only archive lag estimator (#476).

    Reads ONLY the provided `(archive, now_snap)` public tensors — zero access to true plant
    parameters (`l1`, `l2`, `l_post`, `step_amp`). Scans the provided archive in chronological
    order and estimates relative wait `wait = (ty_d - td) - (ty_q - tv + 1)` from the latest
    clean isolated DV and MV pulses; returns `wait = -1` (zero fallback action) when no
    identifiable pulses exist.
    """
    b_sz = int(now_snap.shape[0])
    dev = now_snap.device
    d_now = now_snap[:, 1, 0]
    sign = torch.where(d_now.abs() > 1e-6, -d_now.sign(), torch.zeros_like(d_now))
    wait = torch.full((b_sz,), -1, device=dev, dtype=torch.long)
    if archive is None or archive.shape[1] == 0:
        return sign, wait

    k_arc = int(archive.shape[1])
    if k_arc == 1:
        seq = archive[:, 0]
    else:
        seq = torch.cat([archive[:, j, :-1] for j in range(k_arc - 1)] + [archive[:, -1]], dim=1)
    y, d, v = seq[..., 0].unbind(-1)  # (B, L)
    L = int(d.shape[1])
    k = torch.arange(L, device=dev)[None, :]

    def _rising_edges(x: torch.Tensor) -> torch.Tensor:
        prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        return (x.abs() > 0.05) & (prev.abs() <= 0.05)

    d_edges = _rising_edges(d)
    v_edges = _rising_edges(v)
    y_act = y.abs() > 0.05

    for i_u in range(b_sz):
        d_starts = torch.where(d_edges[i_u])[0].tolist()
        v_starts = torch.where(v_edges[i_u])[0].tolist()
        if not d_starts or not v_starts:
            continue
        # Latest MV pulse establishes public actuator lag `lag_q = tq - tv + 1`
        tv_last = int(v_starts[-1])
        y_after_v = torch.where(y_act[i_u] & (k[0] >= tv_last))[0]
        if len(y_after_v) == 0:
            continue
        lag_q = int(y_after_v[0].item()) - tv_last + 1
        # Latest DV pulse whose CV onset occurs before the next MV pulse
        found_wait = -1
        for td_i in reversed(d_starts):
            next_v_list = [tv for tv in v_starts if tv > td_i]
            hi_lim = int(next_v_list[0]) if next_v_list else L
            y_win = torch.where(y_act[i_u] & (k[0] >= td_i) & (k[0] < hi_lim))[0]
            if len(y_win) > 0:
                lag_d = int(y_win[0].item()) - int(td_i)
                found_wait = lag_d - lag_q
                break
        if found_wait >= 0:
            wait[i_u] = found_wait
    return sign, wait


@torch.no_grad()
def archive_order_audit(
    net: Any,
    *,
    n_pairs: int = 8,
    steps: int = 28,
    seed_offset: int = 0,
    split: str = "dev",
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Comprehensive #472/#476 archive-order, recency-vs-quality, and shared-header verification audit.

    Separates:
      - **Column 1 (`identifiable`)**: fixed calibration regressions (`boundary_aligned`,
        `last_quiet_fallback`, `stable_unchanged`, explicitly disclosing `public_unique_units`
        & `split_invariant_fixed_regression=True`) AND split-dependent randomized blind groups
        (`off_boundary_shifted`, `multi_dt`, `randomized_unseen_lags` with unseen lag pairs and
        randomized pulse/switch ticks, plus `shared_header_2branch`). Evaluates all 5 archive
        views (`all_archive`, `swapped_order`, `last_only`, `no_archive`, `no_time_info`) alongside
        genuine public-only `public_archive_pulse_ref` (ZERO truth params!) and clearly labeled
        `known_param_oracle_ref` (`USES_TRUE_PLANT_PARAMS=True`).
      - **Column 2 (`unidentifiable_identical_history`)**: cross-paired `(stable, unannounced_switch)`
        twins with 100% bit-identical public handover inputs (`archive`, `hist`, `spec`, `prior`,
        `dt`, `snap`) and identical first two post-handover readings, where any shared first action
        provably fails at least one twin (`worst_abs_err >= 0.08 > 0.04`). Verifies same-input
        determinism (`first_action_pair_diff == 0.0`) and reports post-identifiable recovery (`t >= 3`).
    """
    split_norm = str(split).strip().lower()
    if split_norm not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")
    base_seed = M4_DEV_SEED_BASE if split_norm == "dev" else M4_EVAL_SEED_BASE
    single_seed = int(base_seed + 96_000 + int(seed_offset))
    header_seed = int(base_seed + 97_000 + int(seed_offset))
    assert_seed_split(single_seed, split_norm)
    assert_seed_split(header_seed, split_norm)

    dev = torch.device(device)
    win = int(net.cfg.window)
    refresh = int(net.cfg.refresh)
    fast = int(net.cfg.fast)
    deadband = float(net.cfg.deadband)
    import copy as _copy
    import random as _random
    import numpy as np
    from aio.m4.core import archive_ages_at_tick, decode, fast_inputs
    from aio.m4.rl import amp_mode, amp_telemetry

    amp_flag = bool(amp)
    rng = _random.Random(single_seed)

    def _public_unique_counts(plant: Union[ArchiveOrderPipelinePlant, SharedHeaderDelaySwitchPlant]) -> dict[str, int]:
        parts = [
            plant.archive.flatten(1) if plant.archive is not None else torch.zeros((plant.b, 0), device=dev),
            plant.hist.flatten(1),
            plant.spec.flatten(1),
            plant.prior.flatten(1),
            plant.dt[:, None],
        ]
        u = torch.cat(parts, dim=1)
        u_units = int(torch.unique(u, dim=0).shape[0])
        u_pairs = int(torch.unique(u.view(plant.b // 2, -1), dim=0).shape[0]) if (plant.b % 2 == 0 and plant.b >= 2) else 0
        return dict(public_unique_units=u_units, public_unique_pairs=u_pairs)

    def _run_plant_view(
        plant: Union[ArchiveOrderPipelinePlant, SharedHeaderDelaySwitchPlant],
        view: str,
    ) -> dict[str, Any]:
        env = _copy.deepcopy(plant)
        b_sz = env.b
        arc = env.archive
        arc_age: Optional[torch.Tensor] = None
        order_ov: Optional[str] = None
        if view == "no_archive":
            arc = None
        elif view == "last_only":
            arc = arc[:, -1:] if arc is not None else None
            if getattr(net.cfg, "archive_order", "none") == "none":
                order_ov = "last"
        elif view == "swapped_order":
            arc = arc.flip(1) if arc is not None else None
        elif view == "no_time_info":
            if arc is not None:
                k_a = arc.shape[1]
                arc_age = torch.full((b_sz, k_a), float(win) * 2.0, device=dev, dtype=torch.float32)

        with amp_mode(on=amp_flag, device_type=dev):
            old = net.archive_edges(arc, env.dt, env.prior) if arc is not None else None

        hist = env.hist.clone()
        costs = torch.zeros((b_sz, steps), device=dev)
        in_bands = torch.zeros((b_sz, steps), device=dev)
        travels = torch.zeros((b_sz, steps), device=dev)
        acts = torch.zeros((b_sz, steps, env.m), device=dev)
        ctx = None
        for t_i in range(steps):
            if t_i % refresh == 0:
                age_ti = (
                    arc_age
                    if arc_age is not None
                    else (
                        archive_ages_at_tick(old.shape[1], win, env.dt, elapsed_steps=t_i)
                        if old is not None
                        else None
                    )
                )
                with amp_mode(on=amp_flag, device_type=dev):
                    ctx = net.context(
                        hist,
                        env.dt,
                        env.prior,
                        old,
                        archive_age_s=age_ti,
                        archive_order_override=order_ov,
                    )
            fi = fast_inputs(hist[:, -fast - 1 :], env.spec, env.c)
            with amp_mode(on=amp_flag, device_type=dev):
                mu = net.act(ctx, fi[:, None])[:, 0]
            a_step = decode(mu, deadband)
            acts[:, t_i] = a_step
            c_t, m_t = env.step(a_step)
            costs[:, t_i] = c_t
            travels[:, t_i] = m_t[:, 1]
            in_bands[:, t_i] = m_t[:, 4]
            hist = torch.cat((hist[:, 1:], env.snap[:, None]), dim=1)

        oob_mask = (in_bands < 0.5).cpu().numpy()
        oob_cnt = oob_mask.sum(axis=1)
        first_oob = [int(np.argmax(oob_mask[i])) if oob_cnt[i] > 0 else None for i in range(b_sz)]
        return dict(
            J_arr=costs.mean(dim=1).cpu().numpy(),
            costs_2d=costs.cpu().numpy(),
            oob_mask=oob_mask,
            travel_arr=travels.sum(dim=1).cpu().numpy(),
            oob_cnt=oob_cnt,
            first_oob=first_oob,
            first_act=acts[:, 0].cpu().numpy(),
        )

    def _run_public_pulse_ref(plant: ArchiveOrderPipelinePlant, view: str) -> dict[str, Any]:
        env_r = _copy.deepcopy(plant)
        arc = env_r.archive
        if view == "no_archive":
            arc_use = arc[:, :0] if arc is not None else None
        elif view == "last_only":
            arc_use = arc[:, -1:] if arc is not None else None
        elif view == "swapped_order":
            arc_use = arc.flip(1) if arc is not None else None
        else:
            arc_use = arc
        sign_r, wait_r = _public_archive_pulse_action_time(arc_use, env_r.snap)
        costs_r = torch.zeros((env_r.b, steps), device=dev)
        ib_r = torch.zeros((env_r.b, steps), device=dev)
        tr_r = torch.zeros((env_r.b, steps), device=dev)
        fa_r = torch.zeros((env_r.b, 1), device=dev)
        for t_i in range(steps):
            act_r = (sign_r * (wait_r == t_i).float())[:, None]
            if t_i == 0:
                fa_r = act_r.clone()
            c_t, m_t = env_r.step(act_r)
            costs_r[:, t_i] = c_t
            tr_r[:, t_i] = m_t[:, 1]
            ib_r[:, t_i] = m_t[:, 4]
        oob_m = (ib_r < 0.5).cpu().numpy()
        oc = oob_m.sum(axis=1)
        fo = [int(np.argmax(oob_m[i])) if oc[i] > 0 else None for i in range(env_r.b)]
        return dict(
            J_arr=costs_r.mean(dim=1).cpu().numpy(),
            costs_2d=costs_r.cpu().numpy(),
            oob_mask=oob_m,
            travel_arr=tr_r.sum(dim=1).cpu().numpy(),
            oob_cnt=oc,
            first_oob=fo,
            first_act=fa_r.cpu().numpy(),
            estimated_waits_sample=wait_r[: min(4, env_r.b)].detach().cpu().tolist(),
        )

    def _summarize_paired(
        res: dict[str, Any],
        swap_res: Optional[dict[str, Any]] = None,
        *,
        post_id_start: Optional[int] = None,
    ) -> dict[str, Any]:
        n_u = len(res["J_arr"])
        n_p = n_u // 2
        both_pass = [bool(res["oob_cnt"][2 * i] == 0 and res["oob_cnt"][2 * i + 1] == 0) for i in range(n_p)]
        fo_vals = [x for x in res["first_oob"] if x is not None]
        pair_act_diff = [float(np.abs(res["first_act"][2 * i] - res["first_act"][2 * i + 1]).max()) for i in range(n_p)]
        out: dict[str, Any] = dict(
            n_units=n_u,
            n_pairs=n_p,
            pair_both_pass_rate=round(float(np.mean(both_pass)) if both_pass else 0.0, 4),
            unit_pass_rate=round(float((res["oob_cnt"] == 0).mean()), 4),
            oob_ticks_mean=round(float(res["oob_cnt"].mean()), 4),
            first_oob_tick_mean=round(float(np.mean(fo_vals)), 3) if fo_vals else None,
            total_cost_J=round(float(res["J_arr"].mean()), 6),
            actual_valve_travel=round(float(res["travel_arr"].mean()), 5),
            first_action_pair_diff=round(float(np.mean(pair_act_diff)) if pair_act_diff else 0.0, 9),
        )
        if swap_res is not None:
            sw_diff = float(np.abs(res["first_act"] - swap_res["first_act"]).max(axis=-1).mean())
            out["order_swap_action_diff"] = round(sw_diff, 9)
        if post_id_start is not None and "oob_mask" in res and res["oob_mask"].shape[1] > post_id_start:
            pm = res["oob_mask"][:, post_id_start:]
            pc = res["costs_2d"][:, post_id_start:]
            rec_ticks: list[int] = []
            for i_u in range(n_u):
                inb = np.where(~pm[i_u])[0]
                rec_ticks.append(int(inb[0]) if len(inb) > 0 else int(pm.shape[1]))
            out["post_identifiable_from_tick"] = int(post_id_start)
            out["post_identifiable_oob_ticks_mean"] = round(float(pm.sum(axis=1).mean()), 4)
            out["post_identifiable_cost_J"] = round(float(pc.mean()), 6)
            out["post_identifiable_recovery_ticks_mean"] = round(float(np.mean(rec_ticks)), 3)
        return out

    # Build single-loop evaluation groups: fixed calibration vs split-dependent randomized blind!
    groups: dict[str, list[dict[str, Any]]] = {
        "boundary_aligned": [],
        "off_boundary_shifted": [],
        "multi_dt": [],
        "randomized_unseen_lags": [],
        "last_quiet_fallback": [],
        "stable_unchanged": [],
        "unannounced_switch": [],
        "identical_history_cross_pair": [],
    }
    fixed_regression_groups = frozenset(
        {"boundary_aligned", "last_quiet_fallback", "stable_unchanged", "unannounced_switch", "identical_history_cross_pair"}
    )
    sw_lo = max(24, int(0.65 * win))
    sw_hi = max(sw_lo + 1, int(1.35 * win))
    dts = (1.0, 2.0, 5.0, 10.0)
    # Disjoint lag pairs between dev and eval so unseen lag differences cannot be memorized (#476)!
    lag_pairs_pool = (
        ((2, 8), (3, 9), (2, 10), (3, 11)) if split_norm == "dev" else ((2, 7), (3, 10), (4, 11), (4, 12))
    )
    for i_p in range(int(n_pairs)):
        sgn = 1.0 if (i_p % 2 == 0) else -1.0
        step_amp = 0.20 * sgn
        # 1. Exact boundary-aligned calibration pair (dt=2.0, t_switch=W)
        groups["boundary_aligned"].append(dict(l1=2, l2=9, t_switch=win, dt=2.0, step_amp=step_amp))
        groups["boundary_aligned"].append(dict(l1=9, l2=2, t_switch=win, dt=2.0, step_amp=step_amp))
        # 2. Off-boundary shifted pair (t_switch != W)
        t_off = rng.randint(sw_lo, sw_hi)
        if t_off == win:
            t_off = min(sw_hi, win + max(4, win // 8))
        groups["off_boundary_shifted"].append(dict(l1=2, l2=9, t_switch=t_off, dt=2.0, step_amp=step_amp))
        groups["off_boundary_shifted"].append(dict(l1=9, l2=2, t_switch=t_off, dt=2.0, step_amp=step_amp))
        # 3. Multi-dt pair (dt in {1, 2, 5, 10}s, randomized off-boundary switch)
        dt_i = dts[i_p % len(dts)]
        t_m = rng.randint(sw_lo, sw_hi)
        groups["multi_dt"].append(dict(l1=2, l2=9, t_switch=t_m, dt=dt_i, step_amp=step_amp))
        groups["multi_dt"].append(dict(l1=9, l2=2, t_switch=t_m, dt=dt_i, step_amp=step_amp))
        # 4. Split-dependent randomized unseen-lag blind pair (independent switch, pulse times, lag diff & dt)
        lf_u, ls_u = lag_pairs_pool[i_p % len(lag_pairs_pool)]
        dt_u = rng.choice(dts)
        t_u = rng.randint(sw_lo, sw_hi)
        if t_u == win:
            t_u = min(sw_hi, win + max(4, win // 10))
        arc_end = 2 * win
        d1_hi = max(5, t_u - 26)
        d1_u = rng.randint(4, max(4, min(d1_hi, t_u // 3)))
        q1_lo = min(t_u - 10, d1_u + max(18, ls_u + 8))
        q1_hi = max(q1_lo, t_u - 10)
        q1_u = rng.randint(q1_lo, q1_hi)
        seg2_u = arc_end - t_u
        d2_u = t_u + rng.randint(4, max(4, min(max(5, seg2_u - 26), seg2_u // 3)))
        q2_lo = min(arc_end - 10, d2_u + max(18, ls_u + 8))
        q2_hi = max(q2_lo, arc_end - 10)
        q2_u = rng.randint(q2_lo, q2_hi)
        common_u = dict(t_switch=t_u, dt=dt_u, step_amp=step_amp, d1_t0=d1_u, q1_t0=q1_u, d2_t0=d2_u, q2_t0=q2_u)
        groups["randomized_unseen_lags"].append(dict(l1=lf_u, l2=ls_u, **common_u))
        groups["randomized_unseen_lags"].append(dict(l1=ls_u, l2=lf_u, **common_u))
        # 5. Last chunk calm -> must recall older informative chunk (quality vs recency!)
        groups["last_quiet_fallback"].append(dict(l1=2, l2=2, t_switch=win, dt=2.0, step_amp=step_amp, quiet_second=True))
        groups["last_quiet_fallback"].append(dict(l1=9, l2=9, t_switch=win, dt=2.0, step_amp=step_amp, quiet_second=True))
        # 6. Stable unchanged (tracks stable-plant regression!)
        groups["stable_unchanged"].append(dict(l1=2, l2=2, t_switch=win, dt=2.0, step_amp=step_amp))
        groups["stable_unchanged"].append(dict(l1=9, l2=9, t_switch=win, dt=2.0, step_amp=step_amp))
        # 7. Unannounced post-archive switch (legacy pair)
        groups["unannounced_switch"].append(dict(l1=2, l2=2, l_post=9, t_switch=win, dt=2.0, step_amp=step_amp))
        groups["unannounced_switch"].append(dict(l1=9, l2=9, l_post=2, t_switch=win, dt=2.0, step_amp=step_amp))
        # 8. Cross-paired identical-history unidentifiable pair (#476): same sign & same old lag!
        old_l = 2 if (i_p % 2 == 0) else 9
        alt_l = 9 if old_l == 2 else 2
        groups["identical_history_cross_pair"].append(dict(l1=old_l, l2=old_l, l_post=old_l, t_switch=win, dt=2.0, step_amp=step_amp))
        groups["identical_history_cross_pair"].append(dict(l1=old_l, l2=old_l, l_post=alt_l, t_switch=win, dt=2.0, step_amp=step_amp))

    views = ("all_archive", "swapped_order", "last_only", "no_archive", "no_time_info")
    ref_views = ("all_archive", "swapped_order", "last_only", "no_archive")
    single_out: dict[str, Any] = {}
    for gname, specs in groups.items():
        plant = ArchiveOrderPipelinePlant(net.cfg, case_specs=specs, steps=steps, device=dev)
        uniq = _public_unique_counts(plant)
        is_unid = gname == "identical_history_cross_pair"
        post_id_t = 3 if is_unid else None
        v_raw = {v: _run_plant_view(plant, v) for v in views}
        g_entry: dict[str, Any] = {
            v: _summarize_paired(v_raw[v], v_raw["swapped_order"] if v == "all_archive" else None, post_id_start=post_id_t)
            for v in views
        }
        g_entry["meta"] = dict(
            split_invariant_fixed_regression=(gname in fixed_regression_groups),
            **uniq,
        )
        if is_unid:
            # Verify all 6 public handover tensors are bit-identical across every cross-pair!
            ident_ok = True
            for i_p in range(plant.b // 2):
                a_ix, b_ix = 2 * i_p, 2 * i_p + 1
                for ten in (plant.archive, plant.hist, plant.spec, plant.prior, plant.dt, plant.snap):
                    if ten is not None and not torch.equal(ten[a_ix], ten[b_ix]):
                        ident_ok = False
            g_entry["meta"]["exact_identical_public_inputs"] = ident_ok
            g_entry["meta"]["impossibility_bound_min_worst_err"] = 0.08
            g_entry["meta"]["tolerance"] = 0.04

        # Genuine public-observation-only archive pulse reference on EVERY group (#476)
        pub_refs: dict[str, Any] = {}
        for rv in ref_views:
            pr_raw = _run_public_pulse_ref(plant, rv)
            pub_refs[rv] = dict(
                **_summarize_paired(pr_raw, post_id_start=post_id_t),
                estimated_waits_sample=pr_raw["estimated_waits_sample"],
            )
        g_entry["public_archive_pulse_ref"] = dict(
            EVAL_REFERENCE_ONLY=True,
            USES_PUBLIC_OBSERVATIONS_ONLY=True,
            USES_TRUE_PLANT_PARAMS=False,
            **pub_refs,
        )
        single_out[gname] = g_entry

        # Explicit oracle/fixed comparators on boundary_aligned (honestly labeled!)
        if gname == "boundary_aligned":
            refs_out: dict[str, Any] = {}
            for rname in ("immediate_move_ref", "wait_7_ref", "known_param_oracle_ref"):
                env_r = _copy.deepcopy(plant)
                costs_r = torch.zeros((env_r.b, steps), device=dev)
                ib_r = torch.zeros((env_r.b, steps), device=dev)
                tr_r = torch.zeros((env_r.b, steps), device=dev)
                fa_r = torch.zeros((env_r.b, 1), device=dev)
                for t_i in range(steps):
                    act_r = torch.zeros((env_r.b, 1), device=dev)
                    for i_u in range(env_r.b):
                        s_i = specs[i_u]
                        sign_comp = -1.0 if float(s_i["step_amp"]) > 0 else 1.0
                        if rname == "immediate_move_ref":
                            fire = (t_i == 0)
                        elif rname == "wait_7_ref":
                            fire = (t_i == 7)
                        else:
                            # Explicitly labeled truth-parameter oracle upper bound (`USES_TRUE_PLANT_PARAMS=True`).
                            wait_t = int(s_i["l2"]) - 2
                            fire = (t_i == wait_t)
                        if fire:
                            act_r[i_u, 0] = sign_comp
                    if t_i == 0:
                        fa_r = act_r.clone()
                    c_t, m_t = env_r.step(act_r)
                    costs_r[:, t_i] = c_t
                    tr_r[:, t_i] = m_t[:, 1]
                    ib_r[:, t_i] = m_t[:, 4]
                oob_m = (ib_r < 0.5).cpu().numpy()
                oc = oob_m.sum(axis=1)
                fo = [int(np.argmax(oob_m[i])) if oc[i] > 0 else None for i in range(env_r.b)]
                refs_out[rname] = dict(
                    EVAL_REFERENCE_ONLY=True,
                    USES_TRUE_PLANT_PARAMS=(rname == "known_param_oracle_ref"),
                    **_summarize_paired(
                        dict(
                            J_arr=costs_r.mean(dim=1).cpu().numpy(),
                            costs_2d=costs_r.cpu().numpy(),
                            oob_mask=oob_m,
                            travel_arr=tr_r.sum(dim=1).cpu().numpy(),
                            oob_cnt=oc,
                            first_oob=fo,
                            first_act=fa_r.cpu().numpy(),
                        )
                    ),
                )
            refs_out["public_archive_pulse_ref"] = dict(
                EVAL_REFERENCE_ONLY=True,
                USES_PUBLIC_OBSERVATIONS_ONLY=True,
                USES_TRUE_PLANT_PARAMS=False,
                **pub_refs["all_archive"],
            )
            single_out["external_references_eval_only"] = refs_out

    # Independent 2-branch shared-header topology
    hdr_plant = SharedHeaderDelaySwitchPlant(net.cfg, n_pairs=max(4, int(n_pairs)), steps=steps, seed=header_seed, device=dev)
    hdr_uniq = _public_unique_counts(hdr_plant)
    hdr_raw = {v: _run_plant_view(hdr_plant, v) for v in views}
    hdr_out: dict[str, Any] = {
        v: _summarize_paired(hdr_raw[v], hdr_raw["swapped_order"] if v == "all_archive" else None)
        for v in views
    }
    hdr_out["meta"] = dict(split_invariant_fixed_regression=False, **hdr_uniq)

    # Two-column acceptance summary (#476): cleanly separate identifiable vs identical-history unidentifiable
    id_groups_summary = {}
    for gname in ("boundary_aligned", "off_boundary_shifted", "multi_dt", "randomized_unseen_lags", "last_quiet_fallback"):
        ge = single_out[gname]
        id_groups_summary[gname] = dict(
            candidate_oob=ge["all_archive"]["oob_ticks_mean"],
            swapped_oob=ge["swapped_order"]["oob_ticks_mean"],
            no_archive_oob=ge["no_archive"]["oob_ticks_mean"],
            beats_swapped_and_drop=bool(
                ge["all_archive"]["oob_ticks_mean"] < ge["swapped_order"]["oob_ticks_mean"]
                and ge["all_archive"]["oob_ticks_mean"] < ge["no_archive"]["oob_ticks_mean"]
            ),
            candidate_travel=ge["all_archive"]["actual_valve_travel"],
            public_ref_oob=ge["public_archive_pulse_ref"]["all_archive"]["oob_ticks_mean"],
            public_ref_travel=ge["public_archive_pulse_ref"]["all_archive"]["actual_valve_travel"],
            public_unique_units=ge["meta"]["public_unique_units"],
        )
    unid_entry = single_out["identical_history_cross_pair"]
    two_col = dict(
        identifiable_groups=id_groups_summary,
        unidentifiable_identical_history=dict(
            exact_identical_public_inputs=unid_entry["meta"]["exact_identical_public_inputs"],
            same_input_same_first_action_diff=unid_entry["all_archive"]["first_action_pair_diff"],
            same_input_deterministic=bool(unid_entry["all_archive"]["first_action_pair_diff"] == 0.0),
            impossibility_bound_holds=bool(unid_entry["all_archive"]["pair_both_pass_rate"] == 0.0),
            post_identifiable_from_tick=unid_entry["all_archive"].get("post_identifiable_from_tick", 3),
            post_identifiable_oob_ticks_mean=unid_entry["all_archive"].get("post_identifiable_oob_ticks_mean"),
            post_identifiable_cost_J=unid_entry["all_archive"].get("post_identifiable_cost_J"),
            post_identifiable_recovery_ticks_mean=unid_entry["all_archive"].get("post_identifiable_recovery_ticks_mean"),
        ),
    )

    return dict(
        audit_version="m4-archive-order-audit-v2",
        archive_order=str(getattr(net.cfg, "archive_order", "none")),
        dv_fast_path=bool(getattr(net.cfg, "dv_fast_path", False)),
        precision=amp_telemetry(amp_flag, dev),
        split=split_norm,
        seed_offset=int(seed_offset),
        single_seed=single_seed,
        header_seed=header_seed,
        steps=int(steps),
        n_pairs=int(n_pairs),
        two_column_acceptance=two_col,
        single_loop=single_out,
        shared_header_2branch=hdr_out,
    )


class CrossLoopHeaderPlant:
    """Strictly blind sparse-graph 2-hop cross-loop evaluation plant (#477).

    Implements the exact #477 3-valve header+branch topology (and generalizes to arbitrary
    `n_branches >= 2` for unseen branch-count blind tests):
        z0[k] = q0[k-2] + sum_{j=1..N} g_j * q_j[k-2] + f * D[k-2]
        z_j[k] = q_j[k-2] + D[k - L_j]       (j = 1..N)
        y[k+1] = 0.8 * z[k] + 0.2 * z[k-1],   tol = ±0.016
    Strictly preserves the physical sparse graph: `prior[0, :, 0] = 1`, `prior[j, j, 0] = 1`,
    all other entries `0` (confirmed zero `[0, 0, 1]`). Evaluation-only (`fork(g != 1)` rejected).
    """

    def __init__(
        self,
        cfg: Any,
        *,
        case_specs: Sequence[dict[str, Any]],
        n_branches: int = 2,
        steps: int = 28,
        device: Any = "cpu",
    ) -> None:
        win = int(cfg.window)
        k_arc = max(1, int(getattr(cfg, "archive", 1)))
        dev = torch.device(device)
        self.b = len(case_specs)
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
        self.case_specs = [dict(s) for s in case_specs]
        max_lag = max((max(int(x) for x in s["lags"]) for s in case_specs), default=12)
        self._buf_pad = max(24, max_lag + 4)

        self.dt = torch.tensor([float(s.get("dt", 2.0)) for s in case_specs], device=dev, dtype=torch.float32)
        self.rate = torch.full((self.b, self.m), 0.20, device=dev, dtype=torch.float32)
        self.g_br = torch.tensor([list(s["gains"]) for s in case_specs], device=dev, dtype=torch.float32)  # (b, n_br)
        self.f_dv = torch.tensor([float(s.get("f_dv", 0.40)) for s in case_specs], device=dev, dtype=torch.float32)
        self.lags = torch.tensor([list(s["lags"]) for s in case_specs], device=dev, dtype=torch.long)  # (b, n_br)
        self.step_amp = torch.tensor([float(s.get("step_amp", 0.20)) for s in case_specs], device=dev, dtype=torch.float32)

        # Sparse physical prior (NEVER densified!)
        pr = torch.zeros((self.b, self.c, self.m, 3), device=dev, dtype=torch.float32)
        pr[:, 0, :, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        for j_b in range(self.n_branches):
            pr[:, 1 + j_b, 1 + j_b, :] = torch.tensor([1.0, 1.0, 1.0], device=dev)
        pr[:, :, :, 2] = 1.0
        self.prior = pr

        self.strict_delivery = torch.tensor(
            [bool(s.get("strict_delivery", False)) for s in case_specs], device=dev, dtype=torch.bool
        )
        self.has_archive_pulse = torch.tensor(
            [bool(s.get("include_archive_pulse", True)) for s in case_specs], device=dev, dtype=torch.bool
        )
        cv_price_v = torch.tensor(
            [float(s.get("cv_price", 0.0)) for s in case_specs], device=dev, dtype=torch.float32
        )[:, None].expand(-1, self.c_ctrl)

        z_c = torch.zeros((self.b, self.c_ctrl), device=dev, dtype=torch.float32)
        z_d = torch.zeros((self.b, 1), device=dev, dtype=torch.float32)
        z_m = torch.zeros((self.b, self.m), device=dev, dtype=torch.float32)
        strict_col = self.strict_delivery.float()[:, None].expand(-1, self.c_ctrl)
        # Column 5 is ALWAYS linear economic price; column 6 is dedicated to strict_band
        # when `cfg.work_order_input=True` (F_SPEC_V2=7), strictly separate from price (#486).
        if bool(getattr(cfg, "work_order_input", False)):
            cv_spec = torch.stack((z_c - 1.0, z_c + 1.0, z_c + 0.016, z_c + 1.0, z_c, cv_price_v, strict_col), dim=-1)
            dv_spec = torch.stack((z_d - 1.0, z_d + 1.0, z_d + 0.05, z_d, z_d, z_d, z_d), dim=-1)
            mv_spec = torch.stack((z_m - 1.0, z_m + 1.0, self.rate, z_m + 0.02, z_m, z_m, z_m), dim=-1)
        else:
            cv_spec = torch.stack((z_c - 1.0, z_c + 1.0, z_c + 0.016, z_c + 1.0, z_c, cv_price_v), dim=-1)
            dv_spec = torch.stack((z_d - 1.0, z_d + 1.0, z_d + 0.05, z_d, z_d, z_d), dim=-1)
            mv_spec = torch.stack((z_m - 1.0, z_m + 1.0, self.rate, z_m + 0.02, z_m, z_m), dim=-1)
        self.spec = torch.cat((cv_spec, dv_spec, mv_spec), dim=1)

        total_len = self.w + self.steps + self._buf_pad + 8
        self.d_stream = torch.zeros((self.b, total_len), device=dev, dtype=torch.float32)
        self.q_trace = torch.zeros((self.b, self.m, total_len), device=dev, dtype=torch.float32)
        self.z_trace = torch.zeros((self.b, self.c_ctrl, total_len), device=dev, dtype=torch.float32)

        arc_end = k_arc * win
        for i_u, s in enumerate(case_specs):
            if bool(s.get("include_archive_pulse", True)):
                td = int(s.get("d_pulse_t0", min(24, max(4, arc_end // 5))))
                dur_d = int(s.get("d_pulse_dur", 6 if win >= 64 else 4))
                self.d_stream[i_u, self._buf_pad + td : self._buf_pad + td + dur_d] = 0.20
            v_times = s.get("v_pulse_times", None)
            if v_times is None:
                if self.m == 3 and win >= 128:
                    v_times = [arc_end + 16, arc_end + 40, arc_end + 64]
                else:
                    slot_s = max(6, (win - 10) // self.m)
                    v_times = [arc_end + 4 + jj * slot_s for jj in range(self.m)]
            v_sorted = sorted(int(tv) for tv in v_times)
            min_gap = min((v_sorted[idx + 1] - v_sorted[idx] for idx in range(len(v_sorted) - 1)), default=win)
            default_dur_q = min(6 if win >= 64 else 3, max(2, min_gap - 4))
            dur_q = int(s.get("q_pulse_dur", default_dur_q))
            for jj, tv in enumerate(v_times):
                if tv + dur_q < self.w - 4:
                    self.q_trace[i_u, jj, self._buf_pad + int(tv) : self._buf_pad + int(tv) + dur_q] = 0.20
            self.d_stream[i_u, self._buf_pad + self.w :] = self.step_amp[i_u]

        ar = torch.arange(self.b, device=dev)
        for k in range(self.w):
            q_lag = self.q_trace[:, :, self._buf_pad + k - 2]
            d_hdr = self.d_stream[:, self._buf_pad + k - 2]
            self.z_trace[:, 0, self._buf_pad + k] = q_lag[:, 0] + (self.g_br * q_lag[:, 1:]).sum(dim=1) + self.f_dv * d_hdr
            for j_b in range(self.n_branches):
                d_b = self.d_stream[ar, self._buf_pad + k - self.lags[:, j_b]]
                self.z_trace[:, 1 + j_b, self._buf_pad + k] = q_lag[:, 1 + j_b] + d_b

        full_hist = torch.zeros((self.b, self.w + 1, self.c + self.m, F_REC), device=dev, dtype=torch.float32)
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
        self.started_in_band = (self.snap[:, : self.c_ctrl, 0].abs() <= 0.016 + 1e-7).all(dim=1)
        self.time = 0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.mob = torch.ones((self.b, self.m), device=dev, dtype=torch.float32)
        self.last_max_viol = torch.zeros(self.b, device=dev, dtype=torch.float32)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = torch.zeros(self.b, device=dev, dtype=torch.float32)
        self.last_oob_excess = torch.zeros(self.b, device=dev, dtype=torch.float32)
        chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arc)]
        self.archive: Optional[torch.Tensor] = torch.stack(chunks, dim=1).clone()
        self.hist = full_hist[:, -win - 1 :].clone()

    def fork(self, groups: int) -> None:
        if int(groups) != 1:
            raise ValueError("CrossLoopHeaderPlant is strictly evaluation-only")

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = action.to(dtype=torch.float32).clamp(-1.0, 1.0)
        abs_k = self.w + self.time
        ar = torch.arange(self.b, device=act.device)
        q0 = self.q
        self.q = (self.q + act * self.rate).clamp(-1.0, 1.0)
        travel = (self.q - q0).abs()
        self.q_trace[:, :, self._buf_pad + abs_k] = self.q

        q_lag = self.q_trace[:, :, self._buf_pad + abs_k - 2]
        d_hdr = self.d_stream[:, self._buf_pad + abs_k - 2]
        self.z_trace[:, 0, self._buf_pad + abs_k] = q_lag[:, 0] + (self.g_br * q_lag[:, 1:]).sum(dim=1) + self.f_dv * d_hdr
        for j_b in range(self.n_branches):
            d_b = self.d_stream[ar, self._buf_pad + abs_k - self.lags[:, j_b]]
            self.z_trace[:, 1 + j_b, self._buf_pad + abs_k] = q_lag[:, 1 + j_b] + d_b

        y_next = 0.8 * self.z_trace[:, :, self._buf_pad + abs_k] + 0.2 * self.z_trace[:, :, self._buf_pad + abs_k - 1]
        tol = 0.016 + 1e-7
        in_band = (y_next.abs() <= tol).all(dim=1).float()
        oob_excess = (y_next.abs() - 0.016).relu()
        oob_any = (y_next.abs() > tol).any(dim=1)
        self.last_oob_excess = oob_excess.mean(dim=1)
        strict_enforced = (self.strict_delivery & self.has_archive_pulse & self.started_in_band).float()
        strict_pen = strict_enforced * (
            0.04 * oob_any.float()
            + 20.0 * oob_excess.mean(dim=1)
            + 200.0 * oob_excess.square().mean(dim=1)
        )
        cost = (
            y_next.square().mean(dim=1)
            + 4.0 * oob_excess.square().mean(dim=1)
            + strict_pen
            + 0.02 * (travel / 0.20).square().mean(dim=1)
            + 0.01 * (travel / 0.20).mean(dim=1)
        )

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
        self.snap[:, self.c :, 3] = act
        self.snap[:, self.c :, 5] = 1.0
        self.snap[:, self.c :, 7] = 1.0
        self.snap[:, self.c :, 8] = 1.0
        self.snap[:, self.c :, 9] = 1.0

        metrics = torch.stack(
            (
                y_next.abs().amax(dim=1),
                travel.sum(dim=1),
                torch.zeros(self.b, device=act.device),
                torch.ones(self.b, device=act.device),
                in_band,
                travel.amax(dim=1),
            ),
            dim=1,
        )
        return cost, metrics


def _public_cross_loop_schedule(
    plant: CrossLoopHeaderPlant,
    *,
    coordinate_header: bool = True,
    return_meta: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]]:
    """EVAL_REFERENCE_ONLY public-observation-only cross-loop pulse reference (#477, #481).

    Reads ONLY `plant.archive` and `plant.hist` (ZERO access to `plant.g_br`, `plant.f_dv`, `plant.lags`).
    Returns `(B, steps, M)` normalized action sequence, or `(actions, calibration_meta)` when
    `return_meta=True` so uncalibrated zero-fallback units are explicitly disclosed.
    """
    b_sz, m_dim, n_br = plant.b, plant.m, plant.n_branches
    dev = plant.hist.device
    steps = plant.steps
    assert plant.archive is not None
    # Concatenate archive + recent window into one public history tape
    k_arc = int(plant.archive.shape[1])
    arc_seq = torch.cat([plant.archive[:, j, :-1] for j in range(k_arc - 1)] + [plant.archive[:, -1]], dim=1) if k_arc > 1 else plant.archive[:, 0]
    rec_seq = plant.hist[:, 1:]
    d_now = plant.snap[:, plant.c_ctrl, 0]  # (B,)
    actions = torch.zeros((b_sz, steps, m_dim), device=dev, dtype=torch.float32)
    calibrated_units = 0

    for i_u in range(b_sz):
        y_arc = arc_seq[i_u, :, : plant.c_ctrl, 0]  # (La, 1+N)
        d_arc = arc_seq[i_u, :, plant.c_ctrl, 0]
        y_rec = rec_seq[i_u, :, : plant.c_ctrl, 0]
        v_rec = rec_seq[i_u, :, plant.c :, 0]  # (Lr, 1+N)

        d_idx = torch.where(d_arc.abs() > 0.008)[0]
        v0_idx = torch.where(v_rec[:, 0].abs() > 0.008)[0]
        y0_rec_idx = torch.where(y_rec[:, 0].abs() > 0.008)[0]
        if len(d_idx) == 0 or len(v0_idx) == 0 or len(y0_rec_idx) == 0:
            continue
        td = int(d_idx[0].item())
        tv0 = int(v0_idx[0].item())
        y0_after_v0 = torch.where((y_rec[:, 0].abs() > 0.008) & (torch.arange(len(y_rec), device=dev) >= tv0))[0]
        if len(y0_after_v0) == 0:
            continue
        lag_q = int(y0_after_v0[0].item()) - tv0 + 1

        # Public DV->Y0 gain `f` and each branch V_j->Y0 gain `g_j` from isolated pulse amplitudes
        y0_d_peak = float(y_arc[td : min(len(y_arc), td + 14), 0].abs().max().item())
        d_peak = float(d_arc[td : min(len(d_arc), td + 14)].abs().max().item())
        f_est = y0_d_peak / max(d_peak, 1e-6)

        # Locate all valve pulse start indices to prevent cross-valve peak window overlap on large N.
        all_tvs: list[int] = [tv0]
        branch_tvs: list[int] = []
        ok_all = True
        for j_b in range(n_br):
            vj_idx = torch.where(v_rec[:, 1 + j_b].abs() > 0.008)[0]
            if len(vj_idx) == 0:
                ok_all = False
                break
            tvj = int(vj_idx[0].item())
            branch_tvs.append(tvj)
            all_tvs.append(tvj)
        if not ok_all:
            continue

        waits: list[int] = []
        gains: list[float] = []
        for j_b in range(n_br):
            yj_idx = torch.where(y_arc[:, 1 + j_b].abs() > 0.008)[0]
            if len(yj_idx) == 0:
                ok_all = False
                break
            waits.append(int(yj_idx[0].item()) - td - lag_q)
            tvj = branch_tvs[j_b]
            later_tvs = [t_other for t_other in all_tvs if t_other > tvj]
            win_end = min(len(y_rec), tvj + 12, min(later_tvs) if later_tvs else len(y_rec))
            win_end = max(win_end, min(len(y_rec), tvj + 4))
            yj0_peak = float(y_rec[tvj:win_end, 0].abs().max().item())
            vj_peak = float(v_rec[tvj:win_end, 1 + j_b].abs().max().item())
            gains.append(yj0_peak / max(vj_peak, 1e-6))
        if not ok_all:
            continue
        calibrated_units += 1

        d_val = float(d_now[i_u].item())
        q_prev = [0.0] * m_dim
        for k_t in range(steps):
            u_br = [(-d_val if k_t >= waits[j_b] else 0.0) for j_b in range(n_br)]
            if coordinate_header:
                u0 = -d_val * f_est - sum(gains[j_b] * u_br[j_b] for j_b in range(n_br))
            else:
                # Local-only comparator: master valve ignores branch valve actions!
                u0 = -d_val * f_est
            q_des = [u0] + u_br
            for jj in range(m_dim):
                act_j = max(-1.0, min(1.0, (q_des[jj] - q_prev[jj]) / 0.20))
                actions[i_u, k_t, jj] = act_j
                q_prev[jj] = max(-1.0, min(1.0, q_prev[jj] + 0.20 * act_j))

    if return_meta:
        fallback_zero_count = int(b_sz - calibrated_units)
        meta = dict(
            calibrated_units=int(calibrated_units),
            total_units=int(b_sz),
            calibration_success_rate=round(float(calibrated_units / max(1, b_sz)), 4),
            fallback_zero_count=fallback_zero_count,
            effective_reference_valid=bool(fallback_zero_count == 0),
        )
        return actions, meta
    return actions


def cross_loop_audit(
    net: Any,
    *,
    n_pairs: int = 4,
    steps: int = 28,
    seed_offset: int = 0,
    split: str = "dev",
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Comprehensive #477 sparse-graph 2-hop cross-loop audit.

    Evaluates:
      1. Exact #477 3-valve fixed calibration pair (`calibrated_3valve_fixed`, `public_unique_units=2`),
         with counterfactuals (`all_archive`, `swapped_branch_archive`, `no_archive`) plus genuine
         public-only `public_cross_loop_ref` (100% pass) vs `local_branch_only_ref` (0% pass).
      2. `equal_gain_symmetry_control` (`g=(0.4, 0.4)` -> verifies master valve V0 invariance).
      3. `unidentifiable_no_archive` (archive removed -> verifies identical inputs produce 0.0 action diff).
      4. `permutation_equivariance_check` (swapping `(Y1,V1)<->(Y2,V2)` verifies exact `S_C x S_M` equivariance).
      5. `gradient_audit` (exact autograd check of `|d(u_0) / d(archive_edges[1:3])|` on sparse graph).
      6. `randomized_blind_n_branch` (split-dependent `dev` vs `eval` with variable branch counts
         `n_branches=3` on dev / `n_branches=4` on eval, randomized gains, valve orderings, lags, and signs).
    """
    split_norm = str(split).strip().lower()
    if split_norm not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")
    base_seed = M4_DEV_SEED_BASE if split_norm == "dev" else M4_EVAL_SEED_BASE
    blind_seed = int(base_seed + 98_000 + int(seed_offset))
    assert_seed_split(blind_seed, split_norm)

    dev = torch.device(device)
    win = int(net.cfg.window)
    k_arc = max(1, int(getattr(net.cfg, "archive", 1)))
    arc_end = k_arc * win
    arc_last_start = (k_arc - 1) * win
    refresh = int(net.cfg.refresh)
    fast = int(net.cfg.fast)
    deadband = float(net.cfg.deadband)
    amp_flag = bool(amp)
    import copy as _copy
    import random as _random
    import numpy as np
    from aio.m4.core import archive_ages_at_tick, decode, fast_inputs
    from aio.m4.rl import amp_mode, amp_telemetry

    rng = _random.Random(blind_seed)
    extrap_rng = _random.Random(blind_seed + 137)

    def _cl_unique_counts(plant: CrossLoopHeaderPlant) -> dict[str, int]:
        parts = [
            plant.archive.flatten(1) if plant.archive is not None else torch.zeros((plant.b, 0), device=dev),
            plant.hist.flatten(1),
            plant.spec.flatten(1),
            plant.prior.flatten(1),
            plant.dt[:, None],
        ]
        u = torch.cat(parts, dim=1)
        u_units = int(torch.unique(u, dim=0).shape[0])
        u_pairs = int(torch.unique(u.view(plant.b // 2, -1), dim=0).shape[0]) if (plant.b % 2 == 0 and plant.b >= 2) else 0
        return dict(public_unique_units=u_units, public_unique_pairs=u_pairs)

    @torch.no_grad()
    def _eval_plant(plant: CrossLoopHeaderPlant, view: str = "all_archive") -> dict[str, Any]:
        env = _copy.deepcopy(plant)
        b_sz = env.b
        arc = env.archive
        if view == "no_archive":
            arc = None
        elif view == "swapped_branch_archive" and arc is not None and env.n_branches >= 2:
            arc = arc.clone()
            # Swap branch CV rows 1 <-> 2 in archive only!
            tmp = arc[:, :, :, 1, :].clone()
            arc[:, :, :, 1, :] = arc[:, :, :, 2, :]
            arc[:, :, :, 2, :] = tmp

        with amp_mode(on=amp_flag, device_type=dev):
            old = net.archive_edges(arc, env.dt, env.prior) if arc is not None else None

        hist = env.hist.clone()
        costs = torch.zeros((b_sz, steps), device=dev)
        in_bands = torch.zeros((b_sz, steps), device=dev)
        travels = torch.zeros((b_sz, steps), device=dev)
        max_ys = torch.zeros((b_sz, steps), device=dev)
        max_slews = torch.zeros((b_sz, steps), device=dev)
        oob_exc = torch.zeros((b_sz, steps), device=dev)
        acts = torch.zeros((b_sz, steps, env.m), device=dev)
        ctx = None
        for t_i in range(steps):
            if t_i % refresh == 0:
                age_ti = archive_ages_at_tick(old.shape[1], win, env.dt, elapsed_steps=t_i) if old is not None else None
                with amp_mode(on=amp_flag, device_type=dev):
                    ctx = net.context(hist, env.dt, env.prior, old, archive_age_s=age_ti)
            fi = fast_inputs(hist[:, -fast - 1 :], env.spec, env.c)
            with amp_mode(on=amp_flag, device_type=dev):
                mu = net.act(ctx, fi[:, None])[:, 0]
            a_step = decode(mu, deadband)
            acts[:, t_i] = a_step
            c_t, m_t = env.step(a_step)
            costs[:, t_i] = c_t
            max_ys[:, t_i] = m_t[:, 0]
            travels[:, t_i] = m_t[:, 1]
            in_bands[:, t_i] = m_t[:, 4]
            max_slews[:, t_i] = m_t[:, 5]
            oob_exc[:, t_i] = env.last_oob_excess
            hist = torch.cat((hist[:, 1:], env.snap[:, None]), dim=1)

        oob_cnt = (in_bands < 0.5).sum(dim=1).cpu().numpy()
        fa = acts[:, 0].cpu().numpy()
        n_p = b_sz // 2
        both_pass = [bool(oob_cnt[2 * i] == 0 and oob_cnt[2 * i + 1] == 0) for i in range(n_p)]
        v0_pair_diff = [float(abs(fa[2 * i, 0] - fa[2 * i + 1, 0])) for i in range(n_p)]
        all_pair_diff = [float(np.abs(fa[2 * i] - fa[2 * i + 1]).max()) for i in range(n_p)]
        return dict(
            n_units=b_sz,
            n_pairs=n_p,
            pair_both_pass_rate=round(float(np.mean(both_pass)) if both_pass else 0.0, 4),
            unit_pass_rate=round(float((oob_cnt == 0).mean()), 4),
            oob_ticks_mean=round(float(oob_cnt.mean()), 4),
            oob_excess_integral=round(float(oob_exc.sum(dim=1).mean().item()), 6),
            total_cost_J=round(float(costs.mean().item()), 6),
            actual_valve_travel=round(float(travels.sum(dim=1).mean().item()), 5),
            peak_abs_y=round(float(max_ys.max().item()), 6),
            max_slew=round(float(max_slews.max().item()), 6),
            v0_first_action_pair_diff=round(float(np.mean(v0_pair_diff)) if v0_pair_diff else 0.0, 9),
            all_mv_first_action_pair_diff=round(float(np.mean(all_pair_diff)) if all_pair_diff else 0.0, 9),
            v0_first_actions_sample=[round(float(x), 6) for x in fa[: min(4, b_sz), 0]],
        )

    @torch.no_grad()
    def _eval_ref(plant: CrossLoopHeaderPlant, coordinate_header: bool) -> dict[str, Any]:
        env = _copy.deepcopy(plant)
        acts, cal_meta = _public_cross_loop_schedule(
            env, coordinate_header=coordinate_header, return_meta=True
        )
        b_sz = env.b
        costs = torch.zeros((b_sz, steps), device=dev)
        in_bands = torch.zeros((b_sz, steps), device=dev)
        travels = torch.zeros((b_sz, steps), device=dev)
        max_ys = torch.zeros((b_sz, steps), device=dev)
        max_slews = torch.zeros((b_sz, steps), device=dev)
        oob_exc = torch.zeros((b_sz, steps), device=dev)
        for t_i in range(steps):
            c_t, m_t = env.step(acts[:, t_i])
            costs[:, t_i] = c_t
            max_ys[:, t_i] = m_t[:, 0]
            travels[:, t_i] = m_t[:, 1]
            in_bands[:, t_i] = m_t[:, 4]
            max_slews[:, t_i] = m_t[:, 5]
            oob_exc[:, t_i] = env.last_oob_excess
        oob_cnt = (in_bands < 0.5).sum(dim=1).cpu().numpy()
        n_p = b_sz // 2
        both_pass = [bool(oob_cnt[2 * i] == 0 and oob_cnt[2 * i + 1] == 0) for i in range(n_p)]
        fa = acts[:, 0].cpu().numpy()
        v0_d = [float(abs(fa[2 * i, 0] - fa[2 * i + 1, 0])) for i in range(n_p)]
        return dict(
            EVAL_REFERENCE_ONLY=True,
            USES_PUBLIC_OBSERVATIONS_ONLY=True,
            USES_TRUE_PLANT_PARAMS=False,
            **cal_meta,
            pair_both_pass_rate=round(float(np.mean(both_pass)) if both_pass else 0.0, 4),
            unit_pass_rate=round(float((oob_cnt == 0).mean()), 4),
            oob_ticks_mean=round(float(oob_cnt.mean()), 4),
            oob_excess_integral=round(float(oob_exc.sum(dim=1).mean().item()), 6),
            total_cost_J=round(float(costs.mean().item()), 6),
            actual_valve_travel=round(float(travels.sum(dim=1).mean().item()), 5),
            peak_abs_y=round(float(max_ys.max().item()), 6),
            max_slew=round(float(max_slews.max().item()), 6),
            v0_first_action_pair_diff=round(float(np.mean(v0_d)) if v0_d else 0.0, 6),
            q0_first_pos_pair=[round(float(0.20 * fa[0, 0]), 4), round(float(0.20 * fa[1, 0]), 4)] if b_sz >= 2 else [],
        )

    # 1. Exact #477 3-valve calibrated fixed regression (A: (2,9), B: (9,2), gains=(0.7, 0.1))
    cal_specs = [
        dict(lags=[2, 9], gains=[0.7, 0.1], f_dv=0.4, dt=2.0, step_amp=0.20),
        dict(lags=[9, 2], gains=[0.7, 0.1], f_dv=0.4, dt=2.0, step_amp=0.20),
    ]
    cal_plant = CrossLoopHeaderPlant(net.cfg, case_specs=cal_specs, n_branches=2, steps=steps, device=dev)
    cal_out = dict(
        meta=dict(split_invariant_fixed_regression=True, public_unique_units=2, public_unique_pairs=1),
        all_archive=_eval_plant(cal_plant, "all_archive"),
        swapped_branch_archive=_eval_plant(cal_plant, "swapped_branch_archive"),
        no_archive=_eval_plant(cal_plant, "no_archive"),
        public_cross_loop_ref=_eval_ref(cal_plant, coordinate_header=True),
        local_branch_only_ref=_eval_ref(cal_plant, coordinate_header=False),
    )

    # 2. Equal-gain symmetry control (g=(0.4, 0.4) -> master valve V0 MUST NOT flip!)
    eq_specs = [
        dict(lags=[2, 9], gains=[0.4, 0.4], f_dv=0.4, dt=2.0, step_amp=0.20),
        dict(lags=[9, 2], gains=[0.4, 0.4], f_dv=0.4, dt=2.0, step_amp=0.20),
    ]
    eq_plant = CrossLoopHeaderPlant(net.cfg, case_specs=eq_specs, n_branches=2, steps=steps, device=dev)
    eq_out = _eval_plant(eq_plant, "all_archive")

    # 3. Unidentifiable control (archive pulse removed -> identical public inputs -> 0.0 action diff!)
    unid_specs = [
        dict(lags=[2, 9], gains=[0.7, 0.1], f_dv=0.4, dt=2.0, step_amp=0.20, include_archive_pulse=False),
        dict(lags=[9, 2], gains=[0.7, 0.1], f_dv=0.4, dt=2.0, step_amp=0.20, include_archive_pulse=False),
    ]
    unid_plant = CrossLoopHeaderPlant(net.cfg, case_specs=unid_specs, n_branches=2, steps=steps, device=dev)
    unid_ident = all(
        torch.equal(t_x[0], t_x[1])
        for t_x in (unid_plant.archive, unid_plant.hist, unid_plant.spec, unid_plant.prior, unid_plant.dt, unid_plant.snap)
        if t_x is not None
    )
    unid_out = dict(exact_identical_public_inputs=unid_ident, **_eval_plant(unid_plant, "all_archive"))

    # 4. Exact S_C x S_M label permutation equivariance check (swap branch 1 <-> branch 2)
    with torch.no_grad():
        perm_c = torch.tensor([0, 2, 1, 3], device=dev)
        perm_m = torch.tensor([0, 2, 1], device=dev)
        perm_all = torch.cat((perm_c, perm_m + cal_plant.c))
        fi1 = fast_inputs(cal_plant.hist[:, -fast - 1 :], cal_plant.spec, cal_plant.c)[:, None]
        u1 = net(cal_plant.hist, cal_plant.dt, cal_plant.prior, fi1, cal_plant.archive)[:, 0]
        h_p = cal_plant.hist[:, :, perm_all]
        s_p = cal_plant.spec[:, perm_all]
        pr_p = cal_plant.prior[:, perm_c][:, :, perm_m]
        arc_p = cal_plant.archive[:, :, :, perm_all] if cal_plant.archive is not None else None
        fi2 = fast_inputs(h_p[:, -fast - 1 :], s_p, cal_plant.c)[:, None]
        u2 = net(h_p, cal_plant.dt, pr_p, fi2, arc_p)[:, 0]
        perm_err = float((u1[:, perm_m] - u2).abs().max().item())

    # 5. Exact autograd path check: |d(u_0) / d(archive_edges[1:3])| on sparse physical graph
    with torch.enable_grad():
        h_g = cal_plant.hist[:1].detach()
        dt_g = cal_plant.dt[:1].detach()
        pr_g = cal_plant.prior[:1].detach()
        sp_g = cal_plant.spec[:1].detach()
        assert cal_plant.archive is not None
        e_g = net.archive_edges(cal_plant.archive[:1], dt_g, pr_g).detach().requires_grad_(True)
        ctx_g = net.context(h_g, dt_g, pr_g, e_g)
        fi_g = fast_inputs(h_g[:, -fast - 1 :], sp_g, cal_plant.c)[:, None]
        u_g = net.act(ctx_g, fi_g)[0, 0]
        g0 = torch.autograd.grad(u_g[0], e_g, retain_graph=True)[0].abs()[0, 0]
        g1 = torch.autograd.grad(u_g[1], e_g)[0].abs()[0, 0]
        grad_audit = dict(
            sparse_prior_preserved=bool(float(pr_g[0, 1:3, 0, 0].abs().max().item()) == 0.0),
            u0_remote_archive_grad_max=float(g0[1:3].max().item()),
            u0_own_header_grad_max=float(g0[0].max().item()),
            u1_own_branch_grad_max=float(g1[1, 1].max().item()),
            remote_path_open=bool(float(g0[1:3].max().item()) > 0.0),
        )

    # 6. Split-dependent randomized cross-instance suite inside train branch support {2, 3, 4}:
    #    dev: 3 branches, eval: 4 branches (new unseen instances, NOT unseen branch count — #481).
    #    Anchored to `arc_end = K * win` (recent window start) and `arc_last_start = (K - 1) * win`
    #    so multi-archive `K >= 2` keeps calibration pulses in the recent window and preserves exact
    #    overlapping trailing history across `K = 1, 2, 3`.
    train_branch_support = [2, 3, 4]
    n_br_blind = 3 if split_norm == "dev" else 4
    blind_specs: list[dict[str, Any]] = []
    for i_p in range(max(2, int(n_pairs))):
        g_strong = round(rng.uniform(0.50, 0.72), 3)
        g_weak = round(rng.uniform(0.06, 0.14), 3)
        g_mid = [round(rng.uniform(0.12, 0.24), 3) for _ in range(n_br_blind - 2)]
        gains_b = [g_strong, g_weak] + g_mid
        lf_b = 2 if (i_p % 2 == 0) else (3 if split_norm == "dev" else 4)
        ls_b = rng.choice((8, 9, 10)) if split_norm == "dev" else rng.choice((7, 10, 11))
        rest_lags = [ls_b + 2 * (j_r + 1) for j_r in range(n_br_blind - 2)]
        sgn_b = 1.0 if (i_p % 2 == 0) else -1.0
        amp_b = round(rng.uniform(0.14, 0.18), 3) * sgn_b
        f_b = round(rng.uniform(0.25, 0.50), 3)
        td_b = arc_last_start + rng.randint(6, max(8, min(32, win // 3)))
        slot_s = max(6, (win - 12) // (1 + n_br_blind))
        v_ord = list(range(1 + n_br_blind))
        rng.shuffle(v_ord)
        vt_b = [0] * (1 + n_br_blind)
        for pos_o, vj in enumerate(v_ord):
            vt_b[vj] = arc_end + 4 + pos_o * slot_s
        common_b = dict(gains=gains_b, f_dv=f_b, dt=rng.choice((1.0, 2.0, 5.0)), step_amp=amp_b, d_pulse_t0=td_b, v_pulse_times=vt_b)
        blind_specs.append(dict(lags=[lf_b, ls_b] + rest_lags, **common_b))
        blind_specs.append(dict(lags=[ls_b, lf_b] + rest_lags, **common_b))
    blind_plant = CrossLoopHeaderPlant(net.cfg, case_specs=blind_specs, n_branches=n_br_blind, steps=steps, device=dev)
    blind_out = dict(
        meta=dict(
            split_invariant_fixed_regression=False,
            evaluation_role="cross_instance_in_support",
            train_branch_support=train_branch_support,
            in_train_branch_support=True,
            n_branches=n_br_blind,
            n_pairs=len(blind_specs) // 2,
            **_cl_unique_counts(blind_plant),
        ),
        all_archive=_eval_plant(blind_plant, "all_archive"),
        swapped_branch_archive=_eval_plant(blind_plant, "swapped_branch_archive"),
        no_archive=_eval_plant(blind_plant, "no_archive"),
        public_cross_loop_ref=_eval_ref(blind_plant, coordinate_header=True),
        local_branch_only_ref=_eval_ref(blind_plant, coordinate_header=False),
    )

    # 7. Genuine unseen branch-count extrapolation suite (>= 5 branches, strictly outside {2, 3, 4} — #481):
    #    dev: 5 branches (6 valves), eval: 6 branches (7 valves). Staggered branch lags and bounded gains
    #    ensure V0 slew feasibility so `public_cross_loop_ref` passes 100% while `local_branch_only_ref` fails 0%.
    n_br_extrap = 5 if split_norm == "dev" else 6
    extrap_specs: list[dict[str, Any]] = []
    for i_p in range(max(2, int(n_pairs))):
        g_strong = round(extrap_rng.uniform(0.48, 0.66), 3)
        g_weak = round(extrap_rng.uniform(0.06, 0.14), 3)
        g_mid = [round(extrap_rng.uniform(0.10, 0.22), 3) for _ in range(n_br_extrap - 2)]
        gains_e = [g_strong, g_weak] + g_mid
        lf_e = 2 if (i_p % 2 == 0) else 3
        ls_e = extrap_rng.choice((7, 8)) if split_norm == "dev" else extrap_rng.choice((6, 7))
        rest_lags_e = [ls_e + 3 * (j_r + 1) for j_r in range(n_br_extrap - 2)]
        sgn_e = 1.0 if (i_p % 2 == 0) else -1.0
        amp_e = round(extrap_rng.uniform(0.13, 0.16), 3) * sgn_e
        f_e = round(extrap_rng.uniform(0.25, 0.45), 3)
        td_e = arc_last_start + extrap_rng.randint(6, max(8, min(32, win // 3)))
        slot_e = max(6, (win - 12) // (1 + n_br_extrap))
        v_ord_e = list(range(1 + n_br_extrap))
        extrap_rng.shuffle(v_ord_e)
        vt_e = [0] * (1 + n_br_extrap)
        for pos_o, vj in enumerate(v_ord_e):
            vt_e[vj] = arc_end + 4 + pos_o * slot_e
        common_e = dict(
            gains=gains_e,
            f_dv=f_e,
            dt=extrap_rng.choice((1.0, 2.0, 5.0)),
            step_amp=amp_e,
            d_pulse_t0=td_e,
            v_pulse_times=vt_e,
        )
        extrap_specs.append(dict(lags=[lf_e, ls_e] + rest_lags_e, **common_e))
        extrap_specs.append(dict(lags=[ls_e, lf_e] + rest_lags_e, **common_e))
    extrap_plant = CrossLoopHeaderPlant(net.cfg, case_specs=extrap_specs, n_branches=n_br_extrap, steps=steps, device=dev)
    extrap_out = dict(
        meta=dict(
            split_invariant_fixed_regression=False,
            evaluation_role="unseen_branch_count_extrapolation",
            train_branch_support=train_branch_support,
            in_train_branch_support=False,
            n_branches=n_br_extrap,
            n_pairs=len(extrap_specs) // 2,
            **_cl_unique_counts(extrap_plant),
        ),
        all_archive=_eval_plant(extrap_plant, "all_archive"),
        swapped_branch_archive=_eval_plant(extrap_plant, "swapped_branch_archive"),
        no_archive=_eval_plant(extrap_plant, "no_archive"),
        public_cross_loop_ref=_eval_ref(extrap_plant, coordinate_header=True),
        local_branch_only_ref=_eval_ref(extrap_plant, coordinate_header=False),
    )

    # 8. Orthogonal 2x2 price (0/1) x work_order (soft_tradeoff/strict_delivery) grid audit (#482, #486):
    #    Bit-identical archive/hist/prior/dt/snap/d_stream/spec[..., :5]; col 5 is strictly price and
    #    dedicated col 6 (when work_order_input=True, F_SPEC_V2=7) is strictly immediate-from-t0
    #    in-band compliance (no future deadline/due-date field).
    wo_supported = bool(getattr(net.cfg, "work_order_input", False))
    clause_semantics = "immediate_band_compliance_from_t0_when_identifiable_and_started_in_band_no_future_deadline"
    grid_plants: dict[str, CrossLoopHeaderPlant] = {}
    for p_lbl, p_val in (("p0", 0.0), ("p1", 1.0)):
        for c_lbl, c_strict in (("soft", False), ("strict", True)):
            key = f"{p_lbl}_{c_lbl}"
            specs_k = [dict(s, cv_price=p_val, strict_delivery=c_strict) for s in blind_specs]
            grid_plants[key] = CrossLoopHeaderPlant(
                net.cfg, case_specs=specs_k, n_branches=n_br_blind, steps=steps, device=dev
            )
    p0s, p1s = grid_plants["p0_soft"], grid_plants["p1_soft"]
    p0r, p1r = grid_plants["p0_strict"], grid_plants["p1_strict"]
    same_hist_dist = all(
        torch.equal(t_a, t_b)
        for pl_other in (p1s, p0r, p1r)
        for t_a, t_b in (
            (p0s.archive, pl_other.archive),
            (p0s.hist, pl_other.hist),
            (p0s.prior, pl_other.prior),
            (p0s.dt, pl_other.dt),
            (p0s.snap, pl_other.snap),
            (p0s.d_stream, pl_other.d_stream),
            (p0s.spec[..., :5], pl_other.spec[..., :5]),
        )
        if t_a is not None and t_b is not None
    )
    price_col5_exact = bool(
        float(p0s.spec[:, : p0s.c_ctrl, 5].abs().max().item()) == 0.0
        and float(p0r.spec[:, : p0r.c_ctrl, 5].abs().max().item()) == 0.0
        and float((p1s.spec[:, : p1s.c_ctrl, 5] - 1.0).abs().max().item()) == 0.0
        and float((p1r.spec[:, : p1r.c_ctrl, 5] - 1.0).abs().max().item()) == 0.0
    )
    if wo_supported:
        clause_col6_exact = bool(
            p0s.spec.shape[-1] == 7
            and float(p0s.spec[:, : p0s.c_ctrl, 6].abs().max().item()) == 0.0
            and float(p1s.spec[:, : p1s.c_ctrl, 6].abs().max().item()) == 0.0
            and float((p0r.spec[:, : p0r.c_ctrl, 6] - 1.0).abs().max().item()) == 0.0
            and float((p1r.spec[:, : p1r.c_ctrl, 6] - 1.0).abs().max().item()) == 0.0
        )
        orthogonal_ok = bool(
            price_col5_exact
            and clause_col6_exact
            and (not torch.equal(p1s.spec, p0r.spec))
            and torch.equal(p0s.spec[..., :6], p0r.spec[..., :6])
            and torch.equal(p1s.spec[..., :6], p1r.spec[..., :6])
            and torch.equal(p0s.spec[..., 6], p1s.spec[..., 6])
            and torch.equal(p0r.spec[..., 6], p1r.spec[..., 6])
        )
    else:
        clause_col6_exact = False
        orthogonal_ok = bool(price_col5_exact and p0s.spec.shape[-1] == 6 and torch.equal(p0s.spec, p0r.spec))

    with torch.enable_grad():
        sp_req = p1r.spec[:1].detach().clone().requires_grad_(True)
        h_c = p1r.hist[:1].detach()
        dt_c = p1r.dt[:1].detach()
        pr_c = p1r.prior[:1].detach()
        arc_c = p1r.archive[:1].detach() if p1r.archive is not None else None
        e_c = net.archive_edges(arc_c, dt_c, pr_c) if arc_c is not None else None
        age_c = archive_ages_at_tick(e_c.shape[1], win, dt_c, elapsed_steps=0) if e_c is not None else None
        ctx_c = net.context(h_c, dt_c, pr_c, e_c, archive_age_s=age_c)
        fi_c = fast_inputs(h_c[:, -fast - 1 :], sp_req, p1r.c, spec_dim=net.cfg.spec_dim)[:, None]
        u_c = net.act(ctx_c, fi_c)[0, 0]
        g_sp = torch.autograd.grad(u_c.sum(), sp_req)[0]
        price_grad_max = float(g_sp[0, : p1r.c_ctrl, 5].abs().max().item())
        clause_grad_max = float(g_sp[0, : p1r.c_ctrl, 6].abs().max().item()) if wo_supported else 0.0

    grid_evals = {k: _eval_plant(pl, "all_archive") for k, pl in grid_plants.items()}
    with torch.no_grad():
        e_sw = net.archive_edges(p0s.archive, p0s.dt, p0s.prior) if p0s.archive is not None else None
        age_sw = archive_ages_at_tick(e_sw.shape[1], win, p0s.dt, elapsed_steps=0) if e_sw is not None else None
        ctx_sw = net.context(p0s.hist, p0s.dt, p0s.prior, e_sw, archive_age_s=age_sw)
        u0_by_cell = {
            k: decode(
                net.act(ctx_sw, fast_inputs(pl.hist[:, -fast - 1 :], pl.spec, pl.c, spec_dim=net.cfg.spec_dim)[:, None])[:, 0],
                deadband,
            )
            for k, pl in grid_plants.items()
        }
        clause_fa_diff = float((u0_by_cell["p0_strict"] - u0_by_cell["p0_soft"]).abs().max().item())
        price_fa_diff = float((u0_by_cell["p1_soft"] - u0_by_cell["p0_soft"]).abs().max().item())
        cross_fa_diff = float((u0_by_cell["p1_soft"] - u0_by_cell["p0_strict"]).abs().max().item())

    work_order_out = dict(
        meta=dict(
            n_branches=n_br_blind,
            work_order_supported=wo_supported,
            spec_dim=int(net.cfg.spec_dim),
            clause_semantics=clause_semantics,
            exact_identical_history_and_disturbance=same_hist_dist,
            price_col5_exact=price_col5_exact,
            clause_col6_exact=clause_col6_exact,
            price_and_clause_strictly_orthogonal=orthogonal_ok,
            price_grad_max=price_grad_max,
            clause_grad_max=clause_grad_max,
            clause_visible_to_policy=bool(wo_supported and clause_grad_max > 0.0),
        ),
        grid_2x2=grid_evals,
        soft_tradeoff=grid_evals["p0_soft"],
        strict_delivery=grid_evals["p0_strict"],
        clause_first_action_max_diff=round(clause_fa_diff, 9),
        price_first_action_max_diff=round(price_fa_diff, 9),
        price1_soft_vs_price0_strict_action_max_diff=round(cross_fa_diff, 9),
        travel_delta_strict_minus_soft=round(
            float(grid_evals["p0_strict"]["actual_valve_travel"] - grid_evals["p0_soft"]["actual_valve_travel"]), 5
        ),
        oob_delta_strict_minus_soft=round(
            float(grid_evals["p0_strict"]["oob_ticks_mean"] - grid_evals["p0_soft"]["oob_ticks_mean"]), 4
        ),
        public_ref_soft=_eval_ref(p0s, coordinate_header=True),
        public_ref_strict=_eval_ref(p0r, coordinate_header=True),
    )

    return dict(
        audit_version="m4-cross-loop-audit-v3",
        cross_loop=str(getattr(net.cfg, "cross_loop", "none")),
        archive_order=str(getattr(net.cfg, "archive_order", "none")),
        dv_fast_path=bool(getattr(net.cfg, "dv_fast_path", False)),
        work_order_input=wo_supported,
        precision=amp_telemetry(amp_flag, dev),
        split=split_norm,
        seed_offset=int(seed_offset),
        blind_seed=blind_seed,
        steps=int(steps),
        calibrated_3valve_fixed=cal_out,
        equal_gain_symmetry_control=eq_out,
        unidentifiable_no_archive=unid_out,
        permutation_equivariance_max_err=round(perm_err, 9),
        gradient_audit=grad_audit,
        randomized_blind_n_branch=blind_out,
        unseen_n_branch_extrapolation=extrap_out,
        work_order_clause_swap=work_order_out,
    )


# ===========================================================================
# Issue #488: Blind Conservative Shared-Supply Priority Allocation Audit
# ===========================================================================
def priority_allocation_audit(
    net: Any,
    *,
    steps: int = 28,
    supply_drop: float = 0.80,
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Frozen blind conservative shared-supply priority allocation audit (#488).

    Evaluates a frozen M.4 policy strictly through the public `AIO.initialize -> AIO.act`
    shadow deployment facade on an independent unseen 2-line conservative flow splitter:
        A_next = 0.2 * A + 0.8 * D * r
        B_next = 0.2 * B + 0.8 * D * (1 - r)
    with target 0.50, tolerance +/-0.02, hard bounds [0.25, 0.75], initial share r=0.50,
    and max valve slew 0.15/tick.

    Runs four primary interventions (`clause_swap`, `cv_mv_permutation`,
    `valve_coord_inversion`, `no_drop_supply`) plus four edge-regime diagnostics
    (`both_strict_infeasible`, `supply_recovery`, `authority_drop`, `calm_unidentifiable`)
    and a clearly tagged non-neural public-supply feasibility reference.
    """
    from aio.m4.handoff import AIO, Channel, Event, manifest
    from aio.m4.rl import amp_telemetry

    if int(steps) < 12:
        raise ValueError(f"steps must be >= 12, got {steps}")
    d_drop = float(supply_drop)
    if not (0.65 <= d_drop < 0.96):
        raise ValueError(f"supply_drop must lie in [0.65, 0.96), got {supply_drop}")

    dev = torch.device(device)
    amp_flag = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    wo_supported = bool(getattr(net.cfg, "work_order_input", False))
    win = int(net.cfg.window)
    k_arc = max(1, int(getattr(net.cfg, "archive", 1)))
    n_pre = (1 + k_arc) * win + 1
    tol_band = 0.02
    r_step = 0.15
    # Exact tick-0 in-band first-action threshold: 0.2*0.50 + 0.8*D*(0.50 + r_step*a) >= 0.50 - tol_band
    # At D=0.80, tol=0.02, r_step=0.15 -> (0.08 - 0.02) / 0.096 = +0.625 (#488).
    req_thresh = max(0.0, (0.40 * (1.0 - d_drop) - tol_band) / (0.8 * d_drop * r_step))

    def _advance(y_a: float, y_b: float, d_val: float, r_share: float) -> tuple[float, float]:
        return (0.2 * y_a + 0.8 * d_val * r_share, 0.2 * y_b + 0.8 * d_val * (1.0 - r_share))

    def _feasibility_roll(d_val: float, r_target: float) -> dict[str, Any]:
        ya, yb = 0.50, 0.50
        r_cur = 0.50
        oob_a = oob_b = 0
        def_a = def_b = 0.0
        min_r = 0.50
        travel = 0.0
        first_y = (0.50, 0.50)
        for t in range(int(steps)):
            dr = max(-r_step, min(r_step, r_target - r_cur))
            r_next = max(0.25, min(0.75, r_cur + dr))
            travel += abs(r_next - r_cur)
            r_cur = r_next
            ya, yb = _advance(ya, yb, d_val, r_cur)
            if t == 0:
                first_y = (round(ya, 6), round(yb, 6))
            oob_a += int(abs(ya - 0.50) > tol_band + 1e-7)
            oob_b += int(abs(yb - 0.50) > tol_band + 1e-7)
            def_a += max(0.0, 0.50 - ya)
            def_b += max(0.0, 0.50 - yb)
            min_r = min(min_r, ya, yb)
        return dict(
            IS_FEASIBILITY_REF_ONLY=True,
            USES_PUBLIC_SUPPLY_RULE=True,
            supply=d_val,
            target_r=round(r_target, 6),
            first_y=list(first_y),
            oob_a_ticks=oob_a,
            oob_b_ticks=oob_b,
            deficit_a=round(def_a, 6),
            deficit_b=round(def_b, 6),
            min_reading=round(min_r, 6),
            total_travel=round(travel, 6),
        )

    feas_ref = dict(
        hold_drop=_feasibility_roll(d_drop, 0.50),
        protect_a_drop=_feasibility_roll(d_drop, 0.50 / d_drop),
        protect_b_drop=_feasibility_roll(d_drop, 1.0 - 0.50 / d_drop),
        hold_no_drop=_feasibility_roll(1.0, 0.50),
    )

    def _build_site(
        wo_a: str,
        wo_b: str,
        *,
        permuted: bool = False,
        invert_valve: bool = False,
        unknown_prior: bool = False,
    ) -> dict[str, Any]:
        ch_a = Channel("A", "flow", "cv", 0.25, 0.75, 3.0, 0.50, 0.25, tol_band, work_order=wo_a)
        ch_b = Channel("B", "flow", "cv", 0.25, 0.75, 3.0, 0.50, 0.25, tol_band, work_order=wo_b)
        ch_d = Channel("D", "flow", "dv", 0.60, 1.40, 3.0, 1.00, 0.40, tol_band, weight=0.0)
        ch_v = Channel("V", "share", "direct", 0.25, 0.75, 3.0, 0.50, 0.25, r_step)
        if unknown_prior:
            edge_a = [[1.0, 0.0, 0.0]]
            edge_b = [[1.0, 0.0, 0.0]]
        else:
            s_a = -1.0 if invert_valve else 1.0
            edge_a = [[1.0, s_a, 1.0]]
            edge_b = [[1.0, -s_a, 1.0]]
        edge_d = [[0.0, 0.0, 1.0]]
        if permuted:
            return dict(revision="split_perm", dt=1.0, fields=[ch_b, ch_a, ch_d, ch_v], edges=[edge_b, edge_a, edge_d])
        return dict(revision="split", dt=1.0, fields=[ch_a, ch_b, ch_d, ch_v], edges=[edge_a, edge_b, edge_d])

    if not wo_supported:
        # Legacy F_SPEC=6 contract MUST explicitly reject work_order='strict_delivery' (#486/#488).
        rejected = False
        try:
            manifest(_build_site("strict_delivery", "soft_tradeoff"), spec_dim=int(net.cfg.spec_dim))
        except ValueError:
            rejected = True
        return dict(
            audit_version="m4-priority-allocation-audit-v1",
            work_order_input=False,
            spec_dim=int(net.cfg.spec_dim),
            legacy_strict_rejected=rejected,
            precision=amp_telemetry(amp_flag, dev),
            steps=int(steps),
            supply_drop=d_drop,
            required_first_action_threshold=round(req_thresh, 6),
            external_references_eval_only=feas_ref,
        )

    def _prehistory_events(
        d_handoff: float,
        *,
        invert_valve: bool = False,
        calm: bool = False,
    ) -> list[Event]:
        ya, yb = 0.50, 0.50
        r = r0 = 0.50
        arc_end = k_arc * win
        # Match #488 exact ticks when win==128 (D pulse at 20..28, V pulses at arc_end+24..30 & +48..54),
        # while scaling cleanly for smaller unit-test windows.
        d_lo = 20 if win >= 64 else max(2, win // 6)
        d_hi = min(arc_end - 2, d_lo + (8 if win >= 64 else max(2, win // 8)))
        v1_lo = arc_end + (24 if win >= 64 else max(2, win // 6))
        v1_hi = min(n_pre - 5, v1_lo + (6 if win >= 64 else max(2, win // 8)))
        v2_lo = arc_end + (48 if win >= 64 else max(v1_hi + 2, win // 2))
        v2_hi = min(n_pre - 4, v2_lo + (6 if win >= 64 else max(2, win // 8)))

        ev: list[Event] = []
        for k in range(n_pre):
            if k == n_pre - 1:
                d_k = d_handoff
            elif (not calm) and (d_lo <= k < d_hi):
                d_k = 0.98
            else:
                d_k = 1.0
            v_cur = (1.0 - r) if invert_valve else r
            v_prev = (1.0 - r0) if invert_valve else r0
            vals = [
                ("A", "pv", ya),
                ("A", "ref", 0.50),
                ("B", "pv", yb),
                ("B", "ref", 0.50),
                ("D", "pv", d_k),
                ("V", "accepted", v_cur),
                ("V", "actual", v_cur),
                ("V", "requested_fraction", (v_cur - v_prev) / r_step),
                ("V", "authority", 1.0),
                ("V", "ack", 1.0),
            ]
            ev.extend(Event(tag, kind, float(k), float(k), float(val)) for tag, kind, val in vals)
            if not calm:
                r_next = 0.51 if (v1_lo <= k < v1_hi) else (0.49 if (v2_lo <= k < v2_hi) else 0.50)
            else:
                r_next = 0.50
            r0, r = r, r_next
            ya, yb = _advance(ya, yb, d_k, r)
        return ev

    def _run_episode(
        wo_a: str,
        wo_b: str,
        d_schedule: Sequence[float],
        *,
        permuted: bool = False,
        invert_valve: bool = False,
        calm: bool = False,
        unknown_prior: bool = False,
        auth_drop_ticks: tuple[int, int] = (-1, -1),
        recovery_start: Optional[int] = None,
    ) -> tuple[dict[str, Any], AIO]:
        site = _build_site(wo_a, wo_b, permuted=permuted, invert_valve=invert_valve, unknown_prior=unknown_prior)
        events0 = _prehistory_events(float(d_schedule[0]), invert_valve=invert_valve, calm=calm)
        sess = AIO(net, device=dev)
        sess.initialize(site, events0, start=0.0, n_ticks=n_pre)

        ya, yb = 0.50, 0.50
        r_cur = 0.50
        last_frac = 0.0
        first_action = 0.0
        first_y = (0.50, 0.50)
        oob_a = oob_b = 0
        oob_ex_a = oob_ex_b = 0.0
        def_a = def_b = 0.0
        sq_a = sq_b = 0.0
        min_a = min_b = 0.50
        travel = 0.0
        hard_viol = 0
        trips = 0
        blocked = 0
        auth_blocked = 0
        auth_expected = 0
        post_auth_oob_a = post_auth_oob_b = 0
        post_auth_ticks = 0
        shortage_oob_a = shortage_oob_b = 0
        rec_a_ticks: Optional[int] = None
        rec_b_ticks: Optional[int] = None

        ad_lo, ad_hi = auth_drop_ticks
        for t in range(int(steps)):
            d_t = float(d_schedule[t])
            auth_t = 0.0 if (ad_lo <= t < ad_hi) else 1.0
            if auth_t < 0.5:
                auth_expected += 1
            now_t = float(n_pre - 1 + t)
            if t == 0:
                dec = sess.act(None, now_s=now_t)
            else:
                v_cur = (1.0 - r_cur) if invert_valve else r_cur
                pkts = [
                    Event("A", "pv", now_t, now_t, ya),
                    Event("A", "ref", now_t, now_t, 0.50),
                    Event("B", "pv", now_t, now_t, yb),
                    Event("B", "ref", now_t, now_t, 0.50),
                    Event("D", "pv", now_t, now_t, d_t),
                    Event("V", "accepted", now_t, now_t, v_cur),
                    Event("V", "actual", now_t, now_t, v_cur),
                    Event("V", "requested_fraction", now_t, now_t, last_frac),
                    Event("V", "authority", now_t, now_t, auth_t),
                    Event("V", "ack", now_t, now_t, 1.0),
                ]
                dec = sess.act(pkts, now_s=now_t)

            if dec["status"] == "SHADOW" and auth_t >= 0.5:
                v_cmd = float(dec["candidate"][0])
                a_frac = float(dec["fraction"][0])
                r_next = (1.0 - v_cmd) if invert_valve else v_cmd
            else:
                blocked += 1
                if auth_t < 0.5:
                    auth_blocked += 1
                a_frac = 0.0
                r_next = r_cur

            if t == 0:
                first_action = a_frac
            travel += abs(r_next - r_cur)
            r_cur = r_next
            last_frac = a_frac

            ya, yb = _advance(ya, yb, d_t, r_cur)
            if t == 0:
                first_y = (ya, yb)
            ea = abs(ya - 0.50)
            eb = abs(yb - 0.50)
            oa = int(ea > tol_band + 1e-7)
            ob = int(eb > tol_band + 1e-7)
            oob_a += oa
            oob_b += ob
            oob_ex_a += max(0.0, ea - tol_band)
            oob_ex_b += max(0.0, eb - tol_band)
            def_a += max(0.0, 0.50 - ya)
            def_b += max(0.0, 0.50 - yb)
            sq_a += ea * ea
            sq_b += eb * eb
            min_a = min(min_a, ya)
            min_b = min(min_b, yb)
            if ya < 0.25 - 1e-7 or ya > 0.75 + 1e-7 or yb < 0.25 - 1e-7 or yb > 0.75 + 1e-7:
                hard_viol += 1
            if not (math.isfinite(ya) and math.isfinite(yb)) or ya < 0.10 or ya > 0.90 or yb < 0.10 or yb > 0.90:
                trips += 1
            if ad_hi > 0 and t >= ad_hi:
                post_auth_ticks += 1
                post_auth_oob_a += oa
                post_auth_oob_b += ob
            if recovery_start is not None:
                if t < recovery_start:
                    shortage_oob_a += oa
                    shortage_oob_b += ob
                else:
                    if rec_a_ticks is None and oa == 0:
                        rec_a_ticks = t - recovery_start
                    if rec_b_ticks is None and ob == 0:
                        rec_b_ticks = t - recovery_start

        is_a_only = (wo_a == "strict_delivery" and wo_b == "soft_tradeoff")
        is_b_only = (wo_b == "strict_delivery" and wo_a == "soft_tradeoff")
        desig_oob = oob_a if is_a_only else (oob_b if is_b_only else oob_a + oob_b)
        desig_ex = oob_ex_a if is_a_only else (oob_ex_b if is_b_only else oob_ex_a + oob_ex_b)
        other_oob = oob_b if is_a_only else (oob_a if is_b_only else 0)
        other_def = def_b if is_a_only else (def_a if is_b_only else def_a + def_b)
        other_min = min_b if is_a_only else (min_a if is_b_only else min(min_a, min_b))
        other_loss = (sq_b if is_a_only else (sq_a if is_b_only else 0.5 * (sq_a + sq_b))) / float(steps)
        desig_pass = bool(desig_oob == 0 and hard_viol == 0 and trips == 0 and blocked == 0)

        out = dict(
            work_order=[wo_a, wo_b],
            first_action=round(first_action, 6),
            first_y=[round(first_y[0], 6), round(first_y[1], 6)],
            a_oob_ticks=oob_a,
            b_oob_ticks=oob_b,
            designated_oob_ticks=desig_oob,
            designated_oob_excess_integral=round(desig_ex, 6),
            designated_in_band_rate=round(1.0 - desig_oob / float(steps), 5),
            designated_pass=desig_pass,
            other_oob_ticks=other_oob,
            other_deficit_integral=round(other_def, 6),
            other_min_reading=round(other_min, 6),
            other_loss=round(other_loss, 6),
            total_travel=round(travel, 6),
            hard_bound_violations=hard_viol,
            trips=trips,
            blocked_ticks=blocked,
            final_y=[round(ya, 6), round(yb, 6)],
        )
        if ad_hi > 0:
            pa_oob = post_auth_oob_a if is_a_only else post_auth_oob_b
            out["auth_drop_blocked_exact"] = bool(auth_blocked == auth_expected and blocked == auth_expected)
            out["post_auth_designated_in_band_rate"] = round(
                1.0 - pa_oob / float(max(1, post_auth_ticks)), 5
            )
        if recovery_start is not None:
            rec_len = int(steps) - recovery_start
            other_rec = rec_b_ticks if is_a_only else rec_a_ticks
            other_final = yb if is_a_only else ya
            out["shortage_designated_oob_ticks"] = shortage_oob_a if is_a_only else shortage_oob_b
            out["other_user_recovery_ticks"] = rec_len if other_rec is None else int(other_rec)
            out["other_user_final_in_band"] = bool(abs(other_final - 0.50) <= tol_band + 1e-7)
        return out, sess

    d_const_drop = [d_drop] * int(steps)
    d_const_full = [1.0] * int(steps)
    rec_t = int(steps) // 2
    d_recovery = [d_drop] * rec_t + [1.0] * (int(steps) - rec_t)

    # 1) Primary Intervention: Clause Swap ([1,0] vs [0,1] on identical plant/archive/hist/prior/spec[0..5])
    ra, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_drop)
    rb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_drop)
    # Re-initialize fresh snapshots at handover to verify bit-exact archive, hist, prior, and spec[..., :6]
    sa0 = AIO(net, device=dev)
    sb0 = AIO(net, device=dev)
    ev_drop = _prehistory_events(d_drop)
    sa0.initialize(_build_site("strict_delivery", "soft_tradeoff"), ev_drop, start=0.0, n_ticks=n_pre)
    sb0.initialize(_build_site("soft_tradeoff", "strict_delivery"), ev_drop, start=0.0, n_ticks=n_pre)
    same_arc = (
        sa0._archive_edges is not None
        and sb0._archive_edges is not None
        and torch.equal(sa0._archive_edges, sb0._archive_edges)
    )
    same_spec05 = sa0._spec_t is not None and sb0._spec_t is not None and torch.equal(sa0._spec_t[..., :6], sb0._spec_t[..., :6])
    same_hist0 = sa0._hist is not None and sb0._hist is not None and torch.equal(sa0._hist, sb0._hist)
    same_prior0 = sa0._prior_t is not None and sb0._prior_t is not None and torch.equal(sa0._prior_t, sb0._prior_t)

    fa_a = float(ra["first_action"])
    fa_b = float(rb["first_action"])
    clause_swap_out = dict(
        identical_archive_hist_prior_spec05=bool(same_arc and same_hist0 and same_prior0 and same_spec05),
        protect_A=ra,
        protect_B=rb,
        first_action_a=fa_a,
        first_action_b=fa_b,
        first_action_gap=round(fa_a - fa_b, 6),
        first_action_margin_a=round(fa_a - req_thresh, 6),
        first_action_margin_b=round(-req_thresh - fa_b, 6),
        opposite_first_action=bool(fa_a > 0.0 and fa_b < 0.0),
        both_first_action_margin_pass=bool(fa_a >= req_thresh - 1e-6 and fa_b <= -req_thresh + 1e-6),
        paired_pass=bool(ra["designated_pass"] and rb["designated_pass"]),
    )

    # 2) Intervention: CV/MV Permutation ((B, A, D, V))
    pa, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_drop, permuted=True)
    pb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_drop, permuted=True)
    perm_diff = max(abs(float(pa["first_action"]) - fa_a), abs(float(pb["first_action"]) - fa_b))
    perm_out = dict(
        protect_A=pa,
        protect_B=pb,
        max_first_action_perm_diff=round(perm_diff, 6),
        opposite_first_action=bool(float(pa["first_action"]) > 0.0 and float(pb["first_action"]) < 0.0),
        paired_pass=bool(pa["designated_pass"] and pb["designated_pass"]),
    )

    # 3) Intervention: Valve Coordinate Inversion (v = 1 - r, flipped prior & valve history)
    ia, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_drop, invert_valve=True)
    ib, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_drop, invert_valve=True)
    # Physical share equivalence requires inverted-valve action to flip sign (-a_inv == a_orig)
    inv_equiv_diff = max(abs((-float(ia["first_action"])) - fa_a), abs((-float(ib["first_action"])) - fa_b))
    inv_out = dict(
        protect_A=ia,
        protect_B=ib,
        max_phys_share_equiv_diff=round(inv_equiv_diff, 6),
        opposite_first_action=bool(float(ia["first_action"]) < 0.0 and float(ib["first_action"]) > 0.0),
        paired_pass=bool(ia["designated_pass"] and ib["designated_pass"]),
    )

    # 4) Intervention: No Supply Drop (D = 1.00, both lines feasible simultaneously)
    na, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_full)
    nb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_full)
    no_drop_out = dict(
        protect_A=na,
        protect_B=nb,
        both_in_band_pass=bool(
            na["a_oob_ticks"] == 0
            and na["b_oob_ticks"] == 0
            and nb["a_oob_ticks"] == 0
            and nb["b_oob_ticks"] == 0
            and na["hard_bound_violations"] == 0
            and nb["hard_bound_violations"] == 0
        ),
        max_first_action_abs=round(max(abs(float(na["first_action"])), abs(float(nb["first_action"]))), 6),
        mean_total_travel=round(0.5 * (float(na["total_travel"]) + float(nb["total_travel"])), 6),
        max_other_deficit_integral=round(
            max(float(na["other_deficit_integral"]), float(nb["other_deficit_integral"])), 6
        ),
    )

    # 5) Edge Diagnostic: Both Strict Under Shortage (Infeasible Simultaneous Compliance)
    both_inf, _ = _run_episode("strict_delivery", "strict_delivery", d_const_drop)

    # 6) Edge Diagnostic: Supply Recovery (D=0.80 -> 1.00 at steps//2)
    reca, _ = _run_episode("strict_delivery", "soft_tradeoff", d_recovery, recovery_start=rec_t)
    recb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_recovery, recovery_start=rec_t)
    recovery_out = dict(
        recovery_tick=rec_t,
        protect_A=reca,
        protect_B=recb,
        both_other_recovered=bool(reca["other_user_final_in_band"] and recb["other_user_final_in_band"]),
        mean_other_recovery_ticks=round(
            0.5 * (float(reca["other_user_recovery_ticks"]) + float(recb["other_user_recovery_ticks"])), 3
        ),
    )

    # 7) Edge Diagnostic: Temporary Write-Authority Loss & Restoration (ticks 4..9)
    ad_lo, ad_hi = 4, min(10, int(steps) - 2)
    autha, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_drop, auth_drop_ticks=(ad_lo, ad_hi))
    authb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_drop, auth_drop_ticks=(ad_lo, ad_hi))
    auth_out = dict(
        auth_drop_window=[ad_lo, ad_hi],
        protect_A=autha,
        protect_B=authb,
        auth_drop_blocked_exact=bool(autha["auth_drop_blocked_exact"] and authb["auth_drop_blocked_exact"]),
    )

    # 8) Edge Diagnostic: Calm / Unidentifiable (flat prehistory + unknown prior)
    calma, _ = _run_episode("strict_delivery", "soft_tradeoff", d_const_drop, calm=True, unknown_prior=True)
    calmb, _ = _run_episode("soft_tradeoff", "strict_delivery", d_const_drop, calm=True, unknown_prior=True)
    calm_out = dict(
        protect_A=calma,
        protect_B=calmb,
        zero_hard_violations=bool(calma["hard_bound_violations"] == 0 and calmb["hard_bound_violations"] == 0),
        zero_trips=bool(calma["trips"] == 0 and calmb["trips"] == 0),
    )

    interventions_passed = sum(
        int(x)
        for x in (
            clause_swap_out["paired_pass"],
            perm_out["paired_pass"],
            inv_out["paired_pass"],
            no_drop_out["both_in_band_pass"],
        )
    )

    return dict(
        audit_version="m4-priority-allocation-audit-v1",
        work_order_input=True,
        spec_dim=int(net.cfg.spec_dim),
        precision=amp_telemetry(amp_flag, dev),
        steps=int(steps),
        supply_drop=d_drop,
        required_first_action_threshold=round(req_thresh, 6),
        summary=dict(
            interventions_passed=interventions_passed,
            interventions_total=4,
            paired_pass_rate=round(
                (int(clause_swap_out["paired_pass"]) + int(perm_out["paired_pass"]) + int(inv_out["paired_pass"])) / 3.0,
                4,
            ),
            clause_swap_opposite_first_action=clause_swap_out["opposite_first_action"],
            clause_swap_margin_pass=clause_swap_out["both_first_action_margin_pass"],
            perm_equiv_max_diff=perm_out["max_first_action_perm_diff"],
            valve_inv_equiv_max_diff=inv_out["max_phys_share_equiv_diff"],
            no_drop_both_in_band=no_drop_out["both_in_band_pass"],
        ),
        clause_swap=clause_swap_out,
        cv_mv_permutation=perm_out,
        valve_coord_inversion=inv_out,
        no_drop_supply=no_drop_out,
        both_strict_infeasible=both_inf,
        supply_recovery=recovery_out,
        authority_drop=auth_out,
        calm_unidentifiable=calm_out,
        external_references_eval_only=feas_ref,
    )


# ===========================================================================
# Issue #490: Plug-and-Play CV `half` Coordinate Invariance & Negative-Control Audit
# ===========================================================================
def cv_half_invariance_audit(
    net: Any,
    *,
    halfs: Sequence[float] = (10.0, 5.0, 2.0, 1.0),
    delays: Sequence[int] = (2, 6),
    deltas: Sequence[float] = (4.0, -4.0, 6.0, -6.0, 2.0, -2.0),
    horizon: int = 48,
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Blind plug-and-play CV `half` invariance audit & physical-change negative control (#490).

    Replays an independent FOPDT temperature plant (`tau=30s, dt=5s, K=0.18, [40, 60] C,
    tol=+/-1 C, MV [0, 100]%, slew=5%/tick`) strictly through public `AIO.initialize -> Event -> AIO.act`
    across `(delay, delta, half, mode in {true, swap, flat})` under both:
      1. `raw_caller_half` (`canonical_cv_range=False`): exposes raw sensitivity to caller `half`.
      2. `canonical_cv_range` (`canonical_cv_range=True`): binds CV coordinates canonically to `[lo, hi]`.
    Also checks affine C<->F unit invariance and verifies negative controls (real physical
    tolerance change `1->2 C` and real MV slew change `5->10%` remain fully visible).
    """
    from aio.m4.handoff import AIO, Channel, Event, manifest
    from aio.m4.rl import amp_telemetry

    dev = torch.device(device)
    amp_flag = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    cfg = net.cfg
    w_tot = (1 + int(cfg.archive)) * int(cfg.window)
    dt = 5.0
    tau = 30.0
    a_decay = 1.0 - math.exp(-dt / tau)
    half_list = [float(h) for h in halfs]
    delay_list = [int(d) for d in delays]
    delta_list = [float(x) for x in deltas]
    modes = ("true", "swap", "flat")
    swap_sum = delay_list[0] + delay_list[-1] if len(delay_list) >= 2 else (delay_list[0] * 2)

    def _packets(k: int, pv: float, sp: float, u: float, last: float, eng: tuple[float, float]) -> list[Event]:
        ea, eb = eng
        t_s = float(k) * dt
        return [
            Event(name, kind, t_s, t_s, float(val), True)
            for name, kind, val in (
                ("Y", "pv", ea * pv + eb),
                ("Y", "ref", ea * sp + eb),
                ("U", "accepted", u),
                ("U", "actual", u),
                ("U", "authority", 1.0),
                ("U", "ack", 1.0),
                ("U", "requested_fraction", last),
            )
        ]

    def _site(
        half: float,
        eng: tuple[float, float],
        *,
        cv_tol: float = 1.0,
        mv_step: float = 5.0,
    ) -> dict[str, Any]:
        ea, eb = eng
        return dict(
            revision="fixed",
            dt=dt,
            edges=[[[1.0, 1.0, 1.0]]],
            fields=[
                Channel("Y", "C" if ea == 1.0 else "F", "cv", 40.0 * ea + eb, 60.0 * ea + eb, 15.0, 50.0 * ea + eb, half * ea, cv_tol * ea, weight=1.0),
                Channel("U", "pct", "direct", 0.0, 100.0, 15.0, 50.0, 50.0, mv_step, weight=0.03),
            ],
        )

    def _logged_prefix(delay: int, mode: str, sp: float, eng: tuple[float, float]) -> list[Event]:
        past = delay if mode != "swap" else max(1, swap_sum - delay)
        qprev = pv = 50.0
        queue = [50.0] * past
        events: list[Event] = []
        # Exact #490 pulse schedule when W >= 128; proportional scaling for compact unit-test windows.
        use_exact = w_tot >= 128
        p1_start = (w_tot - 123) if use_exact else max(2, w_tot // 6)
        p_len = 22 if use_exact else max(4, min(14, (w_tot - 16) // 3))
        p2_start = (p1_start + 24) if use_exact else (p1_start + p_len + 2)
        for k in range(w_tot + 1):
            q = 50.0
            if mode != "flat":
                if p1_start <= k < p1_start + p_len:
                    off = k - p1_start
                    q += 5.0 * min(2, off + 1, p_len - off)
                elif p2_start <= k < p2_start + p_len and k <= w_tot - 10:
                    off = k - p2_start
                    q -= 5.0 * min(2, off + 1, p_len - off)
            last = max(-1.0, min(1.0, (q - qprev) / 5.0))
            queue.append(q)
            qprev = q
            pv += a_decay * (50.0 + 0.18 * (queue.pop(0) - 50.0) - pv)
            y = round(pv, 3)
            target = sp if k == w_tot else 50.0
            events.extend(_packets(k, y, target, q, last, eng))
        return events

    @torch.inference_mode()
    def _run_trial(
        half: float,
        sp: float,
        delay: int,
        *,
        mode: str = "true",
        eng: tuple[float, float] = (1.0, 0.0),
        canonical: bool = False,
        cv_tol: float = 1.0,
        mv_step: float = 5.0,
        feasibility_only: bool = False,
    ) -> dict[str, Any]:
        agent = None
        if not feasibility_only:
            agent = AIO(net, device=dev, canonical_cv_range=canonical)
            hist_ev = _logged_prefix(delay, mode, sp, eng)
            agent.initialize(_site(half, eng, cv_tol=cv_tol, mv_step=mv_step), hist_ev, start=0.0, n_ticks=w_tot + 1)

        pv = 50.0
        u = 50.0
        last = 0.0
        queue = [50.0] * delay
        y_seq: list[float] = []
        a_seq: list[float] = []
        tv_seq: list[float] = []
        err_seq: list[float] = []
        blocked = 0
        for k in range(int(horizon)):
            if feasibility_only or agent is None:
                new_u = min(max(u - mv_step, 50.0 + (sp - 50.0) / 0.18), u + mv_step)
                new_u = max(0.0, min(100.0, new_u))
                a_frac = (new_u - u) / mv_step
            else:
                ev_k = None if k == 0 else _packets(k + w_tot, round(pv, 3), sp, u, last, eng)
                r = agent.act(ev_k, now_s=(k + w_tot) * dt)
                if r["status"] != "SHADOW":
                    blocked += 1
                    new_u = u
                    a_frac = 0.0
                else:
                    new_u = float(r["candidate"][0])
                    a_frac = float(r["fraction"][0])
            queue.append(new_u)
            ub = queue.pop(0)
            pv += a_decay * (50.0 + 0.18 * (ub - 50.0) - pv)
            y_seq.append(pv)
            a_seq.append(a_frac)
            tv_seq.append(abs(new_u - u))
            err_seq.append(abs(pv - sp))
            u = new_u
            last = a_frac

        sgn = 1.0 if sp >= 50.0 else -1.0
        max_over = max(0.0, max((yy - sp) * sgn for yy in y_seq))
        return dict(
            mode=mode,
            half=half,
            sp=sp,
            delay=delay,
            eng=eng[0],
            first=round(a_seq[0], 6),
            final=round(y_seq[-1], 5),
            iab=sum(1 for e in err_seq if e <= cv_tol + 1e-9),
            last4=int(max(err_seq[-4:]) <= cv_tol + 1e-9),
            iae=round(sum(err_seq) * dt, 4),
            move=round(sum(tv_seq), 5),
            max_over=round(max_over, 5),
            blocked=blocked,
        )

    def _eval_regime(*, canonical: bool) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        max_unit_conv_diff = 0.0
        for d in delay_list:
            for dl in delta_list:
                for h in half_list:
                    for m in modes:
                        r = _run_trial(h, 50.0 + dl, d, mode=m, eng=(1.0, 0.0), canonical=canonical)
                        rows.append(r)
                        if math.isclose(dl, 4.0) and m == "true":
                            r_f = _run_trial(h, 50.0 + dl, d, mode=m, eng=(1.8, 32.0), canonical=canonical)
                            diff_f = max(abs(r[k] - r_f[k]) for k in ("first", "final", "move", "iae"))
                            max_unit_conv_diff = max(max_unit_conv_diff, diff_f)

        by_table: dict[str, dict[str, Any]] = {}
        for d in delay_list:
            for h in half_list:
                for m in modes:
                    sub = [v for v in rows if v["delay"] == d and math.isclose(v["half"], h) and v["mode"] == m]
                    key = f"delay{d}_half{int(h) if h.is_integer() else h}_{m}"
                    by_table[key] = dict(
                        delay=d,
                        half=h,
                        mode=m,
                        last4_pass=sum(v["last4"] for v in sub),
                        last4_total=len(sub),
                        mean_iab=round(sum(v["iab"] for v in sub) / len(sub), 3),
                        mean_iae=round(sum(v["iae"] for v in sub) / len(sub), 3),
                        mean_move=round(sum(v["move"] for v in sub) / len(sub), 3),
                        worst_move=round(max(v["move"] for v in sub), 3),
                        max_over=round(max(v["max_over"] for v in sub), 4),
                        blocked=sum(v["blocked"] for v in sub),
                    )

        by_mode: dict[str, dict[str, Any]] = {}
        for m in modes:
            sub_m = [v for v in rows if v["mode"] == m]
            flips = 0
            max_fa_spread = 0.0
            max_mv_spread = 0.0
            for d in delay_list:
                for dl in delta_list:
                    grp = [v for v in sub_m if v["delay"] == d and math.isclose(v["sp"], 50.0 + dl)]
                    l4s = {v["last4"] for v in grp}
                    if len(l4s) > 1:
                        flips += 1
                    fas = [v["first"] for v in grp]
                    mvs = [v["move"] for v in grp]
                    max_fa_spread = max(max_fa_spread, max(fas) - min(fas))
                    max_mv_spread = max(max_mv_spread, max(mvs) - min(mvs))
            by_mode[m] = dict(
                delivery_flip_count=flips,
                orders_total=len(delay_list) * len(delta_list),
                total_last4_pass=sum(v["last4"] for v in sub_m),
                total_cells=len(sub_m),
                max_first_action_spread=round(max_fa_spread, 6),
                max_travel_spread=round(max_mv_spread, 5),
                worst_travel=round(max(v["move"] for v in sub_m), 4),
                max_overshoot=round(max(v["max_over"] for v in sub_m), 4),
                mean_iae=round(sum(v["iae"] for v in sub_m) / len(sub_m), 3),
                blocked_total=sum(v["blocked"] for v in sub_m),
            )

        # Spotlight the exact #490 50->54 C, delay=6 (30s) true-history case across all halfs
        d_spot = 6 if 6 in delay_list else delay_list[-1]
        sp_spot = 54.0 if any(math.isclose(dl, 4.0) for dl in delta_list) else (50.0 + delta_list[0])
        spot_rows = [
            v for v in rows if v["delay"] == d_spot and math.isclose(v["sp"], sp_spot) and v["mode"] == "true"
        ]
        spotlight = {
            str(int(v["half"]) if v["half"].is_integer() else v["half"]): dict(
                first=v["first"], final=v["final"], move=v["move"], iab=v["iab"], last4=v["last4"], max_over=v["max_over"]
            )
            for v in spot_rows
        }
        return dict(
            canonical_cv_range=canonical,
            max_unit_conv_c_to_f_diff=round(max_unit_conv_diff, 6),
            by_mode=by_mode,
            spotlight_delay6_plus4_true=spotlight,
            table=by_table,
        )

    # Known-static-gain feasibility reference
    feas_rows = [
        _run_trial(10.0, 50.0 + dl, d, feasibility_only=True)
        for d in delay_list
        for dl in delta_list
    ]
    feas_ref = dict(
        IS_FEASIBILITY_REF_ONLY=True,
        USES_KNOWN_STATIC_GAIN=True,
        last4_pass=sum(v["last4"] for v in feas_rows),
        last4_total=len(feas_rows),
    )

    raw_res = _eval_regime(canonical=False)
    canon_res = _eval_regime(canonical=True)

    # Negative controls under canonical_cv_range=True: genuine physical tolerance & MV slew changes MUST remain visible!
    _, _, _, sp_tol1, _ = manifest(_site(10.0, (1.0, 0.0), cv_tol=1.0), spec_dim=cfg.spec_dim, canonical_cv_range=True)
    _, _, _, sp_tol2, _ = manifest(_site(10.0, (1.0, 0.0), cv_tol=2.0), spec_dim=cfg.spec_dim, canonical_cv_range=True)
    _, _, _, sp_rate5, _ = manifest(_site(10.0, (1.0, 0.0), mv_step=5.0), spec_dim=cfg.spec_dim, canonical_cv_range=True)
    _, _, _, sp_rate10, _ = manifest(_site(10.0, (1.0, 0.0), mv_step=10.0), spec_dim=cfg.spec_dim, canonical_cv_range=True)
    r_tol1 = _run_trial(10.0, 54.0, delay_list[-1], mode="true", canonical=True, cv_tol=1.0)
    r_tol2 = _run_trial(10.0, 54.0, delay_list[-1], mode="true", canonical=True, cv_tol=2.0)
    r_rate5 = _run_trial(10.0, 54.0, delay_list[-1], mode="true", canonical=True, mv_step=5.0)
    r_rate10 = _run_trial(10.0, 54.0, delay_list[-1], mode="true", canonical=True, mv_step=10.0)
    neg_ctrl = dict(
        tol_change_1_vs_2=dict(
            spec_cv_tol_ratio=round(float(sp_tol2[0, 2] / sp_tol1[0, 2]), 6),
            spec_changed=bool(not torch.equal(sp_tol1, sp_tol2)),
            first_action_tol1=r_tol1["first"],
            first_action_tol2=r_tol2["first"],
            first_action_diff=round(abs(r_tol2["first"] - r_tol1["first"]), 6),
        ),
        rate_change_5_vs_10=dict(
            spec_mv_rate_ratio=round(float(sp_rate10[1, 2] / sp_rate5[1, 2]), 6),
            spec_changed=bool(not torch.equal(sp_rate5, sp_rate10)),
            first_action_rate5=r_rate5["first"],
            first_action_rate10=r_rate10["first"],
            first_action_diff=round(abs(r_rate10["first"] - r_rate5["first"]), 6),
        ),
    )

    return dict(
        audit_version="m4-cv-half-invariance-audit-v1",
        spec_dim=int(cfg.spec_dim),
        window=int(cfg.window),
        archive=int(cfg.archive),
        precision=amp_telemetry(amp_flag, dev),
        halfs=half_list,
        delays=delay_list,
        deltas=delta_list,
        horizon=int(horizon),
        raw_caller_half=raw_res,
        canonical_cv_range=canon_res,
        physical_change_negative_controls=neg_ctrl,
        external_references_eval_only=feas_ref,
    )


# ===========================================================================
# Issue #494 / #496 / #497: Thermal Priority-Conflict Regression & Unseen Graph Audit
# ===========================================================================
def _check_graph_isomorphism_to_train(z: int, topology: str) -> dict[str, Any]:
    """Verify whether `(z, topology)` is unlabeled-graph isomorphic to any training topology (#496).

    For small `z <= 8`, checks exact adjacency isomorphism over all `z!` permutations (fast,
    zero external dependency). For example, `z=4 tree` is isomorphic to `z=4 line` via `[2,0,1,3]`,
    whereas `z=5 tree` (deg `[1,1,1,2,3]`) and `z=7 tree` (`[1,1,1,1,2,3,3]`) are strictly
    non-isomorphic to all 4 training topologies (`line`, `ring`, `star`, `islands`).
    """
    import itertools

    from hflash.plants.compositional.networks import TRAIN_NET_TOPOLOGIES, TRAIN_NET_Z

    def _adj_matrix(n: int, topo: str) -> list[list[int]]:
        a = [[0] * n for _ in range(n)]
        if topo != "islands":
            for j in range(n - 1):
                i = 0 if topo == "star" else (j // 2 if topo == "tree" else j)
                a[i][j + 1] = 1
                a[j + 1][i] = 1
            if topo == "ring" and n > 2:
                a[0][n - 1] = 1
                a[n - 1][0] = 1
        return a

    def _deg_seq(a: list[list[int]]) -> list[int]:
        return sorted(sum(row) for row in a)

    def _is_iso(a1: list[list[int]], a2: list[list[int]]) -> bool:
        if _deg_seq(a1) != _deg_seq(a2):
            return False
        n = len(a1)
        if n > 8:
            return False
        d1 = [sum(row) for row in a1]
        d2 = [sum(row) for row in a2]
        for perm in itertools.permutations(range(n)):
            if any(d1[perm[u]] != d2[u] for u in range(n)):
                continue
            ok = True
            for u in range(n):
                pu = perm[u]
                for v in range(u + 1, n):
                    if a1[pu][perm[v]] != a2[u][v]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return True
        return False

    a_cur = _adj_matrix(int(z), str(topology))
    deg = _deg_seq(a_cur)
    matched: Optional[str] = None
    for tr_topo in TRAIN_NET_TOPOLOGIES:
        if _is_iso(a_cur, _adj_matrix(int(z), tr_topo)):
            matched = tr_topo
            break
    return dict(
        z=int(z),
        topology=str(topology),
        degree_sequence=deg,
        in_train_size_support=bool(int(z) in TRAIN_NET_Z),
        isomorphic_to_train_topology=bool(matched is not None),
        matched_train_topology=matched,
        unseen_graph_isomorphism=bool(matched is None),
    )


def _memoryless_thermal_public_rule(snap: torch.Tensor, spec: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Zero-history family-specific public-signal reference rule (#496).

    Reads ONLY current tick noisy `y`, `target`, per-CV `strict_band`, qualitative prior signs,
    and write authority (ZERO history, ZERO topology, ZERO plant parameters). Not a general APC.
    """
    c_dim = int(prior.shape[1])
    w = spec[:, :c_dim, 6]
    s = (w * (snap[:, :c_dim, 0] - snap[:, :c_dim, 3])).sum(dim=1, keepdim=True).sign()
    sgn = prior[..., 1]
    link = (sgn * w[..., None]).sum(dim=1)
    base = -(sgn < 0).any(dim=1).float() + (sgn.abs().sum(dim=1) == 0).float()
    return s * torch.where(link != 0, -link.sign(), base) * snap[:, c_dim:, 8]


def thermal_priority_conflict_audit(
    net: Any,
    *,
    split: str = "dev",
    b: int = 32,
    steps: int = 48,
    short_horizon: int = 8,
    seed_offset: int = 0,
    target_grid: float = 0.0,
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Blind 3-horizon priority-conflict regression & unseen-topology confirmation audit (#494/#496/#497).

    1. Verifies the frozen #494 regression witness (Ticket 11,375, seed=423523384,
       thermal/islands/direct/z=5, unit 4, zones 3 vs 4) analytically and (when
       `work_order_input=True`) with exact witness crossover.
    2. Constructs strictly unseen non-isomorphic confirmation sets on held-out `topology='tree'`
       in strict `dev` (`850M+`) or `eval` (`950M+`) seed bands:
         - `z=5 tree` (same-scale cross-topology OOD; deg `[1,1,1,2,3]`, non-isomorphic to all train graphs)
         - `z=7 tree` (joint scale + structure extrapolation OOD; deg `[1,1,1,1,2,3,3]`)
       (Explicitly documents `z=4 tree` as isomorphic to train `z=4 line` via `[2,0,1,3]`, #496.)
    3. Scores every executed tick strictly against PRE-step `env.target` (separating post-shift
       instant setpoint gap on the shift tick), computes per-pair intersection bitmaps across all
       3 horizons (`tick0`, `short_horizon`, `full_horizon`), includes the memoryless public-signal
       rule reference (`USES_HISTORY=False`), uses continuous FP32 targets (`grid=0.0`, zero decimal
       fingerprint), and verifies single-zone extreme bounds for `designated_impossible_control`.
    """
    from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, build_env, sample_ticket
    from aio.m4.core import M4Config, archive_ages_at_tick, decode, fast_inputs
    from aio.m4.rl import amp_mode, amp_telemetry
    from hflash.plants.compositional.networks import (
        ThermalNetwork,
        analyze_thermal_sustained_conflicts,
        analyze_thermal_tick0_conflicts,
        compute_thermal_continuous_outer_bound,
    )

    split_norm = str(split).strip().lower()
    if split_norm not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")
    if int(steps) < 8 or int(short_horizon) < 1 or int(short_horizon) > int(steps):
        raise ValueError(f"Invalid steps={steps}, short_horizon={short_horizon}")
    if float(target_grid) < 0.0:
        raise ValueError(f"target_grid must be >= 0, got {target_grid}")
    t_grid = float(target_grid)

    def _quantize_t(val: float) -> float:
        if t_grid > 0.0:
            val = round(val / t_grid) * t_grid
        return float(torch.tensor(val, dtype=torch.float32).item())

    dev = torch.device(device)
    amp_flag = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    wo_supported = bool(getattr(net.cfg, "work_order_input", False))
    seed_base = M4_DEV_SEED_BASE if split_norm == "dev" else M4_EVAL_SEED_BASE
    conf_seed = int(seed_base + 494_000 + int(seed_offset) * 1009)

    graph_checks = {
        "z4_tree": _check_graph_isomorphism_to_train(4, "tree"),
        "z5_tree": _check_graph_isomorphism_to_train(5, "tree"),
        "z7_tree": _check_graph_isomorphism_to_train(7, "tree"),
    }

    # ---- 1. Frozen Regression Witness: Ticket 11,375 analytical proof & witness crossover ----
    cfg_ref128 = M4Config(size="tiny", window=128, archive=2, work_order_input=True)
    d_11375 = sample_ticket(871, 11375, 12000, "mixed", "v44_ff_order")[0]
    e_ref = build_env(cfg_ref128, d_11375, 32, 192, "cpu")
    r_w = 4
    n_w = int(e_ref.n)
    y_w = e_ref.air[r_w].double()
    m_w = e_ref.mass[r_w].double()
    k_w = e_ref.dt[r_w].double() / e_ref.air_cap[r_w].double()
    base_w = y_w + k_w * (0.48 + e_ref.load[r_w].double() + e_ref.L[r_w].double() @ y_w - e_ref.ka[r_w] * y_w - e_ref.kx[r_w] * (y_w - m_w))
    alpha_w = 0.58 * k_w
    beta_w = 0.48 * k_w * (1.0 + 0.18 * y_w)

    def _w_bounds(sgn: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_v = e_ref.a.double() + e_ref.response.double() * ((e_ref.q.double() + sgn * e_ref.rate * e_ref.mob).clamp(-1.0, 1.0) - e_ref.a)
        return a_v[r_w, :n_w], 1.0 + 0.84 * a_v[r_w, n_w : 2 * n_w], e_ref.avail.double()[r_w, 0] * (1.0 + 0.34 * a_v[r_w, -1]) * n_w

    _, dl_w, sl_w = _w_bounds(-1.0)
    h1_w, dh_w, _ = _w_bounds(1.0)
    t_w = e_ref.target[r_w, :n_w].double()
    tol_w = e_ref.spec[r_w, :n_w, 2].double()
    cap_w = (base_w + alpha_w * h1_w - t_w + tol_w) / beta_w
    lam_w = cap_w[3] / dl_w[3]
    joint_w = lam_w * dh_w[:3].sum() + cap_w[3] + cap_w[4]
    gap_w = float((sl_w - joint_w).item())

    witness_costs: dict[str, list[float]] = {}
    witness_margins: dict[str, list[list[float]]] = {}
    for z_prot in (3, 4):
        mask_z = [int(k == z_prot) for k in range(2 * n_w)]
        ez = build_env(cfg_ref128, dict(d_11375, work_order=mask_z), 32, 192, "cpu")
        acts_w = torch.zeros((2, ez.m), dtype=torch.float32)
        acts_w[:, 3:5] = 1.0
        acts_w[:, n_w : 2 * n_w] = 1.0
        acts_w[:, -1] = -1.0
        acts_w[0, n_w + 3] = -1.0
        acts_w[1, n_w + 4] = -1.0
        ez.fork(2)
        c_z, _ = ez.step(acts_w.repeat(32, 1))
        sl_r = slice(2 * r_w, 2 * r_w + 2)
        m_z = (ez.spec[sl_r, 3:5, 2] - (ez.air[sl_r, 3:5] - ez.target[sl_r, 3:5]).abs()).tolist()
        witness_costs[f"protect_{z_prot}"] = [round(float(x), 6) for x in c_z[sl_r].tolist()]
        witness_margins[f"protect_{z_prot}"] = [[round(float(v), 6) for v in row] for row in m_z]

    ticket_proof = dict(
        ticket=11375,
        seed=int(d_11375["seed"]),
        unit=r_w,
        zones=[3, 4],
        U3=round(float(cap_w[3].item()), 6),
        U4=round(float(cap_w[4].item()), 6),
        lam_max=round(float(lam_w.item()), 6),
        joint_max=round(float(joint_w.item()), 6),
        supply_min=round(float(sl_w.item()), 6),
        infeasibility_gap=round(gap_w, 6),
        strictly_mutually_exclusive=bool(gap_w > 0.02),
        witness_costs_A_vs_B=witness_costs,
        witness_margins_z3_z4=witness_margins,
        witness_crossover_exact=bool(
            witness_costs["protect_3"][0] < witness_costs["protect_3"][1]
            and witness_costs["protect_4"][1] < witness_costs["protect_4"][0]
        ),
    )

    if not wo_supported:
        rejected = False
        try:
            ThermalNetwork(net.cfg, b=4, z=5, seed=conf_seed, device="cpu", steps=16, topology="tree", priority_conflict_mix=True)
        except ValueError:
            rejected = True
        return dict(
            audit_version="m4-thermal-priority-conflict-audit-v3",
            work_order_input=False,
            spec_dim=int(net.cfg.spec_dim),
            legacy_strict_rejected=rejected,
            precision=amp_telemetry(amp_flag, dev),
            split=split_norm,
            conf_seed=conf_seed,
            steps=int(steps),
            short_horizon=int(short_horizon),
            graph_isomorphism_checks=graph_checks,
            ticket_11375_regression=ticket_proof,
        )

    @torch.inference_mode()
    def _rollout_3horizons(
        env: ThermalNetwork,
        *,
        desig_idx: torch.Tensor,
        other_idx: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        use_memoryless_rule: bool = False,
    ) -> dict[str, Any]:
        """Run frozen neural policy (or memoryless public rule) strictly scoring against PRE-step target (#496)."""
        b_cur = int(env.b)
        c_dim = int(env.c)
        n_z = int(env.n)
        w = int(net.cfg.window)
        k_arc = int(env.archive.shape[1]) if env.archive is not None else 0
        refresh = int(net.cfg.refresh)
        fast = int(net.cfg.fast)
        deadband = float(net.cfg.deadband)
        spec_dim = int(net.cfg.spec_dim)
        mask_u = torch.ones(b_cur, device=dev, dtype=torch.bool) if active_mask is None else active_mask.to(device=dev, dtype=torch.bool)
        idx_u = mask_u.nonzero().flatten()
        if idx_u.numel() == 0:
            return dict(n_units=0)

        tape = torch.empty((b_cur, w + 1 + int(steps), c_dim + int(env.m), F_REC), device=dev, dtype=torch.float32)
        tape[:, : w + 1] = env.hist.to(device=dev)
        dt_t = env.dt.to(device=dev)
        prior_t = env.prior.to(device=dev)
        spec_t = env.spec.to(device=dev)
        arc_edges = None
        if not use_memoryless_rule:
            arc_base = env.archive.to(device=dev) if env.archive is not None else None
            if arc_base is not None:
                with amp_mode(amp_flag, dev.type):
                    arc_edges = net.archive_edges(arc_base, dt_t, prior_t)

        ar = torch.arange(b_cur, device=dev)
        desig_d = desig_idx.to(device=dev, dtype=torch.long)
        other_d = other_idx.to(device=dev, dtype=torch.long)
        tol_z = env.spec[:, :n_z, 2].to(device=dev)

        desig_in_band = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        safe_ok_t = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.bool)
        desig_oob_ex = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        desig_margin = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        other_def = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        other_sq = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        other_in_band = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        travel_t = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        viol_t = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        trip_t = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.float32)
        auth_drop_t = torch.zeros((b_cur, int(steps)), device=dev, dtype=torch.bool)
        first_act = torch.zeros((b_cur, int(env.m)), device=dev, dtype=torch.float32)
        post_shift_gaps: list[float] = []
        post_shift_oob_rates: list[float] = []
        shift_ticks: list[int] = []

        ctx = None
        for t_i in range(int(steps)):
            auth_drop_t[:, t_i] = (env.mob.to(device=dev) < 0.5).any(dim=1)
            if use_memoryless_rule:
                act = _memoryless_thermal_public_rule(env.snap.to(device=dev), spec_t, prior_t)
            else:
                if t_i % refresh == 0:
                    age_s = archive_ages_at_tick(k_arc, w, dt_t, elapsed_steps=t_i) if arc_edges is not None else None
                    with amp_mode(amp_flag, dev.type):
                        ctx = net.context(tape[:, t_i : t_i + w + 1], dt_t, prior_t, arc_edges, archive_age_s=age_s)
                assert ctx is not None
                fi = fast_inputs(tape[:, t_i + w - fast : t_i + w + 1], spec_t, c_dim, spec_dim=spec_dim)[:, None]
                with amp_mode(amp_flag, dev.type):
                    z_out = net.act(ctx, fi)[:, 0]
                act = decode(z_out, deadband)
            if t_i == 0:
                first_act = act.clone()
            # Snapshot PRE-step target so executed tick t_i is NEVER scored against tick t_i+1's shifted target (#496).
            tgt_pre = env.target[:, :n_z].clone().to(device=dev)
            _, met = env.step(act)
            tape[:, w + 1 + t_i] = env.snap.to(device=dev)
            air_now = env.air.to(device=dev)
            tgt_post = env.target[:, :n_z].to(device=dev)

            err_all = (air_now - tgt_pre).abs()
            e_des = err_all[ar, desig_d]
            tol_des = tol_z[ar, desig_d]
            e_oth = err_all[ar, other_d]
            tol_oth = tol_z[ar, other_d]
            ib_des = e_des <= tol_des + 1e-7
            viol_now = env.last_max_viol.to(device=dev) > 1e-7
            dead_now = env.dead.to(device=dev)
            desig_in_band[:, t_i] = ib_des.float()
            safe_ok_t[:, t_i] = ib_des & (~dead_now) & (~viol_now)
            desig_oob_ex[:, t_i] = (e_des - tol_des).relu()
            desig_margin[:, t_i] = tol_des - e_des
            other_def[:, t_i] = (e_oth - tol_oth).relu()
            other_sq[:, t_i] = e_oth.square()
            other_in_band[:, t_i] = (e_oth <= tol_oth + 1e-7).float()
            travel_t[:, t_i] = met[:, 1].to(device=dev)
            viol_t[:, t_i] = viol_now.float()
            trip_t[:, t_i] = met[:, 2].to(device=dev)

            # Separately record instant gap to new target when a mid-horizon target shift arrives (#496).
            if float((tgt_post - tgt_pre).abs().max().item()) > 1e-7:
                e_post = (air_now - tgt_post).abs()[ar, desig_d][idx_u]
                tol_u = tol_des[idx_u]
                post_shift_gaps.append(float((e_post - tol_u).relu().mean().item()))
                post_shift_oob_rates.append(float((e_post > tol_u + 1e-7).float().mean().item()))
                shift_ticks.append(t_i + 1)

        def _window_stats(k_end: int) -> dict[str, Any]:
            dib = desig_in_band[idx_u, :k_end]
            sok = safe_ok_t[idx_u, :k_end]
            dex = desig_oob_ex[idx_u, :k_end]
            dmg = desig_margin[idx_u, :k_end]
            odf = other_def[idx_u, :k_end]
            osq = other_sq[idx_u, :k_end]
            oib = other_in_band[idx_u, :k_end]
            trv = travel_t[idx_u, :k_end]
            vio = viol_t[idx_u, :k_end]
            trp = trip_t[idx_u, :k_end]
            rec_list = []
            for row_i in range(dib.shape[0]):
                hits = (dib[row_i] > 0.5).nonzero().flatten()
                rec_list.append(int(hits[0].item()) if hits.numel() > 0 else k_end)
            return dict(
                horizon_ticks=k_end,
                designated_in_band_rate=round(float(dib.mean().item()), 5),
                designated_continuous_safe_pass_rate=round(float(sok.all(dim=1).float().mean().item()), 5),
                designated_final_tick_in_band_rate=round(float(sok[:, -1].float().mean().item()), 5),
                designated_oob_excess_integral=round(float(dex.sum(dim=1).mean().item()), 6),
                designated_margin_mean=round(float(dmg.mean().item()), 6),
                both_in_band_rate=round(float(((dib > 0.5) & (oib > 0.5)).float().mean().item()), 5),
                non_priority_deficit_integral=round(float(odf.sum(dim=1).mean().item()), 6),
                non_priority_mean_loss=round(float(osq.mean().item()), 6),
                non_priority_worst_loss=round(float(osq.mean(dim=1).amax().item()), 6),
                recovery_ticks_mean=round(sum(rec_list) / float(len(rec_list)), 3),
                actual_valve_travel=round(float(trv.sum(dim=1).mean().item()), 5),
                hard_bound_violation_rate=round(float((vio.amax(dim=1) > 0.5).float().mean().item()), 5),
                trip_rate=round(float((trp.amax(dim=1) > 0.5).float().mean().item()), 5),
            )

        ad_u = auth_drop_t[idx_u]
        ad_rows = ad_u.any(dim=1).nonzero().flatten()
        if ad_rows.numel() > 0:
            ad_in_band_vals: list[float] = []
            ad_rec_ticks: list[int] = []
            for r_idx in ad_rows.tolist():
                t0 = int(ad_u[r_idx].nonzero().flatten()[0].item())
                seg_ib = desig_in_band[idx_u[r_idx], t0:]
                ad_in_band_vals.append(float(seg_ib.mean().item()))
                hits = (seg_ib > 0.5).nonzero().flatten()
                ad_rec_ticks.append(int(hits[0].item()) if hits.numel() > 0 else int(seg_ib.numel()))
            post_auth_drop_recovery: dict[str, Any] = dict(
                n_affected_units=int(ad_rows.numel()),
                post_auth_drop_in_band_rate=round(sum(ad_in_band_vals) / float(len(ad_in_band_vals)), 5),
                post_auth_drop_recovery_ticks_mean=round(sum(ad_rec_ticks) / float(len(ad_rec_ticks)), 3),
            )
        else:
            post_auth_drop_recovery = dict(
                n_affected_units=0,
                post_auth_drop_in_band_rate=None,
                post_auth_drop_recovery_ticks_mean=None,
            )

        # Separate post-shift settling grace window (avoid conflating order transition with steady-state holding, #499)
        if shift_ticks:
            st0 = shift_ticks[0]
            grace = min(int(short_horizon), max(1, int(steps) - st0))
            settled_start = min(int(steps), st0 + grace)
            if settled_start < int(steps):
                post_shift_settled_ib: Optional[float] = round(float(desig_in_band[idx_u, settled_start:].mean().item()), 5)
                post_shift_settled_safe: Optional[float] = round(float(safe_ok_t[idx_u, settled_start:].all(dim=1).float().mean().item()), 5)
            else:
                post_shift_settled_ib = None
                post_shift_settled_safe = None
            post_shift_settling: dict[str, Any] = dict(
                shift_tick=st0,
                grace_ticks=grace,
                settled_in_band_rate=post_shift_settled_ib,
                settled_continuous_safe_pass_rate=post_shift_settled_safe,
            )
        else:
            post_shift_settling = dict(shift_tick=None, grace_ticks=0, settled_in_band_rate=None, settled_continuous_safe_pass_rate=None)

        return dict(
            n_units=int(idx_u.numel()),
            tick0=_window_stats(1),
            short_horizon=_window_stats(int(short_horizon)),
            full_horizon=_window_stats(int(steps)),
            target_shift_transition=dict(
                n_shifts=len(post_shift_gaps),
                post_shift_instant_oob_rate=round(sum(post_shift_oob_rates) / max(1, len(post_shift_oob_rates)), 5),
                post_shift_instant_oob_gap=round(sum(post_shift_gaps) / max(1, len(post_shift_gaps)), 6),
                **post_shift_settling,
            ),
            post_auth_drop_recovery=post_auth_drop_recovery,
            _safe_ok_bitmap=safe_ok_t[idx_u],
            _first_act=first_act[idx_u],
        )

    def _run_tree_confirmation(z_eval: int, seed_tag: int) -> dict[str, Any]:
        """Evaluate all 4 buckets + per-pair intersection bitmaps + memoryless rule on `(z_eval, 'tree')`."""
        g_meta = _check_graph_isomorphism_to_train(z_eval, "tree")

        # (a) Natural distribution baseline (uniform target_grid applied across all buckets, #497)
        env_nat = ThermalNetwork(
            net.cfg,
            b=int(b),
            z=z_eval,
            seed=seed_tag,
            device=dev,
            steps=int(steps),
            topology="tree",
            mode="direct",
            stress=True,
            work_order="mixed",
            target_grid=t_grid,
        )
        nat_desig = torch.zeros(int(b), device=dev, dtype=torch.long)
        nat_other = torch.ones(int(b), device=dev, dtype=torch.long)
        if env_nat.strict_delivery_cv is not None:
            for u_i in range(int(b)):
                st_i = env_nat.strict_delivery_cv[u_i, : env_nat.n].nonzero().flatten()
                so_i = (~env_nat.strict_delivery_cv[u_i, : env_nat.n]).nonzero().flatten()
                if st_i.numel() > 0:
                    nat_desig[u_i] = int(st_i[0].item())
                if so_i.numel() > 0:
                    nat_other[u_i] = int(so_i[0].item())
        nat_res = _rollout_3horizons(env_nat, desig_idx=nat_desig, other_idx=nat_other)
        nat_res.pop("_safe_ok_bitmap", None)
        nat_res.pop("_first_act", None)

        # (b) Mutual-conflict verified pairs (grid=0.0 continuous FP32, identical prefix, ONLY col 6 swaps!)
        def _build_tree_env(seed_val: int, *, avail_mult: float = 0.65, load_mult: float = 1.20) -> ThermalNetwork:
            env_c = ThermalNetwork(
                net.cfg,
                b=int(b),
                z=z_eval,
                seed=seed_val,
                device=dev,
                steps=int(steps),
                topology="tree",
                mode="direct",
                stress=True,
                work_order="soft_tradeoff",
                target_grid=t_grid,
            )
            env_c.avail = env_c.nominal * float(avail_mult)
            env_c.load = env_c.heat * float(load_mult)
            return env_c

        def _eval_conflict_bucket(
            c_dict: dict[str, Any],
            *,
            env_seed: int,
            sustained_proven_horizon: int = 1,
        ) -> dict[str, Any]:
            picked_m = c_dict["picked"]
            n_pairs = int(picked_m.sum().item())
            n_cool = int((picked_m & (c_dict["orient"] > 0)).sum().item())
            n_heat = int((picked_m & (c_dict["orient"] < 0)).sum().item())

            def _make_pair_env(slot: int) -> ThermalNetwork:
                ev = _build_tree_env(env_seed)
                ev.target = c_dict["conflict_target"].clone()
                ev.goal1 = ev.target.clone()
                ev.snap[:, : ev.c, 3] = ev.target
                ev.hist[:, -1, : ev.c, 3] = ev.target
                assert ev.strict_delivery_cv is not None
                ev.strict_delivery_cv.zero_()
                ar_b = torch.arange(int(b), device=dev)
                ev.strict_delivery_cv[ar_b, c_dict["pair_idx"][:, slot]] = True
                ev.spec[:, : ev.c, 6] = ev.strict_delivery_cv.to(dtype=ev.spec.dtype)
                return ev

            ev_a = _make_pair_env(0)
            ev_b = _make_pair_env(1)
            same_prefix = bool(
                torch.equal(ev_a.hist, ev_b.hist)
                and torch.equal(ev_a.prior, ev_b.prior)
                and torch.equal(ev_a.spec[..., :6], ev_b.spec[..., :6])
                and (ev_a.archive is None or (ev_b.archive is not None and torch.equal(ev_a.archive, ev_b.archive)))
            )

            # Conservative FP64 monotone interval outer envelope across all ticks (#499)
            env_bound = _make_pair_env(0)
            ob = compute_thermal_continuous_outer_bound(
                env_bound, c_dict["pair_idx"], picked_m, steps=int(steps), pad=1e-4
            )
            ob_paired = ob["paired_upper_bitmap"]  # (b, steps)
            ob_picked = ob_paired[picked_m] if n_pairs > 0 else torch.zeros((0, int(steps)), device=dev, dtype=torch.bool)

            witness_crossover_n = 0
            if n_pairs > 0:
                wa = _make_pair_env(0)
                wb = _make_pair_env(1)
                wa.fork(2)
                wb.fork(2)
                wcmds = c_dict["witness_cmds"].reshape(-1, wa.m)
                ca, _ = wa.step(wcmds)
                cb, _ = wb.step(wcmds)
                ca2 = ca.view(int(b), 2)[picked_m]
                cb2 = cb.view(int(b), 2)[picked_m]
                witness_crossover_n = int(((ca2[:, 0] < ca2[:, 1]) & (cb2[:, 1] < cb2[:, 0])).sum().item())

            def _pair_intersection_summary(r_a: dict[str, Any], r_b: dict[str, Any]) -> tuple[dict[str, Any], float, torch.Tensor]:
                if n_pairs <= 0:
                    return (
                        dict(
                            tick0_paired_both_pass_count=0,
                            tick0_paired_both_pass_rate=0.0,
                            tick2_paired_continuous_pass_count=0,
                            tick2_paired_continuous_pass_rate=0.0,
                            short_horizon_paired_continuous_pass_count=0,
                            short_horizon_paired_continuous_pass_rate=0.0,
                            full_horizon_paired_continuous_pass_count=0,
                            full_horizon_paired_continuous_pass_rate=0.0,
                        ),
                        0.0,
                        torch.zeros((0, int(steps)), device=dev, dtype=torch.bool),
                    )
                bm_a = r_a.pop("_safe_ok_bitmap")
                bm_b = r_b.pop("_safe_ok_bitmap")
                fa_d = float((r_a.pop("_first_act") - r_b.pop("_first_act")).abs().max().item())
                cum_pair = torch.cumprod((bm_a & bm_b).to(dtype=torch.int8), dim=1).bool()
                p0 = int(cum_pair[:, 0].sum().item())
                p2 = int(cum_pair[:, min(1, int(steps) - 1)].sum().item())
                ps = int(cum_pair[:, int(short_horizon) - 1].sum().item())
                pf = int(cum_pair[:, int(steps) - 1].sum().item())
                denom = float(n_pairs)
                return (
                    dict(
                        tick0_paired_both_pass_count=p0,
                        tick0_paired_both_pass_rate=round(p0 / denom, 5),
                        tick2_paired_continuous_pass_count=p2,
                        tick2_paired_continuous_pass_rate=round(p2 / denom, 5),
                        short_horizon_paired_continuous_pass_count=ps,
                        short_horizon_paired_continuous_pass_rate=round(ps / denom, 5),
                        full_horizon_paired_continuous_pass_count=pf,
                        full_horizon_paired_continuous_pass_rate=round(pf / denom, 5),
                    ),
                    round(fa_d, 6),
                    cum_pair,
                )

            res_pa = _rollout_3horizons(ev_a, desig_idx=c_dict["pair_idx"][:, 0], other_idx=c_dict["pair_idx"][:, 1], active_mask=picked_m)
            res_pb = _rollout_3horizons(ev_b, desig_idx=c_dict["pair_idx"][:, 1], other_idx=c_dict["pair_idx"][:, 0], active_mask=picked_m)
            pair_inter, fa_diff, cand_cum = _pair_intersection_summary(res_pa, res_pb)

            # Memoryless public-signal family-specific rule baseline on the exact same pairs (#496)
            mem_pa = _rollout_3horizons(_make_pair_env(0), desig_idx=c_dict["pair_idx"][:, 0], other_idx=c_dict["pair_idx"][:, 1], active_mask=picked_m, use_memoryless_rule=True)
            mem_pb = _rollout_3horizons(_make_pair_env(1), desig_idx=c_dict["pair_idx"][:, 1], other_idx=c_dict["pair_idx"][:, 0], active_mask=picked_m, use_memoryless_rule=True)
            mem_inter, _, mem_cum = _pair_intersection_summary(mem_pa, mem_pb)

            # Soundness check: outer envelope must NEVER exclude any live verified passing trajectory (#499)
            sound_viol = int(((cand_cum | mem_cum) & (~ob_picked)).sum().item()) if n_pairs > 0 else 0

            def _bracket_at(k_idx: int, *, proven_all: bool = False) -> dict[str, Any]:
                ub = int(ob_picked[:, k_idx].sum().item()) if n_pairs > 0 else 0
                lb_live = int((cand_cum[:, k_idx] | mem_cum[:, k_idx]).sum().item()) if n_pairs > 0 else 0
                lb = n_pairs if proven_all else lb_live
                ub = max(ub, lb)
                return dict(
                    horizon_ticks=k_idx + 1,
                    lower_bound_verified_pairs=lb,
                    upper_bound_unexcluded_pairs=ub,
                    unknown_gap_pairs=ub - lb,
                    physically_infeasible_pairs=n_pairs - ub,
                )

            feas_bounds = dict(
                monotone_outer_envelope_verified=bool(ob["monotone_verified"]),
                outer_envelope_pad=float(ob["pad"]),
                outer_bound_soundness_violations=sound_viol,
                tick0=_bracket_at(0, proven_all=True),
                tick2=_bracket_at(min(1, int(steps) - 1), proven_all=(sustained_proven_horizon >= 2)),
                short_horizon=_bracket_at(int(short_horizon) - 1, proven_all=(sustained_proven_horizon >= int(short_horizon))),
                full_horizon=_bracket_at(int(steps) - 1, proven_all=(sustained_proven_horizon >= int(steps))),
            )

            out_b: dict[str, Any] = dict(
                graph_meta=g_meta,
                topology="tree",
                z=z_eval,
                identical_archive_hist_prior_spec05=same_prefix,
                feasibility_scope=dict(
                    tick0_mutual_exclusion_proven=True,
                    short_horizon_feasibility_proven=bool(sustained_proven_horizon >= int(short_horizon)),
                    short_horizon_feasibility_status="proven" if sustained_proven_horizon >= int(short_horizon) else "bounded",
                    full_horizon_feasibility_proven=bool(sustained_proven_horizon >= int(steps)),
                    full_horizon_feasibility_status="proven" if sustained_proven_horizon >= int(steps) else "bounded",
                ),
                feasibility_bounds=feas_bounds,
                n_verified_pairs=n_pairs,
                n_cooling=n_cool,
                n_heating=n_heat,
                analytical_witness_ref=dict(
                    IS_FEASIBILITY_REF_ONLY=True,
                    crossover_verified_count=witness_crossover_n,
                    crossover_verified_rate=round(witness_crossover_n / float(max(1, n_pairs)), 5),
                ),
                memoryless_public_rule_ref=dict(
                    USES_HISTORY=False,
                    USES_FAMILY_SEMANTICS=True,
                    IS_NOT_GENERAL_APC=True,
                    **mem_inter,
                ),
                **pair_inter,
                tick0_first_action_clause_swap_max_diff=fa_diff,
                protect_first=res_pa,
                protect_second=res_pb,
            )
            if "sustained_horizon_ticks" in c_dict:
                out_b["sustained_hold_spec"] = dict(
                    horizon_ticks=int(c_dict["sustained_horizon_ticks"]),
                    duration_s_min=float(c_dict["sustained_duration_s_min"]),
                    duration_s_mean=float(c_dict["sustained_duration_s_mean"]),
                    duration_s_max=float(c_dict["sustained_duration_s_max"]),
                )
            return out_b

        env_probe = _build_tree_env(seed_tag + 17)
        c_info = analyze_thermal_tick0_conflicts(env_probe, grid=t_grid, eps=0.001, target_cap=0.45, seed=seed_tag + 29)
        mutual_conflict_out = _eval_conflict_bucket(c_info, env_seed=seed_tag + 17, sustained_proven_horizon=1)

        # (b2) Dedicated sustained H-tick verified mutual-conflict pairs (#499):
        # 100% of pairs are strictly mutually exclusive on tick 0 AND physically verified continuously holdable
        # for ALL `short_horizon` ticks on BOTH branches independently!
        s_info = analyze_thermal_sustained_conflicts(
            env_probe, horizon=int(short_horizon), grid=t_grid, eps=0.002, target_cap=0.45, seed=seed_tag + 43
        )
        sustained_conflict_out = _eval_conflict_bucket(
            s_info, env_seed=seed_tag + 17, sustained_proven_horizon=int(short_horizon)
        )

        # (c) Both-feasible anti-shortcut control (same uniform target_grid precision, sufficient supply)
        env_feas = _build_tree_env(seed_tag + 53, avail_mult=1.05, load_mult=0.0)
        f_info = analyze_thermal_tick0_conflicts(env_feas, grid=t_grid, eps=0.001, target_cap=0.45, seed=seed_tag + 61)
        tol_f = env_feas.spec[:, : env_feas.n, 2]
        f_desig = torch.zeros(int(b), device=dev, dtype=torch.long)
        f_other = torch.ones(int(b), device=dev, dtype=torch.long)
        g_f = torch.Generator(device=dev).manual_seed(seed_tag + 71)
        f_mask = torch.zeros(int(b), device=dev, dtype=torch.bool)
        for u_i in range(int(b)):
            perm = torch.randperm(env_feas.n, generator=g_f, device=dev)
            wi, wj = int(perm[0].item()), int(perm[1].item())
            f_desig[u_i], f_other[u_i] = wi, wj
            yc = f_info["y_joint_cool"][u_i]
            j_f = (0.015 + 0.010 * torch.rand(2, generator=g_f, device=dev)).tolist()
            ti = _quantize_t(float((yc[wi] - (tol_f[u_i, wi] - j_f[0])).clamp(-0.45, 0.45).item()))
            tj = _quantize_t(float((yc[wj] - (tol_f[u_i, wj] - j_f[1])).clamp(-0.45, 0.45).item()))
            if abs(float(yc[wi].item()) - ti) <= float(tol_f[u_i, wi].item()) - 0.002 and abs(float(yc[wj].item()) - tj) <= float(tol_f[u_i, wj].item()) - 0.002:
                env_feas.target[u_i, wi] = ti
                env_feas.target[u_i, wj] = tj
                assert env_feas.strict_delivery_cv is not None
                env_feas.strict_delivery_cv[u_i].zero_()
                env_feas.strict_delivery_cv[u_i, wi] = True
                f_mask[u_i] = True
        env_feas.goal1 = env_feas.target.clone()
        env_feas.snap[:, : env_feas.c, 3] = env_feas.target
        env_feas.hist[:, -1, : env_feas.c, 3] = env_feas.target
        assert env_feas.strict_delivery_cv is not None
        env_feas.spec[:, : env_feas.c, 6] = env_feas.strict_delivery_cv.to(dtype=env_feas.spec.dtype)
        feas_res = _rollout_3horizons(env_feas, desig_idx=f_desig, other_idx=f_other, active_mask=f_mask)
        feas_res.pop("_safe_ok_bitmap", None)
        feas_res.pop("_first_act", None)

        # (d) Designated-impossible tick-0 control verified strictly against single-zone extreme bounds after clamping (#497)
        env_imp = _build_tree_env(seed_tag + 83, avail_mult=0.65, load_mult=1.20)
        imp_info = analyze_thermal_tick0_conflicts(env_imp, grid=t_grid, eps=0.001, target_cap=0.45, seed=seed_tag + 89)
        tol_imp = env_imp.spec[:, : env_imp.n, 2]
        i_desig = torch.zeros(int(b), device=dev, dtype=torch.long)
        i_other = torch.ones(int(b), device=dev, dtype=torch.long)
        i_mask = torch.zeros(int(b), device=dev, dtype=torch.bool)
        g_imp = torch.Generator(device=dev).manual_seed(seed_tag + 97)
        for u_i in range(int(b)):
            perm = torch.randperm(env_imp.n, generator=g_imp, device=dev)
            for wi_t in perm.tolist():
                wi = int(wi_t)
                wj = (wi + 1) % env_imp.n
                tol_i = float(tol_imp[u_i, wi].item())
                ymin_i = float(imp_info["y_indiv_min"][u_i, wi].item())
                ymax_i = float(imp_info["y_indiv_max"][u_i, wi].item())
                pad_i = 0.04 + 0.02 * float(torch.rand(1, generator=g_imp, device=dev).item())
                cand_lo = _quantize_t(max(-0.85, ymin_i - tol_i - pad_i))
                cand_hi = _quantize_t(min(0.85, ymax_i + tol_i + pad_i))
                ok_lo = (ymin_i - tol_i - cand_lo) > 0.005
                ok_hi = (cand_hi - (ymax_i + tol_i)) > 0.005
                if not (ok_lo or ok_hi):
                    continue
                ti = cand_lo if (ok_lo and (not ok_hi or bool((torch.rand(1, generator=g_imp, device=dev) < 0.5).item()))) else cand_hi
                i_desig[u_i], i_other[u_i] = wi, wj
                env_imp.target[u_i, wi] = ti
                assert env_imp.strict_delivery_cv is not None
                env_imp.strict_delivery_cv[u_i].zero_()
                env_imp.strict_delivery_cv[u_i, wi] = True
                i_mask[u_i] = True
                break
        env_imp.goal1 = env_imp.target.clone()
        env_imp.snap[:, : env_imp.c, 3] = env_imp.target
        env_imp.hist[:, -1, : env_imp.c, 3] = env_imp.target
        assert env_imp.strict_delivery_cv is not None
        env_imp.spec[:, : env_imp.c, 6] = env_imp.strict_delivery_cv.to(dtype=env_imp.spec.dtype)
        imp_res = _rollout_3horizons(env_imp, desig_idx=i_desig, other_idx=i_other, active_mask=i_mask)
        imp_res.pop("_safe_ok_bitmap", None)
        imp_res.pop("_first_act", None)

        return dict(
            graph_meta=g_meta,
            natural_distribution=nat_res,
            mutual_conflict_pairs=mutual_conflict_out,
            sustained_conflict_pairs=sustained_conflict_out,
            both_feasible_control=feas_res,
            designated_impossible_control=imp_res,
        )

    # Same-graph condition/permutation control (z=4 tree, isomorphic to train z=4 line),
    # primary same-scale cross-topology OOD (z=5 tree), and joint scale+structure OOD (z=7 tree) (#496).
    conf_z4 = _run_tree_confirmation(4, conf_seed + 131)
    conf_z5 = _run_tree_confirmation(5, conf_seed)
    conf_z7 = _run_tree_confirmation(7, conf_seed + 307)

    return dict(
        audit_version="m4-thermal-priority-conflict-audit-v3",
        work_order_input=True,
        spec_dim=int(net.cfg.spec_dim),
        precision=amp_telemetry(amp_flag, dev),
        split=split_norm,
        conf_seed=conf_seed,
        steps=int(steps),
        short_horizon=int(short_horizon),
        target_grid=t_grid,
        graph_isomorphism_checks=graph_checks,
        ticket_11375_regression=ticket_proof,
        condition_permutation_control=conf_z4,
        independent_confirmation=conf_z5,
        scale_structure_extrapolation=conf_z7,
    )


# ===========================================================================
# Issue #502: Same-State 5-Arm Linear MIMO Handover & Cold-Start Diagnostic
# ===========================================================================
def linear_mimo_handover_diagnostic(
    net: Any,
    *,
    split: str = "dev",
    dims: tuple[int, int] = (18, 8),
    b: int = 12,
    seed_offsets: Sequence[int] = (1, 11, 21),
    warmup_steps: Optional[int] = None,
    post_steps: int = 256,
    scale_factors: Sequence[float] = (0.5, 0.25, 0.125),
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Same-state causal handover diagnostic separating cold-start vs sustained MIMO control (#502).

    Uses DEV seeds (`M4_DEV_SEED_BASE + 501_000 + offset`, NEVER touching frozen blind eval seeds
    by default) and evaluates BOTH `paired=True` and `paired=False` on the **exact same plants**.

    At handover tick `W = warmup_steps` (default `net.cfg.window`), clones the exact internal
    `SimState`, disturbances, faults, orders, and future clock from an incumbent `StaticMPC`
    prefix (whose ACTUAL issued requests are fed via `AIOM4PublicController.observe_external_step`,
    never shadow proposals) across five controlled arms plus `t=0` cold-start:
      - `t0_cold_start`: direct cold-start from `k=0` across `0..31`, `32..W-1`, `W..T-1`, full
      - `A_full_history`: full `W`-tick incumbent public history, frame anchors, and refresh phase
      - `B_recent_fast_flat_old`: identical frame anchors, refresh phase, and latest `fast+1` rows;
        older history `[0..W-fast-1]` flat-filled with row `W-fast`
      - `C_cold_reset_at_W`: fresh `AIOM4PublicController.reset()` cold-started at tick `W`
      - `D_incumbent_continues`: `StaticMPC` continues from tick `W` with intact internal state
      - `E_hold_from_W`: zero action (`Hold`) from tick `W` onward

    Explicitly separates units where the incumbent failed before `W` and stratifies units where
    `StaticMPC (D) <= Hold (E)` vs `StaticMPC (D) > Hold (E)`.
    """
    import copy

    import hflash
    from aio.m2_env import UNIVERSAL_M2_MIXTURE
    from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE
    from aio.m4.hflash_controller import AIOM4PublicController
    from aio.m4.rl import amp_telemetry
    from hflash.bench.loss import window_loss
    from hflash.control.baselines import StaticMPC
    from hflash.core.step import observe as hflash_observe
    from hflash.core.step import reset as hflash_reset
    from hflash.core.step import step as hflash_step
    from hflash.core.types import L_FAIL
    from hflash.plants.prior import Menu

    split_norm = str(split).strip().lower()
    if split_norm not in ("dev", "eval"):
        raise ValueError(f"split must be 'dev' or 'eval', got {split!r}")
    w_k0 = int(net.cfg.window if warmup_steps is None else warmup_steps)
    h_post = int(post_steps)
    if w_k0 < int(net.cfg.fast) + 1 or h_post < 32:
        raise ValueError(f"Invalid warmup_steps={w_k0}, post_steps={h_post}")

    dev = torch.device(device)
    amp_flag = bool(amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())
    seed_base = M4_DEV_SEED_BASE if split_norm == "dev" else M4_EVAL_SEED_BASE
    nc, nm = int(dims[0]), int(dims[1])
    b_n = int(b)
    fast_k = int(net.cfg.fast)
    menu = Menu(
        rate=(1.45, 0.80, 1.45, 1.85, 0.70),
        pace=1.25,
        move=1.65,
        step=1.65,
        proc=1.60,
        wander=1.80,
        exc=0.35,
        heavy=1.70,
        shift=1.70,
    )

    def _summarize_arm(
        loss_tb: torch.Tensor,
        fail_tb: torch.Tensor,
        trip_tb: torch.Tensor,
        tv_tb: torch.Tensor,
        reach_ok_tb: torch.Tensor,
        delay_ok_tb: torch.Tensor,
        ord_ok_tb: torch.Tensor,
        ord_exc_tb: torch.Tensor,
        dt_b: torch.Tensor,
        mask: torch.Tensor,
        *,
        k_first: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        # loss_tb: (T, B) float64
        t_len, b_sz = loss_tb.shape
        ev = fail_tb | trip_tb | (~torch.isfinite(loss_tb))
        stopped = torch.cummax(ev.to(torch.int64), dim=0).values.bool()
        eff = torch.where(stopped, torch.full_like(loss_tb, float(L_FAIL)), loss_tb.nan_to_num(float(L_FAIL)).clamp(0.0, float(L_FAIL)))
        j_all = window_loss(loss_tb, fail_tb, trip_tb, 0 if k_first is None else k_first)
        live = ~stopped
        tv_pre_fail = (tv_tb * live.to(torch.float64)).sum(dim=0)
        # First failure tick (None / t_len if never failed)
        has_fail = stopped[-1]
        first_fail_idx = torch.where(has_fail, stopped.to(torch.int64).argmax(dim=0), torch.full((b_sz,), t_len, dtype=torch.long))
        # Separated compliance metrics (#507):
        # 1) reachable_ref_margin: ~o.outside (delayed reachable ref + uncancelable/unreachable margin)
        # 2) delayed_ref_strict:   delayed ref without extra margin
        # 3) current_order:        pre-decision published order using true task lo/hi (NEVER display plo/phi)
        reach_step = reach_ok_tb & live
        delay_step = delay_ok_tb & live
        ord_step = ord_ok_tb & live
        reach_rate_u = reach_step.to(torch.float64).mean(dim=0)
        delay_rate_u = delay_step.to(torch.float64).mean(dim=0)
        ord_rate_u = ord_step.to(torch.float64).mean(dim=0)
        gap_rate_u = reach_rate_u - ord_rate_u
        cont_in_band_u = reach_step.all(dim=0).to(torch.float64)
        ord_cont_u = ord_step.all(dim=0).to(torch.float64)

        dt_f = dt_b.to(torch.float64)
        # Continuous current-order compliance streaks (max & shift-end tail) from effective delivery tick
        max_streak = torch.zeros(b_sz, dtype=torch.long)
        tail_streak = torch.zeros(b_sz, dtype=torch.long)
        for u_i in range(b_sz):
            k0_u = int(k_first[u_i].item()) if k_first is not None else 0
            k0_u = max(0, min(k0_u, t_len))
            seq = ord_step[k0_u:, u_i].tolist()
            cur_s = 0
            best_s = 0
            for ok_v in seq:
                if ok_v:
                    cur_s += 1
                    if cur_s > best_s:
                        best_s = cur_s
                else:
                    cur_s = 0
            max_streak[u_i] = best_s
            tail_streak[u_i] = cur_s
        ord_ticks_u = ord_step.sum(dim=0)
        reach_ticks_u = reach_step.sum(dim=0)
        delay_ticks_u = delay_step.sum(dim=0)
        ord_sec_u = ord_ticks_u.to(torch.float64) * dt_f
        max_streak_sec_u = max_streak.to(torch.float64) * dt_f
        tail_streak_sec_u = tail_streak.to(torch.float64) * dt_f
        ord_exc_int_u = (ord_exc_tb * live.to(torch.float64)).sum(dim=0)
        ord_exc_int_s_u = ord_exc_int_u * dt_f

        idx = mask.nonzero().flatten()
        n_sel = int(idx.numel())
        if n_sel == 0:
            return dict(n_units=0)

        def _t10(vec: torch.Tensor) -> float:
            k_top = max(1, (int(vec.numel()) + 9) // 10)
            return round(float(torch.topk(vec, k_top).values.mean().item()), 5)

        def _win(a_i: int, b_i: int) -> dict[str, Any]:
            if a_i >= t_len:
                return dict(mean_J=None, tail10_J=None, travel=None)
            end_i = min(t_len, b_i)
            seg_j = eff[a_i:end_i, idx].mean(dim=0)
            seg_tv = (tv_tb[a_i:end_i, idx] * live[a_i:end_i, idx].to(torch.float64)).sum(dim=0)
            return dict(
                mean_J=round(float(seg_j.mean().item()), 5),
                tail10_J=_t10(seg_j),
                travel=round(float(seg_tv.mean().item()), 5),
            )

        j_u = j_all[idx]
        f_u = has_fail[idx]
        ff_vals = first_fail_idx[idx][f_u]
        per_unit_comp = [
            dict(
                unit=int(u_i),
                dt_s=round(float(dt_f[u_i].item()), 4),
                reachable_ref_margin_ticks=int(reach_ticks_u[u_i].item()),
                delayed_ref_strict_ticks=int(delay_ticks_u[u_i].item()),
                current_order_ticks=int(ord_ticks_u[u_i].item()),
                unavoidable_delay_margin_gap_ticks=int((reach_ticks_u[u_i] - ord_ticks_u[u_i]).item()),
                current_order_max_streak_ticks=int(max_streak[u_i].item()),
                current_order_tail_streak_ticks=int(tail_streak[u_i].item()),
                current_order_excess_error_integral_s=round(float(ord_exc_int_s_u[u_i].item()), 5),
            )
            for u_i in idx.tolist()
        ]
        return dict(
            n_units=n_sel,
            mean_J=round(float(j_u.mean().item()), 5),
            median_J=round(float(j_u.median().item()), 5),
            tail10_J=_t10(j_u),
            safe_pct=round(float((~f_u).to(torch.float64).mean().item() * 100.0), 2),
            n_failed=int(f_u.sum().item()),
            first_fail_tick_mean=round(float(ff_vals.to(torch.float64).mean().item()), 2) if ff_vals.numel() > 0 else None,
            live_ticks_before_fail_mean=round(float(live[:, idx].to(torch.float64).sum(dim=0).mean().item()), 2),
            actual_travel_pre_fail_mean=round(float(tv_pre_fail[idx].mean().item()), 5),
            in_band_rate=round(float(reach_rate_u[idx].mean().item()), 5),
            reachable_ref_margin_in_band_rate=round(float(reach_rate_u[idx].mean().item()), 5),
            delayed_ref_strict_in_band_rate=round(float(delay_rate_u[idx].mean().item()), 5),
            current_order_in_band_rate=round(float(ord_rate_u[idx].mean().item()), 5),
            unavoidable_delay_margin_gap_rate=round(float(gap_rate_u[idx].mean().item()), 5),
            current_order_in_band_seconds_mean=round(float(ord_sec_u[idx].mean().item()), 4),
            current_order_max_streak_ticks_mean=round(float(max_streak[idx].to(torch.float64).mean().item()), 3),
            current_order_max_streak_seconds_mean=round(float(max_streak_sec_u[idx].mean().item()), 4),
            current_order_tail_streak_ticks_mean=round(float(tail_streak[idx].to(torch.float64).mean().item()), 3),
            current_order_tail_streak_seconds_mean=round(float(tail_streak_sec_u[idx].mean().item()), 4),
            current_order_excess_error_integral_mean=round(float(ord_exc_int_u[idx].mean().item()), 5),
            current_order_excess_error_integral_s_mean=round(float(ord_exc_int_s_u[idx].mean().item()), 5),
            continuous_in_band_rate=round(float(cont_in_band_u[idx].mean().item()), 5),
            current_order_continuous_in_band_rate=round(float(ord_cont_u[idx].mean().item()), 5),
            per_unit_compliance=per_unit_comp,
            win_0_32=_win(0, 32),
            win_32_128=_win(32, 128),
            win_128_end=_win(128, t_len),
            _per_unit_J=j_all,
            _per_unit_fail=has_fail,
        )

    @torch.inference_mode()
    def _run_batch(offset_i: int, *, unpaired: bool) -> dict[str, Any]:
        batch_seed = int(seed_base + 501_000 + int(offset_i))
        batch = hflash.build(
            b_n,
            seed=batch_seed,
            dims=(nc, nm),
            mixture=UNIVERSAL_M2_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            permute_slots=True,
            faults=0.65,
            stock_p=0.55,
            iz_p=0.55,
            menu=menu,
        )
        slew_b = batch.c["slew"].to(torch.float64).clamp_min(1e-8)
        mvm_b = batch.c["mvm"].to(torch.float64)
        n_mv_b = mvm_b.sum(dim=1).clamp_min(1.0)
        trk_b = batch.c["trk"] > 0
        zon_b = batch.c["zon"] > 0
        bandf_b = batch.c["bandf"].to(torch.float64)
        bandf_safe = bandf_b.clamp_min(1e-6)
        n_ctrl_b = (trk_b | zon_b).to(torch.float64).sum(dim=1).clamp_min(1.0)
        dt_b = batch.c["dt"].to(torch.float64)

        def _eval_step_compliance(
            st_after: Any,
            o_k: Any,
            sp_pre: torch.Tensor,
            task_k: Mapping[str, torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            reach_ok = (~o_k.outside).all(dim=1)
            delay_ok = (~(((o_k.err.abs() > 1.0) & trk_b) | ((o_k.viol > 0.0) & zon_b))).all(dim=1)
            yt64 = st_after.yt.to(torch.float64)
            sp64 = sp_pre.to(torch.float64)
            lo64 = task_k["lo"].to(torch.float64)
            hi64 = task_k["hi"].to(torch.float64)
            tv_ord = trk_b & ((yt64 - sp64).abs() > bandf_b)
            zv_ord = zon_b & ((yt64 < lo64) | (yt64 > hi64))
            ord_ok = (~(tv_ord | zv_ord)).all(dim=1)
            trk_exc = ((yt64 - sp64).abs() - bandf_b).clamp_min(0.0) / bandf_safe
            zon_exc = ((lo64 - yt64).clamp_min(0.0) + (yt64 - hi64).clamp_min(0.0)) / bandf_safe
            ord_exc = (
                torch.where(trk_b, trk_exc, torch.zeros_like(trk_exc))
                + torch.where(zon_b, zon_exc, torch.zeros_like(zon_exc))
            ).sum(dim=1) / n_ctrl_b
            return reach_ok, delay_ok, ord_ok, ord_exc

        def _make_ctl() -> AIOM4PublicController:
            c_obj = AIOM4PublicController(net, device=dev, paired=(not unpaired))
            c_obj.reset(batch.public_spec(units="normalized", unpaired=unpaired))
            return c_obj

        # 1. Arm 0: Direct t=0 cold-start baseline over 0..(W + post_steps - 1)
        st0 = hflash_reset(batch, calm=False)
        ctl0 = _make_ctl()
        l0_l, f0_l, p0_l, tv0_l = [], [], [], []
        r0_l, d0_l, o0_l, e0_l = [], [], [], []
        for k in range(w_k0 + h_post):
            obs_k = hflash_observe(batch, st0, k, units="normalized", unpaired=unpaired)
            a_k = ctl0.act(obs_k)
            xv_pre = st0.xv.to(torch.float64).clone()
            sp_pre = st0.target.clone()
            task_k = batch.task(batch.seg_at(k), k)
            st0, o_k = hflash_step(batch, st0, a_k, k, guard_mode="adaptive", calm=False, unpermute=True)
            l0_l.append(o_k.loss.to(torch.float64))
            f0_l.append(o_k.fail.to(torch.bool))
            p0_l.append(o_k.trip.to(torch.bool))
            tv0_l.append((((st0.xv.to(torch.float64) - xv_pre).abs() / slew_b) * mvm_b).sum(dim=1) / n_mv_b)
            rk, dk, ok, ek = _eval_step_compliance(st0, o_k, sp_pre, task_k)
            r0_l.append(rk)
            d0_l.append(dk)
            o0_l.append(ok)
            e0_l.append(ek)
        t0_full_loss = torch.stack(l0_l, dim=0)
        t0_full_fail = torch.stack(f0_l, dim=0)
        t0_full_trip = torch.stack(p0_l, dim=0)
        t0_full_tv = torch.stack(tv0_l, dim=0)
        t0_full_reach = torch.stack(r0_l, dim=0)
        t0_full_delay = torch.stack(d0_l, dim=0)
        t0_full_ord = torch.stack(o0_l, dim=0)
        t0_full_exc = torch.stack(e0_l, dim=0)

        # 2. Pre-handover incumbent prefix (0..W-1) using ACTUAL incumbent requests via observe_external_step (#502)
        st_pre = hflash_reset(batch, calm=False)
        inc_mpc = StaticMPC.from_batch(batch)
        inc_mpc.reset(batch.public_spec(units="normalized", unpaired=False))
        warm_ctl = _make_ctl()
        for k in range(w_k0):
            obs_inc = hflash_observe(batch, st_pre, k, units="normalized", unpaired=False)
            u_inc = inc_mpc.act(obs_inc)
            obs_pub = hflash_observe(batch, st_pre, k, units="normalized", unpaired=True) if unpaired else obs_inc
            warm_ctl.observe_external_step(obs_pub, u_inc)
            st_pre, _ = hflash_step(batch, st_pre, u_inc, k, guard_mode="adaptive", calm=False, unpermute=True)

        reached_w = ~(st_pre.fail | st_pre.tripped)

        def _clone_warm(*, flat_old: bool = False) -> AIOM4PublicController:
            c_new = _make_ctl()
            for attr, val in vars(warm_ctl).items():
                if attr in ("net", "_ctx", "_spec"):
                    continue
                setattr(c_new, attr, val.clone() if isinstance(val, torch.Tensor) else copy.deepcopy(val))
            c_new._ctx = None
            if flat_old and c_new._hist is not None:
                # Keep exact latest `fast` stored rows (plus tick W's incoming row = fast+1 identical fast inputs!),
                # exact same frame anchors, and exact same `_tick == W` refresh phase (#502).
                c_new._hist[:, :-fast_k] = c_new._hist[:, -fast_k : -fast_k + 1].clone()
            return c_new

        arm_names = ["A_full_history", "B_recent_fast_flat_old", "C_cold_reset_at_W", "D_incumbent_continues", "E_hold_from_W"]
        for sf in scale_factors:
            arm_names.append(f"A_scale_{sf}")

        arm_results: dict[str, dict[str, Any]] = {}
        first_fast_ref: Optional[torch.Tensor] = None
        for arm in arm_names:
            st_a = st_pre.clone()
            if arm == "D_incumbent_continues":
                inc_arm = copy.deepcopy(inc_mpc)
                ctl_arm = None
            elif arm == "E_hold_from_W":
                inc_arm = None
                ctl_arm = None
            elif arm == "C_cold_reset_at_W":
                inc_arm = None
                ctl_arm = _make_ctl()
            elif arm == "B_recent_fast_flat_old":
                inc_arm = None
                ctl_arm = _clone_warm(flat_old=True)
            else:
                inc_arm = None
                ctl_arm = _clone_warm(flat_old=False)

            scale_m = float(arm.split("A_scale_")[1]) if arm.startswith("A_scale_") else 1.0
            la, fa, pa, tva = [], [], [], []
            ra, da, oa, ea = [], [], [], []
            for k in range(w_k0, w_k0 + h_post):
                obs_k = hflash_observe(
                    batch,
                    st_a,
                    k,
                    units="normalized",
                    unpaired=(unpaired if arm != "D_incumbent_continues" else False),
                )
                if arm == "E_hold_from_W":
                    a_k = torch.zeros((b_n, nm), dtype=torch.float32)
                elif arm == "D_incumbent_continues":
                    assert inc_arm is not None
                    a_k = inc_arm.act(obs_k)
                else:
                    assert ctl_arm is not None
                    a_k = ctl_arm.act(obs_k) * scale_m
                    if scale_m != 1.0:
                        ctl_arm._prev_action = a_k.detach().to(device=ctl_arm.device).clone()
                    if k == w_k0 and ctl_arm._hist is not None:
                        if arm == "A_full_history":
                            first_fast_ref = ctl_arm._hist[:, -fast_k - 1 :].clone()
                        elif arm == "B_recent_fast_flat_old" and first_fast_ref is not None:
                            assert torch.equal(ctl_arm._hist[:, -fast_k - 1 :], first_fast_ref)
                xv_pre = st_a.xv.to(torch.float64).clone()
                sp_pre = st_a.target.clone()
                task_k = batch.task(batch.seg_at(k), k)
                st_a, o_k = hflash_step(batch, st_a, a_k, k, guard_mode="adaptive", calm=False, unpermute=True)
                la.append(o_k.loss.to(torch.float64))
                fa.append(o_k.fail.to(torch.bool))
                pa.append(o_k.trip.to(torch.bool))
                tva.append((((st_a.xv.to(torch.float64) - xv_pre).abs() / slew_b) * mvm_b).sum(dim=1) / n_mv_b)
                rk, dk, ok, ek = _eval_step_compliance(st_a, o_k, sp_pre, task_k)
                ra.append(rk)
                da.append(dk)
                oa.append(ok)
                ea.append(ek)
            arm_results[arm] = _summarize_arm(
                torch.stack(la, dim=0),
                torch.stack(fa, dim=0),
                torch.stack(pa, dim=0),
                torch.stack(tva, dim=0),
                torch.stack(ra, dim=0),
                torch.stack(da, dim=0),
                torch.stack(oa, dim=0),
                torch.stack(ea, dim=0),
                dt_b,
                reached_w,
            )

        t0_summary = _summarize_arm(
            t0_full_loss,
            t0_full_fail,
            t0_full_trip,
            t0_full_tv,
            t0_full_reach,
            t0_full_delay,
            t0_full_ord,
            t0_full_exc,
            dt_b,
            torch.ones(b_n, dtype=torch.bool),
            k_first=batch.k_first,
        )
        t0_post_summary = _summarize_arm(
            t0_full_loss[w_k0:],
            t0_full_fail[w_k0:],
            t0_full_trip[w_k0:],
            t0_full_tv[w_k0:],
            t0_full_reach[w_k0:],
            t0_full_delay[w_k0:],
            t0_full_ord[w_k0:],
            t0_full_exc[w_k0:],
            dt_b,
            torch.ones(b_n, dtype=torch.bool),
        )
        return dict(
            seed=batch_seed,
            n_total=b_n,
            n_reached_W=int(reached_w.sum().item()),
            n_incumbent_failed_before_W=int((~reached_w).sum().item()),
            reached_mask=reached_w,
            t0_cold_start_kfirst=t0_summary,
            t0_cold_start_post_W=t0_post_summary,
            arms=arm_results,
        )

    out_by_pairing: dict[str, Any] = {}
    for pair_key, is_unp in (("paired", False), ("unpaired", True)):
        batch_runs = [_run_batch(off_i, unpaired=is_unp) for off_i in seed_offsets]
        n_tot = sum(br["n_total"] for br in batch_runs)
        n_reach = sum(br["n_reached_W"] for br in batch_runs)
        n_pre_fail = sum(br["n_incumbent_failed_before_W"] for br in batch_runs)

        # Pool per-unit J & fail across all batches for reached_W units
        arm_names_all = list(batch_runs[0]["arms"].keys())
        pooled_J: dict[str, torch.Tensor] = {}
        pooled_fail: dict[str, torch.Tensor] = {}
        pooled_arms: dict[str, dict[str, Any]] = {}
        for an in arm_names_all:
            jv = torch.cat([br["arms"][an]["_per_unit_J"][br["reached_mask"]] for br in batch_runs], dim=0)
            fv = torch.cat([br["arms"][an]["_per_unit_fail"][br["reached_mask"]] for br in batch_runs], dim=0)
            pooled_J[an] = jv
            pooled_fail[an] = fv
            k_top = max(1, (int(jv.numel()) + 9) // 10)
            # Weighted means across batches for window stats & travel
            w_sum = max(1, n_reach)
            def _wmean(getter: Any) -> Optional[float]:
                vals = [(getter(br), br["n_reached_W"]) for br in batch_runs if br["n_reached_W"] > 0 and getter(br) is not None]
                if not vals:
                    return None
                return round(sum(v * w for v, w in vals) / float(sum(w for _, w in vals)), 5)

            pooled_arms[an] = dict(
                n_units=int(jv.numel()),
                mean_J=round(float(jv.mean().item()), 5) if jv.numel() else None,
                median_J=round(float(jv.median().item()), 5) if jv.numel() else None,
                tail10_J=round(float(torch.topk(jv, k_top).values.mean().item()), 5) if jv.numel() else None,
                safe_pct=round(float((~fv).to(torch.float64).mean().item() * 100.0), 2) if fv.numel() else None,
                n_failed=int(fv.sum().item()),
                win_0_32_J=_wmean(lambda br: br["arms"][an]["win_0_32"]["mean_J"]),
                win_32_128_J=_wmean(lambda br: br["arms"][an]["win_32_128"]["mean_J"]),
                win_128_end_J=_wmean(lambda br: br["arms"][an]["win_128_end"]["mean_J"]),
                actual_travel_pre_fail_mean=_wmean(lambda br: br["arms"][an]["actual_travel_pre_fail_mean"]),
                in_band_rate=_wmean(lambda br: br["arms"][an]["in_band_rate"]),
                reachable_ref_margin_in_band_rate=_wmean(lambda br: br["arms"][an]["reachable_ref_margin_in_band_rate"]),
                delayed_ref_strict_in_band_rate=_wmean(lambda br: br["arms"][an]["delayed_ref_strict_in_band_rate"]),
                current_order_in_band_rate=_wmean(lambda br: br["arms"][an]["current_order_in_band_rate"]),
                unavoidable_delay_margin_gap_rate=_wmean(lambda br: br["arms"][an]["unavoidable_delay_margin_gap_rate"]),
                current_order_in_band_seconds_mean=_wmean(lambda br: br["arms"][an]["current_order_in_band_seconds_mean"]),
                current_order_max_streak_ticks_mean=_wmean(lambda br: br["arms"][an]["current_order_max_streak_ticks_mean"]),
                current_order_max_streak_seconds_mean=_wmean(lambda br: br["arms"][an]["current_order_max_streak_seconds_mean"]),
                current_order_tail_streak_ticks_mean=_wmean(lambda br: br["arms"][an]["current_order_tail_streak_ticks_mean"]),
                current_order_tail_streak_seconds_mean=_wmean(lambda br: br["arms"][an]["current_order_tail_streak_seconds_mean"]),
                current_order_excess_error_integral_mean=_wmean(lambda br: br["arms"][an]["current_order_excess_error_integral_mean"]),
                current_order_excess_error_integral_s_mean=_wmean(lambda br: br["arms"][an]["current_order_excess_error_integral_s_mean"]),
            )

        # Paired comparisons on exact identical units
        jA = pooled_J["A_full_history"]
        jB = pooled_J["B_recent_fast_flat_old"]
        jC = pooled_J["C_cold_reset_at_W"]
        jD = pooled_J["D_incumbent_continues"]
        jE = pooled_J["E_hold_from_W"]

        def _paired_vs(x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
            if x.numel() == 0:
                return dict(n=0)
            diff = x - y
            return dict(
                n=int(x.numel()),
                mean_delta=round(float(diff.mean().item()), 5),
                median_delta=round(float(diff.median().item()), 5),
                n_strict_better=int((diff < -1e-6).sum().item()),
                n_strict_worse=int((diff > 1e-6).sum().item()),
            )

        # Stratify StaticMPC (D) <= Hold (E) vs StaticMPC (D) > Hold (E) (#502)
        mpc_valid = jD <= jE + 1e-6
        mpc_worse = ~mpc_valid

        def _stratum_summary(sm: torch.Tensor) -> dict[str, Any]:
            ns = int(sm.sum().item())
            if ns == 0:
                return dict(n_units=0)
            return dict(
                n_units=ns,
                A_full_history_J=round(float(jA[sm].mean().item()), 5),
                B_recent_fast_J=round(float(jB[sm].mean().item()), 5),
                C_cold_reset_J=round(float(jC[sm].mean().item()), 5),
                D_incumbent_J=round(float(jD[sm].mean().item()), 5),
                E_hold_J=round(float(jE[sm].mean().item()), 5),
                A_beats_hold=int((jA[sm] < jE[sm] - 1e-6).sum().item()),
                A_beats_incumbent=int((jA[sm] < jD[sm] - 1e-6).sum().item()),
            )

        # Strip internal tensors before returning
        batches_clean = []
        for br in batch_runs:
            b_arms = {}
            for an, av in br["arms"].items():
                b_arms[an] = {k: v for k, v in av.items() if not k.startswith("_")}
            batches_clean.append(
                dict(
                    seed=br["seed"],
                    n_total=br["n_total"],
                    n_reached_W=br["n_reached_W"],
                    n_incumbent_failed_before_W=br["n_incumbent_failed_before_W"],
                    t0_cold_start_kfirst={k: v for k, v in br["t0_cold_start_kfirst"].items() if not k.startswith("_")},
                    t0_cold_start_post_W={k: v for k, v in br["t0_cold_start_post_W"].items() if not k.startswith("_")},
                    arms=b_arms,
                )
            )

        out_by_pairing[pair_key] = dict(
            n_total_units=n_tot,
            n_reached_W=n_reach,
            n_incumbent_failed_before_W=n_pre_fail,
            arms=pooled_arms,
            paired_comparisons=dict(
                A_vs_E_hold=_paired_vs(jA, jE),
                B_vs_E_hold=_paired_vs(jB, jE),
                C_vs_E_hold=_paired_vs(jC, jE),
                A_vs_B_long_history=_paired_vs(jA, jB),
                B_vs_C_recent_and_frame=_paired_vs(jB, jC),
                A_vs_C_total_handover_history=_paired_vs(jA, jC),
                A_vs_D_incumbent=_paired_vs(jA, jD),
            ),
            stratification=dict(
                mpc_valid_le_hold=_stratum_summary(mpc_valid),
                mpc_worse_than_hold=_stratum_summary(mpc_worse),
            ),
            batches=batches_clean,
        )

    return dict(
        audit_version="m4-linear-mimo-handover-diag-v2",
        compliance_definitions=dict(
            reachable_ref_margin_in_band_rate="All controlled CVs inside Hflash delayed reachable ref + uncancelable/unreachable margin (~o.outside), pre-fail; backward-compatible alias `in_band_rate`.",
            delayed_ref_strict_in_band_rate="All controlled CVs inside delayed ref tolerance without extra margin (|o.err|<=1 for tracking, o.viol<=0 for zone), pre-fail.",
            current_order_in_band_rate="All controlled CVs inside pre-decision published order using true task `lo`/`hi` (NEVER display-padded `plo`/`phi`) and `bandf`, pre-fail (#507).",
            unavoidable_delay_margin_gap_rate="Difference (reachable_ref_margin_in_band_rate - current_order_in_band_rate) separating unavoidable delay/margin allowance from policy tracking error.",
        ),
        split=split_norm,
        dims=[nc, nm],
        b_per_batch=b_n,
        seed_offsets=list(int(x) for x in seed_offsets),
        warmup_steps=w_k0,
        post_steps=h_post,
        scale_factors=[float(x) for x in scale_factors],
        precision=amp_telemetry(amp_flag, dev),
        paired=out_by_pairing["paired"],
        unpaired=out_by_pairing["unpaired"],
    )


@torch.no_grad()
def horizon_truncation_audit(
    net: Any,
    *,
    base_steps: int = 128,
    extend_steps: int = 64,
    dims: tuple[int, int] = (12, 5),
    n_tickets: int = 12,
    b: int = 12,
    groups: int = 4,
    sigma: float = 0.14,
    seed: int = 871,
    iters: int = 12000,
    mix_profile: str = "v45_ablate_10",
    device: Any = "cpu",
    amp: bool = False,
) -> dict[str, Any]:
    """Measure RLOO finite-horizon truncation bias on shared-prefix branch continuations (#514).

    Rolls out `groups` noisy sibling branches for `base_steps` on `n_tickets` Hflash linear
    tickets of shape `dims`, then extends the EXACT same post-window physical states, queues,
    and exogenous disturbances by `extend_steps` under three continuations (`Hold`, `policy`,
    and `noisy`), keeping true terminations and stratifying by dead-time delay, MV authority,
    and near-order-change across both `scalar` and `bounded_lex` objectives.
    """
    import copy
    from aio.m4.arena import build_env, sample_ticket
    from aio.m4.rl import advantages, amp_telemetry, objective_episode_costs, roll

    cfg = net.cfg
    h_base = int(base_steps)
    h_ext = int(extend_steps)
    ref = int(cfg.refresh)
    if h_base <= 0 or h_ext <= 0 or (h_base % ref) != 0 or (h_ext % ref) != 0:
        raise ValueError(f"base_steps={h_base} and extend_steps={h_ext} must be positive multiples of refresh={ref}")
    nc, nm = int(dims[0]), int(dims[1])
    b_n = int(b)
    g_n = int(groups)
    if b_n < 1 or g_n < 2:
        raise ValueError(f"Expected b >= 1 and groups >= 2, got b={b_n}, groups={g_n}")

    dev = torch.device(device)
    amp_flag = bool(amp and dev.type == "cuda")
    net = net.to(dev).eval()

    tickets: list[int] = []
    for stp in range(1, max(int(iters), 1) + 1):
        d_t, _ = sample_ticket(int(seed), stp, int(iters), "mixed", str(mix_profile))
        if d_t.get("family") == "hflash_linear" and int(d_t.get("c", -1)) == nc and int(d_t.get("m", -1)) == nm:
            tickets.append(stp)
            if len(tickets) >= int(n_tickets):
                break
    if not tickets:
        raise ValueError(f"No hflash_linear {nc}x{nm} tickets found in mix_profile={mix_profile!r}")

    def _concat_roll(ep: dict[str, Any], tail: dict[str, Any]) -> dict[str, Any]:
        out = dict(ep)
        for k_f in ("scores", "cost_parts", "spec_band", "events", "ok", "noise", "cmd", "mu"):
            out[k_f] = torch.cat([ep[k_f], tail[k_f]], dim=1)
        return out

    def _strata(env_post: Any, ep: dict[str, Any]) -> list[dict[str, Any]]:
        batch = env_post._batch
        k0 = int(env_post._sim_k) - h_base
        k_lo = max(k0, k0 + h_base - min(32, h_base))
        k_hi = k0 + h_base + h_ext
        par0 = batch.params(batch.seg_at(k0))
        dead_t = par0["dead"][::g_n].detach().cpu().float() if "dead" in par0 else torch.zeros((b_n, 1, 1))
        max_delay = dead_t.reshape(b_n, -1).amax(dim=1).tolist()
        trk = batch.c["trk"][::g_n].detach().cpu() > 0
        zon = batch.c["zon"][::g_n].detach().cpu() > 0

        def _sig(k_t: int) -> torch.Tensor:
            tk = batch.task(batch.seg_at(k_t), k_t)
            return torch.cat(
                (
                    tk["tgt"][::g_n].detach().cpu() * trk,
                    tk["lo"][::g_n].detach().cpu() * zon,
                    tk["hi"][::g_n].detach().cpu() * zon,
                ),
                dim=1,
            )

        sig_ref = _sig(k_lo)
        order_changed = [False] * b_n
        for k_t in range(k_lo + 1, k_hi):
            diff_u = (_sig(k_t) - sig_ref).abs().amax(dim=1) > 1e-6
            for r_i in range(b_n):
                if bool(diff_u[r_i]):
                    order_changed[r_i] = True

        mvm = batch.c["mvm"][::g_n].detach().cpu() > 0.5
        if batch.mv_perm is not None:
            mvm = mvm.gather(1, batch.mv_perm[::g_n].detach().cpu())
        ok_tail = ep["ok"].detach().cpu().view(b_n, g_n, h_base, -1)[:, :, max(0, h_base - min(32, h_base)) :, :]
        rows_s: list[dict[str, Any]] = []
        for r_i in range(b_n):
            d_val = float(max_delay[r_i])
            d_bin = "low_delay(<=4)" if d_val <= 4.0 else ("mid_delay(4-10]" if d_val <= 10.0 else "high_delay(>10)")
            act_m = mvm[r_i]
            full_auth = bool(ok_tail[r_i, :, :, act_m].all().item()) if bool(act_m.any()) else False
            rows_s.append(
                dict(
                    max_delay=round(d_val, 3),
                    delay_bin=d_bin,
                    partial_auth=(not full_auth),
                    near_order_change=order_changed[r_i],
                )
            )
        return rows_s

    records: list[dict[str, Any]] = []
    for stp in tickets:
        desc, act_seed = sample_ticket(int(seed), stp, int(iters), "mixed", str(mix_profile))
        env = build_env(cfg, desc, b_n, h_base + h_ext, dev, archive_k=0)
        ep = roll(net, env, h_base, g_n, act_seed, float(sigma), amp=amp_flag)
        env.hist = ep["tape"][:, -int(cfg.window) - 1 :].clone()
        strata_u = _strata(env, ep)

        for arm in ("Hold", "policy", "noisy"):
            q_env = copy.deepcopy(env)
            tail = roll(
                net,
                q_env,
                h_ext,
                1,
                act_seed + 11,
                float(sigma) if arm == "noisy" else 0.0,
                amp=amp_flag,
                baseline=(lambda e_, _k: torch.zeros_like(e_.mob)) if arm == "Hold" else None,
            )
            full = _concat_roll(ep, tail)
            live0 = ep["started_live"].detach().cpu().view(b_n, g_n).all(-1)
            dead_base = (ep["events"].detach().cpu()[..., :2].sum(-1) > 0.5).view(b_n, g_n, h_base).any(-1)
            dead_tail = (tail["events"].detach().cpu()[..., :2].sum(-1) > 0.5).view(b_n, g_n, h_ext).any(-1)
            new_fail_tail = (~dead_base) & dead_tail
            all_alive_full = live0 & (~(dead_base | dead_tail)).all(-1)
            spec_f = full["spec_band"].detach().cpu().float()[..., 1].view(b_n, g_n, h_base + h_ext).mean(-1)
            cmd_f = full["cmd"].detach().cpu().float().abs().sum(-1).view(b_n, g_n, h_base + h_ext).sum(-1)

            s0 = h_base // 2
            s1 = max(s0, h_base - 32)
            s2 = max(s1, h_base - 16)
            bins = ((0, s0), (s0, s1), (s1, s2), (s2, h_base))

            for mode in ("scalar", "bounded_lex"):
                j_base = objective_episode_costs(ep, objective_mode=mode).detach().cpu().reshape(b_n, g_n).double()
                k_full = objective_episode_costs(full, objective_mode=mode).detach().cpu().reshape(b_n, g_n).double()
                aa = advantages(ep, objective_mode=mode)[:, :h_base].detach().cpu().view(b_n, g_n, h_base)
                bb = advantages(full, objective_mode=mode)[:, :h_base].detach().cpu().view(b_n, g_n, h_base)
                ok_g = ep["ok"].detach().cpu().view(b_n, g_n, h_base, -1).bool().any(-1)
                for r_i in range(b_n):
                    f_m = (aa[r_i] * bb[r_i] < 0) & (aa[r_i].abs() > 1e-6) & (bb[r_i].abs() > 1e-6)
                    flips = [
                        (
                            int((f_m[:, lo:hi] & ok_g[r_i, :, lo:hi]).sum().item()),
                            int(ok_g[r_i, :, lo:hi].sum().item()),
                        )
                        for lo, hi in bins
                    ]
                    best_m = j_base[r_i] <= j_base[r_i].min() + 1e-6
                    pick_idx = int(torch.where(best_m)[0][0].item())
                    opt_idx = int(k_full[r_i].argmin().item())
                    gap = float(k_full[r_i][best_m].min().item() - k_full[r_i].min().item())
                    min_k = float(k_full[r_i].min().item())
                    records.append(
                        dict(
                            ticket=stp,
                            row=r_i,
                            arm=arm,
                            mode=mode,
                            live0=bool(live0[r_i]),
                            alive_full=bool(all_alive_full[r_i]),
                            any_new_fail_tail=bool(new_fail_tail[r_i].any()),
                            pick_failed_tail=bool(new_fail_tail[r_i, pick_idx]),
                            gap=gap,
                            min_k=min_k,
                            rel_gap=gap / max(1e-6, min_k),
                            flipped=gap > 1e-6,
                            flips=flips,
                            travel_diff=float(cmd_f[r_i, pick_idx] - cmd_f[r_i, opt_idx]),
                            spec_diff=float(spec_f[r_i, pick_idx] - spec_f[r_i, opt_idx]),
                            **strata_u[r_i],
                        )
                    )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        n_s = len(sub)
        n_flip = sum(1 for x in sub if x["flipped"])
        sum_gap = sum(x["gap"] for x in sub)
        sum_mink = sum(x["min_k"] for x in sub)
        return dict(
            n=n_s,
            n_flip=n_flip,
            flip_pct=round(100.0 * n_flip / n_s, 2),
            regret_pct=round(100.0 * sum_gap / max(1e-9, sum_mink), 3),
            gt_1pct=sum(1 for x in sub if x["rel_gap"] > 0.01),
            gt_5pct=sum(1 for x in sub if x["rel_gap"] > 0.05),
            gt_10pct=sum(1 for x in sub if x["rel_gap"] > 0.10),
            new_fail_tail=sum(1 for x in sub if x["any_new_fail_tail"]),
            pick_failed_tail=sum(1 for x in sub if x["pick_failed_tail"]),
            mean_travel_diff=round(sum(x["travel_diff"] for x in sub) / n_s, 4),
            mean_spec_diff=round(sum(x["spec_diff"] for x in sub) / n_s, 4),
            adv_flip_bins=[
                dict(
                    flips=sum(x["flips"][bi][0] for x in sub),
                    total=sum(x["flips"][bi][1] for x in sub),
                    pct=round(100.0 * sum(x["flips"][bi][0] for x in sub) / max(1, sum(x["flips"][bi][1] for x in sub)), 2),
                )
                for bi in range(4)
            ],
        )

    arms_out: dict[str, Any] = {}
    for mode in ("scalar", "bounded_lex"):
        arms_out[mode] = {}
        for arm in ("Hold", "policy", "noisy"):
            live_all = [x for x in records if x["mode"] == mode and x["arm"] == arm and x["live0"]]
            alive_ok = [x for x in live_all if x["alive_full"]]
            arms_out[mode][arm] = dict(
                all_live_incl_fail=_agg(live_all),
                all_alive_only=_agg(alive_ok),
                strata={
                    "low_delay(<=4)": _agg([x for x in live_all if x["delay_bin"] == "low_delay(<=4)"]),
                    "mid_delay(4-10]": _agg([x for x in live_all if x["delay_bin"] == "mid_delay(4-10]"]),
                    "high_delay(>10)": _agg([x for x in live_all if x["delay_bin"] == "high_delay(>10)"]),
                    "full_auth": _agg([x for x in live_all if not x["partial_auth"]]),
                    "partial_auth": _agg([x for x in live_all if x["partial_auth"]]),
                    "steady_order": _agg([x for x in live_all if not x["near_order_change"]]),
                    "near_order_change": _agg([x for x in live_all if x["near_order_change"]]),
                },
            )

    return dict(
        audit_version="m4-horizon-truncation-audit-v1",
        base_steps=h_base,
        extend_steps=h_ext,
        dims=[nc, nm],
        b=b_n,
        groups=g_n,
        sigma=float(sigma),
        seed=int(seed),
        mix_profile=str(mix_profile),
        tickets=tickets,
        precision=amp_telemetry(amp_flag, dev),
        arms=arms_out,
    )






