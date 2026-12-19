"""Physical-time, multi-rate synthetic industrial plant generator (`PhysicalField`).

Decouples continuous-time physical plant parameters (`tau_phys`, `L_phys`,
`rate_per_sec`, `u_eq`, `y_eq`, `gain`, physical event timings) from the control
sampling period `dt`, enabling exact same-plant multi-rate evaluation via
`dt_override`, 4-substep inter-sample integration & limit/trip detection,
randomized steady-state operating points (`randomize_u_eq=True`), 20 industrial
regimes, multi-segment archive histories (`archive_k` in `0, 1, 2, 4`), and
optional archive corruption (`wrong_archive_prob`).

All physics, costs, and observation assembly run in pure PyTorch FP32 with zero
CPU-GPU synchronizations inside `step()` and exact exogenous cloning via `fork(G)`.
"""
from __future__ import annotations

import math
from typing import Any

import torch

F_REC: int = 10
F_SPEC: int = 6
F_PRIOR: int = 3

PHYSICAL_REGIMES: tuple[str, ...] = (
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
    "long_deadtime_64",
    "multi_rate",
    "delayed_lab",
    "econ_dispatch",
)

HISTORIES: tuple[str, ...] = ("random", "quiet", "pi", "joint", "confounded_pi")
PRIORS: tuple[str, ...] = ("full", "none", "mixed")


def _fork_env(self: Any, groups: int) -> None:
    """Replicate all per-plant batched tensors across `groups` sibling rollouts."""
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


class PhysicalField:
    """Physical-time multi-rate GPU-batched industrial plant arena across 20 regimes.

    Produces causal observations `(B, W+1, C+M, 10)`, optional multi-segment archive
    `(B, K, W+1, C+M, 10)`, public `spec (B, C+M, 6)`, and `prior (B, C, M, 3)`.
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
        dt_override: float | torch.Tensor | None = None,
        substeps: int = 4,
        randomize_u_eq: bool = True,
        archive_k: int | None = None,
        wrong_archive_prob: float = 0.0,
    ) -> None:
        if regime not in PHYSICAL_REGIMES:
            raise ValueError(f"Unsupported regime: {regime!r}")
        if history not in HISTORIES:
            raise ValueError(f"Unsupported history: {history!r}")
        if prior not in PRIORS:
            raise ValueError(f"Unsupported prior: {prior!r}")
        if b < 1 or c < 1 or m < 1 or steps < 1:
            raise ValueError("b, c, m, steps must be positive integers")
        if int(substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        if not (0.0 <= float(wrong_archive_prob) <= 1.0):
            raise ValueError(f"wrong_archive_prob must be in [0, 1], got {wrong_archive_prob}")

        win = int(cfg.window)
        if win < 4:
            raise ValueError(f"cfg.window must be >= 4, got {win}")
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
        self.history_kind = history
        self.substeps = int(substeps)
        self.randomize_u_eq = bool(randomize_u_eq)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.trip_limit = 2.6

        # Separate RNG streams: g_plant is strictly independent of (dt_override, steps, archive_k)
        # so re-running with a different dt_override produces the EXACT same physical plant.
        g_plant = torch.Generator(device=dev).manual_seed(int(seed))
        traj_seed = (int(seed) * 1_000_003 + 0x51A7F3C9) & 0x7FFFFFFF
        g_traj = torch.Generator(device=dev).manual_seed(traj_seed)

        def u_p(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g_plant, device=dev, dtype=torch.float32)

        def u_t(*shape: int) -> torch.Tensor:
            return torch.rand(shape, generator=g_traj, device=dev, dtype=torch.float32)

        def zero(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, device=dev, dtype=torch.float32)

        # ------------------------------------------------------------------
        # 1. Draw intrinsic continuous-time physical parameters from g_plant
        # ------------------------------------------------------------------
        if regime == "multi_rate":
            self.dt_nom = (math.log(0.5) + u_p(self.b) * math.log(120.0)).exp()
        else:
            self.dt_nom = (u_p(self.b) * math.log(120.0) - 0.4).exp()

        if regime == "multi_rate":
            # Log-uniform tau_phys / dt_nom in [0.3, 300.0].
            ratio = (math.log(0.3) + u_p(self.b, self.m) * math.log(300.0 / 0.3)).exp()
            self.tau_phys = ratio * self.dt_nom[:, None]
            # Stratified deadtime across {0, 1..4, 5..16} ticks at dt_nom.
            band_u = u_p(self.b, self.m)
            sub_u = u_p(self.b, self.m)
            d_mid = (1.0 + torch.floor(sub_u * 4.0)).clamp(1.0, 4.0)
            d_hi = (5.0 + torch.floor(sub_u * 12.0)).clamp(5.0, 16.0)
            delay_nom = torch.where(band_u < 0.25, zero(self.b, self.m), torch.where(band_u < 0.60, d_mid, d_hi))
            self.L_phys = delay_nom * self.dt_nom[:, None]
        elif regime == "long_deadtime_64":
            self.tau_phys = (2.5 + u_p(self.b, self.m) * 10.0) * self.dt_nom[:, None]
            # Stratified deadtime bands spanning [17..28, 29..40, 41..52, 53..64] ticks.
            row_ix = torch.arange(self.b, device=dev)[:, None]
            col_ix = torch.arange(self.m, device=dev)[None, :]
            band = (row_ix + col_ix) % 4
            lo_b = 17.0 + 12.0 * band.float()
            delay_nom = (lo_b + torch.floor(u_p(self.b, self.m) * 12.0)).clamp(17.0, 64.0)
            self.L_phys = delay_nom * self.dt_nom[:, None]
        elif regime == "long_deadtime":
            self.tau_phys = (2.0 + u_p(self.b, self.m) * 6.0) * self.dt_nom[:, None]
            delay_nom = (8.0 + torch.floor(u_p(self.b, self.m) * 25.0)).clamp(8.0, 32.0)
            self.L_phys = delay_nom * self.dt_nom[:, None]
        elif regime == "slow":
            self.tau_phys = (1.2 + u_p(self.b, self.m) * 7.0) * self.dt_nom[:, None]
            delay_nom = torch.floor(u_p(self.b, self.m) * 12.0)
            self.L_phys = delay_nom * self.dt_nom[:, None]
        else:
            self.tau_phys = (1.2 + u_p(self.b, self.m) * 4.2) * self.dt_nom[:, None]
            delay_nom = torch.floor(u_p(self.b, self.m) * 3.0)
            self.L_phys = delay_nom * self.dt_nom[:, None]

        if regime == "cascade":
            inner_nom = 0.3 + 0.4 * u_p(self.b, self.m)
            self.tau_inner_phys = -self.dt_nom[:, None] / torch.log1p(-inner_nom)
        else:
            self.tau_inner_phys = zero(self.b, self.m)

        self.inv = (0.6 + 0.7 * u_p(self.b, self.m)) if regime == "inverse" else zero(self.b, self.m)
        self.stick = (0.04 + 0.10 * u_p(self.b, self.m)) if regime == "stiction" else zero(self.b, self.m)

        # Random axis relabeling; private indices never exposed in public obs.
        self.mix = (u_p(self.b, self.c, 1) * self.m).long()
        keys = u_p(self.b, self.m).argsort(dim=1)
        if self.c >= self.m:
            self.mix[:, : self.m, 0] = keys
        j_ix = torch.arange(self.m, device=dev)
        prim = self.mix == j_ix[None, None, :]
        open_edge = prim | (u_p(self.b, self.c, self.m) < min(1.0, 2.0 / self.m))
        mult = torch.where(prim, 1.0, 0.24)
        self.gain = (
            open_edge
            * mult
            * (0.63 + 0.79 * u_p(self.b, self.c, self.m))
            * torch.where(u_p(self.b, self.c, self.m) < 0.5, 1.0, -1.0)
        )
        if regime == "coupled" and min(self.c, self.m) > 1:
            base_c = torch.tensor([[1.0, 0.84], [0.90, 1.0]], device=dev, dtype=torch.float32)
            self.gain[:, :2, :2] = base_c * (1.0 + 0.1 * u_p(self.b, 1, 1))

        known = torch.ones_like(self.gain)
        if prior == "mixed":
            known = (u_p(self.b, self.c, self.m) < 0.65).float()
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

        rate_nom = float(rate) * (0.77 + 0.43 * u_p(self.b, self.m))
        self.rate_per_sec = rate_nom / self.dt_nom[:, None]
        self.move_weight = 0.018 + 0.048 * u_p(self.b, 1)
        self.integral = (u_p(self.b, self.c) < 0.55).float() if regime == "inventory" else zero(self.b, self.c)
        self.stock_lambda = (-math.log(0.986)) / self.dt_nom[:, None]
        self.stock_gain = 0.083 / (1.0 - 0.986)

        read_prob = 0.80 if regime == "stiction" else 0.65
        self.read = (u_p(self.b, self.m) < read_prob).float()
        self.role = zero(self.b, self.m) + (0.5 if regime == "cascade" else 1.0)
        self.zmask = zero(self.b, self.c)
        if regime == "zone" and self.c > 1:
            self.zmask[:, -1] = 1.0
        self.weights = 1.0 + 3.0 * self.zmask

        if regime == "econ_dispatch":
            self.price = 0.04 + 0.12 * u_p(self.b, self.m)
        else:
            self.price = zero(self.b, self.m)

        # Un-timestamped ZOH + coarse quantization physical parameters.
        self.zoh_period_s = (4.0 + torch.floor(u_p(self.b, self.c) * 5.0)).clamp(4.0, 8.0) * self.dt_nom[:, None]
        self.zoh_phase_frac = u_p(self.b, self.c)
        self.quant_step = 0.02 + 0.08 * u_p(self.b, self.c)

        # Causal delayed lab/analyzer physical parameters (for delayed_lab).
        lab_mask = u_p(self.b, self.c) < 0.75
        lab_mask[:, 0] = True
        self.lab_mask = lab_mask if regime == "delayed_lab" else torch.zeros(self.b, self.c, device=dev, dtype=torch.bool)
        self.lab_period_s = (3.0 + torch.floor(u_p(self.b, self.c) * 6.0)).clamp(3.0, 8.0) * self.dt_nom[:, None]
        self.lab_phase_frac = u_p(self.b, self.c)
        self.lab_lag_s = (1.0 + torch.floor(u_p(self.b, self.c) * 2.0)).clamp(1.0, 2.0) * self.dt_nom[:, None]

        if regime == "boundary_quiet":
            self.noise_scale = 0.0005 + 0.0025 * u_p(self.b, 1, 1)
        else:
            self.noise_scale = 0.001 + 0.015 * u_p(self.b, 1, 1)

        dirs = self.gain.sign()
        self.base_pair = dirs * prim

        # Randomized steady-state operating point (prevents spurious q -> 0 shortcut).
        if regime == "boundary_quiet":
            u0_sign = torch.where(u_p(self.b, self.m) < 0.5, 1.0, -1.0)
            self.u_eq = u0_sign * (0.90 + 0.07 * u_p(self.b, self.m))
            self.y_eq = (2.0 * u_p(self.b, self.c) - 1.0) * 0.45
        elif self.randomize_u_eq:
            self.u_eq = (2.0 * u_p(self.b, self.m) - 1.0) * 0.92
            self.y_eq = (2.0 * u_p(self.b, self.c) - 1.0) * 0.45
            if regime == "zone" and self.c > 1:
                self.y_eq[:, -1] = 0.0
        else:
            self.u_eq = zero(self.b, self.m)
            self.y_eq = zero(self.b, self.c)

        # Compute exact equilibrium load0 and stock0 so zero action gives zero drift across all 20 regimes.
        if regime == "nonlinear":
            phys_pre = torch.atanh((self.y_eq / 1.28).clamp(-0.95, 0.95)) / 0.91
        else:
            phys_pre = self.y_eq
        y_lin_eq = torch.where(self.integral > 0.5, phys_pre / self.stock_gain, phys_pre)
        self.load0 = y_lin_eq - torch.bmm(self.gain, self.u_eq.unsqueeze(-1)).squeeze(-1)
        self.stock0 = self.stock_gain * y_lin_eq

        # Intrinsic episode goals, disturbance, and outage mask (independent of dt_override).
        u_g1_raw = (2.0 * u_p(self.b, self.m) - 1.0) * (0.52 if self.randomize_u_eq else 0.59)
        u_g2_raw = (2.0 * u_p(self.b, self.m) - 1.0) * (0.52 if self.randomize_u_eq else 0.59)
        d_load_raw = (u_p(self.b, self.c) - 0.5) * 0.48
        self.lost = (u_p(self.b, self.m) < 0.4).float()

        if regime in ("quiet", "boundary_quiet"):
            self.goal1 = self.y_eq.clone()
            self.goal2 = self.y_eq.clone()
            self.load1 = self.load0.clone()
        else:
            u_g1 = (self.u_eq + u_g1_raw).clamp(-0.95, 0.95) if self.randomize_u_eq else u_g1_raw
            u_g2 = (self.u_eq + u_g2_raw).clamp(-0.95, 0.95) if self.randomize_u_eq else u_g2_raw
            g1_lin = self.y_eq + torch.bmm(self.gain, (u_g1 - self.u_eq).unsqueeze(-1)).squeeze(-1)
            g2_lin = self.y_eq + torch.bmm(self.gain, (u_g2 - self.u_eq).unsqueeze(-1)).squeeze(-1)
            if regime == "nonlinear":
                self.goal1 = (1.28 * torch.tanh(0.91 * g1_lin)).clamp(-1.15, 1.15)
                self.goal2 = (1.28 * torch.tanh(0.91 * g2_lin)).clamp(-1.15, 1.15)
            else:
                self.goal1 = g1_lin.clamp(-1.2, 1.2)
                self.goal2 = g2_lin.clamp(-1.2, 1.2)
            self.load1 = self.load0 + d_load_raw
            if regime == "zone" and self.c > 1:
                self.goal1[:, -1] = 0.0
                self.goal2[:, -1] = 0.0

        # ------------------------------------------------------------------
        # 2. Discretize physical plant at chosen control period `self.dt`
        # ------------------------------------------------------------------
        if dt_override is None:
            self.dt = self.dt_nom.clone()
        elif isinstance(dt_override, torch.Tensor):
            self.dt = dt_override.to(device=dev, dtype=torch.float32).reshape(self.b).clamp_min(1e-3)
        else:
            self.dt = torch.full((self.b,), max(float(dt_override), 1e-3), device=dev, dtype=torch.float32)

        self.dt_scale = (self.dt / self.dt_nom).clamp(0.05, 20.0)
        self.rate = (self.rate_per_sec * self.dt[:, None]).clamp(0.01, 1.0)
        sub_dt = self.dt[:, None] / float(self.substeps)
        self.sub_alpha = -torch.expm1(-sub_dt / self.tau_phys.clamp_min(1e-4))
        self.sub_fast_a = -torch.expm1(-4.0 * sub_dt / self.tau_phys.clamp_min(1e-4))
        self.alpha = -torch.expm1(-self.dt[:, None] / self.tau_phys.clamp_min(1e-4))
        self.fast_a = -torch.expm1(-4.0 * self.dt[:, None] / self.tau_phys.clamp_min(1e-4))
        self.sub_stock_decay = torch.exp(-self.stock_lambda * sub_dt)
        self.inner = torch.where(
            self.tau_inner_phys > 0.0,
            -torch.expm1(-self.dt[:, None] / self.tau_inner_phys.clamp_min(1e-4)),
            torch.ones_like(self.tau_inner_phys),
        )

        # Substep-resolution circular delay buffer (exact causality + multi-rate fidelity).
        delay_sub_raw = torch.round(self.L_phys / sub_dt).long().clamp_min(0)
        delay_ticks_raw = torch.round(self.L_phys / self.dt[:, None]).long().clamp_min(0)
        if dt_override is None:
            max_ticks_map = {
                "long_deadtime_64": 64,
                "long_deadtime": 32,
                "multi_rate": 16,
                "slow": 12,
            }
            max_ticks = max_ticks_map.get(regime, 4)
            self.sub_length = max(16, max_ticks * self.substeps + 8)
            self.length = max_ticks + 4
        else:
            max_need = min(2048, int(delay_sub_raw.max().item()) + 8)
            self.sub_length = max(16, max_need)
            self.length = max(8, (self.sub_length // self.substeps) + 2)

        self.delay_sub = delay_sub_raw.clamp(max=self.sub_length - 2)
        self.delay = delay_ticks_raw.clamp(max=(self.sub_length - 2) // self.substeps)
        self.buf_sub = self.u_eq[:, None, :].expand(self.b, self.sub_length, self.m).clone()

        self.zoh_period = torch.round(self.zoh_period_s / self.dt[:, None]).long().clamp(4, 16)
        self.zoh_phase = (self.zoh_phase_frac * self.zoh_period.float()).long()
        self.zoh_y = zero(self.b, self.c)

        self.lab_period = torch.round(self.lab_period_s / self.dt[:, None]).long().clamp(3, 16)
        self.lab_phase = (self.lab_phase_frac * self.lab_period.float()).long()
        self.lab_lag = torch.round(self.lab_lag_s / self.dt[:, None]).long().clamp(1, 4)
        self.lab_buf = zero(self.b, 8, self.c)
        self.lab_y = zero(self.b, self.c)
        self.lab_age_ticks = torch.where(self.lab_mask, self.lab_lag.float(), zero(self.b, self.c))

        # Physical event clocks (aligned in seconds across different dt_override).
        self.episode_phys_s = float(self.steps) * self.dt
        self.t_load_s = self.episode_phys_s / 3.0
        self.t_shift_s = self.episode_phys_s / 2.0
        self.t_outage_start_s = self.episode_phys_s / 4.0
        self.t_outage_end_s = (3.0 * self.episode_phys_s) / 4.0
        self._load_applied = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self._shift_applied = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self._outage_started = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self._outage_ended = torch.zeros(self.b, device=dev, dtype=torch.bool)

        cm = zero(self.b, self.c)
        mm = zero(self.b, self.m)
        self.spec = torch.cat(
            (
                torch.stack((cm - 2.2, cm + 2.2, cm + 0.15, self.weights, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + self.move_weight, mm, self.price), dim=-1),
            ),
            dim=1,
        )

        # Initialize dynamic state at exact equilibrium (u_eq, y_eq, load0, stock0).
        self.q = self.u_eq.clone()
        self.a = self.u_eq.clone()
        self.pole = self.u_eq.clone()
        self.fast_pole = self.u_eq.clone()
        self.stock = self.stock0.clone()
        self.load = self.load0.clone()
        self.phys = self.y_eq.clone()
        self.y = self.y_eq.clone()
        self.target = self.y_eq.clone()
        self.mob = zero(self.b, self.m) + 1.0
        self.dead = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.time = 0
        self.ptr_sub = 0

        self._sub_peak_viol = zero(self.b)
        self._sub_trip = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)

        self.snap = zero(self.b, self.c + self.m, F_REC)
        self.snap[:, :, 1] = 1.0
        self.snap[:, self.c :, 5] = self.read
        self.snap[:, self.c :, 7] = 1.0
        self.snap[:, self.c :, 8] = 1.0
        self.snap[:, self.c :, 9] = self.role

        # ------------------------------------------------------------------
        # 3. Generate prehistory + multi-segment archive from g_traj
        # ------------------------------------------------------------------
        self.noise = torch.randn(self.b, self.w + self.steps + 1, self.c, generator=g_traj, device=dev) * self.noise_scale
        full_hist = zero(self.b, self.w + 1, self.c + self.m, F_REC)
        zero_cmd = zero(self.b, self.m)
        self._record(zero_cmd, 0)
        full_hist[:, 0] = self.snap

        if regime in ("quiet", "boundary_quiet") or history == "quiet":
            for k in range(self.w):
                self._advance(zero_cmd)
                self._record(zero_cmd, k + 1)
                full_hist[:, k + 1] = self.snap
        else:
            base = self.base_pair.transpose(1, 2)
            step_idx = 0

            # Archive segments (0 .. k_arch - 1): distinct operating stories when k_arch > 1.
            for seg in range(k_arch):
                seg_kind = seg % 4
                renew_p = 0.08 if regime in ("long_deadtime", "long_deadtime_64") else 0.14
                renew = u_t(self.b, win, self.m) < renew_p
                idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * renew).cummax(dim=1).values
                req_d = (u_t(self.b, win + 1, self.m) * 2.0 - 1.0) * 0.42
                req_d[:, 0] = 0.0
                req = (self.u_eq[:, None, :] + req_d.gather(1, idx)).clamp(-0.96, 0.96)
                if history == "joint" or regime == "correlated":
                    delta0 = req[:, :, :1] - self.u_eq[:, None, :1]
                    req = (self.u_eq[:, None, :] + delta0.expand(-1, -1, self.m)).clamp(-0.96, 0.96)

                sp_steps = self.y_eq[:, None, :] + (u_t(self.b, win // 16 + 2, self.c) * 2.0 - 1.0) * 0.42
                d_pulse = (u_t(self.b, self.c) * 2.0 - 1.0) * 0.36
                sat_sel = u_t(self.b, self.m) < 0.40
                sat_sel[:, 0] = True
                sat_sign = torch.where(u_t(self.b, self.m) < 0.5, 1.0, -1.0)
                sat_q = torch.where(sat_sel, sat_sign * (0.95 + 0.05 * u_t(self.b, self.m)), self.u_eq)
                q1, q3 = win // 4, (3 * win) // 4
                prev_sig = zero(self.b, self.m)

                for k in range(win):
                    if seg_kind == 0:
                        # Setpoint change segment.
                        if k % 16 == 0:
                            self.target = sp_steps[:, k // 16].clamp(-1.1, 1.1)
                        if history == "pi":
                            move = 0.32 * torch.bmm(base, (self.target - self.y).unsqueeze(-1)).squeeze(-1)
                        else:
                            move = req[:, k] - self.q
                    elif seg_kind == 1:
                        # Load disturbance pulse segment.
                        self.load = (self.load0 + d_pulse) if (q1 <= k < q3) else self.load0
                        err_h = self.target - self.y
                        sig = torch.bmm(base, err_h.unsqueeze(-1)).squeeze(-1)
                        move = 0.25 * (sig - prev_sig) + 0.20 * sig
                        prev_sig = sig
                    elif seg_kind == 2:
                        # Near-saturation excursion segment.
                        q_des = sat_q if (q1 <= k < q3) else self.u_eq
                        move = q_des - self.q
                    else:
                        # Calm steady baseline segment.
                        q_des = (self.u_eq + 0.04 * (req[:, k] - self.u_eq)).clamp(-0.96, 0.96)
                        move = q_des - self.q

                    f = (move / self.rate).clamp(-1.0, 1.0)
                    self._advance(f)
                    step_idx += 1
                    self._record(f, step_idx)
                    full_hist[:, step_idx] = self.snap

                self.load = self.load0.clone()

            # Recent history segment (becomes `self.hist`, leading directly into takeover).
            renew_p = 0.08 if regime in ("long_deadtime", "long_deadtime_64") else 0.14
            renew = u_t(self.b, win, self.m) < renew_p
            idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * renew).cummax(dim=1).values
            req_d = (u_t(self.b, win + 1, self.m) * 2.0 - 1.0) * 0.45
            req_d[:, 0] = 0.0
            req = (self.u_eq[:, None, :] + req_d.gather(1, idx)).clamp(-0.96, 0.96)
            if history == "joint" or regime == "correlated":
                delta0 = req[:, :, :1] - self.u_eq[:, None, :1]
                req = (self.u_eq[:, None, :] + delta0.expand(-1, -1, self.m)).clamp(-0.96, 0.96)
            if k_arch > 0 and history not in ("quiet", "confounded_pi"):
                stale = u_t(self.b, 1, 1) < 0.22
                req = torch.where(stale, req[:, :1], req)

            sp_off = (u_t(self.b, 1, self.m) * 0.40 - 0.20)
            if history == "confounded_pi":
                d_renew = u_t(self.b, win, self.c) < 0.11
                d_idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * d_renew).cummax(dim=1).values
                d_raw = (u_t(self.b, win + 1, self.c) * 2.0 - 1.0) * 0.40
                d_raw[:, 0] = 0.0
                d_hist = self.load0[:, None, :] + d_raw.gather(1, d_idx)
                sp_nudge = self.y_eq[:, None, :] + (u_t(self.b, win // 29 + 2, self.c) * 2.0 - 1.0) * 0.14
                prev_sig = zero(self.b, self.m)
                for k in range(win):
                    self.load = d_hist[:, k]
                    if k % 29 == 0:
                        self.target = sp_nudge[:, k // 29]
                    err_h = self.target - self.y
                    sig = torch.bmm(base, err_h.unsqueeze(-1)).squeeze(-1)
                    move = 0.30 * (sig - prev_sig) + 0.22 * sig
                    prev_sig = sig
                    f = (move / self.rate).clamp(-1.0, 1.0)
                    self._advance(f)
                    step_idx += 1
                    self._record(f, step_idx)
                    full_hist[:, step_idx] = self.snap
                # Keep prehistory load continuous at takeover with reachable goals.
                self.goal1 = (
                    torch.bmm(self.gain, ((2.0 * u_t(self.b, self.m) - 1.0) * 0.45).unsqueeze(-1)).squeeze(-1)
                    + self.load
                ).clamp(-1.2, 1.2)
                self.goal2 = (
                    torch.bmm(self.gain, ((2.0 * u_t(self.b, self.m) - 1.0) * 0.45).unsqueeze(-1)).squeeze(-1)
                    + self.load
                ).clamp(-1.2, 1.2)
                self.load1 = self.load + (u_t(self.b, self.c) - 0.5) * 0.40
            else:
                for k in range(win):
                    if history == "pi":
                        if k % 17 == 0:
                            u_sp = (req[:, k] + sp_off[:, 0]).clamp(-0.95, 0.95)
                            self.target = (
                                self.y_eq + torch.bmm(self.gain, (u_sp - self.u_eq).unsqueeze(-1)).squeeze(-1)
                            ).clamp(-1.2, 1.2)
                        move = 0.35 * torch.bmm(base, (self.target - self.y).unsqueeze(-1)).squeeze(-1)
                    else:
                        move = req[:, k] - self.q
                    f = (move / self.rate).clamp(-1.0, 1.0)
                    self._advance(f)
                    step_idx += 1
                    self._record(f, step_idx)
                    full_hist[:, step_idx] = self.snap

        self.time = 0
        self.target = self.goal1
        self.snap[:, : self.c, 3] = self.target
        full_hist[:, -1] = self.snap
        self.dead.zero_()

        self.archive: torch.Tensor | None = None
        self.archive_corrupted = torch.zeros(self.b, device=dev, dtype=torch.bool)
        if k_arch > 0:
            chunks = [full_hist[:, s * win : (s + 1) * win + 1] for s in range(k_arch)]
            self.archive = torch.stack(chunks, dim=1).clone()
            self.hist = full_hist[:, -win - 1 :].clone()
            if self.wrong_archive_prob > 0.0:
                corrupt_mask = u_t(self.b) < self.wrong_archive_prob
                self.archive_corrupted = corrupt_mask
                if self.b >= 2:
                    corrupted = self.archive.roll(1, dims=0)
                else:
                    corrupted = self.archive.clone()
                    corrupted[..., : self.c, 0] = -corrupted[..., : self.c, 0]
                    corrupted[..., self.c :, 3] = -corrupted[..., self.c :, 3]
                self.archive = torch.where(corrupt_mask[:, None, None, None, None], corrupted, self.archive)
        else:
            self.hist = full_hist.clone()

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

        bsz = self.q.shape[0]
        dev = self.q.device
        peak_viol = torch.zeros(bsz, device=dev, dtype=torch.float32)
        any_trip = torch.zeros(bsz, device=dev, dtype=torch.bool)
        cv_lo = self.spec[:, : self.c, 0]
        cv_hi = self.spec[:, : self.c, 1]

        for _ in range(self.substeps):
            self.buf_sub[:, self.ptr_sub % self.sub_length] = self.a
            read_idx = torch.remainder(self.ptr_sub - self.delay_sub, self.sub_length).unsqueeze(1)
            ue = self.buf_sub.gather(1, read_idx).squeeze(1)
            self.pole = self.pole + self.sub_alpha * (ue - self.pole)
            self.fast_pole = self.fast_pole + self.sub_fast_a * (ue - self.fast_pole)
            z = self.pole + self.inv * (self.pole - self.fast_pole)
            y = torch.bmm(self.gain, z.unsqueeze(-1)).squeeze(-1) + self.load
            self.stock = self.sub_stock_decay * self.stock + (1.0 - self.sub_stock_decay) * self.stock_gain * y
            phys_sub = y + self.integral * (self.stock - y)
            if self.regime == "nonlinear":
                phys_sub = 1.28 * torch.tanh(0.91 * phys_sub)

            v_sub = torch.maximum((cv_lo - phys_sub).relu(), (phys_sub - cv_hi).relu()).max(dim=1).values
            peak_viol = torch.maximum(peak_viol, v_sub)
            any_trip = any_trip | (phys_sub.abs() > self.trip_limit).any(dim=1)
            self.ptr_sub += 1

        self.phys = phys_sub
        self._sub_peak_viol = peak_viol
        self._sub_trip = any_trip
        self.time += 1

    def _record(self, a: torch.Tensor, index: int) -> None:
        c = self.c
        raw_y = self.phys + self.noise[:, index]
        if self.regime == "zoh_quant":
            q_y = torch.round(raw_y / self.quant_step) * self.quant_step
            if index == 0:
                self.zoh_y = q_y
            else:
                refresh = torch.remainder(index + self.zoh_phase, self.zoh_period) == 0
                self.zoh_y = torch.where(refresh, q_y, self.zoh_y)
            self.y = self.zoh_y
            age_s = torch.zeros_like(self.y)
        elif self.regime == "delayed_lab":
            self.lab_buf[:, index % 8] = raw_y
            if index == 0:
                self.lab_buf.copy_(raw_y[:, None, :].expand_as(self.lab_buf))
                self.lab_y = raw_y.clone()
                self.lab_age_ticks = torch.where(self.lab_mask, self.lab_lag.float(), torch.zeros_like(raw_y))
            else:
                arrived = torch.remainder(index + self.lab_phase, self.lab_period) == 0
                read_slot = torch.remainder(index - self.lab_lag, 8).unsqueeze(1)
                delayed = self.lab_buf.gather(1, read_slot).squeeze(1)
                self.lab_y = torch.where(self.lab_mask, torch.where(arrived, delayed, self.lab_y), raw_y)
                new_age = torch.where(arrived, self.lab_lag.float(), self.lab_age_ticks + 1.0)
                self.lab_age_ticks = torch.where(self.lab_mask, new_age, torch.zeros_like(raw_y))
            self.y = self.lab_y
            age_s = self.lab_age_ticks * self.dt[:, None]
        else:
            self.y = raw_y
            age_s = torch.zeros_like(self.y)

        self.snap[:, :c, 0] = self.y
        self.snap[:, :c, 2] = age_s
        self.snap[:, :c, 3] = self.target
        self.snap[:, c:, 0] = self.q
        self.snap[:, c:, 3] = a
        self.snap[:, c:, 4] = (self.q - self.a) * self.read
        self.snap[:, c:, 6] = (self.q.abs() > 0.999) * self.q.sign() * self.read
        self.snap[:, c:, 8] = self.mob

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one physical-time control tick in FP32 with zero CPU syncs."""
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
        econ = (self.price * (0.5 * (self.a + 1.0))).mean(dim=1) * active * self.dt_scale
        self.last_econ_cost = econ

        trip = self._sub_trip
        newtrip = trip & (~prev_dead)
        self.dead = prev_dead | trip
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | trip) & (~prev_dead)
        cost = (loss * self.dt_scale) * active + econ + 0.5 * newtrip.float() + self.dead.float() * 3.0

        # Physical-time event firing (aligned in physical seconds across dt_override).
        elapsed_s = float(t + 1) * self.dt
        fire_load = (elapsed_s >= self.t_load_s - 1e-5) & (~self._load_applied)
        self.load = torch.where(fire_load[:, None], self.load1, self.load)
        self._load_applied = self._load_applied | fire_load

        if self.regime in ("shift", "inverse", "zone", "delayed_lab", "econ_dispatch"):
            fire_shift = (elapsed_s >= self.t_shift_s - 1e-5) & (~self._shift_applied)
            self.target = torch.where(fire_shift[:, None], self.goal2, self.target)
            self._shift_applied = self._shift_applied | fire_shift

        if self.regime == "outage":
            fire_out = (elapsed_s >= self.t_outage_start_s - 1e-5) & (~self._outage_started)
            self.mob = torch.where(fire_out[:, None], 1.0 - self.lost, self.mob)
            self._outage_started = self._outage_started | fire_out

            fire_rec = (elapsed_s >= self.t_outage_end_s - 1e-5) & (~self._outage_ended)
            self.mob = torch.where(fire_rec[:, None], torch.ones_like(self.mob), self.mob)
            self._outage_ended = self._outage_ended | fire_rec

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


__all__ = [
    "F_REC",
    "F_SPEC",
    "F_PRIOR",
    "PHYSICAL_REGIMES",
    "HISTORIES",
    "PRIORS",
    "PhysicalField",
]
