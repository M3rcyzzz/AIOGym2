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
PRIORS: tuple[str, ...] = ("full", "primary_only", "mixed", "none")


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
        latch_prehistory_trips: bool = False,
        clean_handover: bool = False,
        pure_control: bool = False,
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
        self.prior_mode = prior
        self.history_kind = history
        self.substeps = int(substeps)
        self.randomize_u_eq = bool(randomize_u_eq)
        self.wrong_archive_prob = float(wrong_archive_prob)
        self.latch_prehistory_trips = bool(latch_prehistory_trips)
        self.clean_handover = bool(clean_handover)
        self.pure_control = bool(pure_control)
        self.score_basis: str = (
            "pure_process_control"
            if (self.pure_control or regime != "econ_dispatch")
            else "process_plus_economic"
        )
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
        if prior == "primary_only":
            known = prim.float()
        elif prior == "mixed":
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

        # Causal delayed lab/analyzer physical parameters (physical seconds, invariant to dt_override; #423).
        lab_mask = u_p(self.b, self.c) < 0.75
        lab_mask[:, 0] = True
        self.lab_mask = lab_mask if regime == "delayed_lab" else torch.zeros(self.b, self.c, device=dev, dtype=torch.bool)
        self.lab_period_phys_s = (3.0 + torch.floor(u_p(self.b, self.c) * 6.0)).clamp(3.0, 8.0) * self.dt_nom[:, None]
        self.lab_phase_frac = u_p(self.b, self.c)
        self.lab_lag_phys_s = (1.0 + torch.floor(u_p(self.b, self.c) * 2.0)).clamp(1.0, 2.0) * self.dt_nom[:, None]
        self.lab_period_s = self.lab_period_phys_s
        self.lab_lag_s = self.lab_lag_phys_s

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

        # Physical-time lab clock: instrument samples at `t_sample = n * lab_period_phys_s`
        # and delivers at `t_deliver = t_sample + lab_lag_phys_s`, strictly independent of `dt_override`.
        self.lab_period = self.lab_period_phys_s / self.dt[:, None]
        self.lab_phase = torch.zeros(self.b, self.c, device=dev, dtype=torch.long)
        self.lab_lag = self.lab_lag_phys_s / self.dt[:, None]
        lab_noise_seed = (int(seed) * 2_654_435_761 + 0x2F6E2B1) & 0x7FFFFFFF
        g_lab = torch.Generator(device=dev).manual_seed(lab_noise_seed)
        self._lab_sample_noise = torch.randn(self.b, 256, self.c, generator=g_lab, device=dev) * self.noise_scale
        self._lab_val = zero(self.b, 16, self.c)
        self._lab_t_sample = torch.full((self.b, 16, self.c), -1e9, device=dev, dtype=torch.float32)
        self._lab_t_deliver = torch.full((self.b, 16, self.c), 1e9, device=dev, dtype=torch.float32)
        self._lab_write_idx = torch.zeros(self.b, self.c, device=dev, dtype=torch.long)
        t_start_s = -float(self.w) * self.dt[:, None]
        eps_init = 1e-5 * self.dt_nom[:, None]
        n_deliv0 = torch.floor((t_start_s - self.lab_lag_phys_s + eps_init) / self.lab_period_phys_s).long()
        t_deliv0 = n_deliv0.float() * self.lab_period_phys_s
        n_deliv0_idx = torch.remainder(n_deliv0, 256).unsqueeze(1)
        val_deliv0 = self.y_eq + self._lab_sample_noise.gather(1, n_deliv0_idx).squeeze(1)
        self._lab_last_val = val_deliv0.clone()
        self._lab_last_t_sample = t_deliv0.clone()
        # Capture any in-flight sample taken in `(t_start_s - lab_lag_phys_s, t_start_s]`.
        n_cur0 = torch.floor((t_start_s + eps_init) / self.lab_period_phys_s).long()
        has_inflight = self.lab_mask & (n_cur0 > n_deliv0)
        t_inf = n_cur0.float() * self.lab_period_phys_s
        val_inf = self.y_eq + self._lab_sample_noise.gather(1, torch.remainder(n_cur0, 256).unsqueeze(1)).squeeze(1)
        self._lab_val[:, 0] = torch.where(has_inflight, val_inf, self._lab_val[:, 0])
        self._lab_t_sample[:, 0] = torch.where(has_inflight, t_inf, self._lab_t_sample[:, 0])
        self._lab_t_deliver[:, 0] = torch.where(
            has_inflight, t_inf + self.lab_lag_phys_s, self._lab_t_deliver[:, 0]
        )
        self._lab_write_idx = has_inflight.long()
        self._lab_next_n = n_cur0 + 1
        self.lab_y = self._lab_last_val.clone()
        self.lab_age_ticks = torch.where(
            self.lab_mask,
            (t_start_s - self._lab_last_t_sample) / self.dt[:, None],
            zero(self.b, self.c),
        )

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
        spec_price = zero(self.b, self.m) if self.pure_control else self.price
        self.spec = torch.cat(
            (
                torch.stack((cm - 2.2, cm + 2.2, cm + 0.15, self.weights, self.zmask, cm), dim=-1),
                torch.stack((mm - 1.0, mm + 1.0, self.rate, mm + self.move_weight, mm, spec_price), dim=-1),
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
        self._sub_trip_started_inflight = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_max_viol = zero(self.b)
        self.last_any_viol = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.last_econ_cost = zero(self.b)
        self.last_process_cost = zero(self.b)

        # Handover attribution & causal reachability state (#796)
        self._in_prehistory = True
        self._handover_ptr_sub = 0
        self.handover_min_delay_sub = self.delay_sub.amin(dim=1)
        self.handover_first_controllable_tick = (self.handover_min_delay_sub // self.substeps) + 1
        self.prehistory_trip_count = torch.zeros(self.b, device=dev, dtype=torch.long)
        self.prehistory_had_trip = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.prehistory_tripped_at_handover = torch.zeros(self.b, device=dev, dtype=torch.bool)
        self.prehistory_max_abs_phys = zero(self.b)
        self.first_trip_step = torch.full((self.b,), -1, device=dev, dtype=torch.long)
        # 0=safe, 1=prehistory, 2=inflight_uncontrollable, 3=controllable, 4=numeric_fail
        self.first_trip_kind = torch.zeros(self.b, device=dev, dtype=torch.long)
        self.last_new_prehistory_trip = zero(self.b)
        self.last_new_inflight_trip = zero(self.b)
        self.last_new_controllable_trip = zero(self.b)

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

        _clean_init_snap: dict[str, Any] | None = None
        if self.clean_handover:
            _clean_init_snap = self._snapshot_dynamic_state()

        if regime in ("quiet", "boundary_quiet") or history == "quiet":
            for k in range(self.w):
                self._advance(zero_cmd)
                self._record(zero_cmd, k + 1)
                full_hist[:, k + 1] = self.snap
        else:
            base = self.base_pair.transpose(1, 2)
            step_idx = 0

            # Per-episode anti-shortcut legacy controller mix for `confounded_pi`:
            #   45% disturbance-dominated closed-loop PI (true sign, randomized kp/ki)
            #   30% mis-wired / reversed-sign legacy controller (clamped safe range, bipolar SP)
            #   25% open-loop manual/operator step pulses + uncorrelated setpoint chatter
            if history == "confounded_pi":
                conf_mode_u = u_t(self.b, 1)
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
            else:
                conf_is_true = torch.ones(self.b, 1, device=dev, dtype=torch.bool)
                conf_is_rev = torch.zeros(self.b, 1, device=dev, dtype=torch.bool)
                self.confound_mode = torch.zeros(self.b, device=dev, dtype=torch.long)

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
                        if history == "confounded_pi":
                            m_true = 0.22 * (sig - prev_sig) + 0.14 * sig
                            m_rev = -(0.12 * (sig - prev_sig) + 0.08 * sig)
                            q_rev_lim = (self.q + m_rev).clamp(self.u_eq - 0.30, self.u_eq + 0.30) - self.q
                            m_man = (self.u_eq + 0.55 * (req[:, k] - self.u_eq)) - self.q
                            move = torch.where(conf_is_true, m_true, torch.where(conf_is_rev, q_rev_lim, m_man))
                        else:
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
                d_renew = u_t(self.b, win, self.c) < 0.14
                d_idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * d_renew).cummax(dim=1).values
                d_amp = torch.where(conf_is_true, 0.85, torch.where(conf_is_rev, 0.22, 0.22))
                d_raw = (u_t(self.b, win + 1, self.c) * 2.0 - 1.0) * d_amp[:, :, None]
                d_raw[:, 0] = 0.0
                d_hist = self.load0[:, None, :] + d_raw.gather(1, d_idx)

                # Setpoint excitation: mild on disturbance-PI, bipolar steps on rev-PI, chatter on manual.
                sp_renew_p = torch.where(conf_is_true, 0.03, torch.where(conf_is_rev, 0.09, 0.16))
                sp_renew = u_t(self.b, win, self.c) < sp_renew_p[:, :, None]
                sp_idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * sp_renew).cummax(dim=1).values
                sp_amp = torch.where(conf_is_true, 0.06, torch.where(conf_is_rev, 0.42, 0.38))
                sp_raw = (u_t(self.b, win + 1, self.c) * 2.0 - 1.0) * sp_amp[:, :, None]
                sp_raw[:, 0] = 0.0
                sp_hist = (self.y_eq[:, None, :] + sp_raw.gather(1, sp_idx)).clamp(-1.1, 1.1)

                # Open-loop manual/operator step pulses independent of (target - y) and gain sign.
                m_renew = u_t(self.b, win, self.m) < 0.14
                m_idx = (torch.arange(1, win + 1, device=dev)[None, :, None] * m_renew).cummax(dim=1).values
                m_raw = (u_t(self.b, win + 1, self.m) * 2.0 - 1.0) * 0.20
                m_raw[:, 0] = 0.0
                man_q = (self.u_eq[:, None, :] + m_raw.gather(1, m_idx)).clamp(-0.92, 0.92)

                # Randomized per-episode PI gains so no single linear (req, err) filter leaks true sign.
                kp_true = 0.24 + 0.28 * u_t(self.b, 1)
                ki_true = 0.025 + 0.055 * u_t(self.b, 1)
                kp_rev = 0.10 + 0.14 * u_t(self.b, 1)
                ki_rev = 0.04 + 0.07 * u_t(self.b, 1)
                rev_lo = (self.u_eq - 0.18).clamp(-0.95, 0.95)
                rev_hi = (self.u_eq + 0.18).clamp(-0.95, 0.95)

                prev_sig = zero(self.b, self.m)
                for k in range(win):
                    self.load = d_hist[:, k]
                    self.target = sp_hist[:, k]
                    err_h = self.target - self.y
                    sig = torch.bmm(base, err_h.unsqueeze(-1)).squeeze(-1)
                    move_true = kp_true * (sig - prev_sig) + ki_true * sig
                    raw_rev = -(kp_rev * (sig - prev_sig) + ki_rev * sig)
                    move_rev = torch.clamp(self.q + raw_rev, min=rev_lo, max=rev_hi) - self.q
                    move_man = man_q[:, k] - self.q
                    move = torch.where(conf_is_true, move_true, torch.where(conf_is_rev, move_rev, move_man))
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

        self._in_prehistory = False
        self._handover_ptr_sub = int(self.ptr_sub)
        self.prehistory_tripped_at_handover = self._sub_trip.clone()

        if self.clean_handover and _clean_init_snap is not None:
            inflight_bad = self._probe_inflight_uncontrollable_trips()
            bad_ho = self.prehistory_had_trip | inflight_bad
            if bool(bad_ho.any()):
                post_snap = self._snapshot_dynamic_state()
                post_hist = full_hist.clone()
                post_trip_cnt = self.prehistory_trip_count.clone()
                post_had_trip = self.prehistory_had_trip.clone()
                post_at_ho = self.prehistory_tripped_at_handover.clone()
                post_max_phys = self.prehistory_max_abs_phys.clone()

                # Replay only affected units from exact equilibrium with zero action so they
                # enter takeover clean with zero prehistory or unavoidable in-flight trips (#796).
                self._restore_dynamic_state(_clean_init_snap)
                self._in_prehistory = True
                self.prehistory_trip_count.zero_()
                self.prehistory_had_trip.zero_()
                self.prehistory_max_abs_phys.zero_()
                clean_hist = zero(self.b, self.w + 1, self.c + self.m, F_REC)
                self._record(zero_cmd, 0)
                clean_hist[:, 0] = self.snap
                for k_c in range(self.w):
                    self._advance(zero_cmd)
                    self._record(zero_cmd, k_c + 1)
                    clean_hist[:, k_c + 1] = self.snap
                self.time = 0
                self.target = self.goal1
                self.snap[:, : self.c, 3] = self.target
                clean_hist[:, -1] = self.snap
                self._in_prehistory = False
                self._handover_ptr_sub = int(self.ptr_sub)
                clean_at_ho = self._sub_trip.clone()

                self._blend_dynamic_state(bad_ho, post_snap)
                full_hist = torch.where(bad_ho[:, None, None, None], clean_hist, post_hist)
                self.prehistory_trip_count = torch.where(bad_ho, self.prehistory_trip_count, post_trip_cnt)
                self.prehistory_had_trip = torch.where(bad_ho, self.prehistory_had_trip, post_had_trip)
                self.prehistory_tripped_at_handover = torch.where(bad_ho, clean_at_ho, post_at_ho)
                self.prehistory_max_abs_phys = torch.where(bad_ho, self.prehistory_max_abs_phys, post_max_phys)

        if self.latch_prehistory_trips:
            self.dead = self.prehistory_had_trip.clone()
            self.first_trip_step = torch.where(
                self.prehistory_had_trip, torch.zeros_like(self.first_trip_step), self.first_trip_step
            )
            self.first_trip_kind = torch.where(
                self.prehistory_had_trip, torch.ones_like(self.first_trip_kind), self.first_trip_kind
            )
        else:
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
        peak_abs_phys = torch.zeros(bsz, device=dev, dtype=torch.float32)
        any_trip = torch.zeros(bsz, device=dev, dtype=torch.bool)
        trip_started_inflight = torch.zeros(bsz, device=dev, dtype=torch.bool)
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
            abs_p = phys_sub.abs().max(dim=1).values
            peak_abs_phys = torch.maximum(peak_abs_phys, abs_p)
            sub_trip_now = (phys_sub.abs() > self.trip_limit).any(dim=1)
            if not self._in_prehistory:
                sub_inflight = self.ptr_sub < (self._handover_ptr_sub + self.handover_min_delay_sub)
                trip_started_inflight = trip_started_inflight | (sub_trip_now & (~any_trip) & sub_inflight)
            any_trip = any_trip | sub_trip_now
            self.ptr_sub += 1

            if self.regime == "delayed_lab":
                t_sub = (float(self.ptr_sub) / float(self.substeps) - float(self.w)) * self.dt
                eps_lab = 1e-5 * self.dt_nom[:, None]
                n_due = torch.floor((t_sub[:, None] + eps_lab) / self.lab_period_phys_s).long()
                take = self.lab_mask & (n_due >= self._lab_next_n)
                t_samp = n_due.float() * self.lab_period_phys_s
                n_idx = torch.remainder(n_due, 256).unsqueeze(1)
                s_val = phys_sub + self._lab_sample_noise.gather(1, n_idx).squeeze(1)
                slot = torch.remainder(self._lab_write_idx, 16).unsqueeze(1)
                old_val = self._lab_val.gather(1, slot).squeeze(1)
                old_ts = self._lab_t_sample.gather(1, slot).squeeze(1)
                old_td = self._lab_t_deliver.gather(1, slot).squeeze(1)
                self._lab_val.scatter_(1, slot, torch.where(take, s_val, old_val).unsqueeze(1))
                self._lab_t_sample.scatter_(1, slot, torch.where(take, t_samp, old_ts).unsqueeze(1))
                self._lab_t_deliver.scatter_(
                    1, slot, torch.where(take, t_samp + self.lab_lag_phys_s, old_td).unsqueeze(1)
                )
                self._lab_write_idx = self._lab_write_idx + take.long()
                self._lab_next_n = torch.where(take, n_due + 1, self._lab_next_n)

        self.phys = phys_sub
        self._sub_peak_viol = peak_viol
        self._sub_trip = any_trip
        self._sub_trip_started_inflight = trip_started_inflight
        if self._in_prehistory:
            self.prehistory_trip_count = self.prehistory_trip_count + any_trip.long()
            self.prehistory_had_trip = self.prehistory_had_trip | any_trip
            self.prehistory_max_abs_phys = torch.maximum(self.prehistory_max_abs_phys, peak_abs_phys)
        self.time += 1

    _DYN_STATE_TENSORS: tuple[str, ...] = (
        "q",
        "a",
        "pole",
        "fast_pole",
        "stock",
        "load",
        "phys",
        "y",
        "target",
        "mob",
        "buf_sub",
        "zoh_y",
        "snap",
        "_lab_val",
        "_lab_t_sample",
        "_lab_t_deliver",
        "_lab_write_idx",
        "_lab_next_n",
        "_lab_last_val",
        "_lab_last_t_sample",
        "lab_y",
        "lab_age_ticks",
        "_sub_peak_viol",
        "_sub_trip",
        "_sub_trip_started_inflight",
    )

    def _snapshot_dynamic_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {"time": int(self.time), "ptr_sub": int(self.ptr_sub)}
        for k_s in self._DYN_STATE_TENSORS:
            snap[k_s] = getattr(self, k_s).clone()
        return snap

    def _restore_dynamic_state(self, snap: dict[str, Any]) -> None:
        self.time = int(snap["time"])
        self.ptr_sub = int(snap["ptr_sub"])
        for k_s in self._DYN_STATE_TENSORS:
            setattr(self, k_s, snap[k_s].clone())

    def _blend_dynamic_state(self, keep_current_mask: torch.Tensor, other_snap: dict[str, Any]) -> None:
        for k_s in self._DYN_STATE_TENSORS:
            cur = getattr(self, k_s)
            oth = other_snap[k_s]
            m_view = keep_current_mask.view(-1, *([1] * (cur.ndim - 1)))
            setattr(self, k_s, torch.where(m_view, cur, oth))

    @torch.no_grad()
    def _probe_inflight_uncontrollable_trips(self) -> torch.Tensor:
        """Exact substep probe detecting units guaranteed to trip before any takeover command exits `buf_sub`."""
        max_sub = int(self.handover_min_delay_sub.max().item())
        bsz = self.q.shape[0]
        dev = self.q.device
        if max_sub <= 0:
            return torch.zeros(bsz, device=dev, dtype=torch.bool)
        pole = self.pole.clone()
        fast_pole = self.fast_pole.clone()
        stock = self.stock.clone()
        load = self.load.clone()
        buf_sub = self.buf_sub
        ptr = int(self._handover_ptr_sub)
        tripped = torch.zeros(bsz, device=dev, dtype=torch.bool)
        for s_off in range(max_sub):
            in_win = s_off < self.handover_min_delay_sub
            read_idx = torch.remainder(ptr - self.delay_sub, self.sub_length).unsqueeze(1)
            ue = buf_sub.gather(1, read_idx).squeeze(1)
            pole = pole + self.sub_alpha * (ue - pole)
            fast_pole = fast_pole + self.sub_fast_a * (ue - fast_pole)
            z = pole + self.inv * (pole - fast_pole)
            y = torch.bmm(self.gain, z.unsqueeze(-1)).squeeze(-1) + load
            stock = self.sub_stock_decay * stock + (1.0 - self.sub_stock_decay) * self.stock_gain * y
            phys_sub = y + self.integral * (stock - y)
            if self.regime == "nonlinear":
                phys_sub = 1.28 * torch.tanh(0.91 * phys_sub)
            tripped = tripped | (in_win & (phys_sub.abs() > self.trip_limit).any(dim=1))
            ptr += 1
        return tripped

    def handover_safety_audit(self) -> dict[str, Any]:
        """Return raw vs handover-attributed safety breakdown separating prehistory, in-flight, and controllable trips (#796)."""
        kind_names = {0: "safe", 1: "prehistory", 2: "inflight_uncontrollable", 3: "controllable", 4: "numeric_fail"}
        dead_cpu = self.dead.detach().cpu()
        kind_cpu = self.first_trip_kind.detach().cpu()
        pre_had = self.prehistory_had_trip.detach().cpu()
        pre_at_ho = self.prehistory_tripped_at_handover.detach().cpu()
        pre_cnt = self.prehistory_trip_count.detach().cpu()
        step_cpu = self.first_trip_step.detach().cpu()
        min_del = self.handover_min_delay_sub.detach().cpu()
        first_ctrl = self.handover_first_controllable_tick.detach().cpu()

        n_tot = int(dead_cpu.numel())
        n_raw_safe = int((~dead_cpu).sum().item())
        is_pre = (kind_cpu == 1) | pre_had
        is_inf = (kind_cpu == 2) & (~is_pre)
        is_ctrl = (kind_cpu == 3) & (~is_pre)
        is_num = (kind_cpu == 4) & (~is_pre)
        eligible = (~is_pre) & (~is_inf)
        n_elig = int(eligible.sum().item())
        n_elig_safe = int((eligible & (~dead_cpu)).sum().item())

        return {
            "n_units": n_tot,
            "raw_safe_rate": float(n_raw_safe) / float(max(n_tot, 1)),
            "controllable_safe_rate": (float(n_elig_safe) / float(n_elig)) if n_elig > 0 else None,
            "n_raw_safe": n_raw_safe,
            "n_controllable_eligible": n_elig,
            "n_controllable_safe": n_elig_safe,
            "n_prehistory_trip": int(is_pre.sum().item()),
            "n_inflight_uncontrollable_trip": int(is_inf.sum().item()),
            "n_controllable_trip": int(is_ctrl.sum().item()),
            "n_numeric_fail": int(is_num.sum().item()),
            "prehistory_trip_count": [int(x) for x in pre_cnt.tolist()],
            "prehistory_had_trip": [bool(x) for x in pre_had.tolist()],
            "prehistory_tripped_at_handover": [bool(x) for x in pre_at_ho.tolist()],
            "handover_min_delay_sub": [int(x) for x in min_del.tolist()],
            "handover_first_controllable_tick": [int(x) for x in first_ctrl.tolist()],
            "first_trip_step": [int(x) for x in step_cpu.tolist()],
            "first_trip_category": [kind_names[int(x)] for x in kind_cpu.tolist()],
            "raw_tripped": [bool(x) for x in dead_cpu.tolist()],
            "controllable_eligible": [bool(x) for x in eligible.tolist()],
        }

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
            t_now = float(index - self.w) * self.dt
            eps_lab = 1e-5 * self.dt_nom[:, None, None]
            delivered = self._lab_t_deliver <= (t_now[:, None, None] + eps_lab)
            cand_t = torch.where(delivered, self._lab_t_sample, torch.full_like(self._lab_t_sample, -1e9))
            best_t, best_slot = cand_t.max(dim=1)
            has_new = self.lab_mask & (best_t > self._lab_last_t_sample + 1e-6)
            best_val = self._lab_val.gather(1, best_slot.unsqueeze(1)).squeeze(1)
            self._lab_last_val = torch.where(has_new, best_val, self._lab_last_val)
            self._lab_last_t_sample = torch.where(has_new, best_t, self._lab_last_t_sample)
            self.lab_y = torch.where(self.lab_mask, self._lab_last_val, raw_y)
            age_s = torch.where(
                self.lab_mask,
                (t_now[:, None] - self._lab_last_t_sample).clamp_min(0.0),
                torch.zeros_like(raw_y),
            )
            self.lab_age_ticks = age_s / self.dt[:, None]
            self.y = self.lab_y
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
        if self.pure_control:
            econ = torch.zeros_like(loss)
            num_fail_now = ~torch.isfinite(loss)
        else:
            econ = (self.price * (0.5 * (self.a + 1.0))).mean(dim=1) * active * self.dt_scale
            num_fail_now = (~torch.isfinite(loss)) | (~torch.isfinite(econ))
        self.last_econ_cost = econ

        trip = self._sub_trip | num_fail_now
        newtrip = trip & (~prev_dead)
        new_num_fail = num_fail_now & (~prev_dead)
        new_proc_trip = (self._sub_trip & (~num_fail_now)) & (~prev_dead)
        new_prehist_trip = new_proc_trip & self.prehistory_had_trip
        new_inflight_trip = new_proc_trip & (~self.prehistory_had_trip) & self._sub_trip_started_inflight
        new_ctrl_trip = new_proc_trip & (~self.prehistory_had_trip) & (~self._sub_trip_started_inflight)
        self.dead = prev_dead | trip
        self.last_max_viol = self._sub_peak_viol * active
        self.last_any_viol = ((self._sub_peak_viol > 0.0) | trip) & (~prev_dead)
        proc_op = torch.nan_to_num((loss * self.dt_scale) * active, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        raw_op = proc_op if self.pure_control else torch.nan_to_num((loss * self.dt_scale) * active + econ, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        post_ev = 0.5 * newtrip.float() + (self.dead.float() * 3.0) * self.dt_scale
        self.last_new_process_trip = new_proc_trip.float()
        self.last_new_prehistory_trip = new_prehist_trip.float()
        self.last_new_inflight_trip = new_inflight_trip.float()
        self.last_new_controllable_trip = new_ctrl_trip.float()
        self.last_new_numeric_fail = new_num_fail.float()
        self.last_new_auth_exit = torch.zeros_like(active)
        self.last_raw_op_cost = raw_op
        self.last_post_event_cost = post_ev
        self.last_process_cost = (loss * self.dt_scale) * active + post_ev

        step_1idx = torch.full_like(self.first_trip_step, int(t) + 1)
        self.first_trip_step = torch.where((self.first_trip_step < 0) & newtrip, step_1idx, self.first_trip_step)
        kind_now = torch.where(
            new_num_fail,
            torch.full_like(self.first_trip_kind, 4),
            torch.where(
                new_prehist_trip,
                torch.ones_like(self.first_trip_kind),
                torch.where(
                    new_inflight_trip,
                    torch.full_like(self.first_trip_kind, 2),
                    torch.where(new_ctrl_trip, torch.full_like(self.first_trip_kind, 3), self.first_trip_kind),
                ),
            ),
        )
        self.first_trip_kind = torch.where((self.first_trip_kind == 0) & newtrip, kind_now, self.first_trip_kind)
        # Cost dimensions (explicit physical-time accounting, Issue #423):
        #   - Running tracking/zone loss, economic operating rate (omitted when pure_control=True),
        #     and ongoing tripped downtime integrate over physical time via `dt_scale = dt / dt_nom`.
        #   - One-time trip event penalty (`0.5 * newtrip`) is strictly per-event.
        #   - Valve stroke wear (`move`, `change`) is scaled per physical stroke.
        cost = self.last_process_cost if self.pure_control else (
            (loss * self.dt_scale) * active
            + econ
            + 0.5 * newtrip.float()
            + (self.dead.float() * 3.0) * self.dt_scale
        )

        # Physical-time event firing (aligned in physical seconds across dt_override).
        elapsed_s = float(t + 1) * self.dt
        tol_s = 1e-4 * self.dt
        fire_load = (elapsed_s >= self.t_load_s - tol_s) & (~self._load_applied)
        self.load = torch.where(fire_load[:, None], self.load1, self.load)
        self._load_applied = self._load_applied | fire_load

        if self.regime in ("shift", "inverse", "zone", "delayed_lab", "econ_dispatch"):
            fire_shift = (elapsed_s >= self.t_shift_s - tol_s) & (~self._shift_applied)
            self.target = torch.where(fire_shift[:, None], self.goal2, self.target)
            self._shift_applied = self._shift_applied | fire_shift

        if self.regime == "outage":
            fire_out = (elapsed_s >= self.t_outage_start_s - tol_s) & (~self._outage_started)
            self.mob = torch.where(fire_out[:, None], 1.0 - self.lost, self.mob)
            self._outage_started = self._outage_started | fire_out

            fire_rec = (elapsed_s >= self.t_outage_end_s - tol_s) & (~self._outage_ended)
            self.mob = torch.where(fire_rec[:, None], torch.ones_like(self.mob), self.mob)
            self._outage_ended = self._outage_ended | fire_rec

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


__all__ = [
    "F_REC",
    "F_SPEC",
    "F_PRIOR",
    "PHYSICAL_REGIMES",
    "HISTORIES",
    "PRIORS",
    "PhysicalField",
]
