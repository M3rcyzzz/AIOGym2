"""Unified realistic warm-history / natural-excitation generator for Hflash.

Pure Hflash module (zero `aio` imports, zero privileged simulator-state reads, zero host-device
synchronization inside per-tick `act()`). Generates authentic pre-handover plant operating
trajectories (`k = 0..k0-1`) strictly through the public `Obs` interface so policies trained on
Hflash genuinely learn in-context adaptation from warm plant history across:
  - fast channels (`dead <= 32`) AND slow/long-delay channels (`dead > 48..128`),
  - non-minimum phase (RHP) inverse-response paths (sustained holds past zero crossing),
  - fast+slow mixed multivariable dynamics and strong MIMO coupling (`high cond(K) / RGA`),
  - unwired AND wired channels (`direct_actuator`, `built_in_sp`, certified & uncertified
    `outer_pi_sp`, `mixed`),
  - linear (`PR.build`), stitched, mechanistic (`build_mech`), compositional (`hflash_comp`),
    and mother-graph (`hflash_mother`) plants.

Hard guarantees:
  1. **Zero privileged leakage**: reads ONLY public `Obs` fields (`cv_*`, `mv_*`, `pairing`,
     `gain_sign`, write-point bounds & auth masks); outputs ONLY bounded slew-fraction actions
     in `[-1, 1]` stepped through standard `hflash.core.step.step()`.
  2. **Zero quiet contamination**: units with `quiet_mask[u] == True` unconditionally receive
     exact `0.0` action on every prehistory tick (`quiet_max_abs_action == 0.0`).
  3. **Zero `outer_pi_sp` / blind dead-zone**: when public `gain_sign == 0` (uncertified
     `outer_pi_sp` or `prior_mode='none'`), seamlessly runs sign-agnostic persistent multi-scale
     operator moves rather than collapsing to `0.0` or leaking hidden true gain signs.
  4. **Deterministic & zero-sync**: pre-samples all schedules via stateless SplitMix64 at init.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import DEFAULT_OBS_VERSION, Obs

WARM_HISTORY_REGIMES: tuple[str, ...] = (
    "operator_step_hold",
    "sp_step_production",
    "load_swing_regulation",
    "saturation_excursion",
    "slow_ramp_multiscale",
)

REGIME_OPERATOR_STEP_HOLD: int = 0
REGIME_SP_STEP_PRODUCTION: int = 1
REGIME_LOAD_SWING_REGULATION: int = 2
REGIME_SATURATION_EXCURSION: int = 3
REGIME_SLOW_RAMP_MULTISCALE: int = 4

REGIME_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(WARM_HISTORY_REGIMES)}

DEFAULT_WARM_REGIME_WEIGHTS: tuple[float, ...] = (0.30, 0.25, 0.20, 0.10, 0.15)
_MASK64: int = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _mix_seed(*parts: Any) -> int:
    acc = 0x243F6A8885A308D3
    for p in parts:
        if isinstance(p, str):
            val = 0xCBF29CE484222325
            for b in p.encode("utf-8"):
                val = ((val ^ b) * 0x100000001B3) & _MASK64
        else:
            val = int(p) & _MASK64
        acc = _splitmix64(acc ^ val)
    return int(acc & ((1 << 63) - 1))


@dataclass(frozen=True)
class WarmHistoryConfig:
    """Declarative configuration for realistic natural-excitation warm history."""

    regimes: tuple[str, ...] = WARM_HISTORY_REGIMES
    regime_weights: tuple[float, ...] = DEFAULT_WARM_REGIME_WEIGHTS
    fast_dwell_range: tuple[int, int] = (6, 14)
    slow_dwell_range: tuple[int, int] = (16, 36)
    amp_range: tuple[float, float] = (0.22, 0.55)
    interior_margin: float = 0.14
    sat_margin: float = 0.06
    safety_band_cap: float = 8.0
    pi_kp: float = 0.16
    pi_ki: float = 0.05
    max_abs_action: float = 0.70
    respect_public_write_auth: bool = True

    def __post_init__(self) -> None:
        if not self.regimes:
            raise ValueError("regimes must be non-empty")
        for r_name in self.regimes:
            if r_name not in REGIME_NAME_TO_ID:
                raise ValueError(
                    f"Unsupported warm history regime {r_name!r}; expected subset of {WARM_HISTORY_REGIMES}"
                )
        if len(self.regime_weights) != len(self.regimes):
            raise ValueError("regime_weights length must match regimes")
        if any((not math.isfinite(float(w))) or float(w) < 0.0 for w in self.regime_weights) or sum(
            float(w) for w in self.regime_weights
        ) <= 0.0:
            raise ValueError(f"Invalid regime_weights={self.regime_weights!r}")
        for name, rng in (("fast_dwell_range", self.fast_dwell_range), ("slow_dwell_range", self.slow_dwell_range)):
            if len(rng) != 2 or int(rng[0]) < 2 or int(rng[0]) > int(rng[1]):
                raise ValueError(f"{name} must be (lo, hi) with 2 <= lo <= hi, got {rng!r}")
        if (
            len(self.amp_range) != 2
            or float(self.amp_range[0]) <= 0.0
            or float(self.amp_range[0]) > float(self.amp_range[1])
            or float(self.amp_range[1]) > 1.0
        ):
            raise ValueError(f"amp_range must satisfy 0 < lo <= hi <= 1.0, got {self.amp_range!r}")
        if not (0.02 <= float(self.interior_margin) <= 0.40):
            raise ValueError(f"interior_margin must be in [0.02, 0.40], got {self.interior_margin!r}")
        if not (0.01 <= float(self.sat_margin) <= float(self.interior_margin)):
            raise ValueError(f"sat_margin must be in [0.01, interior_margin], got {self.sat_margin!r}")
        if not (math.isfinite(float(self.safety_band_cap)) and float(self.safety_band_cap) > 0.0):
            raise ValueError(f"safety_band_cap must be > 0, got {self.safety_band_cap!r}")
        if not (0.0 < float(self.max_abs_action) <= 1.0):
            raise ValueError(f"max_abs_action must be in (0, 1], got {self.max_abs_action!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WarmHistoryTelemetry:
    """Factual excitation, descriptive lag-correlation, and quiet-safety telemetry over a rollout.

    Note on `lag_correlation_score`:
      `lag_correlation_score` is strictly a descriptive public lagged cross-correlation proxy
      (`max_lag |corr(u(t), y(t + lag))|` on public trajectories). It is NOT proof of causal
      identifiability: exogenous load trends or disturbances can correlate spuriously with
      persistent MV schedules even when `steps <= dead_time` and zero action-induced CV response
      has arrived yet. Use the offline self-audit helper `audit_warm_history_causal_visibility()`
      for counterfactual proof of action-induced CV visibility.
    """

    steps: int
    n_units: int
    n_active_units: int
    n_quiet_units: int
    excited_mv_frac: float
    unit_any_excited_frac: float
    unit_all_excited_frac: float
    mean_cum_du_slew: float
    mean_mv_std: float
    mean_cv_response_bands: float
    low_freq_excitation_frac: float
    lag_correlation_score: float
    quiet_max_abs_action: float
    quiet_max_u_disp: float
    prehistory_trip_rate: float
    regime_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WarmHistoryCausalAudit:
    """Offline counterfactual causal-visibility self-audit (warm run vs zero-action baseline).

    Generated by `audit_warm_history_causal_visibility()` strictly for offline generator auditing
    (NEVER called inside policies or online training rollouts). Compares the warm-history rollout
    against a cloned identical-initial-state, identical-disturbance zero-action baseline on the
    exact same `hflash.core.step.step` execution path.
    """

    steps: int
    n_units: int
    n_valid_mvs: int
    n_differing_mvs: int
    differing_mv_frac: float
    n_units_with_differing_mv: int
    n_valid_cvs: int
    n_visible_cvs: int
    visible_cv_frac: float
    n_units_with_visible_cv: int
    unit_visible_cv_frac: float
    first_visible_mv_tick: Optional[int]
    first_visible_cv_tick: Optional[int]
    per_unit_first_visible_cv_tick: tuple[Optional[int], ...]
    action_induced_cv_max_abs: float
    action_induced_cv_rms: float
    warm_telemetry: WarmHistoryTelemetry

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["per_unit_first_visible_cv_tick"] = list(self.per_unit_first_visible_cv_tick)
        return d


@dataclass
class WarmHistoryResult:
    """Outputs of standalone `run_warm_history(...)`."""

    state: SimState
    handover_tick: int
    telemetry: WarmHistoryTelemetry
    obs_seq: Optional[list[Obs]] = None
    action_seq: Optional[list[torch.Tensor]] = None


def _resolve_public_write_point_geom(
    obs: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(u_wp, lo_wp, hi_wp, slew_wp, auth_mask)` strictly from public `Obs`."""
    if (
        obs.get("mv_write_point_pos") is not None
        and obs.get("mv_write_point_lo") is not None
        and obs.get("mv_write_point_hi") is not None
    ):
        u_wp = torch.as_tensor(obs["mv_write_point_pos"], device=device, dtype=torch.float32)
        lo_wp = torch.as_tensor(obs["mv_write_point_lo"], device=device, dtype=torch.float32)
        hi_wp = torch.as_tensor(obs["mv_write_point_hi"], device=device, dtype=torch.float32)
        slew_raw = obs.get("mv_write_point_slew_nom")
        if slew_raw is None:
            slew_raw = obs.get("mv_write_point_slew")
        if slew_raw is None:
            slew_raw = obs.get("mv_slew_nom", obs["mv_slew"])
        slew_wp = torch.as_tensor(slew_raw, device=device, dtype=torch.float32).clamp_min(1e-9)
    else:
        u_wp = torch.as_tensor(obs["mv_pos"], device=device, dtype=torch.float32)
        lo_wp = torch.as_tensor(obs["mv_lo"], device=device, dtype=torch.float32)
        hi_wp = torch.as_tensor(obs["mv_hi"], device=device, dtype=torch.float32)
        slew_raw = obs.get("mv_slew_nom")
        if slew_raw is None:
            slew_raw = obs["mv_slew"]
        slew_wp = torch.as_tensor(slew_raw, device=device, dtype=torch.float32).clamp_min(1e-9)

    mv_mask = torch.as_tensor(obs["mv_mask"], device=device, dtype=torch.float32) > 0.5
    auth = mv_mask & ((hi_wp - lo_wp) > 1e-7) & (slew_wp > 1e-9)
    if obs.get("mv_write_auth") is not None:
        auth = auth & (torch.as_tensor(obs["mv_write_auth"], device=device, dtype=torch.float32) > 0.5)
    if obs.get("mv_issue_eligible") is not None:
        auth = auth & (torch.as_tensor(obs["mv_issue_eligible"], device=device, dtype=torch.float32) > 0.5)
    if obs.get("mv_write_window_open") is not None:
        auth = auth & (torch.as_tensor(obs["mv_write_window_open"], device=device, dtype=torch.float32) > 0.5)
    if obs.get("mv_lim_conflict") is not None:
        auth = auth & (~(torch.as_tensor(obs["mv_lim_conflict"], device=device, dtype=torch.float32) > 0.5))
    return u_wp, lo_wp, hi_wp, slew_wp, auth


def _public_cv_excursion_scale(
    obs: Mapping[str, Any],
    *,
    safety_band_cap: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute public normalized CV error `(B, C)` and per-unit safety attenuation `(B, 1)` in `[0, 1]`."""
    cv_val = torch.as_tensor(obs["cv_value"], device=device, dtype=torch.float32)
    cv_tgt = torch.as_tensor(obs["cv_target"], device=device, dtype=torch.float32)
    tol_src = obs.get("cv_tol")
    if tol_src is None:
        tol_src = obs["cv_band"]
    cv_tol = torch.as_tensor(tol_src, device=device, dtype=torch.float32).clamp_min(1e-6)
    cv_mask = torch.as_tensor(obs["cv_mask"], device=device, dtype=torch.float32)
    cv_known = torch.as_tensor(obs["cv_known"], device=device, dtype=torch.float32)
    is_dv = torch.as_tensor(obs["cv_is_dv"], device=device, dtype=torch.float32)
    is_trk = torch.as_tensor(obs["cv_is_tracked"], device=device, dtype=torch.float32)
    is_zon = torch.as_tensor(obs["cv_is_zone"], device=device, dtype=torch.float32)

    valid_prc = (cv_mask > 0.5) & (cv_known > 0.5) & (is_dv < 0.5)
    raw_err = ((cv_tgt - cv_val) / cv_tol).nan_to_num(0.0, posinf=0.0, neginf=0.0)
    err = raw_err.clamp(-6.0, 6.0) * valid_prc.float() * is_trk

    trk_exc = (raw_err.abs() * (valid_prc & (is_trk > 0.5)).float()).amax(dim=-1)

    cv_lo = torch.as_tensor(obs["cv_lo"], device=device, dtype=torch.float32)
    cv_hi = torch.as_tensor(obs["cv_hi"], device=device, dtype=torch.float32)
    lo_act = (
        torch.as_tensor(obs["cv_lo_active"], device=device, dtype=torch.float32) > 0.5
        if obs.get("cv_lo_active") is not None
        else (torch.isfinite(cv_lo) & (cv_lo > -1e5))
    )
    hi_act = (
        torch.as_tensor(obs["cv_hi_active"], device=device, dtype=torch.float32) > 0.5
        if obs.get("cv_hi_active") is not None
        else (torch.isfinite(cv_hi) & (cv_hi < 1e5))
    )
    zon_valid = valid_prc & (is_zon > 0.5)
    z_lo_v = torch.where(zon_valid & lo_act, ((cv_lo - cv_val) / cv_tol).clamp_min(0.0), torch.zeros_like(cv_val))
    z_hi_v = torch.where(zon_valid & hi_act, ((cv_val - cv_hi) / cv_tol).clamp_min(0.0), torch.zeros_like(cv_val))
    zon_exc = torch.maximum(z_lo_v, z_hi_v).amax(dim=-1)

    exc = torch.maximum(trk_exc, 2.0 * zon_exc)
    cap = float(safety_band_cap)
    # Full excitation when exc <= cap; smooth ramp down to 0 by 2*cap
    safe_scale = (1.0 - (exc - cap) / max(cap, 1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
    return err, safe_scale


class WarmHistoryGenerator:
    """Stateful, zero-sync, public-only natural-excitation generator for Hflash prehistory.

    Pre-samples all multi-scale industrial historical operating trajectories at initialization
    using stateless SplitMix64 seeding, so per-tick `act(obs, k)` executes with ZERO host syncs
    and ZERO privileged state access.
    """

    def __init__(
        self,
        batch_size: int,
        n_mv: int,
        *,
        steps: int,
        seed: int = 0,
        config: Optional[WarmHistoryConfig] = None,
        quiet_mask: Optional[Union[bool, torch.Tensor]] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.batch_size = int(batch_size)
        self.n_mv = int(n_mv)
        self.steps = max(0, int(steps))
        self.seed = int(seed)
        self.config = WarmHistoryConfig() if config is None else config
        self.device = torch.device(device)

        if self.batch_size < 1 or self.n_mv < 1:
            raise ValueError(f"batch_size ({batch_size}) and n_mv ({n_mv}) must be >= 1")

        if quiet_mask is None:
            qm = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        elif isinstance(quiet_mask, bool):
            qm = torch.full((self.batch_size,), bool(quiet_mask), dtype=torch.bool, device=self.device)
        else:
            qm = torch.as_tensor(quiet_mask, dtype=torch.bool, device=self.device).reshape(self.batch_size).clone()
        self.quiet_mask: torch.Tensor = qm
        self.active_mask: torch.Tensor = ~qm

        self._pi_int = torch.zeros((self.batch_size, self.n_mv), dtype=torch.float32, device=self.device)
        self._build_schedules()

        # Telemetry accumulators (populated when `record_step()` is called or inside `run_warm_history`)
        self._n_recorded: int = 0
        self._cum_du_slew = torch.zeros((self.batch_size, self.n_mv), dtype=torch.float32, device=self.device)
        self._quiet_max_act: float = 0.0
        self._u_init_frac: Optional[torch.Tensor] = None
        self._u_last_frac: Optional[torch.Tensor] = None
        self._mv_mask_ref: Optional[torch.Tensor] = None
        self._tripped_any = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        self._u_hist: list[torch.Tensor] = []
        self._a_hist: list[torch.Tensor] = []
        self._y_dev_hist: list[torch.Tensor] = []
        self._cv_valid_hist: list[torch.Tensor] = []

    def _build_schedules(self) -> None:
        B, M, T = self.batch_size, self.n_mv, max(1, self.steps)
        cfg = self.config
        gen = torch.Generator(device="cpu").manual_seed(_mix_seed(self.seed, B, M, T, "hflash_warm_hist_v1") & 0x7FFFFFFF)

        # 1. Assign one operating regime per unit deterministically
        reg_ids = torch.tensor([REGIME_NAME_TO_ID[r] for r in cfg.regimes], dtype=torch.long)
        w = torch.tensor(cfg.regime_weights, dtype=torch.float64)
        w = w / w.sum().clamp_min(1e-12)
        picks = torch.multinomial(w, num_samples=B, replacement=True, generator=gen)
        unit_regime = reg_ids[picks]  # (B,) int64 on CPU
        self.unit_regime_cpu: torch.Tensor = unit_regime.clone()
        self.unit_regime: torch.Tensor = unit_regime.to(self.device)

        # 2. Precompute per-tick target operating fractions `u_tgt_sched (T, B, M)` & step amplitudes `amp_sched (B, M)`
        amp_lo, amp_hi = float(cfg.amp_range[0]), float(cfg.amp_range[1])
        amp_bm = amp_lo + (amp_hi - amp_lo) * torch.rand((B, M), generator=gen, dtype=torch.float32)

        lo_in = float(cfg.interior_margin)
        hi_in = 1.0 - lo_in
        span_in = hi_in - lo_in

        # Multi-scale dwell per (B, M): alternate fast [6..14] and slow [16..36] across channels so
        # every MIMO unit excites BOTH fast loops and slow/RHP loops simultaneously!
        f_lo, f_hi = int(cfg.fast_dwell_range[0]), int(cfg.fast_dwell_range[1])
        s_lo, s_hi = int(cfg.slow_dwell_range[0]), int(cfg.slow_dwell_range[1])
        fast_dw = torch.randint(f_lo, f_hi + 1, (B, M), generator=gen, dtype=torch.long)
        slow_dw = torch.randint(s_lo, s_hi + 1, (B, M), generator=gen, dtype=torch.long)
        # Ensure slow channels get long holds on slow_ramp_multiscale and ~50% of all other units
        m_ar = torch.arange(M, dtype=torch.long)[None, :]
        b_ar = torch.arange(B, dtype=torch.long)[:, None]
        is_slow_ch = (((b_ar + m_ar) % 2) == 1) | (unit_regime[:, None] == REGIME_SLOW_RAMP_MULTISCALE)
        dwell = torch.where(is_slow_ch, slow_dw, fast_dw).clamp(2, max(2, T))

        # Staggered quasi-orthogonal onset phases across MVs (prevents collinear simultaneous jumps)
        phase = ((m_ar * 3 + torch.randint(0, 7, (B, 1), generator=gen)) % dwell.clamp_min(1))
        # On slow_ramp_multiscale, start moving at k=0..3 so delayed response arrives well before k0!
        is_sr_u = unit_regime == REGIME_SLOW_RAMP_MULTISCALE
        phase = torch.where(is_sr_u[:, None], m_ar % 4, phase)

        t_ar = torch.arange(T, dtype=torch.long)[:, None, None]  # (T, 1, 1)
        seg_id = ((t_ar + phase[None, :, :]) // dwell[None, :, :]).clamp_min(0)
        max_segs = int(seg_id.max().item()) + 2

        # Draw distinct bipolar interior setpoints per segment so consecutive segments actually move!
        raw_pts = lo_in + span_in * torch.rand((max_segs, B, M), generator=gen, dtype=torch.float32)
        # Alternate sides of 0.5 on even/odd segments so sustained bipolar moves occur cleanly
        side_sign = torch.where(
            ((torch.arange(max_segs)[:, None, None] + m_ar[None, :, :] + b_ar[None, :, :]) % 2) == 0,
            1.0,
            -1.0,
        )
        mag_dev = 0.14 + 0.24 * torch.rand((max_segs, B, M), generator=gen, dtype=torch.float32)
        bipolar_pts = (0.5 + side_sign * mag_dev).clamp(lo_in, hi_in)
        use_bip = torch.rand((max_segs, B, M), generator=gen) < 0.70
        seg_pts = torch.where(use_bip, bipolar_pts, raw_pts)
        u_tgt_sched = torch.gather(seg_pts, 0, seg_id)  # (T, B, M)

        # Regime 3 (saturation_excursion): drive 1..2 selected MVs toward near-limit during [T//5, 3*T//5]
        sat_mask = torch.zeros((B, M), dtype=torch.bool)
        for u in range(B):
            k_sat = 1 if M <= 2 else min(2, max(1, M // 3))
            perm_m = torch.randperm(M, generator=gen)[:k_sat]
            sat_mask[u, perm_m] = True
        sat_hi_side = torch.rand((B, M), generator=gen) < 0.5
        sat_u = torch.where(
            sat_hi_side,
            torch.full((B, M), 1.0 - float(cfg.sat_margin)),
            torch.full((B, M), float(cfg.sat_margin)),
        )
        t_sat_lo = max(2, T // 5)
        t_sat_hi = max(t_sat_lo + 4, (3 * T) // 5)
        in_sat_win = (t_ar[:, 0, 0] >= t_sat_lo) & (t_ar[:, 0, 0] < t_sat_hi)
        is_sat_u = unit_regime == REGIME_SATURATION_EXCURSION
        sat_apply = in_sat_win[:, None, None] & is_sat_u[None, :, None] & sat_mask[None, :, :]
        u_tgt_sched = torch.where(sat_apply, sat_u[None, :, :].expand(T, B, M), u_tgt_sched)

        # Regime 4 (slow_ramp_multiscale): crisp long directional hold [0..T//3) then reverse [T//3..2*T//3)
        # followed by gentle recovery [2*T//3..T), guaranteeing full delayed + RHP zero-crossing arrival!
        sr_sign0 = torch.where(torch.rand((B, M), generator=gen) < 0.5, 1.0, -1.0)
        sr_amp = 0.24 + 0.14 * torch.rand((B, M), generator=gen)
        t1 = max(8, T // 3)
        t2 = max(t1 + 8, (2 * T) // 3)
        sr_p1 = (0.5 + sr_sign0 * sr_amp).clamp(lo_in, hi_in)
        sr_p2 = (0.5 - sr_sign0 * sr_amp).clamp(lo_in, hi_in)
        sr_p3 = (0.5 + 0.40 * sr_sign0 * sr_amp).clamp(lo_in, hi_in)
        sr_sched = torch.where(
            t_ar < t1,
            sr_p1[None, :, :],
            torch.where(t_ar < t2, sr_p2[None, :, :], sr_p3[None, :, :]),
        )
        u_tgt_sched = torch.where(is_sr_u[None, :, None], sr_sched, u_tgt_sched)

        # Regime 2 (load_swing_regulation): correlated + uncorrelated swing component (anti-shortcut!)
        corr_sub = torch.rand((B,), generator=gen) < 0.50
        is_ls_corr = (unit_regime == REGIME_LOAD_SWING_REGULATION) & corr_sub
        common_wave = u_tgt_sched[:, :, :1].expand(T, B, M)
        blend_wave = (0.55 * common_wave + 0.45 * u_tgt_sched).clamp(lo_in, hi_in)
        u_tgt_sched = torch.where(is_ls_corr[None, :, None], blend_wave, u_tgt_sched)

        self._u_tgt_sched = u_tgt_sched.to(self.device)  # (T, B, M)
        self._amp_bm = amp_bm.to(self.device)            # (B, M)
        self._is_sp_or_ls = (
            (self.unit_regime == REGIME_SP_STEP_PRODUCTION) | (self.unit_regime == REGIME_LOAD_SWING_REGULATION)
        )[:, None]  # (B, 1) bool
        self._is_sat_u = (self.unit_regime == REGIME_SATURATION_EXCURSION)[:, None]  # (B, 1) bool
        self._sat_mask = sat_mask.to(self.device)  # (B, M) bool

    @torch.no_grad()
    def act(self, obs: Mapping[str, Any], k: int) -> torch.Tensor:
        """Compute realistic, strictly public-only prehistory action `(B, M)` in `[-1, 1]` at tick `k`."""
        cfg = self.config
        dev = self.device
        u_wp, lo_wp, hi_wp, slew_wp, auth = _resolve_public_write_point_geom(obs, device=dev)
        span = (hi_wp - lo_wp).clamp_min(1e-6)
        u_frac = ((u_wp - lo_wp) / span).clamp(0.0, 1.0)

        t_idx = min(max(int(k), 0), int(self._u_tgt_sched.shape[0]) - 1)
        u_tgt_frac = self._u_tgt_sched[t_idx]  # (B, M)

        # Operator step-hold / ramp-hold command in slew-fraction units:
        # proportional move toward `u_tgt_frac`, capped by per-channel `amp_bm`
        du_des_wp = (u_tgt_frac - u_frac) * span
        a_op = (du_des_wp / slew_wp).clamp(-1.0, 1.0)
        a_op = torch.minimum(torch.maximum(a_op, -self._amp_bm), self._amp_bm)

        # Public CV excursion safety guard (prevents open-loop prehistory trips on stiff/unstable plants)
        err_cv, safe_scale = _public_cv_excursion_scale(obs, safety_band_cap=cfg.safety_band_cap, device=dev)
        a_op_safe = a_op * safe_scale

        # Public-only mild incumbent PI for sp_step_production / load_swing_regulation on publicly-signed MVs
        pairing = torch.as_tensor(obs["pairing"], device=dev, dtype=torch.float32)
        gs = torch.as_tensor(obs["gain_sign"], device=dev, dtype=torch.float32)
        has_pub_sign = (gs.abs() > 0.5) & (pairing.sum(dim=1) > 0.5)  # (B, M) bool
        w_cm = pairing * gs[:, None, :]
        denom = pairing.sum(dim=1).clamp_min(1.0)
        mv_err = torch.einsum("bc,bcm->bm", err_cv, w_cm) / denom
        self._pi_int = torch.where(
            has_pub_sign & self.active_mask[:, None],
            (0.92 * self._pi_int + 0.08 * mv_err).clamp(-2.0, 2.0),
            torch.zeros_like(self._pi_int),
        )
        a_pi = (float(cfg.pi_kp) * mv_err + float(cfg.pi_ki) * self._pi_int).clamp(-0.60, 0.60)

        # Combine cleanly:
        #   - On sp_step_production / load_swing_regulation with public sign: mild incumbent PI + persistent trim
        #   - On unsigned MVs (uncertified outer_pi_sp / unpaired) & other regimes: pure sign-agnostic operator moves!
        use_pi_blend = self._is_sp_or_ls & has_pub_sign
        a_raw = torch.where(use_pi_blend, a_pi + 0.65 * a_op_safe, a_op_safe)
        a_raw = a_raw.clamp(-float(cfg.max_abs_action), float(cfg.max_abs_action))

        # Respect public write-point bounds (with safe interior clamp except saturation_excursion targets)
        eff_margin = torch.where(
            self._is_sat_u & self._sat_mask,
            torch.full_like(span, float(cfg.sat_margin) * 0.5),
            torch.full_like(span, 0.02),
        )
        lo_eff = lo_wp + eff_margin * span
        hi_eff = hi_wp - eff_margin * span
        max_up = ((hi_eff - u_wp) / slew_wp).clamp(-1.0, 1.0)
        max_dn = ((lo_eff - u_wp) / slew_wp).clamp(-1.0, 1.0)
        a_bounded = torch.minimum(torch.maximum(a_raw, max_dn), max_up)

        if cfg.respect_public_write_auth:
            a_bounded = torch.where(auth, a_bounded, torch.zeros_like(a_bounded))
        else:
            mv_m = torch.as_tensor(obs["mv_mask"], device=dev, dtype=torch.float32) > 0.5
            a_bounded = torch.where(mv_m, a_bounded, torch.zeros_like(a_bounded))

        # HARD INVARIANT: quiet units ALWAYS receive exact +0.0 action!
        a_out = torch.where(self.active_mask[:, None], a_bounded, torch.zeros_like(a_bounded))
        return a_out

    @torch.no_grad()
    def record_step(
        self,
        obs: Mapping[str, Any],
        exec_action: torch.Tensor,
        *,
        tripped: Optional[torch.Tensor] = None,
    ) -> None:
        """Record one executed prehistory tick for causal observability & quiet-safety telemetry."""
        dev = self.device
        u_wp, lo_wp, hi_wp, _, _ = _resolve_public_write_point_geom(obs, device=dev)
        span = (hi_wp - lo_wp).clamp_min(1e-6)
        u_frac = ((u_wp - lo_wp) / span).clamp(0.0, 1.0)
        mv_m = torch.as_tensor(obs["mv_mask"], device=dev, dtype=torch.float32) > 0.5

        a_t = exec_action.to(device=dev, dtype=torch.float32)
        if self._mv_mask_ref is None:
            self._mv_mask_ref = mv_m.clone()
            self._u_init_frac = u_frac.clone()
        self._u_last_frac = u_frac.clone()

        if bool(self.quiet_mask.any().item()):
            q_max = float(a_t[self.quiet_mask].abs().max().item())
            if q_max > self._quiet_max_act:
                self._quiet_max_act = q_max

        self._cum_du_slew = self._cum_du_slew + a_t.abs() * mv_m.float()
        if tripped is not None:
            self._tripped_any = self._tripped_any | tripped.to(device=dev, dtype=torch.bool)

        cv_val = torch.as_tensor(obs["cv_value"], device=dev, dtype=torch.float32)
        cv_tgt = torch.as_tensor(obs["cv_target"], device=dev, dtype=torch.float32)
        tol_src = obs.get("cv_tol")
        if tol_src is None:
            tol_src = obs["cv_band"]
        cv_tol = torch.as_tensor(tol_src, device=dev, dtype=torch.float32).clamp_min(1e-6)
        cv_ok = (
            (torch.as_tensor(obs["cv_mask"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs["cv_known"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs["cv_is_dv"], device=dev, dtype=torch.float32) < 0.5)
        )
        y_dev = ((cv_val - cv_tgt) / cv_tol).nan_to_num(0.0).clamp(-50.0, 50.0) * cv_ok.float()

        self._u_hist.append(u_frac.detach().cpu())
        self._a_hist.append(a_t.detach().cpu())
        self._y_dev_hist.append(y_dev.detach().cpu())
        self._cv_valid_hist.append(cv_ok.detach().cpu())
        self._n_recorded += 1

    @torch.no_grad()
    def summarize(self) -> WarmHistoryTelemetry:
        """Compute factual causal observability & quiet-preservation telemetry."""
        B = self.batch_size
        act_cpu = self.active_mask.detach().cpu()
        quiet_cpu = self.quiet_mask.detach().cpu()
        n_act = int(act_cpu.sum().item())
        n_quiet = int(quiet_cpu.sum().item())

        regime_counts = {name: 0 for name in WARM_HISTORY_REGIMES}
        for u in range(B):
            if bool(act_cpu[u].item()):
                r_id = int(self.unit_regime_cpu[u].item())
                regime_counts[WARM_HISTORY_REGIMES[r_id]] += 1

        if self._n_recorded == 0 or self._mv_mask_ref is None:
            return WarmHistoryTelemetry(
                steps=0,
                n_units=B,
                n_active_units=n_act,
                n_quiet_units=n_quiet,
                excited_mv_frac=0.0,
                unit_any_excited_frac=0.0,
                unit_all_excited_frac=0.0,
                mean_cum_du_slew=0.0,
                mean_mv_std=0.0,
                mean_cv_response_bands=0.0,
                low_freq_excitation_frac=0.0,
                lag_correlation_score=0.0,
                quiet_max_abs_action=float(self._quiet_max_act),
                quiet_max_u_disp=0.0,
                prehistory_trip_rate=float(self._tripped_any.float().mean().item()),
                regime_counts=regime_counts,
            )

        mv_m = self._mv_mask_ref.detach().cpu()
        cum_du = self._cum_du_slew.detach().cpu()
        U = torch.stack(self._u_hist, dim=1)          # (B, T, M)
        A = torch.stack(self._a_hist, dim=1)          # (B, T, M)
        Y = torch.stack(self._y_dev_hist, dim=1)      # (B, T, C)
        CV_OK = torch.stack(self._cv_valid_hist, dim=1)  # (B, T, C)
        T = int(U.shape[1])

        if n_quiet > 0 and self._u_init_frac is not None and self._u_last_frac is not None:
            u0_c = self._u_init_frac.detach().cpu()
            u1_c = self._u_last_frac.detach().cpu()
            q_disp = ((u1_c[quiet_cpu] - u0_c[quiet_cpu]).abs() * mv_m[quiet_cpu].float()).max().item()
        else:
            q_disp = 0.0

        if n_act == 0:
            return WarmHistoryTelemetry(
                steps=T,
                n_units=B,
                n_active_units=0,
                n_quiet_units=n_quiet,
                excited_mv_frac=0.0,
                unit_any_excited_frac=0.0,
                unit_all_excited_frac=0.0,
                mean_cum_du_slew=0.0,
                mean_mv_std=0.0,
                mean_cv_response_bands=0.0,
                low_freq_excitation_frac=0.0,
                lag_correlation_score=0.0,
                quiet_max_abs_action=float(self._quiet_max_act),
                quiet_max_u_disp=float(q_disp),
                prehistory_trip_rate=float(self._tripped_any.float().mean().item()),
                regime_counts=regime_counts,
            )

        mv_a = mv_m[act_cpu]              # (Ba, M)
        cum_a = cum_du[act_cpu]           # (Ba, M)
        U_a = U[act_cpu]                  # (Ba, T, M)
        Y_a = Y[act_cpu]                  # (Ba, T, C)
        CV_a = CV_OK[act_cpu]             # (Ba, T, C)
        mv_cnt = mv_a.float().sum().clamp_min(1.0)

        exc_mv = (cum_a >= 0.5) & mv_a
        excited_mv_frac = float(exc_mv.float().sum() / mv_cnt)
        unit_any_exc = float(exc_mv.any(dim=-1).float().mean().item())
        unit_all_exc = float((exc_mv | (~mv_a)).all(dim=-1).float().mean().item())
        mean_cum_du = float((cum_a * mv_a.float()).sum() / mv_cnt)

        mv_std = U_a.std(dim=1, unbiased=False) if T >= 2 else torch.zeros_like(cum_a)
        mean_mv_std = float((mv_std * mv_a.float()).sum() / mv_cnt)

        # Low-frequency excitation energy (moving-average window of 8 ticks): distinguishes persistent
        # slow/RHP-identifiable excitation from high-frequency 3-tick PRBS chatter!
        if T >= 8:
            k_win = min(8, T)
            # (Ba, M, T) -> avg_pool1d -> (Ba, M, T - k_win + 1)
            u_lf = torch.nn.functional.avg_pool1d(U_a.transpose(1, 2), kernel_size=k_win, stride=1)
            lf_std = u_lf.std(dim=-1, unbiased=False)
            lf_exc = (lf_std >= 0.025) & mv_a
            low_freq_frac = float(lf_exc.float().sum() / mv_cnt)
        else:
            low_freq_frac = float(((mv_std >= 0.025) & mv_a).float().sum() / mv_cnt)

        # Mean CV response in bands across active valid CVs
        cv_cnt = CV_a.float().sum().clamp_min(1.0)
        mean_cv_resp = float((Y_a.abs() * CV_a.float()).sum() / cv_cnt)

        # Descriptive public lagged cross-correlation proxy: max |corr(U_a(t), Y_a(t + lag))|
        # across lags in [1..min(T-4, 128)], averaged over active MVs.
        # NOTE: purely descriptive public correlation, NOT proof of causal identifiability
        # (exogenous disturbances/trends can yield high correlation even before dead-time elapses).
        lag_corr_score = 0.0
        if T >= 8:
            cand_lags = sorted({l for l in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112) if l <= T - 4})
            if cand_lags:
                best_corr = torch.zeros_like(cum_a)  # (Ba, M)
                for lag in cand_lags:
                    u_s = U_a[:, : T - lag, :]  # (Ba, L, M)
                    y_s = Y_a[:, lag:, :]       # (Ba, L, C)
                    u_c = u_s - u_s.mean(dim=1, keepdim=True)
                    y_c = y_s - y_s.mean(dim=1, keepdim=True)
                    u_n = u_c.norm(dim=1).clamp_min(1e-7)  # (Ba, M)
                    y_n = y_c.norm(dim=1).clamp_min(1e-7)  # (Ba, C)
                    # (Ba, C, M) correlation matrix
                    cov = torch.einsum("blc,blm->bcm", y_c, u_c)
                    corr = (cov / (y_n[:, :, None] * u_n[:, None, :])).abs().clamp(0.0, 1.0)
                    # Mask out constant signals
                    u_var_ok = u_c.abs().amax(dim=1) > 1e-4
                    y_var_ok = y_c.abs().amax(dim=1) > 1e-4
                    corr = corr * (y_var_ok[:, :, None] & u_var_ok[:, None, :]).float()
                    max_c = corr.amax(dim=1)  # (Ba, M)
                    best_corr = torch.maximum(best_corr, max_c)
                lag_corr_score = float((best_corr * mv_a.float()).sum() / mv_cnt)

        return WarmHistoryTelemetry(
            steps=T,
            n_units=B,
            n_active_units=n_act,
            n_quiet_units=n_quiet,
            excited_mv_frac=excited_mv_frac,
            unit_any_excited_frac=unit_any_exc,
            unit_all_excited_frac=unit_all_exc,
            mean_cum_du_slew=mean_cum_du,
            mean_mv_std=mean_mv_std,
            mean_cv_response_bands=mean_cv_resp,
            low_freq_excitation_frac=low_freq_frac,
            lag_correlation_score=lag_corr_score,
            quiet_max_abs_action=float(self._quiet_max_act),
            quiet_max_u_disp=float(q_disp),
            prehistory_trip_rate=float(self._tripped_any.float().mean().item()),
            regime_counts=regime_counts,
        )


@torch.no_grad()
def run_warm_history(
    batch: ProcessBatch,
    state: Optional[SimState] = None,
    *,
    steps: int = 64,
    seed: int = 0,
    config: Optional[WarmHistoryConfig] = None,
    quiet: bool = False,
    quiet_mask: Optional[torch.Tensor] = None,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    record_obs: bool = False,
) -> WarmHistoryResult:
    """Execute a full standalone warm-history pre-handover rollout on any Hflash `ProcessBatch`.

    Returns live continuous `SimState` at `handover_tick = steps` together with factual
    `WarmHistoryTelemetry` (and optional public `(obs_seq, action_seq)` trajectories).
    """
    n_steps = max(0, int(steps))
    dev = batch.device
    st = hflash_reset(batch, calm=bool(quiet)) if state is None else state.clone()

    qm: Union[bool, torch.Tensor] = quiet_mask if quiet_mask is not None else bool(quiet)
    gen = WarmHistoryGenerator(
        batch.n,
        batch.nmv,
        steps=n_steps,
        seed=seed,
        config=config,
        quiet_mask=qm,
        device=dev,
    )
    obs_seq: Optional[list[Obs]] = [] if record_obs else None
    act_seq: Optional[list[torch.Tensor]] = [] if record_obs else None
    calm_flag = bool(quiet_mask.all().item()) if quiet_mask is not None else bool(quiet)

    for k in range(n_steps):
        obs_k = hflash_observe(batch, st, k, units=units, unpaired=unpaired, obs_version=obs_version)
        a_k = gen.act(obs_k, k)
        alive = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.float32)
        exec_k = a_k * alive[:, None]
        if obs_seq is not None and act_seq is not None:
            obs_seq.append(obs_k)
            act_seq.append(exec_k.clone())
        st, out_k = hflash_step(
            batch,
            st,
            exec_k.to(device=dev, dtype=batch.dtype),
            k,
            guard_mode=guard_mode,
            calm=calm_flag,
            unpermute=True,
        )
        gen.record_step(obs_k, exec_k, tripped=(out_k.trip | out_k.fail))

    return WarmHistoryResult(
        state=st,
        handover_tick=n_steps,
        telemetry=gen.summarize(),
        obs_seq=obs_seq,
        action_seq=act_seq,
    )


@torch.no_grad()
def audit_warm_history_causal_visibility(
    batch: ProcessBatch,
    state: Optional[SimState] = None,
    *,
    steps: int = 64,
    seed: int = 0,
    config: Optional[WarmHistoryConfig] = None,
    quiet: bool = False,
    quiet_mask: Optional[torch.Tensor] = None,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    cv_diff_eps: float = 1e-6,
    mv_diff_eps: float = 1e-6,
) -> WarmHistoryCausalAudit:
    """Offline counterfactual self-audit measuring action-induced public CV visibility.

    Clones the exact initial `SimState` (including RNG state, disturbances, and noise stream)
    and executes TWO trajectories on the exact same `hflash.core.step.step` path:
      1. Warm trajectory driven by `WarmHistoryGenerator`,
      2. Counterfactual zero-action baseline (`a_k == 0` for every tick).

    Strictly for offline generator auditing (e.g. verifying that on `delay=96`, 64 ticks yield
    0 visible CVs while 160 ticks yield action-induced CV deltas starting at tick 97, and on
    `delay=128`, starting at tick 129). Never called inside policies or online training loops.
    """
    n_steps = max(0, int(steps))
    dev = batch.device
    st0 = hflash_reset(batch, calm=bool(quiet)) if state is None else state.clone()
    st_w = st0.clone()
    st_z = st0.clone()

    qm: Union[bool, torch.Tensor] = quiet_mask if quiet_mask is not None else bool(quiet)
    gen = WarmHistoryGenerator(
        batch.n,
        batch.nmv,
        steps=n_steps,
        seed=seed,
        config=config,
        quiet_mask=qm,
        device=dev,
    )
    calm_flag = bool(quiet_mask.all().item()) if quiet_mask is not None else bool(quiet)

    obs_0 = hflash_observe(batch, st_w, 0, units=units, unpaired=unpaired, obs_version=obs_version)
    valid_mv = torch.as_tensor(obs_0["mv_mask"], device=dev, dtype=torch.float32) > 0.5  # (B, M)
    valid_cv_ever = torch.zeros(
        (batch.n, batch.ncv), device=dev, dtype=torch.bool
    )  # Union over window of non-DV CVs valid in BOTH trajectories

    mv_ever_diff = torch.zeros_like(valid_mv)
    cv_ever_diff = torch.zeros_like(valid_cv_ever)
    per_unit_first_cv: list[Optional[int]] = [None for _ in range(batch.n)]
    first_mv_tick: Optional[int] = None
    first_cv_tick: Optional[int] = None
    cv_sq_sum = 0.0
    cv_sq_count = 0
    cv_max_abs = 0.0

    for k in range(n_steps):
        obs_w_k = hflash_observe(batch, st_w, k, units=units, unpaired=unpaired, obs_version=obs_version)
        a_k = gen.act(obs_w_k, k)
        alive_w = (~(st_w.fail | st_w.tripped)).to(device=dev, dtype=torch.float32)
        exec_k = a_k * alive_w[:, None]
        zero_k = torch.zeros_like(exec_k)

        st_w, out_w = hflash_step(
            batch,
            st_w,
            exec_k.to(device=dev, dtype=batch.dtype),
            k,
            guard_mode=guard_mode,
            calm=calm_flag,
            unpermute=True,
        )
        st_z, _ = hflash_step(
            batch,
            st_z,
            zero_k.to(device=dev, dtype=batch.dtype),
            k,
            guard_mode=guard_mode,
            calm=calm_flag,
            unpermute=True,
        )
        gen.record_step(obs_w_k, exec_k, tripped=(out_w.trip | out_w.fail))

        # Compare post-step public observations at observation tick `t = k + 1`
        obs_w_next = hflash_observe(batch, st_w, k + 1, units=units, unpaired=unpaired, obs_version=obs_version)
        obs_z_next = hflash_observe(batch, st_z, k + 1, units=units, unpaired=unpaired, obs_version=obs_version)
        obs_tick = k + 1

        u_w = torch.as_tensor(
            obs_w_next["mv_write_point_pos"] if obs_w_next.get("mv_write_point_pos") is not None else obs_w_next["mv_pos"],
            device=dev,
            dtype=torch.float32,
        )
        u_z = torch.as_tensor(
            obs_z_next["mv_write_point_pos"] if obs_z_next.get("mv_write_point_pos") is not None else obs_z_next["mv_pos"],
            device=dev,
            dtype=torch.float32,
        )
        mv_d = (u_w - u_z).abs()
        mv_hit = (mv_d > float(mv_diff_eps)) & valid_mv
        mv_ever_diff = mv_ever_diff | mv_hit
        if first_mv_tick is None and bool(mv_hit.any().item()):
            first_mv_tick = obs_tick

        v_cv_t = (
            (torch.as_tensor(obs_w_next["cv_mask"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs_z_next["cv_mask"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs_w_next["cv_known"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs_z_next["cv_known"], device=dev, dtype=torch.float32) > 0.5)
            & (torch.as_tensor(obs_w_next["cv_is_dv"], device=dev, dtype=torch.float32) < 0.5)
            & (torch.as_tensor(obs_z_next["cv_is_dv"], device=dev, dtype=torch.float32) < 0.5)
        )
        valid_cv_ever = valid_cv_ever | v_cv_t
        y_w = torch.as_tensor(obs_w_next["cv_value"], device=dev, dtype=torch.float32)
        y_z = torch.as_tensor(obs_z_next["cv_value"], device=dev, dtype=torch.float32)
        cv_d = ((y_w - y_z).abs()).nan_to_num(0.0) * v_cv_t.float()
        cv_hit = (cv_d > float(cv_diff_eps)) & v_cv_t
        cv_ever_diff = cv_ever_diff | cv_hit

        max_t = float(cv_d.max().item()) if cv_d.numel() > 0 else 0.0
        if max_t > cv_max_abs:
            cv_max_abs = max_t
        n_v_t = int(v_cv_t.sum().item())
        if n_v_t > 0:
            cv_sq_sum += float((cv_d * cv_d).sum().item())
            cv_sq_count += n_v_t

        if bool(cv_hit.any().item()):
            if first_cv_tick is None:
                first_cv_tick = obs_tick
            unit_hits = cv_hit.any(dim=1).detach().cpu().tolist()
            for u_i, hit_u in enumerate(unit_hits):
                if hit_u and per_unit_first_cv[u_i] is None:
                    per_unit_first_cv[u_i] = obs_tick

    n_valid_mvs = int(valid_mv.sum().item())
    n_diff_mvs = int(mv_ever_diff.sum().item())
    n_units_diff_mv = int(mv_ever_diff.any(dim=1).sum().item())
    n_valid_cvs = int(valid_cv_ever.sum().item())
    n_vis_cvs = int(cv_ever_diff.sum().item())
    n_units_vis_cv = int(cv_ever_diff.any(dim=1).sum().item())
    cv_rms = math.sqrt(cv_sq_sum / max(1, cv_sq_count)) if cv_sq_count > 0 else 0.0

    return WarmHistoryCausalAudit(
        steps=n_steps,
        n_units=batch.n,
        n_valid_mvs=n_valid_mvs,
        n_differing_mvs=n_diff_mvs,
        differing_mv_frac=float(n_diff_mvs / n_valid_mvs) if n_valid_mvs > 0 else 0.0,
        n_units_with_differing_mv=n_units_diff_mv,
        n_valid_cvs=n_valid_cvs,
        n_visible_cvs=n_vis_cvs,
        visible_cv_frac=float(n_vis_cvs / n_valid_cvs) if n_valid_cvs > 0 else 0.0,
        n_units_with_visible_cv=n_units_vis_cv,
        unit_visible_cv_frac=float(n_units_vis_cv / max(1, batch.n)),
        first_visible_mv_tick=first_mv_tick,
        first_visible_cv_tick=first_cv_tick,
        per_unit_first_visible_cv_tick=tuple(per_unit_first_cv),
        action_induced_cv_max_abs=float(cv_max_abs),
        action_induced_cv_rms=float(cv_rms),
        warm_telemetry=gen.summarize(),
    )


@torch.no_grad()
def build_feed_discharge_cascade_batch(
    n_units: int = 8,
    *,
    seed: int = 10_000_001,
    certify_direction: bool = True,
    certify_prob: Optional[float] = None,
    permute_slots: bool = True,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ProcessBatch:
    """Build a canonical same-action feed + discharge flow PID cascade on standard Hflash physics.

    Runs on the EXACT single `hflash.core.step.step` / `step_wired` execution path (zero forked
    physics). Each unit has two same-action (`kp > 0`) flow PIDs (`outer_pi_sp`) driving a shared
    outer inventory/level CV in OPPOSITE (`+1.0` feed vs `-1.0` discharge) SP -> CV directions:
      - MV 0 (`feed_flow.SP`, `inner_pv_idx=2`, `kp_0 > 0`): raises feed flow CV 2 AND raises
        shared outer inventory CV 0 (`+1.0` SP -> primary CV 0).
      - MV 1 (`disch_flow.SP`, `inner_pv_idx=3`, `kp_1 > 0`): raises discharge flow CV 3 AND
        lowers shared outer inventory CV 0 & primary vessel CV 1 (`-1.0` SP -> primary CV 1).
    Delegates direction certification strictly to `hflash.wiring.certify_outer_pi_write_point_direction`.
    """
    from hflash.core.linear_kernel import valve_flow
    from hflash.core.types import BIG, DMAX, NSEG, flatten_fields, pack_layout
    from hflash.plants.prior import SEG_FIELDS, TASK_FIELDS
    from hflash.wiring import (
        ChannelWiringSpec,
        certify_write_point_prior,
        compile_wiring_recipe,
    )

    n = int(n_units)
    if n < 1:
        raise ValueError(f"n_units must be >= 1, got {n_units}")
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(_mix_seed(seed, n, "feed_disch_cascade_v1") & 0x7FFFFFFF)
    ncv, nmv, nd, nq = 4, 2, 1, 1
    ndq = nd + nq
    nu = nmv + ndq
    nseg = 4

    def z(*s: int, val: float = 0.0) -> torch.Tensor:
        return torch.full((n, *s), val, dtype=dtype, device="cpu")

    # Gains:
    #   CV 0 (shared vessel A inventory, tracked, paired to MV 0): +k_in * u0 - k_out * u1
    #   CV 1 (downstream/drain vessel B inventory, tracked, paired to MV 1): -k_drain * u1 + k_cross * u0
    #   CV 2 (fast feed flow sensor, zone PV, inner_pv for MV 0): +k_f0 * u0
    #   CV 3 (fast discharge flow sensor, zone PV, inner_pv for MV 1): +k_f1 * u1
    k_in = (0.75 + 0.45 * torch.rand((n,), generator=gen)).to(dtype)
    k_out = (0.65 + 0.40 * torch.rand((n,), generator=gen)).to(dtype)
    k_drain = (0.70 + 0.45 * torch.rand((n,), generator=gen)).to(dtype)
    k_cross = (0.18 + 0.14 * torch.rand((n,), generator=gen)).to(dtype)
    k_f0 = (0.85 + 0.30 * torch.rand((n,), generator=gen)).to(dtype)
    k_f1 = (0.85 + 0.30 * torch.rand((n,), generator=gen)).to(dtype)

    K = z(ncv, nu)
    K[:, 0, 0] = k_in
    K[:, 0, 1] = -k_out
    K[:, 1, 0] = k_cross
    K[:, 1, 1] = -k_drain
    K[:, 2, 0] = k_f0
    K[:, 3, 1] = k_f1
    # Load disturbance entering shared inventory CV 0 & CV 1
    K[:, 0, 2] = 0.25
    K[:, 0, 3] = 0.30
    K[:, 1, 3] = -0.25

    tau_outer = (8.0 + 16.0 * torch.rand((n, 2), generator=gen)).to(dtype)
    tau_flow = (1.8 + 2.0 * torch.rand((n, 2), generator=gen)).to(dtype)
    p1r = z(ncv, nu, val=-0.25)
    p1r[:, 0, :nmv] = -1.0 / tau_outer[:, 0:1]
    p1r[:, 1, :nmv] = -1.0 / tau_outer[:, 1:2]
    p1r[:, 2, 0] = -1.0 / tau_flow[:, 0]
    p1r[:, 3, 1] = -1.0 / tau_flow[:, 1]
    p2r = p1r * 2.0

    dead = z(ncv, nu, val=0.0)
    dead[:, 0, :nmv] = torch.randint(2, 10, (n, nmv), generator=gen).to(dtype)
    dead[:, 1, :nmv] = torch.randint(2, 10, (n, nmv), generator=gen).to(dtype)
    dead[:, 2, 0] = 1.0
    dead[:, 3, 1] = 1.0

    trk = z(ncv)
    trk[:, 0] = 1.0
    trk[:, 1] = 1.0
    zon = z(ncv)
    zon[:, 2] = 1.0
    zon[:, 3] = 1.0
    dvr = z(ncv)
    prc = trk + zon
    mvm = z(nmv, val=1.0)
    dact = z(ndq, val=1.0)
    link = z(ncv, nmv)
    link[:, 0, 0] = 1.0
    link[:, 1, 1] = 1.0
    psign = z(nmv)
    psign[:, 0] = 1.0   # bare MV 0 -> CV 0 is +1
    psign[:, 1] = -1.0  # bare MV 1 -> CV 1 is -1

    un = z(nmv, val=0.5)
    gam = z(nmv, val=1.0)
    ue = valve_flow(un, gam, mvm)
    w0 = torch.cat((ue, z(ndq, val=0.0)), dim=1)
    kw0 = (K * w0[:, None, :]).sum(dim=-1)
    bias0 = 0.5 - kw0

    seg0: dict[str, torch.Tensor] = {
        "K": K,
        "p1r": p1r,
        "p1i": z(ncv, nu),
        "p2r": p2r,
        "p2i": z(ncv, nu),
        "c0r": z(ncv, nu, val=1.0),
        "c0i": z(ncv, nu),
        "c1r": z(ncv, nu),
        "c1i": z(ncv, nu),
        "dead": dead,
        "gam": gam,
        "fs": z(nmv),
        "fd": z(nmv),
        "tlag": z(ncv, val=1.0),
        "wa": z(ncv),
        "wb": z(ncv, val=0.5),
        "wc": z(ncv, val=0.12),
        "bias": bias0,
        "dlev": z(ndq),
    }
    lay, _ = pack_layout(seg0, SEG_FIELDS)
    segs = [seg0]
    for s_i in range(1, nseg):
        sn = {k: v.clone() for k, v in seg0.items()}
        if s_i == 2:
            sn["dlev"][:, 1] = ((torch.rand((n,), generator=gen) * 2.0 - 1.0) * 0.35).to(dtype)
        segs.append(sn)
    P_flat = torch.stack([flatten_fields(s, SEG_FIELDS) for s in segs], dim=1)

    t0: dict[str, torch.Tensor] = {
        "tgt": z(ncv, val=0.5),
        "plo": z(ncv, val=0.05) * zon,
        "phi": z(ncv, val=0.95) * zon + z(ncv, val=1.0) * (1.0 - zon),
        "scale": z(ncv, val=0.04) * trk + z(ncv, val=0.45) * zon,
        "cvw": trk.clone(),
        "lo": z(ncv, val=0.05) * zon + z(ncv, val=-1e6) * (1.0 - zon),
        "hi": z(ncv, val=0.95) * zon + z(ncv, val=1e6) * (1.0 - zon),
        "ulo": z(nmv, val=0.05),
        "uhi": z(nmv, val=0.95),
        "rtgt": z(ncv, val=0.5),
        "alo": z(ncv),
        "ahi": z(ncv),
        "blo": z(ncv),
        "bhi": z(ncv),
    }
    tlay, _ = pack_layout(t0, TASK_FIELDS)
    tasks = [t0]
    for s_i in range(1, nseg):
        tn = {k: v.clone() for k, v in t0.items()}
        if s_i in (1, 3):
            dtgt = ((torch.rand((n, 2), generator=gen) * 2.0 - 1.0) * 0.14).to(dtype)
            tn["tgt"][:, :2] = (0.5 + dtgt).clamp(0.25, 0.75)
            tn["rtgt"][:, :2] = tn["tgt"][:, :2].clone()
        tasks.append(tn)
    T_flat = torch.stack([flatten_fields(t, TASK_FIELDS) for t in tasks], dim=1)

    seg_k = torch.tensor([[0, 64, 160, 280]], dtype=torch.long).expand(n, nseg).clone()
    kinds = torch.tensor([[-1, 0, 3, 0]], dtype=torch.long).expand(n, nseg).clone()
    ramp = z(nseg)
    hold_k = seg_k.clone()

    c: dict[str, torch.Tensor] = {
        "trk": trk,
        "zon": zon,
        "dvr": dvr,
        "prc": prc,
        "rowm": prc.clone(),
        "mvm": mvm,
        "dact": dact,
        "uact": torch.cat((mvm, dact), dim=1),
        "link": link,
        "rst": z(ncv),
        "spr": z(nmv),
        "stock": z(ncv),
        "iz": z(ncv),
        "integ": z(ncv),
        "tint": z(ncv, val=40.0),
        "lam": z(ncv),
        "vc": z(ncv, val=0.5),
        "nlag": z(ncv, val=1.0),
        "bias": bias0.clone(),
        "bandf": z(ncv, val=0.04),
        "sband": z(ncv, val=0.04),
        "aa": z(nmv, val=0.15),
        "slew": z(nmv, val=0.08),
        "c_seat": z(nmv),
        "warp": torch.zeros((n,), dtype=dtype),
        "jload": torch.zeros((n,), dtype=torch.long),
        "uref": torch.full((n,), 0.5, dtype=dtype),
        "kap": torch.zeros((n,), dtype=dtype),
        "dt": torch.full((n,), 10.0, dtype=dtype),
        "dvsel": torch.zeros((n, ncv), dtype=torch.long),
        "curve_kind": torch.zeros((n, ncv), dtype=torch.long),
        "psign": psign,
        "ou_a": z(ndq, val=0.95),
        "ou_s": z(ndq, val=0.01),
        "od_a": z(ncv, val=0.95),
        "od_s": z(ncv),
        "od_l": z(ncv, val=0.5),
        "nw": z(ncv, val=0.003) * prc,
        "cn_a": z(ncv, val=0.9),
        "cn_s": z(ncv),
        "as": z(ncv),
        "quant": z(ncv),
        "an_T": z(ncv),
        "an_ph": z(ncv),
        "spike": z(ncv),
        "bad": z(ncv),
        "mech": torch.zeros((n,), dtype=dtype),
        "mrow": z(ncv),
        "nm": torch.full((n,), float(nmv), dtype=dtype),
        "T": torch.full((n,), 15.0, dtype=dtype),
        "rth": torch.full((n,), 0.3, dtype=dtype),
        "store": torch.zeros((n,), dtype=dtype),
        "arch": torch.zeros((n,), dtype=dtype),
        "linear": torch.ones((n,), dtype=dtype),
    }
    start = {
        "un": un,
        "u": un.clone(),
        "ue": ue,
        "v": z(ncv, val=0.5),
        "tgt": t0["tgt"].clone(),
        "mx": torch.zeros((n, 1), dtype=dtype),
    }
    row_perm = torch.argsort(torch.rand((n, ncv), generator=gen), dim=-1) if permute_slots else None
    mv_perm = torch.argsort(torch.rand((n, nmv), generator=gen), dim=-1) if permute_slots else None

    base = ProcessBatch(
        n=n,
        dims=(ncv, nmv, nd, nq),
        P=P_flat,
        lay=lay,
        T=T_flat,
        tlay=tlay,
        c=c,
        start=start,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        k_first=seg_k[:, 1].clone(),
        dmax=DMAX,
        seed=int(seed),
        row_perm=row_perm,
        mv_perm=mv_perm,
        row_names=("level_shared", "level_drain", "feed_flow", "disch_flow"),
        mv_names=("feed_valve", "disch_valve"),
        meta={"family": "feed_discharge_cascade"},
    )

    eff_cert_p = (1.0 if certify_direction else 0.0) if certify_prob is None else float(certify_prob)
    per_unit_specs: list[tuple[ChannelWiringSpec, ...]] = []
    disclose_mask = torch.zeros((n, nmv), dtype=torch.bool)
    for u in range(n):
        chs: list[ChannelWiringSpec] = []
        for j, (tag, inner_pv, k_flow) in enumerate(
            (("feed_flow.SP", 2, float(k_f0[u].item())), ("disch_flow.SP", 3, float(k_f1[u].item())))
        ):
            # BOTH inner flow PIDs are same-action (kp > 0)!
            kp_j = max(0.25, min(0.85, 0.45 / max(k_flow, 0.25)))
            ti_j = max(15.0, float(tau_flow[u, j].item()) * 10.0)
            disclose_mask[u, j] = bool(float(torch.rand((1,), generator=gen).item()) < eff_cert_p)
            chs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    physical_device_id=f"fdc:u{u}:mv{j}",
                    write_tag=tag,
                    write_unit="m3/h",
                    role="outer_pi_sp",
                    inner_pv_idx=inner_pv,
                    kp=kp_j,
                    ti=ti_j,
                    readback_source="sp_readback",
                    sp_lo=0.05,
                    sp_hi=0.95,
                    write_offset=0.0,
                    write_scale=1.0,
                    expose_role_to_policy=True,
                    prior_direction_certified=False,
                    certified_gain_sign=None,
                )
            )
        per_unit_specs.append(tuple(chs))

    # Delegate direction certification strictly to W1's single certification authority!
    certified_specs, _ = certify_write_point_prior(
        base,
        per_unit_specs,
        disclose_mask=disclose_mask,
        check_mimo_closed_loop=True,
    )
    wired = compile_wiring_recipe(base, certified_specs)
    return wired.to(dev) if dev.type != "cpu" else wired


__all__ = [
    "DEFAULT_WARM_REGIME_WEIGHTS",
    "REGIME_LOAD_SWING_REGULATION",
    "REGIME_NAME_TO_ID",
    "REGIME_OPERATOR_STEP_HOLD",
    "REGIME_SATURATION_EXCURSION",
    "REGIME_SLOW_RAMP_MULTISCALE",
    "REGIME_SP_STEP_PRODUCTION",
    "WARM_HISTORY_REGIMES",
    "WarmHistoryCausalAudit",
    "WarmHistoryConfig",
    "WarmHistoryGenerator",
    "WarmHistoryResult",
    "WarmHistoryTelemetry",
    "audit_warm_history_causal_visibility",
    "build_feed_discharge_cascade_batch",
    "run_warm_history",
]
