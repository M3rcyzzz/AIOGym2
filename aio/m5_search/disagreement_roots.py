"""Stage 2 Disagreement-Focused Root Scheduler, Random Full-Length Floor & 18-Slot CPU M5 Ring.

Training/simulation-only module (ZERO deploy imports or deploy-controller dependencies!).

Implements M.5 V5 PR-2:
  1. **Refresh-Aligned Scan Grid**:
       Evaluates candidate root triggers on ticks aligned to `refresh=8` (plus deterministic
       `{0, +1}` parity jitter on wired batches), matching the 18-slot CPU `M5State` ring so
       replay prefix groups stay aligned and never fragment.
  2. **Three Strictly Causal Trigger Signals per Unit `u` at Grid Tick `t`**:
       - **Teacher-Student Disagreement** (gated strictly to `teacher_active_u & ~blind_ent_gate`;
         NEVER uses privileged Hflash teachers on blind/unidentified units!):
           `D_act = sqrt(sum_j m_auth * (a_stu - a_tea)^2 / max(1, sum m_auth))`
           `D_inf = max_{j in m_auth} |a_stu - a_tea|`
           `I_disagree = teacher_active_u & ~blind_ent_gate & ((D_act >= 0.12) | (D_inf >= 0.22))`
       - **Cheap Student-vs-Hold Q-Gap Screen** (100% teacher-free & active on blind roots!):
           * When TwoHot `value_head` is calibrated (`bootstrap_weight >= 0.20`): 1-step lookahead
             on cloned causal `frozen_b` (`Q_stu = c_0(a_stu) + gamma * V(s_1^stu)` vs
             `Q_hold = c_0(0) + gamma * V(s_1^hold)` — 2 Hflash ticks, zero rollout loop!).
           * Otherwise: cheap `K=2` (`student`, `hold_1step`), `H_scr=16` causal micro-screen.
           * `I_qgap = (|Q_stu - Q_hold| > max(0.15, 0.08 * max(|Q_stu|, |Q_hold|))) | (surv_stu != surv_hold)`
       - **High-Urgency Event Onset** (100% public `ObsV2Step` observables, controlled non-DV mask):
           `U = max(max|dy_innov|/0.35, max(viol_lo, viol_hi)/0.10, max(|err_t|-|err_{t-1}|)_+/0.30,
                    1.2*I[auth_flip], max(|slip_ema|)/0.30, I[near_rail >= 0.85 & ||a_stu||_inf > 0.05])`
           `I_urg = (U >= 1.0)`
       - **Continuous Priority**:
           `S_root = 1.0 * (D_act / 0.12) + 0.75 * min(3.0, D_Q / 0.08) + 0.75 * U`
  3. **Budget Partition, Cooldown, Batched Triggering & 15-20% Random Full-Length Floor**:
       - `n_rand = max(1, floor(random_fork_floor_frac * n_forks_ep))` with stochastic rounding
         around `random_fork_floor_frac = 0.20` (yielding exact `[0.18, 0.20]` across episodes),
         ALWAYS evaluated at full `K` and full `H_roll` (`force_full_eval=True`).
       - `n_dis = n_forks_ep - n_rand` (~80% disagreement quota), honoring per-unit refractory
         cooldown `refractory_ticks = 16`, batched launch when `|E_t| >= ceil(0.25 * B_alive)`
         OR `max_{u in E_t} S_root[u, t] >= 2.0`, and full-length fallback drain at
         `t >= 0.85 * ep_steps` (`root_source = "fallback"`).
  4. **18-Slot Refresh-Aligned CPU `M5State` Ring**:
       Stores `(tick, m5_state_to_cpu(m5_state, clone=True))` every `refresh=8` ticks
       (`18 * 8 = 144 >= max_prefix_len = 128`), guaranteeing `< 1e-5` FP32 replay reconstruction
       for arbitrary dynamic forks (including multi-segment parking and wired parity jitter).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core_v5 import M5Policy, M5State
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.obs_v2 import (
    MV_IDX,
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
)
from aio.m5_search.belief_forks import make_causal_eval_batch
from aio.m5_search.replay_reanalyze import (
    m5_state_to_cpu,
    select_obs_v2_state,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState

ROOT_SOURCE_FIXED: str = "fixed"
ROOT_SOURCE_DISAGREEMENT: str = "disagreement"
ROOT_SOURCE_RANDOM_FLOOR: str = "random_floor"
ROOT_SOURCE_FALLBACK: str = "fallback"
VALID_ROOT_SOURCES: tuple[str, ...] = (
    ROOT_SOURCE_FIXED,
    ROOT_SOURCE_DISAGREEMENT,
    ROOT_SOURCE_RANDOM_FLOOR,
    ROOT_SOURCE_FALLBACK,
)


# ==============================================================================
# Stateless Deterministic Hashing (Zero Global RNG Mutation)
# ==============================================================================
def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _hash_key(*parts: Any) -> int:
    h = 0x243F6A8885A308D3
    for part in parts:
        if isinstance(part, int):
            v = int(part) & 0xFFFFFFFFFFFFFFFF
        else:
            b = str(part).encode("utf-8")
            v = 0xCBF29CE484222325
            for byte in b:
                v = ((v ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = _splitmix64(h ^ v)
    return h


def _hash_float(*parts: Any) -> float:
    return float(_hash_key(*parts) >> 11) / float(1 << 53)


# ==============================================================================
# 18-Slot Refresh-Aligned CPU `M5State` Ring Helpers
# ==============================================================================
def default_m5_ring_slots(max_prefix_len: int = 128, refresh: int = 8) -> int:
    """Return compact refresh-aligned CPU ring capacity covering `max_prefix_len` ticks.

    For standard Blackwell/M.5 defaults (`max_prefix_len=128, refresh=8`), returns exact `18`
    (`18 * 8 = 144 >= 128`, leaving room for the current tick + non-aligned wired parity jitter).
    Automatically scales cleanly if a caller configures a smaller `refresh` (e.g. `refresh=4`).
    """
    mp = max(1, int(max_prefix_len))
    rf = max(1, int(refresh))
    return max(18, (mp + rf - 1) // rf + 2)


def push_m5_state_ring(
    ring: deque[tuple[int, M5State]],
    tick: int,
    m5_state: M5State,
    *,
    refresh: int = 8,
) -> bool:
    """Store `(tick, m5_state_to_cpu(m5_state, clone=True))` in `ring` iff `tick % refresh == 0`.

    Returns True if a snapshot was appended, False otherwise.
    """
    rf = max(1, int(refresh))
    t_int = int(tick)
    if (t_int % rf) != 0:
        return False
    snap = m5_state_to_cpu(m5_state, clone=True)
    if int(snap.tick) != t_int:
        raise RuntimeError(
            f"push_m5_state_ring tick mismatch: expected m5_state.tick=={t_int}, got {int(snap.tick)}"
        )
    if ring and ring[-1][0] == t_int:
        ring[-1] = (t_int, snap)
    else:
        ring.append((t_int, snap))
    return True


def lookup_m5_state_ring(
    ring: Sequence[tuple[int, M5State]],
    *,
    fork_tick: int,
    obs_ring_len: int,
) -> tuple[Optional[M5State], int]:
    """Retrieve exact `init_m5_state` and `obs_prefix` slice offset for a dynamic fork at `fork_tick`.

    Given `obs_v2_ring` holding the last `obs_ring_len` ticks `[t_min_obs, ..., fork_tick - 1]`
    where `t_min_obs = fork_tick - obs_ring_len`:
      - When `t_min_obs <= 0`: returns `(None, 0)` (prefix starts from tick 0 with zero-init state).
      - When `t_min_obs > 0`: finds the smallest refresh-aligned `(tick_r, st_r)` in `ring` with
        `t_min_obs <= tick_r <= fork_tick`, returning `(st_r, tick_r - t_min_obs)` so
        `int(st_r.tick) + (obs_ring_len - slice_offset) == fork_tick` holds identically even on
        wired `{0, +1}` parity-jittered or non-aligned ticks!
    """
    k_sim = int(fork_tick)
    l_obs = int(obs_ring_len)
    t_min_obs = k_sim - l_obs
    if t_min_obs <= 0:
        return None, 0

    best_entry: Optional[tuple[int, M5State]] = None
    for tick_r, st_r in ring:
        if t_min_obs <= int(tick_r) <= k_sim:
            if best_entry is None or int(tick_r) < best_entry[0]:
                best_entry = (int(tick_r), st_r)

    if best_entry is None:
        avail = [int(t) for t, _ in ring]
        raise RuntimeError(
            f"Dynamic M5State ring miss at fork_tick={k_sim} (t_min_obs={t_min_obs}, "
            f"obs_ring_len={l_obs}); available ring ticks={avail}"
        )

    tick_anchor, st_anchor = best_entry
    if int(st_anchor.tick) != tick_anchor:
        raise RuntimeError(
            f"Corrupted M5State ring entry at tick={tick_anchor}: st.tick={int(st_anchor.tick)}"
        )
    slice_offset = tick_anchor - t_min_obs
    return st_anchor, slice_offset


# ==============================================================================
# Configuration & Structured Outputs
# ==============================================================================
@dataclass
class DisagreementRootConfig:
    """Configuration for Stage 2 Disagreement-Focused Root Scheduler & Random Floor."""

    refresh: int = 8

    # Signal 1: Teacher-Student Disagreement (strictly gated on teacher_active_u & ~blind_ent_gate)
    disagree_l2_thresh: float = 0.12
    disagree_inf_thresh: float = 0.22

    # Signal 2: Cheap Student-vs-Hold Q-Gap Screen (100% teacher-free & active on blind roots!)
    qgap_abs_thresh: float = 0.15
    qgap_rel_thresh: float = 0.08
    qgap_bootstrap_thresh: float = 0.20
    qgap_micro_horizon: int = 16
    gamma: float = 0.985
    enable_qgap_screen: bool = True

    # Signal 3: High-Urgency Event Onset (100% public ObsV2Step, controlled non-DV mask)
    urg_dy_scale: float = 0.35
    urg_viol_scale: float = 0.10
    urg_derr_scale: float = 0.30
    urg_auth_flip_score: float = 1.2
    urg_slip_scale: float = 0.30
    urg_near_rail_thresh: float = 0.85
    urg_act_rail_thresh: float = 0.05
    urg_thresh: float = 1.0

    # Continuous priority weights: S_root = 1.0*(D_act/0.12) + 0.75*min(3.0, D_Q/0.08) + 0.75*U
    score_w_disagree: float = 1.0
    score_w_qgap: float = 0.75
    score_qgap_cap: float = 3.0
    score_w_urg: float = 0.75

    # Budget Partition, Cooldown, Batched Launch & Fallback Drain
    random_fork_floor_frac: float = 0.20
    refractory_ticks: int = 16
    batch_trigger_frac: float = 0.25
    urgent_score_trigger: float = 2.0
    fallback_start_frac: float = 0.85

    # Hflash simulator screening options
    guard_mode: str = "adaptive_fast"
    cost_field: str = "loss"

    def __post_init__(self) -> None:
        if int(self.refresh) < 1:
            raise ValueError(f"refresh must be >= 1, got {self.refresh!r}")
        if float(self.disagree_l2_thresh) <= 0.0:
            raise ValueError(f"disagree_l2_thresh must be > 0, got {self.disagree_l2_thresh!r}")
        if float(self.disagree_inf_thresh) <= 0.0:
            raise ValueError(f"disagree_inf_thresh must be > 0, got {self.disagree_inf_thresh!r}")
        if float(self.qgap_abs_thresh) <= 0.0:
            raise ValueError(f"qgap_abs_thresh must be > 0, got {self.qgap_abs_thresh!r}")
        if float(self.qgap_rel_thresh) <= 0.0:
            raise ValueError(f"qgap_rel_thresh must be > 0, got {self.qgap_rel_thresh!r}")
        if int(self.qgap_micro_horizon) < 1:
            raise ValueError(f"qgap_micro_horizon must be >= 1, got {self.qgap_micro_horizon!r}")
        if not (0.0 < float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma!r}")
        if not (0.0 <= float(self.random_fork_floor_frac) <= 1.0):
            raise ValueError(
                f"random_fork_floor_frac must be in [0, 1], got {self.random_fork_floor_frac!r}"
            )
        if int(self.refractory_ticks) < 0:
            raise ValueError(f"refractory_ticks must be >= 0, got {self.refractory_ticks!r}")
        if not (0.0 < float(self.batch_trigger_frac) <= 1.0):
            raise ValueError(f"batch_trigger_frac must be in (0, 1], got {self.batch_trigger_frac!r}")
        if not (0.0 < float(self.fallback_start_frac) <= 1.0):
            raise ValueError(f"fallback_start_frac must be in (0, 1], got {self.fallback_start_frac!r}")
        if self.cost_field not in ("loss", "cost"):
            raise ValueError(f"Unsupported cost_field={self.cost_field!r}; expected 'loss' or 'cost'")


@dataclass
class DisagreementScoreResult:
    """Per-unit causal trigger signals and continuous root priority `S_root` at one tick."""

    d_act: torch.Tensor            # (B,) float32 (strictly 0 on ~teacher_active_u or blind_ent_gate)
    d_inf: torch.Tensor            # (B,) float32 (strictly 0 on ~teacher_active_u or blind_ent_gate)
    i_disagree: torch.Tensor       # (B,) bool
    q_stu: torch.Tensor            # (B,) float32
    q_hold: torch.Tensor           # (B,) float32
    surv_stu: torch.Tensor         # (B,) bool
    surv_hold: torch.Tensor        # (B,) bool
    d_q: torch.Tensor              # (B,) float32 (normalized relative Q-gap; threshold = qgap_rel_thresh)
    i_qgap: torch.Tensor           # (B,) bool
    urgency: torch.Tensor          # (B,) float32 (`U`)
    i_urg: torch.Tensor            # (B,) bool
    triggered: torch.Tensor        # (B,) bool (`i_disagree | i_qgap | i_urg`)
    s_root: torch.Tensor           # (B,) float32 (`1.0*(D_act/0.12) + 0.75*min(3.0, D_Q/0.08) + 0.75*U`)
    qgap_mode: str                 # "twohot_1step" | "micro_h16" | "disabled"


@dataclass
class SegmentRootBudget:
    """Pre-planned segment budget partition, random full-length anchors, and scan grid."""

    episode_steps: int
    n_forks_ep: int
    n_rand: int
    n_dis: int
    random_ticks: list[int]
    scan_grid_ticks: list[int]
    fallback_start_ti: int


@dataclass
class RootTriggerDecision:
    """Batched root decision for one rollout tick `ti`."""

    should_fork: bool
    unit_indices: list[int]
    root_sources: list[str]
    disagree_scores: list[float]
    force_full_eval: bool
    score_result: Optional[DisagreementScoreResult] = None


# ==============================================================================
# Core Scorer & Scheduler (`DisagreementRootScorer`)
# ==============================================================================
class DisagreementRootScorer:
    """Strictly causal disagreement-focused root scorer, cooldown tracker & random-floor scheduler."""

    def __init__(self, cfg: Optional[DisagreementRootConfig] = None) -> None:
        self.cfg: DisagreementRootConfig = DisagreementRootConfig() if cfg is None else cfg
        self._budget: Optional[SegmentRootBudget] = None
        self._random_tick_set: set[int] = set()
        self._grid_tick_set: set[int] = set()
        self._batch_size: int = 0
        self._device: torch.device = torch.device("cpu")
        self.last_fork_tick: Optional[torch.Tensor] = None    # (B,) int64
        self.used_dis: Optional[torch.Tensor] = None          # (B,) int64
        self.used_rand: Optional[torch.Tensor] = None         # (B,) int64
        self.prev_err_abs: Optional[torch.Tensor] = None      # (B, C) float32
        self.prev_auth_mask: Optional[torch.Tensor] = None    # (B, M) bool
        self._auth_flip_latch: Optional[torch.Tensor] = None  # (B,) bool

    # ------------------------------------------------------------------
    # Budget Partition & Refresh-Aligned Scan Grid Planning
    # ------------------------------------------------------------------
    def compute_random_floor_count(self, n_forks_ep: int, *, seed: int) -> int:
        """Partition `n_forks_ep` into `n_rand` random full-length forks via stochastic rounding.

        Guarantees `n_rand = max(1, floor_sr(random_fork_floor_frac * n_forks_ep))` whenever
        `random_fork_floor_frac > 0` and `n_forks_ep >= 1`, delivering exact expected fraction
        `random_fork_floor_frac` (e.g. `0.20` for `n_forks_ep = 6` -> `1` with prob `0.8`, `2`
        with prob `0.2`, mean `1.2 / 6 = 0.200`) across episodes.
        """
        nf = max(1, int(n_forks_ep))
        frac = float(self.cfg.random_fork_floor_frac)
        if frac <= 0.0:
            return 0
        if frac >= 1.0:
            return nf
        raw = frac * float(nf)
        lo = int(math.floor(raw))
        rem = raw - float(lo)
        u = _hash_float(int(seed), nf, "disagree_rand_floor_sr_v1")
        n_sr = lo + (1 if u < rem else 0)
        return max(1, min(nf, n_sr))

    def build_scan_grid_ticks(
        self,
        *,
        episode_steps: int,
        k_offset: int = 0,
        seed: int = 0,
        parity_jitter: bool = False,
    ) -> list[int]:
        """Build refresh-aligned scan grid ticks `ti in [0, episode_steps)`.

        Base ticks satisfy `(k_offset + ti) % refresh == 0`. On wired batches (`parity_jitter=True`),
        each base grid tick receives deterministic `{0, +1}` parity jitter (staying `< episode_steps`)
        so both even (open) and odd (closed-gate) wiring ticks are inspected without fragmenting the
        18-slot CPU state ring.
        """
        steps = max(1, int(episode_steps))
        rf = max(1, int(self.cfg.refresh))
        k_off = int(k_offset)
        first_ti = (-k_off) % rf
        ticks: list[int] = []
        used: set[int] = set()
        for base_ti in range(first_ti, steps, rf):
            t_pick = base_ti
            if parity_jitter and (base_ti + 1) < steps:
                if (_hash_key(int(seed), k_off, base_ti, "scan_grid_parity_v1") & 1) == 1:
                    t_pick = base_ti + 1
            if t_pick not in used:
                used.add(t_pick)
                ticks.append(t_pick)
        if not ticks:
            ticks.append(0)
        ticks.sort()
        return ticks

    def plan_segment_budget(
        self,
        *,
        episode_steps: int,
        n_forks_ep: int,
        seed: int,
        horizon_ticks: int = 48,
        k_offset: int = 0,
        parity_jitter: bool = False,
        anchor_fn: Optional[Any] = None,
    ) -> SegmentRootBudget:
        """Plan `(n_rand, n_dis)`, uniform random full-length ticks, scan grid, and fallback onset."""
        steps = max(1, int(episode_steps))
        nf = max(1, min(int(n_forks_ep), steps))
        rf = max(1, int(self.cfg.refresh))
        n_rand = self.compute_random_floor_count(nf, seed=int(seed))
        n_dis = max(0, nf - n_rand)

        if anchor_fn is None:
            from aio.m5_search.engine import select_fork_anchor_ticks as _select_anchors

            anchor_fn = _select_anchors

        rand_ticks: list[int] = []
        if n_rand > 0:
            rand_seed = int(_hash_key(int(seed), int(k_offset), "rand_floor_anchors_v1") & 0x7FFFFFFF)
            raw_rand = list(
                anchor_fn(
                    steps,
                    n_rand,
                    seed=rand_seed,
                    horizon_ticks=int(horizon_ticks),
                    align=rf,
                    parity_jitter=bool(parity_jitter),
                )
            )
            # Align k==1 uniform draw onto refresh cadence (+ wired parity jitter) so replay prefix
            # groups never fragment across arbitrary mod-8 phases while staying uniform over [0, steps).
            if n_rand == 1 and rf > 1 and steps > rf:
                r0 = int(raw_rand[0])
                max_al = ((steps - 1) // rf) * rf
                snapped = min(max_al, max(0, int(round(float(r0) / float(rf))) * rf))
                if parity_jitter and (snapped + 1) < steps:
                    if (_hash_key(rand_seed, snapped, "rand1_parity_v1") & 1) == 1:
                        snapped += 1
                rand_ticks = [snapped]
            else:
                rand_ticks = sorted({max(0, min(steps - 1, int(t))) for t in raw_rand})

        scan_grid = self.build_scan_grid_ticks(
            episode_steps=steps,
            k_offset=k_offset,
            seed=int(seed),
            parity_jitter=bool(parity_jitter),
        )

        # Fallback drain begins at `t >= 0.85 * ep_steps` (shifted earlier only for tiny test episodes
        # where fewer than `n_dis` non-random ticks exist in the final 15%).
        raw_fb = int(math.floor(float(self.cfg.fallback_start_frac) * float(steps)))
        non_rand_tail = sum(1 for t in range(raw_fb, steps) if t not in set(rand_ticks))
        if n_dis > 0 and non_rand_tail < n_dis:
            # Walk backward just enough so at least `n_dis` non-random ticks remain.
            fb_ti = raw_fb
            rem_cnt = non_rand_tail
            rset = set(rand_ticks)
            while fb_ti > 0 and rem_cnt < n_dis:
                fb_ti -= 1
                if fb_ti not in rset:
                    rem_cnt += 1
            fallback_start_ti = fb_ti
        else:
            fallback_start_ti = max(0, min(steps - 1, raw_fb))

        return SegmentRootBudget(
            episode_steps=steps,
            n_forks_ep=nf,
            n_rand=len(rand_ticks),
            n_dis=max(0, nf - len(rand_ticks)),
            random_ticks=rand_ticks,
            scan_grid_ticks=scan_grid,
            fallback_start_ti=fallback_start_ti,
        )

    def reset_segment(
        self,
        batch_size: int,
        *,
        budget: SegmentRootBudget,
        device: Union[str, torch.device] = "cpu",
        carry_last_fork_tick: Optional[torch.Tensor] = None,
        carry_prev_err_abs: Optional[torch.Tensor] = None,
        carry_prev_auth_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Initialize per-unit quotas and state for one rollout segment."""
        dev = torch.device(device)
        b = max(1, int(batch_size))
        self._budget = budget
        self._random_tick_set = set(budget.random_ticks)
        self._grid_tick_set = set(budget.scan_grid_ticks)
        self._batch_size = b
        self._device = dev

        if carry_last_fork_tick is not None and int(carry_last_fork_tick.numel()) == b:
            self.last_fork_tick = carry_last_fork_tick.detach().to(device=dev, dtype=torch.long).reshape(b).clone()
        else:
            self.last_fork_tick = torch.full((b,), -10**9, device=dev, dtype=torch.long)

        self.used_dis = torch.zeros((b,), device=dev, dtype=torch.long)
        self.used_rand = torch.zeros((b,), device=dev, dtype=torch.long)
        self.prev_err_abs = (
            carry_prev_err_abs.detach().to(device=dev, dtype=torch.float32).clone()
            if carry_prev_err_abs is not None
            else None
        )
        self.prev_auth_mask = (
            carry_prev_auth_mask.detach().to(device=dev, dtype=torch.bool).clone()
            if carry_prev_auth_mask is not None
            else None
        )
        self._auth_flip_latch = torch.zeros((b,), device=dev, dtype=torch.bool)

    @staticmethod
    def _extract_structural_auth(
        obs_v2: ObsV2Step,
        obs_raw: Optional[Mapping[str, Any]],
        device: torch.device,
    ) -> torch.Tensor:
        """Extract public structural write-authority mask `(B, M)` bool.

        Prefers `obs_raw["mv_write_auth"]` when present (so periodic `period_ticks=2` wiring gates
        do not generate spurious every-tick `auth_flip` triggers while genuine `auth_schedule`
        handoffs still fire!), falling back cleanly to `obs_v2.mv_auth`.
        """
        mv_m = obs_v2.mv_mask.to(device=device, dtype=torch.float32) > 0.5
        if obs_raw is not None and obs_raw.get("mv_write_auth") is not None:
            wa = obs_raw["mv_write_auth"]
            if isinstance(wa, torch.Tensor):
                wa_b = wa.detach().to(device=device, dtype=torch.float32) > 0.5
                if wa_b.ndim == 1:
                    wa_b = wa_b.unsqueeze(0)
                if wa_b.shape == mv_m.shape:
                    return wa_b & mv_m
        return (obs_v2.mv_auth.to(device=device, dtype=torch.float32) > 0.5) & mv_m

    def observe_tick(
        self,
        obs_v2: ObsV2Step,
        *,
        obs_raw: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Advance strictly causal public tick trackers (`prev_err_abs`, `prev_auth_mask`, `auth_flip_latch`).

        Call AFTER `decide_at_tick(...)` on each rollout tick so `(|err_t| - |err_{t-1}|)_+` compares
        current tick `t` against tick `t - 1`.
        """
        dev = obs_v2.err_eff.device
        cur_err_abs = obs_v2.err_eff.detach().to(device=dev, dtype=torch.float32).abs()
        cur_auth = self._extract_structural_auth(obs_v2, obs_raw, dev)
        mv_m = obs_v2.mv_mask.detach().to(device=dev, dtype=torch.float32) > 0.5
        b = int(cur_err_abs.shape[0])

        if self._auth_flip_latch is None or int(self._auth_flip_latch.shape[0]) != b:
            self._auth_flip_latch = torch.zeros((b,), device=dev, dtype=torch.bool)
        elif self._auth_flip_latch.device != dev:
            self._auth_flip_latch = self._auth_flip_latch.to(device=dev)

        if self.prev_auth_mask is not None and self.prev_auth_mask.shape == cur_auth.shape:
            prev_a = self.prev_auth_mask.to(device=dev, dtype=torch.bool)
            flipped_now = ((cur_auth != prev_a) & mv_m).any(dim=-1)
            self._auth_flip_latch = self._auth_flip_latch | flipped_now

        self.prev_err_abs = cur_err_abs.clone()
        self.prev_auth_mask = cur_auth.clone()

    # ------------------------------------------------------------------
    # Signal 1: Teacher-Student Disagreement (Strict Art. 3 Blind Gate!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_teacher_disagreement(
        self,
        *,
        a_stu: torch.Tensor,
        a_tea: Optional[torch.Tensor],
        auth_mask: torch.Tensor,
        teacher_active_u: Optional[torch.Tensor] = None,
        blind_ent_gate: Optional[torch.Tensor] = None,
        unpaired_obs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(D_act, D_inf, I_disagree)` strictly gated to `teacher_active_u & ~blind_ent_gate`.

        NEVER leaks privileged Hflash teachers onto blind/unidentified units (`blind_ent_gate` or
        `unpaired_obs=True`): forces `D_act == 0.0`, `D_inf == 0.0`, and `I_disagree == False`.
        """
        dev = a_stu.device
        b, m = int(a_stu.shape[0]), int(a_stu.shape[1])
        zeros_b = torch.zeros((b,), device=dev, dtype=torch.float32)
        false_b = torch.zeros((b,), device=dev, dtype=torch.bool)
        if a_tea is None or m == 0:
            return zeros_b, zeros_b, false_b

        auth_b = (
            (auth_mask.to(device=dev) > 0.5)
            if auth_mask.is_floating_point()
            else auth_mask.to(device=dev, dtype=torch.bool)
        )
        auth_f = auth_b.to(dtype=torch.float32)
        has_auth_u = auth_b.any(dim=-1)
        denom_u = auth_f.sum(dim=-1).clamp_min(1.0)

        gate_u = (
            torch.ones((b,), device=dev, dtype=torch.bool)
            if teacher_active_u is None
            else teacher_active_u.detach().to(device=dev, dtype=torch.bool).reshape(b)
        )
        if unpaired_obs:
            gate_u = torch.zeros((b,), device=dev, dtype=torch.bool)
        elif blind_ent_gate is not None:
            gate_u = gate_u & (~blind_ent_gate.detach().to(device=dev, dtype=torch.bool).reshape(b))
        gate_u = gate_u & has_auth_u

        diff = (
            a_stu.detach().to(device=dev, dtype=torch.float32)
            - a_tea.detach().to(device=dev, dtype=torch.float32)
        ).nan_to_num(0.0, 0.0, 0.0)
        sq_mean = (auth_f * diff.pow(2)).sum(dim=-1) / denom_u
        d_act_raw = torch.sqrt(sq_mean.clamp_min(0.0))
        d_inf_raw = torch.where(auth_b, diff.abs(), torch.zeros_like(diff)).amax(dim=-1)

        d_act = torch.where(gate_u, d_act_raw, zeros_b)
        d_inf = torch.where(gate_u, d_inf_raw, zeros_b)
        i_disagree = gate_u & (
            (d_act >= float(self.cfg.disagree_l2_thresh))
            | (d_inf >= float(self.cfg.disagree_inf_thresh))
        )
        return d_act, d_inf, i_disagree

    # ------------------------------------------------------------------
    # Signal 3: High-Urgency Event Onset (100% Public ObsV2Step!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_urgency(
        self,
        *,
        obs_v2: ObsV2Step,
        a_stu: torch.Tensor,
        obs_raw: Optional[Mapping[str, Any]] = None,
        prev_err_abs: Optional[torch.Tensor] = None,
        prev_auth_mask: Optional[torch.Tensor] = None,
        auth_flip_latch: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute public causal urgency `(U, I_urg)` strictly on controlled non-DV CVs & active MVs."""
        cfg = self.cfg
        dev = obs_v2.err_eff.device
        b = int(obs_v2.err_eff.shape[0])
        c = int(obs_v2.err_eff.shape[1])
        m = int(obs_v2.mv_mask.shape[1])
        zeros_b = torch.zeros((b,), device=dev, dtype=torch.float32)

        cv_ctrl = (
            (obs_v2.cv_mask.to(device=dev, dtype=torch.float32) > 0.5)
            & (obs_v2.is_dv.to(device=dev, dtype=torch.float32) <= 0.5)
        )
        mv_m = obs_v2.mv_mask.to(device=dev, dtype=torch.float32) > 0.5
        zeros_c = torch.zeros((b, c), device=dev, dtype=torch.float32)
        zeros_m = torch.zeros((b, m), device=dev, dtype=torch.float32)

        # 1. max |dy_innov| / 0.35
        if c > 0:
            dy_abs = obs_v2.dy_innov.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).abs()
            u_dy = torch.where(cv_ctrl, dy_abs, zeros_c).amax(dim=-1) / float(cfg.urg_dy_scale)
        else:
            u_dy = zeros_b

        # 2. max(viol_lo, viol_hi) / 0.10
        if c > 0:
            v_lo = obs_v2.viol_lo.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp_min(0.0)
            v_hi = obs_v2.viol_hi.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp_min(0.0)
            u_viol = torch.where(cv_ctrl, torch.maximum(v_lo, v_hi), zeros_c).amax(dim=-1) / float(cfg.urg_viol_scale)
        else:
            u_viol = zeros_b

        # 3. max(|err_t| - |err_{t-1}|)_+ / 0.30
        if prev_err_abs is not None and c > 0 and prev_err_abs.shape == obs_v2.err_eff.shape:
            err_now = obs_v2.err_eff.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).abs()
            err_prv = prev_err_abs.to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).abs()
            derr_pos = (err_now - err_prv).clamp_min(0.0)
            u_derr = torch.where(cv_ctrl, derr_pos, zeros_c).amax(dim=-1) / float(cfg.urg_derr_scale)
        else:
            u_derr = zeros_b

        # 4. 1.2 * I[auth_flip]
        cur_auth = self._extract_structural_auth(obs_v2, obs_raw, dev)
        flipped_u = torch.zeros((b,), device=dev, dtype=torch.bool)
        if prev_auth_mask is not None and m > 0 and prev_auth_mask.shape == cur_auth.shape:
            prv_a = (
                (prev_auth_mask.to(device=dev) > 0.5)
                if prev_auth_mask.is_floating_point()
                else prev_auth_mask.to(device=dev, dtype=torch.bool)
            )
            flipped_u = flipped_u | ((cur_auth != prv_a) & mv_m).any(dim=-1)
        if auth_flip_latch is not None and int(auth_flip_latch.numel()) == b:
            flipped_u = flipped_u | auth_flip_latch.to(device=dev, dtype=torch.bool).reshape(b)
        u_auth = float(cfg.urg_auth_flip_score) * flipped_u.to(dtype=torch.float32)

        # 5. max(|slip_ema|) / 0.30
        if m > 0:
            slip_abs = (
                obs_v2.mv_feat.to(device=dev, dtype=torch.float32)[..., MV_IDX["act_slip"]]
                .nan_to_num(0.0, 0.0, 0.0)
                .abs()
            )
            u_slip = torch.where(mv_m, slip_abs, zeros_m).amax(dim=-1) / float(cfg.urg_slip_scale)
        else:
            u_slip = zeros_b

        # 6. I[near_rail >= 0.85 & ||a_stu||_inf > 0.05]
        if m > 0:
            near_rail_vals = (
                obs_v2.mv_feat.to(device=dev, dtype=torch.float32)[..., MV_IDX["mv_near_rail"]]
                .nan_to_num(0.0, 0.0, 0.0)
            )
            near_rail_max = torch.where(mv_m, near_rail_vals, zeros_m).amax(dim=-1)
            a_stu_inf = torch.where(
                mv_m,
                a_stu.detach().to(device=dev, dtype=torch.float32).nan_to_num(0.0, 0.0, 0.0).abs(),
                zeros_m,
            ).amax(dim=-1)
            u_rail = (
                (near_rail_max >= float(cfg.urg_near_rail_thresh))
                & (a_stu_inf > float(cfg.urg_act_rail_thresh))
            ).to(dtype=torch.float32)
        else:
            u_rail = zeros_b

        u_val = torch.maximum(
            torch.maximum(torch.maximum(u_dy, u_viol), torch.maximum(u_derr, u_auth)),
            torch.maximum(u_slip, u_rail),
        )
        i_urg = u_val >= float(cfg.urg_thresh)
        return u_val, i_urg

    # ------------------------------------------------------------------
    # Signal 2: Cheap Causal Student-vs-Hold Q-Gap Screen (Teacher-Free!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_qgap_screen(
        self,
        *,
        policy: M5Policy,
        value_head: Optional[Any],
        batch: ProcessBatch,
        sim_state: SimState,
        obs_raw: Mapping[str, Any],
        obs_state_after_0: ObsV2State,
        m5_state_after_0: M5State,
        a_stu: torch.Tensor,
        auth_mask: torch.Tensor,
        prior: torch.Tensor,
        dt: torch.Tensor,
        fork_tick: int,
        unpaired_obs: bool = False,
        bootstrap_weight: float = 0.0,
        calm: bool = False,
        use_bf16: bool = False,
        search_seed: int = 0,
        lazy_hist_ring: bool = False,
        use_fp64_clip: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """Run strictly causal 100% teacher-free Student-vs-Hold Q-gap screen on cloned `frozen_b`.

        - When `value_head is not None` and `bootstrap_weight >= cfg.qgap_bootstrap_thresh` (0.20):
          1-step lookahead (`Q_stu = c_0(a_stu) + gamma * V(s_1^stu)` vs
          `Q_hold = c_0(0) + gamma * V(s_1^hold)` — 2 Hflash ticks total, zero rollout loop!).
        - Otherwise: cheap `K=2` (`student`, `hold_1step`), `H_scr=16` micro-screen.

        Returns `(q_stu, q_hold, surv_stu, surv_hold, d_q, i_qgap, mode)`.
        """
        cfg = self.cfg
        dev = a_stu.device
        sim_dev = batch.device
        b, nmv = int(a_stu.shape[0]), int(a_stu.shape[1])
        k_sim = int(fork_tick)
        gamma = float(cfg.gamma)
        is_wired = batch.wiring_spec is not None
        ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
        ac_enabled = bool(use_bf16 and dev.type == "cuda")

        # Strictly causal frozen batch (zero future event leakage!) with CRN across (stu, hold)
        frozen_b2 = make_causal_eval_batch(
            batch,
            fork_tick=k_sim,
            search_seed=int(search_seed),
            repeat_k=2,
        )
        idx_2_sim = torch.arange(b, device=sim_dev, dtype=torch.long).repeat_interleave(2)
        idx_2_dev = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(2)
        st_2 = sim_state.select_units(idx_2_sim)

        # Clipped/authorized tick-0 actions: slot 0 = student (`a_stu`), slot 1 = hold (`0`)
        a_stu_f = a_stu.detach().to(device=dev, dtype=torch.float32)
        auth_b = (
            (auth_mask.to(device=dev) > 0.5)
            if auth_mask.is_floating_point()
            else auth_mask.to(device=dev, dtype=torch.bool)
        )
        _auth0_s, clip_stu = compute_public_write_auth_and_clip(
            obs_raw, a_stu_f, device=dev, unbatched=False, use_fp64=use_fp64_clip
        )
        _auth0_h, clip_hold = compute_public_write_auth_and_clip(
            obs_raw,
            torch.zeros((b, nmv), device=dev, dtype=torch.float32),
            device=dev,
            unbatched=False,
            use_fp64=use_fp64_clip,
        )
        exec_stu_0 = clip_stu if is_wired else (a_stu_f * auth_b.float())
        exec_hold_0 = clip_hold if is_wired else torch.zeros((b, nmv), device=dev, dtype=torch.float32)

        act_0_2 = torch.stack((exec_stu_0, exec_hold_0), dim=1).reshape(2 * b, nmv)
        prev_req_1_2 = torch.stack((clip_stu, clip_hold), dim=1).reshape(2 * b, nmv)

        pre_dead_2 = (st_2.fail | st_2.tripped).to(device=sim_dev, dtype=torch.bool)
        alive_0_2 = (~pre_dead_2).to(device=dev, dtype=torch.float32)
        act_0_send = (act_0_2 * alive_0_2[:, None]).to(device=sim_dev, dtype=frozen_b2.dtype)

        # Step tick 0 simultaneously for both branches (`student` & `hold`) -> 2 Hflash ticks per unit!
        st_next, out_0 = hflash_step(
            frozen_b2,
            st_2,
            act_0_send,
            k_sim,
            guard_mode=cfg.guard_mode,
            calm=calm,
            unpermute=True,
        )
        raw_cost_0 = out_0.cost if cfg.cost_field == "cost" else out_0.loss
        dead_0 = pre_dead_2 | out_0.fail | out_0.trip | (~torch.isfinite(raw_cost_0))
        c_0 = torch.where(
            dead_0,
            torch.full((2 * b,), float(L_FAIL), device=sim_dev, dtype=torch.float32),
            raw_cost_0.float().nan_to_num(0.0, 0.0, 0.0).clamp(0.0, float(L_FAIL)),
        ).to(device=dev, dtype=torch.float32)

        obs_st_2 = select_obs_v2_state(obs_state_after_0, idx_2_dev, device=dev)
        m5_st_2 = m5_state_after_0.detach().index_select(idx_2_dev, dim=0).clone()
        m5_st_2.cached_edge_proj = None
        prior_2 = prior.detach().to(device=dev, dtype=torch.float32).index_select(0, idx_2_dev)
        dt_2 = dt.detach().to(device=dev, dtype=torch.float32).index_select(0, idx_2_dev)

        use_twohot_1step = (
            value_head is not None
            and float(bootstrap_weight) >= float(cfg.qgap_bootstrap_thresh)
        )
        was_training = policy.training
        vh_was_training = (
            value_head.training
            if (value_head is not None and hasattr(value_head, "training"))
            else None
        )
        policy.eval()
        if value_head is not None and hasattr(value_head, "eval"):
            value_head.eval()
        try:
            if use_twohot_1step:
                # Calibrated TwoHot 1-step lookahead: Q = c_0 + gamma * V(s_1), ZERO rollout loop!
                obs_1 = hflash_observe(
                    frozen_b2, st_next, k_sim + 1, units="normalized", unpaired=unpaired_obs
                )
                obs_v2_1, _ = build_obs_v2_from_public_obs(
                    obs_1,
                    mv_req=prev_req_1_2 * (~dead_0).to(device=dev, dtype=torch.float32)[:, None],
                    state=obs_st_2,
                    units="normalized",
                    device=dev,
                )
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                    _mu_1, _ls_1, m5_after_1 = policy.step_act(
                        obs_v2_1, prior_2, dt_2, m5_st_2, lazy_hist_ring=lazy_hist_ring
                    )
                    v_logits_1 = value_head.forward_from_state(policy, m5_after_1, obs_v2_1)
                v_1 = value_head.predict_value(v_logits_1.float()).reshape(2 * b).clamp_min(0.0)
                dead_dev = dead_0.to(device=dev, dtype=torch.bool)
                q_2 = torch.where(
                    dead_dev,
                    torch.full((2 * b,), float(L_FAIL), device=dev, dtype=torch.float32),
                    c_0 + gamma * v_1,
                )
                surv_2 = ~dead_dev
                mode = "twohot_1step"
            else:
                # Cheap K=2 (`student`, `hold_1step`), H_scr=16 micro-screen (hand back to student at tau >= 1)
                h_scr = max(1, int(cfg.qgap_micro_horizon))
                cum_q = c_0.clone()
                stopped_2 = dead_0.clone()
                prev_req_cur = prev_req_1_2 * (~stopped_2).to(device=dev, dtype=torch.float32)[:, None]
                disc = gamma
                for tau in range(1, h_scr):
                    if bool(stopped_2.all().item()):
                        break
                    k_tau = k_sim + tau
                    obs_tau = hflash_observe(
                        frozen_b2, st_next, k_tau, units="normalized", unpaired=unpaired_obs
                    )
                    obs_v2_tau, obs_st_2 = build_obs_v2_from_public_obs(
                        obs_tau,
                        mv_req=prev_req_cur,
                        state=obs_st_2,
                        units="normalized",
                        device=dev,
                    )
                    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                        mu_tau, _ls_tau, m5_st_2 = policy.step_act(
                            obs_v2_tau, prior_2, dt_2, m5_st_2, lazy_hist_ring=lazy_hist_ring
                        )
                    mu_tau_f = torch.nan_to_num(mu_tau.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
                    auth_tau, clip_tau = compute_public_write_auth_and_clip(
                        obs_tau, mu_tau_f, device=dev, unbatched=False, use_fp64=use_fp64_clip
                    )
                    alive_pre = (~stopped_2).to(device=dev, dtype=torch.float32)
                    exec_tau = (clip_tau if is_wired else (mu_tau_f * auth_tau.float())) * alive_pre[:, None]
                    st_next, out_tau = hflash_step(
                        frozen_b2,
                        st_next,
                        exec_tau.to(device=sim_dev, dtype=frozen_b2.dtype),
                        k_tau,
                        guard_mode=cfg.guard_mode,
                        calm=calm,
                        unpermute=True,
                    )
                    raw_c_tau = out_tau.cost if cfg.cost_field == "cost" else out_tau.loss
                    newly_dead = (~stopped_2) & (out_tau.fail | out_tau.trip | (~torch.isfinite(raw_c_tau)))
                    stopped_next = stopped_2 | newly_dead
                    c_tau_surv = torch.where(
                        ~stopped_next,
                        raw_c_tau.float().nan_to_num(0.0, 0.0, 0.0).clamp(0.0, float(L_FAIL)),
                        torch.zeros((2 * b,), device=sim_dev, dtype=torch.float32),
                    )
                    c_tau_fail = torch.where(
                        newly_dead,
                        torch.full((2 * b,), float(L_FAIL), device=sim_dev, dtype=torch.float32),
                        torch.zeros((2 * b,), device=sim_dev, dtype=torch.float32),
                    )
                    cum_q = cum_q + disc * (c_tau_surv + c_tau_fail).to(device=dev, dtype=torch.float32)
                    prev_req_cur = clip_tau * (~stopped_next).to(device=dev, dtype=torch.float32)[:, None]
                    stopped_2 = stopped_next
                    disc *= gamma

                q_2 = cum_q
                surv_2 = (~stopped_2).to(device=dev, dtype=torch.bool)
                mode = "micro_h16"
        finally:
            policy.train(was_training)
            if value_head is not None and vh_was_training is not None and hasattr(value_head, "train"):
                value_head.train(vh_was_training)

        q_stu = q_2[0::2]
        q_hold = q_2[1::2]
        surv_stu = surv_2[0::2]
        surv_hold = surv_2[1::2]

        q_diff = (q_stu - q_hold).abs()
        q_scale = torch.maximum(q_stu.abs(), q_hold.abs())
        abs_th = float(cfg.qgap_abs_thresh)
        rel_th = float(cfg.qgap_rel_thresh)
        surv_mismatch = surv_stu != surv_hold
        i_qgap = (q_diff > torch.maximum(torch.full_like(q_scale, abs_th), rel_th * q_scale)) | surv_mismatch

        # Normalized Q-gap `D_Q` such that `D_Q > 0.08` <-> `|Q_stu - Q_hold| > max(0.15, 0.08*max(|Q_stu|,|Q_hold|))`
        denom_q = torch.maximum(q_scale, torch.full_like(q_scale, abs_th / max(rel_th, 1e-6)))
        d_q = q_diff / denom_q.clamp_min(1e-6)
        # Survival-critical divergence receives full capped priority (`D_Q / 0.08 >= score_qgap_cap`)
        d_q = torch.where(
            surv_mismatch,
            torch.maximum(d_q, torch.full_like(d_q, float(cfg.score_qgap_cap) * rel_th)),
            d_q,
        )
        return q_stu, q_hold, surv_stu, surv_hold, d_q, i_qgap, mode

    # ------------------------------------------------------------------
    # Combined Causal Root Scoring (`S_root`)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score_step(
        self,
        *,
        obs_v2: ObsV2Step,
        a_stu: torch.Tensor,
        auth_mask: torch.Tensor,
        obs_raw: Optional[Mapping[str, Any]] = None,
        a_tea: Optional[torch.Tensor] = None,
        teacher_active_u: Optional[torch.Tensor] = None,
        blind_ent_gate: Optional[torch.Tensor] = None,
        unpaired_obs: bool = False,
        prev_err_abs: Optional[torch.Tensor] = None,
        prev_auth_mask: Optional[torch.Tensor] = None,
        auth_flip_latch: Optional[torch.Tensor] = None,
        # Optional inputs for Signal 2 (Cheap Student-vs-Hold Q-gap Screen):
        policy: Optional[M5Policy] = None,
        value_head: Optional[Any] = None,
        batch: Optional[ProcessBatch] = None,
        sim_state: Optional[SimState] = None,
        obs_state_after_0: Optional[ObsV2State] = None,
        m5_state_after_0: Optional[M5State] = None,
        prior: Optional[torch.Tensor] = None,
        dt: Optional[torch.Tensor] = None,
        fork_tick: int = 0,
        bootstrap_weight: float = 0.0,
        calm: bool = False,
        use_bf16: bool = False,
        search_seed: int = 0,
        lazy_hist_ring: bool = False,
        use_fp64_clip: bool = True,
        run_qgap_screen: Optional[bool] = None,
    ) -> DisagreementScoreResult:
        """Evaluate all three strictly causal triggers and compute continuous priority `S_root`."""
        cfg = self.cfg
        dev = a_stu.device
        b = int(a_stu.shape[0])

        # 1. Teacher-Student Disagreement (strictly masked to 0 on blind_ent_gate!)
        d_act, d_inf, i_disagree = self.compute_teacher_disagreement(
            a_stu=a_stu,
            a_tea=a_tea,
            auth_mask=auth_mask,
            teacher_active_u=teacher_active_u,
            blind_ent_gate=blind_ent_gate,
            unpaired_obs=unpaired_obs,
        )

        # 2. Cheap Student-vs-Hold Q-Gap Screen (100% teacher-free & active on blind roots!)
        want_qgap = bool(cfg.enable_qgap_screen if run_qgap_screen is None else run_qgap_screen)
        can_qgap = (
            want_qgap
            and policy is not None
            and batch is not None
            and sim_state is not None
            and obs_raw is not None
            and obs_state_after_0 is not None
            and m5_state_after_0 is not None
            and prior is not None
            and dt is not None
        )
        if can_qgap:
            q_stu, q_hold, surv_stu, surv_hold, d_q, i_qgap, qgap_mode = self.compute_qgap_screen(
                policy=policy,
                value_head=value_head,
                batch=batch,
                sim_state=sim_state,
                obs_raw=obs_raw,
                obs_state_after_0=obs_state_after_0,
                m5_state_after_0=m5_state_after_0,
                a_stu=a_stu,
                auth_mask=auth_mask,
                prior=prior,
                dt=dt,
                fork_tick=fork_tick,
                unpaired_obs=unpaired_obs,
                bootstrap_weight=bootstrap_weight,
                calm=calm,
                use_bf16=use_bf16,
                search_seed=search_seed,
                lazy_hist_ring=lazy_hist_ring,
                use_fp64_clip=use_fp64_clip,
            )
        else:
            q_stu = torch.zeros((b,), device=dev, dtype=torch.float32)
            q_hold = torch.zeros((b,), device=dev, dtype=torch.float32)
            surv_stu = torch.ones((b,), device=dev, dtype=torch.bool)
            surv_hold = torch.ones((b,), device=dev, dtype=torch.bool)
            d_q = torch.zeros((b,), device=dev, dtype=torch.float32)
            i_qgap = torch.zeros((b,), device=dev, dtype=torch.bool)
            qgap_mode = "disabled"

        # 3. High-Urgency Event Onset (100% public ObsV2Step)
        eff_prev_err = self.prev_err_abs if prev_err_abs is None else prev_err_abs
        eff_prev_auth = self.prev_auth_mask if prev_auth_mask is None else prev_auth_mask
        eff_latch = self._auth_flip_latch if auth_flip_latch is None else auth_flip_latch
        u_val, i_urg = self.compute_urgency(
            obs_v2=obs_v2,
            a_stu=a_stu,
            obs_raw=obs_raw,
            prev_err_abs=eff_prev_err,
            prev_auth_mask=eff_prev_auth,
            auth_flip_latch=eff_latch,
        )

        # Continuous priority: S_root = 1.0*(D_act/0.12) + 0.75*min(3.0, D_Q/0.08) + 0.75*U
        term_dis = float(cfg.score_w_disagree) * (d_act / float(cfg.disagree_l2_thresh))
        term_q = float(cfg.score_w_qgap) * (d_q / float(cfg.qgap_rel_thresh)).clamp(
            0.0, float(cfg.score_qgap_cap)
        )
        term_u = float(cfg.score_w_urg) * u_val
        s_root = (term_dis + term_q + term_u).nan_to_num(0.0, 0.0, 0.0)
        triggered = i_disagree | i_qgap | i_urg

        return DisagreementScoreResult(
            d_act=d_act,
            d_inf=d_inf,
            i_disagree=i_disagree,
            q_stu=q_stu,
            q_hold=q_hold,
            surv_stu=surv_stu,
            surv_hold=surv_hold,
            d_q=d_q,
            i_qgap=i_qgap,
            urgency=u_val,
            i_urg=i_urg,
            triggered=triggered,
            s_root=s_root,
            qgap_mode=qgap_mode,
        )

    # ------------------------------------------------------------------
    # Per-Tick Batched Triggering, Cooldown, Random Floor & Fallback Drain
    # ------------------------------------------------------------------
    def is_candidate_tick(self, ti: int) -> bool:
        """Fast O(1) pre-check indicating whether tick `ti` can launch any fork."""
        if self._budget is None:
            return False
        t_i = int(ti)
        if t_i in self._random_tick_set or t_i in self._grid_tick_set:
            return True
        if t_i >= self._budget.fallback_start_ti:
            return True
        return False

    @torch.no_grad()
    def decide_at_tick(
        self,
        *,
        ti: int,
        k_sim: int,
        alive_mask: torch.Tensor,
        obs_v2: ObsV2Step,
        a_stu: torch.Tensor,
        auth_mask: torch.Tensor,
        obs_raw: Optional[Mapping[str, Any]] = None,
        a_tea: Optional[torch.Tensor] = None,
        teacher_active_u: Optional[torch.Tensor] = None,
        blind_ent_gate: Optional[torch.Tensor] = None,
        unpaired_obs: bool = False,
        policy: Optional[M5Policy] = None,
        value_head: Optional[Any] = None,
        batch: Optional[ProcessBatch] = None,
        sim_state: Optional[SimState] = None,
        obs_state_after_0: Optional[ObsV2State] = None,
        m5_state_after_0: Optional[M5State] = None,
        prior: Optional[torch.Tensor] = None,
        dt: Optional[torch.Tensor] = None,
        bootstrap_weight: float = 0.0,
        calm: bool = False,
        use_bf16: bool = False,
        search_seed: int = 0,
        lazy_hist_ring: bool = False,
        use_fp64_clip: bool = True,
        score_override: Optional[DisagreementScoreResult] = None,
    ) -> RootTriggerDecision:
        """Decide which units (if any) launch ONE vectorized `search_at_fork` at segment tick `ti`."""
        if self._budget is None or self.last_fork_tick is None or self.used_dis is None or self.used_rand is None:
            raise RuntimeError("DisagreementRootScorer.reset_segment must be called before decide_at_tick")

        budget = self._budget
        cfg = self.cfg
        dev = self._device
        t_i = int(ti)
        k_i = int(k_sim)

        alive_u = alive_mask.detach().to(device=dev, dtype=torch.bool).reshape(self._batch_size)
        b_alive = int(alive_u.sum().item())
        if b_alive <= 0:
            return RootTriggerDecision(
                should_fork=False,
                unit_indices=[],
                root_sources=[],
                disagree_scores=[],
                force_full_eval=False,
                score_result=None,
            )

        # 1. Random Full-Length Floor tick: ALWAYS runs on all alive units at full K & full H_roll!
        if t_i in self._random_tick_set:
            if self._auth_flip_latch is not None:
                self._auth_flip_latch.zero_()
            alive_idx = torch.nonzero(alive_u, as_tuple=False).squeeze(-1).detach().cpu().tolist()
            self.last_fork_tick[alive_u] = k_i
            self.used_rand[alive_u] += 1
            return RootTriggerDecision(
                should_fork=True,
                unit_indices=[int(u) for u in alive_idx],
                root_sources=[ROOT_SOURCE_RANDOM_FLOOR] * len(alive_idx),
                disagree_scores=[0.0] * len(alive_idx),
                force_full_eval=True,
                score_result=None,
            )

        rem_dis_u = (int(budget.n_dis) - self.used_dis).clamp_min(0)
        alive_with_quota = alive_u & (rem_dis_u > 0)
        if not bool(alive_with_quota.any().item()):
            if t_i in self._grid_tick_set and self._auth_flip_latch is not None:
                self._auth_flip_latch.zero_()
            return RootTriggerDecision(
                should_fork=False,
                unit_indices=[],
                root_sources=[],
                disagree_scores=[],
                force_full_eval=False,
                score_result=None,
            )

        is_grid = t_i in self._grid_tick_set
        in_fallback = t_i >= int(budget.fallback_start_ti)
        if (not is_grid) and (not in_fallback):
            return RootTriggerDecision(
                should_fork=False,
                unit_indices=[],
                root_sources=[],
                disagree_scores=[],
                force_full_eval=False,
                score_result=None,
            )

        cooldown_ok = (k_i - self.last_fork_tick) >= int(cfg.refractory_ticks)

        # 2. Evaluate causal trigger signals on refresh-aligned scan grid ticks when at least one
        #    alive unit has quota & passed refractory cooldown (or explicit score_override provided).
        score_res: Optional[DisagreementScoreResult] = None
        dis_launch_mask = torch.zeros((self._batch_size,), device=dev, dtype=torch.bool)
        if is_grid:
            can_dis_u = alive_with_quota & cooldown_ok
            if score_override is not None:
                score_res = score_override
            elif bool(can_dis_u.any().item()):
                score_res = self.score_step(
                    obs_v2=obs_v2,
                    a_stu=a_stu,
                    auth_mask=auth_mask,
                    obs_raw=obs_raw,
                    a_tea=a_tea,
                    teacher_active_u=teacher_active_u,
                    blind_ent_gate=blind_ent_gate,
                    unpaired_obs=unpaired_obs,
                    policy=policy,
                    value_head=value_head,
                    batch=batch,
                    sim_state=sim_state,
                    obs_state_after_0=obs_state_after_0,
                    m5_state_after_0=m5_state_after_0,
                    prior=prior,
                    dt=dt,
                    fork_tick=k_i,
                    bootstrap_weight=bootstrap_weight,
                    calm=calm,
                    use_bf16=use_bf16,
                    search_seed=search_seed,
                    lazy_hist_ring=lazy_hist_ring,
                    use_fp64_clip=use_fp64_clip,
                )
            if self._auth_flip_latch is not None:
                self._auth_flip_latch.zero_()

            if score_res is not None:
                elig_u = can_dis_u & score_res.triggered.to(device=dev, dtype=torch.bool)
                n_elig = int(elig_u.sum().item())
                if n_elig > 0:
                    min_batch = max(1, int(math.ceil(float(cfg.batch_trigger_frac) * float(b_alive))))
                    max_s = float(score_res.s_root[elig_u].amax().item())
                    if (n_elig >= min_batch) or (max_s >= float(cfg.urgent_score_trigger)):
                        dis_launch_mask = elig_u

        # 3. Fallback drain at `t >= 0.85 * ep_steps` for unused disagreement quota (constant throughput!)
        fb_launch_mask = torch.zeros((self._batch_size,), device=dev, dtype=torch.bool)
        if in_fallback:
            rem_after_dis = torch.where(dis_launch_mask, (rem_dis_u - 1).clamp_min(0), rem_dis_u)
            fb_cand_u = alive_u & (~dis_launch_mask) & (rem_after_dis > 0)
            if bool(fb_cand_u.any().item()):
                steps = int(budget.episode_steps)
                rset = self._random_tick_set
                gset = self._grid_tick_set
                non_rand_grid_left = sum(1 for t2 in range(t_i, steps) if (t2 in gset) and (t2 not in rset))
                non_rand_ticks_left = sum(1 for t2 in range(t_i, steps) if t2 not in rset)
                rf_half = max(1, int(cfg.refresh) // 2)
                non_rand_half_left = sum(
                    1
                    for t2 in range(t_i, steps)
                    if (((t2 in gset) or ((t2 % rf_half) == 0)) and (t2 not in rset))
                )
                is_half_grid = is_grid or ((t_i % rf_half) == 0)

                if is_grid:
                    # Prefer refresh-8 grid ticks; honor cooldown unless remaining grid ticks are tight.
                    fb_launch_mask = fb_cand_u & (cooldown_ok | (rem_after_dis >= non_rand_grid_left))
                elif is_half_grid:
                    # Use half-grid spacing when unused quota exceeds remaining refresh-8 grid ticks.
                    need_half = rem_after_dis > non_rand_grid_left
                    fb_launch_mask = fb_cand_u & need_half & (
                        (rem_after_dis >= non_rand_half_left) | cooldown_ok
                    )
                else:
                    # Final safety valve for tiny episodes so 100% of unused quota drains before ep end.
                    fb_launch_mask = fb_cand_u & (rem_after_dis >= non_rand_ticks_left)

        launch_mask = dis_launch_mask | fb_launch_mask
        if not bool(launch_mask.any().item()):
            return RootTriggerDecision(
                should_fork=False,
                unit_indices=[],
                root_sources=[],
                disagree_scores=[],
                force_full_eval=False,
                score_result=score_res,
            )

        launch_idx = torch.nonzero(launch_mask, as_tuple=False).squeeze(-1).detach().cpu().tolist()
        dis_list = dis_launch_mask.detach().cpu().tolist()
        s_list = (
            score_res.s_root.detach().to(device="cpu", dtype=torch.float32).tolist()
            if score_res is not None
            else [0.0] * self._batch_size
        )

        sources: list[str] = []
        scores_out: list[float] = []
        any_fallback = False
        for u in launch_idx:
            ui = int(u)
            if dis_list[ui]:
                sources.append(ROOT_SOURCE_DISAGREEMENT)
                scores_out.append(float(s_list[ui]))
            else:
                sources.append(ROOT_SOURCE_FALLBACK)
                scores_out.append(float(s_list[ui]))
                any_fallback = True

        self.last_fork_tick[launch_mask] = k_i
        self.used_dis[launch_mask] += 1

        return RootTriggerDecision(
            should_fork=True,
            unit_indices=[int(u) for u in launch_idx],
            root_sources=sources,
            disagree_scores=scores_out,
            force_full_eval=bool(any_fallback),
            score_result=score_res,
        )


__all__ = [
    "DisagreementRootConfig",
    "DisagreementRootScorer",
    "DisagreementScoreResult",
    "ROOT_SOURCE_DISAGREEMENT",
    "ROOT_SOURCE_FALLBACK",
    "ROOT_SOURCE_FIXED",
    "ROOT_SOURCE_RANDOM_FLOOR",
    "RootTriggerDecision",
    "SegmentRootBudget",
    "VALID_ROOT_SOURCES",
    "default_m5_ring_slots",
    "lookup_m5_state_ring",
    "push_m5_state_ring",
]
