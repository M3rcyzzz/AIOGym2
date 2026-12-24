"""Per-regime performance-gated teacher withdrawal tracker for M.5 V5 Stage 3a -> 3b.

Constitutional & statistical guarantees:
  1. **Zero Frozen-Exam / DEV-Suite Peeking**:
     - Driven STRICTLY by paired Common-Random-Number (CRN) autonomous fresh-train rollouts
       (`run_paired_fresh_train_probe`) comparing the deterministic autonomous student (`mu`,
       zero search/teacher) against the teacher under identical process noise, faults, and
       real `compute_public_write_auth_and_clip` readbacks.
  2. **Hierarchical Regime Bucketing**:
     - Primary 4-tuple key: `(domain, shape_bucket, bool(wired), bool(is_blind))` where
       `shape_bucket in {"12x5", "24x10", "48x20", "mech", "comp", "mother"}` and
       `is_blind = (prior_mode == "none")`.
     - Parent backoff 3-tuple key: `(domain, shape_bucket, bool(wired))` used ONLY when
       `n_probes[primary] < min_probes` (default `5`), guarded by primary safety/losing checks
       whenever primary has partial observations.
  3. **Bounded Lexicographic Safety-First Margin (`compute_paired_win_margin`)**:
     - `stu_safe & ~tea_safe -> +1.0`
     - `~stu_safe & tea_safe -> -1.0`
     - `~stu_safe & ~tea_safe -> 0.0`
     - both safe -> `clip((tea_loss - stu_loss) / max(tea_loss, stu_loss, 0.05), -1.0, +1.0)`
  4. **Smooth Hysteretic Withdrawal + Hard Safety Veto + Stage 3b Hard Lock**:
     - Holds `alpha = alpha_max` while `n_probes < min_probes`.
     - Cubic smoothstep over `margin_ema` on `[m_lo, m_hi] = [-0.05, +0.03]`.
     - Hard Safety Veto: if `safe_delta_ema < -0.01` OR `stu_safe_ema < 0.97`, clamps
       `g_target >= 0.50` so teacher guidance is NEVER withdrawn on an unsafe regime.
     - Downward rate-limit `<= max_step_down (0.15)` per probe on `alpha / alpha_max`.
     - Latch snap to `alpha = 0.0` (`withdrawn = True`) once `margin_ema >= +0.03`,
       `safe_delta_ema >= -0.005`, `stu_safe_ema >= 0.98`, and `beat_streak >= 3`
       (re-enables during Stage 3a ONLY on catastrophic regression `margin_ema < -0.10` or
       `safe_delta_ema < -0.03`).
     - Stage 3b hard teacher-free lock (`force_teacher_free = True`): by default
       (`auto_lock_stage3b = False`), global permanent teacher-off is reserved strictly for the
       explicit Stage 3b pure-RL phase transition via `enter_teacher_free_phase()`, permanently
       locking `get_alpha(...) == 0.0` and `is_teacher_needed(...) == False` across ALL regimes.
       Even when a caller explicitly opts into `auto_lock_stage3b = True`, auto-lock requires
       BOTH `min_observed_regimes_for_auto_lock` (default `8`) mature regimes (`n_probes >= min_probes`)
       AND cross-regime bucket coverage (`required_auto_lock_buckets`: `large_scale`, `nonlinear`,
       `wired`, `blind`, when `require_cross_regime_coverage_for_auto_lock = True`), zero
       safety-vetoed mature regimes, and both weighted and unweighted mature mean
       `alpha <= teacher_free_alpha_thresh`, preventing a few high-frequency `12x5` regimes from
       prematurely turning off teachers for the entire fleet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import math
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from aio.m4.core_v5 import M5Policy, M5State
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
)
from aio.m4.obs_v2 import (
    ObsV2State,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState

VALID_SHAPE_BUCKETS: tuple[str, ...] = ("12x5", "24x10", "48x20", "mech", "comp", "mother")
_VALID_SHAPE_BUCKET_SET: frozenset[str] = frozenset(VALID_SHAPE_BUCKETS)

LARGE_SCALE_SHAPE_BUCKETS: frozenset[str] = frozenset({"24x10", "48x20"})
NONLINEAR_DOMAINS: frozenset[str] = frozenset({"hflash_mech", "hflash_comp", "hflash_mother"})
VALID_AUTO_LOCK_BUCKETS: tuple[str, ...] = ("large_scale", "nonlinear", "wired", "blind")
_VALID_AUTO_LOCK_BUCKET_SET: frozenset[str] = frozenset(VALID_AUTO_LOCK_BUCKETS)

RegimeKey = tuple[str, str, bool, bool]
ParentRegimeKey = tuple[str, str, bool]


# ==============================================================================
# Hierarchical Regime Keys
# ==============================================================================
def normalize_shape_bucket(shape: str, domain: str = "") -> str:
    """Map raw ticket/batch shape strings onto the canonical 6-bucket taxonomy."""
    s_raw = str(shape).strip()
    s_lo = s_raw.lower()
    d_lo = str(domain).strip().lower()

    if s_lo in _VALID_SHAPE_BUCKET_SET:
        return s_lo
    if s_lo.startswith("comp") or "comp" in d_lo:
        return "comp"
    if s_lo.startswith("mother") or "mother" in d_lo:
        return "mother"
    if s_lo.startswith("mech") or "mech" in d_lo:
        return "mech"
    if s_lo.startswith("48x") or s_lo == "48":
        return "48x20"
    if s_lo.startswith("24x") or s_lo == "24":
        return "24x10"
    if s_lo.startswith("12x") or s_lo == "12":
        return "12x5"
    raise ValueError(
        f"Unsupported shape_bucket={shape!r} (domain={domain!r}); "
        f"expected one of {VALID_SHAPE_BUCKETS}"
    )


def _parse_is_blind(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "none":
            return True
        if s in ("full", "primary_only", "mixed", "paired", "false", "0"):
            return False
        if s in ("true", "1", "blind"):
            return True
        raise ValueError(f"Ambiguous blind/prior_mode value {val!r}")
    return bool(val)


def make_regime_key(
    domain: str,
    shape_bucket: str,
    wired: bool,
    *,
    prior_mode: Optional[str] = None,
    is_blind: Optional[bool] = None,
) -> RegimeKey:
    """Construct canonical 4-tuple primary regime key `(domain, shape_bucket, wired, is_blind)`."""
    dom = str(domain).strip()
    if not dom:
        raise ValueError("domain must be a non-empty string")
    bucket = normalize_shape_bucket(shape_bucket, domain=dom)
    w_bool = bool(wired)
    if prior_mode is not None and is_blind is not None:
        pm_blind = str(prior_mode).strip().lower() == "none"
        if pm_blind != bool(is_blind):
            raise ValueError(
                f"Conflicting prior_mode={prior_mode!r} and is_blind={is_blind!r}"
            )
        b_bool = bool(is_blind)
    elif is_blind is not None:
        b_bool = bool(is_blind)
    elif prior_mode is not None:
        b_bool = str(prior_mode).strip().lower() == "none"
    else:
        b_bool = False
    return (dom, bucket, w_bool, b_bool)


def normalize_regime_key(regime: Union[RegimeKey, Sequence[Any]]) -> RegimeKey:
    """Validate and normalize a 4-tuple `(domain, shape_bucket, wired, is_blind_or_prior_mode)`."""
    if not isinstance(regime, (tuple, list)) or len(regime) != 4:
        raise ValueError(
            f"Regime key must be a 4-tuple (domain, shape_bucket, wired, is_blind), got {regime!r}"
        )
    dom, shape, wired, blind_or_prior = regime
    return make_regime_key(
        str(dom),
        str(shape),
        bool(wired),
        is_blind=_parse_is_blind(blind_or_prior),
    )


def parent_regime_key(regime: Union[RegimeKey, Sequence[Any]]) -> ParentRegimeKey:
    """Return parent backoff 3-tuple `(domain, shape_bucket, wired)`."""
    k = normalize_regime_key(regime)
    return (k[0], k[1], k[2])


def regime_key_from_ticket(ticket: Any, *, wired: bool) -> RegimeKey:
    """Extract canonical primary `RegimeKey` from an `M5Ticket` / `SearchTicket`."""
    return make_regime_key(
        domain=str(getattr(ticket, "domain")),
        shape_bucket=str(getattr(ticket, "shape")),
        wired=bool(wired),
        prior_mode=str(getattr(ticket, "prior_mode", "full")),
    )


def _format_regime_key(key: RegimeKey) -> str:
    dom, bucket, wired, is_blind = key
    return f"{dom}|{bucket}|wired={int(wired)}|blind={int(is_blind)}"


# ==============================================================================
# Bounded Lexicographic Per-Unit Margin
# ==============================================================================
def _as_1d_float64(x: Any, name: str) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float64)
    if t.ndim == 0:
        t = t.reshape(1)
    elif t.ndim != 1:
        t = t.reshape(-1)
    if t.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    return t


def _as_1d_bool(x: Any, name: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(dtype=torch.bool)
    else:
        t = torch.as_tensor(x, dtype=torch.bool)
    if t.ndim == 0:
        t = t.reshape(1)
    elif t.ndim != 1:
        t = t.reshape(-1)
    if t.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    return t


def compute_paired_win_margin(
    stu_loss: Any,
    tea_loss: Any,
    stu_safe: Any,
    tea_safe: Any,
    *,
    loss_floor: float = 0.05,
) -> torch.Tensor:
    """Compute bounded lexicographic per-unit win margin in `[-1, +1]` on paired CRN rollouts.

    Rules per unit:
      - `stu_safe & ~tea_safe  -> +1.0`
      - `~stu_safe & tea_safe  -> -1.0`
      - `~stu_safe & ~tea_safe ->  0.0`
      - `stu_safe & tea_safe   -> clip((tea_loss - stu_loss) / max(tea_loss, stu_loss, loss_floor), -1, +1)`

    Any unit with non-finite loss is conservatively treated as unsafe (`safe = False`).
    """
    floor_f = float(loss_floor)
    if not math.isfinite(floor_f) or floor_f <= 0.0:
        raise ValueError(f"loss_floor must be finite and > 0, got {loss_floor!r}")

    sl = _as_1d_float64(stu_loss, "stu_loss")
    tl = _as_1d_float64(tea_loss, "tea_loss").to(device=sl.device)
    ss = _as_1d_bool(stu_safe, "stu_safe").to(device=sl.device)
    ts = _as_1d_bool(tea_safe, "tea_safe").to(device=sl.device)

    if not (sl.shape == tl.shape == ss.shape == ts.shape):
        raise ValueError(
            f"Shape mismatch in compute_paired_win_margin: "
            f"stu_loss={tuple(sl.shape)}, tea_loss={tuple(tl.shape)}, "
            f"stu_safe={tuple(ss.shape)}, tea_safe={tuple(ts.shape)}"
        )

    ss_eff = ss & torch.isfinite(sl)
    ts_eff = ts & torch.isfinite(tl)
    both_safe = ss_eff & ts_eff
    stu_only = ss_eff & (~ts_eff)
    tea_only = (~ss_eff) & ts_eff

    sl_clean = torch.where(both_safe, sl, torch.zeros_like(sl))
    tl_clean = torch.where(both_safe, tl, torch.zeros_like(tl))
    denom = torch.maximum(torch.maximum(tl_clean, sl_clean), sl_clean.new_full((), floor_f))
    rel = ((tl_clean - sl_clean) / denom).clamp(-1.0, 1.0)

    out = torch.zeros_like(sl_clean)
    out = torch.where(stu_only, torch.ones_like(out), out)
    out = torch.where(tea_only, -torch.ones_like(out), out)
    out = torch.where(both_safe, rel, out)
    return out.to(dtype=torch.float32)


# ==============================================================================
# Smooth Hysteretic Withdrawal Tracker with Hard Safety Veto & Stage 3b Lock
# ==============================================================================
@dataclass
class RegimeWithdrawalConfig:
    """Configuration for per-regime performance-gated teacher withdrawal."""

    alpha_max: float = 0.25
    min_probes: int = 5
    ema_beta: float = 0.30
    m_lo: float = -0.05
    m_hi: float = 0.03
    safety_delta_veto: float = -0.01
    safety_abs_veto: float = 0.97
    safety_veto_floor: float = 0.50
    max_step_down: float = 0.15
    latch_safe_delta_min: float = -0.005
    latch_stu_safe_min: float = 0.98
    latch_streak: int = 3
    re_enable_margin: float = -0.10
    re_enable_safe_delta: float = -0.03
    teacher_free_alpha_thresh: float = 0.05
    auto_lock_stage3b: bool = False
    min_observed_regimes_for_auto_lock: int = 8
    require_cross_regime_coverage_for_auto_lock: bool = True
    required_auto_lock_buckets: tuple[str, ...] = VALID_AUTO_LOCK_BUCKETS
    loss_floor: float = 0.05

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.alpha_max)) or float(self.alpha_max) < 0.0:
            raise ValueError(f"alpha_max must be finite and >= 0, got {self.alpha_max!r}")
        if int(self.min_probes) < 1:
            raise ValueError(f"min_probes must be >= 1, got {self.min_probes!r}")
        if not (0.0 < float(self.ema_beta) <= 1.0):
            raise ValueError(f"ema_beta must be in (0, 1], got {self.ema_beta!r}")
        if not (math.isfinite(float(self.m_lo)) and math.isfinite(float(self.m_hi)) and float(self.m_hi) > float(self.m_lo)):
            raise ValueError(f"Expected finite m_hi > m_lo, got m_lo={self.m_lo!r}, m_hi={self.m_hi!r}")
        if not (0.0 <= float(self.safety_veto_floor) <= 1.0):
            raise ValueError(f"safety_veto_floor must be in [0, 1], got {self.safety_veto_floor!r}")
        if not (0.0 < float(self.max_step_down) <= 1.0):
            raise ValueError(f"max_step_down must be in (0, 1], got {self.max_step_down!r}")
        if int(self.latch_streak) < 1:
            raise ValueError(f"latch_streak must be >= 1, got {self.latch_streak!r}")
        if not math.isfinite(float(self.teacher_free_alpha_thresh)) or float(self.teacher_free_alpha_thresh) < 0.0:
            raise ValueError(
                f"teacher_free_alpha_thresh must be finite and >= 0, got {self.teacher_free_alpha_thresh!r}"
            )
        if int(self.min_observed_regimes_for_auto_lock) < 1:
            raise ValueError(
                f"min_observed_regimes_for_auto_lock must be >= 1, got {self.min_observed_regimes_for_auto_lock!r}"
            )
        if isinstance(self.required_auto_lock_buckets, str):
            raise ValueError(
                f"required_auto_lock_buckets must be a sequence of bucket names, got {self.required_auto_lock_buckets!r}"
            )
        norm_buckets: list[str] = []
        for bucket in self.required_auto_lock_buckets:
            b_str = str(bucket).strip().lower()
            if b_str not in _VALID_AUTO_LOCK_BUCKET_SET:
                raise ValueError(
                    f"Unsupported auto-lock bucket {bucket!r}; expected subset of {VALID_AUTO_LOCK_BUCKETS}"
                )
            if b_str not in norm_buckets:
                norm_buckets.append(b_str)
        self.required_auto_lock_buckets = tuple(norm_buckets)
        if not math.isfinite(float(self.loss_floor)) or float(self.loss_floor) <= 0.0:
            raise ValueError(f"loss_floor must be finite and > 0, got {self.loss_floor!r}")


@dataclass
class RegimeState:
    """Mutable per-regime EMA, streak, safety, and withdrawal alpha state."""

    margin_ema: float = 0.0
    safe_delta_ema: float = 0.0
    stu_safe_ema: float = 1.0
    n_probes: int = 0
    beat_streak: int = 0
    alpha: float = 0.25
    withdrawn: bool = False


class RegimeWithdrawalTracker:
    """Tracks per-regime CRN student-vs-teacher probes and gates Stage 3a -> 3b kickstart `alpha`.

    Zero frozen-exam or DEV-suite peeking: accepts ONLY paired fresh-train rollout statistics.
    """

    STATE_DICT_VERSION: int = 1

    def __init__(self, cfg: Optional[RegimeWithdrawalConfig] = None) -> None:
        self.cfg: RegimeWithdrawalConfig = cfg if cfg is not None else RegimeWithdrawalConfig()
        self._states: dict[RegimeKey, RegimeState] = {}
        self._parent_states: dict[ParentRegimeKey, RegimeState] = {}
        self.force_teacher_free: bool = False
        self.total_probes: int = 0

    def _new_state(self) -> RegimeState:
        return RegimeState(
            margin_ema=0.0,
            safe_delta_ema=0.0,
            stu_safe_ema=1.0,
            n_probes=0,
            beat_streak=0,
            alpha=0.0 if self.force_teacher_free else float(self.cfg.alpha_max),
            withdrawn=bool(self.force_teacher_free),
        )

    def _is_safety_vetoed(self, st: RegimeState) -> bool:
        return (
            float(st.safe_delta_ema) < float(self.cfg.safety_delta_veto)
            or float(st.stu_safe_ema) < float(self.cfg.safety_abs_veto)
        )

    def _smoothstep_g_target(self, margin_ema: float) -> float:
        m_lo = float(self.cfg.m_lo)
        m_hi = float(self.cfg.m_hi)
        u = min(1.0, max(0.0, (float(margin_ema) - m_lo) / (m_hi - m_lo)))
        return 1.0 - (3.0 * u * u - 2.0 * u * u * u)

    def _update_regime_state(
        self,
        st: RegimeState,
        *,
        margin: float,
        safe_delta: float,
        stu_safe: float,
    ) -> None:
        cfg = self.cfg
        if st.n_probes == 0:
            st.margin_ema = float(margin)
            st.safe_delta_ema = float(safe_delta)
            st.stu_safe_ema = float(stu_safe)
        else:
            b = float(cfg.ema_beta)
            one_m_b = 1.0 - b
            st.margin_ema = one_m_b * float(st.margin_ema) + b * float(margin)
            st.safe_delta_ema = one_m_b * float(st.safe_delta_ema) + b * float(safe_delta)
            st.stu_safe_ema = one_m_b * float(st.stu_safe_ema) + b * float(stu_safe)
        st.n_probes += 1

        # Stage 3b hard lock: keep recording monitoring EMAs while holding alpha == 0.0 permanently.
        if self.force_teacher_free:
            st.alpha = 0.0
            st.withdrawn = True
            return

        # Warmup hold: while n_probes < min_probes, hold alpha == alpha_max and beat_streak == 0.
        if st.n_probes < int(cfg.min_probes):
            st.alpha = float(cfg.alpha_max)
            st.withdrawn = False
            st.beat_streak = 0
            return

        # Hysteretic latch handling when already withdrawn during Stage 3a.
        if st.withdrawn:
            catastrophic = (
                float(st.margin_ema) < float(cfg.re_enable_margin)
                or float(st.safe_delta_ema) < float(cfg.re_enable_safe_delta)
            )
            if not catastrophic:
                st.alpha = 0.0
                st.withdrawn = True
                return
            # Catastrophic regression during Stage 3a -> unlatch & restore guidance immediately.
            st.withdrawn = False
            st.beat_streak = 0

        g_target = self._smoothstep_g_target(st.margin_ema)
        safety_vetoed = self._is_safety_vetoed(st)
        if safety_vetoed:
            g_target = max(g_target, float(cfg.safety_veto_floor))

        meets_latch = (
            (not safety_vetoed)
            and (float(st.margin_ema) >= float(cfg.m_hi))
            and (float(st.safe_delta_ema) >= float(cfg.latch_safe_delta_min))
            and (float(st.stu_safe_ema) >= float(cfg.latch_stu_safe_min))
        )
        if meets_latch:
            st.beat_streak += 1
        else:
            st.beat_streak = 0

        if meets_latch and st.beat_streak >= int(cfg.latch_streak):
            st.alpha = 0.0
            st.withdrawn = True
            return

        alpha_max = float(cfg.alpha_max)
        if alpha_max <= 0.0:
            st.alpha = 0.0
            return

        g_cur = float(st.alpha) / alpha_max
        # Downward rate-limited by max_step_down; upward safety/regression recovery is immediate.
        g_next = max(g_target, g_cur - float(cfg.max_step_down))
        if safety_vetoed:
            g_next = max(g_next, float(cfg.safety_veto_floor))
        g_next = min(1.0, max(0.0, g_next))
        st.alpha = g_next * alpha_max

    def record_probe(
        self,
        regime: Union[RegimeKey, Sequence[Any]],
        stu_loss: Any,
        tea_loss: Any,
        stu_safe: Any,
        tea_safe: Any,
    ) -> dict[str, Any]:
        """Record one paired CRN fresh-train probe for `regime` and update withdrawal state."""
        key = normalize_regime_key(regime)
        pkey = parent_regime_key(key)

        sl = _as_1d_float64(stu_loss, "stu_loss")
        tl = _as_1d_float64(tea_loss, "tea_loss").to(device=sl.device)
        ss = _as_1d_bool(stu_safe, "stu_safe").to(device=sl.device) & torch.isfinite(sl)
        ts = _as_1d_bool(tea_safe, "tea_safe").to(device=sl.device) & torch.isfinite(tl)

        margins = compute_paired_win_margin(
            sl, tl, ss, ts, loss_floor=float(self.cfg.loss_floor)
        )
        margin_mean = float(margins.mean().item())
        stu_safe_rate = float(ss.to(dtype=torch.float64).mean().item())
        tea_safe_rate = float(ts.to(dtype=torch.float64).mean().item())
        safe_delta = stu_safe_rate - tea_safe_rate

        st = self._states.get(key)
        if st is None:
            st = self._new_state()
            self._states[key] = st
        pst = self._parent_states.get(pkey)
        if pst is None:
            pst = self._new_state()
            self._parent_states[pkey] = pst

        self._update_regime_state(
            st, margin=margin_mean, safe_delta=safe_delta, stu_safe=stu_safe_rate
        )
        self._update_regime_state(
            pst, margin=margin_mean, safe_delta=safe_delta, stu_safe=stu_safe_rate
        )
        self.total_probes += 1

        if self._can_auto_lock_stage3b():
            self.enter_teacher_free_phase()

        eff_alpha = self.get_alpha(key)
        return {
            "regime": key,
            "regime_str": _format_regime_key(key),
            "n_units": int(sl.numel()),
            "margin": margin_mean,
            "stu_safe_rate": stu_safe_rate,
            "tea_safe_rate": tea_safe_rate,
            "safe_delta": safe_delta,
            "margin_ema": float(st.margin_ema),
            "safe_delta_ema": float(st.safe_delta_ema),
            "stu_safe_ema": float(st.stu_safe_ema),
            "n_probes": int(st.n_probes),
            "beat_streak": int(st.beat_streak),
            "alpha": float(st.alpha),
            "effective_alpha": eff_alpha,
            "withdrawn": bool(st.withdrawn),
            "safety_vetoed": self._is_safety_vetoed(st),
            "force_teacher_free": bool(self.force_teacher_free),
            "weighted_mean_alpha": self.weighted_mean_alpha(),
        }

    def get_state(self, regime: Union[RegimeKey, Sequence[Any]]) -> Optional[RegimeState]:
        """Return primary `RegimeState` for `regime` if observed, else `None`."""
        return self._states.get(normalize_regime_key(regime))

    def get_parent_state(self, regime: Union[RegimeKey, Sequence[Any]]) -> Optional[RegimeState]:
        """Return parent backoff `RegimeState` for `regime` if observed, else `None`."""
        return self._parent_states.get(parent_regime_key(regime))

    def get_alpha(self, regime: Union[RegimeKey, Sequence[Any]]) -> float:
        """Return active kickstart `alpha` for `regime` (with hierarchical parent backoff & Stage 3b lock)."""
        if self.force_teacher_free:
            return 0.0

        key = normalize_regime_key(regime)
        st = self._states.get(key)
        if st is not None and st.n_probes >= int(self.cfg.min_probes):
            return float(st.alpha)

        # Parent backoff ONLY when n_probes[primary] < min_probes
        pkey = parent_regime_key(key)
        pst = self._parent_states.get(pkey)
        if pst is not None and pst.n_probes >= int(self.cfg.min_probes):
            alpha_bo = float(pst.alpha)
            if st is not None and st.n_probes > 0:
                if self._is_safety_vetoed(st):
                    alpha_bo = max(alpha_bo, float(self.cfg.safety_veto_floor) * float(self.cfg.alpha_max))
                if float(st.margin_ema) < float(self.cfg.m_lo):
                    alpha_bo = max(alpha_bo, float(self.cfg.alpha_max))
            return alpha_bo

        return float(self.cfg.alpha_max)

    def is_teacher_needed(self, regime: Optional[Union[RegimeKey, Sequence[Any]]] = None) -> bool:
        """Return whether teacher guidance is needed for `regime`, or globally when `regime is None`.

        When `regime is None`, returns `False` ONLY when Stage 3b hard-locked (`force_teacher_free`)
        or `alpha_max <= 0.0`, since unobserved regimes continue receiving `alpha_max` during Stage 3a.
        """
        if self.force_teacher_free:
            return False
        if regime is None:
            return float(self.cfg.alpha_max) > 0.0
        return self.get_alpha(regime) > 0.0

    def weighted_mean_alpha(self) -> float:
        """Probe-count weighted mean `alpha` over all observed primary regimes (`0.0` when teacher-free)."""
        if self.force_teacher_free:
            return 0.0
        if not self._states:
            return float(self.cfg.alpha_max)
        w_sum = 0.0
        a_sum = 0.0
        for st in self._states.values():
            w = float(max(1, int(st.n_probes)))
            w_sum += w
            a_sum += w * float(st.alpha)
        return (a_sum / w_sum) if w_sum > 0.0 else float(self.cfg.alpha_max)

    def mature_regimes(self) -> list[RegimeKey]:
        """Return distinct primary regimes that have exited warmup (`n_probes >= min_probes`)."""
        min_p = int(self.cfg.min_probes)
        return [k for k, st in sorted(self._states.items()) if int(st.n_probes) >= min_p]

    @staticmethod
    def _regime_matches_bucket(key: RegimeKey, bucket: str) -> bool:
        dom, shape_bucket, wired, is_blind = key
        if bucket == "large_scale":
            return shape_bucket in LARGE_SCALE_SHAPE_BUCKETS
        if bucket == "nonlinear":
            return dom in NONLINEAR_DOMAINS
        if bucket == "wired":
            return bool(wired)
        if bucket == "blind":
            return bool(is_blind)
        raise ValueError(f"Unsupported auto-lock bucket {bucket!r}")

    def auto_lock_coverage(self, *, require_below_thresh: bool = False) -> dict[str, bool]:
        """Return cross-regime coverage across `VALID_AUTO_LOCK_BUCKETS` over mature regimes."""
        mature = self.mature_regimes()
        if require_below_thresh:
            thresh = float(self.cfg.teacher_free_alpha_thresh)
            eligible = [
                k
                for k in mature
                if (not self._is_safety_vetoed(self._states[k]))
                and float(self._states[k].alpha) <= thresh
            ]
        else:
            eligible = mature
        return {
            bucket: any(self._regime_matches_bucket(k, bucket) for k in eligible)
            for bucket in VALID_AUTO_LOCK_BUCKETS
        }

    def missing_auto_lock_buckets(self, *, require_below_thresh: bool = True) -> tuple[str, ...]:
        """Return required cross-regime buckets not yet satisfied for opt-in Stage 3b auto-lock."""
        if not bool(self.cfg.require_cross_regime_coverage_for_auto_lock):
            return ()
        cov = self.auto_lock_coverage(require_below_thresh=require_below_thresh)
        return tuple(b for b in self.cfg.required_auto_lock_buckets if not cov.get(b, False))

    def _can_auto_lock_stage3b(self) -> bool:
        """Check whether opt-in global Stage 3b auto-lock is permitted under all coverage & safety guards."""
        if self.force_teacher_free or (not bool(self.cfg.auto_lock_stage3b)):
            return False
        mature = self.mature_regimes()
        if len(mature) < int(self.cfg.min_observed_regimes_for_auto_lock):
            return False
        if any(self._is_safety_vetoed(self._states[k]) for k in mature):
            return False
        if bool(self.cfg.require_cross_regime_coverage_for_auto_lock):
            if self.missing_auto_lock_buckets(require_below_thresh=True):
                return False
        thresh = float(self.cfg.teacher_free_alpha_thresh)
        unweighted_mature_alpha = sum(float(self._states[k].alpha) for k in mature) / float(len(mature))
        return (
            self.weighted_mean_alpha() <= thresh
            and unweighted_mature_alpha <= thresh
        )

    def enter_teacher_free_phase(self) -> None:
        """Permanently lock Stage 3b teacher-free mode (`alpha == 0.0` for all regimes)."""
        self.force_teacher_free = True
        for st in self._states.values():
            st.alpha = 0.0
            st.withdrawn = True
        for pst in self._parent_states.values():
            pst.alpha = 0.0
            pst.withdrawn = True

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete tracker state into a JSON- and `torch.save`-safe dict for bit-exact resume."""
        cfg_dict = asdict(self.cfg)
        cfg_dict["required_auto_lock_buckets"] = list(self.cfg.required_auto_lock_buckets)
        return {
            "version": int(self.STATE_DICT_VERSION),
            "config": cfg_dict,
            "force_teacher_free": bool(self.force_teacher_free),
            "total_probes": int(self.total_probes),
            "states": [
                {
                    "key": [k[0], k[1], bool(k[2]), bool(k[3])],
                    **asdict(st),
                }
                for k, st in sorted(self._states.items())
            ],
            "parent_states": [
                {
                    "key": [k[0], k[1], bool(k[2])],
                    **asdict(st),
                }
                for k, st in sorted(self._parent_states.items())
            ],
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore complete tracker state bit-exact from `state_dict()`."""
        ver = int(state_dict.get("version", 0))
        if ver != int(self.STATE_DICT_VERSION):
            raise ValueError(
                f"Unsupported RegimeWithdrawalTracker state_dict version={ver!r}; "
                f"expected {self.STATE_DICT_VERSION}"
            )
        self.force_teacher_free = bool(state_dict["force_teacher_free"])
        self.total_probes = int(state_dict["total_probes"])

        new_states: dict[RegimeKey, RegimeState] = {}
        for row in state_dict.get("states", ()):
            k_raw = row["key"]
            k = make_regime_key(
                str(k_raw[0]), str(k_raw[1]), bool(k_raw[2]), is_blind=bool(k_raw[3])
            )
            new_states[k] = RegimeState(
                margin_ema=float(row["margin_ema"]),
                safe_delta_ema=float(row["safe_delta_ema"]),
                stu_safe_ema=float(row["stu_safe_ema"]),
                n_probes=int(row["n_probes"]),
                beat_streak=int(row["beat_streak"]),
                alpha=float(row["alpha"]),
                withdrawn=bool(row["withdrawn"]),
            )
        self._states = new_states

        new_pstates: dict[ParentRegimeKey, RegimeState] = {}
        for row in state_dict.get("parent_states", ()):
            k_raw = row["key"]
            pk: ParentRegimeKey = (
                str(k_raw[0]),
                normalize_shape_bucket(str(k_raw[1]), domain=str(k_raw[0])),
                bool(k_raw[2]),
            )
            new_pstates[pk] = RegimeState(
                margin_ema=float(row["margin_ema"]),
                safe_delta_ema=float(row["safe_delta_ema"]),
                stu_safe_ema=float(row["stu_safe_ema"]),
                n_probes=int(row["n_probes"]),
                beat_streak=int(row["beat_streak"]),
                alpha=float(row["alpha"]),
                withdrawn=bool(row["withdrawn"]),
            )
        self._parent_states = new_pstates

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Any]) -> "RegimeWithdrawalTracker":
        """Reconstruct a `RegimeWithdrawalTracker` (config + state) from `state_dict()`."""
        cfg_raw = state_dict.get("config")
        if isinstance(cfg_raw, Mapping):
            cfg_kw = dict(cfg_raw)
            # Legacy #631 checkpoints stored premature auto-lock fields; strip them so
            # resumed checkpoints inherit the safe default (`auto_lock_stage3b=False`).
            cfg_kw.pop("auto_lock_teacher_free", None)
            cfg_kw.pop("min_regimes_for_auto_lock", None)
            cfg = RegimeWithdrawalConfig(**cfg_kw)
        else:
            cfg = RegimeWithdrawalConfig()
        tracker = cls(cfg)
        tracker.load_state_dict(state_dict)
        return tracker

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-clean summary dict for `metrics.jsonl` logging."""
        if self.force_teacher_free:
            min_a = 0.0
            max_a = 0.0
        elif self._states:
            alphas = [float(st.alpha) for st in self._states.values()]
            min_a = min(alphas)
            max_a = max(alphas)
        else:
            min_a = float(self.cfg.alpha_max)
            max_a = float(self.cfg.alpha_max)

        mature = self.mature_regimes()
        n_withdrawn = sum(1 for st in self._states.values() if bool(st.withdrawn) or self.force_teacher_free)
        n_vetoed = sum(
            1
            for st in self._states.values()
            if (not self.force_teacher_free) and st.n_probes >= int(self.cfg.min_probes) and self._is_safety_vetoed(st)
        )
        per_regime = {
            _format_regime_key(k): {
                "n_probes": int(st.n_probes),
                "alpha": 0.0 if self.force_teacher_free else float(st.alpha),
                "margin_ema": float(st.margin_ema),
                "safe_delta_ema": float(st.safe_delta_ema),
                "stu_safe_ema": float(st.stu_safe_ema),
                "beat_streak": int(st.beat_streak),
                "withdrawn": bool(st.withdrawn or self.force_teacher_free),
                "safety_vetoed": bool((not self.force_teacher_free) and self._is_safety_vetoed(st)),
            }
            for k, st in sorted(self._states.items())
        }
        return {
            "force_teacher_free": bool(self.force_teacher_free),
            "auto_lock_stage3b": bool(self.cfg.auto_lock_stage3b),
            "weighted_mean_alpha": float(self.weighted_mean_alpha()),
            "total_probes": int(self.total_probes),
            "n_regimes_seen": len(self._states),
            "n_regimes_mature": len(mature),
            "n_regimes_withdrawn": int(n_withdrawn),
            "n_regimes_vetoed": int(n_vetoed),
            "auto_lock_coverage": self.auto_lock_coverage(require_below_thresh=False),
            "missing_auto_lock_buckets": list(self.missing_auto_lock_buckets(require_below_thresh=True)),
            "min_alpha": float(min_a),
            "max_alpha": float(max_a),
            "per_regime": per_regime,
        }


# ==============================================================================
# Paired CRN Autonomous Fresh-Train Probe Helper
# ==============================================================================
def _slice_obs_v2_state(
    st: ObsV2State,
    n_units: int,
    *,
    device: torch.device,
) -> ObsV2State:
    sl = slice(0, n_units)
    return ObsV2State(
        prev_cv=st.prev_cv[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_cv_valid=st.prev_cv_valid[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_ref=st.prev_ref[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_dy_tol=st.prev_dy_tol[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_dy_valid=st.prev_dy_valid[sl].detach().clone().to(device=device, dtype=torch.float32),
        flat_run=st.flat_run[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_mv_acc=st.prev_mv_acc[sl].detach().clone().to(device=device, dtype=torch.float32),
        prev_mv_valid=st.prev_mv_valid[sl].detach().clone().to(device=device, dtype=torch.float32),
        act_slip_ema=st.act_slip_ema[sl].detach().clone().to(device=device, dtype=torch.float32),
    )


def _build_teacher_invoker(
    teacher_step_fn: Callable[..., Any],
) -> Callable[[Mapping[str, Any], Any, int, int, SimState, ProcessBatch, Any, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, Any]]:
    """Inspect `teacher_step_fn` once so per-tick invocation has minimal overhead and flexible signatures."""
    sig = inspect.signature(teacher_step_fn)
    params = list(sig.parameters.values())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    param_names = [p.name for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]
    known_names = {
        "obs",
        "obs_v2",
        "k",
        "k_sim",
        "tick",
        "ti",
        "state",
        "sim_state",
        "batch",
        "teacher_state",
        "prev_req",
        "prior",
        "dt",
    }
    uses_known_names = (not has_varkw) and any(name in known_names for name in param_names)

    def _unpack(res: Any, prev_st: Any) -> tuple[torch.Tensor, Any]:
        if isinstance(res, tuple) and len(res) == 2:
            return res[0], res[1]
        return res, prev_st

    def _invoke(
        obs: Mapping[str, Any],
        obs_v2: Any,
        k_sim: int,
        ti: int,
        st_sim: SimState,
        batch_p: ProcessBatch,
        tea_st: Any,
        prev_req: torch.Tensor,
        prior_p: torch.Tensor,
        dt_p: torch.Tensor,
    ) -> tuple[torch.Tensor, Any]:
        ctx = {
            "obs": obs,
            "obs_v2": obs_v2,
            "k": k_sim,
            "k_sim": k_sim,
            "tick": ti,
            "ti": ti,
            "state": st_sim,
            "sim_state": st_sim,
            "batch": batch_p,
            "teacher_state": tea_st,
            "prev_req": prev_req,
            "prior": prior_p,
            "dt": dt_p,
        }
        if has_varkw:
            return _unpack(teacher_step_fn(**ctx), tea_st)
        if uses_known_names:
            kw = {name: ctx[name] for name in param_names if name in ctx}
            return _unpack(teacher_step_fn(**kw), tea_st)
        # Positional fallback by arity for compact lambdas / mocks
        pos_all = (obs, k_sim, st_sim, batch_p, tea_st)
        n_pos = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        args = pos_all if has_varpos else pos_all[:n_pos]
        return _unpack(teacher_step_fn(*args), tea_st)

    return _invoke


@torch.no_grad()
def run_paired_fresh_train_probe(
    batch: ProcessBatch,
    state_after_pre: SimState,
    student_policy: M5Policy,
    teacher_step_fn: Callable[..., Any],
    obs_state_init: Optional[ObsV2State] = None,
    m5_state_init: Optional[M5State] = None,
    *,
    prior: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
    prev_req_init: Optional[torch.Tensor] = None,
    k_offset: int = 0,
    ep_steps: int = 256,
    max_probe_units: int = 8,
    max_eval_steps: int = 256,
    unpaired_obs: bool = False,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    calm: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    use_bf16: bool = False,
    teacher_state_init: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run paired CRN autonomous fresh-train rollouts: deterministic student (`mu`) vs teacher.

    Clones `n_probe = min(max_probe_units, B)` (default `min(8, B)`) units from
    `(batch, state_after_pre)` with identical stateless Hflash CRN noise and rolls BOTH:
      1. Deterministic autonomous student (`mu`, zero search, zero teacher, zero exploration noise),
      2. Teacher via `teacher_step_fn`,
    for `H_eval = min(max_eval_steps, ep_steps)` (default `min(256, ep_steps)`) ticks starting at
    `k_offset`, advancing BOTH strictly through real `compute_public_write_auth_and_clip` readbacks.

    Returns:
        `(stu_loss, tea_loss, stu_safe, tea_safe)`:
          - `stu_loss`: `(n_probe,)` float32 mean effective operational loss (`L_FAIL` post-stop).
          - `tea_loss`: `(n_probe,)` float32 mean effective operational loss (`L_FAIL` post-stop).
          - `stu_safe`: `(n_probe,)` bool (`True` iff unit had zero trip and zero fail over `H_eval`).
          - `tea_safe`: `(n_probe,)` bool (`True` iff unit had zero trip and zero fail over `H_eval`).
    """
    b_total = int(batch.n)
    if b_total < 1:
        raise ValueError(f"batch.n must be >= 1, got {b_total}")
    n_probe = max(1, min(int(max_probe_units), b_total))
    h_eval = max(1, min(int(max_eval_steps), int(ep_steps)))

    sim_dev = batch.device
    dev = torch.device(device) if device is not None else next(student_policy.parameters()).device
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    ac_enabled = bool(use_bf16 and dev.type == "cuda")

    idx_sim = torch.arange(n_probe, device=sim_dev, dtype=torch.long)
    batch_p = batch.select_units(idx_sim)
    st_stu = state_after_pre.select_units(idx_sim)
    st_tea = state_after_pre.select_units(idx_sim)

    ncv = int(batch_p.ncv)
    nmv = int(batch_p.nmv)
    k0 = int(k_offset)

    obs0 = hflash_observe(batch_p, st_stu, k0, units="normalized", unpaired=unpaired_obs)
    if prior is not None:
        prior_p = prior[:n_probe].detach().clone().to(device=dev, dtype=torch.float32)
    else:
        prior_p = build_prior_v2_from_public_obs(
            obs0, is_paired=not unpaired_obs, device=dev, unbatched=False
        )
    if dt is not None:
        dt_p = dt[:n_probe].detach().clone().to(device=dev, dtype=torch.float32).reshape(n_probe)
    else:
        dt_p = obs0["dt"].to(device=dev, dtype=torch.float32).reshape(n_probe)

    if obs_state_init is not None:
        obs_state_stu = _slice_obs_v2_state(obs_state_init, n_probe, device=dev)
    else:
        obs_state_stu = init_obs_v2_state(n_probe, ncv, nmv, device=dev, dtype=torch.float32)
    obs_state_tea = obs_state_stu.clone()

    if m5_state_init is not None:
        m5_state_stu = m5_state_init.slice_batch(slice(0, n_probe)).detach().clone().to(dev)
    else:
        m5_state_stu = student_policy.init_state(n_probe, ncv, nmv, device=dev)

    if prev_req_init is not None:
        prev_req_stu = prev_req_init[:n_probe].detach().clone().to(device=dev, dtype=torch.float32)
    else:
        prev_req_stu = torch.zeros((n_probe, nmv), device=dev, dtype=torch.float32)
    prev_req_tea = prev_req_stu.clone()

    is_wired_batch = batch_p.wiring_spec is not None
    invoke_teacher = _build_teacher_invoker(teacher_step_fn)

    stopped_stu = (st_stu.fail | st_stu.tripped).to(device=sim_dev, dtype=torch.bool).clone()
    ever_unsafe_stu = stopped_stu.clone()
    loss_sum_stu = torch.zeros((n_probe,), device=sim_dev, dtype=torch.float64)

    stopped_tea = (st_tea.fail | st_tea.tripped).to(device=sim_dev, dtype=torch.bool).clone()
    ever_unsafe_tea = stopped_tea.clone()
    loss_sum_tea = torch.zeros((n_probe,), device=sim_dev, dtype=torch.float64)
    tea_st = teacher_state_init

    was_training = bool(student_policy.training)
    student_policy.eval()
    try:
        # ---- 1. Deterministic Autonomous Student Rollout (`mu`, ZERO search / ZERO teacher) ----
        for ti in range(h_eval):
            k_sim = k0 + ti
            obs_s = hflash_observe(batch_p, st_stu, k_sim, units="normalized", unpaired=unpaired_obs)
            obs_v2_s, obs_state_stu = build_obs_v2_from_public_obs(
                obs_s,
                mv_req=prev_req_stu,
                state=obs_state_stu,
                units="normalized",
                device=dev,
            )
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=ac_enabled):
                mu_s, _ls_s, m5_state_stu = student_policy.step_act(
                    obs_v2_s, prior_p, dt_p, m5_state_stu
                )

            a_raw_s = torch.nan_to_num(mu_s.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            auth_s, clipped_s = compute_public_write_auth_and_clip(
                obs_s, a_raw_s, device=dev, unbatched=False
            )
            alive_pre_s = (~stopped_stu).to(device=dev, dtype=torch.float32)
            is_wired_s = is_wired_batch or (obs_s.get("mv_write_auth") is not None)
            exec_s = (clipped_s if is_wired_s else (a_raw_s * auth_s.float())) * alive_pre_s[:, None]

            st_stu, out_s = hflash_step(
                batch_p,
                st_stu,
                exec_s.to(device=sim_dev, dtype=batch_p.dtype),
                k_sim,
                guard_mode=guard_mode,
                calm=calm,
                unpermute=True,
            )
            fail_s = out_s.fail | (~torch.isfinite(out_s.loss))
            trip_s = out_s.trip
            stopped_stu = stopped_stu | fail_s | trip_s
            ever_unsafe_stu = ever_unsafe_stu | fail_s | trip_s

            loss_k_s = (
                out_s.loss.to(device=sim_dev, dtype=torch.float64)
                .nan_to_num(float(L_FAIL), float(L_FAIL), float(L_FAIL))
                .clamp(0.0, float(L_FAIL))
            )
            loss_sum_stu = loss_sum_stu + torch.where(
                stopped_stu, torch.full_like(loss_k_s, float(L_FAIL)), loss_k_s
            )
            prev_req_stu = clipped_s * alive_pre_s[:, None]

        # ---- 2. Paired CRN Teacher Rollout (identical `batch_p`, `k_offset`, and readback clip) ----
        for ti in range(h_eval):
            k_sim = k0 + ti
            obs_t = hflash_observe(batch_p, st_tea, k_sim, units="normalized", unpaired=unpaired_obs)
            obs_v2_t, obs_state_tea = build_obs_v2_from_public_obs(
                obs_t,
                mv_req=prev_req_tea,
                state=obs_state_tea,
                units="normalized",
                device=dev,
            )
            tea_act_raw, tea_st = invoke_teacher(
                obs_t,
                obs_v2_t,
                k_sim,
                ti,
                st_tea,
                batch_p,
                tea_st,
                prev_req_tea,
                prior_p,
                dt_p,
            )
            a_raw_t = torch.as_tensor(tea_act_raw, device=dev, dtype=torch.float32)
            if a_raw_t.ndim == 1 and n_probe == 1:
                a_raw_t = a_raw_t.unsqueeze(0)
            a_raw_t = torch.nan_to_num(a_raw_t, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            auth_t, clipped_t = compute_public_write_auth_and_clip(
                obs_t, a_raw_t, device=dev, unbatched=False
            )
            alive_pre_t = (~stopped_tea).to(device=dev, dtype=torch.float32)
            is_wired_t = is_wired_batch or (obs_t.get("mv_write_auth") is not None)
            exec_t = (clipped_t if is_wired_t else (a_raw_t * auth_t.float())) * alive_pre_t[:, None]

            st_tea, out_t = hflash_step(
                batch_p,
                st_tea,
                exec_t.to(device=sim_dev, dtype=batch_p.dtype),
                k_sim,
                guard_mode=guard_mode,
                calm=calm,
                unpermute=True,
            )
            fail_t = out_t.fail | (~torch.isfinite(out_t.loss))
            trip_t = out_t.trip
            stopped_tea = stopped_tea | fail_t | trip_t
            ever_unsafe_tea = ever_unsafe_tea | fail_t | trip_t

            loss_k_t = (
                out_t.loss.to(device=sim_dev, dtype=torch.float64)
                .nan_to_num(float(L_FAIL), float(L_FAIL), float(L_FAIL))
                .clamp(0.0, float(L_FAIL))
            )
            loss_sum_tea = loss_sum_tea + torch.where(
                stopped_tea, torch.full_like(loss_k_t, float(L_FAIL)), loss_k_t
            )
            prev_req_tea = clipped_t * alive_pre_t[:, None]
    finally:
        student_policy.train(was_training)

    stu_loss = (loss_sum_stu / float(h_eval)).to(device=dev, dtype=torch.float32)
    tea_loss = (loss_sum_tea / float(h_eval)).to(device=dev, dtype=torch.float32)
    stu_safe = (~ever_unsafe_stu).to(device=dev, dtype=torch.bool)
    tea_safe = (~ever_unsafe_tea).to(device=dev, dtype=torch.bool)
    return stu_loss, tea_loss, stu_safe, tea_safe


__all__ = [
    "VALID_SHAPE_BUCKETS",
    "LARGE_SCALE_SHAPE_BUCKETS",
    "NONLINEAR_DOMAINS",
    "VALID_AUTO_LOCK_BUCKETS",
    "RegimeKey",
    "ParentRegimeKey",
    "normalize_shape_bucket",
    "make_regime_key",
    "normalize_regime_key",
    "parent_regime_key",
    "regime_key_from_ticket",
    "compute_paired_win_margin",
    "RegimeWithdrawalConfig",
    "RegimeState",
    "RegimeWithdrawalTracker",
    "run_paired_fresh_train_probe",
]
