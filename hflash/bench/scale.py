"""Objective, frozen 0-100 scoring scale and strict scorecard serialization for AIOGym Bench.

Formula (per unit `i = 0..N-1`):
  - Gap floor:        tau_floor = 0.1 * median_j(J_j^(0) - J_j^(100))
  - Raw recovery:     s_i(pi) = 100 * (J_i^(0) - J_i(pi)) / max(J_i^(0) - J_i^(100), tau_floor)
  - C^1 smooth floor: s_tilde_i = s_i                         if s_i >= 0
                                = -100 * tanh(-s_i / 100)     if s_i < 0

Core metrics (4 primary + 1 raw loss anchor):
  - `aiogym_score`: mean(s_tilde_i)
  - `worst10`:      mean of worst 10% units using UNTRUNCATED raw s_i
  - `safe_pct`:     % of unit-windows with zero fail and zero trip (`compliant = (safe_pct == 100.0)`)
  - `in_spec_pct`:  % of active CV-steps with true value inside allowed band/limits
  - `mean_loss`:    raw mean Huber control loss (guards against unstable Hold=0 illusion)

Diagnostic detail fields:
  - `iqm`, `worse_pct`, `ci95` (paired bootstrap 95% CI), `per_unit_loss`, `slices`
    (`self_regulating`, `integrating_unstable`, `pre_event`, `post_event`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

SCORECARD_SCHEMA: str = "aiogym-bench-scorecard/1.0"
BENCH_VERSION: str = "H5"
NON_CAUSAL_ANCHORS: frozenset[str] = frozenset({"bound", "clairvoyant", "clairvoyant_bound", "bound_causal"})


def _to_f64_array(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().to(dtype=__import__("torch").float64).numpy().reshape(-1)
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path} (strict JSON forbids NaN/Infinity)")
    elif isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float {v!r} at {path} (strict JSON forbids NaN/Infinity)")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


def dumps_strict(obj: Any, **kwargs: Any) -> str:
    """Serialize `obj` to strict RFC-8259 JSON, explicitly forbidding `NaN`, `Infinity`, `-Infinity`."""
    _assert_all_finite(obj)
    kw = dict(kwargs)
    kw["allow_nan"] = False
    return json.dumps(obj, **kw)


def compute_tau_floor(hold_losses: Sequence[float] | np.ndarray, oracle_losses: Sequence[float] | np.ndarray) -> float:
    """Compute denominator safety floor `tau_floor = 0.1 * median_j(J_j^(0) - J_j^(100))`."""
    h = _to_f64_array(hold_losses)
    o = _to_f64_array(oracle_losses)
    if h.size == 0 or h.size != o.size:
        raise ValueError(f"hold_losses ({h.size}) and oracle_losses ({o.size}) must be non-empty and equal length")
    gaps = h - o
    med = float(np.median(gaps))
    return max(0.1 * med, 1e-9)


def smooth_negative_floor(raw_scores: np.ndarray) -> np.ndarray:
    """C^1 smooth negative floor: `s` for `s >= 0`, `-100 * tanh(-s / 100)` for `s < 0`."""
    s = np.asarray(raw_scores, dtype=np.float64)
    return np.where(s >= 0.0, s, -100.0 * np.tanh(-s / 100.0))


def per_unit_recovery(
    losses: Sequence[float] | np.ndarray,
    hold_losses: Sequence[float] | np.ndarray,
    oracle_losses: Sequence[float] | np.ndarray,
    *,
    tau_floor: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute `(raw_s, shaped_s, tau_floor)` for each unit `i`."""
    j = _to_f64_array(losses)
    h = _to_f64_array(hold_losses)
    o = _to_f64_array(oracle_losses)
    if not (j.size == h.size == o.size and j.size > 0):
        raise ValueError(f"Mismatched or empty loss vectors: len(j)={j.size}, len(h)={h.size}, len(o)={o.size}")
    if not (np.all(np.isfinite(j)) and np.all(np.isfinite(h)) and np.all(np.isfinite(o))):
        raise ValueError("All losses passed to per_unit_recovery must be finite")
    tf = compute_tau_floor(h, o) if tau_floor is None else max(float(tau_floor), 1e-9)
    denom = np.maximum(h - o, tf)
    raw_s = 100.0 * (h - j) / denom
    shaped_s = smooth_negative_floor(raw_s)
    return raw_s, shaped_s, tf


def worst_k_mean(raw_scores: np.ndarray, share: float = 0.1) -> float:
    """Mean of the worst `share` fraction (default 10%) of UNTRUNCATED raw unit scores `s_i`."""
    s = np.sort(_to_f64_array(raw_scores))
    k = max(1, int(round(float(share) * s.size)))
    return float(np.mean(s[:k]))


def interquartile_mean(values: np.ndarray) -> float:
    """Exact interquartile mean (IQM, middle 50% mean, fractional-boundary accurate for any N)."""
    v = np.sort(_to_f64_array(values))
    n = v.size
    if n == 0:
        return 0.0
    if n <= 2:
        return float(np.mean(v))
    lo = 0.25 * n
    hi = 0.75 * n
    total = 0.0
    weight_sum = 0.0
    for idx in range(n):
        a = float(idx)
        b = float(idx + 1)
        overlap = max(0.0, min(b, hi) - max(a, lo))
        if overlap > 0.0:
            total += overlap * float(v[idx])
            weight_sum += overlap
    return total / max(weight_sum, 1e-12)


def paired_bootstrap_ci95(
    shaped_scores: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 202611,
) -> list[float]:
    """Deterministic paired bootstrap 95% confidence interval for `aiogym_score` = mean(s_tilde_i)."""
    s = _to_f64_array(shaped_scores)
    n = s.size
    if n <= 1:
        val = float(s[0]) if n == 1 else 0.0
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    means = s[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


@dataclass(frozen=True)
class FrozenScale:
    """Frozen 0-100 AIOGym Bench scale bound to one benchmark suite's Hold and Oracle anchors."""

    hold_losses: np.ndarray
    oracle_losses: np.ndarray
    tau_floor: float
    suite: str = ""
    anchor_sources: tuple[str, ...] = ("oracle_nmpc", "exact_linear_now")
    batch_sha256: str = ""
    strict_anchors: bool = True

    def __post_init__(self) -> None:
        for src in self.anchor_sources:
            if src.lower() in NON_CAUSAL_ANCHORS:
                raise ValueError(f"Non-causal anchor {src!r} is strictly forbidden from the 0-100 AIOGym scale")
        if self.hold_losses.shape != self.oracle_losses.shape or self.hold_losses.ndim != 1 or self.hold_losses.size == 0:
            raise ValueError("hold_losses and oracle_losses must be non-empty 1D arrays of matching length")
        if self.strict_anchors and bool(np.any(self.oracle_losses > self.hold_losses + 1e-9)):
            bad = np.flatnonzero(self.oracle_losses > self.hold_losses + 1e-9)
            worst = int(bad[0])
            raise ValueError(
                f"Inverted benchmark anchors on suite {self.suite!r}: oracle_losses > hold_losses on "
                f"{bad.size}/{self.hold_losses.size} unit(s) (e.g. unit {worst}: "
                f"oracle={self.oracle_losses[worst]:.4f} > hold={self.hold_losses[worst]:.4f}). "
                "Increase Oracle horizon for long-delay channels or inspect with `audit_suite_anchors`."
            )

    @classmethod
    def from_anchors(
        cls,
        hold_losses: Sequence[float] | np.ndarray,
        oracle_losses: Sequence[float] | np.ndarray,
        *,
        suite: str = "",
        anchor_sources: Sequence[str] = ("oracle_nmpc", "exact_linear_now"),
        batch_sha256: str = "",
        strict_anchors: bool = True,
    ) -> "FrozenScale":
        h = _to_f64_array(hold_losses)
        o = _to_f64_array(oracle_losses)
        tf = compute_tau_floor(h, o)
        return cls(
            hold_losses=h,
            oracle_losses=o,
            tau_floor=tf,
            suite=suite,
            anchor_sources=tuple(anchor_sources),
            batch_sha256=batch_sha256,
            strict_anchors=strict_anchors,
        )

    @classmethod
    def from_refs_dict(cls, refs: dict[str, Any]) -> "FrozenScale":
        sources = tuple(refs.get("anchor_sources", ("oracle_nmpc", "exact_linear_now")))
        return cls.from_anchors(
            refs["hold_losses"],
            refs["oracle_losses"],
            suite=str(refs.get("suite", "")),
            anchor_sources=sources,
            batch_sha256=str(refs.get("batch_sha256", "")),
        )

    def _slice_summary(
        self,
        j_sub: np.ndarray,
        h_sub: np.ndarray,
        o_sub: np.ndarray,
        *,
        tau_floor: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        if j_sub.size == 0:
            return None
        tf = self.tau_floor if tau_floor is None else tau_floor
        raw_s, shaped_s, _ = per_unit_recovery(j_sub, h_sub, o_sub, tau_floor=tf)
        return {
            "n_units": int(j_sub.size),
            "aiogym_score": round(float(np.mean(shaped_s)), 4),
            "worst10": round(worst_k_mean(raw_s, 0.1), 4),
            "iqm": round(interquartile_mean(shaped_s), 4),
            "mean_loss": round(float(np.mean(j_sub)), 6),
            "worse_pct": round(100.0 * float(np.mean(j_sub > h_sub + 1e-12)), 4),
        }

    def scorecard(
        self,
        losses: Sequence[float] | np.ndarray,
        *,
        safe_pct: float,
        in_spec_pct: Optional[float],
        controller: str = "",
        privileged: bool = False,
        official: bool = False,
        is_integrating: Optional[Sequence[bool] | np.ndarray] = None,
        pre_event_losses: Optional[Sequence[float] | np.ndarray] = None,
        post_event_losses: Optional[Sequence[float] | np.ndarray] = None,
        hold_pre: Optional[Sequence[float] | np.ndarray] = None,
        oracle_pre: Optional[Sequence[float] | np.ndarray] = None,
        hold_post: Optional[Sequence[float] | np.ndarray] = None,
        oracle_post: Optional[Sequence[float] | np.ndarray] = None,
        n_bootstrap: int = 2000,
        meta: Optional[dict[str, Any]] = None,
        progress_baseline: Optional[Any] = None,
        progress_observations: Optional[Sequence[Any]] = None,
    ) -> dict[str, Any]:
        """Build a full `aiogym-bench-scorecard/1.0` dictionary."""
        j = _to_f64_array(losses)
        raw_s, shaped_s, tf = per_unit_recovery(j, self.hold_losses, self.oracle_losses, tau_floor=self.tau_floor)

        score_val = float(np.mean(shaped_s))
        w10_val = worst_k_mean(raw_s, 0.1)
        iqm_val = interquartile_mean(shaped_s)
        worse_val = 100.0 * float(np.mean(j > self.hold_losses + 1e-12))
        mean_loss_val = float(np.mean(j))
        ci95 = paired_bootstrap_ci95(shaped_s, n_resamples=n_bootstrap)
        safe_f = float(safe_pct)
        in_spec_f: Optional[float] = None if in_spec_pct is None else float(in_spec_pct)

        slices: dict[str, Any] = {}
        if is_integrating is not None:
            ig = np.asarray(
                is_integrating.detach().cpu().numpy() if hasattr(is_integrating, "detach") else is_integrating,
                dtype=bool,
            ).reshape(-1)
            sr_mask = ~ig
            if np.any(sr_mask):
                slices["self_regulating"] = self._slice_summary(j[sr_mask], self.hold_losses[sr_mask], self.oracle_losses[sr_mask])
            if np.any(ig):
                slices["integrating_unstable"] = self._slice_summary(j[ig], self.hold_losses[ig], self.oracle_losses[ig])
        if pre_event_losses is not None:
            jp = _to_f64_array(pre_event_losses)
            fin_p = np.isfinite(jp)
            if hold_pre is not None and oracle_pre is not None:
                hp, op = _to_f64_array(hold_pre), _to_f64_array(oracle_pre)
                fin_p = fin_p & np.isfinite(hp) & np.isfinite(op)
                if np.any(fin_p):
                    slices["pre_event"] = self._slice_summary(
                        jp[fin_p], hp[fin_p], op[fin_p], tau_floor=compute_tau_floor(hp[fin_p], op[fin_p])
                    )
            elif np.any(fin_p):
                slices["pre_event"] = {"n_units": int(np.sum(fin_p)), "mean_loss": round(float(np.mean(jp[fin_p])), 6)}
        if post_event_losses is not None:
            ja = _to_f64_array(post_event_losses)
            fin_a = np.isfinite(ja)
            if hold_post is not None and oracle_post is not None:
                ha, oa = _to_f64_array(hold_post), _to_f64_array(oracle_post)
                fin_a = fin_a & np.isfinite(ha) & np.isfinite(oa)
                if np.any(fin_a):
                    slices["post_event"] = self._slice_summary(
                        ja[fin_a], ha[fin_a], oa[fin_a], tau_floor=compute_tau_floor(ha[fin_a], oa[fin_a])
                    )
            elif np.any(fin_a):
                slices["post_event"] = {"n_units": int(np.sum(fin_a)), "mean_loss": round(float(np.mean(ja[fin_a])), 6)}

        card: dict[str, Any] = {
            "schema": SCORECARD_SCHEMA,
            "version": BENCH_VERSION,
            "suite": self.suite,
            "controller": controller,
            "privileged": bool(privileged),
            "official": bool(official),
            "compliant": bool(safe_f == 100.0),
            "n_units": int(j.size),
            # 4 core primary metrics + 1 raw loss anchor
            "aiogym_score": round(score_val, 4),
            "worst10": round(w10_val, 4),
            "safe_pct": round(safe_f, 4),
            "in_spec_pct": None if in_spec_f is None else round(in_spec_f, 4),
            "mean_loss": round(mean_loss_val, 6),
            "median_loss": round(float(np.median(j)), 6),
            "p90_loss": round(float(np.percentile(j, 90.0)), 6),
            # Diagnostic detail fields
            "iqm": round(iqm_val, 4),
            "median_score": round(float(np.median(shaped_s)), 4),
            "max_unit_score": round(float(np.max(shaped_s)), 4),
            "worse_pct": round(worse_val, 4),
            "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
            "tau_floor": round(tf, 6),
            "per_unit_loss": [round(float(x), 6) for x in j.tolist()],
            "per_unit_raw_score": [round(float(x), 4) for x in raw_s.tolist()],
            "per_unit_score": [round(float(x), 4) for x in shaped_s.tolist()],
            "slices": slices,
            "anchor_sources": list(self.anchor_sources),
            "batch_sha256": self.batch_sha256,
        }
        if meta:
            card["meta"] = meta
        if progress_baseline is not None:
            from hflash.bench.progress import ProgressObservation, score_progress_run

            if progress_observations is not None:
                p_obs = progress_observations
            else:
                p_obs = [
                    ProgressObservation(unit_id=u.unit_id, cost=float(j[idx]))
                    for idx, u in enumerate(progress_baseline.units)
                    if idx < j.size
                ]
            card["progress_ruler"] = score_progress_run(
                progress_baseline,
                p_obs,
                candidate_name=controller or "candidate",
                n_bootstrap=n_bootstrap,
            )
        # Verify strict JSON compatibility immediately
        _assert_all_finite(card)
        return card
