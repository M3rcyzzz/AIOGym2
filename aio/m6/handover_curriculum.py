"""Generalized Independent Partial-Prior Handover & Continuous Mixed-Scale Curriculum (M.6.3).

Addresses `#591` (`16:06 CST`) directly:
  "先让训练覆盖方向、连边各自部分已知，规模连续变化，有关和无关回路混在一起。别只补一道 48 路题。"

Two self-contained building blocks (zero conflicts with `aio/m6/trainer.py`):
  1. `apply_generalized_prior_mask(obs, mode, rng)`:
     Decouples `gain_sign` (direction) disclosure independently from `pairing` (connectivity)
     disclosure across 5 modes:
       - `full`: both `gain_sign` and `pairing` (and `pair_sign` if present) disclosed.
       - `sign_only`: U1-family — `gain_sign` full or partial, `pairing = 0` (`pair_sign` removed).
       - `pair_only`: `pairing` full or partial, `gain_sign = 0` (`pair_sign` removed).
       - `partial_both`: independent Bernoulli masks on `gain_sign` and `pairing` (30%–70% default),
         so all 4 local prior quadrants (`both`, `sign_only`, `pair_only`, `neither`) coexist inside
         the same plant.
       - `none`: U2/blind — both `gain_sign = 0` and `pairing = 0` (`pair_sign` removed).
     Guarantees zero leakage across all public obs fields and exact shape/dtype/device parity with
     `aio.m6.trainer._mask_obs_by_prior`.

  2. `sample_continuous_mixed_scale_spec(rng, max_loops=48, ..., long_delay_pid_prob=0.0)`
     (+ `build_continuous_mixed_scale_batch`):
     Samples continuous total loop/CV scales `N in [2..max_loops]` (every integer covered, not just
     `{4, 8, 12, 24}`), mixing BOTH independent decoupled `1x1` loops AND multi-variable coupled
     sub-blocks (`2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `8x4`, `12x5`) inside the same permuted plant.
     Optionally routes a fraction `long_delay_pid_prob` (default `0.0` for exact bit-for-bit OFF-parity)
     to long-deadtime PID-confounded handover packs.

  3. `build_long_delay_pid_handover_pack(...)` & `sample_long_delay_pid_handover_pack(...)`:
     Opt-in Phase 1 / Phase 2 curriculum adapters over `hflash.plants.long_delay_handover`
     (`tau_d in [12, 48]`, RHP inverse response, and closed-loop incumbent PI/PID causal-inversion
     prehistory across `1x1..48x48`), enforcing strict `[10_000_000, 799_999_999]` train seed bounds
     and applying episode-consistent 5-mode prior masks with Art. 3 `ora_eligible` anti-leak flags.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import torch

PriorMode = Literal["full", "sign_only", "pair_only", "partial_both", "none"]
PackKind = Literal["independent_only", "mixed_coupled_and_independent", "multi_coupled", "coupled_only"]

GENERALIZED_PRIOR_MODES: tuple[PriorMode, ...] = (
    "full",
    "sign_only",
    "pair_only",
    "partial_both",
    "none",
)

DEFAULT_PRIOR_MODE_WEIGHTS: dict[PriorMode, float] = {
    "full": 0.20,
    "sign_only": 0.20,
    "pair_only": 0.15,
    "partial_both": 0.25,
    "none": 0.20,
}

DEFAULT_PARTIAL_PROB_RANGE: tuple[float, float] = (0.30, 0.70)

# Strict training seed band [10_000_000, 799_999_999] inclusive (aligned with M4/M5/RLOO-v2 seed guards).
HANDOVER_TRAIN_SEED_MIN: int = 10_000_000
HANDOVER_TRAIN_SEED_MAX: int = 799_999_999

# Opt-in long-deadtime PID-confounded handover routing probability (strict 0.0 OFF-parity by default).
DEFAULT_LONG_DELAY_PID_PROB: float = 0.0

# Canonical multi-scale shapes (n_cv, n_mv) for long-deadtime PID-confounded handover packs (1x1..48x48).
LONG_DELAY_PID_HANDOVER_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (4, 3),
    (8, 4),
    (12, 5),
    (24, 10),
    (48, 20),
    (48, 48),
)

# Canonical coupled MIMO sub-block shapes (ncv, nmv) covering 2x2, 4x3, 8x4, 12x5 plus natural intermediates.
CONTINUOUS_COUPLED_BLOCK_SHAPES: tuple[tuple[int, int], ...] = (
    (2, 2),
    (3, 2),
    (3, 3),
    (4, 3),
    (4, 4),
    (8, 4),
    (12, 5),
)

# Priority weights giving strong representation to canonical (2,2), (4,3), (8,4), (12,5) blocks.
_COUPLED_SHAPE_WEIGHTS: dict[tuple[int, int], float] = {
    (2, 2): 2.0,
    (3, 2): 1.0,
    (3, 3): 1.0,
    (4, 3): 2.0,
    (4, 4): 1.0,
    (8, 4): 2.0,
    (12, 5): 2.0,
}

_COUPLED_BLOCK_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "constraint_conflict_cascade",
    "boundary_park",
    "long_delay_rhp",
    "grade_transition",
    "periodic_disturbance",
    "strong_nonlinear",
)

_INDEP_LOOP_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "boundary_park",
    "long_delay_rhp",
    "grade_transition",
    "periodic_disturbance",
    "strong_nonlinear",
)


@dataclass(frozen=True)
class PriorDisclosureMask:
    """Reusable episode-consistent independent `(sign_mask, pair_mask)` disclosure masks."""

    mode: PriorMode
    sign_mask: torch.Tensor  # (..., M) bool
    pair_mask: torch.Tensor  # (..., C, M) bool
    sign_prob: float
    pair_prob: float


@dataclass(frozen=True)
class SubBlockSpec:
    """One subsystem block inside a continuous mixed-scale plant pack."""

    kind: Literal["independent_1x1", "coupled_mimo"]
    ncv: int
    nmv: int
    family: str


@dataclass(frozen=True)
class ContinuousMixedScaleSpec:
    """Continuous-scale (`N in [min_loops..max_loops]`) mixed coupled + decoupled plant pack spec."""

    n_loops: int
    total_cv: int
    total_mv: int
    pack_kind: PackKind
    blocks: tuple[SubBlockSpec, ...]
    coupled_shapes: tuple[tuple[int, int], ...]
    n_independent: int
    prior_mode: PriorMode
    sign_prob: float
    pair_prob: float
    zone_cv_fraction: float
    permute_slots: bool = True
    long_delay_pid: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_loops": int(self.n_loops),
            "total_cv": int(self.total_cv),
            "total_mv": int(self.total_mv),
            "pack_kind": str(self.pack_kind),
            "blocks": [asdict(b) for b in self.blocks],
            "coupled_shapes": [list(s) for s in self.coupled_shapes],
            "n_independent": int(self.n_independent),
            "prior_mode": str(self.prior_mode),
            "sign_prob": float(self.sign_prob),
            "pair_prob": float(self.pair_prob),
            "zone_cv_fraction": float(self.zone_cv_fraction),
            "permute_slots": bool(self.permute_slots),
        }
        if self.long_delay_pid:
            out["long_delay_pid"] = True
        return out


def _to_py_rng(rng: Any) -> random.Random:
    """Convert `random.Random`, `np.random.Generator`/`RandomState`, `torch.Generator`, `int`, or `None` to `random.Random`."""
    if rng is None:
        return random.Random()
    if isinstance(rng, random.Random):
        return rng
    if isinstance(rng, int) and not isinstance(rng, bool):
        return random.Random(int(rng))
    if isinstance(rng, torch.Generator):
        seed_val = int(torch.randint(0, 2**31 - 1, (1,), generator=rng).item())
        return random.Random(seed_val)
    if hasattr(rng, "integers"):
        # numpy.random.Generator
        return random.Random(int(rng.integers(0, 2**31 - 1)))
    if hasattr(rng, "randint"):
        # numpy.random.RandomState or compatible
        return random.Random(int(rng.randint(0, 2**31 - 1)))
    raise TypeError(
        f"Unsupported rng type {type(rng).__name__}; expected random.Random, np.random.Generator, torch.Generator, int, or None"
    )


def _draw_torch_bernoulli(
    shape: tuple[int, ...],
    prob: float,
    py_rng: random.Random,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Sample a reproducible bool Bernoulli mask without mutating PyTorch's global RNG state."""
    p = float(prob)
    if p <= 0.0:
        return torch.zeros(shape, device=device, dtype=torch.bool)
    if p >= 1.0:
        return torch.ones(shape, device=device, dtype=torch.bool)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(py_rng.randrange(0, 2**63 - 1))
    u = torch.rand(shape, generator=gen, device="cpu", dtype=torch.float32)
    return (u < p).to(device=device)


def _weighted_choice(py_rng: random.Random, items: Sequence[Any], weights: Sequence[float]) -> Any:
    total = float(sum(max(0.0, float(w)) for w in weights))
    if total <= 0.0:
        return items[py_rng.randrange(len(items))]
    r = py_rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += max(0.0, float(w))
        if r <= acc:
            return item
    return items[-1]


def _validate_mode(mode: str) -> PriorMode:
    m = str(mode).strip()
    if m not in GENERALIZED_PRIOR_MODES:
        raise ValueError(f"Unsupported prior mode={mode!r}; expected one of {GENERALIZED_PRIOR_MODES}")
    return m  # type: ignore[return-value]


def _validate_prob(val: Optional[float], name: str) -> Optional[float]:
    if val is None:
        return None
    p = float(val)
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be finite in [0.0, 1.0], got {val!r}")
    return p


def _validate_required_prob(val: float, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {val!r}")
    p = float(val)
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be finite in [0.0, 1.0], got {val!r}")
    return p


def _splitmix64_seed(*parts: Any) -> int:
    """Deterministic cross-process 63-bit SplitMix64 seed derivation (independent of PYTHONHASHSEED/global RNG)."""
    mask = (1 << 64) - 1
    acc = 0x243F6A8885A308D3
    for p in parts:
        if isinstance(p, str):
            val = 0xCBF29CE484222325
            for b in p.encode("utf-8"):
                val = ((val ^ b) * 0x100000001B3) & mask
        else:
            val = int(p) & mask
        z = (acc ^ ((val + 0x9E3779B97F4A7C15) & mask)) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        acc = (z ^ (z >> 31)) & mask
    return int(acc & ((1 << 63) - 1))


def assert_handover_train_seed(seed: int, *, context: str = "seed") -> int:
    """Enforce strict training seed isolation `[10_000_000, 799_999_999]` inclusive."""
    if isinstance(seed, bool):
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: handover training {context} must be an integer, got {seed!r}")
    try:
        s = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: handover training {context} must be an integer, got {seed!r}") from exc
    if isinstance(seed, float) and float(s) != seed:
        raise ValueError(f"ZERO-LEAKAGE VIOLATION: handover training {context} must be an integer, got {seed!r}")
    if not (HANDOVER_TRAIN_SEED_MIN <= s <= HANDOVER_TRAIN_SEED_MAX):
        raise ValueError(
            f"ZERO-LEAKAGE VIOLATION: handover training {context} must lie in "
            f"[{HANDOVER_TRAIN_SEED_MIN}, {HANDOVER_TRAIN_SEED_MAX}] inclusive, got {s}"
        )
    return s


def should_sample_long_delay_pid(
    rng: Any = None,
    *,
    long_delay_pid_prob: float = DEFAULT_LONG_DELAY_PID_PROB,
) -> bool:
    """Decide whether to route a handover draw to long-deadtime PID-confounded plants.

    Guarantees exact `0.0` OFF-parity: when `long_delay_pid_prob == 0.0`, returns `False`
    immediately without consuming any state from `rng`.
    """
    p = _validate_required_prob(long_delay_pid_prob, "long_delay_pid_prob")
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    return bool(_to_py_rng(rng).random() < p)


def _as_tensor_preserve(val: Any, *, default_device: torch.device, default_dtype: torch.dtype) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val
    return torch.as_tensor(val, device=default_device, dtype=default_dtype)


def _mask_prior_tensor(val: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
    """Zero-mask `val` to exact IEEE 754 `+0.0` (`signbit == False`) wherever `keep_mask` is False.

    Avoids `val * mask.to(dtype)` which turns negative floats into IEEE 754 `-0.0` (`signbit == True`),
    and sanitizes any pre-existing `-0.0` entries to `+0.0` with zero host synchronization.
    """
    zero = torch.zeros_like(val)
    out = torch.where(keep_mask, val, zero)
    return torch.where(out == 0, zero, out)


def _ensure_nonempty_per_sample(
    mask: torch.Tensor,
    eligible: torch.Tensor,
    *,
    event_dims: int,
    py_rng: random.Random,
) -> torch.Tensor:
    """Ensure every leading sample with any eligible True entry keeps at least one True entry in `mask`."""
    lead_shape = mask.shape[:-event_dims]
    ev_shape = mask.shape[-event_dims:]
    ev_numel = 1
    for d in ev_shape:
        ev_numel *= int(d)
    if ev_numel == 0:
        return mask
    lead_numel = 1
    for d in lead_shape:
        lead_numel *= int(d)
    m_flat = mask.reshape(lead_numel, ev_numel)
    e_flat = eligible.reshape(lead_numel, ev_numel)
    has_elig = e_flat.any(dim=1)
    has_kept = (m_flat & e_flat).any(dim=1)
    need = has_elig & (~has_kept)
    if not bool(need.any().item()):
        return mask
    out = m_flat.clone()
    for row_i in torch.nonzero(need, as_tuple=False).reshape(-1).tolist():
        cands = torch.nonzero(e_flat[row_i], as_tuple=False).reshape(-1).tolist()
        pick = cands[py_rng.randrange(len(cands))]
        out[row_i, pick] = True
    return out.reshape(mask.shape)


def sample_generalized_prior_mode(
    rng: Any = None,
    *,
    weights: Optional[Mapping[str, float]] = None,
) -> PriorMode:
    """Sample one generalized handover prior mode from `{full, sign_only, pair_only, partial_both, none}`."""
    py_rng = _to_py_rng(rng)
    w_map = DEFAULT_PRIOR_MODE_WEIGHTS if weights is None else weights
    ws = [float(w_map.get(m, 0.0)) for m in GENERALIZED_PRIOR_MODES]
    return _weighted_choice(py_rng, GENERALIZED_PRIOR_MODES, ws)


def _sample_mode_probs(
    mode: PriorMode,
    py_rng: random.Random,
    *,
    sign_prob: Optional[float] = None,
    pair_prob: Optional[float] = None,
    partial_prob_range: tuple[float, float] = DEFAULT_PARTIAL_PROB_RANGE,
) -> tuple[float, float]:
    lo_p, hi_p = float(partial_prob_range[0]), float(partial_prob_range[1])
    if not (0.0 <= lo_p <= hi_p <= 1.0):
        raise ValueError(f"partial_prob_range must satisfy 0 <= lo <= hi <= 1, got {partial_prob_range!r}")
    sp_in = _validate_prob(sign_prob, "sign_prob")
    pp_in = _validate_prob(pair_prob, "pair_prob")

    if mode == "full":
        return 1.0, 1.0
    if mode == "none":
        return 0.0, 0.0
    if mode == "sign_only":
        if sp_in is not None:
            return sp_in, 0.0
        # 50% pure U1 (100% gain_sign known, pairing=0), 50% partial U1 (30%-70% gain_sign known, pairing=0)
        p_s = 1.0 if (py_rng.random() < 0.5) else py_rng.uniform(lo_p, hi_p)
        return p_s, 0.0
    if mode == "pair_only":
        if pp_in is not None:
            return 0.0, pp_in
        # 50% full connectivity known (gain_sign=0), 50% partial connectivity known (gain_sign=0)
        p_p = 1.0 if (py_rng.random() < 0.5) else py_rng.uniform(lo_p, hi_p)
        return 0.0, p_p
    # partial_both: independent disclosure probabilities for direction and connectivity
    p_s = sp_in if sp_in is not None else py_rng.uniform(lo_p, hi_p)
    p_p = pp_in if pp_in is not None else py_rng.uniform(lo_p, hi_p)
    return p_s, p_p


def sample_prior_disclosure_mask(
    obs: Mapping[str, Any],
    mode: str,
    rng: Any = None,
    *,
    sign_prob: Optional[float] = None,
    pair_prob: Optional[float] = None,
    partial_prob_range: tuple[float, float] = DEFAULT_PARTIAL_PROB_RANGE,
) -> PriorDisclosureMask:
    """Sample independent `(sign_mask, pair_mask)` matching `obs['gain_sign']` and `obs['pairing']` shapes/devices.

    Call once at episode handover (`k=0`) and pass the returned `PriorDisclosureMask` via `mask=...` to
    `apply_generalized_prior_mask` on every subsequent tick for time-consistent episode rollouts.
    """
    m = _validate_mode(mode)
    py_rng = _to_py_rng(rng)

    p_ref = obs["pairing"]
    gs_ref = obs["gain_sign"]
    p_dev = p_ref.device if isinstance(p_ref, torch.Tensor) else torch.device("cpu")
    p_dt = p_ref.dtype if isinstance(p_ref, torch.Tensor) else torch.float32
    gs_dev = gs_ref.device if isinstance(gs_ref, torch.Tensor) else p_dev
    gs_dt = gs_ref.dtype if isinstance(gs_ref, torch.Tensor) else p_dt

    p_t = _as_tensor_preserve(p_ref, default_device=p_dev, default_dtype=p_dt)
    gs_t = _as_tensor_preserve(gs_ref, default_device=gs_dev, default_dtype=gs_dt)

    if p_t.ndim < 2:
        raise ValueError(f"obs['pairing'] must have ndim >= 2 (..., C, M), got shape {tuple(p_t.shape)}")
    if gs_t.ndim < 1 or gs_t.shape[-1] != p_t.shape[-1]:
        raise ValueError(
            f"obs['gain_sign'] shape {tuple(gs_t.shape)} incompatible with obs['pairing'] shape {tuple(p_t.shape)}"
        )

    p_s, p_p = _sample_mode_probs(
        m,
        py_rng,
        sign_prob=sign_prob,
        pair_prob=pair_prob,
        partial_prob_range=partial_prob_range,
    )

    sign_mask = _draw_torch_bernoulli(tuple(gs_t.shape), p_s, py_rng, device=gs_t.device)
    pair_mask = _draw_torch_bernoulli(tuple(p_t.shape), p_p, py_rng, device=p_t.device)

    # For default (non-explicit-prob) partial draws on `sign_only` / `pair_only` / `partial_both`, avoid
    # silently collapsing an entire unit into `none` when nonzero prior entries exist in `obs`.
    if m == "sign_only" and sign_prob is None and p_s > 0.0:
        sign_mask = _ensure_nonempty_per_sample(sign_mask, gs_t.abs() > 0.5, event_dims=1, py_rng=py_rng)
    elif m == "pair_only" and pair_prob is None and p_p > 0.0:
        pair_mask = _ensure_nonempty_per_sample(pair_mask, p_t.abs() > 0.5, event_dims=2, py_rng=py_rng)
    elif m == "partial_both":
        if sign_prob is None and p_s > 0.0:
            sign_mask = _ensure_nonempty_per_sample(sign_mask, gs_t.abs() > 0.5, event_dims=1, py_rng=py_rng)
        if pair_prob is None and p_p > 0.0:
            pair_mask = _ensure_nonempty_per_sample(pair_mask, p_t.abs() > 0.5, event_dims=2, py_rng=py_rng)

    return PriorDisclosureMask(
        mode=m,
        sign_mask=sign_mask,
        pair_mask=pair_mask,
        sign_prob=float(p_s),
        pair_prob=float(p_p),
    )


def apply_generalized_prior_mask(
    obs: Mapping[str, Any],
    mode: str,
    rng: Any = None,
    *,
    mask: Optional[PriorDisclosureMask] = None,
    sign_prob: Optional[float] = None,
    pair_prob: Optional[float] = None,
    partial_prob_range: tuple[float, float] = DEFAULT_PARTIAL_PROB_RANGE,
    return_mask: bool = False,
) -> Union[dict[str, Any], tuple[dict[str, Any], PriorDisclosureMask]]:
    """Apply generalized independent direction (`gain_sign`) & connectivity (`pairing`) masking to public `obs`.

    Modes:
      - `full`: preserves `pairing`, `gain_sign`, and `pair_sign` intact (shallow copy, zero mutation).
      - `sign_only`: U1-family — masks `gain_sign` (full or partial), zeros `pairing`, removes `pair_sign`.
      - `pair_only`: masks `pairing` (full or partial), zeros `gain_sign`, removes `pair_sign`.
      - `partial_both`: independently masks `gain_sign` and `pairing` with random Bernoulli masks; if
        `pair_sign` is present, masks it by `pair_mask & sign_mask` so neither sign nor connectivity leaks.
      - `none`: U2/blind — zeros both `pairing` and `gain_sign` and removes `pair_sign`.

    Guaranteed zero leakage, zero input mutation, and exact shape/dtype/device parity with `_mask_obs_by_prior`.
    """
    m = _validate_mode(mode)
    if mask is not None:
        if mask.mode != m:
            raise ValueError(f"Pre-sampled mask.mode={mask.mode!r} does not match requested mode={m!r}")
        disc = mask
    else:
        disc = sample_prior_disclosure_mask(
            obs,
            m,
            rng,
            sign_prob=sign_prob,
            pair_prob=pair_prob,
            partial_prob_range=partial_prob_range,
        )

    out = dict(obs)
    if m == "full":
        return (out, disc) if return_mask else out

    p_ref = obs["pairing"]
    gs_ref = obs["gain_sign"]
    p_dev = p_ref.device if isinstance(p_ref, torch.Tensor) else torch.device("cpu")
    p_dt = p_ref.dtype if isinstance(p_ref, torch.Tensor) else torch.float32
    gs_dev = gs_ref.device if isinstance(gs_ref, torch.Tensor) else p_dev
    gs_dt = gs_ref.dtype if isinstance(gs_ref, torch.Tensor) else p_dt

    p_t = _as_tensor_preserve(p_ref, default_device=p_dev, default_dtype=p_dt)
    gs_t = _as_tensor_preserve(gs_ref, default_device=gs_dev, default_dtype=gs_dt)

    if m == "none":
        out["pairing"] = torch.zeros_like(p_t)
        out["gain_sign"] = torch.zeros_like(gs_t)
        out.pop("pair_sign", None)
        return (out, disc) if return_mask else out

    sm = disc.sign_mask.to(device=gs_t.device, dtype=torch.bool)
    pm = disc.pair_mask.to(device=p_t.device, dtype=torch.bool)
    if tuple(sm.shape) != tuple(gs_t.shape):
        raise ValueError(f"sign_mask shape {tuple(sm.shape)} != obs['gain_sign'] shape {tuple(gs_t.shape)}")
    if tuple(pm.shape) != tuple(p_t.shape):
        raise ValueError(f"pair_mask shape {tuple(pm.shape)} != obs['pairing'] shape {tuple(p_t.shape)}")

    if m == "sign_only":
        out["pairing"] = torch.zeros_like(p_t)
        out["gain_sign"] = _mask_prior_tensor(gs_t, sm)
        out.pop("pair_sign", None)
        return (out, disc) if return_mask else out

    if m == "pair_only":
        out["pairing"] = _mask_prior_tensor(p_t, pm)
        out["gain_sign"] = torch.zeros_like(gs_t)
        # Drop `pair_sign` so gain signs CANNOT leak through signed 2D edges when gain_sign is masked!
        out.pop("pair_sign", None)
        return (out, disc) if return_mask else out

    # m == "partial_both"
    out["pairing"] = _mask_prior_tensor(p_t, pm)
    out["gain_sign"] = _mask_prior_tensor(gs_t, sm)
    if out.get("pair_sign") is not None:
        ps_ref = out["pair_sign"]
        ps_dev = ps_ref.device if isinstance(ps_ref, torch.Tensor) else p_dev
        ps_dt = ps_ref.dtype if isinstance(ps_ref, torch.Tensor) else p_dt
        ps_t = _as_tensor_preserve(ps_ref, default_device=ps_dev, default_dtype=ps_dt)
        sm_edge = sm.to(device=ps_t.device).unsqueeze(-2)  # (..., 1, M) broadcasts onto (..., C, M)
        joint_m = pm.to(device=ps_t.device) & sm_edge
        if bool(joint_m.any().item()):
            out["pair_sign"] = _mask_prior_tensor(ps_t, joint_m)
        else:
            out.pop("pair_sign", None)
    return (out, disc) if return_mask else out


def _sample_continuous_loop_count(py_rng: random.Random, min_loops: int, max_loops: int) -> int:
    """Sample continuous integer loop count `N in [min_loops..max_loops]` (70% uniform + 30% log-uniform)."""
    if min_loops == max_loops:
        return int(min_loops)
    if py_rng.random() < 0.70:
        return int(py_rng.randint(min_loops, max_loops))
    lo_l = math.log(float(min_loops))
    hi_l = math.log(float(max_loops))
    val = int(round(math.exp(py_rng.uniform(lo_l, hi_l))))
    return max(min_loops, min(max_loops, val))


def sample_continuous_mixed_scale_spec(
    rng: Any = None,
    max_loops: int = 48,
    *,
    min_loops: int = 2,
    coupled_shapes: Optional[Sequence[tuple[int, int]]] = None,
    prior_mode: Optional[str] = None,
    prior_weights: Optional[Mapping[str, float]] = None,
    long_delay_pid_prob: float = DEFAULT_LONG_DELAY_PID_PROB,
) -> ContinuousMixedScaleSpec:
    """Sample a continuous-scale (`N in [min_loops..max_loops]`) plant pack mixing coupled + decoupled subsystems.

    Honors `#591` (`16:06 CST`):
      - Continuous total CV/loop scale `N in [2..max_loops]` (every integer covered, not only `{4, 8, 12, 24}`).
      - Mixes BOTH independent decoupled `1x1` loops AND multi-variable coupled MIMO sub-blocks
        (`2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `8x4`, `12x5`) inside the same permuted plant pack.
      - Pairs every sampled plant pack with an independently sampled generalized handover prior mode
        (`full`, `sign_only`, `pair_only`, `partial_both`, `none`) and target disclosure rates.
      - Opt-in `long_delay_pid_prob` (default `0.0`): marks a fraction of sampled specs with
        `long_delay_pid=True` for long-deadtime PID-confounded handover routing while consuming
        ZERO RNG state when `0.0` (exact OFF-parity).
    """
    ld_prob = _validate_required_prob(long_delay_pid_prob, "long_delay_pid_prob")
    lo_n = int(min_loops)
    hi_n = int(max_loops)
    if lo_n < 2:
        raise ValueError(f"min_loops must be >= 2, got {min_loops}")
    if hi_n < lo_n:
        raise ValueError(f"max_loops={max_loops} must be >= min_loops={min_loops}")

    shapes_pool: tuple[tuple[int, int], ...] = (
        CONTINUOUS_COUPLED_BLOCK_SHAPES
        if coupled_shapes is None
        else tuple((int(c), int(m)) for c, m in coupled_shapes)
    )
    if not shapes_pool:
        raise ValueError("coupled_shapes must be non-empty")
    for c_b, m_b in shapes_pool:
        if c_b < 2 or m_b < 2 or m_b > c_b:
            raise ValueError(f"Invalid coupled block shape ({c_b}, {m_b}); expected 2 <= nmv <= ncv")

    py_rng = _to_py_rng(rng)
    n_loops = _sample_continuous_loop_count(py_rng, lo_n, hi_n)

    # Choose pack composition regime
    min_cpl_c = min(c for c, _ in shapes_pool)
    can_mixed = n_loops >= (min_cpl_c + 1)
    can_multi_cpl = n_loops >= (2 * min_cpl_c)

    if not can_mixed:
        # e.g. N == 2 with min_cpl_c == 2: 50% 2x(1x1) decoupled, 50% single 2x2 coupled
        exact_fit = [s for s in shapes_pool if s[0] == n_loops]
        if exact_fit and py_rng.random() < 0.50:
            pack_kind: PackKind = "coupled_only"
        else:
            pack_kind = "independent_only"
    else:
        regimes: list[PackKind] = ["independent_only", "mixed_coupled_and_independent"]
        r_weights: list[float] = [0.25, 0.65]
        if can_multi_cpl:
            regimes.append("multi_coupled")
            r_weights.append(0.10)
        pack_kind = _weighted_choice(py_rng, regimes, r_weights)

    blocks: list[SubBlockSpec] = []
    if pack_kind == "independent_only":
        for _ in range(n_loops):
            fam = _INDEP_LOOP_FAMILIES[py_rng.randrange(len(_INDEP_LOOP_FAMILIES))]
            blocks.append(SubBlockSpec(kind="independent_1x1", ncv=1, nmv=1, family=fam))
    elif pack_kind == "coupled_only":
        exact_fit = [s for s in shapes_pool if s[0] == n_loops]
        c_b, m_b = exact_fit[py_rng.randrange(len(exact_fit))]
        fam = _COUPLED_BLOCK_FAMILIES[py_rng.randrange(len(_COUPLED_BLOCK_FAMILIES))]
        blocks.append(SubBlockSpec(kind="coupled_mimo", ncv=c_b, nmv=m_b, family=fam))
    elif pack_kind == "mixed_coupled_and_independent":
        # Reserve at least 1 independent loop (up to ~75% of N) so coupled & decoupled loops coexist side-by-side!
        max_cpl_budget = n_loops - 1
        min_cpl_budget = min(max_cpl_budget, min_cpl_c)
        target_cpl_budget = py_rng.randint(min_cpl_budget, max_cpl_budget)
        # Pack 1..3 coupled sub-blocks within `target_cpl_budget`
        max_n_blocks = 1 if target_cpl_budget < 2 * min_cpl_c else (2 if target_cpl_budget < 12 else 3)
        target_n_blocks = py_rng.randint(1, max_n_blocks)
        used_cv = 0
        for _ in range(target_n_blocks):
            rem = target_cpl_budget - used_cv
            cands = [s for s in shapes_pool if s[0] <= rem]
            if not cands:
                break
            c_weights = [_COUPLED_SHAPE_WEIGHTS.get(s, 1.0) for s in cands]
            c_b, m_b = _weighted_choice(py_rng, cands, c_weights)
            fam = _COUPLED_BLOCK_FAMILIES[py_rng.randrange(len(_COUPLED_BLOCK_FAMILIES))]
            blocks.append(SubBlockSpec(kind="coupled_mimo", ncv=c_b, nmv=m_b, family=fam))
            used_cv += c_b
        n_indep = n_loops - used_cv
        assert n_indep >= 1
        for _ in range(n_indep):
            fam = _INDEP_LOOP_FAMILIES[py_rng.randrange(len(_INDEP_LOOP_FAMILIES))]
            blocks.append(SubBlockSpec(kind="independent_1x1", ncv=1, nmv=1, family=fam))
    else:
        # multi_coupled: pack >= 2 decoupled MIMO sub-blocks, filling any small remainder (< min_cpl_c) with 1x1 loops
        used_cv = 0
        while True:
            rem = n_loops - used_cv
            cands = [s for s in shapes_pool if s[0] <= rem]
            if not cands:
                break
            # Prefer shapes that leave either 0 or >= min_cpl_c when possible so we pack >= 2 coupled blocks cleanly
            if len(blocks) == 0:
                leave_room = [s for s in cands if (rem - s[0]) >= min_cpl_c]
                if leave_room:
                    cands = leave_room
            c_weights = [_COUPLED_SHAPE_WEIGHTS.get(s, 1.0) for s in cands]
            c_b, m_b = _weighted_choice(py_rng, cands, c_weights)
            fam = _COUPLED_BLOCK_FAMILIES[py_rng.randrange(len(_COUPLED_BLOCK_FAMILIES))]
            blocks.append(SubBlockSpec(kind="coupled_mimo", ncv=c_b, nmv=m_b, family=fam))
            used_cv += c_b
        for _ in range(n_loops - used_cv):
            fam = _INDEP_LOOP_FAMILIES[py_rng.randrange(len(_INDEP_LOOP_FAMILIES))]
            blocks.append(SubBlockSpec(kind="independent_1x1", ncv=1, nmv=1, family=fam))

    # Shuffle block order before stitching (in addition to CV/MV slot permutation)
    py_rng.shuffle(blocks)

    p_mode: PriorMode = (
        _validate_mode(prior_mode)
        if prior_mode is not None
        else sample_generalized_prior_mode(py_rng, weights=prior_weights)
    )
    p_s, p_p = _sample_mode_probs(p_mode, py_rng)

    n_indep_final = sum(1 for b in blocks if b.kind == "independent_1x1")
    coupled_shapes_out = tuple((b.ncv, b.nmv) for b in blocks if b.kind == "coupled_mimo")
    total_cv = sum(b.ncv for b in blocks)
    total_mv = sum(b.nmv for b in blocks)
    zone_frac = (py_rng.uniform(0.05, 0.25) if (n_indep_final >= 2 and py_rng.random() < 0.40) else 0.0)
    is_long_delay_pid = should_sample_long_delay_pid(py_rng, long_delay_pid_prob=ld_prob)

    return ContinuousMixedScaleSpec(
        n_loops=int(n_loops),
        total_cv=int(total_cv),
        total_mv=int(total_mv),
        pack_kind=pack_kind,
        blocks=tuple(blocks),
        coupled_shapes=coupled_shapes_out,
        n_independent=int(n_indep_final),
        prior_mode=p_mode,
        sign_prob=float(p_s),
        pair_prob=float(p_p),
        zone_cv_fraction=float(zone_frac),
        permute_slots=True,
        long_delay_pid=bool(is_long_delay_pid),
    )


def _perm_last_axis(x: torch.Tensor, perm: Optional[torch.Tensor]) -> torch.Tensor:
    """Gather along the last axis using a 1D `(K,)` or batched `(B, K)` permutation across `(B, ..., K)`."""
    if perm is None:
        return x
    idx = perm.to(device=x.device, dtype=torch.long)
    if idx.ndim == 1:
        return x.index_select(-1, idx)
    if idx.ndim == 2 and x.ndim >= 2 and int(idx.shape[0]) == int(x.shape[0]):
        while idx.ndim < x.ndim:
            idx = idx.unsqueeze(1)
        idx = idx.expand(*x.shape[:-1], idx.shape[-1])
        return torch.gather(x, -1, idx)
    while idx.ndim < x.ndim:
        idx = idx.unsqueeze(0)
    idx = idx.expand(*x.shape[:-1], idx.shape[-1])
    return torch.gather(x, -1, idx)


def _convert_prehistory_obs_to_physical(
    raw_pre_obs: Mapping[str, torch.Tensor],
    raw_prehistory_trace: Mapping[str, Any],
    batch: Any,
) -> dict[str, torch.Tensor]:
    """Convert stacked `(B, T_pre, ...)` normalized prehistory `Obs` to exact HFlash `physical` units.

    Matches `hflash.protocol.obs.build_obs(..., units='physical')` (and optional `batch.meta['phys_map']`
    affine scaling from `hflash.core.step._apply_phys_map_to_obs`) across every unit-bearing field and
    every prehistory tick, respecting `batch.row_perm` and `batch.mv_perm` slot order.
    """
    out: dict[str, torch.Tensor] = dict(raw_pre_obs)
    cv_ref = raw_pre_obs["cv_value"]
    mv_ref = raw_pre_obs["mv_pos"]
    B = int(cv_ref.shape[0])
    T_pre = int(cv_ref.shape[1])
    C = int(cv_ref.shape[2])
    M = int(mv_ref.shape[2])
    if T_pre == 0:
        return out

    dev = cv_ref.device
    cv_dt = cv_ref.dtype
    mv_dt = mv_ref.dtype

    seg0 = torch.zeros((B,), dtype=torch.long, device=dev)
    t0 = batch.task(seg0, 0)
    c = batch.c
    rperm = batch.row_perm
    mperm = batch.mv_perm

    # Canonical prehistory state trajectories `(B, T_pre + 1, ...)` -> tick `t_k in 0..T_pre - 1`
    y_tr = raw_prehistory_trace["y"].to(device=dev, dtype=cv_dt)
    tgt_tr = raw_prehistory_trace["target"].to(device=dev, dtype=cv_dt)
    u_tr = raw_prehistory_trace["u"].to(device=dev, dtype=mv_dt)
    mvm_c = c["mvm"].to(device=dev, dtype=mv_dt)

    y_cur = y_tr[:, :T_pre, :]
    y_prev = torch.cat((y_tr[:, :1, :], y_tr[:, : T_pre - 1, :]), dim=1)
    tgt_cur = tgt_tr[:, :T_pre, :]
    tgt_prev = torch.cat((tgt_tr[:, :1, :], tgt_tr[:, : T_pre - 1, :]), dim=1)
    u_cur = u_tr[:, :T_pre, :]
    u_prev = torch.cat((u_tr[:, :1, :] * mvm_c[:, None, :], u_tr[:, : T_pre - 1, :]), dim=1)

    y_pub = _perm_last_axis(y_cur, rperm)
    prev_y_pub = _perm_last_axis(y_prev, rperm)
    tgt_pub = _perm_last_axis(tgt_cur, rperm)
    prev_tgt_pub = _perm_last_axis(tgt_prev, rperm)
    u_pub = _perm_last_axis(u_cur, mperm)
    prev_u_pub = _perm_last_axis(u_prev, mperm)

    # Static physical task / instrument geometry (permuted to public slot order & broadcast across T_pre)
    lo_pub = _perm_last_axis(t0["plo"].to(device=dev, dtype=cv_dt), rperm)[:, None, :].expand(B, T_pre, C)
    hi_pub = _perm_last_axis(t0["phi"].to(device=dev, dtype=cv_dt), rperm)[:, None, :].expand(B, T_pre, C)
    scale_pub = _perm_last_axis(t0["scale"].to(device=dev, dtype=cv_dt), rperm)[:, None, :].expand(B, T_pre, C)
    tol_pub = _perm_last_axis(c["bandf"].to(device=dev, dtype=cv_dt).clamp_min(1e-12), rperm)[:, None, :].expand(
        B, T_pre, C
    )

    u_lo_c = t0["ulo"].to(device=dev, dtype=mv_dt)
    u_hi_c = t0["uhi"].to(device=dev, dtype=mv_dt)
    slew_c = c["slew"].to(device=dev, dtype=mv_dt)
    width_c = (u_hi_c - u_lo_c).clamp_min(0.0)
    floor_c = (slew_c / 64.0).clamp_min(1e-9)
    span_c = torch.where(width_c >= floor_c, width_c, floor_c)
    radius_c = width_c / span_c
    eff_slew_c = torch.minimum(slew_c, width_c)

    u_lo_pub = _perm_last_axis(u_lo_c, mperm)[:, None, :].expand(B, T_pre, M)
    u_hi_pub = _perm_last_axis(u_hi_c, mperm)[:, None, :].expand(B, T_pre, M)
    span_pub = _perm_last_axis(span_c, mperm)[:, None, :].expand(B, T_pre, M)
    radius_pub = _perm_last_axis(radius_c, mperm)[:, None, :].expand(B, T_pre, M)
    eff_slew_pub = _perm_last_axis(eff_slew_c, mperm)[:, None, :].expand(B, T_pre, M)
    slew_pub = _perm_last_axis(slew_c, mperm)[:, None, :].expand(B, T_pre, M)

    cm = raw_pre_obs["cv_mask"]
    known_bool = raw_pre_obs["cv_known"] > 0
    zero_cv = torch.zeros_like(cv_ref)
    mm = raw_pre_obs["mv_mask"]

    out["cv_value"] = torch.where(known_bool, y_pub, zero_cv) * cm
    out["cv_prev"] = torch.where(known_bool, prev_y_pub, zero_cv) * cm
    out["cv_target"] = tgt_pub * cm
    out["cv_prev_target"] = prev_tgt_pub * cm
    out["cv_lo"] = (lo_pub * cm).contiguous()
    out["cv_hi"] = (hi_pub * cm).contiguous()
    out["cv_band"] = (scale_pub * cm).contiguous()
    out["cv_tol"] = (tol_pub * cm).contiguous()
    out["cv_age"] = (raw_pre_obs["cv_age"] * raw_pre_obs["dt"].to(device=dev, dtype=cv_dt).unsqueeze(-1)) * cm

    out["mv_pos"] = u_pub * mm
    out["mv_prev_pos"] = prev_u_pub * mm
    out["mv_lo"] = (u_lo_pub * mm).contiguous()
    out["mv_hi"] = (u_hi_pub * mm).contiguous()
    out["mv_slew"] = (eff_slew_pub * mm).contiguous()
    out["mv_slew_nom"] = (slew_pub * mm).contiguous()

    if "mv_achieved" in raw_pre_obs and raw_pre_obs["mv_achieved"] is not None:
        if "mv_ach_known" in raw_pre_obs and raw_pre_obs["mv_ach_known"] is not None:
            ach_k = raw_pre_obs["mv_ach_known"] > 0.5
            inv_ach = (u_lo_pub + 0.5 * (raw_pre_obs["mv_achieved"] + radius_pub) * span_pub) * mm
            out["mv_achieved"] = torch.where(ach_k, inv_ach, out["mv_pos"])
        else:
            out["mv_achieved"] = out["mv_pos"].clone()
    if "mv_prev_achieved" in raw_pre_obs and raw_pre_obs["mv_prev_achieved"] is not None:
        if "mv_prev_ach_known" in raw_pre_obs and raw_pre_obs["mv_prev_ach_known"] is not None:
            pach_k = raw_pre_obs["mv_prev_ach_known"] > 0.5
            inv_pach = (u_lo_pub + 0.5 * (raw_pre_obs["mv_prev_achieved"] + radius_pub) * span_pub) * mm
            out["mv_prev_achieved"] = torch.where(pach_k, inv_pach, out["mv_prev_pos"])
        else:
            out["mv_prev_achieved"] = out["mv_prev_pos"].clone()

    # Optional mechanistic engineering affine map (matches `hflash.core.step._apply_phys_map_to_obs`)
    pm = batch.meta.get("phys_map") if isinstance(getattr(batch, "meta", None), Mapping) else None
    if pm is not None:
        cv_off = _perm_last_axis(pm["cv_offset"].to(device=dev, dtype=cv_dt), rperm)[:, None, :]
        cv_sc = _perm_last_axis(pm["cv_scale"].to(device=dev, dtype=cv_dt), rperm)[:, None, :]
        mv_off = _perm_last_axis(pm["mv_offset"].to(device=dev, dtype=mv_dt), mperm)[:, None, :]
        mv_sc = _perm_last_axis(pm["mv_scale"].to(device=dev, dtype=mv_dt), mperm)[:, None, :]

        out["cv_value"] = torch.where(known_bool, cv_off + out["cv_value"] * cv_sc, zero_cv) * cm
        out["cv_prev"] = torch.where(known_bool, cv_off + out["cv_prev"] * cv_sc, zero_cv) * cm
        out["cv_target"] = (cv_off + out["cv_target"] * cv_sc) * cm
        out["cv_prev_target"] = (cv_off + out["cv_prev_target"] * cv_sc) * cm
        out["cv_lo"] = (cv_off + out["cv_lo"] * cv_sc) * cm
        out["cv_hi"] = (cv_off + out["cv_hi"] * cv_sc) * cm
        out["cv_band"] = (out["cv_band"] * cv_sc) * cm
        out["cv_tol"] = (out["cv_tol"] * cv_sc) * cm

        out["mv_pos"] = (mv_off + out["mv_pos"] * mv_sc) * mm
        out["mv_prev_pos"] = (mv_off + out["mv_prev_pos"] * mv_sc) * mm
        out["mv_lo"] = (mv_off + out["mv_lo"] * mv_sc) * mm
        out["mv_hi"] = (mv_off + out["mv_hi"] * mv_sc) * mm
        out["mv_slew"] = (out["mv_slew"] * mv_sc) * mm
        if "mv_slew_nom" in out and out["mv_slew_nom"] is not None:
            out["mv_slew_nom"] = (out["mv_slew_nom"] * mv_sc) * mm
        if "mv_achieved" in out and out["mv_achieved"] is not None:
            out["mv_achieved"] = (mv_off + out["mv_achieved"] * mv_sc) * mm
        if "mv_prev_achieved" in out and out["mv_prev_achieved"] is not None:
            out["mv_prev_achieved"] = (mv_off + out["mv_prev_achieved"] * mv_sc) * mm

    return out


def build_long_delay_pid_handover_pack(
    seed: int,
    batch_size: int,
    n_cv: int,
    n_mv: int,
    *,
    prior_mode: str = "partial_both",
    delay_range: tuple[int, int] = (12, 48),
    rhp_prob: float = 0.45,
    prehistory_ticks: int = 96,
    incumbent_mode: str = "mixed_pi_pid",
    device: Union[str, torch.device] = "cpu",
    enforce_train_seed_band: bool = True,
    sign_prob: Optional[float] = None,
    pair_prob: Optional[float] = None,
    partial_prob_range: tuple[float, float] = DEFAULT_PARTIAL_PROB_RANGE,
    permute_slots: bool = False,
    post_handover_horizon: int = 720,
    dtype: torch.dtype = torch.float32,
    units: Literal["normalized", "physical"] = "normalized",
) -> dict[str, Any]:
    """Build a deterministic long-deadtime PID-confounded handover curriculum pack.

    Wraps `hflash.plants.long_delay_handover.make_long_delay_pid_handover_batch` with:
      - Strict `[10_000_000, 799_999_999]` train seed isolation when `enforce_train_seed_band=True`;
      - Episode-consistent 5-mode independent `(gain_sign, pairing)` prior masking applied to BOTH
        handover `obs0` (`k = 0`) AND every tick of `prehistory_trace['obs']` (zero leakage);
      - Strict Art. 3 anti-leak flags (`gain_sign_known`, `pairing_known`, `ora_eligible_u`, and
        batch-wide `ora_eligible` — strictly `False` whenever any unit has unknown `gain_sign` or
        hidden multi-CV `pairing` without unconfounded open-loop causal excitation, since incumbent
        PI/PID prehistory is closed-loop confounded rather than open-loop causal excitation).

    Returns a pack dictionary compatible with `handover_curriculum.py` and `M6Trainer` / `RLOOV2Trainer`.
    """
    if enforce_train_seed_band:
        env_seed = assert_handover_train_seed(seed, context="seed")
    else:
        if isinstance(seed, bool):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        env_seed = int(seed)
        if isinstance(seed, float) and float(env_seed) != seed:
            raise ValueError(f"seed must be an integer, got {seed!r}")

    mode = _validate_mode(prior_mode)
    B = int(batch_size)
    C = int(n_cv)
    M = int(n_mv)
    T_pre = int(prehistory_ticks)
    if units not in ("normalized", "physical"):
        raise ValueError(f"Unsupported units={units!r}; expected 'normalized' or 'physical'")

    from hflash.core.step import observe as hflash_observe
    from hflash.plants.long_delay_handover import make_long_delay_pid_handover_batch

    batch, state, raw_prehistory_trace, raw_meta = make_long_delay_pid_handover_batch(
        seed=env_seed,
        n_units=B,
        n_cv=C,
        n_mv=M,
        delay_range=delay_range,
        rhp_prob=rhp_prob,
        prehistory_ticks=T_pre,
        incumbent_mode=incumbent_mode,
        device=device,
        dtype=dtype,
        permute_slots=permute_slots,
        post_handover_horizon=post_handover_horizon,
    )

    obs0_raw = hflash_observe(batch, state, 0, units=units, unpaired=False)
    mask_rng = random.Random(_splitmix64_seed(env_seed, B, C, M, mode, "m63_ld_pid_prior_v1"))
    prior_mask = sample_prior_disclosure_mask(
        obs0_raw,
        mode,
        mask_rng,
        sign_prob=sign_prob,
        pair_prob=pair_prob,
        partial_prob_range=partial_prob_range,
    )
    obs0_masked = apply_generalized_prior_mask(obs0_raw, mode, mask=prior_mask)

    # Convert prehistory `obs` to `units` before masking so `prehistory_trace['obs']`, `obs0`, and
    # `public_spec` share one exact coordinate system across both `'normalized'` and `'physical'` modes.
    raw_pre_obs = raw_prehistory_trace["obs"]
    if units == "physical":
        raw_pre_obs = _convert_prehistory_obs_to_physical(raw_pre_obs, raw_prehistory_trace, batch)
    pre_disc_mask = PriorDisclosureMask(
        mode=prior_mask.mode,
        sign_mask=prior_mask.sign_mask.unsqueeze(1).expand(B, T_pre, M),
        pair_mask=prior_mask.pair_mask.unsqueeze(1).expand(B, T_pre, C, M),
        sign_prob=prior_mask.sign_prob,
        pair_prob=prior_mask.pair_prob,
    )
    masked_pre_obs = apply_generalized_prior_mask(raw_pre_obs, mode, mask=pre_disc_mask)
    prehistory_trace: dict[str, Any] = dict(raw_prehistory_trace)
    prehistory_trace["obs"] = masked_pre_obs

    # Exact Art. 3 anti-leak disclosure & Oracle eligibility flags:
    # Closed-loop incumbent PI/PID prehistory is causally confounded (lag-0 inversion), NOT unconfounded
    # open-loop causal excitation; therefore any unit with an unknown sign (or hidden multi-CV pairing
    # when C > 1) MUST remain ineligible for privileged ground-truth Oracle supervision.
    mv_active = obs0_raw["mv_mask"] > 0.5  # (B, M) bool
    cv_active = obs0_raw["cv_mask"] > 0.5  # (B, C) bool
    gain_sign_known = (obs0_masked["gain_sign"].abs() > 0.5) & mv_active  # (B, M) bool
    pairing_known = prior_mask.pair_mask.to(device=mv_active.device, dtype=torch.bool) & (
        cv_active[:, :, None] & mv_active[:, None, :]
    )  # (B, C, M) bool

    causal_excited_u = torch.zeros((B,), device=mv_active.device, dtype=torch.bool)
    unknown_sign_u = (mv_active & (~gain_sign_known)).any(dim=-1)
    if C > 1:
        pair_hidden_bm = (~pairing_known).any(dim=-2) & mv_active
        pair_hidden_u = pair_hidden_bm.any(dim=-1)
    else:
        pair_hidden_u = torch.zeros((B,), device=mv_active.device, dtype=torch.bool)

    blind_unexcited_u = (unknown_sign_u | pair_hidden_u) & (~causal_excited_u)
    ora_eligible_u = ~blind_unexcited_u  # (B,) bool
    ora_eligible = bool(ora_eligible_u.all().item())
    unpaired_spec = not bool(pairing_known.any().item())
    public_spec = batch.public_spec(units=units, unpaired=unpaired_spec, episode=0)

    domain = "hflash_long_delay_pid"
    family = f"long_delay_pid_{incumbent_mode}_n{C}x{M}"
    meta: dict[str, Any] = dict(raw_meta)
    meta.update(
        {
            "domain": domain,
            "family": family,
            "units": units,
            "prior_mode": mode,
            "sign_prob": float(prior_mask.sign_prob),
            "pair_prob": float(prior_mask.pair_prob),
            "gain_sign_known": gain_sign_known,
            "pairing_known": pairing_known,
            "gain_sign_known_frac": float(gain_sign_known.float().mean().item()),
            "pairing_known_frac": float(pairing_known.float().mean().item()),
            "causal_excited": causal_excited_u,
            "has_causal_excitation": False,
            "ora_eligible_u": ora_eligible_u,
            "ora_eligible": ora_eligible,
            "ora_eligible_frac": float(ora_eligible_u.float().mean().item()),
            "enforce_train_seed_band": bool(enforce_train_seed_band),
        }
    )

    return {
        "batch": batch,
        "state": state,
        "obs0": obs0_masked,
        "public_spec": public_spec,
        "units": units,
        "prior_mask": prior_mask,
        "prior_mode": mode,
        "prehistory_trace": prehistory_trace,
        "prehistory_steps": T_pre,
        "prehistory_mode": str(incumbent_mode),
        "gain_sign_known": gain_sign_known,
        "pairing_known": pairing_known,
        "causal_excited": causal_excited_u,
        "ora_eligible_u": ora_eligible_u,
        "ora_eligible": ora_eligible,
        "domain": domain,
        "family": family,
        "quiet": False,
        "wired": False,
        "env_seed": int(env_seed),
        "total_cv": C,
        "total_mv": M,
        "batch_size": B,
        "meta": meta,
    }


def sample_long_delay_pid_handover_pack(
    rng: Any = None,
    *,
    batch_size: int = 8,
    max_loops: int = 48,
    shapes: Optional[Sequence[tuple[int, int]]] = None,
    n_cv: Optional[int] = None,
    n_mv: Optional[int] = None,
    prior_mode: Optional[str] = None,
    prior_weights: Optional[Mapping[str, float]] = None,
    delay_range: tuple[int, int] = (12, 48),
    rhp_prob: float = 0.45,
    prehistory_ticks: int = 96,
    incumbent_mode: str = "mixed_pi_pid",
    device: Union[str, torch.device] = "cpu",
    seed: Optional[int] = None,
    enforce_train_seed_band: bool = True,
    sign_prob: Optional[float] = None,
    pair_prob: Optional[float] = None,
    partial_prob_range: tuple[float, float] = DEFAULT_PARTIAL_PROB_RANGE,
    permute_slots: bool = False,
    post_handover_horizon: int = 720,
    dtype: torch.dtype = torch.float32,
    units: Literal["normalized", "physical"] = "normalized",
) -> dict[str, Any]:
    """Sample a long-deadtime PID-confounded handover pack from the Phase 1 / Phase 2 curriculum.

    Deterministically samples `(n_cv, n_mv)` (from `1x1..max_loops`), generalized 5-mode `prior_mode`,
    and a strict training seed in `[10_000_000, 799_999_999]` (unless overridden), then delegates to
    `build_long_delay_pid_handover_pack`.
    """
    py_rng = _to_py_rng(rng)

    if (n_cv is not None) or (n_mv is not None):
        if n_cv is None or n_mv is None:
            raise ValueError(f"Must specify both n_cv and n_mv or neither, got n_cv={n_cv!r}, n_mv={n_mv!r}")
        sel_cv, sel_mv = int(n_cv), int(n_mv)
    else:
        max_n = int(max_loops)
        pool_raw = LONG_DELAY_PID_HANDOVER_SHAPES if shapes is None else tuple((int(c), int(m)) for c, m in shapes)
        pool = tuple((c, m) for c, m in pool_raw if 1 <= m <= c <= max_n)
        if not pool:
            raise ValueError(f"No valid (n_cv, n_mv) shapes <= max_loops={max_loops} in {pool_raw!r}")
        sel_cv, sel_mv = pool[py_rng.randrange(len(pool))]

    sel_mode: PriorMode = (
        _validate_mode(prior_mode)
        if prior_mode is not None
        else sample_generalized_prior_mode(py_rng, weights=prior_weights)
    )
    sel_seed = (
        py_rng.randint(HANDOVER_TRAIN_SEED_MIN, HANDOVER_TRAIN_SEED_MAX)
        if seed is None
        else seed
    )

    return build_long_delay_pid_handover_pack(
        sel_seed,
        batch_size,
        sel_cv,
        sel_mv,
        prior_mode=sel_mode,
        delay_range=delay_range,
        rhp_prob=rhp_prob,
        prehistory_ticks=prehistory_ticks,
        incumbent_mode=incumbent_mode,
        device=device,
        enforce_train_seed_band=enforce_train_seed_band,
        sign_prob=sign_prob,
        pair_prob=pair_prob,
        partial_prob_range=partial_prob_range,
        permute_slots=permute_slots,
        post_handover_horizon=post_handover_horizon,
        dtype=dtype,
        units=units,
    )


def build_continuous_mixed_scale_batch(
    spec: ContinuousMixedScaleSpec,
    *,
    batch_size: int = 1,
    steps: int = 64,
    prehistory_steps: int = 0,
    quiet: bool = False,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
    long_delay_pid_prob: float = DEFAULT_LONG_DELAY_PID_PROB,
    delay_range: tuple[int, int] = (12, 48),
    rhp_prob: float = 0.45,
    incumbent_mode: str = "mixed_pi_pid",
    enforce_train_seed_band: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build a runnable HFlash `(ProcessBatch, SimState, info)` realizing `ContinuousMixedScaleSpec`.

    Stitches all coupled MIMO sub-blocks and independent `1x1` loops block-diagonally with exact zero
    cross-subsystem gain leakage and full per-unit CV/MV permutation via `_stitch_linear_sub_batches`.
    When `spec.long_delay_pid` is `True` or opt-in `long_delay_pid_prob > 0.0` triggers (strict `0.0`
    OFF-parity), delegates cleanly to `build_long_delay_pid_handover_pack` and attaches the full
    masked `prehistory_trace`, `prior_mask`, `meta`, and anti-leak flags inside `info`.
    """
    ld_prob = _validate_required_prob(long_delay_pid_prob, "long_delay_pid_prob")
    use_ld_pid = bool(spec.long_delay_pid)
    if (not use_ld_pid) and ld_prob > 0.0 and (not bool(quiet)):
        route_rng = random.Random(_splitmix64_seed(int(seed), int(spec.total_cv), int(spec.total_mv), "m63_ld_pid_route_v1"))
        use_ld_pid = should_sample_long_delay_pid(route_rng, long_delay_pid_prob=ld_prob)

    if use_ld_pid:
        B_ld = max(1, int(batch_size))
        t_pre_ld = int(prehistory_steps) if int(prehistory_steps) > 0 else 96
        pack = build_long_delay_pid_handover_pack(
            seed=int(seed),
            batch_size=B_ld,
            n_cv=int(spec.total_cv),
            n_mv=int(spec.total_mv),
            prior_mode=str(spec.prior_mode),
            delay_range=delay_range,
            rhp_prob=rhp_prob,
            prehistory_ticks=t_pre_ld,
            incumbent_mode=incumbent_mode,
            device=device,
            enforce_train_seed_band=enforce_train_seed_band,
            permute_slots=bool(spec.permute_slots),
            post_handover_horizon=max(32, int(steps)),
        )
        info = {
            "spec": spec.to_dict(),
            "zone_loops": (),
            "total_cv": int(pack["total_cv"]),
            "total_mv": int(pack["total_mv"]),
            "long_delay_pid": True,
            "pack": pack,
            "obs0": pack["obs0"],
            "prior_mask": pack["prior_mask"],
            "prior_mode": pack["prior_mode"],
            "prehistory_trace": pack["prehistory_trace"],
            "gain_sign_known": pack["gain_sign_known"],
            "pairing_known": pack["pairing_known"],
            "ora_eligible": pack["ora_eligible"],
            "ora_eligible_u": pack["ora_eligible_u"],
            "meta": pack["meta"],
        }
        return pack["batch"], pack["state"], info
    from aio.m6.curriculum_defs import (
        _SEARCH_STITCH_LOOP_MIXTURE,
        _enforce_shared_resource_coupling,
        _mix_hash,
        _stitch_linear_sub_batches,
    )
    from hflash.core.types import DMAX, HORIZON
    from hflash.core.step import reset
    from hflash.plants import prior as PR

    B = max(1, int(batch_size))
    handover_tick = max(0, int(prehistory_steps))
    control_horizon = max(1, int(steps))
    total_h = handover_tick + control_horizon
    nseg_sub = 1 if quiet else 3
    ep_horizon = None if quiet else max(HORIZON, total_h + 32)
    env_seed = int(seed)

    sub_batches: list[Any] = []
    row_names: list[str] = []
    mv_names: list[str] = []
    indep_cv_indices: list[int] = []
    cv_cursor = 0

    # Batch-build independent 1x1 loops in one vectorized PR.build call for speed
    indep_blocks = [b for b in spec.blocks if b.kind == "independent_1x1"]
    indep_pool = None
    if indep_blocks:
        indep_pool = PR.build(
            B * len(indep_blocks),
            seed=int(_mix_hash(env_seed, spec.n_loops, "m63_cont_indep_v1") & 0x3FFFFFFF),
            dims=(1, 1, 0, 1),
            mixture=_SEARCH_STITCH_LOOP_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            nseg=nseg_sub,
            dmax=DMAX,
            permute_slots=False,
            quiet=bool(quiet),
            episode_horizon=ep_horizon,
            event_anchor_tick=(None if quiet else handover_tick),
            event_rollout_horizon=(None if quiet else control_horizon),
            event_phase_mode=("legacy" if quiet else "five_regime"),
        )

    indep_i = 0
    cpl_i = 0
    for blk in spec.blocks:
        if blk.kind == "independent_1x1":
            assert indep_pool is not None
            sb = indep_pool.select_units(range(indep_i * B, (indep_i + 1) * B))
            sub_batches.append(sb)
            row_names.append(f"indep{indep_i}_cv")
            mv_names.append(f"indep{indep_i}_mv")
            indep_cv_indices.append(cv_cursor)
            cv_cursor += 1
            indep_i += 1
        else:
            b_cpl_raw = PR.build(
                B,
                seed=int(_mix_hash(env_seed, cpl_i, blk.ncv, blk.nmv, "m63_cont_cpl_v1") & 0x3FFFFFFF),
                dims=(int(blk.ncv), int(blk.nmv), 0, 1),
                family=str(blk.family),
                device="cpu",
                dtype=torch.float32,
                nseg=nseg_sub,
                dmax=DMAX,
                permute_slots=False,
                quiet=bool(quiet),
                episode_horizon=ep_horizon,
                event_anchor_tick=(None if quiet else handover_tick),
                event_rollout_horizon=(None if quiet else control_horizon),
                event_phase_mode=("legacy" if quiet else "five_regime"),
            )
            # Enforce strong off-diagonal physical coupling on small shared-resource sub-blocks (<= 4x4);
            # larger MIMO sub-blocks (8x4, 12x5) retain natural prior.build multi-variable coupling.
            if blk.ncv <= 4 and blk.nmv <= 4:
                b_cpl = _enforce_shared_resource_coupling(
                    b_cpl_raw,
                    seed=env_seed + 1009 * (cpl_i + 1),
                    quiet=bool(quiet),
                    handover_tick=handover_tick,
                    control_horizon=control_horizon,
                )
            else:
                b_cpl = b_cpl_raw
            sub_batches.append(b_cpl)
            row_names.extend(f"cpl{cpl_i}_cv{r}" for r in range(blk.ncv))
            mv_names.extend(f"cpl{cpl_i}_mv{c}" for c in range(blk.nmv))
            cv_cursor += int(blk.ncv)
            cpl_i += 1

    zone_loops: list[int] = []
    if spec.zone_cv_fraction > 0.0 and len(indep_cv_indices) >= 2:
        rng_z = random.Random(int(_mix_hash(env_seed, spec.n_loops, "m63_cont_zone_v1")) & 0x7FFFFFFF)
        k_z = max(1, min(len(indep_cv_indices) - 1, int(round(spec.zone_cv_fraction * len(indep_cv_indices)))))
        zone_loops = sorted(rng_z.sample(indep_cv_indices, k=k_z))

    extra_meta: dict[str, Any] = {
        "m63_continuous_scale": True,
        "m63_spec": spec.to_dict(),
        "stitch_zone_loops": tuple(int(i) for i in zone_loops),
    }
    batch = _stitch_linear_sub_batches(
        sub_batches,
        seed=env_seed,
        quiet=bool(quiet),
        total_h=total_h,
        permute_slots=bool(spec.permute_slots),
        zone_loop_indices=zone_loops,
        row_names=row_names,
        mv_names=mv_names,
        extra_meta=extra_meta,
    )
    dev = torch.device(device)
    if dev.type != "cpu":
        batch = batch.to(dev)
    st0 = reset(batch, calm=bool(quiet))
    info = {
        "spec": spec.to_dict(),
        "zone_loops": tuple(int(i) for i in zone_loops),
        "total_cv": int(batch.ncv),
        "total_mv": int(batch.nmv),
    }
    return batch, st0, info


__all__ = [
    "CONTINUOUS_COUPLED_BLOCK_SHAPES",
    "ContinuousMixedScaleSpec",
    "DEFAULT_LONG_DELAY_PID_PROB",
    "DEFAULT_PARTIAL_PROB_RANGE",
    "DEFAULT_PRIOR_MODE_WEIGHTS",
    "GENERALIZED_PRIOR_MODES",
    "HANDOVER_TRAIN_SEED_MAX",
    "HANDOVER_TRAIN_SEED_MIN",
    "LONG_DELAY_PID_HANDOVER_SHAPES",
    "PackKind",
    "PriorDisclosureMask",
    "PriorMode",
    "SubBlockSpec",
    "apply_generalized_prior_mask",
    "assert_handover_train_seed",
    "build_continuous_mixed_scale_batch",
    "build_long_delay_pid_handover_pack",
    "sample_continuous_mixed_scale_spec",
    "sample_generalized_prior_mode",
    "sample_long_delay_pid_handover_pack",
    "sample_prior_disclosure_mask",
    "should_sample_long_delay_pid",
]
