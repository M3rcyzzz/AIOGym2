"""Pure-DEV v2 Extended 9-Track Unified 0-100 Scorer (`aio.m4.dev_v2`).

Evaluates ANY deployable pure-public controller (`AIOM6PublicController` / `M6Policy`,
`AIOM2Controller` OmniPlan, `Hold`, or custom `PublicController` plugin) strictly on
**Pure-DEV ONLY** (`pure_dev_only=True`, `frozen_eval_touched=False`) across **9 unified
`0-100` scored DEV tracks** (+ `dev-mech-train6` raw diagnostic):

  Legacy 6 `full_720` Scored Tracks (reusing `aio.m4.dev_diag_720` & `dev_bench_refs.json` verbatim ->
  exact backward-compatible `dev_v1_score`, e.g. OmniPlan `53.01 / 100`):
    1. `dev-linear-12x5`
    2. `dev-linear-24x10`
    3. `dev-linear-48x20`
    4. `dev-wired-normal-12x5`
    5. `dev-fault-12x5`
    6. `dev-blind-12x5`
    (+ `dev-mech-train6` raw diagnostic)

  New 3 Pure-DEV Pillars (strictly inside DEV seeds `991000..995999`, 100% disjoint from
  Training `<880000` / `[10M, 800M)`, frozen H5 v1 `500000..600000`, and Official Bench v2 `880100..880999`):
    7. `dev-siso-1x1`                (`scripts/eval_siso_dev.py` N=16, 720 steps, seeds `991000..991015`)
    8. `dev-stitch-n48`              (`N=48` `{P, U1, U2}` independent-loop stitching on target loops
                                      `991000/991001/991004/991006` + `995000` companions, 384 steps)
    9. `dev-invariance-adaptation`   (`scripts/eval_invariance_adaptation.py` Probe A & Probe B on `992xxx`)

Headline metrics (all on unified `0-100` ruler: `0 = Hold`, `100 = Causal Oracle`, per-unit bounded `[-100, +120]`):
  - `dev_v1_score`:       unweighted mean of the 6 legacy `full_720` scored tracks (full historical continuity)
  - `dev_v2_new3_score`:  unweighted mean of the 3 new DEV pillars (`dev-siso-1x1`, `dev-stitch-n48`, `dev-invariance-adaptation`)
  - `dev_v2_score`:       unweighted mean of all 9 scored `0-100` Pure-DEV tracks
  - `safe_pct`:           overall unit-level safety % across all evaluated units
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m2_net import AIOM2Controller, _clean_state_dict_m2, load_aio_m2_policy
from aio.m4.arena import M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    DEV_BENCH_SCORE_MAX,
    DEV_BENCH_SCORE_MIN,
    DEV_DIAG_SUITES,
    dumps_strict_json,
    get_dev_bench_refs_summary,
    run_dev_720_diagnostic,
    verify_dev_diag_disjointness,
)
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Policy, m6_model_name
from aio.m7.controller import AIOM7PublicController
from aio.m7.model import M7Policy, m7_model_name
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.plugin import build_controller as build_plugin_controller
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.bench.suites import SUITES as HFLASH_BENCH_SUITES
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import Obs, PublicSpec
from scripts.eval_invariance_adaptation import (
    INV_ADAPT_SEED_BASE,
    evaluate_invariance_adaptation,
)
from scripts.eval_siso_dev import (
    SISO_DEV_CATEGORIES,
    SISO_DEV_SEED_BASE,
    SisoCategorySpec,
    _rollout_unit as _rollout_siso_unit,
    build_siso_unit,
    evaluate_siso_dev,
)

# ==============================================================================
# Constants, Track Registry, & Strict Seed-Disjointness Guard
# ==============================================================================
DEV_V2_SCHEMA: str = "aio-pure-dev-v2/1.0"
STITCH_N48_SCHEMA: str = "aio-dev-stitch-n48/1.0"

# Official Bench v2 seed band (strictly off-limits to Pure-DEV v2!)
BENCH_V2_SEED_RANGE: tuple[int, int] = (880_100, 880_999)
# Dedicated Pure-DEV v2 new-3 seed band
PURE_DEV_V2_NEW3_SEED_RANGE: tuple[int, int] = (991_000, 995_999)

DEV_V1_SCORED_TRACKS: tuple[str, ...] = (
    "dev-linear-12x5",
    "dev-linear-24x10",
    "dev-linear-48x20",
    "dev-wired-normal-12x5",
    "dev-fault-12x5",
    "dev-blind-12x5",
)
DEV_V2_NEW3_TRACKS: tuple[str, ...] = (
    "dev-siso-1x1",
    "dev-stitch-n48",
    "dev-invariance-adaptation",
)
DEV_V2_SCORED_TRACKS: tuple[str, ...] = DEV_V1_SCORED_TRACKS + DEV_V2_NEW3_TRACKS
DEV_V2_RAW_DIAG_TRACKS: tuple[str, ...] = ("dev-mech-train6",)

PROBE_A_SCORED_VARIANTS: tuple[str, ...] = (
    "unit_affine",
    "display_span_4x",
    "slew_nom_5x",
)
PROBE_B_SCORED_PROBES: tuple[str, ...] = (
    "real_slower_valve",
    "real_inner_lag",
)

STITCH_MODES: tuple[Literal["P", "U1", "U2"], ...] = ("P", "U1", "U2")
STITCH_COMPANION_SEED: int = 995_000
STITCH_PERM_SEED_BASE: int = 995_100


@dataclass(frozen=True)
class StitchTargetSpec:
    """One deterministic target 1x1 loop from `dev-siso-1x1` embedded into `dev-stitch-n48`."""

    label: str
    cat_idx: int
    unit_idx: int
    seed: int

    @property
    def category(self) -> SisoCategorySpec:
        return SISO_DEV_CATEGORIES[self.cat_idx]


# Exact 4 target loops from `dev-siso-1x1`: 991000, 991001, 991004, 991006
STITCH_N48_TARGETS: tuple[StitchTargetSpec, ...] = (
    StitchTargetSpec("standard_v2[0]", cat_idx=0, unit_idx=0, seed=991_000),
    StitchTargetSpec("standard_v2[1]", cat_idx=0, unit_idx=1, seed=991_001),
    StitchTargetSpec("boundary_park[0]", cat_idx=2, unit_idx=0, seed=991_004),
    StitchTargetSpec("grade_transition[0]", cat_idx=3, unit_idx=0, seed=991_006),
)


def _siso_default_seeds(n_per_cat: int = 2) -> tuple[int, ...]:
    n_pc = max(1, int(n_per_cat))
    stride = max(2, n_pc)
    return tuple(
        SISO_DEV_SEED_BASE + ci * stride + ui
        for ci in range(len(SISO_DEV_CATEGORIES))
        for ui in range(n_pc)
    )


def _invariance_default_seeds(n_units: int = 4) -> tuple[int, ...]:
    nu = max(1, int(n_units))
    pa = [INV_ADAPT_SEED_BASE + ui for ui in range(nu)]
    pb = [
        INV_ADAPT_SEED_BASE + 100 + ki * 32 + ui
        for ki in range(len(PROBE_B_SCORED_PROBES))
        for ui in range(nu)
    ]
    return tuple(pa + pb)


def _stitch_default_seeds() -> tuple[int, ...]:
    target_seeds = [t.seed for t in STITCH_N48_TARGETS]
    perm_seeds = [STITCH_PERM_SEED_BASE + i for i in range(len(STITCH_N48_TARGETS))]
    return tuple(target_seeds + [STITCH_COMPANION_SEED] + perm_seeds)


def verify_dev_v2_disjointness() -> dict[str, Any]:
    """Verify strict anti-leakage seed disjointness for all 9 Pure-DEV v2 tracks + raw diag."""
    legacy_audit = verify_dev_diag_disjointness()

    siso_seeds = _siso_default_seeds(2)
    inv_seeds = _invariance_default_seeds(4)
    stitch_target_seeds = tuple(t.seed for t in STITCH_N48_TARGETS)
    stitch_companion_seeds = tuple([STITCH_COMPANION_SEED] + [STITCH_PERM_SEED_BASE + i for i in range(len(STITCH_N48_TARGETS))])

    # 1. Verify the 4 stitch targets match exact `dev-siso-1x1` target loop seeds
    siso_set = set(siso_seeds)
    for t in STITCH_N48_TARGETS:
        expected_sd = SISO_DEV_SEED_BASE + t.cat_idx * 2 + t.unit_idx
        if t.seed != expected_sd:
            raise AssertionError(
                f"Stitch target {t.label} seed {t.seed} != expected SISO seed {expected_sd}"
            )
        if t.seed not in siso_set:
            raise AssertionError(f"Stitch target {t.label} seed {t.seed} not in dev-siso-1x1 seeds")

    # 2. Pairwise disjointness across the three new DEV seed subspaces (991xxx, 992xxx, 995xxx)
    inv_set = set(inv_seeds)
    comp_set = set(stitch_companion_seeds)
    if siso_set & inv_set:
        raise AssertionError(f"Overlap between dev-siso-1x1 and dev-invariance-adaptation seeds: {sorted(siso_set & inv_set)}")
    if siso_set & comp_set:
        raise AssertionError(f"Overlap between dev-siso-1x1 and dev-stitch-n48 companion seeds: {sorted(siso_set & comp_set)}")
    if inv_set & comp_set:
        raise AssertionError(f"Overlap between dev-invariance-adaptation and dev-stitch-n48 companion seeds: {sorted(inv_set & comp_set)}")

    # 3. Verify every new-3 seed is strictly inside PURE_DEV_V2_NEW3_SEED_RANGE and disjoint from ALL
    #    training, frozen Bench v1, Official Bench v2, legacy DEV_VAL, legacy dev_diag_720, and M.4 eval bands!
    all_new3_seeds = sorted(siso_set | inv_set | comp_set)
    frozen_h5_seeds = {int(s.seed) for s in HFLASH_BENCH_SUITES.values()}
    legacy_dev_seeds = {s for spec in DEV_DIAG_SUITES.values() for s in spec.sub_seeds()}

    n3_lo, n3_hi = PURE_DEV_V2_NEW3_SEED_RANGE
    bv2_lo, bv2_hi = BENCH_V2_SEED_RANGE
    dv_lo, dv_hi = DEV_VAL_SEED_RANGE

    for s in all_new3_seeds:
        if not (n3_lo <= s <= n3_hi):
            raise AssertionError(
                f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 new3 seed {s} outside [{n3_lo}, {n3_hi}]"
            )
        if bv2_lo <= s <= bv2_hi:
            raise AssertionError(
                f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} collides with Official Bench v2 [{bv2_lo}, {bv2_hi}]"
            )
        if s < bv2_lo:
            raise AssertionError(
                f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} falls below Bench v2 / inside training <880000 band"
            )
        if s in frozen_h5_seeds:
            raise AssertionError(f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} matches frozen H5 bench seed")
        for elo, ehi in EVAL_SEED_RANGES:
            if elo <= s <= ehi:
                raise AssertionError(f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} in EVAL_SEED_RANGES [{elo}, {ehi}]")
        if dv_lo <= s <= dv_hi:
            raise AssertionError(f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} in DEV_VAL_SEED_RANGE [{dv_lo}, {dv_hi}]")
        if M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX:
            raise AssertionError(
                f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} in M4/M5/M6 train band [{M4_TRAIN_SEED_MIN}, {M4_TRAIN_SEED_MAX}]"
            )
        if s >= M4_EVAL_SEED_BASE:
            raise AssertionError(f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 seed {s} >= M4_EVAL_SEED_BASE ({M4_EVAL_SEED_BASE})")
        if s in legacy_dev_seeds:
            raise AssertionError(f"ZERO-LEAKAGE VIOLATION: Pure-DEV v2 new3 seed {s} collides with legacy dev_diag_720")

    return {
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "disjoint_from_train_band": True,
        "disjoint_from_frozen_h5_v1": True,
        "disjoint_from_official_bench_v2": True,
        "disjoint_from_frozen_eval_mech_20": bool(legacy_audit["disjoint_from_frozen_eval_mech_20"]),
        "disjoint_from_m4_eval_band": bool(legacy_audit["disjoint_from_m4_eval_band"]),
        "bench_v2_reserved_range": list(BENCH_V2_SEED_RANGE),
        "legacy_dev_seed_range": list(legacy_audit["seed_range"]),
        "new3_dev_seed_range": [min(all_new3_seeds), max(all_new3_seeds)],
        "siso_seed_range": [min(siso_seeds), max(siso_seeds)],
        "stitch_target_seeds": list(stitch_target_seeds),
        "stitch_companion_seed": int(STITCH_COMPANION_SEED),
        "invariance_seed_range": [min(inv_seeds), max(inv_seeds)],
        "legacy_audit": legacy_audit,
    }


# Enforce zero-leakage invariants immediately at import time.
_DEV_V2_ANTI_OVERFIT_AUDIT: dict[str, Any] = verify_dev_v2_disjointness()


# ==============================================================================
# Controller Normalization & Loading (Strictly Public, Zero Privileged Leakage)
# ==============================================================================
def resolve_device(raw: str) -> str:
    d = str(raw).strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device {raw!r}; expected auto, cpu, cuda, or mps")
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if d == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("--device mps requested but MPS is not available")
    return d


def normalize_dev_v2_controller(
    ctl_or_factory: Any,
    *,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    use_cuda_graph: bool = False,
    amp: bool = False,
) -> Any:
    """Normalize a public controller / class / `M6Policy` / factory and reject `PRIVILEGED=True`."""
    if getattr(ctl_or_factory, "PRIVILEGED", False):
        raise PermissionError(
            f"PRIVILEGED controller {getattr(ctl_or_factory, '__name__', type(ctl_or_factory).__name__)} "
            "is forbidden in Pure-DEV v2 evaluation"
        )
    if isinstance(ctl_or_factory, M7Policy):
        ctl: Any = AIOM7PublicController(ctl_or_factory.eval(), device=device, units=units)
    elif isinstance(ctl_or_factory, M6Policy):
        ctl = AIOM6PublicController(
            ctl_or_factory.eval(),
            device=device,
            units=units,
            use_cuda_graph=bool(use_cuda_graph),
            amp=bool(amp),
        )
    elif isinstance(ctl_or_factory, type):
        ctl = ctl_or_factory()
    elif callable(ctl_or_factory) and not (
        callable(getattr(ctl_or_factory, "reset", None)) and callable(getattr(ctl_or_factory, "act", None))
    ):
        ctl = ctl_or_factory()
    else:
        ctl = ctl_or_factory

    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError(
            f"PRIVILEGED controller {type(ctl).__name__} is forbidden in Pure-DEV v2 evaluation"
        )
    if not (callable(getattr(ctl, "reset", None)) and callable(getattr(ctl, "act", None))):
        raise TypeError(
            f"Controller {type(ctl).__name__} must implement PublicController protocol (`reset(spec)` and `act(obs)`)"
        )
    return ctl


def load_dev_v2_controller(
    ckpt: Optional[Union[str, Path]] = None,
    *,
    hold: bool = False,
    plugin: Optional[str] = None,
    plugin_arg: Optional[str] = None,
    controller_type: Literal["auto", "m7", "m6", "m2"] = "auto",
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    use_cuda_graph: bool = False,
    amp: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load any pure-public deployable controller (`AIO M.7`, `AIO M.6`, `AIO M.2` OmniPlan, `Hold`, or plugin)."""
    modes = int(bool(ckpt)) + int(bool(hold)) + int(bool(plugin))
    if modes == 0:
        raise ValueError("Specify exactly one controller source: --ckpt <path>, --hold, or --plugin <module:factory>")
    if modes > 1:
        raise ValueError("--ckpt, --hold, and --plugin are mutually exclusive")

    if hold:
        return Hold(), {"name": "Hold", "class": "Hold", "type": "hold", "source": "builtin:hold", "privileged": False}

    if plugin:
        ctl, pmeta = build_plugin_controller(plugin, arg=plugin_arg, device=device)
        ctl = normalize_dev_v2_controller(ctl, device=device, units=units)
        meta_out = dict(pmeta)
        meta_out.setdefault("name", type(ctl).__name__)
        meta_out.setdefault("class", type(ctl).__name__)
        meta_out["type"] = "plugin"
        meta_out["source"] = str(plugin)
        meta_out["privileged"] = False
        return ctl, meta_out

    assert ckpt is not None
    p = Path(ckpt).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    if controller_type in ("auto", "m7"):
        try:
            ctl_m7 = AIOM7PublicController.from_checkpoint(p, device=device, units=units)
            return ctl_m7, {
                "name": m7_model_name(ctl_m7.policy),
                "class": type(ctl_m7).__name__,
                "type": "m7",
                "source": str(p),
                "privileged": False,
            }
        except Exception as exc_m7:
            if controller_type == "m7" or "privileged" in str(exc_m7).lower():
                raise

    if controller_type in ("auto", "m6"):
        try:
            ctl_m6 = AIOM6PublicController.from_checkpoint(
                p,
                device=device,
                units=units,
                use_cuda_graph=bool(use_cuda_graph),
                amp=bool(amp),
            )
            return ctl_m6, {
                "name": str(ctl_m6.checkpoint_meta.get("model_name") or m6_model_name(ctl_m6.cfg)),
                "class": type(ctl_m6).__name__,
                "type": "m6",
                "source": str(p),
                "privileged": False,
            }
        except Exception as exc_m6:
            if controller_type == "m6" or "privileged" in str(exc_m6).lower():
                raise

    net, ck = load_aio_m2_policy(str(p), device=device)
    if isinstance(ck, Mapping) and ck.get("policy_ema") is not None:
        net.load_state_dict(_clean_state_dict_m2(ck["policy_ema"]), strict=True)
    ctl_m2 = AIOM2Controller(net.eval(), device=torch.device(device), amp=(device == "cuda"))
    ctl_m2._units = units
    return ctl_m2, {
        "name": f"AIO M.2 ({p.stem})",
        "class": type(ctl_m2).__name__,
        "type": "m2",
        "source": str(p),
        "privileged": False,
    }


# ==============================================================================
# Track 8: `dev-stitch-n48` Exact Independent-Loop Stitching (`P`, `U1`, `U2`)
# ==============================================================================
def _clean_float(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _action_amp_ratio(a_n: np.ndarray, a_1: np.ndarray) -> float:
    """Amplitude ratio `mean(|a0(N)|) / mean(|a0(1)|)` (strictly finite; 1.0 when both are identically zero)."""
    m1 = float(np.mean(np.abs(a_1)))
    mn = float(np.mean(np.abs(a_n)))
    if m1 <= 1e-12 and mn <= 1e-12:
        return 1.0
    if m1 <= 1e-12:
        return 0.0
    return float(mn / m1)


def _action_cosine(a_n: np.ndarray, a_1: np.ndarray) -> float:
    """Waveform cosine similarity `cos(a0(N), a0(1))` (strictly finite in [-1, 1]; 1.0 when both zero)."""
    n1 = float(np.linalg.norm(a_1))
    nn = float(np.linalg.norm(a_n))
    if n1 <= 1e-12 and nn <= 1e-12:
        return 1.0
    if n1 <= 1e-12 or nn <= 1e-12:
        return 0.0
    val = float(np.dot(a_n, a_1) / (nn * n1))
    return float(max(-1.0, min(1.0, val)))


def _apply_stitch_mode_mask(
    obs: Mapping[str, Any],
    mode: Literal["P", "U1", "U2"],
) -> dict[str, Any]:
    """Apply `{P, U1, U2}` prior masking onto a public `Obs` dict without mutating inputs."""
    out = dict(obs)
    if mode in ("U1", "U2"):
        if out.get("pairing") is not None and isinstance(out["pairing"], torch.Tensor):
            out["pairing"] = torch.zeros_like(out["pairing"])
        if out.get("pair_sign") is not None and isinstance(out["pair_sign"], torch.Tensor):
            out["pair_sign"] = torch.zeros_like(out["pair_sign"])
    if mode == "U2":
        if out.get("gain_sign") is not None and isinstance(out["gain_sign"], torch.Tensor):
            out["gain_sign"] = torch.zeros_like(out["gain_sign"])
    return out


def _stitch_obs_independent(
    obs0: Obs,
    obs_comp: Optional[Obs],
    row_perm: torch.Tensor,
    mv_perm: torch.Tensor,
    mode: Literal["P", "U1", "U2"],
) -> dict[str, Any]:
    """Assemble exact `(1, N)` permuted block-diagonal `Obs` from Loop 0 `(1, 1)` + `(N-1, 1)` companions."""
    if obs_comp is None:
        return _apply_stitch_mode_mask(obs0, mode)

    out: dict[str, Any] = {}
    for k, v0 in obs0.items():
        if not isinstance(v0, torch.Tensor):
            out[k] = v0
            continue
        if k == "dt":
            out[k] = v0
            continue
        vc = obs_comp[k]
        if k in ("pairing", "pair_sign") and v0.ndim == 3:
            diag = torch.cat((v0[:, 0, 0], vc[:, 0, 0]), dim=0)
            mat = torch.diag(diag).unsqueeze(0)  # (1, N, N)
            out[k] = mat.index_select(1, row_perm).index_select(2, mv_perm)
        elif k.startswith("cv_") and v0.ndim == 2:
            cat = torch.cat((v0[0], vc[:, 0]), dim=0).unsqueeze(0)  # (1, N)
            out[k] = cat.index_select(1, row_perm)
        elif (k.startswith("mv_") or k == "gain_sign") and v0.ndim == 2:
            cat = torch.cat((v0[0], vc[:, 0]), dim=0).unsqueeze(0)  # (1, N)
            out[k] = cat.index_select(1, mv_perm)
        else:
            out[k] = v0
    return _apply_stitch_mode_mask(out, mode)


def _make_stitched_public_spec(
    batch0: ProcessBatch,
    n_loops: int,
    row_perm: torch.Tensor,
    mv_perm: torch.Tensor,
    *,
    units: Literal["physical", "normalized"],
    mode: Literal["P", "U1", "U2"],
) -> PublicSpec:
    # NOTE: Pass `paired=True` for `P` and `U1` so `AIOM6PublicController` preserves `gain_sign`
    # in `U1` (where `pairing=0` on `Obs` while `gain_sign` remains known!); pass `paired=False` in `U2`.
    paired_flag = (mode != "U2")
    if n_loops == 1:
        return batch0.public_spec(units=units, unpaired=(not paired_flag))
    return PublicSpec(
        ncv=int(n_loops),
        nmv=int(n_loops),
        dt=float(batch0.c["dt"][0].item()),
        row_names=tuple(f"cv_{int(i)}" for i in row_perm.tolist()),
        mv_names=tuple(f"mv_{int(j)}" for j in mv_perm.tolist()),
        units=units,
        paired=paired_flag,
        permuted=True,
        row_perm=tuple(int(i) for i in row_perm.tolist()),
        mv_perm=tuple(int(j) for j in mv_perm.tolist()),
    )


@torch.no_grad()
def _rollout_stitch_pair(
    batch0: ProcessBatch,
    st0_init: SimState,
    comp_batch: Optional[ProcessBatch],
    ctl: Any,
    *,
    n_loops: int,
    steps: int,
    units: Literal["physical", "normalized"],
    mode: Literal["P", "U1", "U2"],
    perm_seed: int,
) -> dict[str, Any]:
    """Run one deterministic `N`-loop independent-stitch episode and record Loop 0 loss, action trace & all-loop safety."""
    dev = batch0.device
    dt = batch0.dtype
    n_steps = int(steps)
    n_comp = max(0, int(n_loops) - 1)

    gen = torch.Generator(device="cpu").manual_seed(int(perm_seed))
    if n_loops > 1:
        row_perm = torch.randperm(int(n_loops), generator=gen).to(device=dev)
        mv_perm = torch.randperm(int(n_loops), generator=gen).to(device=dev)
        inv_mv_perm = torch.argsort(mv_perm)
    else:
        row_perm = torch.zeros(1, dtype=torch.long, device=dev)
        mv_perm = torch.zeros(1, dtype=torch.long, device=dev)
        inv_mv_perm = torch.zeros(1, dtype=torch.long, device=dev)

    st0 = st0_init.clone()
    st_c: Optional[SimState] = None
    comp_stopped: Optional[torch.Tensor] = None
    z_comp: Optional[torch.Tensor] = None
    if n_comp > 0:
        assert comp_batch is not None and int(comp_batch.n) == n_comp
        comp_batch.c["dt"] = batch0.c["dt"].expand(n_comp).clone()
        st_c = reset(comp_batch, calm=False)
        comp_stopped = (st_c.fail | st_c.tripped).clone()
        z_comp = torch.zeros((n_comp, 1), dtype=dt, device=dev)

    spec = _make_stitched_public_spec(batch0, int(n_loops), row_perm, mv_perm, units=units, mode=mode)
    ctl.reset(spec)

    z0 = torch.zeros((1, 1), dtype=dt, device=dev)
    eff_loss_0 = torch.zeros(n_steps, dtype=torch.float64, device=dev)
    a0_trace = np.zeros(n_steps, dtype=np.float64)
    loop0_stopped = bool((st0.fail | st0.tripped).any().item())

    for k in range(n_steps):
        obs0_k = observe(batch0, st0, k, units=units, unpaired=False)
        obs_c_k = (
            observe(comp_batch, st_c, k, units=units, unpaired=False)
            if (comp_batch is not None and st_c is not None)
            else None
        )
        obs_stitched = _stitch_obs_independent(obs0_k, obs_c_k, row_perm, mv_perm, mode)
        raw_a = ctl.act(obs_stitched)
        a_raw = _normalize_action(raw_a, 1, int(n_loops), dev, dt)
        a_raw_can = a_raw.index_select(-1, inv_mv_perm) if n_loops > 1 else a_raw
        # Always evaluate finiteness across ALL loops (including companions after loop0_stopped=True)
        # so companion non-finite action failures remain accurately latched in stitch diagnostics.
        bad_act_can = ~torch.isfinite(a_raw_can)
        bad_any_act = bool(bad_act_can.any().item())
        act_can = a_raw_can.nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

        loop0_stopped = loop0_stopped or bad_any_act
        a_t0 = z0 if loop0_stopped else act_can[:, 0:1]
        a0_trace[k] = float(a_t0[0, 0].item())

        st0, out0 = step(batch0, st0, a_t0, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad0 = bool((out0.fail | out0.trip | (~torch.isfinite(out0.loss))).any().item())
        loop0_stopped = loop0_stopped or bad0
        eff_loss_0[k] = float(L_FAIL) if loop0_stopped else float(out0.loss.clamp(0.0, float(L_FAIL)).item())

        if comp_batch is not None and st_c is not None and comp_stopped is not None and z_comp is not None:
            comp_stopped = comp_stopped | bad_act_can[0, 1:]
            a_comp_raw = act_can[0, 1:].unsqueeze(-1)
            a_comp = torch.where(comp_stopped[:, None], z_comp, a_comp_raw)
            st_c, out_c = step(comp_batch, st_c, a_comp, k, guard_mode="adaptive", calm=False, unpermute=True)
            bad_c = (out_c.fail | out_c.trip | (~torch.isfinite(out_c.loss)))
            comp_stopped = comp_stopped | bad_c

    kf = max(0, min(int(batch0.k_first[0].item()), n_steps - 1))
    loop0_safe = not loop0_stopped
    companions_safe = True if comp_stopped is None else (not bool(comp_stopped.any().item()))
    n_comp_safe = n_comp if comp_stopped is None else int((~comp_stopped).sum().item())
    return {
        "loss": float(eff_loss_0[kf:].mean().item()),
        "loop0_safe": bool(loop0_safe),
        "companions_safe": bool(companions_safe),
        "all_safe": bool(loop0_safe and companions_safe),
        "n_companions_safe": int(n_comp_safe),
        "n_companions": int(n_comp),
        "a0_trace": a0_trace,
    }


def evaluate_stitch_n48(
    ctl: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    steps: int = 384,
    n_loops: int = 48,
    n_targets: int = 4,
    modes: Sequence[Literal["P", "U1", "U2"]] = STITCH_MODES,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> dict[str, Any]:
    """Run the `dev-stitch-n48` `{P, U1, U2}` independent-loop stitching DEV probe.

    Embeds each of the 4 `dev-siso-1x1` target loops (`991000/991001/991004/991006`) alongside
    `n_loops - 1` (`47`) zero-coupling `995000` companion loops under deterministic slot permutation,
    comparing Loop 0 `N=1` vs `N=48` unified `0-100` score, Safety %, `delta_1_to_48`, `amp_ratio`,
    and `cos_a0` across `{P, U1, U2}`.
    """
    t0 = time.perf_counter()
    ctl_n = normalize_dev_v2_controller(ctl, device=device, units=units)
    n_steps = max(8, int(steps))
    n_l = max(1, int(n_loops))
    n_tgt = max(1, min(len(STITCH_N48_TARGETS), int(n_targets)))
    targets = STITCH_N48_TARGETS[:n_tgt]
    modes_list = tuple(modes)
    for m in modes_list:
        if m not in STITCH_MODES:
            raise ValueError(f"Unsupported stitch mode {m!r}; expected one of {STITCH_MODES}")

    sim_dev = "cuda" if str(device) == "cuda" else "cpu"

    # Build target loops + exact Hold & Causal Oracle reference anchors ONCE
    target_envs: list[tuple[StitchTargetSpec, ProcessBatch, SimState]] = []
    hold_losses: list[float] = []
    oracle_losses: list[float] = []
    hold_safes: list[bool] = []
    oracle_safes: list[bool] = []

    for tgt in targets:
        b0, st0 = build_siso_unit(tgt.category, tgt.unit_idx, tgt.seed, steps=n_steps, device=sim_dev)
        h_loss, h_safe = _rollout_siso_unit(b0, st0, None, steps=n_steps, units=units, unpaired=False, mode="hold")
        o_loss, o_safe = _rollout_siso_unit(b0, st0, None, steps=n_steps, units=units, unpaired=False, mode="oracle")
        target_envs.append((tgt, b0, st0))
        hold_losses.append(float(h_loss))
        oracle_losses.append(float(o_loss))
        hold_safes.append(bool(h_safe))
        oracle_safes.append(bool(o_safe))

    h_arr = np.asarray(hold_losses, dtype=np.float64)
    o_arr = np.asarray(oracle_losses, dtype=np.float64)
    tau_floor = float(compute_tau_floor(h_arr, o_arr))

    comp_batch: Optional[ProcessBatch] = (
        PR.build(
            n_l - 1,
            seed=STITCH_COMPANION_SEED,
            dims=(1, 1, 1, 0),
            family="standard_v2",
            device=sim_dev,
            permute_slots=False,
        )
        if n_l > 1
        else None
    )

    modes_out: dict[str, dict[str, Any]] = {}
    all_n48_safe_flags: list[bool] = []
    all_loop0_safe_flags: list[bool] = []
    all_comp_safe_flags: list[bool] = []

    for m in modes_list:
        loss_1_list: list[float] = []
        loss_n_list: list[float] = []
        unit_rows: list[dict[str, Any]] = []

        for ti, (tgt, b0, st0) in enumerate(target_envs):
            r1 = _rollout_stitch_pair(
                b0, st0, None, ctl_n,
                n_loops=1, steps=n_steps, units=units, mode=m,
                perm_seed=STITCH_PERM_SEED_BASE + ti,
            )
            rn = _rollout_stitch_pair(
                b0, st0, comp_batch, ctl_n,
                n_loops=n_l, steps=n_steps, units=units, mode=m,
                perm_seed=STITCH_PERM_SEED_BASE + ti,
            )
            loss_1_list.append(r1["loss"])
            loss_n_list.append(rn["loss"])
            amp_r = _action_amp_ratio(rn["a0_trace"], r1["a0_trace"])
            cos_a = _action_cosine(rn["a0_trace"], r1["a0_trace"])

            all_n48_safe_flags.append(bool(rn["all_safe"]))
            all_loop0_safe_flags.append(bool(rn["loop0_safe"]))
            all_comp_safe_flags.append(bool(rn["companions_safe"]))

            unit_rows.append({
                "label": tgt.label,
                "seed": int(tgt.seed),
                "loss_n1": round(float(r1["loss"]), 4),
                "loss_n48": round(float(rn["loss"]), 4),
                "hold_loss": round(float(hold_losses[ti]), 4),
                "oracle_loss": round(float(oracle_losses[ti]), 4),
                "n1_safe": bool(r1["loop0_safe"]),
                "loop0_safe": bool(rn["loop0_safe"]),
                "companions_safe": bool(rn["companions_safe"]),
                "all_safe": bool(rn["all_safe"]),
                "n_companions_safe": int(rn["n_companions_safe"]),
                "n_companions": int(rn["n_companions"]),
                "amp_ratio": round(float(amp_r), 4),
                "cos_a0": round(float(cos_a), 4),
            })

        _, s1_shaped, _ = per_unit_recovery(np.asarray(loss_1_list, dtype=np.float64), h_arr, o_arr, tau_floor=tau_floor)
        _, sn_shaped, _ = per_unit_recovery(np.asarray(loss_n_list, dtype=np.float64), h_arr, o_arr, tau_floor=tau_floor)
        s1_b = np.clip(s1_shaped, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)
        sn_b = np.clip(sn_shaped, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)

        for row, sc1, scn in zip(unit_rows, s1_b.tolist(), sn_b.tolist()):
            row["score_n1"] = round(float(sc1), 4)
            row["score_n48"] = round(float(scn), 4)
            row["delta_1_to_48"] = round(float(scn - sc1), 4)

        sc1_mean = float(np.mean(s1_b))
        scn_mean = float(np.mean(sn_b))
        modes_out[m] = {
            "score_n1": round(sc1_mean, 4),
            "score_n48": round(scn_mean, 4),
            "bench_score": round(scn_mean, 4),
            "delta_1_to_48": round(scn_mean - sc1_mean, 4),
            "amp_ratio": round(float(np.mean([r["amp_ratio"] for r in unit_rows])), 4),
            "cos_a0": round(float(np.mean([r["cos_a0"] for r in unit_rows])), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if r["all_safe"] else 0.0 for r in unit_rows])), 2),
            "loop0_safe_pct": round(100.0 * float(np.mean([1.0 if r["loop0_safe"] else 0.0 for r in unit_rows])), 2),
            "companion_safe_pct": round(100.0 * float(np.mean([1.0 if r["companions_safe"] else 0.0 for r in unit_rows])), 2),
            "n1_safe_pct": round(100.0 * float(np.mean([1.0 if r["n1_safe"] else 0.0 for r in unit_rows])), 2),
            "mean_loss_n1": round(float(np.mean(loss_1_list)), 4),
            "mean_loss_n48": round(float(np.mean(loss_n_list)), 4),
            "units": unit_rows,
        }

    overall_score = float(np.mean([modes_out[m]["score_n48"] for m in modes_list]))
    overall_n1 = float(np.mean([modes_out[m]["score_n1"] for m in modes_list]))
    overall_delta = float(np.mean([modes_out[m]["delta_1_to_48"] for m in modes_list]))
    overall_amp = float(np.mean([modes_out[m]["amp_ratio"] for m in modes_list]))
    overall_cos = float(np.mean([modes_out[m]["cos_a0"] for m in modes_list]))
    n_safe = sum(1 for ok in all_n48_safe_flags if ok)
    n_tot = len(all_n48_safe_flags)

    elapsed_s = time.perf_counter() - t0
    seeds_used = [t.seed for t in targets] + ([STITCH_COMPANION_SEED] if n_l > 1 else [])
    return {
        "schema": STITCH_N48_SCHEMA,
        "suite": "dev-stitch-n48",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": (
            dict(controller_meta)
            if controller_meta is not None
            else {"name": type(ctl_n).__name__, "privileged": False}
        ),
        "config": {
            "steps": n_steps,
            "n_loops": n_l,
            "n_targets": n_tgt,
            "modes": list(modes_list),
            "units": units,
            "target_seeds": [int(t.seed) for t in targets],
            "companion_seed": int(STITCH_COMPANION_SEED),
            "seed_range": [min(seeds_used), max(seeds_used)],
            "elapsed_s": round(elapsed_s, 3),
        },
        "bench_score": round(overall_score, 4),
        "score_n1": round(overall_n1, 4),
        "delta_1_to_48": round(overall_delta, 4),
        "amp_ratio": round(overall_amp, 4),
        "cos_a0": round(overall_cos, 4),
        "safe_pct": round(100.0 * n_safe / max(n_tot, 1), 2),
        "loop0_safe_pct": round(100.0 * sum(1 for ok in all_loop0_safe_flags if ok) / max(n_tot, 1), 2),
        "companion_safe_pct": round(100.0 * sum(1 for ok in all_comp_safe_flags if ok) / max(n_tot, 1), 2),
        "n_safe_units": int(n_safe),
        "n_total_units": int(n_tot),
        "hold_mean_loss": round(float(np.mean(h_arr)), 4),
        "oracle_mean_loss": round(float(np.mean(o_arr)), 4),
        "tau_floor": round(tau_floor, 6),
        "modes": modes_out,
    }


# ==============================================================================
# Track 9 Summary & Pure-DEV v2 Score Aggregation Helpers
# ==============================================================================
def summarize_invariance_adaptation_track(inv_report: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize `scripts/eval_invariance_adaptation.py` report into unified Track 9 `0-100` metrics.

    Combines Probe A (mean over `{unit_affine, display_span_4x, slew_nom_5x}`) and Probe B
    (mean over `{real_slower_valve, real_inner_lag}`) with equal 50/50 weight so:
      - `Hold` scores exactly `0.0 / 100`,
      - score stays strictly bounded in `[-100, +120]`,
      - both site-config representation invariance and true physical adaptation contribute equally.
    """
    pa_vars = inv_report["probe_a_invariance"]["variants"]
    pb_map = inv_report["probe_b_adaptation"]
    n_u = int(inv_report["config"]["n_units"])

    pa_scores = [float(pa_vars[v]["bench_score"]) for v in PROBE_A_SCORED_VARIANTS]
    pb_scores = [float(pb_map[p]["bench_score"]) for p in PROBE_B_SCORED_PROBES]
    probe_a_score = float(np.clip(np.mean(pa_scores), DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX))
    probe_b_score = float(np.clip(np.mean(pb_scores), DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX))
    combined = float(np.clip(0.5 * probe_a_score + 0.5 * probe_b_score, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX))

    pa_safes = [float(pa_vars[v]["safe_pct"]) for v in PROBE_A_SCORED_VARIANTS]
    pb_safes = [float(pb_map[p]["safe_pct"]) for p in PROBE_B_SCORED_PROBES]
    all_arm_safes = pa_safes + pb_safes
    safe_pct = float(np.mean(all_arm_safes))
    n_total_units = len(all_arm_safes) * n_u
    n_safe_units = int(round(sum(s / 100.0 * n_u for s in all_arm_safes)))

    du_rel_pct = float(np.mean([float(pa_vars[v]["du_phys_rel_diff_pct"]) for v in PROBE_A_SCORED_VARIANTS]))
    max_abs_drift = float(max(float(pa_vars[v]["abs_score_drift"]) for v in PROBE_A_SCORED_VARIANTS))
    adapt_sgn_pct = float(np.mean([float(pb_map[p]["adaptation_sign_consistency_pct"]) for p in PROBE_B_SCORED_PROBES]))
    adapt_amp = float(np.mean([float(pb_map[p]["adaptation_amp_ratio"]) for p in PROBE_B_SCORED_PROBES]))

    return {
        "bench_score": round(combined, 4),
        "safe_pct": round(safe_pct, 2),
        "n_safe_units": int(n_safe_units),
        "n_total_units": int(n_total_units),
        "probe_a_score": round(probe_a_score, 4),
        "probe_a_baseline_score": round(float(pa_vars["baseline"]["bench_score"]), 4),
        "probe_b_score": round(probe_b_score, 4),
        "invariance_du_rel_diff_pct": round(du_rel_pct, 4),
        "invariance_max_abs_score_drift": round(max_abs_drift, 4),
        "adaptation_sign_consistency_pct": round(adapt_sgn_pct, 2),
        "adaptation_amp_ratio": round(adapt_amp, 4),
        "probe_a_variants": {
            v: {
                "bench_score": round(float(pa_vars[v]["bench_score"]), 4),
                "safe_pct": round(float(pa_vars[v]["safe_pct"]), 2),
                "score_drift": round(float(pa_vars[v]["score_drift"]), 4),
                "du_phys_rel_diff_pct": round(float(pa_vars[v]["du_phys_rel_diff_pct"]), 4),
            }
            for v in ("baseline",) + PROBE_A_SCORED_VARIANTS
        },
        "probe_b_probes": {
            p: {
                "bench_score": round(float(pb_map[p]["bench_score"]), 4),
                "safe_pct": round(float(pb_map[p]["safe_pct"]), 2),
                "nom_bench_score": round(float(pb_map[p]["nom_bench_score"]), 4),
                "adaptation_sign_consistency_pct": round(float(pb_map[p]["adaptation_sign_consistency_pct"]), 2),
                "adaptation_amp_ratio": round(float(pb_map[p]["adaptation_amp_ratio"]), 4),
            }
            for p in PROBE_B_SCORED_PROBES
        },
    }


def aggregate_dev_v2_scores(
    track_scores: Mapping[str, Optional[float]],
    *,
    strict_bounds: bool = True,
) -> dict[str, Optional[float]]:
    """Aggregate per-track `0-100` scores into `dev_v1_score`, `dev_v2_new3_score`, and `dev_v2_score`.

    Guarantees:
      - `dev_v1_score`:       unweighted mean of the 6 legacy `DEV_V1_SCORED_TRACKS` (when all 6 are finite)
      - `dev_v2_new3_score`:  unweighted mean of the 3 new `DEV_V2_NEW3_TRACKS` (when all 3 are finite)
      - `dev_v2_score`:       unweighted mean of all 9 `DEV_V2_SCORED_TRACKS` (when all 9 are finite)
      - All track inputs are validated finite and within `[DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX]` (`[-100, +120]`).
    """
    validated: dict[str, float] = {}
    for tname in DEV_V2_SCORED_TRACKS:
        raw = track_scores.get(tname)
        if raw is None:
            continue
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score for track {tname!r}: {raw!r}")
        if strict_bounds and (val < DEV_BENCH_SCORE_MIN - 1e-6 or val > DEV_BENCH_SCORE_MAX + 1e-6):
            raise ValueError(
                f"Track {tname!r} score {val} outside [{DEV_BENCH_SCORE_MIN}, {DEV_BENCH_SCORE_MAX}]"
            )
        validated[tname] = float(np.clip(val, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX))

    v1_vals = [validated[t] for t in DEV_V1_SCORED_TRACKS if t in validated]
    new3_vals = [validated[t] for t in DEV_V2_NEW3_TRACKS if t in validated]
    all9_vals = [validated[t] for t in DEV_V2_SCORED_TRACKS if t in validated]

    dev_v1 = round(float(np.mean(v1_vals)), 4) if len(v1_vals) == len(DEV_V1_SCORED_TRACKS) else None
    dev_new3 = round(float(np.mean(new3_vals)), 4) if len(new3_vals) == len(DEV_V2_NEW3_TRACKS) else None
    dev_v2 = round(float(np.mean(all9_vals)), 4) if len(all9_vals) == len(DEV_V2_SCORED_TRACKS) else None

    return {
        "dev_v1_score": dev_v1,
        "dev_v2_new3_score": dev_new3,
        "dev_v2_score": dev_v2,
    }


def _extract_legacy_suite_unit_counts(sres: Mapping[str, Any]) -> tuple[int, int, Optional[float]]:
    """Extract `(n_safe_units, n_total_units, safe_pct)` from one `dev_diag_720` suite entry."""
    if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
        arms = sres.get("arms") or {}
        n_tot = 0
        n_safe = 0
        arm_safes: list[float] = []
        for aname in BLIND_PRIMARY_ARMS:
            ares = arms.get(aname)
            if not isinstance(ares, Mapping):
                continue
            units = ares.get("units") or []
            n_u = len(units) if units else int(ares.get("n_units", 0))
            flbl = ares.get("full_window_label")
            fw = (ares.get("windows") or {}).get(flbl) if isinstance(flbl, str) else None
            sp = _clean_float(fw.get("safe_pct")) if isinstance(fw, Mapping) else None
            if sp is not None:
                arm_safes.append(sp)
                n_safe += int(round(sp / 100.0 * n_u))
            n_tot += n_u
        mean_sp = round(float(np.mean(arm_safes)), 2) if arm_safes else None
        return int(n_safe), int(n_tot), mean_sp

    units = sres.get("units") or []
    n_u = len(units) if units else int(sres.get("n_units", 0))
    flbl = sres.get("full_window_label")
    fw = (sres.get("windows") or {}).get(flbl) if isinstance(flbl, str) else None
    sp = _clean_float(fw.get("safe_pct")) if isinstance(fw, Mapping) else None
    n_safe = int(round((sp / 100.0) * n_u)) if sp is not None else 0
    return int(n_safe), int(n_u), (round(sp, 2) if sp is not None else None)


# ==============================================================================
# Unified Pure-DEV v2 Orchestrator (`evaluate_dev_v2`)
# ==============================================================================
def evaluate_dev_v2(
    ctl_or_factory: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    mode: Literal["full", "fast"] = "full",
    only_new3: bool = False,
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
    legacy_steps: Optional[int] = None,
    legacy_n_scale: Optional[float] = None,
    siso_steps: Optional[int] = None,
    siso_n_per_cat: Optional[int] = None,
    stitch_steps: Optional[int] = None,
    stitch_n_loops: Optional[int] = None,
    stitch_n_targets: Optional[int] = None,
    inv_steps: Optional[int] = None,
    inv_n_units: Optional[int] = None,
    inv_pre_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Run the unified Pure-DEV v2 9-track (+ `dev-mech-train6`) evaluator on any public controller."""
    if mode not in ("full", "fast"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'full' or 'fast'")

    t0 = time.perf_counter()
    dev = resolve_device(device)
    ctl = normalize_dev_v2_controller(ctl_or_factory, device=dev, units=units)
    ctl_meta = (
        dict(controller_meta)
        if controller_meta is not None
        else {"name": type(ctl).__name__, "class": type(ctl).__name__, "privileged": False}
    )
    ctl_meta["privileged"] = False

    # Resolve canonical Full vs Fast-Screen parameters (explicit overrides always win)
    if mode == "full":
        eff_legacy_steps = 720 if legacy_steps is None else int(legacy_steps)
        eff_legacy_n_scale = 1.0 if legacy_n_scale is None else float(legacy_n_scale)
        eff_siso_steps = 720 if siso_steps is None else int(siso_steps)
        eff_siso_npc = 2 if siso_n_per_cat is None else int(siso_n_per_cat)
        eff_stitch_steps = 384 if stitch_steps is None else int(stitch_steps)
        eff_stitch_n_loops = 48 if stitch_n_loops is None else int(stitch_n_loops)
        eff_stitch_n_targets = 4 if stitch_n_targets is None else int(stitch_n_targets)
        eff_inv_steps = 256 if inv_steps is None else int(inv_steps)
        eff_inv_n_units = 4 if inv_n_units is None else int(inv_n_units)
        eff_inv_pre_steps = 36 if inv_pre_steps is None else int(inv_pre_steps)
    else:
        eff_legacy_steps = 384 if legacy_steps is None else int(legacy_steps)
        eff_legacy_n_scale = 0.5 if legacy_n_scale is None else float(legacy_n_scale)
        eff_siso_steps = 384 if siso_steps is None else int(siso_steps)
        eff_siso_npc = 1 if siso_n_per_cat is None else int(siso_n_per_cat)
        eff_stitch_steps = 192 if stitch_steps is None else int(stitch_steps)
        eff_stitch_n_loops = 48 if stitch_n_loops is None else int(stitch_n_loops)
        eff_stitch_n_targets = 4 if stitch_n_targets is None else int(stitch_n_targets)
        eff_inv_steps = 128 if inv_steps is None else int(inv_steps)
        eff_inv_n_units = 2 if inv_n_units is None else int(inv_n_units)
        eff_inv_pre_steps = 24 if inv_pre_steps is None else int(inv_pre_steps)

    tracks_out: dict[str, dict[str, Any]] = {}
    raw_diag_out: dict[str, dict[str, Any]] = {}
    track_scores_map: dict[str, Optional[float]] = {}
    details_out: dict[str, Any] = {}

    total_safe_units = 0
    total_eval_units = 0
    track_safe_pcts: list[float] = []
    legacy_report_bench_score: Optional[float] = None

    # 1. Legacy 6 `full_720` suites (+ `dev-mech-train6` raw diag) via exact `run_dev_720_diagnostic`
    if not only_new3:
        legacy_rep = run_dev_720_diagnostic(
            ctl,
            controller_meta=ctl_meta,
            suites=list(DEFAULT_SUITE_ORDER),
            steps=eff_legacy_steps,
            n_scale=eff_legacy_n_scale,
            device=dev,
            units=units,
            calm=False,
        )
        details_out["legacy_720"] = legacy_rep
        legacy_report_bench_score = _clean_float(legacy_rep.get("bench_score"))
        sb_scores = legacy_rep.get("suite_bench_scores") or {}
        sb_status = legacy_rep.get("suite_bench_status") or {}
        suites_map = legacy_rep.get("suites") or {}

        for sname in DEV_V1_SCORED_TRACKS:
            sres = suites_map.get(sname) or {}
            sc = _clean_float(sb_scores.get(sname))
            n_s, n_t, sp = _extract_legacy_suite_unit_counts(sres)
            total_safe_units += n_s
            total_eval_units += n_t
            if sp is not None:
                track_safe_pcts.append(sp)
            track_scores_map[sname] = sc
            tracks_out[sname] = {
                "group": "legacy_v1",
                "status": str(sb_status.get(sname, "unreferenced")),
                "bench_score": round(sc, 4) if sc is not None else None,
                "safe_pct": sp,
                "n_safe_units": n_s,
                "n_units": n_t,
                "steps": eff_legacy_steps,
            }

        for rname in DEV_V2_RAW_DIAG_TRACKS:
            sres = suites_map.get(rname)
            if isinstance(sres, Mapping):
                n_s, n_t, sp = _extract_legacy_suite_unit_counts(sres)
                total_safe_units += n_s
                total_eval_units += n_t
                flbl = sres.get("full_window_label")
                fw = (sres.get("windows") or {}).get(flbl) if isinstance(flbl, str) else {}
                raw_diag_out[rname] = {
                    "group": "raw_diag",
                    "status": str(sb_status.get(rname, "raw_only")),
                    "bench_score": _clean_float(sb_scores.get(rname)),
                    "safe_pct": sp,
                    "mean_loss": _clean_float(fw.get("mean_loss")) if isinstance(fw, Mapping) else None,
                    "n_safe_units": n_s,
                    "n_units": n_t,
                    "steps": eff_legacy_steps,
                }

    # 2. Track 7: `dev-siso-1x1` (reusing exact `scripts/eval_siso_dev.py`)
    siso_rep = evaluate_siso_dev(
        ctl,
        controller_meta=ctl_meta,
        steps=eff_siso_steps,
        n_per_cat=eff_siso_npc,
        device=dev,
        units=units,
    )
    details_out["dev_siso_1x1"] = siso_rep
    siso_units = siso_rep.get("units") or []
    siso_n_tot = len(siso_units)
    siso_n_safe = sum(1 for u in siso_units if bool(u.get("safe", False)))
    siso_sc = float(siso_rep["bench_score"])
    siso_sp = float(siso_rep["safe_pct"])
    total_safe_units += siso_n_safe
    total_eval_units += siso_n_tot
    track_safe_pcts.append(siso_sp)
    track_scores_map["dev-siso-1x1"] = siso_sc
    tracks_out["dev-siso-1x1"] = {
        "group": "new3_v2",
        "status": "scored",
        "bench_score": round(siso_sc, 4),
        "safe_pct": round(siso_sp, 2),
        "n_safe_units": int(siso_n_safe),
        "n_units": int(siso_n_tot),
        "steps": eff_siso_steps,
        "mean_loss": float(siso_rep["mean_loss"]),
        "hold_mean_loss": float(siso_rep["hold_mean_loss"]),
        "oracle_mean_loss": float(siso_rep["oracle_mean_loss"]),
    }

    # 3. Track 8: `dev-stitch-n48` (`N=48` `{P, U1, U2}` independent-loop stitching)
    stitch_rep = evaluate_stitch_n48(
        ctl,
        controller_meta=ctl_meta,
        steps=eff_stitch_steps,
        n_loops=eff_stitch_n_loops,
        n_targets=eff_stitch_n_targets,
        device=dev,
        units=units,
    )
    details_out["dev_stitch_n48"] = stitch_rep
    stitch_sc = float(stitch_rep["bench_score"])
    stitch_sp = float(stitch_rep["safe_pct"])
    stitch_n_safe = int(stitch_rep["n_safe_units"])
    stitch_n_tot = int(stitch_rep["n_total_units"])
    total_safe_units += stitch_n_safe
    total_eval_units += stitch_n_tot
    track_safe_pcts.append(stitch_sp)
    track_scores_map["dev-stitch-n48"] = stitch_sc
    tracks_out["dev-stitch-n48"] = {
        "group": "new3_v2",
        "status": "scored",
        "bench_score": round(stitch_sc, 4),
        "score_n1": float(stitch_rep["score_n1"]),
        "delta_1_to_48": float(stitch_rep["delta_1_to_48"]),
        "amp_ratio": float(stitch_rep["amp_ratio"]),
        "cos_a0": float(stitch_rep["cos_a0"]),
        "safe_pct": round(stitch_sp, 2),
        "loop0_safe_pct": float(stitch_rep["loop0_safe_pct"]),
        "companion_safe_pct": float(stitch_rep["companion_safe_pct"]),
        "n_safe_units": stitch_n_safe,
        "n_units": stitch_n_tot,
        "steps": eff_stitch_steps,
        "n_loops": eff_stitch_n_loops,
        "modes": {
            m: {
                "score_n1": float(mr["score_n1"]),
                "score_n48": float(mr["score_n48"]),
                "delta_1_to_48": float(mr["delta_1_to_48"]),
                "amp_ratio": float(mr["amp_ratio"]),
                "cos_a0": float(mr["cos_a0"]),
                "safe_pct": float(mr["safe_pct"]),
            }
            for m, mr in stitch_rep["modes"].items()
        },
    }

    # 4. Track 9: `dev-invariance-adaptation` (reusing exact `scripts/eval_invariance_adaptation.py`)
    inv_rep = evaluate_invariance_adaptation(
        ctl,
        controller_meta=ctl_meta,
        steps=eff_inv_steps,
        n_units=eff_inv_n_units,
        pre_steps=eff_inv_pre_steps,
        device=dev,
    )
    details_out["dev_invariance_adaptation"] = inv_rep
    inv_sum = summarize_invariance_adaptation_track(inv_rep)
    inv_sc = float(inv_sum["bench_score"])
    inv_sp = float(inv_sum["safe_pct"])
    inv_n_safe = int(inv_sum["n_safe_units"])
    inv_n_tot = int(inv_sum["n_total_units"])
    total_safe_units += inv_n_safe
    total_eval_units += inv_n_tot
    track_safe_pcts.append(inv_sp)
    track_scores_map["dev-invariance-adaptation"] = inv_sc
    tracks_out["dev-invariance-adaptation"] = {
        "group": "new3_v2",
        "status": "scored",
        "bench_score": round(inv_sc, 4),
        "safe_pct": round(inv_sp, 2),
        "n_safe_units": inv_n_safe,
        "n_units": inv_n_tot,
        "steps": eff_inv_steps,
        "pre_steps": eff_inv_pre_steps,
        "probe_a_score": float(inv_sum["probe_a_score"]),
        "probe_a_baseline_score": float(inv_sum["probe_a_baseline_score"]),
        "probe_b_score": float(inv_sum["probe_b_score"]),
        "invariance_du_rel_diff_pct": float(inv_sum["invariance_du_rel_diff_pct"]),
        "invariance_max_abs_score_drift": float(inv_sum["invariance_max_abs_score_drift"]),
        "adaptation_sign_consistency_pct": float(inv_sum["adaptation_sign_consistency_pct"]),
        "adaptation_amp_ratio": float(inv_sum["adaptation_amp_ratio"]),
        "probe_a_variants": inv_sum["probe_a_variants"],
        "probe_b_probes": inv_sum["probe_b_probes"],
    }

    agg = aggregate_dev_v2_scores(track_scores_map)
    overall_safe_pct = round(100.0 * total_safe_units / max(total_eval_units, 1), 2)
    mean_track_safe_pct = round(float(np.mean(track_safe_pcts)), 2) if track_safe_pcts else None
    elapsed_s = time.perf_counter() - t0
    refs_summary = get_dev_bench_refs_summary()

    report: dict[str, Any] = {
        "schema": DEV_V2_SCHEMA,
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": ctl_meta,
        "config": {
            "mode": ("only_new3_" + mode) if only_new3 else mode,
            "base_mode": mode,
            "only_new3": bool(only_new3),
            "device": dev,
            "units": units,
            "invariance_units": "physical",
            "legacy_steps": None if only_new3 else eff_legacy_steps,
            "legacy_n_scale": None if only_new3 else eff_legacy_n_scale,
            "siso_steps": eff_siso_steps,
            "siso_n_per_cat": eff_siso_npc,
            "stitch_steps": eff_stitch_steps,
            "stitch_n_loops": eff_stitch_n_loops,
            "stitch_n_targets": eff_stitch_n_targets,
            "inv_steps": eff_inv_steps,
            "inv_n_units": eff_inv_n_units,
            "inv_pre_steps": eff_inv_pre_steps,
            "elapsed_s": round(elapsed_s, 3),
        },
        "dev_v1_score": agg["dev_v1_score"],
        "dev_v2_new3_score": agg["dev_v2_new3_score"],
        "dev_v2_score": agg["dev_v2_score"],
        "safe_pct": overall_safe_pct,
        "mean_track_safe_pct": mean_track_safe_pct,
        "n_safe_units": int(total_safe_units),
        "n_total_units": int(total_eval_units),
        "n_scored_tracks": len([k for k, v in track_scores_map.items() if v is not None]),
        "scored_track_order": list(DEV_V2_NEW3_TRACKS if only_new3 else DEV_V2_SCORED_TRACKS),
        "legacy_report_bench_score": legacy_report_bench_score,
        "legacy_refs": refs_summary,
        "tracks": tracks_out,
        "raw_diag_tracks": raw_diag_out,
        "anti_overfit_audit": _DEV_V2_ANTI_OVERFIT_AUDIT,
        "details": details_out,
    }
    # Validate strict RFC-8259 serialization before returning
    _ = dumps_strict_json(report, indent=0)
    return report


# ==============================================================================
# Human-Readable Unified Summary Table Formatter
# ==============================================================================
def _fmt_score(val: Optional[float], width: int = 7) -> str:
    if val is None or not math.isfinite(float(val)):
        return f"{'n/a':>{width}}"
    return f"{float(val):{width}.2f}"


def _fmt_pct(val: Optional[float], width: int = 6) -> str:
    if val is None or not math.isfinite(float(val)):
        return f"{'n/a':>{width}}"
    return f"{float(val):{width - 1}.1f}%"


def format_dev_v2_summary_table(report: Mapping[str, Any]) -> str:
    """Format a crisp unified Pure-DEV v2 9-track summary table leading with 0-100 scores + Safety %."""
    ctl = report.get("controller") or {}
    cfg = report.get("config") or {}
    audit = report.get("anti_overfit_audit") or {}
    lrefs = report.get("legacy_refs") or {}

    v2_s = report.get("dev_v2_score")
    v1_s = report.get("dev_v1_score")
    n3_s = report.get("dev_v2_new3_score")
    safe_s = report.get("safe_pct")

    def _hdr_sc(v: Optional[float]) -> str:
        return f"{float(v):.2f}/100" if (v is not None and math.isfinite(float(v))) else "n/a"

    op_ref = lrefs.get("omniplan_dev_full720") if cfg.get("base_mode") == "full" else lrefs.get("omniplan_dev_screen384")
    op_str = f"{float(op_ref):.2f}" if (op_ref is not None and math.isfinite(float(op_ref))) else "n/a"

    lines = [
        f"=== AIO Pure-DEV v2 Extended Benchmark ({report.get('schema', DEV_V2_SCHEMA)}) | "
        f"controller={ctl.get('name', 'unknown')} | mode={cfg.get('mode')} | elapsed={cfg.get('elapsed_s', 0.0):.1f}s ===",
        f"Unified 0-100 Ruler (0=Hold, 100=Causal Oracle, per-unit [-100, +120]):",
        f"  dev_v2_score (9-track) = {_hdr_sc(v2_s)}  |  "
        f"dev_v1_score (legacy 6) = {_hdr_sc(v1_s)} (OmniPlan ref={op_str})  |  "
        f"dev_v2_new3_score = {_hdr_sc(n3_s)}",
        f"  Overall Safety = {_fmt_pct(safe_s).strip()} ({report.get('n_safe_units', 0)}/{report.get('n_total_units', 0)} units)",
        f"Anti-overfit: pure_dev_only={report.get('pure_dev_only')} | frozen_eval_touched={report.get('frozen_eval_touched')} | "
        f"new3_seeds={audit.get('new3_dev_seed_range')} | legacy_seeds={audit.get('legacy_dev_seed_range')} | "
        f"disjoint_from_bench_v2={audit.get('bench_v2_reserved_range')}",
        "",
        f"{'Track':<28} {'Group':<10} {'Score':>7}  {'Safe%':>6}  {'N':>4}  Key Diagnostics",
        "-" * 96,
    ]

    tracks = report.get("tracks") or {}
    for tname in DEV_V2_SCORED_TRACKS:
        if tname not in tracks:
            continue
        tr = tracks[tname]
        diag = ""
        if tname == "dev-siso-1x1":
            diag = (
                f"loss={tr.get('mean_loss', 0.0):.3f} "
                f"(Hold={tr.get('hold_mean_loss', 0.0):.2f}, Oracle={tr.get('oracle_mean_loss', 0.0):.2f})"
            )
        elif tname == "dev-stitch-n48":
            diag = (
                f"N1={tr.get('score_n1', 0.0):.2f} d1->48={tr.get('delta_1_to_48', 0.0):+.2f} "
                f"amp={tr.get('amp_ratio', 0.0):.2f}x cos={tr.get('cos_a0', 0.0):.2f}"
            )
        elif tname == "dev-invariance-adaptation":
            diag = (
                f"ProbeA={tr.get('probe_a_score', 0.0):.2f} (|dU|={tr.get('invariance_du_rel_diff_pct', 0.0):.2f}%) | "
                f"ProbeB={tr.get('probe_b_score', 0.0):.2f} (sgn={tr.get('adaptation_sign_consistency_pct', 0.0):.1f}%, "
                f"amp={tr.get('adaptation_amp_ratio', 0.0):.2f}x)"
            )
        else:
            diag = f"steps={tr.get('steps')} status={tr.get('status')}"
        lines.append(
            f"{tname:<28} {str(tr.get('group', '')):<10} {_fmt_score(tr.get('bench_score'))}  "
            f"{_fmt_pct(tr.get('safe_pct'))}  {int(tr.get('n_units', 0)):>4}  {diag}"
        )

    raw_diag = report.get("raw_diag_tracks") or {}
    for rname, rd in raw_diag.items():
        sc_cell = f"{'RAW':>7}" if rd.get("bench_score") is None else _fmt_score(rd.get("bench_score"))
        ml = rd.get("mean_loss")
        ml_s = f"mean_loss={float(ml):.3f}" if (ml is not None and math.isfinite(float(ml))) else "mean_loss=n/a"
        lines.append(
            f"{rname:<28} {'raw_diag':<10} {sc_cell}  {_fmt_pct(rd.get('safe_pct'))}  "
            f"{int(rd.get('n_units', 0)):>4}  {ml_s} (excluded from 9-track mean)"
        )

    lines.append("-" * 96)
    lines.append(
        f"{'SUMMARY (dev_v1_score /6)':<28} {'legacy_v1':<10} {_fmt_score(v1_s)}  {'':>6}  {'':>4}  6 legacy full_720 suites"
    )
    lines.append(
        f"{'SUMMARY (dev_v2_new3 /3)':<28} {'new3_v2':<10} {_fmt_score(n3_s)}  {'':>6}  {'':>4}  siso + stitch-n48 + inv-adapt"
    )
    lines.append(
        f"{'HEADLINE (dev_v2_score /9)':<28} {'all_9':<10} {_fmt_score(v2_s)}  {_fmt_pct(safe_s)}  "
        f"{int(report.get('n_total_units', 0)):>4}  unweighted 9-track Pure-DEV v2 mean"
    )

    # Compact detail blocks for Track 8 (P/U1/U2) and Track 9 (Probe A / Probe B)
    st_tr = tracks.get("dev-stitch-n48")
    if isinstance(st_tr, Mapping) and isinstance(st_tr.get("modes"), Mapping):
        lines.extend([
            "",
            f"[Track 8 Detail: dev-stitch-n48 (N={st_tr.get('n_loops')}, steps={st_tr.get('steps')})]",
            f"{'Mode':<6} {'N=1':>7} {'N=48':>7} {'d1->48':>8} {'amp':>7} {'cos_a0':>7} {'Safe%':>6}",
            "-" * 54,
        ])
        for mname, mr in st_tr["modes"].items():
            lines.append(
                f"{mname:<6} {mr['score_n1']:>7.2f} {mr['score_n48']:>7.2f} "
                f"{mr['delta_1_to_48']:>+8.2f} {mr['amp_ratio']:>6.2f}x {mr['cos_a0']:>7.2f} {mr['safe_pct']:>5.1f}%"
            )

    iv_tr = tracks.get("dev-invariance-adaptation")
    if isinstance(iv_tr, Mapping):
        pa_v = iv_tr.get("probe_a_variants") or {}
        pb_p = iv_tr.get("probe_b_probes") or {}
        if pa_v or pb_p:
            lines.extend(["", "[Track 9 Detail: dev-invariance-adaptation (Probe A & Probe B)]"])
            for vname, vr in pa_v.items():
                lines.append(
                    f"  ProbeA/{vname:<18}: Score={vr['bench_score']:>6.2f}  Safe={vr['safe_pct']:>5.1f}%  "
                    f"Drift={vr['score_drift']:>+6.2f}  |dU|_rel={vr['du_phys_rel_diff_pct']:>6.2f}%"
                )
            for pname, pr in pb_p.items():
                lines.append(
                    f"  ProbeB/{pname:<18}: Score={pr['bench_score']:>6.2f}  Safe={pr['safe_pct']:>5.1f}%  "
                    f"Nom={pr['nom_bench_score']:>6.2f}  Sgn={pr['adaptation_sign_consistency_pct']:>5.1f}%  "
                    f"AmpR={pr['adaptation_amp_ratio']:>5.2f}x"
                )

    return "\n".join(lines) + "\n"


__all__ = [
    "DEV_V2_SCHEMA",
    "STITCH_N48_SCHEMA",
    "BENCH_V2_SEED_RANGE",
    "PURE_DEV_V2_NEW3_SEED_RANGE",
    "DEV_V1_SCORED_TRACKS",
    "DEV_V2_NEW3_TRACKS",
    "DEV_V2_SCORED_TRACKS",
    "DEV_V2_RAW_DIAG_TRACKS",
    "PROBE_A_SCORED_VARIANTS",
    "PROBE_B_SCORED_PROBES",
    "STITCH_MODES",
    "STITCH_COMPANION_SEED",
    "STITCH_PERM_SEED_BASE",
    "StitchTargetSpec",
    "STITCH_N48_TARGETS",
    "verify_dev_v2_disjointness",
    "resolve_device",
    "normalize_dev_v2_controller",
    "load_dev_v2_controller",
    "evaluate_stitch_n48",
    "summarize_invariance_adaptation_track",
    "aggregate_dev_v2_scores",
    "evaluate_dev_v2",
    "format_dev_v2_summary_table",
]
