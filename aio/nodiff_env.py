"""Zero-differentiable black-box environment pool, public-observer MPC teacher,
Belief-Aware Asymmetric Critic `V(s_t, b_t)`, and decoupled async sequence replay buffer.

Strictly enforces the AIOGym2 constitutional pivot (2026-11-29):
  - `hflash` is invoked ONLY under `torch.no_grad()` (zero simulator autograd graphs).
  - Unlocks all 18 MIT `mech-dev` mechanistic families (20-30% share) alongside synthetic
    `nodiff_curriculum` (70-80% share, including `step_load_shock`), while strictly blocking
    all 14 `mech-heldout`, all 6 `contrib_suite`, external NeqSim/DWSIM suites, and eval seeds.
  - `PublicMPCTeacher` (training-side only, removed at deploy) uses a 100% public-instrument
    offset-free disturbance observer (`StaticMPC` / `AdaptiveMPC` / delayed-relin `S_pub` only)
    and NEVER peeks at unmeasured load truth (`state.d` / `disturbance_true`).
  - `AsyncBatchPrefetcher` decouples slow CPU prior/mechanistic batch construction and teacher
    commissioning from parallel `(B, T)` GPU `SeqAIO.steps_parallel` learning.
"""
from __future__ import annotations

import collections
import concurrent.futures
import math
import multiprocessing as mp
import os
import queue
import sys
import threading
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import hflash
from aio import interface as IF
from aio import net as N
from aio import seqnet as SQ
from aio.frame import canonical
from aio.hflash_adapter import (
    hflash_public_masks,
    hflash_rel_labels,
    obs_to_aio_packet,
    physics_state_to_priv_features,
)
from hflash.bench.suites import (
    MECH_DEV_FAMILIES,
    MECH_HELDOUT_FAMILIES,
    MECH_INDUSTRIAL_FAMILIES,
)
from hflash.control.baselines import AdaptiveMPC, StaticMPC
from hflash.control.dmc import DMCSolver, effective_horizon, step_responses
from hflash.control.oracle import _active_actuator_faults
from hflash.core.rng import _mix as _hf_mix, _s64 as _hf_s64
from hflash.core.types import HORIZON, FaultSpec, MechGroupRuntime, ProcessBatch, SimState
from hflash.plants.pretrain_suite import MECH_PRETRAIN_FAMILIES
from hflash.plants.prior import FAMILY_IDS, MIXTURES, Menu
from hflash.plants.registry import REGISTRY as HF_PLANT_REGISTRY
from hflash.protocol.obs import Obs, PublicSpec, make_spec, permute_action

# ==============================================================================
# 1. Strict Zero-Leakage Isolation Guards
# ==============================================================================
ALLOWED_MECH_DEV: tuple[str, ...] = tuple(MECH_DEV_FAMILIES)
ALLOWED_MECH_TRAIN: tuple[str, ...] = tuple(MECH_DEV_FAMILIES) + tuple(MECH_PRETRAIN_FAMILIES)
ALLOWED_MECH_DEV_SET: frozenset[str] = frozenset(ALLOWED_MECH_DEV)
ALLOWED_MECH_TRAIN_SET: frozenset[str] = frozenset(ALLOWED_MECH_TRAIN)
FORBIDDEN_EVAL_FAMILIES: frozenset[str] = frozenset(MECH_HELDOUT_FAMILIES) | frozenset(MECH_INDUSTRIAL_FAMILIES)
FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "experiments.external_dynamics",
    "neqsim",
    "dwsim",
)

# H5 eval seeds live in 500_000..600_000; val_slices_v2 live in 2_000_000..2_010_000.
# Training seeds are mapped strictly into [TRAIN_SEED_MIN, TRAIN_SEED_MAX].
TRAIN_SEED_MIN: int = 10_000_000
TRAIN_SEED_MAX: int = 150_000_000
DEV_VAL_SEED_RANGE: tuple[int, int] = (900_000, 909_999)
EVAL_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (500_000, 600_000),
    (2_000_000, 2_020_000),
)


def sample_train_mech_drift_config(
    rng: torch.Generator,
    *,
    include_sensor_faults: bool = True,
) -> dict[str, Any]:
    """Sample a wide, randomized training wear/stiction/lag/fault/disturbance regime.

    Deliberately decoupled from `hflash.bench.suites` exam hyperparameters: spans three
    continuous severity tiers — mild commissioning wear (25%), moderate industrial drift
    (45%), and severe harsher-than-exam degradation (30%) — so policies never overfit to a
    single disturbance intensity.
    """

    def _u(lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * float(torch.rand(1, generator=rng).item()))

    tier_u = float(torch.rand(1, generator=rng).item())
    if tier_u < 0.25:
        # Tier A: mild commissioning / light wear (milder than exam)
        valve_cfg = {
            "curve": _u(0.10, 0.40),
            "lag": _u(0.10, 0.40),
            "stick": _u(0.05, 0.25),
            "wear": _u(0.15, 0.50),
            "stick_scale": _u(0.50, 0.95),
            "lag_scale": _u(0.50, 0.95),
            "gain_drift_scale": _u(0.40, 0.85),
        }
        act_fault_p = _u(0.05, 0.25)
        sens_fault_p = _u(0.05, 0.22)
        periodic_p = 0.25
        menu = Menu(
            rate=(_u(0.75, 1.05), _u(0.45, 0.70), _u(0.75, 1.05), _u(1.10, 1.40), _u(0.35, 0.55)),
            pace=_u(0.85, 1.15),
            move=_u(0.85, 1.10),
            step=_u(0.85, 1.10),
            proc=_u(0.80, 1.05),
            wander=_u(0.85, 1.15),
            exc=_u(0.05, 0.14),
            heavy=_u(0.45, 0.85),
            shift=_u(0.50, 0.90),
        )
    elif tier_u < 0.70:
        # Tier B: broad moderate-to-heavy industrial degradation
        valve_cfg = {
            "curve": _u(0.30, 0.75),
            "lag": _u(0.30, 0.75),
            "stick": _u(0.20, 0.55),
            "wear": _u(0.45, 0.90),
            "stick_scale": _u(0.80, 1.50),
            "lag_scale": _u(0.80, 1.50),
            "gain_drift_scale": _u(0.75, 1.35),
        }
        act_fault_p = _u(0.20, 0.55)
        sens_fault_p = _u(0.18, 0.48)
        periodic_p = 0.45
        menu = Menu(
            rate=(_u(0.90, 1.25), _u(0.50, 0.75), _u(0.85, 1.20), _u(1.25, 1.65), _u(0.40, 0.65)),
            pace=_u(0.80, 1.30),
            move=_u(0.95, 1.35),
            step=_u(0.95, 1.35),
            proc=_u(0.95, 1.30),
            wander=_u(1.00, 1.45),
            exc=_u(0.10, 0.24),
            heavy=_u(0.80, 1.30),
            shift=_u(0.80, 1.30),
        )
    else:
        # Tier C: severe / harsher-than-exam industrial stress
        valve_cfg = {
            "curve": _u(0.60, 0.95),
            "lag": _u(0.60, 0.95),
            "stick": _u(0.45, 0.85),
            "wear": _u(0.75, 1.00),
            "stick_scale": _u(1.25, 2.40),
            "lag_scale": _u(1.25, 2.40),
            "gain_drift_scale": _u(1.15, 1.95),
        }
        act_fault_p = _u(0.50, 0.80)
        sens_fault_p = _u(0.40, 0.72)
        periodic_p = 0.65
        menu = Menu(
            rate=(_u(1.10, 1.50), _u(0.60, 0.85), _u(1.05, 1.45), _u(1.45, 1.90), _u(0.50, 0.75)),
            pace=_u(0.75, 1.50),
            move=_u(1.20, 1.75),
            step=_u(1.20, 1.75),
            proc=_u(1.15, 1.65),
            wander=_u(1.25, 1.85),
            exc=_u(0.18, 0.36),
            heavy=_u(1.15, 1.75),
            shift=_u(1.15, 1.75),
        )

    out: dict[str, Any] = {
        "menu": menu,
        "valve_cfg": valve_cfg,
        "actuator_fault_prob": act_fault_p,
        "periodic_disturbance": bool(float(torch.rand(1, generator=rng).item()) < periodic_p),
    }
    if include_sensor_faults:
        out["faults_prob"] = sens_fault_p
    return out

_DRIFT_NONLINEAR_FIDS: frozenset[int] = frozenset(
    FAMILY_IDS[name]
    for name in ("strong_nonlinear", "grade_transition", "turndown")
    if name in FAMILY_IDS
)


def has_bc_eligible_episodes(ready: "ReadyBatch") -> bool:
    """Return True iff `ready` contains at least one told, non-mech, non-drift/non-nonlinear episode
    eligible for clean on-teacher-policy StaticMPC BC (routes pure drift/fault batches directly to PPO)."""
    if ready.is_mech:
        return False
    elig = ~ready.unpaired.bool().cpu()
    if getattr(ready.batch, "family_id", None) is not None:
        fids = ready.batch.family_id.detach().cpu()
        for bad_fid in _DRIFT_NONLINEAR_FIDS:
            elig = elig & (fids != int(bad_fid))
    return bool(elig.any())

# Belief summary feature widths for BeliefPrivCritic V(s_t, b_t)
BELIEF_CV: int = 4
BELIEF_MV: int = 4
BELIEF_G: int = 5


def sanitize_train_seed(raw_seed: int) -> int:
    """Map any integer seed deterministically into the disjoint training seed band [10M, 150M]."""
    mixed = ((int(raw_seed) * 2654435761) ^ (int(raw_seed) >> 13) ^ 0x5A17C93) & 0x7FFFFFFF
    span = TRAIN_SEED_MAX - TRAIN_SEED_MIN + 1
    seed = TRAIN_SEED_MIN + (mixed % span)
    assert_train_seed_disjoint(seed)
    return seed


def assert_train_seed_disjoint(seed: int) -> None:
    s = int(seed)
    for lo, hi in (*EVAL_SEED_RANGES, DEV_VAL_SEED_RANGE):
        if lo <= s <= hi:
            raise ValueError(f"Training seed {s} collides with reserved eval range [{lo}, {hi}]")


def assert_zero_leakage(
    batch: Optional[ProcessBatch] = None,
    *,
    plant_names: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
    check_imports: bool = True,
) -> None:
    """Hard runtime isolation guard blocking heldout/contrib/external suites and eval seeds."""
    if check_imports:
        for mod_name in tuple(sys.modules.keys()):
            for pref in FORBIDDEN_MODULE_PREFIXES:
                if mod_name == pref or mod_name.startswith(pref + "."):
                    raise RuntimeError(f"Zero-leakage violation: forbidden module {mod_name!r} loaded during training")

    if seed is not None:
        assert_train_seed_disjoint(seed)

    names: list[str] = []
    if plant_names is not None:
        names.extend(str(p) for p in plant_names)
    if batch is not None:
        meta_names = batch.meta.get("plant_names") if isinstance(batch.meta, dict) else None
        if meta_names is not None:
            names.extend(str(p) for p in meta_names)
        for mg in getattr(batch, "mech_groups", ()):
            m_obj = getattr(mg, "m", None)
            if m_obj is not None and getattr(m_obj, "plants", None) is not None:
                for pl in m_obj.plants:
                    p_name = getattr(pl, "name", None)
                    if p_name is not None:
                        names.append(str(p_name))
            else:
                p_name = getattr(mg, "name", None) or getattr(getattr(mg, "plant", None), "name", None)
                if p_name is not None:
                    names.append(str(p_name))

    for name in names:
        low = name.lower()
        info = HF_PLANT_REGISTRY.get(low)
        is_allowed = (
            low not in FORBIDDEN_EVAL_FAMILIES
            and low in ALLOWED_MECH_TRAIN_SET
            and (info is None or (info.split == "train" and not info.heldout))
        )
        if not is_allowed:
            raise RuntimeError(
                f"Zero-leakage violation: mechanistic plant {name!r} is NOT in ALLOWED_MECH_TRAIN (26 MIT train families)"
            )


def _batch_public_spec(batch: ProcessBatch, *, paired: bool = True) -> PublicSpec:
    dt = float(batch.c["dt"][0].item()) if "dt" in batch.c else 1.0
    return make_spec(batch.ncv, batch.nmv, dt=dt, units="normalized", paired=paired)


def _select_aio_shape(ncv: int, nmv: int) -> tuple[int, int]:
    for s_ncv, s_nmv in IF.SHAPES:
        if ncv <= s_ncv and nmv <= s_nmv:
            return s_ncv, s_nmv
    raise ValueError(f"Unsupported shape ({ncv}, {nmv}) exceeding {IF.SHAPES[-1]}")


# ==============================================================================
# 2. Public-Instrument Offset-Free MPC Teacher (Training-Side Only)
# ==============================================================================
class PublicMPCTeacher:
    """Realizable offset-free disturbance-observer MPC teacher (training-side only, removed at deploy).

    Modes:
      - `public_mpc` (default): `StaticMPC` 100% public-instrument offset-free disturbance observer
        (`_y_free` updated STRICTLY from public `obs`) with crisp `move_suppression=0.65`, plus
        optional delayed local-slope (`S_pub` only) refresh on drifting/nonlinear batches (`strong_nonlinear`,
        `grade_transition`, `turndown`, or `mech_groups`) WITHOUT ever touching `_y_free` or peeking
        at unmeasured load truth (`state.d` / `disturbance_true`).
      - `static`: pure frozen `t=0` `StaticMPC` (never touches `batch`/`state` in `act`).
      - `adaptive`: pure online forgetting-factor RLS-DMC `AdaptiveMPC` (never touches `batch`/`state`).
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        batch: ProcessBatch,
        *,
        mode: str = "public_mpc",
        horizon: int = 60,
        move_suppression: float = 1.05,
        bias_gain: float = 0.65,
        integ_l1: float = 0.55,
        integ_l2: float = 0.08,
        spike_gate: float = 4.0,
        zone_backoff: float = 0.20,
        relinearize_every: int = 10,
        relin_delay: int = 4,
    ) -> None:
        if mode not in ("public_mpc", "static", "adaptive"):
            raise ValueError(f"Unknown teacher mode {mode!r}; expected 'public_mpc', 'static', or 'adaptive'")
        self.mode = mode
        self.horizon_cfg = int(horizon)
        self.move_suppression = float(move_suppression)
        self.bias_gain = float(bias_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.spike_gate = float(spike_gate)
        self.zone_backoff = float(zone_backoff)
        self.relinearize_every = max(0, int(relinearize_every))
        self.relin_delay = max(0, int(relin_delay))

        eff_h = effective_horizon(batch, self.horizon_cfg, seg=0)
        nom = step_responses(batch, seg=0, k=0, horizon=eff_h, apply_public_perm=True).to_nominal_model()
        self.gain_pub: torch.Tensor = nom.gain_pub.detach().float().clone()  # (B, ncv, nmv) public order
        self._eff_h: int = eff_h
        self._needs_relin: bool = self._detect_needs_relin(batch)
        self._last_relin_k: int = 0

        if mode == "adaptive":
            self._ctl: Any = AdaptiveMPC(
                nom,
                horizon=eff_h,
                move_suppression=self.move_suppression,
                bias_gain=self.bias_gain,
                integ_l1=self.integ_l1,
                integ_l2=self.integ_l2,
                zone_backoff=self.zone_backoff,
            )
        else:
            self._ctl = StaticMPC(
                nom,
                horizon=eff_h,
                move_suppression=self.move_suppression,
                bias_gain=self.bias_gain,
                integ_l1=self.integ_l1,
                integ_l2=self.integ_l2,
                spike_gate=self.spike_gate,
                zone_backoff=self.zone_backoff,
                use_steady_layer=True,
                use_dv_ff=True,
            )
        self._ctl.reset(_batch_public_spec(batch, paired=True))

    def _detect_needs_relin(self, batch: ProcessBatch) -> bool:
        if self.mode != "public_mpc" or self.relinearize_every <= 0:
            return False
        if len(getattr(batch, "mech_groups", ())) > 0:
            return True
        fids = getattr(batch, "family_id", None)
        if fids is not None:
            for fid in fids.detach().cpu().tolist():
                if int(fid) in _DRIFT_NONLINEAR_FIDS:
                    return True
        if "curve_kind" in batch.c and bool((batch.c["curve_kind"] != 0).any()):
            return True
        return False

    def to(self, device: torch.device | str) -> "PublicMPCTeacher":
        """Move teacher step-response matrices & DMC solver to `device` for fast batched rollouts."""
        dev = torch.device(device)
        self.gain_pub = self.gain_pub.to(device=dev)
        if isinstance(self._ctl, StaticMPC):
            if self._ctl._S_pub.device != dev:
                self._ctl._S_pub = self._ctl._S_pub.to(device=dev)
                self._ctl._Sd_pub = self._ctl._Sd_pub.to(device=dev)
                self._ctl._integ = self._ctl._integ.to(device=dev)
                self._ctl._zwr = self._ctl._zwr.to(device=dev)
                self._ctl._solver = DMCSolver(
                    self._ctl._S_pub,
                    horizon=self._ctl.horizon,
                    move_suppression=self._ctl.move_suppression,
                    zone_backoff=self._ctl.zone_backoff,
                    use_steady_layer=self._ctl.use_steady_layer,
                    integ=self._ctl._integ,
                    zone_weight_ratio=self._ctl._zwr,
                )
        return self

    def reset(self, batch: ProcessBatch) -> None:
        self._last_relin_k = 0
        self._needs_relin = self._detect_needs_relin(batch)
        self._ctl.reset(_batch_public_spec(batch, paired=True))

    def resume(self, batch: ProcessBatch) -> None:
        self._last_relin_k = 0
        self._needs_relin = self._detect_needs_relin(batch)
        self._ctl.resume(_batch_public_spec(batch, paired=True))

    def restart(self, failed_mask: torch.Tensor) -> None:
        if hasattr(self._ctl, "restart"):
            self._ctl.restart(failed_mask)

    @torch.no_grad()
    def _maybe_refresh_local_slope(self, batch: ProcessBatch, state: Optional[SimState], k: int) -> None:
        """Refresh ONLY local step-response matrix `(S_pub, Sd_pub, DMCSolver)` on nonlinear/drifting
        plants with causal delay; NEVER alters `_y_free` (100% public-instrument disturbance observer)."""
        if not self._needs_relin or not isinstance(self._ctl, StaticMPC):
            return
        if k < self.relin_delay or (k - self._last_relin_k) < self.relinearize_every:
            return
        # Ensure we wait at least `relin_delay` steps after any segment transition
        seg = batch.seg_at(k)
        seg_k = batch.seg_k[batch.ar, seg]
        if bool(((k - seg_k) < self.relin_delay).all()) and k > 0:
            return
        fz = batch.freeze_at(k)
        # On synthetic plants, pass `state` only for nonlinear output curves (never uses state.d for _y_free!)
        # On mech plants, linearize around current ODE state.
        use_state = state if (len(batch.mech_groups) > 0 or ("curve_kind" in batch.c and bool((batch.c["curve_kind"] != 0).any()))) else None
        sr = step_responses(fz, seg=0, k=0, horizon=self._eff_h, state=use_state, apply_public_perm=True)
        nom = sr.to_nominal_model()
        dev = self._ctl._S_pub.device
        dt = self._ctl._S_pub.dtype
        self._ctl._S_pub = nom.S_pub.to(device=dev, dtype=dt)
        self._ctl._Sd_pub = nom.Sd_pub.to(device=dev, dtype=dt)
        self._ctl._integ = nom.integ.to(device=dev)
        self._ctl._zwr = nom.zone_weight_ratio.to(device=dev, dtype=dt)
        self._ctl._solver = DMCSolver(
            self._ctl._S_pub,
            horizon=self._ctl.horizon,
            move_suppression=self._ctl.move_suppression,
            zone_backoff=self._ctl.zone_backoff,
            use_steady_layer=self._ctl.use_steady_layer,
            integ=self._ctl._integ,
            zone_weight_ratio=self._ctl._zwr,
        )
        self.gain_pub = nom.gain_pub.detach().float().to(device=dev)
        self._last_relin_k = int(k)

    @torch.no_grad()
    def act(
        self,
        obs: Obs,
        *,
        batch: Optional[ProcessBatch] = None,
        state: Optional[SimState] = None,
        k: int = 0,
    ) -> torch.Tensor:
        """Compute teacher move `(B, nmv)` in public MV order in `[-1, 1]`."""
        if batch is not None and self._needs_relin:
            self._maybe_refresh_local_slope(batch, state, k)
        obs_in = obs
        if batch is not None and self.mode == "public_mpc" and batch.faults is not None and batch.faults.n_slots > 0:
            fz = batch.freeze_at(k)
            stick_mv, _ = _active_actuator_faults(fz)
            if bool(stick_mv.any()):
                stick_pub = (
                    (permute_action(stick_mv.to(dtype=batch.dtype), batch.mv_perm) > 0.5)
                    if batch.mv_perm is not None
                    else stick_mv
                )
                obs_in = dict(obs)
                mvm_t = obs["mv_mask"]
                dev_m = mvm_t.device if isinstance(mvm_t, torch.Tensor) else batch.device
                dt_m = mvm_t.dtype if isinstance(mvm_t, torch.Tensor) else torch.float32
                obs_in["mv_mask"] = mvm_t * (~stick_pub.to(device=dev_m)).to(dtype=dt_m)
        a = self._ctl.act(obs_in)
        return a.nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)


# ==============================================================================
# 3. Belief-Aware Asymmetric Critic V(s_t, b_t) for Stage B (PPO / GRPO)
# ==============================================================================
def _permute_priv_to_public(
    batch: ProcessBatch,
    p_cv: torch.Tensor,
    p_mv: torch.Tensor,
    p_ed: torch.Tensor,
    p_cm: torch.Tensor,
    p_mm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute canonical `physics_state_to_priv_features` tensors into PUBLIC slot order
    so every CV/MV slot aligns 1-to-1 with `obs_raw`, `rows_mask`, `mv_mask`, and Actor's
    `rel_feat_last` (`belief_cv`, `belief_mv`) under `permute_slots=True`."""
    rp = getattr(batch, "row_perm", None)
    mp = getattr(batch, "mv_perm", None)
    if rp is not None:
        r_idx = rp.to(device=p_cv.device, dtype=torch.long)
        if r_idx.ndim == 1:
            p_cv = p_cv.index_select(1, r_idx)
            p_cm = p_cm.index_select(1, r_idx)
            p_ed = p_ed.index_select(1, r_idx)
        else:
            p_cv = torch.gather(p_cv, 1, r_idx.unsqueeze(-1).expand_as(p_cv))
            p_cm = torch.gather(p_cm, 1, r_idx)
            p_ed = torch.gather(p_ed, 1, r_idx[:, :, None, None].expand(-1, -1, p_ed.shape[2], p_ed.shape[3]))
    if mp is not None:
        m_idx = mp.to(device=p_mv.device, dtype=torch.long)
        if m_idx.ndim == 1:
            p_mv = p_mv.index_select(1, m_idx)
            p_mm = p_mm.index_select(1, m_idx)
            p_ed = p_ed.index_select(2, m_idx)
        else:
            p_mv = torch.gather(p_mv, 1, m_idx.unsqueeze(-1).expand_as(p_mv))
            p_mm = torch.gather(p_mm, 1, m_idx)
            p_ed = torch.gather(p_ed, 2, m_idx[:, None, :, None].expand(-1, p_ed.shape[1], -1, p_ed.shape[3]))
    return p_cv, p_mv, p_ed, p_cm, p_mm


@torch.no_grad()
def extract_belief_features(
    rel_feat: Optional[torch.Tensor],
    cv_mask: torch.Tensor,
    mv_mask: torch.Tensor,
    unpaired: torch.Tensor,
    unit_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract actor DeltaNet belief & epistemic-uncertainty summaries `(belief_cv, belief_mv, belief_g)`.

    Reads `SeqAIO`'s exact `rel_feat` tensor (`(B, ncv, nmv, 20|24)`):
      - `rel_feat[..., 19]` = `log1p(k_var.sum(-1))` (exact per-MV excitation / identification certainty)
      - `rel_feat[..., 18]` = `asinh(2 * |E_n|.sum(-1))` (identified coupling magnitude)
      - `rel_feat[..., 16]` = `asinh(2 * E_imp.sum(-1))` (signed step-gain estimate)
    Returns:
      - `belief_cv`: `(B, ncv, BELIEF_CV=4)`
      - `belief_mv`: `(B, nmv, BELIEF_MV=4)`
      - `belief_g`:  `(B, BELIEF_G=5)` (includes `log1p(unit_scale)` for per-unit Hold-normalized RL)
    """
    b, ncv = cv_mask.shape
    nmv = mv_mask.shape[1]
    dev = cv_mask.device
    cm = cv_mask.float()
    mm = mv_mask.float()
    unp = unpaired.float().to(dev)
    log_scale = (
        torch.log1p(unit_scale.float().to(dev).clamp_min(0.0))
        if unit_scale is not None
        else torch.zeros_like(unp)
    )

    if rel_feat is None:
        return (
            torch.zeros(b, ncv, BELIEF_CV, dtype=torch.float32, device=dev),
            torch.zeros(b, nmv, BELIEF_MV, dtype=torch.float32, device=dev),
            torch.stack((unp, torch.ones_like(unp), torch.zeros_like(unp), torch.zeros_like(unp), log_scale), dim=-1),
        )

    rf = rel_feat.float()
    # Crop or pad if rel_feat uses padded AIO shape vs raw batch shape
    rf_ncv, rf_nmv = rf.shape[1], rf.shape[2]
    if rf_ncv > ncv or rf_nmv > nmv:
        rf = rf[:, :ncv, :nmv]
    elif rf_ncv < ncv or rf_nmv < nmv:
        rf = F.pad(rf, (0, 0, 0, nmv - rf_nmv, 0, ncv - rf_ncv))

    pair_m = cm[:, :, None] * mm[:, None, :]
    n_mv_act = mm.sum(-1, keepdim=True).clamp_min(1.0)
    n_cv_act = cm.sum(-1, keepdim=True).clamp_min(1.0)

    # Index 18: identified gain energy |E|; index 16: signed step gain; index 19: log1p(k_var)
    gain_mag = rf[..., 18].abs() * pair_m
    gain_sgn = rf[..., 16] * pair_m
    kvar_log = rf[:, 0, :, 19].clamp_min(0.0) * mm  # identical across CV rows

    # Per-CV belief features (4)
    cv_gain_mean = gain_mag.sum(dim=2) / n_mv_act
    cv_gain_max = gain_mag.amax(dim=2)
    cv_sgn_std = ((gain_sgn - (gain_sgn.sum(dim=2, keepdim=True) / n_mv_act[:, :, None])) ** 2 * pair_m).sum(dim=2)
    cv_sgn_std = (cv_sgn_std / n_mv_act).clamp_min(1e-8).sqrt()
    cv_unp = unp[:, None].expand(b, ncv)
    belief_cv = torch.stack((cv_gain_mean, cv_gain_max, cv_sgn_std, cv_unp), dim=-1) * cm[..., None]

    # Per-MV belief features (4)
    mv_gain_mean = gain_mag.sum(dim=1) / n_cv_act
    mv_gain_max = gain_mag.amax(dim=1)
    mv_low_exc = ((kvar_log < 0.08).float()) * mm  # high epistemic uncertainty indicator
    mv_unp = unp[:, None].expand(b, nmv)
    belief_mv = torch.stack((kvar_log, mv_gain_mean, mv_gain_max, mv_low_exc * (0.5 + 0.5 * mv_unp)), dim=-1) * mm[..., None]

    # Global belief summary (5)
    frac_unprobed = mv_low_exc.sum(dim=1) / n_mv_act[:, 0]
    mean_kvar = kvar_log.sum(dim=1) / n_mv_act[:, 0]
    mean_gain = gain_mag.sum(dim=(1, 2)) / (n_cv_act[:, 0] * n_mv_act[:, 0])
    belief_g = torch.stack((unp, frac_unprobed, mean_kvar, mean_gain, log_scale), dim=-1)

    return belief_cv, belief_mv, belief_g


class BeliefPrivCritic(nn.Module):
    """Belief-Aware Asymmetric Critic `V(s_t, b_t)` for Stage B black-box RL (PPO / GRPO).

    Takes exact simulator physics state `physics_state_to_priv_features` (`PRIV_CV=25, PRIV_MV=10,
    PRIV_EDGE=4, PRIV_G=2`) concatenated with actor DeltaNet belief/uncertainty summary
    (`BELIEF_CV=4, BELIEF_MV=4, BELIEF_G=4`). Size-agnostic across 12x5, 24x10, 48x20.
    Predicts scalar discounted return `V(s_t, b_t)` in normalized reward coordinates.
    """

    privileged = True

    def __init__(self, d: int = 256, layers: int = 2, nheads: int = 4) -> None:
        super().__init__()
        self.d = int(d)
        cv_dim = N.PRIV_CV + BELIEF_CV
        mv_dim = N.PRIV_MV + BELIEF_MV
        g_dim = N.PRIV_G + BELIEF_G
        self.cv_in = nn.Sequential(nn.Linear(cv_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.mv_in = nn.Sequential(nn.Linear(mv_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.g_in = nn.Linear(g_dim, d)
        self.blocks = nn.ModuleList([N._PrivBlock(d, nheads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head_norm = nn.LayerNorm(3 * d + g_dim)
        self.head = nn.Sequential(
            nn.Linear(3 * d + g_dim, d),
            nn.SiLU(),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        cv_feat: torch.Tensor,
        mv_feat: torch.Tensor,
        edge: torch.Tensor,
        cm: torch.Tensor,
        mm: torch.Tensor,
        g: torch.Tensor,
        belief_cv: torch.Tensor,
        belief_mv: torch.Tensor,
        belief_g: torch.Tensor,
    ) -> torch.Tensor:
        """Leading shape `(..., ncv, ...)` -> `(...,)` scalar value estimate `V(s_t, b_t)`."""
        lead = cv_feat.shape[:-2]
        ncv, nmv = cv_feat.shape[-2], mv_feat.shape[-2]
        cv_in_t = torch.cat((cv_feat, belief_cv), dim=-1).reshape(-1, ncv, N.PRIV_CV + BELIEF_CV)
        mv_in_t = torch.cat((mv_feat, belief_mv), dim=-1).reshape(-1, nmv, N.PRIV_MV + BELIEF_MV)
        ed = edge.reshape(-1, ncv, nmv, N.PRIV_EDGE)
        cm_f = cm.reshape(-1, ncv)
        mm_f = mm.reshape(-1, nmv)
        g_in_t = torch.cat((g, belief_g), dim=-1).reshape(-1, N.PRIV_G + BELIEF_G)

        on = torch.cat((cm_f, mm_f), dim=1)
        x = torch.cat((self.cv_in(cv_in_t), self.mv_in(mv_in_t)), dim=1) + self.g_in(g_in_t)[:, None, :]
        x = x * on[..., None]
        for blk in self.blocks:
            x = blk(x, on, ed, ncv)
        x = self.norm(x) * on[..., None]

        cv_h, mv_h = x[:, :ncv], x[:, ncv:]
        cv_mean = (cv_h * cm_f[..., None]).sum(1) / cm_f.sum(1, keepdim=True).clamp_min(1.0)
        cv_max = cv_h.masked_fill(~(cm_f[..., None] > 0), -1e9).amax(1)
        cv_max = torch.where(cm_f.sum(1, keepdim=True) > 0, cv_max, torch.zeros_like(cv_max))
        mv_mean = (mv_h * mm_f[..., None]).sum(1) / mm_f.sum(1, keepdim=True).clamp_min(1.0)
        feat = self.head_norm(torch.cat((cv_mean, cv_max, mv_mean, g_in_t), dim=-1))
        return self.head(feat).squeeze(-1).reshape(*lead)


# ==============================================================================
# 4. Unified Black-Box Environment Factory & Async Prefetcher
# ==============================================================================
@torch.no_grad()
def compute_hold_and_teacher_baseline(
    batch: ProcessBatch,
    teacher: Optional[PublicMPCTeacher],
    steps: int = 256,
    *,
    compute_teacher: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float]:
    """Compute per-unit `Hold` (a=0) and optional `PublicMPCTeacher` baseline mean losses under `torch.no_grad()`.

    Uses exact `AIOGym-Bench H5` absorbing-fail accounting (`L_FAIL=500.0` once failed/tripped) and
    `tau_floor = max(0.1 * median(hold_loss), 1.0)`. Resets `teacher` cleanly afterwards.
    """
    n_steps = max(1, min(int(steps), HORIZON))
    if len(getattr(batch, "mech_groups", ())) > 0:
        n_steps = min(n_steps, 128)
    B = batch.n
    dev = batch.device
    dt = batch.dtype

    # 1. Pure-simulator 0-action Hold pass (zero NN calls)
    st_h = hflash.reset(batch)
    z_act = torch.zeros(B, batch.nmv, dtype=dt, device=dev)
    h_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    h_dead = torch.zeros(B, dtype=torch.bool, device=dev)
    for k in range(n_steps):
        st_h, out_h = hflash.step(batch, st_h, z_act, k)
        h_dead = h_dead | (out_h.fail | out_h.trip)
        l_k = out_h.loss.float().nan_to_num(500.0, 500.0, 500.0)
        h_sum = h_sum + torch.where(h_dead, torch.full_like(l_k, 500.0), l_k)
    hold_loss = (h_sum / float(n_steps)).cpu()
    tau_floor = max(0.1 * float(hold_loss.median().item()), 1.0)

    if not compute_teacher or teacher is None:
        return hold_loss, None, None, float(tau_floor)

    # 2. 100% public-instrument MPC teacher pass (strictly zero peeking)
    st_t = hflash.reset(batch)
    teacher.reset(batch)
    t_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    t_dead = torch.zeros(B, dtype=torch.bool, device=dev)
    for k in range(n_steps):
        obs_t = hflash.observe(batch, st_t, k, units="normalized", unpaired=False)
        a_t = teacher.act(obs_t, batch=batch, state=st_t, k=k).to(device=dev, dtype=dt)
        st_t, out_t = hflash.step(batch, st_t, a_t, k)
        t_dead = t_dead | (out_t.fail | out_t.trip)
        l_k = out_t.loss.float().nan_to_num(500.0, 500.0, 500.0)
        t_sum = t_sum + torch.where(t_dead, torch.full_like(l_k, 500.0), l_k)
    teacher.reset(batch)
    teacher_loss = (t_sum / float(n_steps)).cpu()
    teacher_fail = t_dead.cpu()
    teacher_ok = (~teacher_fail) & (
        (teacher_loss <= 0.92 * hold_loss)
        | ((hold_loss <= 2.0) & (teacher_loss <= hold_loss + 0.5))
    )
    return hold_loss, teacher_loss, teacher_ok, float(tau_floor)


@dataclass
class ReadyBatch:
    """CPU-prepared black-box `ProcessBatch` + commissioned `PublicMPCTeacher` ready for rollout."""

    batch: ProcessBatch
    teacher: Optional[PublicMPCTeacher]
    dims: tuple[int, int]
    is_mech: bool
    seed: int
    stay_windows: int
    unpaired: torch.Tensor  # (B,) bool on CPU
    hold_loss: Optional[torch.Tensor] = None      # (B,) float32 on CPU
    hold_steps_loss: Optional[torch.Tensor] = None  # (B, T_hold) per-step Hold rollout loss on CPU
    teacher_loss: Optional[torch.Tensor] = None   # (B,) float32 on CPU
    teacher_ok: Optional[torch.Tensor] = None     # (B,) bool on CPU
    tau_floor: Optional[float] = None
    ticket: int = 0                               # logical exogenous ticket counter (#280)


def parse_size_weights(spec: str) -> tuple[tuple[int, int, float], ...]:
    """Parse e.g. '12x5:0.50,24x10:0.30,48x20:0.20' or '12x5,24x10' into normalized `(ncv, nmv, prob)` tuples."""
    items: list[tuple[int, int, float]] = []
    for part in str(spec).split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            dim_s, w_s = p.split(":", 1)
            w = float(w_s)
        else:
            dim_s, w = p, 1.0
        ncv_s, nmv_s = dim_s.lower().split("x", 1)
        ncv, nmv = int(ncv_s), int(nmv_s)
        if (ncv, nmv) not in IF.SHAPES:
            raise ValueError(f"Dimension {ncv}x{nmv} not in aio.interface.SHAPES {IF.SHAPES}")
        if w > 0:
            items.append((ncv, nmv, w))
    if not items:
        raise ValueError(f"Empty size spec: {spec!r}")
    tot = sum(w for _, _, w in items)
    return tuple((c, m, w / tot) for c, m, w in items)


class NoDiffEnvFactory:
    """Builds zero-leakage black-box training batches mixing synthetic `nodiff_curriculum` (70-80%)
    and all 18 MIT `mech-dev` families (20-30%), with commissioned `PublicMPCTeacher`s."""

    def __init__(
        self,
        *,
        size_weights: Sequence[tuple[int, int, float]] = ((12, 5, 0.50), (24, 10, 0.30), (48, 20, 0.20)),
        batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
        mixture: str = "nodiff_curriculum",
        mech_prob: float = 0.25,
        mech_batch: int = 16,
        mech_fams_per_batch: int = 2,
        mech_drift_prob: float = 0.0,
        unpaired_prob: float = 0.22,
        faults_prob: float = 0.10,
        stock_p: Optional[float] = None,
        iz_p: Optional[float] = None,
        stay_min: int = 2,
        stay_max: int = 4,
        teacher_mode: Optional[str] = "public_mpc",
        teacher_horizon: int = 60,
        teacher_move_suppression: float = 1.05,
        teacher_relin_every: int = 10,
        teacher_relin_delay: int = 4,
        precompute_baselines: bool = False,
        precompute_teacher_baseline: bool = True,
        baseline_steps: int = 256,
        base_seed: int = 10_000_000,
    ) -> None:
        self.size_weights = tuple(size_weights)
        self.batch_by_size = dict(
            batch_by_size or {(12, 5): 32, (24, 10): 16, (48, 20): 8}
        )
        self.mixture = str(mixture)
        self.mech_prob = float(max(0.0, min(1.0, mech_prob)))
        self.mech_batch = max(1, int(mech_batch))
        self.mech_fams_per_batch = max(1, min(len(ALLOWED_MECH_DEV), int(mech_fams_per_batch)))
        self.mech_drift_prob = float(max(0.0, min(1.0, mech_drift_prob)))
        self.unpaired_prob = float(max(0.0, min(1.0, unpaired_prob)))
        self.faults_prob = float(max(0.0, min(1.0, faults_prob)))
        self.stock_p = None if stock_p is None else float(max(0.0, min(1.0, stock_p)))
        self.iz_p = None if iz_p is None else float(max(0.0, min(1.0, iz_p)))
        self.stay_min = max(1, int(stay_min))
        self.stay_max = max(self.stay_min, int(stay_max))
        self.teacher_mode = teacher_mode
        self.teacher_horizon = int(teacher_horizon)
        self.teacher_move_suppression = float(teacher_move_suppression)
        self.teacher_relin_every = int(teacher_relin_every)
        self.teacher_relin_delay = int(teacher_relin_delay)
        self.precompute_baselines = bool(precompute_baselines)
        self.precompute_teacher_baseline = bool(precompute_teacher_baseline)
        self.baseline_steps = max(16, int(baseline_steps))
        self._counter = int(base_seed)
        self._lock = threading.Lock()
        assert_zero_leakage(check_imports=True)

    def _next_ticket(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def _export_cfg(self) -> dict[str, Any]:
        return dict(
            size_weights=self.size_weights,
            batch_by_size=self.batch_by_size,
            mixture=self.mixture,
            mech_prob=self.mech_prob,
            mech_batch=self.mech_batch,
            mech_fams_per_batch=self.mech_fams_per_batch,
            mech_drift_prob=self.mech_drift_prob,
            unpaired_prob=self.unpaired_prob,
            faults_prob=self.faults_prob,
            stock_p=self.stock_p,
            iz_p=self.iz_p,
            stay_min=self.stay_min,
            stay_max=self.stay_max,
            teacher_mode=self.teacher_mode,
            teacher_horizon=self.teacher_horizon,
            teacher_move_suppression=self.teacher_move_suppression,
            teacher_relin_every=self.teacher_relin_every,
            teacher_relin_delay=self.teacher_relin_delay,
            precompute_baselines=self.precompute_baselines,
            precompute_teacher_baseline=self.precompute_teacher_baseline,
            baseline_steps=self.baseline_steps,
        )

    @staticmethod
    @torch.no_grad()
    def _build_from_cfg(
        cfg: Mapping[str, Any],
        ticket: int,
        *,
        force_mech: Optional[bool] = None,
        force_dims: Optional[tuple[int, int]] = None,
    ) -> ReadyBatch:
        seed = sanitize_train_seed(ticket)
        g = torch.Generator(device="cpu").manual_seed(seed)

        is_mech = (float(torch.rand(1, generator=g).item()) < float(cfg["mech_prob"])) if force_mech is None else bool(force_mech)
        stay = int(torch.randint(int(cfg["stay_min"]), int(cfg["stay_max"]) + 1, (1,), generator=g).item())

        if is_mech:
            dims = (12, 5)
            n = int(cfg["mech_batch"])
            k_fams = min(int(cfg.get("mech_fams_per_batch", 2)), len(ALLOWED_MECH_DEV))
            perm = torch.randperm(len(ALLOWED_MECH_DEV), generator=g)[:k_fams].tolist()
            picked_plants = tuple(ALLOWED_MECH_DEV[i] for i in perm)
            mech_kw: dict[str, Any] = {}
            if float(cfg.get("mech_drift_prob", 0.0)) > 0.0 and float(torch.rand(1, generator=g).item()) < float(cfg["mech_drift_prob"]):
                mech_kw.update(sample_train_mech_drift_config(g, include_sensor_faults=False))
            batch = hflash.build_mech(
                n,
                seed=seed,
                plants=picked_plants,
                dims="12x5",
                device="cpu",
                dtype=torch.float32,
                permute_slots=True,
                include_contrib=False,
                **mech_kw,
            )
            assert_zero_leakage(batch, seed=seed)
        else:
            size_weights = cfg["size_weights"]
            if force_dims is not None:
                dims = force_dims
            else:
                u = float(torch.rand(1, generator=g).item())
                cum = 0.0
                dims = (size_weights[0][0], size_weights[0][1])
                for c, m, prob in size_weights:
                    cum += prob
                    if u <= cum:
                        dims = (c, m)
                        break
            n = int(cfg["batch_by_size"].get(dims, 16))
            mix_name = str(cfg["mixture"])
            # Sample 1 family per batch matching exact MIXTURES[mix_name] weights (~10-40x faster than 9-way serial split;
            # SequenceReplayBuffer mixes all families across chunks on every minibatch!).
            if mix_name in MIXTURES:
                wmap = MIXTURES[mix_name]
                fnames = [fn for fn, wt in wmap.items() if float(wt) > 0.0]
                fweights = [float(wmap[fn]) for fn in fnames]
                ftot = sum(fweights)
                uf = float(torch.rand(1, generator=g).item()) * ftot
                fcum = 0.0
                picked_fam = fnames[-1]
                for fn, fw in zip(fnames, fweights):
                    fcum += fw
                    if uf <= fcum:
                        picked_fam = fn
                        break
                batch = hflash.build(
                    n,
                    seed=seed,
                    dims=f"{dims[0]}x{dims[1]}",
                    family=picked_fam,
                    device="cpu",
                    dtype=torch.float32,
                    permute_slots=True,
                    faults=float(cfg["faults_prob"]),
                    stock_p=cfg.get("stock_p"),
                    iz_p=cfg.get("iz_p"),
                )
            elif mix_name in FAMILY_IDS:
                batch = hflash.build(
                    n,
                    seed=seed,
                    dims=f"{dims[0]}x{dims[1]}",
                    family=mix_name,
                    device="cpu",
                    dtype=torch.float32,
                    permute_slots=True,
                    faults=float(cfg["faults_prob"]),
                    stock_p=cfg.get("stock_p"),
                    iz_p=cfg.get("iz_p"),
                )
            else:
                batch = hflash.build(
                    n,
                    seed=seed,
                    dims=f"{dims[0]}x{dims[1]}",
                    mixture=mix_name,
                    device="cpu",
                    dtype=torch.float32,
                    permute_slots=True,
                    faults=float(cfg["faults_prob"]),
                )
            assert_zero_leakage(batch, seed=seed)

        unpaired = torch.rand(batch.n, generator=g) < float(cfg["unpaired_prob"])
        teacher = None
        if cfg["teacher_mode"] is not None:
            teacher = PublicMPCTeacher(
                batch,
                mode=str(cfg["teacher_mode"]),
                horizon=int(cfg["teacher_horizon"]),
                move_suppression=float(cfg["teacher_move_suppression"]),
                relinearize_every=int(cfg["teacher_relin_every"]),
                relin_delay=int(cfg.get("teacher_relin_delay", 4)),
            )
        hold_loss: Optional[torch.Tensor] = None
        teacher_loss: Optional[torch.Tensor] = None
        teacher_ok: Optional[torch.Tensor] = None
        tau_floor: Optional[float] = None
        if bool(cfg.get("precompute_baselines", False)):
            hold_loss, teacher_loss, teacher_ok, tau_floor = compute_hold_and_teacher_baseline(
                batch,
                teacher,
                steps=int(cfg.get("baseline_steps", 256)),
                compute_teacher=bool(cfg.get("precompute_teacher_baseline", True)) and (teacher is not None),
            )
        return ReadyBatch(
            batch=batch,
            teacher=teacher,
            dims=_select_aio_shape(batch.ncv, batch.nmv),
            is_mech=is_mech,
            seed=seed,
            stay_windows=stay,
            unpaired=unpaired,
            hold_loss=hold_loss,
            teacher_loss=teacher_loss,
            teacher_ok=teacher_ok,
            tau_floor=tau_floor,
            ticket=int(ticket),
        )

    @torch.no_grad()
    def build_one(self, *, force_mech: Optional[bool] = None, force_dims: Optional[tuple[int, int]] = None) -> ReadyBatch:
        ticket = self._next_ticket()
        return self._build_from_cfg(self._export_cfg(), ticket, force_mech=force_mech, force_dims=force_dims)


def _prefetch_worker_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except Exception:
        pass


def _prefetch_ping() -> int:
    return os.getpid()


def _prefetch_build_task(cfg: dict[str, Any], ticket: int) -> ReadyBatch:
    return NoDiffEnvFactory._build_from_cfg(cfg, ticket)


class AsyncBatchPrefetcher:
    """Multi-process CPU worker pool pre-building synthetic & `mech-dev` batches + `PublicMPCTeacher`s
    with `CUDA_VISIBLE_DEVICES=""` and `OMP_NUM_THREADS=1` (zero CUDA driver collision on WSL2,
    zero GIL contention, zero OpenMP thread thrashing) so GPU parallel `(B, T)` training never stalls."""

    def __init__(self, factory: NoDiffEnvFactory, *, workers: int = 3, maxsize: int = 6) -> None:
        self.factory = factory
        self.workers = max(1, int(workers))
        self.maxsize = max(2, int(maxsize))
        self._pool: Optional[concurrent.futures.ProcessPoolExecutor] = None
        self._futs: collections.deque[concurrent.futures.Future[ReadyBatch]] = collections.deque()

    def _refill(self) -> None:
        if self._pool is None:
            return
        cfg = self.factory._export_cfg()
        while len(self._futs) < self.maxsize:
            ticket = self.factory._next_ticket()
            self._futs.append(self._pool.submit(_prefetch_build_task, cfg, ticket))

    def start(self) -> "AsyncBatchPrefetcher":
        if self._pool is not None:
            return self
        # Avoid UNIX file_descriptor SCM_RIGHTS exhaustion (`received 0 items of ancdata`) on WSL2/Linux
        # when shipping multi-family mech batches + PublicMPCTeacher tensors across worker queues.
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except Exception:
            pass
        # Temporarily hide GPUs while spawning all CPU worker processes so child processes never
        # initialize CUDA driver contexts (prevents WSL2 CUDA driver unknown error).
        prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            self._pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("spawn"),
                initializer=_prefetch_worker_init,
            )
            # Force all worker processes to spawn right now under CUDA_VISIBLE_DEVICES=""
            pings = [self._pool.submit(_prefetch_ping) for _ in range(self.workers)]
            for pf in pings:
                pf.result(timeout=60.0)
        finally:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
        self._refill()
        return self

    def get(self, timeout: float = 300.0) -> ReadyBatch:
        if self._pool is None:
            return self.factory.build_one()
        self._refill()
        fut = self._futs.popleft()
        item = fut.result(timeout=timeout)
        self._refill()
        return item

    def stop(self) -> None:
        if self._pool is not None:
            for f in self._futs:
                f.cancel()
            self._futs.clear()
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


# ==============================================================================
# 5. Trajectory Chunk & Size-Bucketed Sequence Replay Buffer
# ==============================================================================
@dataclass
class TrajectoryChunk:
    """Complete `no_grad` rollout chunk stored on CPU for parallel `(B, ahead+T)` training."""

    dims: tuple[int, int]             # (t_ncv, t_nmv)
    is_mech: bool
    snap_stride: int                  # stride between saved `rel_snaps` / `rel_true_snaps`
    obs: torch.Tensor                 # (B, L, SIZE) float32 canonical packets
    prev: torch.Tensor                # (B, L, nmv) float32 previous canonical action
    mem_in: Optional[torch.Tensor]    # (B, L, ncv+nmv, mem) float16 rollout-recorded 1-step delayed mem
    rel_snaps: Optional[torch.Tensor] # (B, n_snaps, rel_state_size) float32 DeltaNet states at t = i*snap_stride
    act_exec: torch.Tensor            # (B, L, nmv) float32 executed canonical action in [-1, 1]
    act_raw: torch.Tensor             # (B, L, nmv) float32 pre-tanh sample z (for PPO/GRPO logp)
    old_logp: torch.Tensor            # (B, L) float32 behavior log-prob summed over active MVs
    act_teacher: Optional[torch.Tensor]  # (B, L, nmv) float32 canonical PublicMPCTeacher target
    told_mask: torch.Tensor           # (B,) bool (~unpaired)
    mv_mask: torch.Tensor             # (B, nmv) float32
    rows_mask: torch.Tensor           # (B, ncv) float32
    link: torch.Tensor                # (B, ncv, nmv) float32 published pairing
    step_valid: torch.Tensor          # (B, L) bool (not failed)
    reward: torch.Tensor              # (B, L) float32 exact undistorted -out.loss (incl. absorbing L_FAIL=500)
    done: torch.Tensor                # (B, L) bool (failed | tripped | terminal)
    shock_weight: torch.Tensor        # (B, L) float32 anti-timidity / persistent-offset DAgger step weight
    act_eps: Optional[torch.Tensor] = None         # (B, L, nmv) float16 exact N(0,1) rollout exploration noise
    rel_true_snaps: Optional[torch.Tensor] = None  # (B, n_snaps, ncv, nmv) float16 asinh local gain
    ref_mean: Optional[torch.Tensor] = None        # (B, L, nmv) float16 Stage A reference actor mean (KL anchor)
    # Stage B asymmetric critic features & computed advantages/returns
    priv_cv: Optional[torch.Tensor] = None         # (B, L, ncv, PRIV_CV) float16
    priv_mv: Optional[torch.Tensor] = None         # (B, L, nmv, PRIV_MV) float16
    priv_edge: Optional[torch.Tensor] = None       # (B, L, ncv, nmv, PRIV_EDGE) float16
    priv_g: Optional[torch.Tensor] = None          # (B, L, PRIV_G) float16
    belief_cv: Optional[torch.Tensor] = None       # (B, L, ncv, BELIEF_CV) float16
    belief_mv: Optional[torch.Tensor] = None       # (B, L, nmv, BELIEF_MV) float16
    belief_g: Optional[torch.Tensor] = None        # (B, L, BELIEF_G) float16
    advantages: Optional[torch.Tensor] = None      # (B, L) float32 (GAE or GRPO group-normalized)
    returns: Optional[torch.Tensor] = None         # (B, L) float32 (value targets)
    teacher_gate: Optional[torch.Tensor] = None    # (B,) float32 Advantage-Gated DAgger mask (1=imitate, 0=skip)
    unit_scale: Optional[torch.Tensor] = None      # (B,) float32 per-unit Hold normalization scale
    noise_block: int = 1                           # Temporally-correlated block exploration width K (1 = i.i.d. white noise)

    @property
    def batch_size(self) -> int:
        return int(self.obs.shape[0])

    @property
    def length(self) -> int:
        return int(self.obs.shape[1])


class SequenceReplayBuffer:
    """Thread-safe size-bucketed CPU ring buffer for `(ahead + T)` sub-window sampling."""

    def __init__(self, max_chunks_per_size: int = 16) -> None:
        self.max_chunks_per_size = max(1, int(max_chunks_per_size))
        self._buckets: dict[tuple[int, int], collections.deque[TrajectoryChunk]] = {}
        self._lock = threading.Lock()
        self._total_added = 0

    def add(self, chunk: TrajectoryChunk) -> None:
        with self._lock:
            dq = self._buckets.setdefault(chunk.dims, collections.deque(maxlen=self.max_chunks_per_size))
            dq.append(chunk)
            self._total_added += 1

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()

    def sizes_ready(self) -> list[tuple[int, int]]:
        with self._lock:
            return [k for k, dq in self._buckets.items() if len(dq) > 0]

    def total_chunks(self) -> int:
        with self._lock:
            return sum(len(dq) for dq in self._buckets.values())

    def sample_subwindow(
        self,
        *,
        ahead: int,
        win_len: int,
        batch_size: int,
        dims: Optional[tuple[int, int]] = None,
        rng: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> dict[str, Any]:
        """Sample a uniform-dims `(batch_size, ahead + win_len)` training batch aligned to `snap_stride`."""
        with self._lock:
            avail = [k for k, dq in self._buckets.items() if len(dq) > 0]
            if not avail:
                raise RuntimeError("SequenceReplayBuffer is empty")
            if dims is None or dims not in self._buckets or len(self._buckets[dims]) == 0:
                idx_d = int(torch.randint(len(avail), (1,), generator=rng).item())
                dims = avail[idx_d]
            chunks = list(self._buckets[dims])

        S = int(ahead) + int(win_len)
        obs_l, prev_l, mem_l, rel0_l = [], [], [], []
        act_exec_l, act_raw_l, act_eps_l, old_lp_l, act_t_l = [], [], [], [], []
        told_l, mv_m_l, rows_m_l, link_l = [], [], [], []
        valid_l, rew_l, done_l, sw_l = [], [], [], []
        rel_true_l, ref_m_l, adv_l, ret_l = [], [], [], []
        tgate_l, uscale_l = [], []
        p_cv_l, p_mv_l, p_ed_l, p_g_l = [], [], [], []
        b_cv_l, b_mv_l, b_g_l = [], [], []
        is_mech_l = []

        # Build pool of (chunk_idx, ep_idx) pairs
        pool = [(ci, ei) for ci, ch in enumerate(chunks) if ch.length >= S for ei in range(ch.batch_size)]
        if not pool:
            # Fallback if chunks are shorter than ahead + win_len
            max_len = min(ch.length for ch in chunks)
            S = max_len
            ahead = min(int(ahead), max(0, S - 1))
            win_len = S - ahead
            pool = [(ci, ei) for ci, ch in enumerate(chunks) for ei in range(ch.batch_size)]

        n_pick = max(1, int(batch_size))
        pick_idx = torch.randint(len(pool), (n_pick,), generator=rng).tolist()

        for pi in pick_idx:
            ci, ei = pool[pi]
            ch = chunks[ci]
            stride = max(1, int(ch.snap_stride))
            max_t0 = max(0, ch.length - S)
            n_starts = (max_t0 // stride) + 1
            s_i = int(torch.randint(n_starts, (1,), generator=rng).item())
            t0 = s_i * stride
            t1 = t0 + S
            ta = t0 + ahead

            obs_l.append(ch.obs[ei, t0:t1])
            prev_l.append(ch.prev[ei, t0:t1])
            if ch.mem_in is not None:
                mem_l.append(ch.mem_in[ei, t0:t1])
            if ch.rel_snaps is not None:
                snap_i = min(s_i, ch.rel_snaps.shape[1] - 1)
                rel0_l.append(ch.rel_snaps[ei, snap_i])
            act_exec_l.append(ch.act_exec[ei, ta:t1])
            act_raw_l.append(ch.act_raw[ei, ta:t1])
            if ch.act_eps is not None:
                act_eps_l.append(ch.act_eps[ei, ta:t1])
            old_lp_l.append(ch.old_logp[ei, ta:t1])
            if ch.act_teacher is not None:
                act_t_l.append(ch.act_teacher[ei, ta:t1])
            told_l.append(ch.told_mask[ei])
            mv_m_l.append(ch.mv_mask[ei])
            rows_m_l.append(ch.rows_mask[ei])
            link_l.append(ch.link[ei])
            valid_l.append(ch.step_valid[ei, ta:t1])
            rew_l.append(ch.reward[ei, ta:t1])
            done_l.append(ch.done[ei, ta:t1])
            sw_l.append(ch.shock_weight[ei, ta:t1])
            is_mech_l.append(ch.is_mech)

            if ch.rel_true_snaps is not None:
                # Snap nearest to middle of active window
                mid_snap = min((ta + win_len // 2) // stride, ch.rel_true_snaps.shape[1] - 1)
                rel_true_l.append(ch.rel_true_snaps[ei, mid_snap])
            if ch.ref_mean is not None:
                ref_m_l.append(ch.ref_mean[ei, ta:t1])
            if ch.advantages is not None:
                adv_l.append(ch.advantages[ei, ta:t1])
            if ch.returns is not None:
                ret_l.append(ch.returns[ei, ta:t1])
            if ch.teacher_gate is not None:
                tgate_l.append(ch.teacher_gate[ei])
            if ch.unit_scale is not None:
                uscale_l.append(ch.unit_scale[ei])
            if ch.priv_cv is not None:
                p_cv_l.append(ch.priv_cv[ei, ta:t1])
                p_mv_l.append(ch.priv_mv[ei, ta:t1])
                p_ed_l.append(ch.priv_edge[ei, ta:t1])
                p_g_l.append(ch.priv_g[ei, ta:t1])
                b_cv_l.append(ch.belief_cv[ei, ta:t1])
                b_mv_l.append(ch.belief_mv[ei, ta:t1])
                b_g_l.append(ch.belief_g[ei, ta:t1])

        def _mv(xs: list[torch.Tensor], *, fp32: bool = False) -> torch.Tensor:
            t = torch.stack(xs, dim=0)
            if fp32 and t.is_floating_point():
                t = t.float()
            if device is not None:
                t = t.to(device, non_blocking=(device.type == "cuda"))
            return t

        out: dict[str, Any] = dict(
            dims=dims,
            ahead=ahead,
            win_len=win_len,
            mech_frac=float(sum(is_mech_l)) / float(len(is_mech_l)),
            obs=_mv(obs_l, fp32=True),
            prev=_mv(prev_l, fp32=True),
            mem_in=_mv(mem_l, fp32=True) if len(mem_l) == n_pick else None,
            rel0=_mv(rel0_l, fp32=True) if len(rel0_l) == n_pick else None,
            act_exec=_mv(act_exec_l, fp32=True),
            act_raw=_mv(act_raw_l, fp32=True),
            act_eps=_mv(act_eps_l, fp32=True) if len(act_eps_l) == n_pick else None,
            old_logp=_mv(old_lp_l, fp32=True),
            act_teacher=_mv(act_t_l, fp32=True) if len(act_t_l) == n_pick else None,
            told_mask=_mv(told_l),
            mv_mask=_mv(mv_m_l, fp32=True),
            rows_mask=_mv(rows_m_l, fp32=True),
            link=_mv(link_l, fp32=True),
            step_valid=_mv(valid_l),
            reward=_mv(rew_l, fp32=True),
            done=_mv(done_l),
            shock_weight=_mv(sw_l, fp32=True),
            rel_true=_mv(rel_true_l, fp32=True) if len(rel_true_l) == n_pick else None,
            ref_mean=_mv(ref_m_l, fp32=True) if len(ref_m_l) == n_pick else None,
            advantages=_mv(adv_l, fp32=True) if len(adv_l) == n_pick else None,
            returns=_mv(ret_l, fp32=True) if len(ret_l) == n_pick else None,
            teacher_gate=_mv(tgate_l, fp32=True) if len(tgate_l) == n_pick else None,
            unit_scale=_mv(uscale_l, fp32=True) if len(uscale_l) == n_pick else None,
            priv_cv=_mv(p_cv_l, fp32=True) if len(p_cv_l) == n_pick else None,
            priv_mv=_mv(p_mv_l, fp32=True) if len(p_mv_l) == n_pick else None,
            priv_edge=_mv(p_ed_l, fp32=True) if len(p_ed_l) == n_pick else None,
            priv_g=_mv(p_g_l, fp32=True) if len(p_g_l) == n_pick else None,
            belief_cv=_mv(b_cv_l, fp32=True) if len(b_cv_l) == n_pick else None,
            belief_mv=_mv(b_mv_l, fp32=True) if len(b_mv_l) == n_pick else None,
            belief_g=_mv(b_g_l, fp32=True) if len(b_g_l) == n_pick else None,
        )
        return out


def move_minibatch(mb: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move all tensor fields of a minibatch dict to `device`."""
    non_block = device.type == "cuda"
    return {
        k: (v.to(device, non_blocking=non_block) if isinstance(v, torch.Tensor) else v)
        for k, v in mb.items()
    }


def slice_deterministic_subwindows(
    chunks: Sequence[TrajectoryChunk],
    *,
    ahead: int,
    win_len: int,
    batch_size: int,
    rng: Optional[torch.Generator] = None,
    cover_start: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically tile on-policy `chunks` into stride-aligned `(ahead_i + win_len)` CPU minibatches
    so every episode & active window is covered per PPO/BC epoch.

    When `cover_start=True`, covers the ENTIRE rollout `[0, L)` including the `t = 0..win_len-1` cold
    start (`ahead_i = 0`) and ramps prefix context smoothly up to `ahead` (e.g. `ahead = 128` matching
    online `w = 128` deployment with zero context truncation and zero untrained cold-start steps).
    Items are grouped by identical `ahead_i` so each minibatch stacks without padding."""
    if not chunks:
        raise RuntimeError("slice_deterministic_subwindows received empty chunks")
    dims = chunks[0].dims
    min_len = min(ch.length for ch in chunks)
    req_ahead = max(0, int(ahead))
    req_win = max(1, int(win_len))

    # Map ahead_i -> list of (ci, ei, t0, s_i, ta, t1)
    by_ahead: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
    if cover_start:
        W = min(req_win, min_len)
        for ci, ch in enumerate(chunks):
            stride = max(1, int(ch.snap_stride))
            tas = list(range(0, max(1, ch.length - W + 1), W))
            if tas[-1] + W < ch.length:
                tas.append(ch.length - W)
            for ta in tas:
                want_t0 = max(0, ta - req_ahead)
                # Ceiling to snap_stride multiple so ahead_i = ta - t0 <= req_ahead and rel_snaps[t0//stride] is exact
                t0 = ((want_t0 + stride - 1) // stride) * stride
                if t0 > ta:
                    t0 = (ta // stride) * stride
                ahead_i = ta - t0
                t1 = ta + W
                s_i = t0 // stride
                grp_l = by_ahead.setdefault(ahead_i, [])
                for ei in range(ch.batch_size):
                    grp_l.append((ci, ei, t0, s_i, ta, t1))
        eff_win = W
    else:
        S = req_ahead + req_win
        if min_len < S:
            S = min_len
            eff_ahead = min(req_ahead, max(0, S - 1))
            eff_win = S - eff_ahead
        else:
            eff_ahead = req_ahead
            eff_win = req_win
        grp_l = by_ahead.setdefault(eff_ahead, [])
        for ci, ch in enumerate(chunks):
            stride = max(1, int(ch.snap_stride))
            step = max(stride, (eff_win // stride) * stride)
            starts = list(range(0, max(1, ch.length - S + 1), step))
            last_aligned = ((ch.length - S) // stride) * stride
            if last_aligned >= 0 and (not starts or starts[-1] < last_aligned):
                starts.append(last_aligned)
            for ei in range(ch.batch_size):
                for t0 in starts:
                    grp_l.append((ci, ei, t0, t0 // stride, t0 + eff_ahead, t0 + S))

    bs = max(1, int(batch_size))
    mbs: list[dict[str, Any]] = []
    for ahead_i in sorted(by_ahead.keys()):
        items = by_ahead[ahead_i]
        perm = torch.randperm(len(items), generator=rng).tolist() if len(items) > 1 else [0]
        for b0 in range(0, len(perm), bs):
            grp = [items[i] for i in perm[b0 : b0 + bs]]
            n_pick = len(grp)
            obs_l, prev_l, mem_l, rel0_l = [], [], [], []
            act_exec_l, act_raw_l, act_eps_l, old_lp_l, act_t_l = [], [], [], [], []
            told_l, mv_m_l, rows_m_l, link_l = [], [], [], []
            valid_l, rew_l, done_l, sw_l = [], [], [], []
            rel_true_l, ref_m_l, adv_l, ret_l = [], [], [], []
            tgate_l, uscale_l = [], []
            p_cv_l, p_mv_l, p_ed_l, p_g_l = [], [], [], []
            b_cv_l, b_mv_l, b_g_l = [], [], []
            is_mech_l = []

            for ci, ei, t0, s_i, ta, t1 in grp:
                ch = chunks[ci]
                stride = max(1, int(ch.snap_stride))

                obs_l.append(ch.obs[ei, t0:t1])
                prev_l.append(ch.prev[ei, t0:t1])
                if ch.mem_in is not None:
                    mem_l.append(ch.mem_in[ei, t0:t1])
                if ch.rel_snaps is not None:
                    rel0_l.append(ch.rel_snaps[ei, min(s_i, ch.rel_snaps.shape[1] - 1)])
                act_exec_l.append(ch.act_exec[ei, ta:t1])
                act_raw_l.append(ch.act_raw[ei, ta:t1])
                if ch.act_eps is not None:
                    act_eps_l.append(ch.act_eps[ei, ta:t1])
                old_lp_l.append(ch.old_logp[ei, ta:t1])
                if ch.act_teacher is not None:
                    act_t_l.append(ch.act_teacher[ei, ta:t1])
                told_l.append(ch.told_mask[ei])
                mv_m_l.append(ch.mv_mask[ei])
                rows_m_l.append(ch.rows_mask[ei])
                link_l.append(ch.link[ei])
                valid_l.append(ch.step_valid[ei, ta:t1])
                rew_l.append(ch.reward[ei, ta:t1])
                done_l.append(ch.done[ei, ta:t1])
                sw_l.append(ch.shock_weight[ei, ta:t1])
                is_mech_l.append(ch.is_mech)

                if ch.rel_true_snaps is not None:
                    mid_snap = min((ta + eff_win // 2) // stride, ch.rel_true_snaps.shape[1] - 1)
                    rel_true_l.append(ch.rel_true_snaps[ei, mid_snap])
                if ch.ref_mean is not None:
                    ref_m_l.append(ch.ref_mean[ei, ta:t1])
                if ch.advantages is not None:
                    adv_l.append(ch.advantages[ei, ta:t1])
                if ch.returns is not None:
                    ret_l.append(ch.returns[ei, ta:t1])
                if ch.teacher_gate is not None:
                    tgate_l.append(ch.teacher_gate[ei])
                if ch.unit_scale is not None:
                    uscale_l.append(ch.unit_scale[ei])
                if ch.priv_cv is not None:
                    p_cv_l.append(ch.priv_cv[ei, ta:t1])
                    p_mv_l.append(ch.priv_mv[ei, ta:t1])
                    p_ed_l.append(ch.priv_edge[ei, ta:t1])
                    p_g_l.append(ch.priv_g[ei, ta:t1])
                    b_cv_l.append(ch.belief_cv[ei, ta:t1])
                    b_mv_l.append(ch.belief_mv[ei, ta:t1])
                    b_g_l.append(ch.belief_g[ei, ta:t1])

            def _stk(xs: list[torch.Tensor], *, fp32: bool = False) -> torch.Tensor:
                t = torch.stack(xs, dim=0)
                return t.float() if (fp32 and t.is_floating_point()) else t

            mbs.append(
                dict(
                    dims=dims,
                    ahead=ahead_i,
                    win_len=eff_win,
                    noise_block=int(chunks[0].noise_block),
                    mech_frac=float(sum(is_mech_l)) / float(len(is_mech_l)),
                    obs=_stk(obs_l, fp32=True),
                    prev=_stk(prev_l, fp32=True),
                    mem_in=_stk(mem_l, fp32=True) if len(mem_l) == n_pick else None,
                    rel0=_stk(rel0_l, fp32=True) if len(rel0_l) == n_pick else None,
                    act_exec=_stk(act_exec_l, fp32=True),
                    act_raw=_stk(act_raw_l, fp32=True),
                    act_eps=_stk(act_eps_l, fp32=True) if len(act_eps_l) == n_pick else None,
                    old_logp=_stk(old_lp_l, fp32=True),
                    act_teacher=_stk(act_t_l, fp32=True) if len(act_t_l) == n_pick else None,
                    told_mask=_stk(told_l),
                    mv_mask=_stk(mv_m_l, fp32=True),
                    rows_mask=_stk(rows_m_l, fp32=True),
                    link=_stk(link_l, fp32=True),
                    step_valid=_stk(valid_l),
                    reward=_stk(rew_l, fp32=True),
                    done=_stk(done_l),
                    shock_weight=_stk(sw_l, fp32=True),
                    rel_true=_stk(rel_true_l, fp32=True) if len(rel_true_l) == n_pick else None,
                    ref_mean=_stk(ref_m_l, fp32=True) if len(ref_m_l) == n_pick else None,
                    advantages=_stk(adv_l, fp32=True) if len(adv_l) == n_pick else None,
                    returns=_stk(ret_l, fp32=True) if len(ret_l) == n_pick else None,
                    teacher_gate=_stk(tgate_l, fp32=True) if len(tgate_l) == n_pick else None,
                    unit_scale=_stk(uscale_l, fp32=True) if len(uscale_l) == n_pick else None,
                    priv_cv=_stk(p_cv_l, fp32=True) if len(p_cv_l) == n_pick else None,
                    priv_mv=_stk(p_mv_l, fp32=True) if len(p_mv_l) == n_pick else None,
                    priv_edge=_stk(p_ed_l, fp32=True) if len(p_ed_l) == n_pick else None,
                    priv_g=_stk(p_g_l, fp32=True) if len(p_g_l) == n_pick else None,
                    belief_cv=_stk(b_cv_l, fp32=True) if len(b_cv_l) == n_pick else None,
                    belief_mv=_stk(b_mv_l, fp32=True) if len(b_mv_l) == n_pick else None,
                    belief_g=_stk(b_g_l, fp32=True) if len(b_g_l) == n_pick else None,
                )
            )
    if len(mbs) > 1 and len(by_ahead) > 1:
        mb_perm = torch.randperm(len(mbs), generator=rng).tolist()
        mbs = [mbs[i] for i in mb_perm]
    return mbs


# ==============================================================================
# 6. Pure `torch.no_grad()` Black-Box Rollout Collector (DAgger & PPO / GRPO)
# ==============================================================================
def squashed_gaussian_log_prob_per_mv(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    act_raw: torch.Tensor,
    mv_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tanh-squashed Gaussian per-MV log-prob `(..., nmv)` and mean per-MV entropy `(...,)`."""
    std = log_std.exp().clamp(0.02, 0.75)
    log_p_z = -0.5 * (((act_raw - mean) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
    # Numerically stable log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2*z))
    log_jac = 2.0 * (math.log(2.0) - act_raw - F.softplus(-2.0 * act_raw))
    log_p_mv = (log_p_z - log_jac) * mv_mask
    ent = (0.5 * (1.0 + math.log(2.0 * math.pi)) + torch.log(std)) * mv_mask
    return log_p_mv, ent.sum(dim=-1) / mv_mask.sum(dim=-1).clamp_min(1.0)


def squashed_gaussian_log_prob(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    act_raw: torch.Tensor,
    mv_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tanh-squashed Gaussian log-prob `(...,)` and Gaussian entropy `(...,)` summed over active MVs."""
    log_p_mv, ent = squashed_gaussian_log_prob_per_mv(mean, log_std, act_raw, mv_mask)
    return log_p_mv.sum(dim=-1), ent


@torch.no_grad()
def _compute_mech_or_synth_rel_true(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    s: torch.Tensor,
    t_ncv: int,
    t_nmv: int,
    teacher: Optional[PublicMPCTeacher],
) -> torch.Tensor:
    """Compute `(B, t_ncv, t_nmv)` asinh local gain matrix in canonical direct-acting public order."""
    if len(getattr(batch, "mech_groups", ())) == 0:
        return hflash_rel_labels(batch, state, k, s, pad_to_aio_shape=True)[:, 0, :, :, 0]
    if teacher is not None and teacher.gain_pub is not None:
        G = teacher.gain_pub.to(device=s.device, dtype=torch.float32)
        if G.shape[1] < t_ncv or G.shape[2] < t_nmv:
            G = F.pad(G, (0, t_nmv - G.shape[2], 0, t_ncv - G.shape[1]))
        return torch.asinh(G * s[:, None, :])
    return torch.zeros(batch.n, t_ncv, t_nmv, dtype=torch.float32, device=s.device)


def _rep0(t: torch.Tensor, g: int, b_expect: int) -> torch.Tensor:
    """Repeat tensor `t` `g` times along dim 0 when dim 0 matches `b_expect`."""
    if t.ndim == 0 or t.shape[0] != b_expect:
        return t
    return t.repeat(g, *([1] * (t.ndim - 1)))


def tile_process_batch(batch: ProcessBatch, g: int) -> ProcessBatch:
    """Tile a `ProcessBatch` of size `B` into `g * B` replicas with BIT-EXACT Common Random Numbers (CRN).

    Replica `gi` (`0 <= gi < g`) receives identical plant dynamics, faults, mechanistic ODE groups,
    and bit-identical stateless observation/process noise `(z, u)` as the untiled `B`-sized batch.
    """
    g = int(g)
    if g <= 1:
        return batch
    B = batch.n
    dev = batch.device

    # Convert scalar seed into exact per-episode hash-equivalent (B,) int64 tensor before tiling
    if isinstance(batch.seed, torch.Tensor):
        s_vec = batch.seed.to(device=dev, dtype=torch.int64).reshape(-1)
        if s_vec.numel() == 1:
            s_vec = s_vec.expand(B)
    else:
        rows = torch.arange(B, dtype=torch.int64, device=dev)
        s_vec = torch.full((B,), _hf_s64(int(batch.seed)), dtype=torch.int64, device=dev) + _hf_mix(rows)
    seed_tiled = s_vec.repeat(g)

    faults_tiled: Optional[FaultSpec] = None
    if batch.faults is not None:
        f = batch.faults
        faults_tiled = FaultSpec(
            active=_rep0(f.active, g, B),
            kind=_rep0(f.kind, g, B),
            row_mask=_rep0(f.row_mask, g, B),
            mv_mask=_rep0(f.mv_mask, g, B),
            k0=_rep0(f.k0, g, B),
            dur=_rep0(f.dur, g, B),
            param=_rep0(f.param, g, B),
            flagged=_rep0(f.flagged, g, B),
        )

    mg_tiled: list[MechGroupRuntime] = []
    for mg in batch.mech_groups:
        m = int(mg.idx.numel())
        idx_t = torch.cat([mg.idx + gi * B for gi in range(g)], dim=0)
        ar_t = torch.arange(g * m, dtype=mg.ar.dtype, device=mg.ar.device)
        m_sub = mg.m.sub(torch.arange(m, dtype=torch.long).repeat(g))
        mg_tiled.append(
            MechGroupRuntime(
                idx=idx_t,
                ar=ar_t,
                m=m_sub,
                din=_rep0(mg.din, g, m),
                chan=_rep0(mg.chan, g, m),
                wbase=_rep0(mg.wbase, g, m),
                wscale=_rep0(mg.wscale, g, m),
                rlo=_rep0(mg.rlo, g, m),
                rspan=_rep0(mg.rspan, g, m),
                orow=_rep0(mg.orow, g, m),
                P=_rep0(mg.P, g, m),
                x0=_rep0(mg.x0, g, m),
            )
        )

    meta_tiled = dict(batch.meta)
    pm = meta_tiled.get("phys_map")
    if isinstance(pm, dict):
        meta_tiled["phys_map"] = {
            k: (_rep0(v, g, B) if isinstance(v, torch.Tensor) else v)
            for k, v in pm.items()
        }

    rperm = _rep0(batch.row_perm, g, B) if (batch.row_perm is not None and batch.row_perm.ndim >= 2) else batch.row_perm
    mperm = _rep0(batch.mv_perm, g, B) if (batch.mv_perm is not None and batch.mv_perm.ndim >= 2) else batch.mv_perm

    return ProcessBatch(
        n=B * g,
        dims=(batch.ncv, batch.nmv, batch.nd, batch.nq),
        P=_rep0(batch.P, g, B),
        lay=batch.lay,
        T=_rep0(batch.T, g, B),
        tlay=batch.tlay,
        c={k: _rep0(v, g, B) for k, v in batch.c.items()},
        start={k: _rep0(v, g, B) for k, v in batch.start.items()},
        seg_k=_rep0(batch.seg_k, g, B),
        kinds=_rep0(batch.kinds, g, B),
        ramp=_rep0(batch.ramp, g, B),
        hold_k=_rep0(batch.hold_k, g, B),
        k_first=_rep0(batch.k_first, g, B),
        settled_k=_rep0(batch.settled_k, g, B),
        tgt_ramp=_rep0(batch.tgt_ramp, g, B) if batch.tgt_ramp is not None else None,
        s0=batch.s0,
        dmax=batch.dmax,
        seed=seed_tiled,
        mech_groups=mg_tiled,
        faults=faults_tiled,
        row_perm=rperm,
        mv_perm=mperm,
        blind=batch.blind,
        row_names=batch.row_names,
        mv_names=batch.mv_names,
        family_id=_rep0(batch.family_id, g, B) if batch.family_id is not None else None,
        meta=meta_tiled,
    )


def split_trajectory_chunk(chunk: TrajectoryChunk, g: int) -> list[TrajectoryChunk]:
    """Split a batched `(g * B, L, ...)` `TrajectoryChunk` back into `g` per-replica `(B, L, ...)` chunks."""
    g = int(g)
    if g <= 1:
        return [chunk]
    B_tot = chunk.batch_size
    assert B_tot % g == 0, f"chunk.batch_size={B_tot} must be divisible by g={g}"
    B = B_tot // g

    out: list[TrajectoryChunk] = []
    for gi in range(g):
        a, b = gi * B, (gi + 1) * B

        def _sl(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t[a:b].contiguous()

        out.append(
            TrajectoryChunk(
                dims=chunk.dims,
                is_mech=chunk.is_mech,
                snap_stride=chunk.snap_stride,
                obs=_sl(chunk.obs),  # type: ignore[arg-type]
                prev=_sl(chunk.prev),  # type: ignore[arg-type]
                mem_in=_sl(chunk.mem_in),
                rel_snaps=_sl(chunk.rel_snaps),
                act_exec=_sl(chunk.act_exec),  # type: ignore[arg-type]
                act_raw=_sl(chunk.act_raw),  # type: ignore[arg-type]
                old_logp=_sl(chunk.old_logp),  # type: ignore[arg-type]
                act_teacher=_sl(chunk.act_teacher),
                told_mask=_sl(chunk.told_mask),  # type: ignore[arg-type]
                mv_mask=_sl(chunk.mv_mask),  # type: ignore[arg-type]
                rows_mask=_sl(chunk.rows_mask),  # type: ignore[arg-type]
                link=_sl(chunk.link),  # type: ignore[arg-type]
                step_valid=_sl(chunk.step_valid),  # type: ignore[arg-type]
                reward=_sl(chunk.reward),  # type: ignore[arg-type]
                done=_sl(chunk.done),  # type: ignore[arg-type]
                shock_weight=_sl(chunk.shock_weight),  # type: ignore[arg-type]
                act_eps=_sl(chunk.act_eps),
                rel_true_snaps=_sl(chunk.rel_true_snaps),
                ref_mean=_sl(chunk.ref_mean),
                priv_cv=_sl(chunk.priv_cv),
                priv_mv=_sl(chunk.priv_mv),
                priv_edge=_sl(chunk.priv_edge),
                priv_g=_sl(chunk.priv_g),
                belief_cv=_sl(chunk.belief_cv),
                belief_mv=_sl(chunk.belief_mv),
                belief_g=_sl(chunk.belief_g),
                advantages=_sl(chunk.advantages),
                returns=_sl(chunk.returns),
                teacher_gate=_sl(chunk.teacher_gate),
                unit_scale=_sl(chunk.unit_scale),
                noise_block=chunk.noise_block,
            )
        )
    return out


@torch.no_grad()
def collect_rollout_chunk(
    net: SQ.SeqAIO,
    ready: ReadyBatch,
    *,
    device: torch.device,
    rollout_steps: int = 256,
    snap_stride: int = 32,
    teacher_mix: float = 0.15,
    teacher_noise: float = 0.05,
    shock_w: float = 0.35,
    persist_w: float = 1.5,
    persist_thresh: float = 1.5,
    persist_steps: int = 10,
    stochastic: bool = False,
    log_std: Optional[torch.Tensor] = None,
    ref_net: Optional[SQ.SeqAIO] = None,
    collect_priv: bool = False,
    need_teacher: bool = True,
    need_rel_labels: bool = True,
    fail_penalty: float = 0.0,
    gamma: float = 0.995,
    absorbing_fail: bool = True,
    reward_mode: str = "raw",
    adv_gate_teacher: bool = False,
    onpolicy_teacher_gate: bool = False,
    split_std: bool = False,
    dim_scale_std: bool = False,
    noise_block: int = 1,
    rng_seed: Optional[int] = None,
    group_size: int = 1,
    group_rng_seeds: Optional[Sequence[int]] = None,
    clear_rooms_after: bool = False,
    state_in: Optional[SimState] = None,
    actor_h_in: Optional[torch.Tensor] = None,
    actor_prev_in: Optional[torch.Tensor] = None,
    ref_h_in: Optional[torch.Tensor] = None,
    ref_prev_in: Optional[torch.Tensor] = None,
    start_k: int = 0,
    env_device: Optional[torch.device] = None,
) -> tuple[TrajectoryChunk, dict[str, Any]]:
    """Run a 100% `torch.no_grad()` black-box closed-loop rollout on `ready.batch` (synthetic or `mech-dev`).

    Supports:
      - Stage A DAgger (`stochastic=False`, `teacher_mix=0.15`, `need_teacher=True`):
        85% student closed-loop + 15% lightly-noised `PublicMPCTeacher` (strictly on told episodes;
        blind/unpaired episodes ALWAYS run student closed-loop!).
      - Stage B PPO / GRPO (`stochastic=True`, `collect_priv=True`, `ref_net=...`):
        tanh-squashed Gaussian exploration, exact undistorted H5 reward (`-out.loss` including real
        `L_FAIL=500` trip cliff), Belief-Aware Asymmetric Critic features `(priv, belief)`, and
        optional Stage A frozen reference mean for lightweight KL anchoring.
      - Batched CRN-GRPO (`group_size > 1`): tiles `ready.batch` into `group_size * B` replicas with
        bit-identical plant noise & disturbances and independent per-replica action noise so all `G`
        CRN rollouts execute in a single batched pass with zero per-step CPU-GPU sync stalls.
    """
    assert_zero_leakage(ready.batch, seed=ready.seed, check_imports=False)
    was_train = net.training
    net.eval()
    net.forget()
    if ref_net is not None:
        ref_net.eval()
        ref_net.forget()

    g_rep = max(1, int(group_size))
    B_base = ready.batch.n
    sim_dev = env_device if env_device is not None else (torch.device("cpu") if ready.is_mech else device)
    base_batch_cpu: Optional[ProcessBatch] = None
    if g_rep > 1:
        base_batch_cpu = ready.batch.to("cpu") if ready.batch.device.type != "cpu" else ready.batch
        batch_t = tile_process_batch(ready.batch, g_rep)
        batch = batch_t.to(sim_dev) if batch_t.device != sim_dev else batch_t
        unpaired_src = ready.unpaired.repeat(g_rep)
        hold_loss_src = ready.hold_loss.repeat(g_rep) if ready.hold_loss is not None else None
        teacher_loss_src = ready.teacher_loss.repeat(g_rep) if ready.teacher_loss is not None else None
        teacher_ok_src = ready.teacher_ok.repeat(g_rep) if ready.teacher_ok is not None else None
    else:
        batch = ready.batch.to(sim_dev) if ready.batch.device != sim_dev else ready.batch
        unpaired_src = ready.unpaired
        hold_loss_src = ready.hold_loss
        teacher_loss_src = ready.teacher_loss
        teacher_ok_src = ready.teacher_ok

    teacher = ready.teacher if g_rep == 1 else None
    B = batch.n
    t_ncv, t_nmv = ready.dims
    orig_nmv = batch.nmv
    size_pkt = IF.size(t_ncv, t_nmv)
    L = int(rollout_steps)
    stride = max(1, int(snap_stride))
    n_snaps = (L + stride - 1) // stride

    g_cpu = torch.Generator(device="cpu").manual_seed(int(rng_seed if rng_seed is not None else ready.seed + start_k))
    g_cpus: Optional[list[torch.Generator]] = None
    if g_rep > 1 and group_rng_seeds is not None:
        assert len(group_rng_seeds) == g_rep, f"len(group_rng_seeds)={len(group_rng_seeds)} != group_size={g_rep}"
        g_cpus = [torch.Generator(device="cpu").manual_seed(int(s)) for s in group_rng_seeds]

    unpaired_dev = unpaired_src.to(device=device, dtype=torch.bool)
    told_cpu = ~unpaired_src.bool().cpu()

    # Per-unit Hold normalization scale (`AIOGym-Bench H5` aligned: every unit contributes equally)
    use_hold_scale = reward_mode in ("hold_norm", "h5_score", "h5_log")
    if use_hold_scale or onpolicy_teacher_gate:
        if hold_loss_src is not None:
            hold_l_cpu = hold_loss_src.detach().float().cpu()
            tau_f = float(ready.tau_floor if ready.tau_floor is not None else max(0.1 * float(hold_l_cpu.median().item()), 1.0))
        else:
            hl_base, _, _, tau_f = compute_hold_and_teacher_baseline(
                base_batch_cpu if base_batch_cpu is not None else batch,
                None,
                steps=min(L, HORIZON),
                compute_teacher=False,
            )
            hold_l_cpu = hl_base.repeat(g_rep) if g_rep > 1 else hl_base
        unit_scale_cpu = hold_l_cpu.clamp_min(tau_f) if use_hold_scale else torch.ones(B, dtype=torch.float32)
        hold_ref_dev: Optional[torch.Tensor] = hold_l_cpu.to(device=device, dtype=torch.float32) if use_hold_scale else None
    else:
        hold_l_cpu = hold_loss_src.detach().float().cpu() if hold_loss_src is not None else None
        unit_scale_cpu = torch.ones(B, dtype=torch.float32)
        hold_ref_dev = None
    unit_scale_dev = unit_scale_cpu.to(device=device, dtype=torch.float32)

    # Decide which episodes are teacher-driven for this chunk (STRICTLY told episodes, and only valid teachers when gated!)
    if need_teacher and teacher is not None and teacher_mix > 0.0 and not stochastic:
        teacher_driven_cpu = told_cpu & (torch.rand(B, generator=g_cpu) < float(teacher_mix))
        if adv_gate_teacher and teacher_ok_src is not None:
            teacher_driven_cpu = teacher_driven_cpu & teacher_ok_src.bool().cpu()
        if onpolicy_teacher_gate and not ready.is_mech and getattr(batch, "family_id", None) is not None:
            fids_cpu_0 = batch.family_id.detach().cpu()
            for bad_fid in _DRIFT_NONLINEAR_FIDS:
                teacher_driven_cpu = teacher_driven_cpu & (fids_cpu_0 != int(bad_fid))
    else:
        teacher_driven_cpu = torch.zeros(B, dtype=torch.bool)
    has_teacher_driven = bool(teacher_driven_cpu.any())
    teacher_driven_dev = teacher_driven_cpu.to(device=device)

    st = hflash.reset(batch) if state_in is None else state_in
    if state_in is None and teacher is not None:
        teacher.reset(batch)

    h = actor_h_in.to(device) if actor_h_in is not None else None
    prev = (
        actor_prev_in.to(device)
        if actor_prev_in is not None
        else torch.zeros(B, t_nmv, dtype=torch.float32, device=device)
    )
    h_ref = ref_h_in.to(device) if ref_h_in is not None else None
    prev_ref = (
        ref_prev_in.to(device)
        if ref_prev_in is not None
        else torch.zeros(B, t_nmv, dtype=torch.float32, device=device)
    )

    # Pre-allocate on-device trajectory buffers (zero per-step GPU->CPU sync stalls; bulk move to CPU once after loop!)
    obs_buf = torch.zeros(B, L, size_pkt, dtype=torch.float32, device=device)
    prev_buf = torch.zeros(B, L, t_nmv, dtype=torch.float32, device=device)
    mem_buf = torch.zeros(B, L, t_ncv + t_nmv, net.mem, dtype=torch.float16, device=device) if net.mem else None
    rel_snaps = torch.zeros(B, n_snaps, SQ.rel_state_size(t_ncv, t_nmv), dtype=torch.float32, device=device) if net.rel else None
    has_rel_truth = (not ready.is_mech) or (teacher is not None and teacher.gain_pub is not None)
    rel_true_snaps = (
        torch.zeros(B, n_snaps, t_ncv, t_nmv, dtype=torch.float16, device=device)
        if (need_rel_labels and net.rel and has_rel_truth)
        else None
    )

    act_exec_buf = torch.zeros(B, L, t_nmv, dtype=torch.float32, device=device)
    act_raw_buf = torch.zeros(B, L, t_nmv, dtype=torch.float32, device=device)
    act_eps_buf = torch.zeros(B, L, t_nmv, dtype=torch.float16, device=device) if (stochastic and log_std is not None) else None
    old_logp_buf = torch.zeros(B, L, dtype=torch.float32, device=device)
    act_teacher_buf = torch.zeros(B, L, t_nmv, dtype=torch.float32, device=device) if (need_teacher and teacher is not None) else None
    ref_mean_buf = torch.zeros(B, L, t_nmv, dtype=torch.float16, device=device) if ref_net is not None else None
    valid_buf = torch.ones(B, L, dtype=torch.bool, device=device)
    rew_buf = torch.zeros(B, L, dtype=torch.float32, device=device)
    done_buf = torch.zeros(B, L, dtype=torch.bool, device=device)
    shock_w_buf = torch.ones(B, L, dtype=torch.float32, device=device)

    # Keep large PPO-only privileged/belief tensors on CPU to stay lean on 16GB GPUs
    priv_cv_buf = torch.zeros(B, L, t_ncv, N.PRIV_CV, dtype=torch.float16) if collect_priv else None
    priv_mv_buf = torch.zeros(B, L, t_nmv, N.PRIV_MV, dtype=torch.float16) if collect_priv else None
    priv_ed_buf = torch.zeros(B, L, t_ncv, t_nmv, N.PRIV_EDGE, dtype=torch.float16) if collect_priv else None
    priv_g_buf = torch.zeros(B, L, N.PRIV_G, dtype=torch.float16) if collect_priv else None
    bel_cv_buf = torch.zeros(B, L, t_ncv, BELIEF_CV, dtype=torch.float16) if collect_priv else None
    bel_mv_buf = torch.zeros(B, L, t_nmv, BELIEF_MV, dtype=torch.float16) if collect_priv else None
    bel_g_buf = torch.zeros(B, L, BELIEF_G, dtype=torch.float16) if collect_priv else None

    # Track persistent steady-state offset streak per episode (cures NeqSim under-integration!)
    persist_cnt = torch.zeros(B, dtype=torch.long, device=device)
    ever_failed = torch.zeros(B, dtype=torch.bool, device=device)
    mv_mask_out = torch.zeros(B, t_nmv, dtype=torch.float32)
    rows_mask_out = torch.zeros(B, t_ncv, dtype=torch.float32)
    link_out = torch.zeros(B, t_ncv, t_nmv, dtype=torch.float32)

    if log_std is not None:
        log_std_dev = log_std.detach().to(device=device, dtype=torch.float32)
        if split_std and log_std_dev.ndim == 1 and log_std_dev.numel() == 2:
            ls_ep = torch.where(unpaired_dev, log_std_dev[1], log_std_dev[0])
            log_std_dev = ls_ep[:, None].expand(B, t_nmv)
        elif log_std_dev.ndim == 0 or (log_std_dev.ndim == 1 and log_std_dev.numel() == 1):
            log_std_dev = log_std_dev.view(1, 1).expand(B, t_nmv)
        elif log_std_dev.ndim == 1:
            log_std_dev = log_std_dev[None, :t_nmv].expand(B, t_nmv)
        if dim_scale_std and t_nmv > 5:
            # Keep total multi-MV Gaussian excitation energy invariant across 5, 10, 20 MVs
            log_std_dev = log_std_dev - 0.5 * math.log(float(t_nmv) / 5.0)
    else:
        log_std_dev = None

    loss_sum_t = torch.zeros((), dtype=torch.float32, device=device)
    loss_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
    ep_loss_sum = torch.zeros(B, dtype=torch.float32, device=device)
    ep_loss_cnt = torch.zeros(B, dtype=torch.float32, device=device)
    sat_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
    act_sq_sum_t = torch.zeros((), dtype=torch.float32, device=device)
    act_elem_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
    trip_any = torch.zeros(B, dtype=torch.bool, device=device)
    nb = max(1, int(noise_block))
    eps_block: Optional[torch.Tensor] = None
    k = int(start_k)

    for t in range(L):
        # Record pre-step recurrent state parts (mem_in before step t, rel snapshot at stride boundaries)
        parts = net.extract_state_parts(h, t_ncv, t_nmv)
        if mem_buf is not None and parts["mem"] is not None:
            mem_buf[:, t] = parts["mem"].to(dtype=torch.float16)
        if rel_snaps is not None and (t % stride == 0) and parts["rel"] is not None:
            rel_snaps[:, t // stride] = parts["rel"]

        obs_raw = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        if unpaired_dev is not None and bool(unpaired_dev.any()):
            keep_pair = (~unpaired_dev).to(device=obs_raw["pairing"].device, dtype=obs_raw["pairing"].dtype)
            obs_raw = dict(obs_raw)
            obs_raw["pairing"] = obs_raw["pairing"] * keep_pair[:, None, None]
            obs_raw["gain_sign"] = obs_raw["gain_sign"] * keep_pair[:, None]
        pkt = obs_to_aio_packet(
            obs_raw,
            units="normalized",
            pad_to_aio_shape=True,
            target_shape=(t_ncv, t_nmv),
            device=device,
            dtype=torch.float32,
        )
        o_can, s_sign = canonical(pkt, None)

        if t == 0:
            rows_m, link_m = hflash_public_masks(obs_raw, batch.ncv, batch.nmv, pad_to_aio_shape=True)
            rows_mask_out.copy_(rows_m.cpu())
            link_out.copy_(link_m.cpu())
            mm0 = obs_raw["mv_mask"].float()
            if mm0.shape[1] < t_nmv:
                mm0 = F.pad(mm0, (0, t_nmv - mm0.shape[1]))
            mv_mask_out.copy_(mm0.cpu())

        obs_buf[:, t] = o_can
        prev_buf[:, t] = prev

        if rel_true_snaps is not None and (t % stride == 0):
            rt = _compute_mech_or_synth_rel_true(batch, st, k, s_sign, t_ncv, t_nmv, teacher)
            rel_true_snaps[:, t // stride] = rt.to(dtype=torch.float16, device=device)

        # Actor single-step forward (uses fast Room KV cache under torch.no_grad(); skip unused pairwise read head)
        mean, _, mask, _, h = net.steps(o_can[:, None], prev[:, None], h, need_read=False)
        mean_t = mean[:, 0]
        mask_t = mask[:, 0]

        # Optional frozen Stage A reference policy forward (for Stage B KL anchor)
        if ref_net is not None and ref_mean_buf is not None:
            rmean, _, _, _, h_ref = ref_net.steps(o_can[:, None], prev_ref[:, None], h_ref, need_read=False)
            ref_mean_buf[:, t] = rmean[:, 0].to(dtype=torch.float16)

        # Belief-Aware Asymmetric Critic features BEFORE stepping environment
        if collect_priv and priv_cv_buf is not None:
            p_cv, p_mv, p_ed, p_cm, p_mm, p_g = physics_state_to_priv_features(batch, st, k)
            p_cv, p_mv, p_ed, p_cm, p_mm = _permute_priv_to_public(batch, p_cv, p_mv, p_ed, p_cm, p_mm)
            if p_cv.shape[1] < t_ncv:
                p_cv = F.pad(p_cv, (0, 0, 0, t_ncv - p_cv.shape[1]))
                p_cm = F.pad(p_cm, (0, t_ncv - p_cm.shape[1]))
            if p_mv.shape[1] < t_nmv:
                p_mv = F.pad(p_mv, (0, 0, 0, t_nmv - p_mv.shape[1]))
                p_mm = F.pad(p_mm, (0, t_nmv - p_mm.shape[1]))
            if p_ed.shape[1] < t_ncv or p_ed.shape[2] < t_nmv:
                p_ed = F.pad(p_ed, (0, 0, 0, t_nmv - p_ed.shape[2], 0, t_ncv - p_ed.shape[1]))
            b_cv, b_mv, b_g = extract_belief_features(
                getattr(net.actor, "rel_feat_last", None),
                p_cm.to(device),
                p_mm.to(device),
                unpaired_dev,
                unit_scale=unit_scale_dev if use_hold_scale else None,
            )
            priv_cv_buf[:, t].copy_(p_cv.to(dtype=torch.float16, device="cpu"))
            priv_mv_buf[:, t].copy_(p_mv.to(dtype=torch.float16, device="cpu"))
            priv_ed_buf[:, t].copy_(p_ed.to(dtype=torch.float16, device="cpu"))
            priv_g_buf[:, t].copy_(p_g.to(dtype=torch.float16, device="cpu"))
            bel_cv_buf[:, t].copy_(b_cv.to(dtype=torch.float16, device="cpu"))
            bel_mv_buf[:, t].copy_(b_mv.to(dtype=torch.float16, device="cpu"))
            bel_g_buf[:, t].copy_(b_g.to(dtype=torch.float16, device="cpu"))

        # Query 100% public-instrument MPC teacher (always fed true obs so its observer stays synced!)
        a_teacher_can: Optional[torch.Tensor] = None
        if need_teacher and teacher is not None and act_teacher_buf is not None:
            a_t_pub = teacher.act(obs_raw, batch=batch, state=st, k=k).to(device=device, dtype=torch.float32)
            if a_t_pub.shape[1] < t_nmv:
                a_t_pub = F.pad(a_t_pub, (0, t_nmv - a_t_pub.shape[1]))
            a_teacher_can = (a_t_pub * s_sign * mask_t).clamp(-1.0, 1.0)
            act_teacher_buf[:, t] = a_teacher_can

        # Choose executed action (Stage A: 85% student / 15% noisy teacher; Stage B: squashed Gaussian)
        if stochastic and log_std_dev is not None:
            if eps_block is None or (t % nb == 0):
                if g_cpus is not None:
                    eps_block = torch.cat(
                        [torch.randn(B_base, t_nmv, generator=gc, dtype=torch.float32) for gc in g_cpus],
                        dim=0,
                    ).to(device=device, non_blocking=(device.type == "cuda"))
                else:
                    eps_block = torch.randn(B, t_nmv, generator=g_cpu, dtype=torch.float32).to(
                        device=device, non_blocking=(device.type == "cuda")
                    )
            eps = eps_block
            z_raw = mean_t + log_std_dev.exp().clamp(0.02, 0.75) * eps
            a_exec_can = torch.tanh(z_raw) * mask_t
            lp_t, _ = squashed_gaussian_log_prob(mean_t, log_std_dev, z_raw, mask_t)
            act_raw_buf[:, t] = z_raw
            if act_eps_buf is not None:
                act_eps_buf[:, t] = eps.to(dtype=torch.float16)
            old_logp_buf[:, t] = lp_t
        else:
            a_stu = torch.tanh(mean_t) * mask_t
            if a_teacher_can is not None and has_teacher_driven:
                noise_t = (
                    torch.randn(B, t_nmv, generator=g_cpu, dtype=torch.float32).to(device=device) * float(teacher_noise)
                    if teacher_noise > 0.0
                    else 0.0
                )
                a_t_noisy = (a_teacher_can + noise_t).clamp(-1.0, 1.0) * mask_t
                a_exec_can = torch.where(teacher_driven_dev[:, None], a_t_noisy, a_stu)
            else:
                a_exec_can = a_stu
            act_raw_buf[:, t] = mean_t

        act_exec_buf[:, t] = a_exec_can

        # Compute bounded anti-timidity / persistent-offset step weight for DAgger covering BOTH
        # tracked CV errors AND zone CV violations + approaching-limit warnings (fixes pure-zone drift!).
        cv_band = obs_raw["cv_band"].float().clamp_min(1e-6)
        cv_val = obs_raw["cv_value"].float()
        cv_mk = (obs_raw["cv_mask"].float() * obs_raw["cv_known"].float()).to(device)
        trk_err = ((cv_val - obs_raw["cv_target"].float()).abs() / cv_band).to(device) * obs_raw["cv_is_tracked"].float().to(device) * cv_mk
        zon_lo_v = F.relu((obs_raw["cv_lo"].float() - cv_val) / cv_band)
        zon_hi_v = F.relu((cv_val - obs_raw["cv_hi"].float()) / cv_band)
        zon_viol = (zon_lo_v + zon_hi_v).to(device) * obs_raw["cv_is_zone"].float().to(device) * cv_mk
        zon_margin = F.relu(
            0.5 - torch.minimum((cv_val - obs_raw["cv_lo"].float()) / cv_band, (obs_raw["cv_hi"].float() - cv_val) / cv_band)
        ).to(device) * obs_raw["cv_is_zone"].float().to(device) * cv_mk
        max_err = torch.maximum(trk_err, 8.0 * zon_viol + 1.5 * zon_margin).amax(dim=-1)
        persist_cnt = torch.where(max_err >= float(persist_thresh), persist_cnt + 1, torch.zeros_like(persist_cnt))
        is_persist = (persist_cnt >= int(persist_steps)).float()
        sw = (1.0 + float(shock_w) * max_err.clamp(0.0, 8.0) / 4.0 + float(persist_w) * is_persist).clamp(0.1, 2.5)
        shock_w_buf[:, t] = sw

        # Diagnostics on student action amplitude & saturation (pure GPU accumulation, zero per-step sync)
        a_diag = torch.tanh(mean_t) * mask_t
        act_sq_sum_t = act_sq_sum_t + (a_diag * a_diag).sum()
        sat_cnt_t = sat_cnt_t + ((a_diag.abs() > 0.95) & (mask_t > 0.5)).float().sum()
        act_elem_cnt_t = act_elem_cnt_t + mask_t.sum()

        # Step black-box Hflash plant (strictly `torch.no_grad()`)
        a_pub_exec = ((a_exec_can * s_sign)[:, :orig_nmv]).to(device=sim_dev, dtype=batch.dtype)
        st, out = hflash.step(batch, st, a_pub_exec, k)
        k += 1

        step_fail = (out.fail | out.trip).to(device=device, dtype=torch.bool)
        was_valid = ~ever_failed
        valid_buf[:, t] = was_valid

        # Undistorted H5 hard control cost + exact infinite-horizon absorbing L_FAIL=500 cliff.
        # Under Hflash evaluation a tripped plant stays at L_FAIL=500 for every remaining step;
        # charging -max(raw_loss, 500) / (1 - gamma) upon termination guarantees tripping is ALWAYS
        # strictly worse than fighting through any hard surviving nonlinear episode (zero suicide hack).
        raw_loss = out.loss.float().to(device=device).nan_to_num(500.0, 500.0, 500.0)
        newly_failed = step_fail & was_valid
        if reward_mode == "h5_log":
            # Exact step-level AIOGym-Bench H5 derivative over s_raw >= -3.0 (raw_loss <= 4.0 * unit_scale),
            # transitioning C^1-smoothly to -3.0 - log1p(-s_raw - 3.0) for severe blowups (s_raw < -3.0):
            #   - Hold -> 0.0, Oracle -> +1.0 (zero Hold-collapse timidity)
            #   - Full -1.0 linear slope up to 4x Hold (captures real shock spikes & zone violations)
            #   - Strictly non-zero log gradient at 10x..100x blowups (unlike tanh which died at 4x!)
            #   - Bounded GAE variance + strictly worse absorbing trip cliff (-12.0 / (1 - gamma)).
            assert hold_ref_dev is not None
            s_raw = (hold_ref_dev - raw_loss) / unit_scale_dev
            r_surv = torch.where(
                s_raw >= -3.0,
                s_raw,
                -3.0 - torch.log1p((-s_raw - 3.0).clamp_min(0.0)),
            )
            if absorbing_fail and float(gamma) > 0.0:
                trip_extra = torch.full_like(raw_loss, 12.0 / max(1e-4, 1.0 - float(gamma)))
            else:
                trip_extra = torch.zeros_like(raw_loss)
            r_t = r_surv - newly_failed.float() * (trip_extra + float(fail_penalty) / unit_scale_dev)
        elif reward_mode == "h5_score":
            # Exact step-level AIOGym-Bench H5 0-100 score reward (divided by 100):
            #   Hold -> 0.0, Oracle -> +1.0, worse-than-Hold -> C^1 smooth -1.5 * tanh(-s_raw / 1.5).
            # Eliminates the 11:1 asymmetric Hold-collapse trap on 48x20 while preserving exact slope -1.0
            # at Hold and a 4x strictly worse absorbing trip cliff (-6.0 / (1 - gamma)).
            assert hold_ref_dev is not None
            s_raw = (hold_ref_dev - raw_loss) / unit_scale_dev
            r_surv = torch.where(s_raw >= 0.0, s_raw, -1.5 * torch.tanh(-s_raw / 1.5))
            if absorbing_fail and float(gamma) > 0.0:
                trip_extra = torch.full_like(raw_loss, 6.0 / max(1e-4, 1.0 - float(gamma)))
            else:
                trip_extra = torch.zeros_like(raw_loss)
            r_t = r_surv - newly_failed.float() * (trip_extra + float(fail_penalty) / unit_scale_dev)
        elif reward_mode == "hold_norm":
            raw_scaled = raw_loss / unit_scale_dev
            # Strictly linear in [0, 8x hold_loss], smoothly bounded at 12x for extreme spikes so one
            # runaway unit cannot inflate GAE std and drown out the rest of the batch.
            scaled_loss = torch.where(
                raw_scaled <= 8.0,
                raw_scaled,
                8.0 + 4.0 * torch.tanh((raw_scaled - 8.0) / 8.0),
            )
            if absorbing_fail and float(gamma) > 0.0:
                trip_base = (torch.maximum(raw_loss, torch.full_like(raw_loss, 500.0)) / unit_scale_dev).clamp(25.0, 40.0)
                trip_extra = trip_base * (float(gamma) / max(1e-4, 1.0 - float(gamma)))
            else:
                trip_extra = torch.zeros_like(raw_loss)
            r_t = -scaled_loss - newly_failed.float() * (trip_extra + float(fail_penalty) / unit_scale_dev)
        else:
            if absorbing_fail and float(gamma) > 0.0:
                trip_base = torch.maximum(raw_loss, torch.full_like(raw_loss, 500.0))
                trip_extra = trip_base * (float(gamma) / max(1e-4, 1.0 - float(gamma)))
            else:
                trip_extra = torch.zeros_like(raw_loss)
            r_t = -raw_loss - newly_failed.float() * (trip_extra + float(fail_penalty))
        rew_buf[:, t] = torch.where(was_valid, r_t, torch.zeros_like(r_t))
        # Record TRUE termination only (failed/tripped); surviving episodes bootstrap V(s_L, b_L) cleanly in GAE
        done_buf[:, t] = step_fail

        wv_f = was_valid.float()
        wv_n = wv_f.sum()
        has_wv = (wv_n > 0.0).float()
        loss_sum_t = loss_sum_t + (raw_loss * wv_f).sum() / wv_n.clamp_min(1.0) * has_wv
        loss_cnt_t = loss_cnt_t + has_wv
        ep_loss_sum = ep_loss_sum + torch.where(was_valid, raw_loss, torch.full_like(raw_loss, 500.0))
        ep_loss_cnt = ep_loss_cnt + 1.0
        ever_failed = ever_failed | step_fail
        trip_any = trip_any | step_fail

        prev = a_exec_can
        prev_ref = a_exec_can

        # Cross window boundary seamlessly if rollout crosses HORIZON
        if k >= HORIZON and t + 1 < L:
            if base_batch_cpu is not None and g_rep > 1:
                base_batch_cpu = hflash.next_window(base_batch_cpu)
                batch_next = tile_process_batch(base_batch_cpu, g_rep)
                batch = batch_next.to(sim_dev) if sim_dev.type != "cpu" else batch_next
            else:
                batch_next = hflash.next_window(batch.to("cpu") if sim_dev.type != "cpu" else batch)
                batch = batch_next.to(sim_dev) if sim_dev.type != "cpu" else batch_next
            st = hflash.resume(batch, st)
            if teacher is not None:
                teacher.resume(batch)
            k = 0

    # Bulk offload trajectory buffers to CPU ONCE after the rollout loop completes (zero per-step syncs!)
    obs_buf = obs_buf.cpu()
    prev_buf = prev_buf.cpu()
    mem_buf = mem_buf.cpu() if mem_buf is not None else None
    rel_snaps = rel_snaps.cpu() if rel_snaps is not None else None
    rel_true_snaps = rel_true_snaps.cpu() if rel_true_snaps is not None else None
    act_exec_buf = act_exec_buf.cpu()
    act_raw_buf = act_raw_buf.cpu()
    act_eps_buf = act_eps_buf.cpu() if act_eps_buf is not None else None
    old_logp_buf = old_logp_buf.cpu()
    act_teacher_buf = act_teacher_buf.cpu() if act_teacher_buf is not None else None
    ref_mean_buf = ref_mean_buf.cpu() if ref_mean_buf is not None else None
    valid_buf = valid_buf.cpu()
    rew_buf = rew_buf.cpu()
    done_buf = done_buf.cpu()
    shock_w_buf = shock_w_buf.cpu()
    loss_sum = float(loss_sum_t.item())
    loss_cnt = max(1.0, float(loss_cnt_t.item()))
    act_sq_sum = float(act_sq_sum_t.item())
    sat_cnt = float(sat_cnt_t.item())
    act_elem_cnt = float(act_elem_cnt_t.item())

    # Bootstrap (s_L, b_L) features for Stage B GAE on surviving episodes
    bootstrap_feats: Optional[dict[str, torch.Tensor]] = None
    if collect_priv:
        p_cv, p_mv, p_ed, p_cm, p_mm, p_g = physics_state_to_priv_features(batch, st, k)
        p_cv, p_mv, p_ed, p_cm, p_mm = _permute_priv_to_public(batch, p_cv, p_mv, p_ed, p_cm, p_mm)
        if p_cv.shape[1] < t_ncv:
            p_cv = F.pad(p_cv, (0, 0, 0, t_ncv - p_cv.shape[1]))
            p_cm = F.pad(p_cm, (0, t_ncv - p_cm.shape[1]))
        if p_mv.shape[1] < t_nmv:
            p_mv = F.pad(p_mv, (0, 0, 0, t_nmv - p_mv.shape[1]))
            p_mm = F.pad(p_mm, (0, t_nmv - p_mm.shape[1]))
        if p_ed.shape[1] < t_ncv or p_ed.shape[2] < t_nmv:
            p_ed = F.pad(p_ed, (0, 0, 0, t_nmv - p_ed.shape[2], 0, t_ncv - p_ed.shape[1]))
        b_cv, b_mv, b_g = extract_belief_features(
            getattr(net.actor, "rel_feat_last", None),
            p_cm.to(device),
            p_mm.to(device),
            unpaired_dev,
            unit_scale=unit_scale_dev if use_hold_scale else None,
        )
        bootstrap_feats = dict(
            priv_cv=p_cv.cpu(),
            priv_mv=p_mv.cpu(),
            priv_edge=p_ed.cpu(),
            priv_g=p_g.cpu(),
            belief_cv=b_cv.cpu(),
            belief_mv=b_mv.cpu(),
            belief_g=b_g.cpu(),
            alive=(~ever_failed).cpu(),
        )

    if clear_rooms_after:
        net.forget()
        if ref_net is not None:
            ref_net.forget()

    if was_train:
        net.train()

    # Advantage-Gated Self-Improving DAgger mask: NEVER imitate a weak/divergent teacher or one
    # that performs worse than our student, and boost poor/blowup episodes so -100 tails collapse fast!
    stu_loss_cpu = (ep_loss_sum / ep_loss_cnt.clamp_min(1.0)).cpu()
    if onpolicy_teacher_gate:
        # Pure on-teacher-policy (teacher_mix=1.0) quality gate: zero off-policy screaming!
        # Keeps ONLY told, non-failing, non-drifting, smooth episodes where StaticMPC beats 0.75*Hold
        # (or stays calm on already-quiet hold<=1.0 units).
        ep_ok = (~ever_failed.cpu()) & told_cpu
        if hold_l_cpu is not None:
            ep_ok = ep_ok & (
                (stu_loss_cpu <= 0.75 * hold_l_cpu)
                | ((hold_l_cpu <= 1.0) & (stu_loss_cpu <= hold_l_cpu + 0.15))
            )
        if not ready.is_mech and getattr(batch, "family_id", None) is not None:
            fids_cpu = batch.family_id.detach().cpu()
            for bad_fid in _DRIFT_NONLINEAR_FIDS:
                ep_ok = ep_ok & (fids_cpu != int(bad_fid))
        if act_teacher_buf is not None:
            m_t = mv_mask_out[:, None, :].clamp_min(0.0)
            m_den = (mv_mask_out.clamp_min(0.0).sum(dim=-1) * float(L)).clamp_min(1.0)
            t_sat_ep = ((act_teacher_buf.abs() > 0.95).float() * m_t).sum(dim=(1, 2)) / m_den
            ep_ok = ep_ok & (t_sat_ep < 0.15)
        teacher_gate_cpu = ep_ok.float()
    elif adv_gate_teacher and teacher_ok_src is not None and teacher_loss_src is not None:
        t_ok = teacher_ok_src.bool().cpu()
        t_loss = teacher_loss_src.float().cpu()
        adv_ok = t_ok & (teacher_driven_cpu | (t_loss <= 1.05 * stu_loss_cpu + 0.1))
        teacher_gate_cpu = adv_ok.float()
        if hold_l_cpu is not None:
            hl_safe = hold_l_cpu.clamp_min(0.25)
            ep_boost = torch.where(
                stu_loss_cpu > 0.75 * hl_safe,
                torch.full_like(stu_loss_cpu, 2.0),
                torch.where(stu_loss_cpu > 0.35 * hl_safe, torch.full_like(stu_loss_cpu, 1.4), torch.ones_like(stu_loss_cpu)),
            )
            shock_w_buf = (shock_w_buf * ep_boost[:, None]).clamp(0.1, 4.0)
    else:
        teacher_gate_cpu = torch.ones(B, dtype=torch.float32)

    chunk = TrajectoryChunk(
        dims=ready.dims,
        is_mech=ready.is_mech,
        snap_stride=stride,
        obs=obs_buf,
        prev=prev_buf,
        mem_in=mem_buf,
        rel_snaps=rel_snaps,
        act_exec=act_exec_buf,
        act_raw=act_raw_buf,
        old_logp=old_logp_buf,
        act_teacher=act_teacher_buf,
        told_mask=told_cpu,
        mv_mask=mv_mask_out,
        rows_mask=rows_mask_out,
        link=link_out,
        step_valid=valid_buf,
        reward=rew_buf,
        done=done_buf,
        shock_weight=shock_w_buf,
        act_eps=act_eps_buf,
        rel_true_snaps=rel_true_snaps,
        ref_mean=ref_mean_buf,
        priv_cv=priv_cv_buf,
        priv_mv=priv_mv_buf,
        priv_edge=priv_ed_buf,
        priv_g=priv_g_buf,
        belief_cv=bel_cv_buf,
        belief_mv=bel_mv_buf,
        belief_g=bel_g_buf,
        teacher_gate=teacher_gate_cpu,
        unit_scale=unit_scale_cpu,
        noise_block=nb,
    )
    told_gate_den = max(1.0, float(told_cpu.float().sum().item()))
    teacher_act_rms = 0.0
    teacher_act_sat = 0.0
    if act_teacher_buf is not None:
        tm_el = (teacher_gate_cpu * told_cpu.float())[:, None, None] * mv_mask_out[:, None, :].clamp_min(0.0) * valid_buf[:, :, None].float()
        tm_den = float(tm_el.sum().item())
        if tm_den > 0.0:
            teacher_act_rms = float(((act_teacher_buf * act_teacher_buf * tm_el).sum().item() / tm_den) ** 0.5)
            teacher_act_sat = float((((act_teacher_buf.abs() > 0.95).float() * tm_el).sum().item()) / tm_den)
    info = dict(
        state=st,
        batch=batch,
        actor_h=h,
        actor_prev=prev,
        ref_h=h_ref,
        ref_prev=prev_ref,
        next_k=k,
        bootstrap_feats=bootstrap_feats,
        ever_failed=ever_failed.cpu(),
        mean_h5_loss=loss_sum / loss_cnt,
        fail_rate=float(trip_any.float().mean().item()),
        act_rms=math.sqrt(act_sq_sum / max(1.0, act_elem_cnt)),
        act_sat=sat_cnt / max(1.0, act_elem_cnt),
        teacher_act_rms=teacher_act_rms,
        teacher_act_sat=teacher_act_sat,
        teacher_gate_frac=float((teacher_gate_cpu * told_cpu.float()).sum().item() / told_gate_den),
        unit_scale_med=float(unit_scale_cpu.median().item()),
        env_steps=B * L,
    )
    return chunk, info


@torch.no_grad()
def collect_grpo_group_chunks(
    net: SQ.SeqAIO,
    ready: ReadyBatch,
    *,
    group_size: int = 4,
    device: torch.device,
    **kwargs: Any,
) -> tuple[list[TrajectoryChunk], dict[str, Any]]:
    """Collect `group_size` CRN-GRPO rollouts on `ready` in a single batched `(group_size * B)` pass.

    Bit-exact equivalent to running `group_size` sequential `collect_rollout_chunk` calls with
    `rng_seed = ready.seed + gi * 10007`, while eliminating `group_size`x kernel launch overhead.
    """
    g = max(2, int(group_size))
    seeds = [int(ready.seed) + gi * 10007 for gi in range(g)]
    kwargs.setdefault("clear_rooms_after", True)
    chunk_all, info = collect_rollout_chunk(
        net,
        ready,
        device=device,
        group_size=g,
        group_rng_seeds=seeds,
        **kwargs,
    )
    return split_trajectory_chunk(chunk_all, g), info
