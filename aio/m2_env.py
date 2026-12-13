"""AIO M.2 (`OmniPlan`) Zero-Leakage Universal Pathology Curriculum, Adaptive Causal Oracle,
and Classical Integrating / Dead-Time / Non-Minimum-Phase (RHP) Stress Evaluator.

Strict constitutional guarantees:
  - 100% zero-leakage: training seeds mapped strictly into `[10M, 150M]`; `assert_zero_leakage`
    blocks all 14 `mech-heldout`, all 6 `mech-industrial`, and external suites.
  - `AdaptiveCausalOracleM2` and all privileged fault / step-response target extractors are
    strictly training-side only and never imported or referenced by `AIOM2Net` / `AIOM2Controller`.
  - Leaves `hflash/` 100% untouched so frozen `AIOGym Bench` comparability is preserved identically.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

import hflash
from aio.dense_apc import symlog
from aio.dense_v3_train import _shift_step_response
from aio.nodiff_env import (
    ALLOWED_MECH_DEV,
    ALLOWED_MECH_TRAIN,
    AsyncBatchPrefetcher,
    ReadyBatch,
    assert_zero_leakage,
    sample_train_mech_drift_config,
    sanitize_train_seed,
)
from hflash.control.baselines import Hold
from hflash.control.dmc import (
    DMCSolver,
    StepResponseModel,
    _permute_cv,
    _permute_mv,
    effective_horizon,
    step_responses,
)
from hflash.control.oracle import ExactLinearNow, _active_actuator_faults, calm_free_response_linear
from hflash.plants.registry import REGISTRY as HF_PLANT_REGISTRY
from hflash.core.linear_kernel import (
    LEV_STOP,
    apply_output_curve,
    compute_phi,
    output_curve_deriv,
    valve_authority,
    valve_authority_deriv,
    valve_flow,
    valve_flow_deriv,
)
from hflash.core.types import (
    FAULT_BAD,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    FAULT_SLEW_DEGRADE,
    FAULT_STICK,
    ProcessBatch,
    SimState,
)
from hflash.plants.prior import FAMILY_IDS
from hflash.protocol.obs import PublicSpec, permute_action

# Globally balanced Universal Pretrained APC mixture covering all 13 H-Flash physics families:
# everyday industrial MIMO/SISO operation (~61%) + high-realism industrial pathologies (~39%)
# so no single niche dominates or degrades universal plug-and-play control.
UNIVERSAL_M2_MIXTURE: dict[str, float] = {
    "standard_v2": 0.26,
    "grade_transition": 0.11,
    "step_load_shock": 0.10,
    "boundary_park": 0.08,
    "multi_fault_stress": 0.08,
    "strong_nonlinear": 0.06,
    "long_delay_rhp": 0.06,
    "turndown": 0.04,
    "periodic_disturbance": 0.02,
    "ill_conditioned_rga": 0.05,
    "split_range_cascade": 0.05,
    "async_lab_fouling": 0.05,
    "safety_trip_unstable": 0.04,
}
# Backward-compatible alias
OMNI_M2_MIXTURE: dict[str, float] = UNIVERSAL_M2_MIXTURE


def lookup_batch_by_size(
    dims: tuple[int, int],
    batch_by_size: Mapping[tuple[int, int], int],
    default: int = 16,
) -> int:
    """Exact or conservative nearest-upper-tier batch lookup for arbitrary continuous `(ncv, nmv)` sizes."""
    if dims in batch_by_size:
        return max(1, int(batch_by_size[dims]))
    if not batch_by_size:
        return max(1, int(default))
    ncv = int(dims[0])
    ordered = sorted(((int(k[0]), int(v)) for k, v in batch_by_size.items()), key=lambda x: x[0])
    for tier_ncv, tier_b in ordered:
        if ncv <= tier_ncv:
            return max(1, tier_b)
    return max(1, ordered[-1][1])


def parse_size_weights_m2(spec: str) -> tuple[tuple[int, int, float], ...]:
    """Parse arbitrary `(ncv, nmv)` weights like `'4x2:0.10,12x5:0.26,24x10:0.30,48x20:0.34'`."""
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
        if ncv < 1 or nmv < 1:
            raise ValueError(f"Invalid size {ncv}x{nmv}")
        if w > 0.0:
            items.append((ncv, nmv, w))
    if not items:
        raise ValueError(f"Empty size spec: {spec!r}")
    tot = sum(w for _, _, w in items)
    return tuple((c, m, w / tot) for c, m, w in items)


class OmniPathologyEnvFactory:
    """Zero-leakage black-box Universal Pretrained APC training factory mixing:
      - Globally balanced `UNIVERSAL_M2_MIXTURE` across continuous multi-scale topologies
        (`4x2`, `8x4`, `12x5`, `16x7`, `24x10`, `48x20`);
      - All 18 MIT `mech-dev` mechanistic ODE/DAE families across `12x5`, `24x10`, and `48x20`
        (mixing clean ODE physics and industrial drift/valve-wear regimes).
    Compatible with `aio.nodiff_env.AsyncBatchPrefetcher`.
    """

    def __init__(
        self,
        *,
        size_weights: Sequence[tuple[int, int, float]] = (
            (4, 2, 0.08),
            (8, 4, 0.10),
            (12, 5, 0.24),
            (16, 7, 0.12),
            (24, 10, 0.22),
            (48, 20, 0.24),
        ),
        batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
        mixture: Optional[Mapping[str, float]] = None,
        mech_prob: float = 0.24,
        mech_batch: int = 12,
        mech_size_weights: Sequence[tuple[int, int, float]] = (
            (12, 5, 0.65),
            (24, 10, 0.20),
            (48, 20, 0.15),
        ),
        mech_fams_per_batch: int = 3,
        mech_drift_prob: float = 0.55,
        unpaired_prob: float = 0.22,
        faults_prob: float = 0.30,
        stock_p: float = 0.35,
        iz_p: float = 0.45,
        base_seed: int = 20_261_300,
    ) -> None:
        self.size_weights = tuple(size_weights)
        self.batch_by_size = dict(
            batch_by_size or {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 12}
        )
        self.mixture = dict(UNIVERSAL_M2_MIXTURE if mixture is None else mixture)
        self.mech_prob = float(max(0.0, min(1.0, mech_prob)))
        self.mech_batch = max(1, int(mech_batch))
        self.mech_size_weights = tuple(mech_size_weights)
        self.mech_fams_per_batch = max(1, min(len(ALLOWED_MECH_TRAIN), int(mech_fams_per_batch)))
        self.mech_drift_prob = float(max(0.0, min(1.0, mech_drift_prob)))
        self.unpaired_prob = float(max(0.0, min(1.0, unpaired_prob)))
        self.faults_prob = float(max(0.0, min(1.0, faults_prob)))
        self.stock_p = float(max(0.0, min(1.0, stock_p)))
        self.iz_p = float(max(0.0, min(1.0, iz_p)))
        self._counter = int(base_seed)
        import threading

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
            mech_size_weights=self.mech_size_weights,
            mech_fams_per_batch=self.mech_fams_per_batch,
            mech_drift_prob=self.mech_drift_prob,
            unpaired_prob=self.unpaired_prob,
            faults_prob=self.faults_prob,
            stock_p=self.stock_p,
            iz_p=self.iz_p,
        )

    @staticmethod
    @torch.no_grad()
    def _build_from_cfg(
        cfg: Mapping[str, Any],
        ticket: int,
        *,
        force_mech: Optional[bool] = None,
        force_dims: Optional[tuple[int, int]] = None,
        force_family: Optional[str] = None,
    ) -> ReadyBatch:
        seed = sanitize_train_seed(ticket)
        g = torch.Generator(device="cpu").manual_seed(seed)
        is_mech = (
            (float(torch.rand(1, generator=g).item()) < float(cfg["mech_prob"]))
            if (force_mech is None and force_family is None)
            else bool(force_mech)
        )

        if is_mech:
            mech_sw = cfg.get("mech_size_weights") or ((12, 5, 1.0),)
            if force_dims is not None and force_dims in ((12, 5), (24, 10), (48, 20)):
                dims = force_dims
            else:
                um = float(torch.rand(1, generator=g).item())
                mtot = sum(float(p) for _, _, p in mech_sw)
                mcum = 0.0
                dims = (mech_sw[0][0], mech_sw[0][1])
                for c_s, m_s, prob in mech_sw:
                    mcum += float(prob) / max(1e-9, mtot)
                    if um <= mcum:
                        dims = (int(c_s), int(m_s))
                        break
            base_mb = int(cfg["mech_batch"])
            if dims[0] >= 48:
                n = max(1, base_mb // 4)
            elif dims[0] >= 24:
                n = max(1, base_mb // 2)
            else:
                n = max(1, base_mb)
            # Sample across ALL 26 MIT train plants (18 mech-dev + 8 multi-scale pretrain_suite) whose nmv fits `dims`!
            eligible_mech = tuple(
                nm for nm in ALLOWED_MECH_TRAIN if (nm not in HF_PLANT_REGISTRY or HF_PLANT_REGISTRY[nm].nmv <= dims[1])
            ) or ALLOWED_MECH_DEV
            k_fams = min(int(cfg["mech_fams_per_batch"]), len(eligible_mech))
            perm = torch.randperm(len(eligible_mech), generator=g)[:k_fams].tolist()
            picked_plants = tuple(eligible_mech[i] for i in perm)
            mech_kw: dict[str, Any] = {"fast_train": True}
            if float(cfg["mech_drift_prob"]) > 0.0 and float(torch.rand(1, generator=g).item()) < float(cfg["mech_drift_prob"]):
                mech_kw.update(sample_train_mech_drift_config(g, include_sensor_faults=True))
            batch = hflash.build_mech(
                n,
                seed=seed,
                plants=picked_plants,
                dims=f"{dims[0]}x{dims[1]}",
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
                for c_s, m_s, prob in size_weights:
                    cum += prob
                    if u <= cum:
                        dims = (c_s, m_s)
                        break
            n = lookup_batch_by_size(dims, cfg["batch_by_size"], default=16)
            if force_family is not None:
                picked_fam = str(force_family)
            else:
                wmap = cfg["mixture"]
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

            dims_arg: Any = f"{dims[0]}x{dims[1]}" if dims in ((12, 5), (24, 10), (48, 20)) else dims
            build_kw: dict[str, Any] = dict(
                seed=seed,
                dims=dims_arg,
                family=picked_fam,
                device="cpu",
                dtype=torch.float32,
                permute_slots=True,
                faults=float(cfg["faults_prob"]),
                stock_p=float(cfg["stock_p"]),
                iz_p=float(cfg["iz_p"]),
            )
            if picked_fam == "long_delay_rhp":
                build_kw["family_opts"] = {"dd_strata": torch.arange(n, dtype=torch.long) % 3}
            elif picked_fam == "standard_v2" and float(torch.rand(1, generator=g).item()) < 0.15:
                # 15% of standard_v2 batches focus on pure conserving integrating chains (globally balanced!)
                build_kw["stock_p"] = 1.0
                build_kw["iz_p"] = 0.65

            batch = hflash.build(n, **build_kw)
            assert_zero_leakage(batch, seed=seed)

        unpaired = torch.rand(batch.n, generator=g) < float(cfg["unpaired_prob"])
        return ReadyBatch(
            batch=batch,
            teacher=None,
            dims=(batch.ncv, batch.nmv),
            is_mech=is_mech,
            seed=seed,
            stay_windows=1,
            unpaired=unpaired,
            hold_loss=None,
            teacher_loss=None,
            teacher_ok=None,
            tau_floor=None,
        )

    @torch.no_grad()
    def build_one(
        self,
        *,
        force_mech: Optional[bool] = None,
        force_dims: Optional[tuple[int, int]] = None,
        force_family: Optional[str] = None,
    ) -> ReadyBatch:
        ticket = self._next_ticket()
        return self._build_from_cfg(
            self._export_cfg(), ticket, force_mech=force_mech, force_dims=force_dims, force_family=force_family
        )


# ==============================================================================
# 2. Fast Vectorized cuFFT Physics Kernels + Adaptive Causal Oracle M.2
# ==============================================================================
_DAMPED_FIDS: frozenset[int] = frozenset(
    FAMILY_IDS[n]
    for n in ("long_delay_rhp", "strong_nonlinear", "multi_fault_stress")
    if n in FAMILY_IDS
)


@torch.no_grad()
def _active_actuator_faults_at(batch: ProcessBatch, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal active actuator faults `(stick_mv, slew_mult)` at step `k` without cloning `batch`."""
    B, nmv = batch.n, batch.nmv
    dev, dt = batch.device, batch.dtype
    fault = batch.faults
    if fault is None or fault.n_slots == 0:
        return (
            torch.zeros(B, nmv, dtype=torch.bool, device=dev),
            torch.ones(B, nmv, dtype=dt, device=dev),
        )
    on = fault.active & (k >= fault.k0) & (k < fault.k0 + fault.dur)
    stick_mv = ((on & (fault.kind == FAULT_STICK))[:, :, None] & fault.mv_mask).any(dim=1)
    is_slew = (on & (fault.kind == FAULT_SLEW_DEGRADE))[:, :, None] & fault.mv_mask
    slew_mult = torch.where(
        is_slew,
        fault.param[:, :, None].to(dt).clamp(1e-3, 1.0),
        torch.ones_like(is_slew, dtype=dt),
    ).amin(dim=1)
    return stick_mv, slew_mult


@torch.no_grad()
def fast_calm_free_response_linear(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
    ex_fallback: Optional[ExactLinearNow] = None,
) -> torch.Tensor:
    """Thin delegate to native vectorized cuFFT `hflash.control.oracle.calm_free_response_linear`."""
    if len(fz.mech_groups) == 0 and P >= 1:
        y_fft = calm_free_response_linear(fz, st, k, P)
        if y_fft is not None:
            return y_fft
    assert ex_fallback is not None
    return ex_fallback._calm_free_response(fz, st, k, P)


@torch.no_grad()
def fast_step_responses_linear(
    batch: ProcessBatch,
    seg: int | torch.Tensor = 0,
    k: Optional[int] = 0,
    horizon: int = 60,
    state: Optional[SimState] = None,
    *,
    apply_public_perm: bool = True,
) -> StepResponseModel:
    """Thin delegate to native vectorized cuFFT `hflash.control.dmc.step_responses`."""
    return step_responses(batch, seg=seg, k=k, horizon=horizon, state=state, apply_public_perm=apply_public_perm)


class AdaptiveCausalOracleM2:
    """Strictly causal adaptive Oracle teacher for M.2 (zero future foresight, training-side ONLY).

    Upgrades over `FastCausalOracle`:
      1. Immediate segment-change relinearization (`seg != _last_seg`) alongside periodic `relinearize_every`.
      2. Automatic pathology-aware damping (`move_suppression=2.8` on `long_delay_rhp` / `strong_nonlinear` /
         `multi_fault_stress` batches, eliminating teacher ringing on extreme RHP/dead-time units).
      3. Extracts 5-horizon target plan `(1, 3, 8, 16, 32)`, exact 4-horizon canonical step-response profile
         `[S_4, S_16, S_48, S_128]`, exact `is_rhp` inverse-response labels, and exact local Jacobian `* (~stick_mv)`.
    """

    PLAN_OFFSETS: tuple[int, ...] = (1, 3, 8, 16, 32)
    PROF_LAGS: tuple[int, ...] = (4, 16, 48, 128)

    def __init__(
        self,
        *,
        horizon: int = 80,
        replan_every: int = 2,
        relinearize_every: int = 16,
        calm_sync_every: int = 16,
        move_suppression: float = 0.90,
        nonlinear_move_suppression: float = 1.80,
        damped_move_suppression: float = 2.80,
        mech_move_suppression: float = 1.60,
        zone_backoff: float = 0.20,
        obs_gain: float = 0.50,
        integ_l1: float = 0.35,
        integ_l2: float = 0.012,
        fast_linear_kernels: bool = True,
    ) -> None:
        self.horizon = int(horizon)
        self.replan_every = max(1, int(replan_every))
        self.relinearize_every = max(1, int(relinearize_every))
        self.calm_sync_every = max(0, int(calm_sync_every))
        self.move_suppression = float(move_suppression)
        self.nonlinear_move_suppression = float(nonlinear_move_suppression)
        self.damped_move_suppression = float(damped_move_suppression)
        self.mech_move_suppression = float(mech_move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.obs_gain = float(obs_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.fast_linear_kernels = bool(fast_linear_kernels)

        self._ex: Optional[ExactLinearNow] = None
        self._is_mech: bool = False
        self._is_nonlinear: bool = False
        self._eff_ms: float = self.move_suppression
        self._sr: Optional[StepResponseModel] = None
        self._solver: Optional[DMCSolver] = None
        self._S_sh: Optional[torch.Tensor] = None
        self._Sdq_sh: Optional[torch.Tensor] = None
        self._yf: Optional[torch.Tensor] = None
        self._prev_u: Optional[torch.Tensor] = None
        self._prev_d: Optional[torch.Tensor] = None
        self._last_seg: Optional[torch.Tensor] = None
        self._last_step_k: int = -10**9
        self._last_relin_k: int = -10**9
        self._plan_u: Optional[torch.Tensor] = None
        self._last_plan_k: int = -10**9
        self._h_plan: int = max(self.replan_every + 1, max(self.PLAN_OFFSETS) + 2)
        self._sr_base_cache: Optional[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._j_idx_cache: Optional[tuple[tuple[int, ...], torch.Tensor]] = None

    def reset(self, batch: ProcessBatch) -> None:
        self._is_mech = len(batch.mech_groups) > 0
        self._is_nonlinear = self._is_mech
        if self._is_mech:
            self._eff_ms = self.mech_move_suppression
        else:
            fids = getattr(batch, "family_id", None)
            use_nl = False
            is_rhp_fam = False
            if fids is not None and fids.numel() > 0:
                fid_list = [int(f) for f in fids[:8].tolist()]
                is_rhp_fam = any(f == FAMILY_IDS.get("long_delay_rhp", -1) for f in fid_list)
                self._is_nonlinear = any(f == FAMILY_IDS.get("strong_nonlinear", -1) for f in fid_list)
                use_nl = self._is_nonlinear or any(f == FAMILY_IDS.get("multi_fault_stress", -1) for f in fid_list)
            # Crisp family-specific damping: 0.90 everyday industrial, 1.80 nonlinear/fault, 2.80/4.80 long-delay/RHP!
            if is_rhp_fam:
                self._eff_ms = max(self.damped_move_suppression, 4.80) if batch.ncv >= 24 else self.damped_move_suppression
            elif use_nl:
                self._eff_ms = self.nonlinear_move_suppression
            else:
                self._eff_ms = self.move_suppression

        self._ex = ExactLinearNow(
            horizon=self.horizon,
            move_suppression=self._eff_ms,
            zone_backoff=self.zone_backoff,
            relinearize_every=self.relinearize_every,
            auto_horizon=True,
            fast_mech_free=True,
            obs_gain=self.obs_gain,
            integ_l1=self.integ_l1,
            integ_l2=self.integ_l2,
        )
        self._ex.reset(batch)
        self._sr = None
        self._solver = None
        self._S_sh = None
        self._Sdq_sh = None
        self._yf = None
        self._prev_u = None
        self._prev_d = None
        self._last_seg = None
        self._last_step_k = -10**9
        self._last_relin_k = -10**9
        self._plan_u = None
        self._last_plan_k = -10**9
        self._sr_base_cache = None
        self._j_idx_cache = None

    def _update_free_response(self, batch: ProcessBatch, fz: Optional[ProcessBatch], state: SimState, k: int) -> torch.Tensor:
        assert self._sr is not None and self._solver is not None and self._ex is not None
        P = self._solver.P
        dev, dt = state.yt.device, state.yt.dtype
        B, ncv = state.yt.shape
        integ = self._sr.integ.to(dev)

        need_calm = (
            self.calm_sync_every > 0
            and (self._yf is None or (k % self.calm_sync_every == 0))
        )
        if need_calm:
            fz_use = fz if fz is not None else batch.freeze_at(k)
            if self._is_mech:
                if self._ex._mech_ss is None:
                    P0_m = fz_use.params(torch.zeros(fz_use.n, dtype=torch.long, device=fz_use.device))
                    self._ex._mech_ss = self._ex._build_mech_ss(fz_use, state, P0_m)
                yf_c = self._ex._mech_free_response_ss(fz_use, state, k, P)
            elif self.fast_linear_kernels:
                yf_c = fast_calm_free_response_linear(fz_use, state, k, P, self._ex)
            else:
                yf_c = self._ex._calm_free_response(fz_use, state, k, P)
            self._yf = torch.cat((state.yt[:, None, :], yf_c), dim=1)
            self._prev_u = state.xv.clone()
            self._prev_d = state.d.clone() if state.d is not None else None
            self._last_step_k = int(k)
            return yf_c

        if (
            self._yf is None
            or self._prev_u is None
            or self._yf.shape != (B, P + 1, ncv)
            or k != self._last_step_k + 1
        ):
            self._yf = state.yt[:, None, :].expand(B, P + 1, ncv).clone()
            self._prev_u = state.xv.clone()
            self._prev_d = state.d.clone() if state.d is not None else None
            self._last_step_k = int(k)
            return self._yf[:, 1:]

        tail_sr = self._yf[:, -1:]
        tail_ig = 2.0 * self._yf[:, -1:] - self._yf[:, -2:-1]
        tail = torch.where(integ[:, None, :], tail_ig, tail_sr)
        yf = torch.cat((self._yf[:, 1:], tail), dim=1)
        if self._S_sh is not None:
            yf = yf + torch.einsum("blij,bj->bli", self._S_sh, state.xv - self._prev_u)
        if (
            self._Sdq_sh is not None
            and state.d is not None
            and self._prev_d is not None
            and state.d.shape[-1] == self._Sdq_sh.shape[-1]
        ):
            yf = yf + torch.einsum("blij,bj->bli", self._Sdq_sh, state.d - self._prev_d)

        innov = state.yt - yf[:, 0]
        t_grid = torch.arange(P + 1, dtype=dt, device=dev)[None, :, None]
        sr_corr = (self.obs_gain * innov)[:, None, :]
        ig_corr = (self.integ_l1 * innov)[:, None, :] + (self.integ_l2 * innov)[:, None, :] * t_grid
        yf = yf + torch.where(integ[:, None, :], ig_corr, sr_corr)

        self._yf = yf
        self._prev_u = state.xv.clone()
        self._prev_d = state.d.clone() if state.d is not None else None
        self._last_step_k = int(k)
        return yf[:, 1:]

    def _ensure_linearized_internal(
        self, batch: ProcessBatch, fz: Optional[ProcessBatch], state: SimState, k: int, build_solver: bool
    ) -> Optional[ProcessBatch]:
        seg = batch.seg_at(k)
        seg_changed = self._last_seg is None or not bool((seg == self._last_seg).all())
        # Cooldown prevents B=32..128 independent unit segment ticks from spamming 50-100x relins/episode!
        since_relin = k - self._last_relin_k
        eff_relin = self.relinearize_every if self._is_nonlinear else max(self.relinearize_every, 128)
        seg_trigger = seg_changed and (self._last_seg is None or since_relin >= 24)
        need_relin = self._sr is None or (build_solver and self._solver is None) or seg_trigger or since_relin >= eff_relin
        if not need_relin:
            return fz
        fz_use = fz if fz is not None else batch.freeze_at(k)
        eff_h = effective_horizon(fz_use, self.horizon, seg=0, margin=40, max_horizon=160)
        if self.fast_linear_kernels and not self._is_mech:
            sr = fast_step_responses_linear(fz_use, seg=0, k=0, horizon=eff_h, state=state, apply_public_perm=False)
        else:
            sr = step_responses(fz_use, seg=0, k=0, horizon=eff_h, state=state, apply_public_perm=False)
        self._sr = sr
        self._sr_base_cache = None
        self._last_seg = seg.clone()
        self._last_relin_k = int(k)
        if build_solver:
            dev = batch.device
            solver = DMCSolver(
                sr.S_pub,
                horizon=eff_h,
                move_suppression=self._eff_ms,
                zone_backoff=self.zone_backoff,
                use_steady_layer=True,
                integ=sr.integ,
                zone_weight_ratio=sr.zone_weight_ratio_pub,
            )
            P = solver.P
            integ = sr.integ.to(dev)
            dt_y = state.yt.dtype
            self._solver = solver
            self._S_sh = _shift_step_response(sr.S.to(dev, dt_y), P, integ)
            if sr.Sd.shape[-1] + sr.Sq.shape[-1] > 0:
                Sdq = torch.cat((sr.Sd, sr.Sq), dim=-1).to(dev, dt_y)
                self._Sdq_sh = _shift_step_response(Sdq, P, integ)
            else:
                self._Sdq_sh = None
            if self._is_mech and self._ex is not None:
                P0_m = fz_use.params(torch.zeros(fz_use.n, dtype=torch.long, device=fz_use.device))
                self._ex._mech_ss = self._ex._build_mech_ss(fz_use, state, P0_m)
            if seg_changed:
                self._plan_u = None
                self._yf = None
        return fz_use

    @torch.no_grad()
    def ensure_linearized(self, batch: ProcessBatch, state: SimState, k: int) -> None:
        if self._ex is None:
            self.reset(batch)
        self._ensure_linearized_internal(batch, None, state, k, build_solver=False)

    @torch.no_grad()
    def query(
        self,
        batch: ProcessBatch,
        state: SimState,
        k: int,
        s_sign_pub: torch.Tensor,
        mv_mask_pub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(a_can (B, nmv), a_plan_can (B, nmv, 5))` in policy canonical direct-acting frame."""
        if self._ex is None:
            self.reset(batch)
        dev = batch.device
        fz = self._ensure_linearized_internal(batch, None, state, k, build_solver=True)
        assert self._solver is not None

        y_free_raw = self._update_free_response(batch, fz, state, k)
        need_solve = self._plan_u is None or (k - self._last_plan_k) >= self.replan_every
        if need_solve:
            fz = fz if fz is not None else batch.freeze_at(k)
            c = fz.c
            t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=dev))
            scale = t_task["scale"].clamp_min(1e-12)
            tgt = state.target
            y_free_rel = (y_free_raw - tgt[:, None, :]) / scale[:, None, :]
            z_lo_rel = (t_task["lo"] - tgt) / scale
            z_hi_rel = (t_task["hi"] - tgt) / scale
            slew = c["slew"].clamp_min(1e-12)
            stick_mv, slew_mult = _active_actuator_faults(fz)
            u_lo_rel = (t_task["ulo"] - state.u) / slew
            u_hi_rel = (t_task["uhi"] - state.u) / slew
            mvm_eff = c["mvm"] * (~stick_mv).to(fz.dtype)

            X_slew = self._solver.solve(
                y_free_rel,
                y_target=torch.zeros_like(tgt),
                cv_is_tracked=c["trk"],
                cv_is_zone=c["zon"],
                cv_priority=t_task["cvw"],
                cv_mask=c["rowm"],
                z_lo=z_lo_rel,
                z_hi=z_hi_rel,
                u_lo_rel=u_lo_rel,
                u_hi_rel=u_hi_rel,
                mv_mask=mvm_eff,
                slew_scale=slew_mult,
                full_plan=True,
            )
            u_knots = torch.minimum(
                torch.maximum(state.u[:, None, :] + X_slew * slew[:, None, :], t_task["ulo"][:, None, :]),
                t_task["uhi"][:, None, :],
            )
            mt_key = tuple(self._solver.MT)
            if self._j_idx_cache is not None and self._j_idx_cache[0] == mt_key and self._j_idx_cache[1].device == dev:
                j_idx = self._j_idx_cache[1]
            else:
                mt = torch.tensor(mt_key, device=dev, dtype=torch.long)
                j_idx = (torch.searchsorted(mt, torch.arange(self._h_plan, device=dev), right=True) - 1).clamp_min(0)
                self._j_idx_cache = (mt_key, j_idx)
            self._plan_u = u_knots[:, j_idx, :].transpose(0, 1).contiguous()
            self._last_plan_k = int(k)
        else:
            stick_mv, slew_mult = _active_actuator_faults_at(batch, k)

        assert self._plan_u is not None
        off = min(max(0, k - self._last_plan_k), self._plan_u.shape[0] - 1)
        c = batch.c
        slew_eff = (c["slew"] * slew_mult).clamp_min(1e-12)
        mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype)

        a_plant_0 = ((self._plan_u[off] - state.u) / slew_eff).clamp(-1.0, 1.0) * mvm_eff
        a_pub_0 = permute_action(a_plant_0, batch.mv_perm) if batch.mv_perm is not None else a_plant_0
        s_dev = s_sign_pub.to(device=dev, dtype=torch.float32)
        mm_dev = mv_mask_pub.to(device=dev, dtype=torch.float32)
        a_can_0 = (a_pub_0.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

        plan_list = []
        for df in self.PLAN_OFFSETS:
            idx_f = min(off + df, self._plan_u.shape[0] - 1)
            a_df = ((self._plan_u[idx_f] - state.u) / (float(df) * slew_eff)).clamp(-1.0, 1.0) * mvm_eff
            a_df_pub = permute_action(a_df, batch.mv_perm) if batch.mv_perm is not None else a_df
            plan_list.append((a_df_pub.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0))
        a_plan_can = torch.stack(plan_list, dim=-1)  # (B, nmv, 5)
        return a_can_0, a_plan_can

    @torch.no_grad()
    def extract_step_response_targets(
        self,
        batch: ProcessBatch,
        s_sign_pub: torch.Tensor,
        mv_mask_pub: torch.Tensor,
        k: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Extract exact canonical `(keff_local (B,ncv,nmv), s_prof (B,ncv,nmv,4), is_rhp (B,ncv,nmv))`.

        Caches static permuted `(g_pub_base, s_prof_base, is_rhp_base)` once per relinearization (~50x faster!)
        and applies live causal `~stick_mv`, `s_sign_pub`, and `mv_mask_pub` per step.
        """
        if self._sr is None:
            return None
        sr = self._sr
        dev = sr.S_pub.device
        sr_id = id(sr)

        if self._sr_base_cache is None or self._sr_base_cache[0] != sr_id:
            L = sr.S_pub.shape[1] - 1
            zwr = sr.zone_weight_ratio_pub.float()
            S_bf = (sr.S_pub.float() * zwr[:, None, :, None]).clamp(-150.0, 150.0)
            g_local = (sr.gain_pub.float() * zwr[:, :, None]).clamp(-150.0, 150.0)
            S_end = S_bf[:, -1]
            early_hi = min(max(2, L), 64)
            s_early_min = (S_bf[:, 1:early_hi] * torch.sign(S_end)[:, None, :, :]).amin(dim=1)
            is_rhp = ((S_end.abs() > 0.15) & (s_early_min < -0.10 * S_end.abs())).float()
            lag_idxs = [min(lag, L) for lag in self.PROF_LAGS]
            s_prof = torch.stack([S_bf[:, li] for li in lag_idxs], dim=-1)  # (B, ncv, nmv, 4)

            if batch.row_perm is not None:
                rp = batch.row_perm.to(device=dev, dtype=torch.long)
                if rp.ndim == 1:
                    g_local = g_local.index_select(1, rp)
                    s_prof = s_prof.index_select(1, rp)
                    is_rhp = is_rhp.index_select(1, rp)
                else:
                    g_local = torch.gather(g_local, 1, rp[:, :, None].expand(-1, -1, g_local.shape[2]))
                    s_prof = torch.gather(s_prof, 1, rp[:, :, None, None].expand(-1, -1, s_prof.shape[2], 4))
                    is_rhp = torch.gather(is_rhp, 1, rp[:, :, None].expand(-1, -1, is_rhp.shape[2]))
            if batch.mv_perm is not None:
                mp = batch.mv_perm.to(device=dev, dtype=torch.long)
                if mp.ndim == 1:
                    g_local = g_local.index_select(2, mp)
                    s_prof = s_prof.index_select(2, mp)
                    is_rhp = is_rhp.index_select(2, mp)
                else:
                    g_local = torch.gather(g_local, 2, mp[:, None, :].expand(-1, g_local.shape[1], -1))
                    s_prof = torch.gather(s_prof, 2, mp[:, None, :, None].expand(-1, s_prof.shape[1], -1, 4))
                    is_rhp = torch.gather(is_rhp, 2, mp[:, None, :].expand(-1, is_rhp.shape[1], -1))
            self._sr_base_cache = (sr_id, g_local, s_prof, is_rhp)

        _, g_pub_base, s_prof_base, is_rhp_base = self._sr_base_cache
        stick_mv, _ = _active_actuator_faults_at(batch, k)
        mv_alive = (~stick_mv).to(device=dev, dtype=torch.float32)
        if batch.mv_perm is not None:
            mv_alive = permute_action(mv_alive, batch.mv_perm)
        s_dev = s_sign_pub.to(device=dev, dtype=torch.float32)
        mm_dev = mv_mask_pub.to(device=dev, dtype=torch.float32)
        mv_mult = mv_alive * mm_dev
        g_can = (g_pub_base * (s_dev * mv_mult)[:, None, :]).nan_to_num(0.0, 0.0, 0.0).clamp(-150.0, 150.0)
        s_prof_can = symlog((s_prof_base * (s_dev * mv_mult)[:, None, :, None]).nan_to_num(0.0, 0.0, 0.0))
        is_rhp_can = (is_rhp_base * mv_mult[:, None, :]).nan_to_num(0.0, 0.0, 0.0)
        return g_can, s_prof_can, is_rhp_can


@torch.no_grad()
def extract_fault_targets_m2(
    batch: ProcessBatch,
    st: SimState,
    k: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-side ONLY ground-truth `(is_frozen_cv (B, ncv), is_stuck_mv (B, nmv))` in public order."""
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev_b = batch.device
    frozen = (st.bad > 0) | st.dropped
    slew = batch.c["slew"].float().clamp_min(1e-6)
    stuck = ((st.u - st.xv).abs().float() > 0.5 * slew)

    fault = batch.faults
    if fault is not None and fault.n_slots > 0:
        on = fault.active & (k >= fault.k0) & (k < fault.k0 + fault.dur)
        ks = fault.kind
        f_cv = ((on & ((ks == FAULT_FREEZE) | (ks == FAULT_BAD) | (ks == FAULT_DROPOUT)))[:, :, None] & fault.row_mask).any(dim=1)
        f_mv = ((on & ((ks == FAULT_STICK) | (ks == FAULT_SLEW_DEGRADE)))[:, :, None] & fault.mv_mask).any(dim=1)
        frozen = frozen | f_cv
        stuck = stuck | f_mv

    fr_f = frozen.float()
    st_f = stuck.float()
    if batch.row_perm is not None:
        rp = batch.row_perm.to(device=dev_b, dtype=torch.long)
        fr_f = fr_f.index_select(1, rp) if rp.ndim == 1 else torch.gather(fr_f, 1, rp)
    if batch.mv_perm is not None:
        mp = batch.mv_perm.to(device=dev_b, dtype=torch.long)
        st_f = st_f.index_select(1, mp) if mp.ndim == 1 else torch.gather(st_f, 1, mp)
    return fr_f.to(device=device), st_f.to(device=device)


# ==============================================================================
# 3. 10-Case Classical Integrating / Dead-Time / Non-Minimum-Phase Stress Suite
# ==============================================================================
CLASSICAL_PATHOLOGY_CASES: tuple[str, ...] = (
    "integ_pure",
    "integ_lag10",
    "integ_dead20",
    "fopdt_d20_t10",
    "fopdt_d40_t10",
    "fopdt_d80_t10",
    "rhp_z10_t10",
    "rhp_z25_t10",
    "rhp_z25_d16",
    "boiler_shrink_swell",
)


CLASSICAL_SUITE_VERSION_EQUILIBRIUM = "v2_equilibrium"
CLASSICAL_SUITE_VERSION_LEGACY = "v1_legacy_offset"
CLASSICAL_DEVIATION_STATE_KINDS: frozenset[str] = frozenset(
    {
        "integ_lag10",
        "rhp_z10_t10",
        "rhp_z25_t10",
        "rhp_z25_d16",
        "boiler_shrink_swell",
    }
)


def _normalize_classical_init_mode(init_mode: str) -> str:
    mode = str(init_mode).strip().lower()
    if mode in ("equilibrium", "v2_equilibrium"):
        return CLASSICAL_SUITE_VERSION_EQUILIBRIUM
    if mode in ("legacy", "legacy_v1", "v1_legacy_offset"):
        return CLASSICAL_SUITE_VERSION_LEGACY
    raise ValueError(
        f"Unknown classical init_mode {init_mode!r}; expected 'equilibrium'/'v2_equilibrium' or 'legacy_v1'/'v1_legacy_offset'"
    )


def _classical_initial_filter_state(kind: str, init_mode: str = CLASSICAL_SUITE_VERSION_EQUILIBRIUM) -> tuple[float, float]:
    """Return canonical `(x1, x2)` initial filter states shared by single-case and batched rollouts (#209).

    Under `v2_equilibrium`:
      - FOPDT models filter absolute delayed input `u_del` (`0.5` at steady state) -> `(0.5, 0.5)`.
      - Deviation-state models (`integ_lag10`, `rhp_*`, `boiler_shrink_swell`, plus pure integrators)
        filter `u_del - 0.5 + d_load` (`0.0` at steady state) -> `(0.0, 0.0)` so `Hold()` stays at
        exact `y == 0.5` until the first exogenous setpoint or load change.
    Under opt-in `v1_legacy_offset`, reproduces historical `(0.5, 0.5)` initialization for side-by-side audit.
    """
    ver = _normalize_classical_init_mode(init_mode)
    if ver == CLASSICAL_SUITE_VERSION_LEGACY:
        return (0.5, 0.5)
    if kind.startswith("fopdt_"):
        return (0.5, 0.5)
    return (0.0, 0.0)


def _summarize_classical_errors(ea: np.ndarray) -> dict[str, float]:
    n = int(ea.shape[0])
    init_sl = ea[: min(20, n)]
    trk_sl = ea[20 : min(180, n)]
    load_sl = ea[180:n]
    return {
        "mae": float(ea.mean()) if n > 0 else float("nan"),
        "tail": float(ea[-80:].mean()) if n > 0 else float("nan"),
        "max_err": float(ea.max()) if n > 0 else float("nan"),
        "init_recovery_mae": float(init_sl.mean()) if init_sl.size > 0 else float("nan"),
        "tracking_mae": float(trk_sl.mean()) if trk_sl.size > 0 else float("nan"),
        "load_mae": float(load_sl.mean()) if load_sl.size > 0 else float("nan"),
    }


def _classical_obs(y: float, py: float, tgt: float, ptgt: float, u: float, pu: float, slew: float, band: float, dev: torch.device) -> dict[str, torch.Tensor]:
    z1 = torch.zeros(1, device=dev, dtype=torch.float32)
    o1 = torch.ones(1, device=dev, dtype=torch.float32)
    return {
        "cv_value": torch.tensor([(y - tgt) / band], device=dev, dtype=torch.float32),
        "cv_prev": torch.tensor([(py - tgt) / band], device=dev, dtype=torch.float32),
        "cv_target": z1,
        "cv_prev_target": torch.tensor([(ptgt - tgt) / band], device=dev, dtype=torch.float32),
        "cv_lo": torch.tensor([-10.0], device=dev, dtype=torch.float32),
        "cv_hi": torch.tensor([10.0], device=dev, dtype=torch.float32),
        "cv_band": o1,
        "cv_tol": o1,
        "cv_mask": o1,
        "cv_is_tracked": o1,
        "cv_is_zone": z1,
        "cv_is_dv": z1,
        "cv_known": o1,
        "cv_age": z1,
        "cv_priority": o1,
        "mv_pos": torch.tensor([2.0 * u - 1.0], device=dev, dtype=torch.float32),
        "mv_prev_pos": torch.tensor([2.0 * pu - 1.0], device=dev, dtype=torch.float32),
        "mv_lo": torch.tensor([-1.0], device=dev, dtype=torch.float32),
        "mv_hi": torch.tensor([1.0], device=dev, dtype=torch.float32),
        "mv_slew": torch.tensor([2.0 * slew], device=dev, dtype=torch.float32),
        "mv_mask": o1,
        "pairing": torch.ones(1, 1, device=dev, dtype=torch.float32),
        "gain_sign": o1,
        "dt": torch.tensor(1.0, device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def _run_classical_case(
    ctl: Any,
    kind: str,
    *,
    steps: int = 400,
    slew: float = 0.05,
    band: float = 0.05,
    dev: torch.device,
    init_mode: str = CLASSICAL_SUITE_VERSION_EQUILIBRIUM,
) -> dict[str, float]:
    ctl.reset(PublicSpec(ncv=1, nmv=1, dt=1.0))
    u = pu = 0.5
    buf = [0.5] * 140
    x1, x2 = _classical_initial_filter_state(kind, init_mode=init_mode)
    v_int = y = py = tgt = ptgt = 0.5
    errs: list[float] = []
    ys: list[float] = []
    for k in range(steps):
        ptgt = tgt
        tgt = 0.5 if k < 20 else 0.70
        d_load = 0.0 if k < 180 else -0.10
        obs = _classical_obs(y, py, tgt, ptgt, u, pu, slew, band, dev)
        a = float(ctl.act(obs).reshape(-1)[0].item())
        pu = u
        u = max(0.0, min(1.0, u + max(-1.0, min(1.0, a)) * slew))
        buf.insert(0, u)
        buf.pop()
        py = y

        if kind == "integ_pure":
            v_int = v_int + 0.20 * (u - 0.5 + d_load)
            y = v_int
        elif kind == "integ_lag10":
            al = math.exp(-1.0 / 10.0)
            x1 = al * x1 + (1.0 - al) * (u - 0.5 + d_load)
            v_int = v_int + 0.20 * x1
            y = v_int
        elif kind == "integ_dead20":
            v_int = v_int + 0.15 * (buf[20] - 0.5 + d_load)
            y = v_int
        elif kind == "fopdt_d20_t10":
            al = math.exp(-1.0 / 10.0)
            x1 = al * x1 + (1.0 - al) * (0.5 + (buf[20] - 0.5 + d_load))
            y = x1
        elif kind == "fopdt_d40_t10":
            al = math.exp(-1.0 / 10.0)
            x1 = al * x1 + (1.0 - al) * (0.5 + (buf[40] - 0.5 + d_load))
            y = x1
        elif kind == "fopdt_d80_t10":
            al = math.exp(-1.0 / 10.0)
            x1 = al * x1 + (1.0 - al) * (0.5 + (buf[80] - 0.5 + d_load))
            y = x1
        elif kind == "rhp_z10_t10":
            a1, a2 = math.exp(-1.0 / 10.0), math.exp(-1.0 / 5.0)
            inp = buf[0] - 0.5 + d_load
            x1 = a1 * x1 + (1.0 - a1) * inp
            x2 = a2 * x2 + (1.0 - a2) * inp
            y = 0.5 + 4.0 * x1 - 3.0 * x2
        elif kind == "rhp_z25_t10":
            a1, a2 = math.exp(-1.0 / 10.0), math.exp(-1.0 / 5.0)
            inp = buf[0] - 0.5 + d_load
            x1 = a1 * x1 + (1.0 - a1) * inp
            x2 = a2 * x2 + (1.0 - a2) * inp
            y = 0.5 + 7.0 * x1 - 6.0 * x2
        elif kind == "rhp_z25_d16":
            a1, a2 = math.exp(-1.0 / 10.0), math.exp(-1.0 / 5.0)
            inp = buf[16] - 0.5 + d_load
            x1 = a1 * x1 + (1.0 - a1) * inp
            x2 = a2 * x2 + (1.0 - a2) * inp
            y = 0.5 + 7.0 * x1 - 6.0 * x2
        elif kind == "boiler_shrink_swell":
            a1, a2 = math.exp(-1.0 / 4.0), math.exp(-1.0 / 16.0)
            inp = buf[8] - 0.5 + d_load
            x1 = a1 * x1 + (1.0 - a1) * inp
            x2 = a2 * x2 + (1.0 - a2) * inp
            v_int = v_int + 0.12 * inp
            y = v_int - 1.5 * (x1 - x2)
        else:
            raise ValueError(kind)

        errs.append(abs(y - tgt) / band)
        ys.append(y)

    ea = np.asarray(errs, dtype=np.float64)
    return _summarize_classical_errors(ea)


@torch.no_grad()
def _run_classical_batched(
    ctl: Any,
    *,
    steps: int = 400,
    slew: float = 0.05,
    band: float = 0.05,
    dev: torch.device,
    init_mode: str = CLASSICAL_SUITE_VERSION_EQUILIBRIUM,
) -> dict[str, dict[str, float]]:
    """Run all 10 classical integrating/dead-time/RHP cases in ONE batched (B=10, 1x1) rollout (10x faster!)."""
    cases = CLASSICAL_PATHOLOGY_CASES
    B = len(cases)
    ctl.reset(PublicSpec(ncv=1, nmv=1, dt=1.0))

    u = [0.5] * B
    pu = [0.5] * B
    bufs = [[0.5] * 140 for _ in range(B)]
    init_states = [_classical_initial_filter_state(kind, init_mode=init_mode) for kind in cases]
    x1 = [st[0] for st in init_states]
    x2 = [st[1] for st in init_states]
    v_int = [0.5] * B
    y = [0.5] * B
    py = [0.5] * B
    tgt = 0.5
    ptgt = 0.5
    errs = np.zeros((B, steps), dtype=np.float64)

    z_b = torch.zeros(B, 1, device=dev, dtype=torch.float32)
    o_b = torch.ones(B, 1, device=dev, dtype=torch.float32)
    lo_b = torch.full((B, 1), -10.0, device=dev, dtype=torch.float32)
    hi_b = torch.full((B, 1), 10.0, device=dev, dtype=torch.float32)
    ulo_b = torch.full((B, 1), -1.0, device=dev, dtype=torch.float32)
    uhi_b = torch.full((B, 1), 1.0, device=dev, dtype=torch.float32)
    slew_b = torch.full((B, 1), 2.0 * slew, device=dev, dtype=torch.float32)
    pair_b = torch.ones(B, 1, 1, device=dev, dtype=torch.float32)
    dt_b = torch.ones(B, device=dev, dtype=torch.float32)

    al10 = math.exp(-1.0 / 10.0)
    al5 = math.exp(-1.0 / 5.0)
    al4 = math.exp(-1.0 / 4.0)
    al16 = math.exp(-1.0 / 16.0)

    for k in range(steps):
        ptgt = tgt
        tgt = 0.5 if k < 20 else 0.70
        d_load = 0.0 if k < 180 else -0.10
        obs = {
            "cv_value": torch.tensor([[(y[i] - tgt) / band] for i in range(B)], device=dev, dtype=torch.float32),
            "cv_prev": torch.tensor([[(py[i] - tgt) / band] for i in range(B)], device=dev, dtype=torch.float32),
            "cv_target": z_b,
            "cv_prev_target": torch.full((B, 1), (ptgt - tgt) / band, device=dev, dtype=torch.float32),
            "cv_lo": lo_b,
            "cv_hi": hi_b,
            "cv_band": o_b,
            "cv_tol": o_b,
            "cv_mask": o_b,
            "cv_is_tracked": o_b,
            "cv_is_zone": z_b,
            "cv_is_dv": z_b,
            "cv_known": o_b,
            "cv_age": z_b,
            "cv_priority": o_b,
            "mv_pos": torch.tensor([[2.0 * u[i] - 1.0] for i in range(B)], device=dev, dtype=torch.float32),
            "mv_prev_pos": torch.tensor([[2.0 * pu[i] - 1.0] for i in range(B)], device=dev, dtype=torch.float32),
            "mv_lo": ulo_b,
            "mv_hi": uhi_b,
            "mv_slew": slew_b,
            "mv_mask": o_b,
            "pairing": pair_b,
            "gain_sign": o_b,
            "dt": dt_b,
        }
        acts = ctl.act(obs).reshape(B).detach().cpu().tolist()
        for i, kind in enumerate(cases):
            ai = max(-1.0, min(1.0, float(acts[i])))
            pu[i] = u[i]
            u[i] = max(0.0, min(1.0, u[i] + ai * slew))
            b_i = bufs[i]
            b_i.insert(0, u[i])
            b_i.pop()
            py[i] = y[i]

            if kind == "integ_pure":
                v_int[i] = v_int[i] + 0.20 * (u[i] - 0.5 + d_load)
                y[i] = v_int[i]
            elif kind == "integ_lag10":
                x1[i] = al10 * x1[i] + (1.0 - al10) * (u[i] - 0.5 + d_load)
                v_int[i] = v_int[i] + 0.20 * x1[i]
                y[i] = v_int[i]
            elif kind == "integ_dead20":
                v_int[i] = v_int[i] + 0.15 * (b_i[20] - 0.5 + d_load)
                y[i] = v_int[i]
            elif kind == "fopdt_d20_t10":
                x1[i] = al10 * x1[i] + (1.0 - al10) * (0.5 + (b_i[20] - 0.5 + d_load))
                y[i] = x1[i]
            elif kind == "fopdt_d40_t10":
                x1[i] = al10 * x1[i] + (1.0 - al10) * (0.5 + (b_i[40] - 0.5 + d_load))
                y[i] = x1[i]
            elif kind == "fopdt_d80_t10":
                x1[i] = al10 * x1[i] + (1.0 - al10) * (0.5 + (b_i[80] - 0.5 + d_load))
                y[i] = x1[i]
            elif kind == "rhp_z10_t10":
                inp = b_i[0] - 0.5 + d_load
                x1[i] = al10 * x1[i] + (1.0 - al10) * inp
                x2[i] = al5 * x2[i] + (1.0 - al5) * inp
                y[i] = 0.5 + 4.0 * x1[i] - 3.0 * x2[i]
            elif kind == "rhp_z25_t10":
                inp = b_i[0] - 0.5 + d_load
                x1[i] = al10 * x1[i] + (1.0 - al10) * inp
                x2[i] = al5 * x2[i] + (1.0 - al5) * inp
                y[i] = 0.5 + 7.0 * x1[i] - 6.0 * x2[i]
            elif kind == "rhp_z25_d16":
                inp = b_i[16] - 0.5 + d_load
                x1[i] = al10 * x1[i] + (1.0 - al10) * inp
                x2[i] = al5 * x2[i] + (1.0 - al5) * inp
                y[i] = 0.5 + 7.0 * x1[i] - 6.0 * x2[i]
            elif kind == "boiler_shrink_swell":
                inp = b_i[8] - 0.5 + d_load
                x1[i] = al4 * x1[i] + (1.0 - al4) * inp
                x2[i] = al16 * x2[i] + (1.0 - al16) * inp
                v_int[i] = v_int[i] + 0.12 * inp
                y[i] = v_int[i] - 1.5 * (x1[i] - x2[i])
            else:
                raise ValueError(kind)
            errs[i, k] = abs(y[i] - tgt) / band

    return {kind: _summarize_classical_errors(errs[i]) for i, kind in enumerate(cases)}


@torch.no_grad()
def evaluate_classical_pathologies_m2(
    ctl: Any,
    device: torch.device,
    *,
    init_mode: str = CLASSICAL_SUITE_VERSION_EQUILIBRIUM,
    return_details: bool = False,
) -> dict[str, Any]:
    """Evaluate controller on all 10 classical integrating / dead-time / RHP benchmarks (% recovery vs Hold).

    Defaults to `init_mode='v2_equilibrium'` (true steady-state equilibrium across all 10 plants, #209).
    Pass `init_mode='v1_legacy_offset'` to replay the historical non-equilibrium initial state for
    side-by-side comparison, and `return_details=True` to include `suite_version` plus per-case phase
    breakdowns (`init_recovery_mae`, `tracking_mae`, `load_mae`).
    """
    ver = _normalize_classical_init_mode(init_mode)
    hold = Hold()
    rh_all = _run_classical_batched(hold, dev=device, init_mode=ver)
    rp_all = _run_classical_batched(ctl, dev=device, init_mode=ver)
    recs: dict[str, Any] = {}
    details: dict[str, dict[str, float]] = {}
    for c in CLASSICAL_PATHOLOGY_CASES:
        rh = rh_all[c]
        rp = rp_all[c]
        rec = max(-100.0, min(100.0, 100.0 * (rh["mae"] - rp["mae"]) / max(rh["mae"], 0.1)))
        recs[c] = round(float(rec), 1)
        details[c] = {
            "score": round(float(rec), 1),
            "mae": rp["mae"],
            "hold_mae": rh["mae"],
            "init_recovery_mae": rp["init_recovery_mae"],
            "hold_init_recovery_mae": rh["init_recovery_mae"],
            "tracking_mae": rp["tracking_mae"],
            "hold_tracking_mae": rh["tracking_mae"],
            "load_mae": rp["load_mae"],
            "hold_load_mae": rh["load_mae"],
            "tail": rp["tail"],
            "max_err": rp["max_err"],
        }
    recs["mean"] = round(float(np.mean([recs[c] for c in CLASSICAL_PATHOLOGY_CASES])), 1)
    if return_details:
        return {
            "suite_version": ver,
            "scores": recs,
            "per_case": details,
        }
    return recs


def _prefetch_m2_build_task(cfg: dict[str, Any], ticket: int) -> ReadyBatch:
    return OmniPathologyEnvFactory._build_from_cfg(cfg, ticket)


class AsyncPathologyPrefetcher(AsyncBatchPrefetcher):
    """Multi-process CPU prefetcher dispatching `OmniPathologyEnvFactory._build_from_cfg`."""

    def _refill(self) -> None:
        if self._pool is None:
            return
        cfg = self.factory._export_cfg()
        while len(self._futs) < self.maxsize:
            ticket = self.factory._next_ticket()
            self._futs.append(self._pool.submit(_prefetch_m2_build_task, cfg, ticket))


__all__ = [
    "AdaptiveCausalOracleM2",
    "AsyncPathologyPrefetcher",
    "CLASSICAL_DEVIATION_STATE_KINDS",
    "CLASSICAL_PATHOLOGY_CASES",
    "CLASSICAL_SUITE_VERSION_EQUILIBRIUM",
    "CLASSICAL_SUITE_VERSION_LEGACY",
    "OMNI_M2_MIXTURE",
    "OmniPathologyEnvFactory",
    "UNIVERSAL_M2_MIXTURE",
    "evaluate_classical_pathologies_m2",
    "extract_fault_targets_m2",
    "fast_calm_free_response_linear",
    "fast_step_responses_linear",
    "lookup_batch_by_size",
    "parse_size_weights_m2",
]
