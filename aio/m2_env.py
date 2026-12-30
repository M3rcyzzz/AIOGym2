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

import dataclasses
import math
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

import hflash
from aio.dense_apc import symlog
from aio.dense_v3_train import _shift_step_response
from aio.wired_linear import (
    _wired_port_masks_plant,
    calm_free_response_wired_linear,
    compute_wired_port_trust_mask,
    linearize_wired_closed_loop_volterra,
)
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
    _rfft_1pole,
    _select_move_times,
    effective_horizon,
    step_responses,
)
from hflash.control.oracle import (
    ExactLinearNow,
    _active_actuator_faults,
    _calm_free_response_exact_steps,
)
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
from hflash.core.limits import command_bounds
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
from hflash.protocol.obs import PublicSpec, permute_action, unpermute_action
from hflash.wiring import ROLE_OUTER_PI_SP, ZERO_DELTA_HOLD_LAST_SENT, compute_write_point_geometry, init_wiring_state

# Globally balanced Universal Pretrained APC mixture covering all 14 H-Flash physics families:
# everyday industrial MIMO/SISO operation (~52%) + high-realism industrial pathologies (~48%,
# including genuine open-loop unstable modes and hard-constraint vs tracking cascade conflicts #275)
# so no single niche dominates or degrades universal plug-and-play control.
UNIVERSAL_M2_MIXTURE: dict[str, float] = {
    "standard_v2": 0.22,
    "grade_transition": 0.10,
    "step_load_shock": 0.09,
    "boundary_park": 0.07,
    "multi_fault_stress": 0.07,
    "strong_nonlinear": 0.06,
    "long_delay_rhp": 0.06,
    "turndown": 0.04,
    "periodic_disturbance": 0.02,
    "ill_conditioned_rga": 0.04,
    "split_range_cascade": 0.04,
    "async_lab_fouling": 0.03,
    "safety_trip_unstable": 0.08,
    "constraint_conflict_cascade": 0.08,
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


def _resolve_mech_batch_size(
    dims: tuple[int, int],
    base_mb: int,
    mech_batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
) -> int:
    """Resolve mechanistic hardware batch size for `dims`, honoring explicit per-size overrides (#279)."""
    if mech_batch_by_size:
        if dims in mech_batch_by_size:
            return max(1, int(mech_batch_by_size[dims]))
        for (c_k, m_k), b_v in mech_batch_by_size.items():
            if int(c_k) == int(dims[0]) and int(m_k) == int(dims[1]):
                return max(1, int(b_v))
    if dims[0] >= 48:
        return max(1, int(base_mb) // 4)
    if dims[0] >= 24:
        return max(1, int(base_mb) // 2)
    return max(1, int(base_mb))


def _resolve_synth_batch_size(
    dims: tuple[int, int],
    batch_by_size: Mapping[tuple[int, int], int],
) -> int:
    """Resolve synthetic hardware batch size identically to `OmniPathologyEnvFactory._build_from_cfg` (#317)."""
    return lookup_batch_by_size(dims, batch_by_size, default=16)


def compute_sampling_exposure_table(
    *,
    size_weights: Sequence[tuple[int, int, float]],
    batch_by_size: Mapping[tuple[int, int], int],
    mech_prob: float,
    mech_batch: int,
    mech_size_weights: Sequence[tuple[int, int, float]],
    mech_batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
) -> dict[str, Any]:
    """Compute analytical instance-level exposure shares decoupled from hardware batch sizes (#279)."""
    mp = float(max(0.0, min(1.0, mech_prob)))
    sp = 1.0 - mp
    st = sum(float(p) for _, _, p in size_weights) or 1.0
    mt = sum(float(p) for _, _, p in mech_size_weights) or 1.0

    synth_rows: dict[str, dict[str, float]] = {}
    eb_synth = 0.0
    for c_s, m_s, p in size_weights:
        dims = (int(c_s), int(m_s))
        pw = float(p) / st
        b = float(_resolve_synth_batch_size(dims, batch_by_size))
        eb_synth += pw * b
        synth_rows[f"{dims[0]}x{dims[1]}"] = {"batch_prob": sp * pw, "B": b, "exp_units": sp * pw * b}

    mech_rows: dict[str, dict[str, float]] = {}
    eb_mech = 0.0
    for c_s, m_s, p in mech_size_weights:
        dims = (int(c_s), int(m_s))
        pw = float(p) / mt
        b = float(_resolve_mech_batch_size(dims, mech_batch, mech_batch_by_size))
        eb_mech += pw * b
        mech_rows[f"{dims[0]}x{dims[1]}"] = {"batch_prob": mp * pw, "B": b, "exp_units": mp * pw * b}

    eb_total = sp * eb_synth + mp * eb_mech
    den = max(1e-12, eb_total)
    for row in synth_rows.values():
        row["instance_share"] = row["exp_units"] / den
    for row in mech_rows.values():
        row["instance_share"] = row["exp_units"] / den

    return {
        "E_B_synth": eb_synth,
        "E_B_mech": eb_mech,
        "E_B_total": eb_total,
        "mech_batch_prob": mp,
        "mech_instance_share": (mp * eb_mech) / den,
        "synth_instance_share": (sp * eb_synth) / den,
        "synth": synth_rows,
        "mech": mech_rows,
    }


def exposure_matched_sampling_plan(
    *,
    target_mech_share: float,
    size_weights: Sequence[tuple[int, int, float]],
    batch_by_size: Mapping[tuple[int, int], int],
    mech_size_shares: Sequence[tuple[int, int, float]],
    mech_batch: int,
    mech_batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
) -> tuple[float, tuple[tuple[int, int, float], ...], dict[str, Any]]:
    """Solve exact `(mech_prob, mech_size_weights)` so instance-level exposure matches `target_mech_share`
    and `mech_size_shares` independently of hardware batch sizes (#279)."""
    tgt = float(target_mech_share)
    if not (0.0 <= tgt < 1.0):
        raise ValueError(f"target_mech_share must lie in [0, 1), got {target_mech_share}")
    st = sum(float(p) for _, _, p in size_weights) or 1.0
    eb_synth = sum((float(p) / st) * float(_resolve_synth_batch_size((int(c), int(m)), batch_by_size)) for c, m, p in size_weights)

    # Inside mechanistic pool: batch prob w_i proportional to target_share_i / B_i!
    mt = sum(float(p) for _, _, p in mech_size_shares) or 1.0
    raw_mw = []
    for c_s, m_s, p in mech_size_shares:
        dims = (int(c_s), int(m_s))
        b = float(_resolve_mech_batch_size(dims, mech_batch, mech_batch_by_size))
        raw_mw.append((dims[0], dims[1], (float(p) / mt) / b))
    norm_mw = sum(w for _, _, w in raw_mw) or 1.0
    eff_mech_sw = tuple((c, m, w / norm_mw) for c, m, w in raw_mw)
    eb_mech = sum(w * float(_resolve_mech_batch_size((c, m), mech_batch, mech_batch_by_size)) for c, m, w in eff_mech_sw)

    # Solve mp * eb_mech / ((1 - mp) * eb_synth + mp * eb_mech) = tgt
    # => mp = (tgt * eb_synth) / ((1 - tgt) * eb_mech + tgt * eb_synth)
    eff_mp = (tgt * eb_synth) / max(1e-12, (1.0 - tgt) * eb_mech + tgt * eb_synth)
    table = compute_sampling_exposure_table(
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=eff_mp,
        mech_batch=mech_batch,
        mech_size_weights=eff_mech_sw,
        mech_batch_by_size=mech_batch_by_size,
    )
    return float(eff_mp), eff_mech_sw, table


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
        mech_batch_by_size: Optional[Mapping[tuple[int, int], int]] = None,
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
        start_ticket: Optional[int] = None,
        precompute_hold_steps: int = 0,
    ) -> None:
        self.size_weights = tuple(size_weights)
        self.batch_by_size = dict(
            {(4, 2): 48, (12, 5): 48, (24, 10): 24, (48, 20): 12} if batch_by_size is None else batch_by_size
        )
        self.mixture = dict(UNIVERSAL_M2_MIXTURE if mixture is None else mixture)
        self.mech_prob = float(max(0.0, min(1.0, mech_prob)))
        self.mech_batch = max(1, int(mech_batch))
        self.mech_batch_by_size: Optional[dict[tuple[int, int], int]] = (
            {(int(c), int(m)): max(1, int(b)) for (c, m), b in mech_batch_by_size.items()}
            if mech_batch_by_size
            else None
        )
        self.mech_size_weights = tuple(mech_size_weights)
        self.mech_fams_per_batch = max(1, min(len(ALLOWED_MECH_TRAIN), int(mech_fams_per_batch)))
        self.mech_drift_prob = float(max(0.0, min(1.0, mech_drift_prob)))
        self.unpaired_prob = float(max(0.0, min(1.0, unpaired_prob)))
        self.faults_prob = float(max(0.0, min(1.0, faults_prob)))
        self.stock_p = float(max(0.0, min(1.0, stock_p)))
        self.iz_p = float(max(0.0, min(1.0, iz_p)))
        self.base_seed = int(base_seed)
        self.precompute_hold_steps = max(0, int(precompute_hold_steps))
        self._counter = int(base_seed) if start_ticket is None else int(start_ticket)
        import threading

        self._lock = threading.Lock()
        assert_zero_leakage(check_imports=True)

    def _next_ticket(self) -> int:
        with self._lock:
            self._counter += 1
            return self._counter

    def _export_cfg(self) -> dict[str, Any]:
        out = dict(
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
        if self.mech_batch_by_size:
            out["mech_batch_by_size"] = dict(self.mech_batch_by_size)
        if self.precompute_hold_steps > 0:
            out["precompute_hold_steps"] = int(self.precompute_hold_steps)
        return out

    def exposure_table(self) -> dict[str, Any]:
        """Return analytical instance-level sampling exposure breakdown for this factory (#279)."""
        return compute_sampling_exposure_table(
            size_weights=self.size_weights,
            batch_by_size=self.batch_by_size,
            mech_prob=self.mech_prob,
            mech_batch=self.mech_batch,
            mech_size_weights=self.mech_size_weights,
            mech_batch_by_size=self.mech_batch_by_size,
        )

    def cfg_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of this factory's sampling configuration (#280)."""
        import hashlib, json

        cfg = self._export_cfg()
        canon = {
            "size_weights": [[int(c), int(m), round(float(p), 12)] for c, m, p in cfg["size_weights"]],
            "batch_by_size": {f"{int(c)}x{int(m)}": int(b) for (c, m), b in sorted(cfg["batch_by_size"].items())},
            "mixture": {str(k): round(float(v), 12) for k, v in sorted(cfg["mixture"].items())},
            "mech_prob": round(float(cfg["mech_prob"]), 12),
            "mech_batch": int(cfg["mech_batch"]),
            "mech_size_weights": [[int(c), int(m), round(float(p), 12)] for c, m, p in cfg["mech_size_weights"]],
            "mech_fams_per_batch": int(cfg["mech_fams_per_batch"]),
            "mech_drift_prob": round(float(cfg["mech_drift_prob"]), 12),
            "unpaired_prob": round(float(cfg["unpaired_prob"]), 12),
            "faults_prob": round(float(cfg["faults_prob"]), 12),
            "stock_p": round(float(cfg["stock_p"]), 12),
            "iz_p": round(float(cfg["iz_p"]), 12),
        }
        if cfg.get("mech_batch_by_size"):
            canon["mech_batch_by_size"] = {
                f"{int(c)}x{int(m)}": int(b) for (c, m), b in sorted(cfg["mech_batch_by_size"].items())
            }
        return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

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
            n = _resolve_mech_batch_size(dims, base_mb, cfg.get("mech_batch_by_size"))
            # Scale-stratified sampling across ALL MIT train plants (including 12-MV & 16-MV coupled plantwide
            # complexes) so 24x10 / 48x20 mechanistic batches prioritize high-MV coupled topologies instead of
            # being drowned out by 2-5 MV plants (#240).
            eligible_mech = tuple(
                nm for nm in ALLOWED_MECH_TRAIN if (nm not in HF_PLANT_REGISTRY or HF_PLANT_REGISTRY[nm].nmv <= dims[1])
            ) or ALLOWED_MECH_DEV
            k_fams = min(int(cfg["mech_fams_per_batch"]), len(eligible_mech))
            if dims[1] >= 8 and len(eligible_mech) > k_fams:
                pw = 2.5 if dims[1] >= 15 else 2.0
                w_elig = torch.tensor(
                    [float(max(1, HF_PLANT_REGISTRY[nm].nmv if nm in HF_PLANT_REGISTRY else 2)) ** pw for nm in eligible_mech],
                    dtype=torch.float64,
                )
                perm = torch.multinomial(w_elig, k_fams, replacement=False, generator=g).tolist()
            else:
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
        hold_steps_loss: Optional[torch.Tensor] = None
        pre_h = int(cfg.get("precompute_hold_steps", 0))
        if pre_h > 0 and (not is_mech):
            # Offload deterministic Hold rollout baseline onto idle CPU prefetch workers (100% bit-exact!).
            st_h = hflash.reset(batch)
            zero_a = torch.zeros(batch.n, batch.nmv, dtype=batch.dtype, device=batch.device)
            hl = torch.empty((batch.n, pre_h), dtype=torch.float32, device=batch.device)
            d_h = (st_h.fail | st_h.tripped).clone()
            for t_h in range(pre_h):
                st_h, out_h = hflash.step(batch, st_h, zero_a, t_h, guard_mode="fixed", unpermute=False)
                d_h = d_h | out_h.fail | out_h.trip
                ls_h = out_h.loss.float().nan_to_num(500.0, 500.0, 500.0)
                hl[:, t_h] = torch.where(d_h, torch.full_like(ls_h, 500.0), ls_h)
            hold_steps_loss = hl.cpu()
        return ReadyBatch(
            batch=batch,
            teacher=None,
            dims=(batch.ncv, batch.nmv),
            is_mech=is_mech,
            seed=seed,
            stay_windows=1,
            unpaired=unpaired,
            hold_loss=None,
            hold_steps_loss=hold_steps_loss,
            teacher_loss=None,
            teacher_ok=None,
            tau_floor=None,
            ticket=int(ticket),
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
def _zero_sync_calm_input_sequences(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Zero-`.item()` / zero-`.nonzero()` exact mirror of `hflash.control.oracle._calm_input_sequences` (#346)."""
    B, nmv = fz.n, fz.nmv
    ndq = fz.ndq
    c = fz.c
    dt = st.u.dtype
    dev_b = fz.device

    seg0 = torch.zeros(B, dtype=torch.long, device=dev_b)
    P0 = fz.params(seg0, k)
    t0 = fz.task(seg0, k)
    stick_mv, slew_mult = _active_actuator_faults(fz)

    mvm = c["mvm"]
    mvf = c.get("mvf", mvm)
    sl_eff = c["slew"] * slew_mult
    aa = c["aa"]
    fs_base = P0["fs"]
    fd = P0["fd"]
    has_cseat = "c_seat" in c
    has_auth = ("mv_gain" in P0) and ("q_anchor" in c)

    j1 = torch.arange(1, P + 1, device=dev_b, dtype=dt)
    u_tgt = torch.minimum(torch.maximum(st.u, t0["ulo"]), t0["uhi"])
    du_need = (u_tgt - st.u) * mvm
    u_seq = st.u[:, None, :] + torch.clamp(
        du_need[:, None, :],
        -sl_eff[:, None, :] * j1[None, :, None],
        sl_eff[:, None, :] * j1[None, :, None],
    )
    du_need_row = (du_need.abs() > 1e-7).any(dim=-1)
    row_moving_stiction = ((fs_base > 0.0) & (((st.ua - u_tgt).abs() > 1e-6) | (du_need.abs() > 1e-6))).any(dim=-1)

    # Single batched 2xB host read replaces 5 separate `.item()` + 2 `.nonzero()` syncs!
    rows_h = torch.stack((du_need_row, row_moving_stiction), dim=0).detach().cpu().tolist()
    du_h = [bool(x) for x in rows_h[0]]
    ms_h = [bool(x) for x in rows_h[1]]

    if not any(du_h):
        ua_seq = u_tgt[:, None, :] + (st.ua - u_tgt)[:, None, :] * aa[:, None, :].pow(j1[None, :, None])
    elif all(du_h):
        ua_seq = _rfft_1pole(u_seq.transpose(1, 2), aa, st.ua).transpose(1, 2).to(dt)
    else:
        ua_seq = u_tgt[:, None, :] + (st.ua - u_tgt)[:, None, :] * aa[:, None, :].pow(j1[None, :, None])
        idx_du = torch.tensor([i for i, v in enumerate(du_h) if v], dtype=torch.long, device=dev_b)
        ua_du = _rfft_1pole(u_seq[idx_du].transpose(1, 2), aa[idx_du], st.ua[idx_du]).transpose(1, 2).to(dt)
        ua_seq[idx_du] = ua_du

    if not any(ms_h):
        dl = ua_seq - st.xv[:, None, :]
        fs_eff = (
            fs_base[:, None, :] * (1.0 + c["c_seat"][:, None, :] * torch.exp(-st.xv.clamp_min(0.0)[:, None, :] / 0.12))
            if has_cseat
            else fs_base[:, None, :]
        )
        xv_raw = torch.where(dl.abs() > fs_eff, ua_seq - torch.sign(dl) * fd[:, None, :], st.xv[:, None, :]).clamp(0.0, 1.0)
        xv_seq = torch.where(stick_mv[:, None, :], st.xv[:, None, :], xv_raw)
    else:
        def _stiction_loop_subset(
            ua_sub: torch.Tensor,
            xv0_sub: torch.Tensor,
            fs_sub: torch.Tensor,
            fd_sub: torch.Tensor,
            stick_sub: torch.Tensor,
            cseat_sub: Optional[torch.Tensor],
        ) -> torch.Tensor:
            xv_cur = xv0_sub
            xv_list: list[torch.Tensor] = []
            for j in range(P):
                ua_j = ua_sub[:, j]
                dl_j = ua_j - xv_cur
                fs_j = fs_sub * (1.0 + cseat_sub * torch.exp(-xv_cur.clamp_min(0.0) / 0.12)) if cseat_sub is not None else fs_sub
                xv_n = torch.where(dl_j.abs() > fs_j, ua_j - torch.sign(dl_j) * fd_sub, xv_cur).clamp(0.0, 1.0)
                xv_cur = torch.where(stick_sub, xv_cur, xv_n)
                xv_list.append(xv_cur)
            return torch.stack(xv_list, dim=1)

        if all(ms_h):
            xv_seq = _stiction_loop_subset(
                ua_seq, st.xv, fs_base, fd, stick_mv, (c["c_seat"] if has_cseat else None)
            )
        else:
            dl = ua_seq - st.xv[:, None, :]
            fs_eff = (
                fs_base[:, None, :] * (1.0 + c["c_seat"][:, None, :] * torch.exp(-st.xv.clamp_min(0.0)[:, None, :] / 0.12))
                if has_cseat
                else fs_base[:, None, :]
            )
            xv_raw = torch.where(dl.abs() > fs_eff, ua_seq - torch.sign(dl) * fd[:, None, :], st.xv[:, None, :]).clamp(0.0, 1.0)
            xv_seq = torch.where(stick_mv[:, None, :], st.xv[:, None, :], xv_raw)
            idx_ms = torch.tensor([i for i, v in enumerate(ms_h) if v], dtype=torch.long, device=dev_b)
            xv_ms = _stiction_loop_subset(
                ua_seq[idx_ms],
                st.xv[idx_ms],
                fs_base[idx_ms],
                fd[idx_ms],
                stick_mv[idx_ms],
                (c["c_seat"][idx_ms] if has_cseat else None),
            )
            xv_seq[idx_ms] = xv_ms

    q_raw = valve_flow(xv_seq, P0["gam"][:, None, :], mvf[:, None, :])
    ue_seq = (
        valve_authority(q_raw, c["q_anchor"][:, None, :], P0["mv_gain"][:, None, :]) * mvf[:, None, :]
        if has_auth
        else q_raw
    )

    if ndq > 0:
        ou_seq = st.ou[:, None, :] * c["ou_a"][:, None, :].pow(j1[None, :, None])
        t_next = (float(k) + j1)[None, :, None]
        d_per = torch.zeros_like(ou_seq)
        if "sin_amp" in c:
            d_per = d_per + c["sin_amp"][:, None, :] * torch.sin(c["sin_w"][:, None, :] * t_next + c["sin_ph"][:, None, :])
        if "per_amp" in c:
            per_w = c["per_w"] if "per_w" in c else c["per_freq"]
            per_ph = c["per_ph"] if "per_ph" in c else c["per_phase"]
            if c["per_amp"].ndim == 3:
                term = c["per_amp"][:, None, :, :] * torch.sin(per_w[:, None, :, :] * t_next[..., None] + per_ph[:, None, :, :])
                d_per = d_per + term.sum(dim=-1)
            else:
                d_per = d_per + c["per_amp"][:, None, :] * torch.sin(per_w[:, None, :] * t_next + per_ph[:, None, :])
        if "pulse_amp" in c:
            arg = torch.cos(c["pulse_w"][:, None, :] * t_next + c["pulse_ph"][:, None, :]) - torch.cos(math.pi * c["pulse_duty"][:, None, :])
            d_per = d_per + c["pulse_amp"][:, None, :] * 0.5 * (1.0 + torch.tanh(c["pulse_sharp"][:, None, :] * arg))
        d_seq = (P0["dlev"][:, None, :] + ou_seq + d_per).clamp(-1.8, 1.8) * c["dact"][:, None, :]
        w_seq = torch.cat((ue_seq, d_seq), dim=-1)
    else:
        d_seq = st.d[:, None, :].expand(B, P, 0)
        w_seq = ue_seq
    return xv_seq, d_seq, w_seq, P0


@torch.no_grad()
def _zero_sync_calm_linear_fast_subset(
    fz: ProcessBatch,
    st: SimState,
    P: int,
    d_seq: torch.Tensor,
    w_seq: torch.Tensor,
    P0: dict[str, torch.Tensor],
    phi_eff: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    r_lam: torch.Tensor,
) -> torch.Tensor:
    """Zero-`.item()` / zero-`.nonzero()` exact mirror of `hflash.control.oracle._calm_free_response_linear_fast_subset`."""
    B, ncv = fz.n, fz.ncv
    nd, nu = fz.nd, fz.nu
    c, dmax = fz.c, fz.dmax
    dt = st.u.dtype
    dev_b = fz.device

    e = phi_eff[:, None, None]
    W_hist = torch.cat((st.buf.flip(1), w_seq), dim=1)
    df = (P0["dead"] / e).clamp(0.0, float(dmax))
    d0 = df.floor().long()
    d1 = (d0 + 1).clamp_max(dmax)
    frac_d = df - d0.to(dt)
    j_ar = torch.arange(P, device=dev_b, dtype=torch.long)
    Wh_t = W_hist.transpose(1, 2)[:, None, :, :].expand(B, ncv, nu, dmax + 1 + P)
    idx0 = dmax + 1 + j_ar[None, None, None, :] - d0[:, :, :, None]
    idx1 = dmax + 1 + j_ar[None, None, None, :] - d1[:, :, :, None]
    ud_seq = (1.0 - frac_d[:, :, :, None]) * torch.gather(Wh_t, 3, idx0) + frac_d[:, :, :, None] * torch.gather(Wh_t, 3, idx1)

    lr = torch.stack((m0 * torch.cos(P0["p1i"] * e), m1 * torch.cos(P0["p2i"] * e)), dim=-1)
    li = torch.stack((m0 * torch.sin(P0["p1i"] * e), m1 * torch.sin(P0["p2i"] * e)), dim=-1)
    cr = torch.stack((P0["c0r"], P0["c1r"]), dim=-1)
    ci = torch.stack((P0["c0i"], P0["c1i"]), dim=-1)
    lam_c = torch.complex(lr, li)
    Kc = P0["K"].unsqueeze(-1) * torch.complex(cr, ci)
    s0_c = torch.complex(st.sr, st.si)

    m_grid = torch.arange(P, device=dev_b, dtype=dt)
    th_lam = torch.stack((P0["p1i"] * e, P0["p2i"] * e), dim=-1)
    r_pow = r_lam.unsqueeze(-1).pow(m_grid)
    ang = th_lam.unsqueeze(-1) * m_grid
    lam_pow = torch.complex(r_pow * torch.cos(ang), r_pow * torch.sin(ang))

    init_cv = ((Kc * s0_c * lam_c).unsqueeze(-1) * lam_pow).real.sum(dim=(2, 3))
    h_eff = ((Kc * (1.0 - lam_c)).unsqueeze(-1) * lam_pow).real.sum(dim=3)
    nfft = 1 << (2 * P - 1).bit_length()
    km_sum = torch.fft.irfft(
        (torch.fft.rfft(ud_seq, n=nfft, dim=-1) * torch.fft.rfft(h_eff, n=nfft, dim=-1)).sum(dim=2),
        n=nfft,
        dim=-1,
    )[..., :P]

    j1 = torch.arange(1, P + 1, device=dev_b, dtype=dt)
    odr_seq = st.odr.unsqueeze(-1) * c["od_a"].unsqueeze(-1).pow(j1)
    od_seq = _rfft_1pole(odr_seq, c["od_l"], st.od)
    bias = (P0["bias"] if "bias" in P0 else c["bias"]).unsqueeze(-1)
    fast_seq = init_cv + km_sum + bias + od_seq

    nlag = c["nlag"]
    ig = c["integ"] > 0
    lam_ig = c["lam"]
    tint = c["tint"].clamp_min(1e-12)
    a_v = 1.0 + lam_ig / tint
    pure_ig = ig & (lam_ig.abs() <= 1e-12)
    damp_ig = ig & (lam_ig.abs() > 1e-12) & (a_v <= 1.0001)
    unstab_ig = ig & (a_v > 1.0001)

    # Single batched 6-flag read replaces 6 separate `.item()` calls!
    f_sub = torch.stack(
        (
            (nlag > 0).any(),
            (nlag > 1).any(),
            ig.any(),
            pure_ig.any(),
            damp_ig.any(),
            unstab_ig.any(),
        )
    ).detach().cpu().tolist()
    has_l1, has_l2, has_ig, has_pure, has_damp, _has_unstab_ig = (bool(x) for x in f_sub)

    if has_l1:
        al = torch.exp(-phi_eff[:, None] / P0["tlag"].clamp_min(1e-12))
        l1_seq = _rfft_1pole(fast_seq, al, st.l1)
        if has_l2:
            l2_seq = _rfft_1pole(l1_seq, al, st.l2)
            fl_seq = torch.where(nlag.unsqueeze(-1) == 0, fast_seq, torch.where(nlag.unsqueeze(-1) == 1, l1_seq, l2_seq))
        else:
            fl_seq = torch.where(nlag.unsqueeze(-1) == 0, fast_seq, l1_seq)
    else:
        fl_seq = fast_seq

    if has_ig:
        vc = c["vc"]
        v_un = torch.zeros_like(fl_seq)
        if has_pure:
            v_pure = st.v.unsqueeze(-1) + fl_seq.cumsum(dim=-1) / tint.unsqueeze(-1)
            v_un = torch.where(pure_ig.unsqueeze(-1), v_pure, v_un)
        if has_damp:
            a_v_safe = torch.where(damp_ig, a_v, torch.zeros_like(a_v))
            inp_v = (fl_seq - (lam_ig * vc).unsqueeze(-1)) / tint.unsqueeze(-1)
            a_v_pow = a_v_safe.unsqueeze(-1).pow(m_grid)
            v_damp = st.v.unsqueeze(-1) * (a_v_pow * a_v_safe.unsqueeze(-1)) + torch.fft.irfft(
                torch.fft.rfft(inp_v, n=nfft, dim=-1) * torch.fft.rfft(a_v_pow, n=nfft, dim=-1),
                n=nfft,
                dim=-1,
            )[..., :P]
            v_un = torch.where(damp_ig.unsqueeze(-1), v_damp, v_un)

        hit_stop_ch = ((v_un < LEV_STOP[0]) | (v_un > LEV_STOP[1])).any(dim=-1) & (pure_ig | damp_ig)
        need_loop_ch = unstab_ig | hit_stop_ch
        need_loop_row = need_loop_ch.any(dim=-1)
        loop_h = [bool(x) for x in need_loop_row.detach().cpu().tolist()]
        if any(loop_h):
            idx_ig = torch.tensor([i for i, v in enumerate(loop_h) if v], dtype=torch.long, device=dev_b)
            v_cur = st.v[idx_ig]
            fl_sub = fl_seq[idx_ig]
            lam_sub = lam_ig[idx_ig]
            vc_sub = vc[idx_ig]
            tint_sub = tint[idx_ig]
            vh: list[torch.Tensor] = []
            for j in range(P):
                v_cur = (v_cur + (fl_sub[:, :, j] + lam_sub * (v_cur - vc_sub)) / tint_sub).clamp(*LEV_STOP)
                vh.append(v_cur)
            v_loop = torch.stack(vh, dim=-1)
            ch_sub = need_loop_ch[idx_ig].unsqueeze(-1)
            v_un[idx_ig] = torch.where(ch_sub, v_loop, v_un[idx_ig])
        v_seq = torch.where(ig.unsqueeze(-1), v_un.clamp(*LEV_STOP), fl_seq)
    else:
        v_seq = fl_seq

    v_bp = v_seq.transpose(1, 2).clamp(-60.0, 60.0)
    ck = None if fz._has_non_monotone is False else c.get("curve_kind")
    wb = P0.get("wb", c.get("wb"))
    wc = P0.get("wc", c.get("wc"))
    y_bp = apply_output_curve(
        v_bp,
        P0["wa"][:, None, :],
        curve_kind=(ck[:, None, :] if ck is not None else None),
        wb=(wb[:, None, :] if wb is not None else None),
        wc=(wc[:, None, :] if wc is not None else None),
    )
    if nd > 0 and "dvsel" in c:
        dv_vals = torch.gather(d_seq[:, :, :nd], 2, c["dvsel"][:, None, :].expand(B, P, ncv))
        y_bp = torch.where(c["dvr"][:, None, :] > 0, dv_vals, y_bp)
    return y_bp * c["rowm"][:, None, :]


@torch.no_grad()
def calm_free_response_linear(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
) -> Optional[torch.Tensor]:
    """Zero-`.item()` / zero-`.nonzero()` per-row independent cuFFT calm free response (#346)."""
    if len(fz.mech_groups) > 0 or P < 1:
        return None
    if P < 4:
        return _calm_free_response_exact_steps(fz, st, k, P)
    B = fz.n
    nd = fz.nd
    c = fz.c
    dev_b = fz.device

    xv_seq, d_seq, w_seq, P0 = _zero_sync_calm_input_sequences(fz, st, k, P)
    phi0 = compute_phi(xv_seq[:, 0], d_seq[:, 0], c, nd=nd)
    has_warp = c["warp"] > 0
    phi_end = compute_phi(xv_seq[:, -1], d_seq[:, -1], c, nd=nd)
    warp_fallback = has_warp & (((phi_end - phi0).abs() / phi0.clamp_min(1e-3)) > 0.25)
    phi_eff = torch.where(has_warp, 0.5 * (phi0 + phi_end), phi0)

    e = phi_eff[:, None, None]
    m0, m1 = torch.exp(P0["p1r"] * e), torch.exp(P0["p2r"] * e)
    r_lam = torch.stack((m0, m1), dim=-1)
    pole_fallback = (r_lam > 1.0001).flatten(1).any(dim=-1)
    row_fallback = warp_fallback | pole_fallback
    fb_h = [bool(x) for x in row_fallback.detach().cpu().tolist()]

    if not any(fb_h):
        return _zero_sync_calm_linear_fast_subset(fz, st, P, d_seq, w_seq, P0, phi_eff, m0, m1, r_lam)
    if all(fb_h):
        return _calm_free_response_exact_steps(fz, st, k, P)

    idx_fast = torch.tensor([i for i, v in enumerate(fb_h) if not v], dtype=torch.long, device=dev_b)
    idx_slow = torch.tensor([i for i, v in enumerate(fb_h) if v], dtype=torch.long, device=dev_b)
    P0_fast = {pk: pv[idx_fast] for pk, pv in P0.items()}
    y_fast = _zero_sync_calm_linear_fast_subset(
        fz.select_units(idx_fast),
        _slice_sim_state_m2(st, idx_fast),
        P,
        d_seq[idx_fast],
        w_seq[idx_fast],
        P0_fast,
        phi_eff[idx_fast],
        m0[idx_fast],
        m1[idx_fast],
        r_lam[idx_fast],
    )
    y_slow = _calm_free_response_exact_steps(fz.select_units(idx_slow), _slice_sim_state_m2(st, idx_slow), k, P)
    out = torch.empty((B, P, fz.ncv), dtype=y_fast.dtype, device=dev_b)
    out[idx_fast] = y_fast
    out[idx_slow] = y_slow.to(dtype=out.dtype, device=dev_b)
    return out


@torch.no_grad()
def fast_calm_free_response_linear(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
    ex_fallback: Optional[ExactLinearNow] = None,
) -> torch.Tensor:
    """Thin delegate to zero-sync per-row independent `calm_free_response_linear` (#346)."""
    if len(fz.mech_groups) == 0 and P >= 1:
        y = calm_free_response_linear(fz, st, k, P)
        if y is not None:
            return y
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


@torch.no_grad()
def _slice_sim_state_m2(st: SimState, idx: torch.Tensor) -> SimState:
    """Slice `SimState` along batch axis 0 without mutating the original (preserving `wiring_state`)."""
    idx_d = idx.to(device=st.u.device, dtype=torch.long)
    if hasattr(st, "select_units"):
        return st.select_units(idx_d)
    ws = getattr(st, "wiring_state", None)
    return SimState(
        **{
            f.name: (getattr(st, f.name)[idx_d].clone() if getattr(st, f.name) is not None else None)
            for f in dataclasses.fields(st)
        },
        wiring_state=(ws.select_units(idx_d) if (ws is not None and hasattr(ws, "select_units")) else ws),
    )


@torch.no_grad()
def _scatter_step_response_model(
    base: StepResponseModel,
    sub: StepResponseModel,
    idx: torch.Tensor,
) -> StepResponseModel:
    """Return a copy of `base` with batch rows `idx` replaced by `sub`.

    When `sub` has a longer time axis than `base` (e.g. a single unit expands its
    effective horizon on segment change), 4-D step-response tensors in `base` are
    extended along dim=1 without relinearizing or disturbing untouched units (#262).
    """
    merged: dict[str, Any] = {}
    for f in dataclasses.fields(base):
        vb = getattr(base, f.name)
        vs = getattr(sub, f.name)
        idx_d = idx.to(device=vb.device, dtype=torch.long)
        vs_d = vs.to(device=vb.device, dtype=vb.dtype)
        if vb.ndim == 4 and vs_d.shape[1] > vb.shape[1]:
            extra = vs_d.shape[1] - vb.shape[1]
            if vb.shape[1] > 0:
                pad = vb[:, -1:].expand(-1, extra, -1, -1)
            else:
                pad = torch.zeros((vb.shape[0], extra, vb.shape[2], vb.shape[3]), dtype=vb.dtype, device=vb.device)
            out = torch.cat((vb, pad), dim=1).contiguous()
        else:
            out = vb.clone()
        out.index_copy_(0, idx_d, vs_d)
        merged[f.name] = out
    return StepResponseModel(**merged)


@torch.no_grad()
def _alloc_and_scatter_sr(
    sr_sub: StepResponseModel,
    B: int,
    idx: torch.Tensor,
) -> StepResponseModel:
    """Allocate a full-batch `B` `StepResponseModel` populated on rows `idx` from `sr_sub`."""
    merged: dict[str, Any] = {}
    for f in dataclasses.fields(sr_sub):
        vs = getattr(sr_sub, f.name)
        idx_d = idx.to(device=vs.device, dtype=torch.long)
        shape = (int(B),) + tuple(vs.shape[1:])
        if f.name in ("slew0", "scale0", "bandf0", "phi"):
            out = torch.ones(shape, dtype=vs.dtype, device=vs.device)
        else:
            out = torch.zeros(shape, dtype=vs.dtype, device=vs.device)
        out.index_copy_(0, idx_d, vs)
        merged[f.name] = out
    return StepResponseModel(**merged)


def _seg_at_host(seg_k_host: list[list[int]], k: int) -> list[int]:
    """Host-side exact mirror of `ProcessBatch.seg_at(k)` (zero GPU syncs)."""
    ki = int(k)
    return [max(0, sum(1 for sk in row if sk <= ki) - 1) for row in seg_k_host]


def _per_unit_effective_horizon(
    batch: ProcessBatch,
    horizon: int,
    *,
    seg: int = 0,
    margin: int = 40,
    max_horizon: int = 160,
) -> torch.Tensor:
    """Compute per-unit effective DMC planning horizon `(B,)` using ONLY each unit's own delay & warp (#256)."""
    B = batch.n
    dev = batch.device
    h_req = max(1, int(horizon))
    cap = min(int(max_horizon), int(batch.dmax) + int(margin))
    out = torch.full((B,), h_req, dtype=torch.long, device=dev)
    c = batch.c
    nmv = batch.nmv
    if len(batch.mech_groups) == 0 and nmv > 0:
        seg_t = torch.full((B,), int(seg), dtype=torch.long, device=dev)
        P = batch.params(seg_t)
        if "dead" in P:
            dead = P["dead"][:, :, :nmv]
            row_on = (c["trk"] + c["zon"]) > 0
            mv_on = c["mvm"] > 0
            k_on = P["K"][:, :, :nmv].abs() > 1e-8
            mask = row_on[:, :, None] & mv_on[:, None, :] & k_on
            dead_m = torch.where(mask, dead.float(), torch.zeros_like(dead, dtype=torch.float32))
            max_dead_u = dead_m.amax(dim=(1, 2))  # (B,)
            has_warp = (c["warp"] > 0) if "warp" in c else torch.zeros(B, dtype=torch.bool, device=dev)
            phi_min = torch.where(has_warp, torch.full_like(max_dead_u, 0.5), torch.ones_like(max_dead_u))
            eff_dead = torch.ceil(max_dead_u / phi_min).to(torch.long)
            h_prop = (eff_dead + int(margin)).clamp_max(cap).clamp_min(h_req)
            out = torch.where(max_dead_u > 0.0, h_prop, out)
    elif len(batch.mech_groups) > 0:
        for grp in batch.mech_groups:
            din = getattr(grp, "din", None)
            if isinstance(din, torch.Tensor) and din.numel() > 0:
                md_g = din.amax(dim=-1).to(device=dev, dtype=torch.long)
                h_prop = (md_g + int(margin)).clamp_max(cap).clamp_min(h_req)
                out.index_copy_(0, grp.idx.to(dev), torch.where(md_g > 0, h_prop, out[grp.idx.to(dev)]))
    return out


_PDAS_EYE_CACHE: dict[tuple[str, int, torch.dtype, int], torch.Tensor] = {}
_PDAS_ALPHA_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _get_pdas_consts(dev: torch.device, dt: torch.dtype, n_var: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = -1 if dev.index is None else int(dev.index)
    ek = (dev.type, dev_idx, dt, int(n_var))
    eye_n = _PDAS_EYE_CACHE.get(ek)
    if eye_n is None:
        eye_n = torch.eye(int(n_var), device=dev, dtype=dt).unsqueeze(0)
        if len(_PDAS_EYE_CACHE) < 64:
            _PDAS_EYE_CACHE[ek] = eye_n
    ak = (dev.type, dev_idx, dt)
    alphas = _PDAS_ALPHA_CACHE.get(ak)
    if alphas is None:
        alphas = torch.tensor([0.0, 1.0, 0.5, 0.25, 0.1, 0.03, 0.01], device=dev, dtype=dt).view(1, 1, -1)
        if len(_PDAS_ALPHA_CACHE) < 32:
            _PDAS_ALPHA_CACHE[ak] = alphas
    return eye_n, alphas


@torch.no_grad()
def _spd_batch_fast(Hm: torch.Tensor, gm: torch.Tensor) -> torch.Tensor:
    """Zero-sync batched SPD solve with branchless ill-conditioned fallback."""
    n_var = int(Hm.shape[-1])
    if n_var == 0:
        return gm.new_zeros(gm.shape)
    rhs = gm.unsqueeze(-1)
    L, info = torch.linalg.cholesky_ex(Hm)
    X0 = torch.cholesky_solve(rhs, L).squeeze(-1)
    bad = (info != 0) | (~torch.isfinite(X0).all(dim=-1))
    diag_safe = Hm.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1e-6)
    return torch.where(bad[:, None], gm / diag_safe, X0).nan_to_num(0.0, 0.0, 0.0)


@torch.no_grad()
def _pdas_box_huber_solve(
    Hn: torch.Tensor,
    gn: torch.Tensor,
    lon: torch.Tensor,
    hin: torch.Tensor,
    mov: torch.Tensor,
    x0: torch.Tensor,
    *,
    active_mask: Optional[torch.Tensor] = None,
    Azn: Optional[torch.Tensor] = None,
    zln: Optional[torch.Tensor] = None,
    zhn: Optional[torch.Tensor] = None,
    zfn: Optional[torch.Tensor] = None,
    hzn: Optional[torch.Tensor] = None,
    huber_delta: float = 0.0,
    max_iters: int = 8,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Zero-sync static-shape batched active-set Newton solver for box + Huber-zone QP.

    Eliminates sequential line search AND per-iteration `.item()` / `.nonzero()` early-exit
    syncs by running fixed-iteration branchless masked Newton steps with monotone multi-candidate
    objective selection (reusing `Hn @ cands` and `Azn @ cands` matmuls across iterations).
    """
    Bn, n_var = gn.shape
    dev, dt = gn.device, gn.dtype
    eye_n, alphas = _get_pdas_consts(dev, dt, n_var)
    x0_clamped = x0.clamp(lon, hin)
    xc = x0_clamped
    x_unclamped = x0
    has_z = Azn is not None and zln is not None and zhn is not None and zfn is not None and int(Azn.shape[1]) > 0
    act_m = active_mask.to(device=dev, dtype=torch.bool) if active_mask is not None else None
    mov_eff = (mov & act_m.unsqueeze(-1)) if act_m is not None else mov
    not_mov = ~mov_eff
    not_mov_xc = torch.where(mov_eff, torch.zeros_like(xc), xc)
    lon3, hin3, gn3 = lon.unsqueeze(-1), hin.unsqueeze(-1), gn.unsqueeze(-1)
    hin_m6, lon_p6 = hin - 1e-6, lon + 1e-6
    hin_p6, lon_m6 = hin + 1e-6, lon - 1e-6
    hin_m5, lon_p5 = hin - 1e-5, lon + 1e-5
    if has_z:
        assert Azn is not None and zln is not None and zhn is not None and zfn is not None
        Azn_T = Azn.transpose(1, 2).contiguous()
        big = 1e30 if dt == torch.float64 else 1e20
        zln_e = torch.where(zfn, zln, -big)
        zhn_e = torch.where(zfn, zhn, big)
        zln3, zhn3 = zln_e.unsqueeze(-1), zhn_e.unsqueeze(-1)
        hzn3 = hzn.unsqueeze(-1) if (huber_delta > 0.0 and hzn is not None) else None
    else:
        Azn_T = zln_e = zhn_e = zln3 = zhn3 = hzn3 = None

    Hx = torch.bmm(Hn, xc.unsqueeze(-1)).squeeze(-1)
    pz = torch.bmm(Azn, xc.unsqueeze(-1)).squeeze(-1) if (has_z and Azn is not None) else None
    n_iters = int(max_iters)

    for _it in range(n_iters):
        Hc, gc, grad = Hn, gn, Hx - gn
        if has_z and Azn is not None and Azn_T is not None and zln_e is not None and zhn_e is not None and pz is not None:
            z_cl = pz.clamp(zln_e, zhn_e)
            z_s = pz - z_cl
            z_v = z_s.abs()
            if huber_delta > 0.0 and hzn is not None:
                w_z = torch.where(z_v > hzn, hzn / z_v.clamp_min(1e-12), (z_v > 0.0).to(dt))
                z_d = w_z * z_s
            else:
                w_z = (z_v > 0.0).to(dt)
                z_d = z_s
            Hc = Hc + torch.bmm(Azn_T, w_z.unsqueeze(-1) * Azn)
            z_pair = torch.bmm(Azn_T, torch.stack((w_z * z_cl, z_d), dim=-1))
            gc = gc + z_pair[:, :, 0]
            grad = grad + z_pair[:, :, 1]

        # True KKT-consistent active set: lock bounds currently active with outward gradient (or violated on prev step)
        act_hi = mov_eff & (((xc >= hin_m6) & (grad < 0.0)) | ((x_unclamped > hin_p6) & (xc >= hin_m5) & (grad <= 1e-5)))
        act_lo = mov_eff & (((xc <= lon_p6) & (grad > 0.0)) | ((x_unclamped < lon_m6) & (xc <= lon_p5) & (grad >= -1e-5)))
        fix = act_hi | act_lo | not_mov
        x_fix = torch.where(act_hi, hin, torch.where(act_lo, lon, not_mov_xc))
        fix_f = fix.to(dt)
        free_f = 1.0 - fix_f
        A_sys = Hc * (free_f.unsqueeze(-1) * free_f.unsqueeze(-2)) + eye_n * fix_f.unsqueeze(-1)
        rhs = torch.where(fix, x_fix, gc - torch.bmm(Hc, x_fix.unsqueeze(-1)).squeeze(-1))
        x_new = _spd_batch_fast(A_sys, rhs)

        # Vectorized 1-shot 8-candidate parallel descent (alpha=0 is xc + projected-gradient fallback; zero syncs!)
        d_raw = x_new - xc
        cand_a = (xc.unsqueeze(-1) + d_raw.unsqueeze(-1) * alphas).clamp(lon3, hin3)
        x_pg = (xc - grad / Hc.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)).clamp(lon, hin).unsqueeze(-1)
        cands = torch.cat((cand_a, x_pg), dim=-1)
        HX = torch.bmm(Hn, cands)
        objs = (cands * (0.5 * HX - gn3)).sum(dim=1)
        pzk: Optional[torch.Tensor] = None
        if has_z and Azn is not None and zln3 is not None and zhn3 is not None:
            pzk = torch.bmm(Azn, cands)
            zv = (pzk - pzk.clamp(zln3, zhn3)).abs()
            if huber_delta > 0.0 and hzn3 is not None:
                objs = objs + torch.where(zv <= hzn3, 0.5 * zv * zv, hzn3 * (zv - 0.5 * hzn3)).sum(dim=1)
            else:
                objs = objs + 0.5 * (zv * zv).sum(dim=1)

        best_i = objs.argmin(dim=-1)
        bi_x = best_i.view(Bn, 1, 1).expand(Bn, n_var, 1)
        xc = torch.gather(cands, 2, bi_x).squeeze(-1)
        if _it + 1 < n_iters:
            Hx = torch.gather(HX, 2, bi_x).squeeze(-1)
            x_unclamped = x_new
            if has_z and pzk is not None:
                pz = torch.gather(pzk, 2, best_i.view(Bn, 1, 1).expand(Bn, pzk.shape[1], 1)).squeeze(-1)

    return torch.where(act_m.unsqueeze(-1), xc, x0_clamped) if act_m is not None else xc


@torch.no_grad()
def _fast_dmc_solve(
    slv: DMCSolver,
    y_free: torch.Tensor,
    *,
    y_target: torch.Tensor,
    cv_is_tracked: torch.Tensor,
    cv_is_zone: torch.Tensor,
    cv_priority: torch.Tensor,
    cv_mask: torch.Tensor,
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
    u_lo_rel: torch.Tensor,
    u_hi_rel: torch.Tensor,
    mv_mask: torch.Tensor,
    slew_scale: Any = 1.0,
    full_plan: bool = False,
    has_zone: Optional[bool] = None,
    has_integ: Optional[bool] = None,
    has_zone_sr: Optional[bool] = None,
    trk_c_idx: Optional[torch.Tensor] = None,
    zon_c_idx: Optional[torch.Tensor] = None,
    zon_sr_c_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync vectorized FP32/FP64 DMC QP solve matching `DMCSolver` objective without sequential line search."""
    if slv.dtype == torch.float64 or slv.rate_constraint_mode != "box_approx":
        return slv.solve(
            y_free,
            y_target=y_target,
            cv_is_tracked=cv_is_tracked,
            cv_is_zone=cv_is_zone,
            cv_priority=cv_priority,
            cv_mask=cv_mask,
            z_lo=z_lo,
            z_hi=z_hi,
            u_lo_rel=u_lo_rel,
            u_hi_rel=u_hi_rel,
            mv_mask=mv_mask,
            slew_scale=slew_scale,
            full_plan=full_plan,
        )
    B, P, ncv = y_free.shape
    dev = slv.device
    if P != slv.P:
        y_free = (
            y_free[:, : slv.P]
            if P > slv.P
            else torch.cat((y_free, y_free[:, -1:].expand(B, slv.P - P, ncv)), dim=1)
        )
    trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
    zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)

    # Steady-state precision: use pure FP32 on CUDA when no integrating CVs are present (avoiding
    # Blackwell GB202 1:64 FP64 penalty with < 1e-5 parity); retain FP64 when integrating CVs
    # carry 50x rate priority so `cond(J^T J) ~ 1e6` stays strictly within < 1e-4 parity.
    if has_integ is not None:
        has_integ_b = bool(has_integ)
    else:
        cached_ig = getattr(slv, "_has_integ_static", None)
        if cached_ig is None:
            cached_ig = bool(slv.integ.any().item())
            try:
                setattr(slv, "_has_integ_static", cached_ig)
            except Exception:
                pass
        has_integ_b = bool(cached_ig)

    dt = torch.float32 if (slv._use_cuda_f32_gemm and (not has_integ_b)) else torch.float64
    m_s = mv_mask.to(dev, dt)
    zwr = slv.zone_weight_ratio.to(dev, dt).clamp_min(1e-6)

    # 1. Zero-sync steady-state target optimization layer
    half_span = 0.5 * (z_hi.to(dev, dt) - z_lo.to(dev, dt)).clamp_min(0.0)
    backoff = torch.minimum(torch.full_like(half_span, slv.zone_backoff) / zwr, 0.2 * half_span) * zon.to(dt)
    zlo_b = torch.where(z_lo.to(dev, dt) > -1e5, z_lo.to(dev, dt) + backoff, z_lo.to(dev, dt))
    zhi_b = torch.where(z_hi.to(dev, dt) < 1e5, z_hi.to(dev, dt) - backoff, z_hi.to(dev, dt))

    use_zone = bool(has_zone) if has_zone is not None else True
    use_zs = bool(has_zone_sr) if has_zone_sr is not None else use_zone

    if slv.use_steady_layer:
        if dt == torch.float32:
            G_base = getattr(slv, "_G_ss_f32", None)
            if G_base is None:
                G_base = slv._G_ss.float()
            G = G_base * m_s[:, None, :]
        else:
            G = slv._G_ss.to(dt) * m_s[:, None, :]
        if slv._has_var_horizon and slv._horizon_vec is not None:
            ar_b = torch.arange(B, device=dev, dtype=torch.long)
            ie = (slv._horizon_vec - 1).clamp(0, max(0, y_free.shape[1] - 1))
            ip = (slv._horizon_vec - 2).clamp(0, max(0, y_free.shape[1] - 1))
            yf_e, yf_p = y_free[ar_b, ie].to(dt), y_free[ar_b, ip].to(dt)
            has_p = (slv._horizon_vec >= 2)[:, None] & (y_free.shape[1] >= 2)
            y_ss_free = torch.where(slv.integ, torch.where(has_p, yf_e - yf_p, torch.zeros_like(yf_e)), yf_e)
        else:
            y_ss_free = torch.where(
                slv.integ,
                (y_free[:, -1] - y_free[:, -2]).to(dt) if y_free.shape[1] >= 2 else torch.zeros(B, ncv, dtype=dt, device=dev),
                y_free[:, -1].to(dt),
            )
        y_ss_want = torch.where(slv.integ, torch.zeros_like(y_ss_free), y_target.to(dev, dt))
        w_trk_s = torch.sqrt(cv_priority.to(dev, dt).clamp_min(0.0)) * trk.to(dt)
        if has_integ_b:
            w_trk_s = torch.where(slv.integ & trk, w_trk_s * 50.0, w_trk_s)
            w_trk_s = torch.where(slv.integ & zon, math.sqrt(slv.zone_weight) * zwr * 50.0, w_trk_s)
        w_zon_s = math.sqrt(slv.zone_weight) * zwr * zon.to(dt)
        J_s = w_trk_s[:, :, None] * G
        e_s = w_trk_s * (y_ss_want - y_ss_free)
        H0_s = J_s.transpose(1, 2) @ J_s
        diag_sc = H0_s.diagonal(dim1=1, dim2=2).amax(-1).clamp_min(1.0)
        H0_s = H0_s + torch.diag_embed(1.0 - m_s + 1e-6 * diag_sc[:, None])
        g0_s = (J_s.transpose(1, 2) @ e_s.unsqueeze(-1)).squeeze(-1)
        lo_s = torch.minimum(u_lo_rel.to(dev, dt) * m_s, u_hi_rel.to(dev, dt) * m_s)
        hi_s = torch.maximum(u_lo_rel.to(dev, dt) * m_s, u_hi_rel.to(dev, dt) * m_s)
        x_s = _spd_batch_fast(H0_s, g0_s)
        y_ss = y_ss_free + (G @ x_s.unsqueeze(-1)).squeeze(-1)
        zon_sr = zon & (~slv.integ)
        eps_s = 1e-6 if dt == torch.float32 else 1e-7
        need_s = ((x_s < lo_s - eps_s) | (x_s > hi_s + eps_s)).any(-1) | (
            ((y_ss < zlo_b - eps_s) | (y_ss > zhi_b + eps_s)) & zon_sr
        ).any(-1)
        mov_s = (m_s > 0.5) & ((hi_s - lo_s) > (1e-9 if dt == torch.float32 else 1e-12))
        if use_zs:
            if zon_sr_c_idx is not None:
                wzn_c = w_zon_s.index_select(1, zon_sr_c_idx)
                Az_s = wzn_c[:, :, None] * G.index_select(1, zon_sr_c_idx)
                zl_s = (zlo_b.index_select(1, zon_sr_c_idx) - y_ss_free.index_select(1, zon_sr_c_idx)) * wzn_c
                zh_s = (zhi_b.index_select(1, zon_sr_c_idx) - y_ss_free.index_select(1, zon_sr_c_idx)) * wzn_c
                zf_s = zon_sr.index_select(1, zon_sr_c_idx)
            else:
                Az_s = w_zon_s[:, :, None] * G
                zl_s = (zlo_b - y_ss_free) * w_zon_s
                zh_s = (zhi_b - y_ss_free) * w_zon_s
                zf_s = zon_sr
        else:
            Az_s = zl_s = zh_s = zf_s = None
        xc_s = _pdas_box_huber_solve(
            H0_s, g0_s, lo_s, hi_s, mov_s, x_s,
            active_mask=need_s,
            Azn=Az_s, zln=zl_s, zhn=zh_s, zfn=zf_s, huber_delta=0.0,
            max_iters=6, tol=(1e-5 if dt == torch.float32 else 1e-6),
        )
        x_c = torch.where(need_s[:, None], xc_s, torch.minimum(torch.maximum(x_s, lo_s), hi_s))
        y_reach = y_ss_free + (G @ x_c.unsqueeze(-1)).squeeze(-1)
        constrained = need_s[:, None]
        tgt_eff = torch.where(constrained & trk & (~slv.integ), y_reach, y_target.to(dev, dt))
        zlo_eff = torch.where(constrained & zon_sr, torch.minimum(zlo_b, y_reach), zlo_b)
        zhi_eff = torch.where(constrained & zon_sr, torch.maximum(zhi_b, y_reach), zhi_b)
    else:
        tgt_eff, zlo_eff, zhi_eff = y_target.to(dev, dt), zlo_b, zhi_b

    # 2. Zero-sync dynamic QP assembly with static tracked/zone CV compaction (FP32 on CUDA, FP64 on CPU)
    dt_q = torch.float32 if slv._use_cuda_f32_gemm else torch.float64
    n_var = slv.M * slv.nmv
    A_X_q = slv._A_X_f32 if (dt_q == torch.float32 and slv._A_X_f32 is not None) else slv._A_X.to(dt_q)
    if trk_c_idx is not None:
        n_trk_c = int(trk_c_idx.numel())
        if n_trk_c > 0:
            w_y_t = torch.sqrt(cv_priority.index_select(1, trk_c_idx).to(dev, dt_q).clamp_min(0.0)) * trk.index_select(1, trk_c_idx).to(dt_q)
            err_t = tgt_eff.index_select(1, trk_c_idx).to(dt_q)[:, None, :] - y_free.index_select(2, trk_c_idx).to(dev, dt_q)
            if slv.huber_delta > 0.0:
                ae = err_t.abs()
                h_wt = torch.where(ae > slv.huber_delta, torch.sqrt(slv.huber_delta / ae.clamp_min(1e-6)), torch.ones_like(ae))
            else:
                h_wt = torch.ones_like(err_t)
            wt_full = w_y_t[:, None, :] * h_wt
            if slv._p_mask is not None:
                wt_full = wt_full * slv._p_mask.to(dt_q)[:, :, None]
            A_w = (A_X_q.index_select(2, trk_c_idx) * wt_full[:, :, :, None]).reshape(B, slv.P * n_trk_c, n_var)
            E_w = (wt_full * err_t).reshape(B, slv.P * n_trk_c, 1)
            H_track = A_w.transpose(1, 2) @ A_w
            g_track = (A_w.transpose(1, 2) @ E_w).squeeze(-1)
        else:
            H_track = torch.zeros((B, n_var, n_var), dtype=dt_q, device=dev)
            g_track = torch.zeros((B, n_var), dtype=dt_q, device=dev)
    else:
        w_y = torch.sqrt(cv_priority.to(dev, dt_q).clamp_min(0.0)) * trk.to(dt_q)
        err_free = tgt_eff.to(dt_q)[:, None, :] - y_free.to(dev, dt_q)
        if slv.huber_delta > 0.0:
            ae = err_free.abs()
            h_wt = torch.where(ae > slv.huber_delta, torch.sqrt(slv.huber_delta / ae.clamp_min(1e-6)), torch.ones_like(ae))
        else:
            h_wt = torch.ones_like(err_free)
        wt_full = w_y[:, None, :] * h_wt
        if slv._p_mask is not None:
            wt_full = wt_full * slv._p_mask.to(dt_q)[:, :, None]
        A_w = (A_X_q * wt_full[:, :, :, None]).reshape(B, slv.P * ncv, n_var)
        E_w = (wt_full * err_free).reshape(B, slv.P * ncv, 1)
        H_track = A_w.transpose(1, 2) @ A_w
        g_track = (A_w.transpose(1, 2) @ E_w).squeeze(-1)
    m_q = m_s.to(dt_q)

    if use_zone:
        zwr_q = zwr.to(dt_q)
        Az_X_q = slv._Az_X_f32 if (dt_q == torch.float32 and slv._Az_X_f32 is not None) else slv._Az_X.to(dt_q)
        if zon_c_idx is not None:
            n_zon_c = int(zon_c_idx.numel())
            zon_z = zon.index_select(1, zon_c_idx)
            zwr_z = zwr_q.index_select(1, zon_c_idx)
            Az_X_z = Az_X_q.index_select(2, zon_c_idx)
            yf_z = y_free.index_select(2, zon_c_idx)
            zlo_z = zlo_eff.index_select(1, zon_c_idx).to(dt_q)
            zhi_z = zhi_eff.index_select(1, zon_c_idx).to(dt_q)
        else:
            n_zon_c = ncv
            zon_z, zwr_z, Az_X_z, yf_z = zon, zwr_q, Az_X_q, y_free
            zlo_z, zhi_z = zlo_eff.to(dt_q), zhi_eff.to(dt_q)
        if slv._has_var_horizon and slv._zl_idx_b is not None and slv._zdt_sqrt_b is not None and slv._zl_valid_b is not None:
            ar_b = torch.arange(B, device=dev, dtype=torch.long)[:, None]
            yz_free = yf_z[ar_b, slv._zl_idx_b, :].to(dt_q)
            zdt_s = slv._zdt_sqrt_b.to(dt_q)
            nz_use = slv._nz
            wz_grid = math.sqrt(slv.zone_weight) * zdt_s[:, :, None] * (zwr_z * zon_z.to(dt_q))[:, None, :]
            zon_flat = (zon_z[:, None, :] & slv._zl_valid_b[:, :, None]).reshape(B, -1)
            hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[:, :, None].expand(B, nz_use, n_zon_c).reshape(B, -1)
        else:
            yz_free = yf_z[:, [t - 1 for t in slv.ZL], :].to(dt_q)
            zdt_s = slv._ZDT_sqrt.to(dt_q)
            nz_use = len(slv.ZL)
            wz_grid = math.sqrt(slv.zone_weight) * zdt_s[None, :, None] * (zwr_z * zon_z.to(dt_q))[:, None, :]
            zon_flat = zon_z[:, None, :].expand(B, nz_use, n_zon_c).reshape(B, -1)
            hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[None, :, None].expand(B, nz_use, n_zon_c).reshape(B, -1)
        Az = (Az_X_z * wz_grid[:, :, :, None]).reshape(B, nz_use * n_zon_c, n_var)
        H_for_scale = H_track + 0.1 * (Az.transpose(1, 2) @ Az)
        zlo_g = ((zlo_z[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
        zhi_g = ((zhi_z[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
    else:
        Az = zlo_g = zhi_g = zon_flat = hz_thresh = None
        H_for_scale = H_track

    Di_q = (slv._D_inv_f32 if (dt_q == torch.float32 and slv._D_inv_f32 is not None) else slv._D_inv.to(dt_q)).T[None, :, :]
    H_du_diag = ((Di_q @ H_for_scale) * Di_q).sum(dim=-1).clamp_min(0.0)
    mv_scale = H_du_diag.view(B, slv.M, slv.nmv).mean(dim=1).clamp_min(1e-4)
    p_term = (0.001 * slv._P_vec.to(dt_q)) if slv._P_vec is not None else (0.001 * slv.P)
    ms_term = slv._ms_vec.to(dt_q) if slv._ms_vec is not None else slv.move_suppression
    sup_du = torch.where(m_q > 0.5, p_term + 0.02 * ms_term + (slv.lam_rel * ms_term) * mv_scale, torch.ones_like(mv_scale))
    D_q = slv._D_f32 if (dt_q == torch.float32 and slv._D_f32 is not None) else slv._D.to(dt_q)
    H = (
        H_track
        + D_q.T[None, :, :] @ (sup_du.repeat(1, slv.M)[:, :, None] * D_q[None, :, :])
        + torch.diag_embed((1.0 - m_q).repeat(1, slv.M))
    )
    g = g_track * m_q.repeat(1, slv.M)

    if isinstance(slew_scale, torch.Tensor):
        slew_v = slew_scale.to(dev, dt_q)
        slew_v = (
            slew_v.expand(B, slv.nmv)
            if slew_v.ndim == 0
            else (slew_v[:, None].expand(B, slv.nmv) if slew_v.ndim == 1 else slew_v)
        )
    else:
        slew_v = torch.full((B, slv.nmv), float(slew_scale), dtype=dt_q, device=dev)
    slew_v = slew_v.clamp_min(1e-9)
    steps_avail = (slv._MT_t.to(dt_q) + 1.0)[None, :, None] * slew_v[:, None, :]
    lo_m = torch.maximum(-steps_avail, torch.minimum(u_lo_rel.to(dev, dt_q)[:, None, :], steps_avail)) * m_q[:, None, :]
    hi_m = torch.minimum(steps_avail, torch.maximum(u_hi_rel.to(dev, dt_q)[:, None, :], -steps_avail)) * m_q[:, None, :]
    lo = torch.minimum(lo_m, hi_m).reshape(B, n_var)
    hi = torch.maximum(lo_m, hi_m).reshape(B, n_var)

    X = _spd_batch_fast(H, g)
    need = ((X < lo - 1e-6) | (X > hi + 1e-6)).any(-1)
    if use_zone and Az is not None and zlo_g is not None and zhi_g is not None and zon_flat is not None:
        pz = (Az @ X.unsqueeze(-1)).squeeze(-1)
        need = need | (((pz < zlo_g) | (pz > zhi_g)) & zon_flat).any(-1)

    mov = (m_q > 0.5).repeat(1, slv.M) & ((hi - lo) > 1e-9)
    xc = _pdas_box_huber_solve(
        H, g, lo, hi, mov, X,
        active_mask=need,
        Azn=(Az if use_zone else None),
        zln=(zlo_g if use_zone else None),
        zhn=(zhi_g if use_zone else None),
        zfn=(zon_flat if use_zone else None),
        hzn=(hz_thresh if use_zone else None),
        huber_delta=slv.huber_delta,
        max_iters=10,
        tol=(1e-4 if dt_q == torch.float32 else 1e-5),
    )
    X = torch.where(need[:, None], xc, X)

    X_m = torch.minimum(torch.maximum(X, lo), hi).reshape(B, slv.M, slv.nmv).to(slv.dtype)
    return X_m if full_plan else X_m[:, 0]


def _update_dmc_solver_rows(
    slv: DMCSolver,
    loc_idx: torch.Tensor,
    S_sub: torch.Tensor,
    integ_sub: torch.Tensor,
    zwr_sub: torch.Tensor,
) -> None:
    """In-place partial-row refresh of a `DMCSolver` without rebuilding untouched units."""
    idx = loc_idx.to(device=slv.device, dtype=torch.long).reshape(-1)
    if idx.numel() == 0:
        return
    hv_sub = slv._horizon_vec[idx] if slv._horizon_vec is not None else None
    ms_sub: Any = slv._ms_vec[idx, 0] if slv._ms_vec is not None else slv.move_suppression
    tmp = DMCSolver(
        S_sub[:, : slv.P + 1],
        horizon=slv.P,
        horizon_vec=hv_sub,
        move_times=slv.MT,
        move_suppression=ms_sub,
        zone_backoff=slv.zone_backoff,
        use_steady_layer=slv.use_steady_layer,
        integ=integ_sub,
        zone_weight_ratio=zwr_sub,
        fast_cuda_f32=slv._use_cuda_f32_gemm,
    )
    slv.S.index_copy_(0, idx, tmp.S)
    slv.integ.index_copy_(0, idx, tmp.integ)
    slv.zone_weight_ratio.index_copy_(0, idx, tmp.zone_weight_ratio)
    slv._A_X.index_copy_(0, idx, tmp._A_X)
    nz_dst = int(slv._Az_X.shape[1])
    nz_src = int(tmp._Az_X.shape[1])
    if nz_src < nz_dst:
        az_src = torch.nn.functional.pad(tmp._Az_X, (0, 0, 0, 0, 0, nz_dst - nz_src))
    else:
        az_src = tmp._Az_X[:, :nz_dst]
    slv._Az_X.index_copy_(0, idx, az_src)
    slv._G_ss.index_copy_(0, idx, tmp._G_ss)
    if slv._use_cuda_f32_gemm:
        setattr(slv, "_G_ss_f32", slv._G_ss.float())
    setattr(slv, "_has_integ_static", bool(slv.integ.any().item()))
    if slv._use_cuda_f32_gemm and slv._A_X_f32 is not None and tmp._A_X_f32 is not None:
        slv._A_X_f32.index_copy_(0, idx, tmp._A_X_f32)
    if slv._use_cuda_f32_gemm and slv._Az_X_f32 is not None and tmp._Az_X_f32 is not None:
        if nz_src < nz_dst:
            az32_src = torch.nn.functional.pad(tmp._Az_X_f32, (0, 0, 0, 0, 0, nz_dst - nz_src))
        else:
            az32_src = tmp._Az_X_f32[:, :nz_dst]
        slv._Az_X_f32.index_copy_(0, idx, az32_src)


class _BlockDiagonalDMCSolver:
    """Exact connected-component block-diagonal `DMCSolver` wrapper.

    Partitions decoupled CV-MV blocks (e.g., 24x24 `independent_stitch` -> 1 batched 1x1 solver
    with `B*24` rows and 8 vars instead of 192 vars; 24x23 `shared_resource_stitch` -> 1 coupled
    4x3 solver + 1 batched 1x1 solver) while preserving the exact separable QP objective & bounds.
    """

    def __init__(
        self,
        S: torch.Tensor,
        components: list[tuple[list[int], list[int]]],
        *,
        horizon: int,
        horizon_vec: Optional[torch.Tensor],
        move_suppression: Any,
        zone_backoff: float,
        use_steady_layer: bool,
        integ: torch.Tensor,
        zone_weight_ratio: torch.Tensor,
        fast_cuda_f32: bool,
        cv_trk_host: Optional[list[bool]] = None,
        cv_zon_host: Optional[list[bool]] = None,
        cv_zsr_host: Optional[list[bool]] = None,
        cv_integ_host: Optional[list[bool]] = None,
    ) -> None:
        self.B, lp1, self.ncv, self.nmv = S.shape
        self.device = S.device
        self.dtype = S.dtype
        self.P = min(int(horizon), lp1 - 1)
        self.MT = _select_move_times(self.P)
        self.M = len(self.MT)
        self._components = components

        # Build aggregate block support mask `(ncv, nmv)` to detect if partial updates break block structure
        block_mask = torch.zeros((self.ncv, self.nmv), dtype=torch.bool, device=self.device)
        by_shape: dict[tuple[int, int], list[tuple[list[int], list[int]]]] = {}
        covered_pairs = 0
        for cvs, mvs in components:
            by_shape.setdefault((len(cvs), len(mvs)), []).append((cvs, mvs))
            covered_pairs += len(cvs) * len(mvs)
            for ci in cvs:
                for mi in mvs:
                    block_mask[ci, mi] = True
        self._block_mask = block_mask
        self._has_off_block = covered_pairs < (self.ncv * self.nmv)

        groups: list[dict[str, Any]] = []
        for (ck, mk), comps in by_shape.items():
            K = len(comps)
            cv_idx = torch.tensor([c for c, _ in comps], dtype=torch.long, device=self.device)  # (K, ck)
            mv_idx = torch.tensor([m for _, m in comps], dtype=torch.long, device=self.device)  # (K, mk)
            mv_flat = mv_idx.reshape(-1)
            cv_flat = cv_idx.reshape(-1)
            S_grp = (
                S[:, : self.P + 1, cv_idx[:, :, None], mv_idx[:, None, :]]
                .permute(0, 2, 1, 3, 4)
                .reshape(self.B * K, self.P + 1, ck, mk)
                .contiguous()
            )
            hv_grp = horizon_vec.repeat_interleave(K) if horizon_vec is not None else None
            ms_grp = (
                move_suppression.repeat_interleave(K)
                if isinstance(move_suppression, torch.Tensor)
                else move_suppression
            )
            integ_grp = integ[:, cv_idx].reshape(self.B * K, ck).contiguous()
            zwr_grp = zone_weight_ratio[:, cv_idx].reshape(self.B * K, ck).contiguous()
            slv_grp = DMCSolver(
                S_grp,
                horizon=self.P,
                horizon_vec=hv_grp,
                move_times=self.MT,
                move_suppression=ms_grp,
                zone_backoff=zone_backoff,
                use_steady_layer=use_steady_layer,
                integ=integ_grp,
                zone_weight_ratio=zwr_grp,
                fast_cuda_f32=fast_cuda_f32,
            )
            if cv_integ_host is not None:
                has_ig_g = any(cv_integ_host[ci] for c_list, _ in comps for ci in c_list)
            else:
                has_ig_g = bool(integ_grp.any().item())
            setattr(slv_grp, "_has_integ_static", has_ig_g)
            if slv_grp._use_cuda_f32_gemm:
                setattr(slv_grp, "_G_ss_f32", slv_grp._G_ss.float())
            if cv_trk_host is not None:
                g_trk = [j for j in range(ck) if any(cv_trk_host[c_list[j]] for c_list, _ in comps)]
                trk_idx_g: Optional[torch.Tensor] = (
                    torch.tensor(g_trk, dtype=torch.long, device=self.device) if len(g_trk) < ck else None
                )
            else:
                trk_idx_g = None
            if cv_zon_host is not None:
                g_zon = [j for j in range(ck) if any(cv_zon_host[c_list[j]] for c_list, _ in comps)]
                has_z_g: Optional[bool] = len(g_zon) > 0
                zon_idx_g: Optional[torch.Tensor] = (
                    torch.tensor(g_zon, dtype=torch.long, device=self.device) if (0 < len(g_zon) < ck) else None
                )
            else:
                has_z_g = None
                zon_idx_g = None
            if cv_zsr_host is not None:
                g_zsr = [j for j in range(ck) if any(cv_zsr_host[c_list[j]] for c_list, _ in comps)]
                has_zsr_g: Optional[bool] = len(g_zsr) > 0
                zsr_idx_g: Optional[torch.Tensor] = (
                    torch.tensor(g_zsr, dtype=torch.long, device=self.device) if (0 < len(g_zsr) < ck) else None
                )
            else:
                has_zsr_g = None
                zsr_idx_g = None
            groups.append(
                {
                    "K": K,
                    "ck": ck,
                    "mk": mk,
                    "cv_idx": cv_idx,
                    "cv_flat": cv_flat,
                    "mv_idx": mv_idx,
                    "mv_flat": mv_flat,
                    "ar_k": torch.arange(K, dtype=torch.long, device=self.device),
                    "has_integ": has_ig_g,
                    "has_zone": has_z_g,
                    "has_zone_sr": has_zsr_g,
                    "trk_c_idx": trk_idx_g,
                    "zon_c_idx": zon_idx_g,
                    "zon_sr_c_idx": zsr_idx_g,
                    "slv": slv_grp,
                }
            )
        self._groups = groups

    def slice_rows(self, row_idx: torch.Tensor) -> "_BlockDiagonalDMCSolver":
        idx = row_idx.to(device=self.device, dtype=torch.long).reshape(-1)
        sub = object.__new__(_BlockDiagonalDMCSolver)
        sub.B = int(idx.numel())
        sub.ncv = self.ncv
        sub.nmv = self.nmv
        sub.device = self.device
        sub.dtype = self.dtype
        sub.P = self.P
        sub.MT = self.MT
        sub.M = self.M
        sub._components = self._components
        sub._block_mask = self._block_mask
        sub._has_off_block = self._has_off_block
        sub_groups: list[dict[str, Any]] = []
        for g in self._groups:
            K = int(g["K"])
            sub_idx = (idx[:, None] * K + g["ar_k"][None, :]).reshape(-1)
            slv_sub = g["slv"].slice_rows(sub_idx)
            setattr(slv_sub, "_has_integ_static", bool(g["has_integ"]))
            if slv_sub._use_cuda_f32_gemm:
                g_ss_f32 = getattr(g["slv"], "_G_ss_f32", None)
                if g_ss_f32 is not None:
                    setattr(slv_sub, "_G_ss_f32", g_ss_f32[sub_idx])
            sub_groups.append({**g, "slv": slv_sub})
        sub._groups = sub_groups
        return sub

    def can_update_rows(self, S_sub: torch.Tensor) -> bool:
        """Return True iff `S_sub` introduces zero new non-zero entries outside existing blocks."""
        if not self._has_off_block:
            return True
        return not bool((S_sub[:, : self.P + 1].abs().amax(dim=(0, 1))[~self._block_mask] > 1e-12).any().item())

    def update_rows(
        self,
        loc_idx: torch.Tensor,
        S_sub: torch.Tensor,
        integ_sub: torch.Tensor,
        zwr_sub: torch.Tensor,
    ) -> None:
        idx = loc_idx.to(device=self.device, dtype=torch.long).reshape(-1)
        B_sub = int(idx.numel())
        if B_sub == 0:
            return
        for g in self._groups:
            K, ck, mk = int(g["K"]), int(g["ck"]), int(g["mk"])
            cv_idx, mv_idx = g["cv_idx"], g["mv_idx"]
            sub_rows = (idx[:, None] * K + g["ar_k"][None, :]).reshape(-1)
            S_g = (
                S_sub[:, : self.P + 1, cv_idx[:, :, None], mv_idx[:, None, :]]
                .permute(0, 2, 1, 3, 4)
                .reshape(B_sub * K, self.P + 1, ck, mk)
                .contiguous()
            )
            integ_g = integ_sub[:, cv_idx].reshape(B_sub * K, ck).contiguous()
            zwr_g = zwr_sub[:, cv_idx].reshape(B_sub * K, ck).contiguous()
            _update_dmc_solver_rows(g["slv"], sub_rows, S_g, integ_g, zwr_g)
            g["has_integ"] = bool(getattr(g["slv"], "_has_integ_static", True))

    @torch.no_grad()
    def solve(
        self,
        y_free: torch.Tensor,
        *,
        y_target: torch.Tensor,
        cv_is_tracked: torch.Tensor,
        cv_is_zone: torch.Tensor,
        cv_priority: torch.Tensor,
        cv_mask: torch.Tensor,
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
        u_lo_rel: torch.Tensor,
        u_hi_rel: torch.Tensor,
        mv_mask: torch.Tensor,
        slew_scale: Any = 1.0,
        full_plan: bool = False,
        has_zone: Optional[bool] = None,
        has_integ: Optional[bool] = None,
        has_zone_sr: Optional[bool] = None,
    ) -> torch.Tensor:
        B, P_in, _ = y_free.shape
        out_shape = (B, self.M, self.nmv) if full_plan else (B, self.nmv)
        X_out = torch.zeros(out_shape, dtype=self.dtype, device=self.device)
        ss_is_tensor = isinstance(slew_scale, torch.Tensor)
        for g in self._groups:
            K, ck, mk = int(g["K"]), int(g["ck"]), int(g["mk"])
            cv_idx, mv_idx, mv_flat = g["cv_idx"], g["mv_idx"], g["mv_flat"]
            if K == 1:
                cv_f = g["cv_flat"]
                yf_g = y_free.index_select(2, cv_f)
                yt_g = y_target.index_select(1, cv_f)
                trk_g = cv_is_tracked.index_select(1, cv_f)
                zon_g = cv_is_zone.index_select(1, cv_f)
                pri_g = cv_priority.index_select(1, cv_f)
                cm_g = cv_mask.index_select(1, cv_f)
                zlo_g = z_lo.index_select(1, cv_f)
                zhi_g = z_hi.index_select(1, cv_f)
                ulo_g = u_lo_rel.index_select(1, mv_flat)
                uhi_g = u_hi_rel.index_select(1, mv_flat)
                mm_g = mv_mask.index_select(1, mv_flat)
                ss_g = slew_scale.index_select(1, mv_flat) if (ss_is_tensor and slew_scale.ndim == 2) else slew_scale
            else:
                yf_g = y_free[:, :, cv_idx].permute(0, 2, 1, 3).reshape(B * K, P_in, ck)
                yt_g = y_target[:, cv_idx].reshape(B * K, ck)
                trk_g = cv_is_tracked[:, cv_idx].reshape(B * K, ck)
                zon_g = cv_is_zone[:, cv_idx].reshape(B * K, ck)
                pri_g = cv_priority[:, cv_idx].reshape(B * K, ck)
                cm_g = cv_mask[:, cv_idx].reshape(B * K, ck)
                zlo_g = z_lo[:, cv_idx].reshape(B * K, ck)
                zhi_g = z_hi[:, cv_idx].reshape(B * K, ck)
                ulo_g = u_lo_rel[:, mv_idx].reshape(B * K, mk)
                uhi_g = u_hi_rel[:, mv_idx].reshape(B * K, mk)
                mm_g = mv_mask[:, mv_idx].reshape(B * K, mk)
                ss_g = slew_scale[:, mv_idx].reshape(B * K, mk) if (ss_is_tensor and slew_scale.ndim == 2) else slew_scale
            ig_g = bool(g["has_integ"]) if has_integ is None else (bool(has_integ) and bool(g["has_integ"]))
            hz_g = g["has_zone"] if g.get("has_zone") is not None else has_zone
            hzsr_g = g["has_zone_sr"] if g.get("has_zone_sr") is not None else has_zone_sr
            X_g = _fast_dmc_solve(
                g["slv"],
                yf_g,
                y_target=yt_g,
                cv_is_tracked=trk_g,
                cv_is_zone=zon_g,
                cv_priority=pri_g,
                cv_mask=cm_g,
                z_lo=zlo_g,
                z_hi=zhi_g,
                u_lo_rel=ulo_g,
                u_hi_rel=uhi_g,
                mv_mask=mm_g,
                slew_scale=ss_g,
                full_plan=full_plan,
                has_zone=hz_g,
                has_integ=ig_g,
                has_zone_sr=hzsr_g,
                trk_c_idx=g.get("trk_c_idx"),
                zon_c_idx=g.get("zon_c_idx"),
                zon_sr_c_idx=g.get("zon_sr_c_idx"),
            )
            if full_plan:
                X_r = X_g.reshape(B, K, self.M, mk).permute(0, 2, 1, 3).reshape(B, self.M, K * mk)
                X_out.index_copy_(2, mv_flat, X_r.to(X_out.dtype))
            else:
                X_r = X_g.reshape(B, K * mk)
                X_out.index_copy_(1, mv_flat, X_r.to(X_out.dtype))
        return X_out


def _find_bipartite_components(S: torch.Tensor) -> Optional[list[tuple[list[int], list[int]]]]:
    """Find connected `(cv_idxs, mv_idxs)` blocks of `S (B, L+1, C, M)`; returns None if fully coupled."""
    C, M = int(S.shape[2]), int(S.shape[3])
    if C <= 1 or M <= 1:
        return None
    adj = (S.abs().amax(dim=(0, 1)) > 1e-12).detach().cpu().tolist()
    vis_c = [False] * C
    vis_m = [False] * M
    comps: list[tuple[list[int], list[int]]] = []
    for c0 in range(C):
        if vis_c[c0]:
            continue
        if not any(adj[c0]):
            vis_c[c0] = True
            continue
        qc = [c0]
        vis_c[c0] = True
        c_list: list[int] = []
        m_list: list[int] = []
        while qc:
            ci = qc.pop()
            c_list.append(ci)
            row = adj[ci]
            for mi in range(M):
                if row[mi] and not vis_m[mi]:
                    vis_m[mi] = True
                    m_list.append(mi)
                    for cj in range(C):
                        if adj[cj][mi] and not vis_c[cj]:
                            vis_c[cj] = True
                            qc.append(cj)
        if c_list and m_list:
            c_list.sort()
            m_list.sort()
            comps.append((c_list, m_list))
    if not comps:
        return None
    if len(comps) == 1 and len(comps[0][0]) == C and len(comps[0][1]) == M:
        return None
    return comps


def _make_dmc_solver(
    S: torch.Tensor,
    *,
    horizon: int,
    horizon_vec: Optional[torch.Tensor],
    move_suppression: Any,
    zone_backoff: float,
    use_steady_layer: bool,
    integ: torch.Tensor,
    zone_weight_ratio: torch.Tensor,
    fast_cuda_f32: bool,
    decompose_blocks: bool,
    cv_trk_host: Optional[list[bool]] = None,
    cv_zon_host: Optional[list[bool]] = None,
    cv_zsr_host: Optional[list[bool]] = None,
    cv_integ_host: Optional[list[bool]] = None,
) -> Any:
    if decompose_blocks:
        comps = _find_bipartite_components(S[:, : int(horizon) + 1])
        if comps is not None:
            return _BlockDiagonalDMCSolver(
                S[:, : int(horizon) + 1],
                comps,
                horizon=horizon,
                horizon_vec=horizon_vec,
                move_suppression=move_suppression,
                zone_backoff=zone_backoff,
                use_steady_layer=use_steady_layer,
                integ=integ,
                zone_weight_ratio=zone_weight_ratio,
                fast_cuda_f32=fast_cuda_f32,
                cv_trk_host=cv_trk_host,
                cv_zon_host=cv_zon_host,
                cv_zsr_host=cv_zsr_host,
                cv_integ_host=cv_integ_host,
            )
    slv = DMCSolver(
        S,
        horizon=horizon,
        horizon_vec=horizon_vec,
        move_suppression=move_suppression,
        zone_backoff=zone_backoff,
        use_steady_layer=use_steady_layer,
        integ=integ,
        zone_weight_ratio=zone_weight_ratio,
        fast_cuda_f32=fast_cuda_f32,
    )
    has_ig = any(cv_integ_host) if cv_integ_host is not None else bool(integ.any().item())
    setattr(slv, "_has_integ_static", has_ig)
    if slv._use_cuda_f32_gemm:
        setattr(slv, "_G_ss_f32", slv._G_ss.float())
    return slv


class AdaptiveCausalOracleM2:
    """Strictly causal adaptive Oracle teacher for M.2 (zero future foresight, training-side ONLY).

    Upgrades over `FastCausalOracle`:
      1. Per-unit segment-change & nonlinearity relinearization (zero cross-unit cadence leakage).
      2. Automatic pathology-aware damping (`move_suppression=2.8` on `long_delay_rhp` / `strong_nonlinear` /
         `multi_fault_stress` batches, eliminating teacher ringing on extreme RHP/dead-time units).
      3. Decoupled fixed-horizon (`aux_horizon=128`) step-response supervision `[S_4, S_16, S_48, S_128]`,
         `keff_local`, and `is_rhp` invariant to batch-neighbor planning horizon expansion (#226).
      4. Scale-consistent DMC query bound to linearization `sr.scale0` metadata (#246).
    """

    PLAN_OFFSETS: tuple[int, ...] = (1, 3, 8, 16, 32)
    PROF_LAGS: tuple[int, ...] = (4, 16, 48, 128)

    def __init__(
        self,
        *,
        horizon: int = 80,
        aux_horizon: int = 128,
        replan_every: int = 2,
        relinearize_every: int = 16,
        calm_sync_every: int = 16,
        move_suppression: float = 0.45,
        nonlinear_move_suppression: float = 1.80,
        damped_move_suppression: float = 2.80,
        mech_move_suppression: float = 0.85,
        unstable_move_suppression: float = 0.20,
        zone_backoff: float = 0.20,
        obs_gain: float = 0.50,
        integ_l1: float = 0.35,
        integ_l2: float = 0.012,
        fast_linear_kernels: bool = True,
        causal_cap_observability: bool = True,
        wired_closed_loop: bool = False,
    ) -> None:
        self.horizon = int(horizon)
        self.aux_horizon = max(max(self.PROF_LAGS), int(aux_horizon))
        self.replan_every = max(1, int(replan_every))
        self.relinearize_every = max(1, int(relinearize_every))
        self.calm_sync_every = max(0, int(calm_sync_every))
        self.move_suppression = float(move_suppression)
        self.nonlinear_move_suppression = float(nonlinear_move_suppression)
        self.damped_move_suppression = float(damped_move_suppression)
        self.mech_move_suppression = float(mech_move_suppression)
        self.unstable_move_suppression = float(unstable_move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.obs_gain = float(obs_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)
        self.fast_linear_kernels = bool(fast_linear_kernels)
        self.causal_cap_observability = bool(causal_cap_observability)
        self.wired_closed_loop = bool(wired_closed_loop)

        self._ex: Optional[ExactLinearNow] = None
        self._is_mech: bool = False
        self._is_nonlinear: bool = False
        self._eff_ms: float = self.move_suppression
        self._eff_h: int = self.horizon
        self._eff_relin_vec: Optional[torch.Tensor] = None
        self._last_relin_k_vec: Optional[torch.Tensor] = None
        self._last_plan_k_vec: Optional[torch.Tensor] = None
        self._sr: Optional[StepResponseModel] = None
        self._solver: Optional[Any] = None
        self._solvers: list[tuple[torch.Tensor, Any]] = []
        self._solver_meta: list[dict[str, Any]] = []
        self._bucket_free: list[dict[str, Any]] = []
        self._eff_h_vec: Optional[torch.Tensor] = None
        self._eff_ms_vec: Optional[torch.Tensor] = None
        self._unstab_u: Optional[torch.Tensor] = None
        self._has_unstab: bool = False
        self._has_no_readback: bool = False
        self._no_readback_u: Optional[torch.Tensor] = None
        self._no_readback_cap_id: int = -1
        self._prev_cap_on: Optional[torch.Tensor] = None
        self._cap_seen_mask: Optional[torch.Tensor] = None
        self._prev_mm_mask: Optional[torch.Tensor] = None
        self._wired_trusted_pub: Optional[torch.Tensor] = None
        self._wired_pi_lin_pub: Optional[torch.Tensor] = None
        self._wired_ycl_ok_pub: Optional[torch.Tensor] = None
        self._prev_wired_pi_pre: Optional[torch.Tensor] = None
        self._prev_wired_inner_pi: Optional[torch.Tensor] = None
        self._prev_wired_fault_sig: Optional[torch.Tensor] = None
        self._wired_step_cache: Optional[tuple[int, torch.Tensor, dict[str, torch.Tensor]]] = None
        self._replan_every_vec: Optional[torch.Tensor] = None
        self._stu_mask_u: Optional[torch.Tensor] = None
        self._stu_dev_replan_tol: float = 0.0
        self._prev_ora_target_u: Optional[torch.Tensor] = None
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
        # Host-side scheduling & static metadata caches (eliminates per-tick `.item()`/`.nonzero()` storms)
        self._has_zone: bool = True
        self._has_integ_batch: bool = True
        self._has_zone_sr: bool = True
        self._trk_c_idx: Optional[torch.Tensor] = None
        self._zon_c_idx: Optional[torch.Tensor] = None
        self._zon_sr_c_idx: Optional[torch.Tensor] = None
        self._cv_trk_host: Optional[list[bool]] = None
        self._cv_zon_host: Optional[list[bool]] = None
        self._cv_zsr_host: Optional[list[bool]] = None
        self._cv_integ_host: Optional[list[bool]] = None
        self._wired_need_calm_host: Optional[list[bool]] = None
        self._unstab_host: list[bool] = []
        self._no_readback_host: Optional[list[bool]] = None
        self._cap_all_narrow: bool = True
        self._seg_k_ref: Optional[torch.Tensor] = None
        self._seg_k_ver: int = -1
        self._seg_k_host: list[list[int]] = []
        self._eff_relin_host: list[int] = []
        self._last_relin_k_host: list[int] = []
        self._last_seg_host: Optional[list[int]] = None
        self._linearized_u_host: list[bool] = []
        self._active_built_u_host: Optional[list[bool]] = None
        self._pending_active_unit_host: Optional[list[bool]] = None
        self._pending_idx_rel_host: Optional[list[int]] = None
        self._last_seg_calm_host: Optional[list[bool]] = None
        self._last_plan_k_host: list[int] = []
        self._replan_every_host: Optional[list[int]] = None
        self._host_sync_relin_k: int = -10**9
        self._host_sync_sr_id: int = -1
        self._fault_event_ticks: frozenset[int] = frozenset()
        self._wired_any_outer: bool = False
        self._wired_all_outer: bool = False
        self._wired_any_delay: bool = False
        self._wired_outer_host: Optional[list[bool]] = None
        self._auth_event_ticks: Optional[frozenset[int]] = None
        self._prev_ra_ref: Optional[torch.Tensor] = None
        self._prev_ra_ver: int = -1
        self._prev_lm_ref: Optional[torch.Tensor] = None
        self._prev_lm_ver: int = -1
        self._wired_can_gain_pi: bool = False
        self._wired_can_lose_pi: bool = False
        self._last_um_ref: Optional[torch.Tensor] = None
        self._last_um_ver: int = -1
        self._last_um_info: Optional[tuple[torch.Tensor, list[bool], bool, bool]] = None
        self._free_stale_host: list[bool] = []

    def reset(self, batch: ProcessBatch) -> None:
        dev = batch.device
        B = batch.n
        self._is_mech = len(batch.mech_groups) > 0
        self._is_nonlinear = self._is_mech
        mech_u = (
            (batch.c["mech"] > 0).to(device=dev, dtype=torch.bool)
            if "mech" in batch.c
            else torch.full((B,), self._is_mech, dtype=torch.bool, device=dev)
        )
        nl_u = mech_u.clone()
        ms_vec = torch.full((B,), float(self.move_suppression), dtype=torch.float32, device=dev)
        ms_vec = torch.where(mech_u, torch.full_like(ms_vec, float(self.mech_move_suppression)), ms_vec)
        fids = getattr(batch, "family_id", None)
        if fids is not None and fids.numel() > 0:
            fids_d = fids.to(device=dev, dtype=torch.long)
            nl_fid = FAMILY_IDS.get("strong_nonlinear", -1)
            rhp_fid = FAMILY_IDS.get("long_delay_rhp", -1)
            mf_fid = FAMILY_IDS.get("multi_fault_stress", -1)
            is_nl_u = (~mech_u) & (fids_d == nl_fid)
            is_mf_u = (~mech_u) & (fids_d == mf_fid)
            is_rhp_u = (~mech_u) & (fids_d == rhp_fid)
            nl_u = nl_u | is_nl_u
            rhp_ms = max(self.damped_move_suppression, 4.80) if batch.ncv >= 24 else self.damped_move_suppression
            ms_vec = torch.where(is_nl_u | is_mf_u, torch.full_like(ms_vec, float(self.nonlinear_move_suppression)), ms_vec)
            ms_vec = torch.where(is_rhp_u, torch.full_like(ms_vec, float(rhp_ms)), ms_vec)
        if "lam" in batch.c and "tint" in batch.c:
            r_u = (batch.c["lam"].float() / batch.c["tint"].float().clamp_min(1.0)) * (batch.c["integ"].float() > 0.5).float()
            unstab_u = (r_u > 0.005).any(dim=-1).to(dev)
        else:
            unstab_u = torch.zeros(B, dtype=torch.bool, device=dev)
        self._unstab_u = unstab_u

        nr_mask = (
            (~batch.cap.expose_obs.to(device=dev, dtype=torch.bool))
            if (self.causal_cap_observability and batch.cap is not None)
            else torch.zeros(B, dtype=torch.bool, device=dev)
        )
        cap_all_narrow_t = (
            batch.cap.narrow_lim.to(device=dev, dtype=torch.bool).all()
            if (self.causal_cap_observability and batch.cap is not None)
            else torch.ones((), dtype=torch.bool, device=dev)
        )

        zon_static = (batch.c["zon"].to(dev) > 0.5) & (batch.c["rowm"].to(dev) > 0.5)
        trk_static = (batch.c["trk"].to(dev) > 0.5) & (batch.c["rowm"].to(dev) > 0.5)
        integ_static = (batch.c["integ"].to(dev) > 0) & (batch.c["prc"].to(dev) > 0)
        has_zone_t = zon_static.any()
        has_integ_t = integ_static.any()
        has_zone_sr_t = (zon_static & (~integ_static)).any()

        ms_vec = torch.where(unstab_u, torch.full_like(ms_vec, float(self.unstable_move_suppression)), ms_vec)
        if self.wired_closed_loop and batch.wiring_spec is not None:
            has_outer_u = (
                (batch.wiring_spec.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
            ).any(dim=-1)
            has_delay_u = (batch.wiring_spec.delay_ticks.to(dev) > 0).any(dim=-1)
            has_zdp_u = (batch.wiring_spec.zero_delta_policy_id.to(dev) == ZERO_DELTA_HOLD_LAST_SENT).any(dim=-1)
            need_wcalm_u = has_outer_u | has_delay_u | has_zdp_u
            has_delay_t = has_delay_u.any()
            ms_outer = torch.full_like(ms_vec, float(self.nonlinear_move_suppression))
            ms_vec = torch.where(has_outer_u & (~unstab_u), torch.maximum(ms_vec, ms_outer), ms_vec)
        else:
            has_outer_u = torch.zeros(B, dtype=torch.bool, device=dev)
            need_wcalm_u = torch.zeros(B, dtype=torch.bool, device=dev)
            has_delay_t = torch.zeros((), dtype=torch.bool, device=dev)

        # Single batched D2H transfer for all reset() scalar/per-unit host flags (0 `.item()` calls!)
        meta_flags = torch.stack(
            (
                unstab_u.any(),
                nr_mask.any(),
                nl_u.any(),
                cap_all_narrow_t,
                has_zone_t,
                has_integ_t,
                has_zone_sr_t,
                has_outer_u.any(),
                has_outer_u.all() if B > 0 else torch.zeros((), dtype=torch.bool, device=dev),
                has_delay_t,
            )
        ).detach().cpu().tolist()
        (
            self._has_unstab,
            self._has_no_readback,
            self._is_nonlinear,
            self._cap_all_narrow,
            self._has_zone,
            self._has_integ_batch,
            self._has_zone_sr,
            self._wired_any_outer,
            self._wired_all_outer,
            self._wired_any_delay,
        ) = (bool(x) for x in meta_flags)
        per_unit_host = torch.stack((unstab_u, nr_mask, nl_u, has_outer_u, need_wcalm_u), dim=0).detach().cpu().tolist()
        self._unstab_host = [bool(x) for x in per_unit_host[0]]
        self._no_readback_host = [bool(x) for x in per_unit_host[1]] if self._has_no_readback else None
        nl_host = [bool(x) for x in per_unit_host[2]]
        self._wired_outer_host = [bool(x) for x in per_unit_host[3]] if self._wired_any_outer else None
        wcalm_list = [bool(x) for x in per_unit_host[4]]
        self._wired_need_calm_host = wcalm_list if any(wcalm_list) else None

        # Static CV compaction indices (tracked CVs / zone CVs / self-regulating zone CVs / integrating CVs)
        cv_flags = torch.stack(
            (
                trk_static.any(dim=0),
                zon_static.any(dim=0),
                (zon_static & (~integ_static)).any(dim=0),
                integ_static.any(dim=0),
            ),
            dim=0,
        ).detach().cpu().tolist()
        ncv_b = int(batch.ncv)
        self._cv_trk_host = [bool(v) for v in cv_flags[0]]
        self._cv_zon_host = [bool(v) for v in cv_flags[1]]
        self._cv_zsr_host = [bool(v) for v in cv_flags[2]]
        self._cv_integ_host = [bool(v) for v in cv_flags[3]]
        trk_cols = [c_i for c_i, v in enumerate(self._cv_trk_host) if v]
        zon_cols = [c_i for c_i, v in enumerate(self._cv_zon_host) if v]
        zsr_cols = [c_i for c_i, v in enumerate(self._cv_zsr_host) if v]
        self._trk_c_idx = (
            torch.tensor(trk_cols, dtype=torch.long, device=dev) if len(trk_cols) < ncv_b else None
        )
        self._zon_c_idx = (
            torch.tensor(zon_cols, dtype=torch.long, device=dev) if (0 < len(zon_cols) < ncv_b) else None
        )
        self._zon_sr_c_idx = (
            torch.tensor(zsr_cols, dtype=torch.long, device=dev) if (0 < len(zsr_cols) < ncv_b) else None
        )

        if self.causal_cap_observability and batch.cap is not None:
            self._no_readback_u = nr_mask if self._has_no_readback else None
            self._no_readback_cap_id = id(batch.cap)
        else:
            self._no_readback_u = None
            self._no_readback_cap_id = -1
        self._prev_cap_on = None
        self._cap_seen_mask = None
        self._prev_mm_mask = None
        self._eff_ms_vec = ms_vec
        self._eff_ms = float(ms_vec.max().detach().cpu().tolist()) if B > 0 else float(self.move_suppression)

        lin_relin = max(self.relinearize_every, 128)
        self._eff_relin_host = [self.relinearize_every if is_nl else lin_relin for is_nl in nl_host]
        self._eff_relin_vec = torch.tensor(self._eff_relin_host, dtype=torch.long, device=dev)
        self._last_relin_k_vec = torch.full((B,), -10**9, dtype=torch.long, device=dev)
        self._last_relin_k_host = [-10**9] * B
        self._last_plan_k_vec = torch.full((B,), -10**9, dtype=torch.long, device=dev)
        self._last_plan_k_host = [-10**9] * B
        self._eff_h_vec = torch.full((B,), self.horizon, dtype=torch.long, device=dev)
        self._eff_h = self.horizon

        # Host mirror of static segment schedule `batch.seg_k`
        self._seg_k_ref = batch.seg_k
        self._seg_k_ver = int(batch.seg_k._version)
        self._seg_k_host = [[int(v) for v in row] for row in batch.seg_k.detach().cpu().tolist()]
        self._last_seg_host = None
        self._linearized_u_host = [False] * B
        self._active_built_u_host = None
        self._pending_active_unit_host = None
        self._pending_idx_rel_host = None
        self._last_seg_calm_host = None
        self._host_sync_relin_k = -10**9
        self._host_sync_sr_id = -1
        self._free_stale_host = [False] * B

        # Host set of exact actuator-fault transition ticks (static on `batch.faults`)
        fticks: set[int] = set()
        fault = batch.faults
        if fault is not None and fault.n_slots > 0:
            is_act_f = fault.active & ((fault.kind == FAULT_STICK) | (fault.kind == FAULT_SLEW_DEGRADE))
            f_arr = torch.stack((is_act_f.to(torch.long), fault.k0.to(torch.long), fault.dur.to(torch.long)), dim=-1).detach().cpu().tolist()
            for row in f_arr:
                for act_i, k0_i, dur_i in row:
                    if act_i:
                        fticks.add(int(k0_i))
                        fticks.add(int(k0_i) + int(dur_i))
        self._fault_event_ticks = frozenset(fticks)

        # Host set of declarative `auth_schedule` transition ticks (when present on wired batch)
        w_sp = batch.wiring_spec
        if w_sp is not None and getattr(w_sp, "auth_schedule", None) is not None:
            sched = w_sp.auth_schedule
            assert sched is not None
            aticks: set[int] = set()
            if sched.n_events > 0:
                a_on = sched.active.any(dim=-1).to(torch.long)
                a_arr = torch.stack((a_on, sched.k0.to(torch.long), sched.dur.to(torch.long)), dim=-1).detach().cpu().tolist()
                for row in a_arr:
                    for act_i, k0_i, dur_i in row:
                        if act_i:
                            aticks.add(int(k0_i))
                            aticks.add(int(k0_i) + int(dur_i))
            self._auth_event_ticks = frozenset(aticks)
        else:
            self._auth_event_ticks = None
        self._prev_ra_ref = None
        self._prev_ra_ver = -1
        self._prev_lm_ref = None
        self._prev_lm_ver = -1
        self._wired_can_gain_pi = False
        self._wired_can_lose_pi = False
        self._last_um_ref = None
        self._last_um_ver = -1
        self._last_um_info = None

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
        self._solvers = []
        self._solver_meta = []
        self._bucket_free = []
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
        self._wired_trusted_pub = None
        self._wired_pi_lin_pub = None
        self._wired_ycl_ok_pub = None
        self._prev_wired_pi_pre = None
        self._prev_wired_inner_pi = None
        self._prev_wired_fault_sig = None
        self._wired_step_cache = None
        self._replan_every_vec = None
        self._replan_every_host = None
        self._stu_mask_u = None
        self._stu_dev_replan_tol = 0.0
        self._prev_ora_target_u = None

    def set_replan_schedule(
        self,
        replan_every_vec: Optional[torch.Tensor],
        *,
        student_mask: Optional[torch.Tensor] = None,
        stu_dev_replan_tol: float = 0.0,
    ) -> None:
        """Configure per-unit replanning intervals (and optional student deviation-triggered replanning)."""
        self._replan_every_vec = replan_every_vec.long().clamp_min(1) if replan_every_vec is not None else None
        self._replan_every_host = (
            [int(v) for v in self._replan_every_vec.detach().cpu().tolist()]
            if self._replan_every_vec is not None
            else None
        )
        self._stu_mask_u = student_mask.bool() if student_mask is not None else None
        self._stu_dev_replan_tol = max(0.0, float(stu_dev_replan_tol))

    def _compute_calm_free(
        self,
        fz_use: ProcessBatch,
        state: SimState,
        k: int,
        P: int,
        *,
        unit_ids: Optional[list[int]] = None,
    ) -> torch.Tensor:
        assert self._ex is not None
        if self.causal_cap_observability and fz_use.cap is not None and (not self._cap_all_narrow):
            ann_act = fz_use.cap.active & fz_use.cap.narrow_lim.to(device=fz_use.cap.active.device, dtype=torch.bool)[:, None]
            cap_pub = fz_use.cap.clone()
            cap_pub.active = ann_act
            fz_use = fz_use.with_cap(cap_pub)
        if self.wired_closed_loop and fz_use.wiring_spec is not None:
            use_fast_wired_calm = (len(fz_use.mech_groups) == 0) and (fz_use.nseg == 1)
            calm_wired_fn = calm_free_response_wired_linear if use_fast_wired_calm else _calm_free_response_exact_steps
            wc_host = self._wired_need_calm_host
            if wc_host is None:
                return self._compute_calm_free_unwired(fz_use, state, k, P)
            if unit_ids is not None:
                sub_wc = [wc_host[u] for u in unit_ids]
            elif fz_use.n == len(wc_host):
                sub_wc = wc_host
            else:
                sub_wc = None
            if sub_wc is not None:
                if all(sub_wc):
                    return calm_wired_fn(fz_use, state, k, P)
                if not any(sub_wc):
                    return self._compute_calm_free_unwired(fz_use, state, k, P)
                dev_w = fz_use.device
                idx_w = torch.tensor([i for i, v in enumerate(sub_wc) if v], dtype=torch.long, device=dev_w)
                idx_u = torch.tensor([i for i, v in enumerate(sub_wc) if not v], dtype=torch.long, device=dev_w)
                y_w = calm_wired_fn(fz_use.select_units(idx_w), _slice_sim_state_m2(state, idx_w), k, P)
                y_u = self._compute_calm_free_unwired(fz_use.select_units(idx_u), _slice_sim_state_m2(state, idx_u), k, P)
                out = torch.empty((fz_use.n, P, fz_use.ncv), dtype=y_w.dtype, device=y_w.device)
                out[idx_w] = y_w
                out[idx_u] = y_u.to(dtype=out.dtype, device=out.device)
                return out
            return calm_wired_fn(fz_use, state, k, P)
        return self._compute_calm_free_unwired(fz_use, state, k, P)

    def _compute_calm_free_unwired(
        self, fz_use: ProcessBatch, state: SimState, k: int, P: int
    ) -> torch.Tensor:
        assert self._ex is not None
        if len(fz_use.mech_groups) > 0:
            is_full = (self._last_relin_k_vec is None) or (fz_use.n == int(self._last_relin_k_vec.shape[0]))
            if is_full:
                if self._ex._mech_ss is None:
                    P0_m = fz_use.params(torch.zeros(fz_use.n, dtype=torch.long, device=fz_use.device))
                    self._ex._mech_ss = self._ex._build_mech_ss(fz_use, state, P0_m)
                return self._ex._mech_free_response_ss(fz_use, state, k, P)
            P0_m = fz_use.params(torch.zeros(fz_use.n, dtype=torch.long, device=fz_use.device))
            old_ss = self._ex._mech_ss
            self._ex._mech_ss = self._ex._build_mech_ss(fz_use, state, P0_m)
            try:
                return self._ex._mech_free_response_ss(fz_use, state, k, P)
            finally:
                self._ex._mech_ss = old_ss
        if self.fast_linear_kernels:
            return fast_calm_free_response_linear(fz_use, state, k, P, self._ex)
        return self._ex._calm_free_response(fz_use, state, k, P)

    def _update_free_response(
        self,
        batch: ProcessBatch,
        fz: Optional[ProcessBatch],
        state: SimState,
        k: int,
        force_calm_mask: Optional[torch.Tensor] = None,
        *,
        active_unit_host: Optional[list[bool]] = None,
        force_calm_host: Optional[list[bool]] = None,
    ) -> list[torch.Tensor]:
        """Propagate per-bucket free responses strictly at each bucket's own horizon `P_g` (#256).

        All calm-sync, invalid-row, and unit-mask decisions are resolved on host metadata so
        steady-state rollout ticks execute with ZERO `.item()` and ZERO `.nonzero()` syncs.
        """
        assert self._sr is not None and self._bucket_free and self._ex is not None
        dev, dt = state.yt.device, state.yt.dtype
        integ_all = self._sr.integ.to(dev)
        fz_use = fz
        out_yfs: list[torch.Tensor] = []

        # Per-row actuator readback permission strictly from public sensing interface `expose_obs` (#304):
        # NEVER peek at `batch.cap.active` (future event schedule), and NEVER let one unit's interface
        # cancel calm-sync or alter free-response updates on an independent neighbor unit!
        no_readback_u: Optional[torch.Tensor] = None
        if self.causal_cap_observability and batch.cap is not None:
            cap_id = id(batch.cap)
            if cap_id != self._no_readback_cap_id:
                nr_mask = ~batch.cap.expose_obs.to(device=dev, dtype=torch.bool)
                nr_list = [bool(x) for x in nr_mask.detach().cpu().tolist()]
                self._has_no_readback = any(nr_list)
                self._no_readback_u = nr_mask if self._has_no_readback else None
                self._no_readback_host = nr_list if self._has_no_readback else None
                self._no_readback_cap_id = cap_id
            no_readback_u = self._no_readback_u
        nr_host = self._no_readback_host

        if force_calm_host is not None:
            fcm_host: Optional[list[bool]] = force_calm_host
        elif force_calm_mask is not None:
            fcm_host = [bool(x) for x in force_calm_mask.detach().cpu().tolist()]
        else:
            fcm_host = None

        wired_track_all: Optional[torch.Tensor] = None
        if self.wired_closed_loop and batch.wiring_spec is not None and state.wiring_state is not None:
            w_sp = batch.wiring_spec
            is_outer_w = (w_sp.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
            has_dly_w = w_sp.delay_ticks.to(dev) > 0
            wired_track_all = torch.where(
                is_outer_w | has_dly_w,
                state.wiring_state.last_sent_target.to(device=dev, dtype=state.xv.dtype),
                state.xv,
            )

        is_calm_tick = (self.calm_sync_every > 0) and (int(k) % self.calm_sync_every == 0)
        ncv_y = int(state.yt.shape[1])

        # Host-side per-bucket schedule pre-plan (0 `.item()`, 0 `.nonzero()`)
        bkt_plans: list[tuple[bool, bool, Optional[list[bool]], Optional[list[bool]], bool]] = []
        calm_req: list[tuple[int, list[int], int]] = []
        for bkt_i, bkt in enumerate(self._bucket_free):
            idx_g: torch.Tensor = bkt["idx"]
            idx_list: list[int] = bkt.get("idx_list") or [int(u) for u in idx_g.detach().cpu().tolist()]
            P_b = int(bkt["P"])
            Bg = len(idx_list)

            if active_unit_host is not None:
                bkt_act = [active_unit_host[u] for u in idx_list]
                if not any(bkt_act):
                    for u in idx_list:
                        self._free_stale_host[u] = True
                    bkt_plans.append((True, False, None, None, False))
                    continue
            else:
                bkt_act = None

            yf_cur = bkt["yf"]
            inv_h: Optional[list[bool]] = bkt.get("inv_rows_host")
            if inv_h is None and bkt.get("invalid_rows") is not None:
                inv_h = [bool(x) for x in bkt["invalid_rows"].detach().cpu().tolist()]
            # Re-sync any previously skipped (stale) unit that just became active again
            if any(self._free_stale_host[u] and (bkt_act is None or bkt_act[i]) for i, u in enumerate(idx_list)):
                inv_h = list(inv_h) if inv_h is not None else [False] * Bg
                for i, u in enumerate(idx_list):
                    if self._free_stale_host[u] and (bkt_act is None or bkt_act[i]):
                        inv_h[i] = True
                        self._free_stale_host[u] = False

            need_init_all = (
                yf_cur is None
                or bkt["prev_u"] is None
                or yf_cur.shape != (Bg, P_b + 1, ncv_y)
                or int(k) != self._last_step_k + 1
            )
            can_calm_list = [not nr_host[u] for u in idx_list] if nr_host is not None else None
            if need_init_all:
                if self.calm_sync_every > 0:
                    rc_list: Optional[list[bool]] = list(can_calm_list) if can_calm_list is not None else [True] * Bg
                elif fcm_host is not None:
                    rc_list = [
                        fcm_host[u] and (True if can_calm_list is None else can_calm_list[i])
                        for i, u in enumerate(idx_list)
                    ]
                else:
                    rc_list = None
            else:
                if is_calm_tick:
                    rc_list = list(can_calm_list) if can_calm_list is not None else [True] * Bg
                elif inv_h is None and fcm_host is None:
                    rc_list = None
                else:
                    rc_list = [
                        (
                            (self.calm_sync_every > 0 and inv_h is not None and inv_h[i])
                            or (fcm_host is not None and fcm_host[u])
                        )
                        and (True if can_calm_list is None else can_calm_list[i])
                        for i, u in enumerate(idx_list)
                    ]
            if bkt_act is not None and rc_list is not None:
                rc_list = [r and a for r, a in zip(rc_list, bkt_act)]
            any_rc = (rc_list is not None) and any(rc_list)
            if not any_rc:
                rc_list = None
            bkt_plans.append((False, need_init_all, rc_list, inv_h, any_rc))
            if any_rc and rc_list is not None:
                glob_list = [idx_list[i] for i, r in enumerate(rc_list) if r]
                calm_req.append((bkt_i, glob_list, P_b))

        batched_calm_by_bkt: dict[int, torch.Tensor] = {}
        if self.wired_closed_loop and len(calm_req) >= 2:
            if fz_use is None:
                fz_use = batch.freeze_at(k)
            p_max_c = max(p_b for _, _, p_b in calm_req)
            all_glob_list = [u for _, gl, _ in calm_req for u in gl]
            if len(all_glob_list) == batch.n and all_glob_list == list(range(batch.n)):
                y_all_c = self._compute_calm_free(fz_use, state, k, p_max_c, unit_ids=all_glob_list)
            else:
                all_glob = torch.tensor(all_glob_list, dtype=torch.long, device=dev)
                y_all_c = self._compute_calm_free(
                    fz_use.select_units(all_glob), _slice_sim_state_m2(state, all_glob), k, p_max_c,
                    unit_ids=all_glob_list,
                )
            off_c = 0
            for bkt_i, gl, p_b in calm_req:
                cnt = len(gl)
                batched_calm_by_bkt[bkt_i] = y_all_c[off_c : off_c + cnt, :p_b]
                off_c += cnt

        for bkt_i, bkt in enumerate(self._bucket_free):
            skip_bkt, need_init_all, rc_list, inv_h, any_rc = bkt_plans[bkt_i]
            idx_g = bkt["idx"]
            idx_list = bkt.get("idx_list") or [int(u) for u in idx_g.detach().cpu().tolist()]
            P = int(bkt["P"])
            Bg = len(idx_list)
            if skip_bkt:
                yf_cur = bkt["yf"]
                if yf_cur is not None and yf_cur.shape == (Bg, P + 1, ncv_y):
                    out_yfs.append(yf_cur[:, 1:])
                else:
                    out_yfs.append(state.yt[idx_g, None, :].expand(Bg, P, ncv_y))
                continue

            yt_g = state.yt[idx_g]
            if wired_track_all is not None:
                xv_g = wired_track_all[idx_g]
            elif no_readback_u is not None:
                nr_g = no_readback_u[idx_g]
                xv_g = torch.where(nr_g[:, None], state.u[idx_g], state.xv[idx_g])
            else:
                xv_g = state.xv[idx_g]
            d_g = state.d[idx_g] if state.d is not None else None
            integ = integ_all[idx_g]
            yf_cur = bkt["yf"]
            all_rc = (rc_list is not None) and all(rc_list)

            if need_init_all:
                if all_rc:
                    if bkt_i in batched_calm_by_bkt:
                        yf_c = batched_calm_by_bkt[bkt_i]
                    else:
                        if fz_use is None:
                            fz_use = batch.freeze_at(k)
                        if bkt.get("is_full_batch_in_order", False):
                            yf_c = self._compute_calm_free(fz_use, state, k, P, unit_ids=idx_list)
                        else:
                            yf_c = self._compute_calm_free(fz_use.select_units(idx_g), _slice_sim_state_m2(state, idx_g), k, P, unit_ids=idx_list)
                    yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                else:
                    yf = yt_g[:, None, :].expand(Bg, P + 1, ncv_y).clone()
                    if any_rc and rc_list is not None:
                        loc_list = [i for i, r in enumerate(rc_list) if r]
                        glob_list = [idx_list[i] for i in loc_list]
                        loc_c = torch.tensor(loc_list, dtype=torch.long, device=dev)
                        if bkt_i in batched_calm_by_bkt:
                            yf.index_copy_(0, loc_c, torch.cat((yt_g[loc_c, None, :], batched_calm_by_bkt[bkt_i]), dim=1))
                        else:
                            if fz_use is None:
                                fz_use = batch.freeze_at(k)
                            if len(glob_list) == batch.n and glob_list == list(range(batch.n)):
                                yf_c = self._compute_calm_free(fz_use, state, k, P, unit_ids=glob_list)
                                yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                            else:
                                glob_c = torch.tensor(glob_list, dtype=torch.long, device=dev)
                                st_sub = _slice_sim_state_m2(state, glob_c)
                                yf_sub = self._compute_calm_free(fz_use.select_units(glob_c), st_sub, k, P, unit_ids=glob_list)
                                yf.index_copy_(0, loc_c, torch.cat((st_sub.yt[:, None, :], yf_sub), dim=1))
                bkt["yf"] = yf
                bkt["prev_u"] = xv_g.clone()
                bkt["prev_d"] = d_g.clone() if d_g is not None else None
                bkt["invalid_rows"] = None
                bkt["inv_rows_host"] = None
                out_yfs.append(yf[:, 1:])
                continue

            if all_rc:
                if bkt_i in batched_calm_by_bkt:
                    yf_c = batched_calm_by_bkt[bkt_i]
                else:
                    if fz_use is None:
                        fz_use = batch.freeze_at(k)
                    if bkt.get("is_full_batch_in_order", False):
                        yf_c = self._compute_calm_free(fz_use, state, k, P, unit_ids=idx_list)
                    else:
                        yf_c = self._compute_calm_free(fz_use.select_units(idx_g), _slice_sim_state_m2(state, idx_g), k, P, unit_ids=idx_list)
                yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                bkt["yf"] = yf
                bkt["prev_u"] = xv_g.clone()
                bkt["prev_d"] = d_g.clone() if d_g is not None else None
                bkt["invalid_rows"] = None
                bkt["inv_rows_host"] = None
                out_yfs.append(yf_c)
                continue

            assert yf_cur is not None
            tail_sr = yf_cur[:, -1:]
            tail_ig = 2.0 * yf_cur[:, -1:] - yf_cur[:, -2:-1]
            tail = torch.where(integ[:, None, :], tail_ig, tail_sr)
            yf = torch.cat((yf_cur[:, 1:], tail), dim=1)
            if bkt["S_sh"] is not None:
                yf = yf + torch.einsum("blij,bj->bli", bkt["S_sh"], xv_g - bkt["prev_u"])
            Sdq_sh = bkt["Sdq_sh"]
            if (
                Sdq_sh is not None
                and d_g is not None
                and bkt["prev_d"] is not None
                and d_g.shape[-1] == Sdq_sh.shape[-1]
            ):
                yf = yf + torch.einsum("blij,bj->bli", Sdq_sh, d_g - bkt["prev_d"])

            innov = yt_g - yf[:, 0]
            t_grid = bkt.get("t_grid")
            if t_grid is None or t_grid.dtype != dt or t_grid.device != dev:
                t_grid = torch.arange(P + 1, dtype=dt, device=dev)[None, :, None]
                bkt["t_grid"] = t_grid
            sr_corr = (self.obs_gain * innov)[:, None, :]
            ig_corr = (self.integ_l1 * innov)[:, None, :] + (self.integ_l2 * innov)[:, None, :] * t_grid
            yf = yf + torch.where(integ[:, None, :], ig_corr, sr_corr)

            if inv_h is not None:
                flat_locs = [i for i, iv in enumerate(inv_h) if iv and not (rc_list is not None and rc_list[i])]
                if flat_locs:
                    loc_f = torch.tensor(flat_locs, dtype=torch.long, device=dev)
                    yf = yf.clone()
                    yf.index_copy_(0, loc_f, yt_g[loc_f, None, :].expand(-1, P + 1, -1))

            if any_rc and rc_list is not None:
                loc_list = [i for i, r in enumerate(rc_list) if r]
                glob_list = [idx_list[i] for i in loc_list]
                loc_c = torch.tensor(loc_list, dtype=torch.long, device=dev)
                if bkt_i in batched_calm_by_bkt:
                    yf = yf.clone()
                    yf.index_copy_(0, loc_c, torch.cat((yt_g[loc_c, None, :], batched_calm_by_bkt[bkt_i]), dim=1))
                else:
                    if fz_use is None:
                        fz_use = batch.freeze_at(k)
                    if len(glob_list) == batch.n and glob_list == list(range(batch.n)):
                        yf_c = self._compute_calm_free(fz_use, state, k, P, unit_ids=glob_list)
                        yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                    else:
                        glob_c = torch.tensor(glob_list, dtype=torch.long, device=dev)
                        st_sub = _slice_sim_state_m2(state, glob_c)
                        yf_sub = self._compute_calm_free(fz_use.select_units(glob_c), st_sub, k, P, unit_ids=glob_list)
                        yf = yf.clone()
                        yf.index_copy_(0, loc_c, torch.cat((st_sub.yt[:, None, :], yf_sub), dim=1))

            bkt["yf"] = yf
            bkt["prev_u"] = xv_g.clone()
            bkt["prev_d"] = d_g.clone() if d_g is not None else None
            bkt["invalid_rows"] = None
            bkt["inv_rows_host"] = None
            out_yfs.append(yf[:, 1:])

        if len(self._bucket_free) == 1:
            self._yf = self._bucket_free[0]["yf"]
        self._prev_u = (
            torch.where(no_readback_u[:, None], state.u, state.xv).clone()
            if no_readback_u is not None
            else state.xv.clone()
        )
        self._prev_d = state.d.clone() if state.d is not None else None
        self._last_step_k = int(k)
        return out_yfs

    def _gather_solver_y_free(self, solver_i: int, y_free_buckets: Sequence[torch.Tensor]) -> torch.Tensor:
        """Assemble `(Bg, P_max, ncv)` free-response tensor for merged MT-grid solver `solver_i` (#266)."""
        meta = self._solver_meta[solver_i]
        direct_bkt = meta["direct_bkt"]
        if direct_bkt is not None:
            return y_free_buckets[direct_bkt]
        ref = y_free_buckets[meta["gather"][0][0]]
        yf_g = ref.new_zeros((meta["Bg"], meta["P_max"], ref.shape[-1]))
        for bkt_i, src_loc, dst_loc, P_bkt in meta["gather"]:
            yf_g[dst_loc, :P_bkt] = y_free_buckets[bkt_i][src_loc]
        return yf_g

    def _rebuild_solver_from_sr(
        self, batch: ProcessBatch, fz_use: Optional[ProcessBatch], state: SimState, k: int
    ) -> None:
        assert self._sr is not None and self._eff_h_vec is not None and self._eff_ms_vec is not None
        sr = self._sr
        dev = batch.device
        max_sr_h = sr.S_pub.shape[1] - 1
        h_list = [min(int(v), max_sr_h) for v in self._eff_h_vec.detach().cpu().tolist()]
        ms_list = [round(float(v), 6) for v in self._eff_ms_vec.detach().cpu().tolist()]
        active_u = self._pending_active_unit_host
        self._pending_active_unit_host = None
        if active_u is not None:
            included_units = [u_i for u_i in range(len(h_list)) if active_u[u_i]]
            self._active_built_u_host = [bool(x) for x in active_u]
        else:
            included_units = list(range(len(h_list)))
            self._active_built_u_host = [True] * len(h_list)

        # 1. Free-response buckets stay strictly grouped by exact integer `P` (#256/#262) so every
        # unit keeps its exact free-response recursion and per-row history across mid-rollout regroups.
        free_buckets_map: dict[int, list[int]] = {}
        for u_i in included_units:
            free_buckets_map.setdefault(h_list[u_i], []).append(u_i)

        old_bkt_by_unit: dict[int, tuple[int, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
        for ob in self._bucket_free:
            if ob.get("yf") is not None and ob.get("prev_u") is not None:
                inv_list: Optional[list[bool]] = ob.get("inv_rows_host")
                if inv_list is None and ob.get("invalid_rows") is not None:
                    inv_list = [bool(x) for x in ob["invalid_rows"].detach().cpu().tolist()]
                ob_idx_list = ob.get("idx_list") or [int(u) for u in ob["idx"].detach().cpu().tolist()]
                for loc_i, u_i in enumerate(ob_idx_list):
                    if inv_list is not None and inv_list[loc_i]:
                        continue
                    old_bkt_by_unit[int(u_i)] = (
                        int(ob["P"]),
                        ob["yf"][loc_i],
                        ob["prev_u"][loc_i],
                        ob["prev_d"][loc_i] if ob.get("prev_d") is not None else None,
                    )

        bucket_free: list[dict[str, Any]] = []
        unit_to_free_loc: dict[int, tuple[int, int, int]] = {}  # u_i -> (bkt_i, loc_i, Pg)
        dt_y = state.yt.dtype
        integ_all = sr.integ.to(dev)
        has_dq = (sr.Sd.shape[-1] + sr.Sq.shape[-1]) > 0
        for bkt_i, (Pg, u_idxs) in enumerate(free_buckets_map.items()):
            idx_g = torch.tensor(u_idxs, dtype=torch.long, device=dev)
            for loc_i, u_i in enumerate(u_idxs):
                unit_to_free_loc[int(u_i)] = (bkt_i, loc_i, Pg)
            S_sh_g = _shift_step_response(sr.S[idx_g, : Pg + 1].to(dev, dt_y), Pg, integ_all[idx_g])
            if has_dq:
                Sdq_g = torch.cat((sr.Sd[idx_g, : Pg + 1], sr.Sq[idx_g, : Pg + 1]), dim=-1).to(dev, dt_y)
                Sdq_sh_g = _shift_step_response(Sdq_g, Pg, integ_all[idx_g])
            else:
                Sdq_sh_g = None
            valid_flags = [
                (int(u_i) in old_bkt_by_unit and old_bkt_by_unit[int(u_i)][0] == Pg) for u_i in u_idxs
            ]
            if all(valid_flags):
                yf_g: Optional[torch.Tensor] = torch.stack([old_bkt_by_unit[int(u_i)][1] for u_i in u_idxs], dim=0)
                pu_g: Optional[torch.Tensor] = torch.stack([old_bkt_by_unit[int(u_i)][2] for u_i in u_idxs], dim=0)
                pd_list = [old_bkt_by_unit[int(u_i)][3] for u_i in u_idxs]
                pd_g: Optional[torch.Tensor] = torch.stack(pd_list, dim=0) if all(v is not None for v in pd_list) else None
                inv_g: Optional[torch.Tensor] = None
                inv_h_g: Optional[list[bool]] = None
            elif any(valid_flags):
                first_ok = next(int(u_i) for u_i, ok in zip(u_idxs, valid_flags) if ok)
                _, ref_yf, ref_pu, ref_pd = old_bkt_by_unit[first_ok]
                Bg = len(u_idxs)
                yf_g = torch.zeros((Bg, Pg + 1, ref_yf.shape[-1]), dtype=ref_yf.dtype, device=ref_yf.device)
                pu_g = torch.zeros((Bg, ref_pu.shape[-1]), dtype=ref_pu.dtype, device=ref_pu.device)
                pd_g = (
                    torch.zeros((Bg, ref_pd.shape[-1]), dtype=ref_pd.dtype, device=ref_pd.device)
                    if ref_pd is not None
                    else None
                )
                for loc_i, (u_i, ok) in enumerate(zip(u_idxs, valid_flags)):
                    if ok:
                        _, yf_u, pu_u, pd_u = old_bkt_by_unit[int(u_i)]
                        yf_g[loc_i] = yf_u
                        pu_g[loc_i] = pu_u
                        if pd_g is not None and pd_u is not None:
                            pd_g[loc_i] = pd_u
                inv_h_g = [not ok for ok in valid_flags]
                inv_g = torch.tensor(inv_h_g, dtype=torch.bool, device=dev)
            else:
                yf_g = pu_g = pd_g = None
                inv_g = None
                inv_h_g = None
            bucket_free.append(
                {
                    "idx": idx_g,
                    "idx_list": list(u_idxs),
                    "is_full_batch_in_order": (len(u_idxs) == batch.n and u_idxs == list(range(batch.n))),
                    "P": Pg,
                    "S_sh": S_sh_g,
                    "Sdq_sh": Sdq_sh_g,
                    "yf": yf_g,
                    "prev_u": pu_g,
                    "prev_d": pd_g,
                    "invalid_rows": inv_g,
                    "inv_rows_host": inv_h_g,
                    "t_grid": torch.arange(Pg + 1, dtype=dt_y, device=dev)[None, :, None],
                }
            )

        # 2. Merge DMCSolvers across units sharing the EXACT same MT decision grid (#266), keeping
        # exact per-unit horizon `horizon_vec` and `move_suppression` with a bounded workspace!
        mt_groups: dict[tuple[int, ...], list[int]] = {}
        for u_i in included_units:
            mt_groups.setdefault(_select_move_times(h_list[u_i]), []).append(u_i)

        solvers: list[tuple[torch.Tensor, DMCSolver]] = []
        solver_meta: list[dict[str, Any]] = []
        t_plan_ar = torch.arange(self._h_plan, device=dev, dtype=torch.long)
        if dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 40 * (1024 ** 3):
            max_ws_bytes = 512 * 1024 * 1024
        else:
            max_ws_bytes = 256 * 1024 * 1024
        ncv_s, nmv_s = int(sr.S_pub.shape[2]), int(sr.S_pub.shape[3])

        for mt_key, mt_units in mt_groups.items():
            mt_sorted = sorted(mt_units, key=lambda u: (h_list[u], u))
            m_len = len(mt_key)
            pos = 0
            while pos < len(mt_sorted):
                end = pos + 1
                while end < len(mt_sorted):
                    cand_pmax = h_list[mt_sorted[end]]
                    cand_bytes = (end - pos + 1) * cand_pmax * ncv_s * m_len * nmv_s * 8
                    if cand_bytes > max_ws_bytes:
                        break
                    end += 1
                u_idxs = mt_sorted[pos:end]
                pos = end

                idx_g = torch.tensor(u_idxs, dtype=torch.long, device=dev)
                h_chunk = [h_list[u] for u in u_idxs]
                ms_chunk = [ms_list[u] for u in u_idxs]
                P_max_g = max(h_chunk)
                hv_g = torch.tensor(h_chunk, dtype=torch.long, device=dev)
                msv_g = (
                    ms_chunk[0]
                    if len(set(ms_chunk)) == 1
                    else torch.tensor(ms_chunk, dtype=torch.float64, device=dev)
                )
                slv_g = _make_dmc_solver(
                    sr.S_pub[idx_g, : P_max_g + 1],
                    horizon=P_max_g,
                    horizon_vec=hv_g,
                    move_suppression=msv_g,
                    zone_backoff=self.zone_backoff,
                    use_steady_layer=True,
                    integ=sr.integ[idx_g],
                    zone_weight_ratio=sr.zone_weight_ratio_pub[idx_g],
                    fast_cuda_f32=True,
                    decompose_blocks=self.wired_closed_loop,
                    cv_trk_host=self._cv_trk_host,
                    cv_zon_host=self._cv_zon_host,
                    cv_zsr_host=self._cv_zsr_host,
                    cv_integ_host=self._cv_integ_host,
                )
                solvers.append((idx_g, slv_g))

                # Build fast gather plan from `bucket_free` into this solver chunk
                by_bkt: dict[int, tuple[list[int], list[int], int]] = {}
                for dst_i, u_i in enumerate(u_idxs):
                    bkt_i, src_i, P_bkt = unit_to_free_loc[int(u_i)]
                    if bkt_i not in by_bkt:
                        by_bkt[bkt_i] = ([], [], P_bkt)
                    by_bkt[bkt_i][0].append(src_i)
                    by_bkt[bkt_i][1].append(dst_i)

                direct_bkt: Optional[int] = None
                if len(by_bkt) == 1:
                    only_bkt, (srcs, dsts, P_bkt) = next(iter(by_bkt.items()))
                    if P_bkt == P_max_g and len(srcs) == len(bucket_free[only_bkt]["idx_list"]) and srcs == dsts:
                        direct_bkt = only_bkt
                gather_specs = [
                    (
                        bkt_i,
                        torch.tensor(srcs, dtype=torch.long, device=dev),
                        torch.tensor(dsts, dtype=torch.long, device=dev),
                        P_bkt,
                    )
                    for bkt_i, (srcs, dsts, P_bkt) in by_bkt.items()
                ]
                mt_t = torch.tensor(tuple(slv_g.MT), device=dev, dtype=torch.long)
                j_idx_g = (torch.searchsorted(mt_t, t_plan_ar, right=True) - 1).clamp_min(0)
                solver_meta.append(
                    {
                        "Bg": len(u_idxs),
                        "idx_list": list(u_idxs),
                        "P_max": P_max_g,
                        "direct_bkt": direct_bkt,
                        "gather": gather_specs,
                        "j_idx": j_idx_g,
                    }
                )

        self._solvers = solvers
        self._solver_meta = solver_meta
        self._bucket_free = bucket_free
        self._solver = solvers[0][1] if solvers else None
        self._S_sh = bucket_free[0]["S_sh"] if bucket_free else None
        self._Sdq_sh = bucket_free[0]["Sdq_sh"] if bucket_free else None
        if self._is_mech and self._ex is not None:
            fz_m = fz_use if fz_use is not None else batch.freeze_at(k)
            P0_m = fz_m.params(torch.zeros(fz_m.n, dtype=torch.long, device=fz_m.device))
            self._ex._mech_ss = self._ex._build_mech_ss(fz_m, state, P0_m)

    def _try_partial_solver_update(
        self, batch: ProcessBatch, state: SimState, idx_rel: torch.Tensor
    ) -> bool:
        """Update ONLY `idx_rel` rows of existing solvers and free-response buckets in-place (0 `.nonzero()`)."""
        if self._sr is None or not self._solvers or not self._bucket_free:
            return False
        sr = self._sr
        dev = batch.device
        idx_rel_host = self._pending_idx_rel_host
        self._pending_idx_rel_host = None
        rel_set = set(idx_rel_host) if idx_rel_host is not None else set(int(u) for u in idx_rel.detach().cpu().tolist())

        # Pre-check block structure compatibility before mutating any solver
        solver_hits: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
        for s_i, (idx_g, slv_g) in enumerate(self._solvers):
            meta_idx = self._solver_meta[s_i].get("idx_list") if s_i < len(self._solver_meta) else None
            idx_list = meta_idx if meta_idx is not None else [int(u) for u in idx_g.detach().cpu().tolist()]
            loc_list = [i for i, u in enumerate(idx_list) if u in rel_set]
            if not loc_list:
                continue
            loc_g = torch.tensor(loc_list, dtype=torch.long, device=dev)
            glob_g = torch.tensor([idx_list[i] for i in loc_list], dtype=torch.long, device=dev)
            if isinstance(slv_g, _BlockDiagonalDMCSolver) and not slv_g.can_update_rows(sr.S_pub[glob_g]):
                return False
            solver_hits.append((slv_g, loc_g, glob_g))

        for slv_g, loc_g, glob_g in solver_hits:
            P_g = int(slv_g.P)
            S_sub = sr.S_pub[glob_g, : P_g + 1]
            integ_sub = sr.integ[glob_g]
            zwr_sub = sr.zone_weight_ratio_pub[glob_g]
            if isinstance(slv_g, _BlockDiagonalDMCSolver):
                slv_g.update_rows(loc_g, S_sub, integ_sub, zwr_sub)
            else:
                _update_dmc_solver_rows(slv_g, loc_g, S_sub, integ_sub, zwr_sub)

        dt_y = state.yt.dtype
        integ_all = sr.integ.to(dev)
        has_dq = (sr.Sd.shape[-1] + sr.Sq.shape[-1]) > 0
        for bkt in self._bucket_free:
            idx_b = bkt["idx"]
            idx_b_list = bkt.get("idx_list") or [int(u) for u in idx_b.detach().cpu().tolist()]
            loc_b_list = [i for i, u in enumerate(idx_b_list) if u in rel_set]
            if not loc_b_list:
                continue
            loc_b = torch.tensor(loc_b_list, dtype=torch.long, device=dev)
            glob_b = torch.tensor([idx_b_list[i] for i in loc_b_list], dtype=torch.long, device=dev)
            Pg = int(bkt["P"])
            S_sh_sub = _shift_step_response(sr.S[glob_b, : Pg + 1].to(dev, dt_y), Pg, integ_all[glob_b])
            bkt["S_sh"].index_copy_(0, loc_b, S_sh_sub)
            if has_dq and bkt["Sdq_sh"] is not None:
                Sdq_sub = torch.cat((sr.Sd[glob_b, : Pg + 1], sr.Sq[glob_b, : Pg + 1]), dim=-1).to(dev, dt_y)
                bkt["Sdq_sh"].index_copy_(0, loc_b, _shift_step_response(Sdq_sub, Pg, integ_all[glob_b]))
        self._S_sh = self._bucket_free[0]["S_sh"]
        self._Sdq_sh = self._bucket_free[0]["Sdq_sh"]
        return True

    def _ensure_linearized_internal(
        self,
        batch: ProcessBatch,
        fz: Optional[ProcessBatch],
        state: SimState,
        k: int,
        build_solver: bool,
        *,
        active_unit_host: Optional[list[bool]] = None,
    ) -> tuple[Optional[ProcessBatch], Optional[torch.Tensor]]:
        dev = batch.device
        B = batch.n
        ki = int(k)
        assert self._eff_relin_vec is not None and self._last_relin_k_vec is not None

        # Guard against external state injection (e.g., `init_expanded_aux_oracle_at_handoff`)
        cur_sr_id = id(self._sr) if self._sr is not None else -1
        if self._last_relin_k != self._host_sync_relin_k or cur_sr_id != self._host_sync_sr_id:
            self._last_relin_k_host = [int(v) for v in self._last_relin_k_vec.detach().cpu().tolist()]
            self._last_seg_host = (
                [int(v) for v in self._last_seg.detach().cpu().tolist()]
                if self._last_seg is not None
                else None
            )
            self._linearized_u_host = [lr > -10**8 for lr in self._last_relin_k_host]
            self._host_sync_relin_k = int(self._last_relin_k)
            self._host_sync_sr_id = cur_sr_id
        if batch.seg_k is not self._seg_k_ref or int(batch.seg_k._version) != self._seg_k_ver:
            self._seg_k_ref = batch.seg_k
            self._seg_k_ver = int(batch.seg_k._version)
            self._seg_k_host = [[int(v) for v in row] for row in batch.seg_k.detach().cpu().tolist()]

        seg_host = _seg_at_host(self._seg_k_host, ki)
        active_u = active_unit_host if active_unit_host is not None else [True] * B
        first_lin = self._sr is None or self._last_seg is None
        wired_mode = self.wired_closed_loop and (batch.wiring_spec is not None)
        tr_pre_pub: Optional[torch.Tensor] = None
        pi_pre_pub: Optional[torch.Tensor] = None
        wired_topo_host = [False] * B
        wired_hard_host = [False] * B
        inner_pi_now: Optional[torch.Tensor] = None
        fault_sig_now: Optional[torch.Tensor] = None
        if wired_mode:
            tr_p0, pi_p0, disp_p0, w_info0 = _wired_port_masks_plant(batch, state, ki, Y_cl=None)
            mp_w = batch.mv_perm
            tr_pre_pub = _permute_mv(tr_p0, mp_w, dim=1)
            pi_pre_pub = _permute_mv(pi_p0, mp_w, dim=1)
            disp_pre_pub = _permute_mv(disp_p0, mp_w, dim=1)
            self._wired_step_cache = (ki, disp_pre_pub, w_info0)
            inner_pi_now = w_info0["inner_pi_active"]
            stk_now, sm_now = w_info0["stick_mv"], w_info0["slew_mult"]
            fault_sig_now = torch.cat((stk_now.to(torch.float32), sm_now.to(torch.float32)), dim=-1)
            if (not first_lin) and self._prev_wired_pi_pre is not None and self._prev_wired_pi_pre.shape == pi_pre_pub.shape:
                may_fault = ki in self._fault_event_ticks
                ws_cur = state.wiring_state
                auth_same = (
                    ws_cur is not None
                    and ws_cur.remote_auth is self._prev_ra_ref
                    and int(ws_cur.remote_auth._version) == self._prev_ra_ver
                    and ws_cur.local_manual is self._prev_lm_ref
                    and int(ws_cur.local_manual._version) == self._prev_lm_ver
                )
                may_auth = self._wired_any_outer and (not auth_same) and (
                    self._auth_event_ticks is None or (ki in self._auth_event_ticks) or (ws_cur is None)
                )
                may_pi_gain = self._wired_can_gain_pi and any(
                    active_u[u] and self._linearized_u_host[u] and (ki - self._last_relin_k_host[u]) >= 16
                    for u in range(B)
                )
                may_pi_lose = self._wired_can_lose_pi and any(
                    active_u[u] and self._linearized_u_host[u] and (ki - self._last_relin_k_host[u]) >= 64
                    for u in range(B)
                )
                if may_fault or may_auth or may_pi_gain or may_pi_lose:
                    unit_since_w = ki - self._last_relin_k_vec
                    wired_hard = torch.zeros(B, dtype=torch.bool, device=dev)
                    if may_auth and self._prev_wired_inner_pi is not None and self._prev_wired_inner_pi.shape == inner_pi_now.shape:
                        wired_hard = wired_hard | (inner_pi_now != self._prev_wired_inner_pi).any(dim=-1)
                    if may_fault and self._prev_wired_fault_sig is not None and self._prev_wired_fault_sig.shape == fault_sig_now.shape:
                        wired_hard = wired_hard | ((fault_sig_now - self._prev_wired_fault_sig).abs() > 1e-4).any(dim=-1)
                    wired_topo = wired_hard
                    if may_pi_gain:
                        wired_pi_gained = (pi_pre_pub & (~self._prev_wired_pi_pre)).any(dim=-1)
                        wired_topo = wired_topo | (wired_pi_gained & (unit_since_w >= 16))
                    if may_pi_lose:
                        wired_pi_lost = ((~pi_pre_pub) & self._prev_wired_pi_pre).any(dim=-1)
                        wired_topo = wired_topo | (wired_pi_lost & (unit_since_w >= 64))
                    wt_h = torch.stack((wired_topo, wired_hard), dim=0).detach().cpu().tolist()
                    wired_topo_host = [bool(wt_h[0][u]) and active_u[u] for u in range(B)]
                    wired_hard_host = [bool(wt_h[1][u]) and active_u[u] for u in range(B)]
                    if may_auth and ws_cur is not None and not any(wired_hard_host):
                        self._prev_ra_ref = ws_cur.remote_auth
                        self._prev_ra_ver = int(ws_cur.remote_auth._version)
                        self._prev_lm_ref = ws_cur.local_manual
                        self._prev_lm_ver = int(ws_cur.local_manual._version)

        unit_seg_trig_host = [False] * B
        unit_need_host = [False] * B
        for u in range(B):
            if not active_u[u]:
                continue
            if first_lin or (not self._linearized_u_host[u]):
                unit_seg_trig_host[u] = True
                unit_need_host[u] = True
            else:
                assert self._last_seg_host is not None
                since_u = ki - self._last_relin_k_host[u]
                seg_trig_u = (seg_host[u] != self._last_seg_host[u]) and (since_u >= 24)
                unit_seg_trig_host[u] = seg_trig_u
                unit_need_host[u] = seg_trig_u or (since_u >= self._eff_relin_host[u]) or wired_topo_host[u]

        need_any_relin = any(unit_need_host)
        need_solver_init = build_solver and (
            self._solver is None
            or (
                self._active_built_u_host is not None
                and any(active_u[u] and (not self._active_built_u_host[u]) for u in range(B))
            )
        )
        if not need_any_relin and not need_solver_init:
            if wired_mode and tr_pre_pub is not None and pi_pre_pub is not None:
                if self._wired_ycl_ok_pub is not None:
                    w_sp = batch.wiring_spec
                    assert w_sp is not None
                    is_o_p = (w_sp.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
                    is_o_pub = _permute_mv(is_o_p, batch.mv_perm, dim=1)
                    self._wired_pi_lin_pub = pi_pre_pub & self._wired_ycl_ok_pub
                    self._wired_trusted_pub = tr_pre_pub & ((~is_o_pub) | self._wired_ycl_ok_pub)
                else:
                    self._wired_pi_lin_pub = pi_pre_pub
                    self._wired_trusted_pub = tr_pre_pub
            self._last_seg_calm_host = None
            return fz, None

        fz_use = fz
        partial_idx_rel: Optional[torch.Tensor] = None
        partial_idx_rel_host: Optional[list[int]] = None
        horizons_unchanged = False
        if need_any_relin:
            assert self._eff_h_vec is not None
            seg = torch.tensor(seg_host, dtype=torch.long, device=dev)
            fz_use = fz if fz is not None else batch.freeze_at(ki)
            eff_h_vec_now = _per_unit_effective_horizon(fz_use, self.horizon, seg=0, margin=40, max_horizon=160)
            if self._has_unstab and self._unstab_u is not None:
                # Keep horizon well-conditioned (a_v^P <= O(30)) for genuine open-loop unstable modes (#275)
                eff_h_vec_now = torch.where(
                    self._unstab_u, eff_h_vec_now.clamp_max(min(40, self.horizon)), eff_h_vec_now
                )
            cur_sr_h = (self._sr.S_pub.shape[1] - 1) if self._sr is not None else -1
            full_relin = all(unit_need_host)
            if full_relin:
                eff_h_max_now = int(eff_h_vec_now.max().item()) if eff_h_vec_now.numel() > 0 else self.horizon
                sr_h_want = max(eff_h_max_now, self.aux_horizon)
                if self.fast_linear_kernels and not self._is_mech:
                    sr = fast_step_responses_linear(
                        fz_use, seg=0, k=0, horizon=sr_h_want, state=state, apply_public_perm=False
                    )
                else:
                    sr = step_responses(
                        fz_use, seg=0, k=0, horizon=sr_h_want, state=state, apply_public_perm=False
                    )
                if wired_mode:
                    sr, tr_pub, pi_pub = linearize_wired_closed_loop_volterra(
                        fz_use, state, ki, sr, apply_public_perm=False
                    )
                    self._wired_trusted_pub = tr_pub
                    self._wired_pi_lin_pub = pi_pub
                    assert pi_pre_pub is not None
                    self._wired_ycl_ok_pub = pi_pub | (~pi_pre_pub)
                    self._prev_wired_pi_pre = pi_pre_pub.clone()
                    self._prev_wired_inner_pi = inner_pi_now.clone() if inner_pi_now is not None else None
                    self._prev_wired_fault_sig = fault_sig_now.clone() if fault_sig_now is not None else None
                self._sr = sr
                self._eff_h_vec = eff_h_vec_now.clone()
                self._eff_h = eff_h_max_now
                self._last_seg = seg.clone()
                self._last_seg_host = list(seg_host)
                self._last_relin_k_vec.fill_(ki)
                self._last_relin_k_host = [ki] * B
                self._linearized_u_host = [True] * B
            else:
                idx_rel_list = [u for u, flg in enumerate(unit_need_host) if flg]
                idx_rel = torch.tensor(idx_rel_list, dtype=torch.long, device=dev)
                eff_h_rel = eff_h_vec_now[idx_rel]
                horizons_unchanged = (not first_lin) and bool(torch.equal(self._eff_h_vec[idx_rel], eff_h_rel))
                partial_idx_rel = idx_rel
                partial_idx_rel_host = idx_rel_list
                sr_h_want = max(cur_sr_h, int(eff_h_rel.max().item()), self.aux_horizon)
                fz_sub = fz_use.select_units(idx_rel)
                st_sub = _slice_sim_state_m2(state, idx_rel)
                if self.fast_linear_kernels and not self._is_mech:
                    sr_sub = fast_step_responses_linear(
                        fz_sub, seg=0, k=0, horizon=sr_h_want, state=st_sub, apply_public_perm=False
                    )
                else:
                    sr_sub = step_responses(
                        fz_sub, seg=0, k=0, horizon=sr_h_want, state=st_sub, apply_public_perm=False
                    )
                if wired_mode:
                    sr_sub, tr_sub, pi_sub = linearize_wired_closed_loop_volterra(
                        fz_sub, st_sub, ki, sr_sub, apply_public_perm=False
                    )
                    assert tr_pre_pub is not None and pi_pre_pub is not None
                    ycl_sub = pi_sub | (~pi_pre_pub[idx_rel])
                    if self._wired_ycl_ok_pub is None:
                        self._wired_ycl_ok_pub = torch.ones_like(pi_pre_pub)
                    self._wired_ycl_ok_pub = self._wired_ycl_ok_pub.clone()
                    self._wired_ycl_ok_pub.index_copy_(0, idx_rel, ycl_sub)
                    w_sp = batch.wiring_spec
                    assert w_sp is not None
                    is_o_p = (w_sp.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
                    is_o_pub = _permute_mv(is_o_p, batch.mv_perm, dim=1)
                    self._wired_pi_lin_pub = pi_pre_pub & self._wired_ycl_ok_pub
                    self._wired_trusted_pub = tr_pre_pub & ((~is_o_pub) | self._wired_ycl_ok_pub)
                    self._wired_trusted_pub.index_copy_(0, idx_rel, tr_sub)
                    self._wired_pi_lin_pub.index_copy_(0, idx_rel, pi_sub)
                    if self._prev_wired_pi_pre is None:
                        self._prev_wired_pi_pre = pi_pre_pub.clone()
                    else:
                        self._prev_wired_pi_pre.index_copy_(0, idx_rel, pi_pre_pub[idx_rel])
                    if inner_pi_now is not None:
                        if self._prev_wired_inner_pi is None:
                            self._prev_wired_inner_pi = inner_pi_now.clone()
                        else:
                            self._prev_wired_inner_pi.index_copy_(0, idx_rel, inner_pi_now[idx_rel])
                    if fault_sig_now is not None:
                        if self._prev_wired_fault_sig is None:
                            self._prev_wired_fault_sig = fault_sig_now.clone()
                        else:
                            self._prev_wired_fault_sig.index_copy_(0, idx_rel, fault_sig_now[idx_rel])
                if self._sr is None:
                    self._sr = _alloc_and_scatter_sr(sr_sub, B, idx_rel)
                else:
                    self._sr = _scatter_step_response_model(self._sr, sr_sub, idx_rel)
                self._eff_h_vec.index_copy_(0, idx_rel, eff_h_rel)
                self._eff_h = int(self._eff_h_vec.max().item())
                if self._last_seg is None:
                    self._last_seg = seg.clone()
                    self._last_seg_host = list(seg_host)
                else:
                    self._last_seg.index_copy_(0, idx_rel, seg[idx_rel])
                    assert self._last_seg_host is not None
                    for u in idx_rel_list:
                        self._last_seg_host[u] = seg_host[u]
                self._last_relin_k_vec.index_fill_(0, idx_rel, ki)
                for u in idx_rel_list:
                    self._last_relin_k_host[u] = ki
                    self._linearized_u_host[u] = True
            if wired_mode and self._prev_wired_pi_pre is not None and inner_pi_now is not None:
                inner_pi_pub = _permute_mv(inner_pi_now, batch.mv_perm, dim=1)
                pi_flags = torch.stack(
                    (
                        (inner_pi_pub & (~self._prev_wired_pi_pre)).any(),
                        self._prev_wired_pi_pre.any(),
                    )
                ).detach().cpu().tolist()
                self._wired_can_gain_pi = bool(pi_flags[0])
                self._wired_can_lose_pi = bool(pi_flags[1])
                ws_cur = state.wiring_state
                if ws_cur is not None:
                    self._prev_ra_ref = ws_cur.remote_auth
                    self._prev_ra_ver = int(ws_cur.remote_auth._version)
                    self._prev_lm_ref = ws_cur.local_manual
                    self._prev_lm_ver = int(ws_cur.local_manual._version)
            self._sr_base_cache = None
            self._last_relin_k = ki
            self._host_sync_relin_k = ki
            self._host_sync_sr_id = id(self._sr) if self._sr is not None else -1

        if build_solver and (need_any_relin or need_solver_init):
            self._pending_idx_rel_host = partial_idx_rel_host
            did_partial = (
                self.wired_closed_loop
                and (not need_solver_init)
                and (not self._is_mech)
                and horizons_unchanged
                and (partial_idx_rel is not None)
                and self._try_partial_solver_update(batch, state, partial_idx_rel)
            )
            self._pending_idx_rel_host = None
            if not did_partial:
                self._pending_active_unit_host = active_unit_host
                self._rebuild_solver_from_sr(batch, fz_use, state, ki)
            if first_lin:
                self._plan_u = None
                self._yf = None
            else:
                inval_host = [unit_seg_trig_host[u] or wired_topo_host[u] for u in range(B)]
                if any(inval_host) and self._last_plan_k_vec is not None:
                    inval_u = torch.tensor(inval_host, dtype=torch.bool, device=dev)
                    self._last_plan_k_vec = torch.where(
                        inval_u,
                        torch.full_like(self._last_plan_k_vec, -10**9),
                        self._last_plan_k_vec,
                    )
                    for u, iv in enumerate(inval_host):
                        if iv:
                            self._last_plan_k_host[u] = -10**9

        calm_trig_host = [unit_seg_trig_host[u] or wired_hard_host[u] for u in range(B)]
        if first_lin or not any(calm_trig_host):
            self._last_seg_calm_host = None
            seg_calm = None
        else:
            self._last_seg_calm_host = calm_trig_host
            seg_calm = torch.tensor(calm_trig_host, dtype=torch.bool, device=dev)
        return fz_use, seg_calm

    @torch.no_grad()
    def ensure_linearized(self, batch: ProcessBatch, state: SimState, k: int) -> None:
        if self._ex is None:
            self.reset(batch)
        self._ensure_linearized_internal(batch, None, state, k, build_solver=False)

    def _observable_cap_bounds(
        self, batch: ProcessBatch, state: SimState, k: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal `(vis_lo, vis_hi, pub_cap_lo, pub_cap_hi)` observable in public `obs[k]` (#286, #292, #329).

        Separates direction visibility (`side_seen` from `mv_sat`) from exact numeric bound visibility
        (`bound_value_known` from `narrow_lim`) so unannounced hidden `cap_lo/cap_hi` NEVER leak into
        causal Oracle actions or 5-step plans when friction/positioner lag separates `ua`, `xv`, and `cap`:
          - Announced (`narrow_lim=True`): public `obs[k]['mv_lo/hi']` reveals exact `(cap_lo, cap_hi)`
            at onset and release (`vis_lo = vis_hi = cap_on & narrow`).
          - Unannounced with readback (`narrow_lim=False, expose_obs=True`): `mv_sat` (from `k > 0`)
            reveals ONLY the saturated side, while the only publicly observed position magnitude is
            realized readback `state.xv` (`obs[k]['mv_achieved']`); hidden `cap_lo/cap_hi` are NEVER read.
          - Unannounced without readback (`narrow_lim=False, expose_obs=False`): zero direct cap
            visibility (`vis_lo = vis_hi = False`).
        """
        assert batch.cap is not None
        cap = batch.cap
        dev = batch.device
        cap_on = cap.active_at(k)
        c_lo_priv = cap.cap_lo.to(device=dev)
        c_hi_priv = cap.cap_hi.to(device=dev)
        if not self.causal_cap_observability:
            return cap_on, cap_on, c_lo_priv, c_hi_priv
        narrow = cap.narrow_lim.to(device=dev, dtype=torch.bool)[:, None]
        expose = cap.expose_obs.to(device=dev, dtype=torch.bool)[:, None]
        vis_ann = cap_on & narrow
        if int(k) > 0 and state.mv_sat is not None:
            mv_sat = state.mv_sat.to(device=dev)
            rb_gate = (~narrow) & expose
            vis_rb_lo = rb_gate & (mv_sat < -0.5)
            vis_rb_hi = rb_gate & (mv_sat > 0.5)
        else:
            vis_rb_lo = torch.zeros_like(cap_on)
            vis_rb_hi = torch.zeros_like(cap_on)
        xv_pub = state.xv.to(device=dev, dtype=c_lo_priv.dtype)
        pub_lo = torch.where(vis_ann, c_lo_priv, xv_pub)
        pub_hi = torch.where(vis_ann, c_hi_priv, xv_pub)
        return (vis_ann | vis_rb_lo), (vis_ann | vis_rb_hi), pub_lo, pub_hi

    def _observable_cap_bounds_mask(
        self, batch: ProcessBatch, state: SimState, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal `(vis_lo, vis_hi)` masks of inner-loop caps observable in public `obs[k]` (#286, #292)."""
        vis_lo, vis_hi, _, _ = self._observable_cap_bounds(batch, state, k)
        return vis_lo, vis_hi

    def _observable_cap_mask(self, batch: ProcessBatch, state: SimState, k: int) -> torch.Tensor:
        """Combined causal visibility mask `vis_lo | vis_hi` of inner-loop caps observable at step `k`."""
        vis_lo, vis_hi = self._observable_cap_bounds_mask(batch, state, k)
        return vis_lo | vis_hi

    @torch.no_grad()
    def query(
        self,
        batch: ProcessBatch,
        state: SimState,
        k: int,
        s_sign_pub: torch.Tensor,
        mv_mask_pub: torch.Tensor,
        *,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(a_can (B, nmv), a_plan_can (B, nmv, 5))` in policy canonical direct-acting frame."""
        if self._ex is None:
            self.reset(batch)
        dev = batch.device
        B = batch.n
        ki = int(k)

        # Early `unit_mask` resolution with object-identity + version caching (0 syncs on constant masks!).
        um_bool: Optional[torch.Tensor] = None
        um_host: Optional[list[bool]] = None
        um_any = True
        um_all = True
        if unit_mask is not None:
            if (
                unit_mask is self._last_um_ref
                and int(unit_mask._version) == self._last_um_ver
                and self._last_um_info is not None
            ):
                um_bool, um_host, um_any, um_all = self._last_um_info
            else:
                um_bool = unit_mask.to(device=dev, dtype=torch.bool)
                um_host = [bool(x) for x in um_bool.detach().cpu().tolist()]
                um_any = any(um_host)
                um_all = all(um_host)
                self._last_um_ref = unit_mask
                self._last_um_ver = int(unit_mask._version)
                self._last_um_info = (um_bool, um_host, um_any, um_all)

        # Fast-exit when ALL units are masked out: ZERO linearization, ZERO free-response, ZERO QP solve!
        if not um_any:
            if self._bucket_free:
                self._free_stale_host = [True] * B
            if self._plan_u is None:
                z_act = torch.zeros((B, batch.nmv), device=dev, dtype=torch.float32)
                z_plan = torch.zeros((B, batch.nmv, len(self.PLAN_OFFSETS)), device=dev, dtype=torch.float32)
                return z_act, z_plan
            mm_pub_t = mv_mask_pub.to(device=dev, dtype=batch.dtype)
            wired_mode = self.wired_closed_loop and (batch.wiring_spec is not None)
            mm_pub_emit = mm_pub_t
            wp_pos_now: Optional[torch.Tensor] = None
            wp_slew_now: Optional[torch.Tensor] = None
            if wired_mode:
                tr_pub_b, _, disp_pub_b = compute_wired_port_trust_mask(batch, state, ki, Y_cl=None)
                if self._wired_trusted_pub is not None:
                    tr_pub_b = self._wired_trusted_pub.to(device=dev, dtype=torch.bool)
                mm_pub_t = mm_pub_t * tr_pub_b.to(device=dev, dtype=batch.dtype)
                mm_pub_emit = mm_pub_t * disp_pub_b.to(device=dev, dtype=batch.dtype)
                w_sp = batch.wiring_spec
                assert w_sp is not None
                ws_now = state.wiring_state if state.wiring_state is not None else init_wiring_state(batch, state)
                is_outer_now = (w_sp.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
                geom_now = compute_write_point_geometry(batch, k=ki, dtype=state.u.dtype)
                wp_slew_now = geom_now["wp_slew_nom_norm"].to(dev, state.u.dtype).clamp_min(1e-12)
                wp_pos_now = torch.where(
                    is_outer_now,
                    ws_now.effective_sp.to(dev, state.u.dtype),
                    ws_now.drive_cmd.to(dev, state.u.dtype),
                )
            mm_plant_b = (unpermute_action(mm_pub_t, batch.mv_perm) if batch.mv_perm is not None else mm_pub_t) > 0.5
            stick_mv, slew_mult = _active_actuator_faults_at(batch, ki)
            ar_b = torch.arange(B, device=dev, dtype=torch.long)
            max_off = self._plan_u.shape[0] - 1
            assert self._last_plan_k_vec is not None
            off_vec = (ki - self._last_plan_k_vec).clamp(0, max_off)
            c = batch.c
            pos_emit = wp_pos_now if (wired_mode and wp_pos_now is not None) else state.u
            slew_eff = wp_slew_now if (wired_mode and wp_slew_now is not None) else (c["slew"] * slew_mult).clamp_min(1e-12)
            mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype) * mm_plant_b.to(batch.dtype)
            u_now = self._plan_u[off_vec, ar_b]
            a_plant_0 = ((u_now - pos_emit) / slew_eff).clamp(-1.0, 1.0) * mvm_eff
            a_pub_0 = permute_action(a_plant_0, batch.mv_perm) if batch.mv_perm is not None else a_plant_0
            s_dev = s_sign_pub.to(device=dev, dtype=torch.float32)
            mm_dev = mm_pub_emit.to(device=dev, dtype=torch.float32)
            a_can_0 = (a_pub_0.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            mm_plan_dev = mm_pub_t.to(device=dev, dtype=torch.float32)
            plan_list = []
            for df in self.PLAN_OFFSETS:
                idx_f = (off_vec + df).clamp_max(max_off)
                u_f = self._plan_u[idx_f, ar_b]
                a_df = ((u_f - pos_emit) / (float(df) * slew_eff)).clamp(-1.0, 1.0) * mvm_eff
                a_df_pub = permute_action(a_df, batch.mv_perm) if batch.mv_perm is not None else a_df
                plan_list.append((a_df_pub.float() * s_dev * mm_plan_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0))
            return a_can_0, torch.stack(plan_list, dim=-1)

        active_host_arg = um_host if (um_host is not None and not um_all) else None
        active_u_full = um_host if um_host is not None else [True] * B

        fz, seg_calm = self._ensure_linearized_internal(
            batch, None, state, ki, build_solver=True, active_unit_host=active_host_arg
        )
        assert self._solver is not None and self._sr is not None and self._last_plan_k_vec is not None

        seg_calm_host = self._last_seg_calm_host
        if self._has_unstab and seg_calm_host is not None:
            calm_host: Optional[list[bool]] = [seg_calm_host[u] or self._unstab_host[u] for u in range(B)]
        elif self._has_unstab:
            calm_host = self._unstab_host
        else:
            calm_host = seg_calm_host

        y_free_buckets = self._update_free_response(
            batch, fz, state, ki, force_calm_mask=seg_calm,
            active_unit_host=active_host_arg, force_calm_host=calm_host,
        )
        replan_thr: Any = (
            self._replan_every_vec.to(dev)
            if (self._replan_every_vec is not None and self._replan_every_vec.shape[0] == B)
            else self.replan_every
        )
        unit_need_solve = (self._plan_u is None) | ((ki - self._last_plan_k_vec) >= replan_thr)
        if self._has_unstab and self._unstab_u is not None:
            unit_need_solve = unit_need_solve | self._unstab_u
        cap_vis_lo: Optional[torch.Tensor] = None
        cap_vis_hi: Optional[torch.Tensor] = None
        cap_pub_lo: Optional[torch.Tensor] = None
        cap_pub_hi: Optional[torch.Tensor] = None
        if batch.cap is not None:
            cap_vis_lo, cap_vis_hi, cap_pub_lo, cap_pub_hi = self._observable_cap_bounds(batch, state, ki)
            cap_sig = torch.stack((cap_vis_lo, cap_vis_hi), dim=-1)
            cap_changed = (
                cap_sig.flatten(1).any(dim=-1)
                if (self._prev_cap_on is None or self._prev_cap_on.shape != cap_sig.shape)
                else (cap_sig != self._prev_cap_on).flatten(1).any(dim=-1)
            )
            self._prev_cap_on = cap_sig
            unit_need_solve = unit_need_solve | cap_changed
        mm_pub_t = mv_mask_pub.to(device=dev, dtype=batch.dtype)
        wired_mode = self.wired_closed_loop and (batch.wiring_spec is not None)
        mm_pub_emit = mm_pub_t
        cached_w_info: Optional[dict[str, torch.Tensor]] = None
        if wired_mode:
            if self._wired_step_cache is not None and self._wired_step_cache[0] == ki:
                disp_pub_b = self._wired_step_cache[1]
                cached_w_info = self._wired_step_cache[2]
            else:
                _, _, disp_pub_b = compute_wired_port_trust_mask(batch, state, ki, Y_cl=None)
            tr_pub_b = (
                self._wired_trusted_pub.to(device=dev, dtype=torch.bool)
                if self._wired_trusted_pub is not None
                else torch.ones((B, batch.nmv), device=dev, dtype=torch.bool)
            )
            mm_pub_t = mm_pub_t * tr_pub_b.to(device=dev, dtype=batch.dtype)
            mm_pub_emit = mm_pub_t * disp_pub_b.to(device=dev, dtype=batch.dtype)
        mm_plant_b = (unpermute_action(mm_pub_t, batch.mv_perm) if batch.mv_perm is not None else mm_pub_t) > 0.5
        if self._prev_mm_mask is not None and self._prev_mm_mask.shape == mm_plant_b.shape:
            mm_changed = (mm_plant_b != self._prev_mm_mask).any(dim=-1)
            unit_need_solve = unit_need_solve | mm_changed
        self._prev_mm_mask = mm_plant_b.clone()

        wp_pos_now = None
        wp_slew_now = None
        is_outer_now: Optional[torch.Tensor] = None
        if wired_mode:
            w_sp = batch.wiring_spec
            assert w_sp is not None
            ws_now = state.wiring_state if state.wiring_state is not None else init_wiring_state(batch, state)
            if cached_w_info is not None:
                is_outer_now = cached_w_info["is_outer"]
                wp_slew_now = cached_w_info["wp_slew_nom"].to(dev, state.u.dtype).clamp_min(1e-12)
            else:
                is_outer_now = (w_sp.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
                geom_now = compute_write_point_geometry(batch, k=ki, dtype=state.u.dtype)
                wp_slew_now = geom_now["wp_slew_nom_norm"].to(dev, state.u.dtype).clamp_min(1e-12)
            wp_pos_now = torch.where(
                is_outer_now,
                ws_now.effective_sp.to(dev, state.u.dtype),
                ws_now.drive_cmd.to(dev, state.u.dtype),
            )

        # Student deviation-triggered replanning when strided DAgger (`replan_every_stu > 1`) is enabled
        if (
            self._stu_dev_replan_tol > 0.0
            and self._stu_mask_u is not None
            and getattr(self, "_prev_ora_target_u", None) is not None
            and self._plan_u is not None
        ):
            pos_chk = wp_pos_now if (wired_mode and wp_pos_now is not None) else state.u
            sl_chk = wp_slew_now if (wired_mode and wp_slew_now is not None) else batch.c["slew"].clamp_min(1e-12)
            dev_u = ((pos_chk - self._prev_ora_target_u).abs() / sl_chk) * (batch.c["mvm"] * mm_plant_b.to(batch.dtype))
            dev_hit = (dev_u.amax(dim=-1) > self._stu_dev_replan_tol) & self._stu_mask_u.to(dev)
            unit_need_solve = unit_need_solve | dev_hit

        if um_bool is not None:
            unit_need_solve = unit_need_solve & um_bool

        # Host-side cadence dispatch:
        #   Case A (all active units due by cadence, e.g. even ticks): 0 `.item()`, 0 `.nonzero()`!
        #   Case B (no active unit due by cadence, e.g. odd ticks): 1 `.item()` check, 0 `.nonzero()`!
        #   Case C (mixed host cadence, e.g. 1 unstable unit on odd ticks): 1 `.item()` extra check, 0 `.nonzero()`!
        rp_host = self._replan_every_host
        cadence_host = [
            active_u_full[u]
            and (
                (self._plan_u is None)
                or ((ki - self._last_plan_k_host[u]) >= (rp_host[u] if (rp_host is not None and len(rp_host) == B) else self.replan_every))
                or (self._has_unstab and self._unstab_host[u])
            )
            for u in range(B)
        ]
        all_active_cadence = all(cadence_host[u] for u in range(B) if active_u_full[u])
        any_active_cadence = any(cadence_host)

        if all_active_cadence:
            do_solve = True
            solve_u_host = list(active_u_full)
        elif not any_active_cadence:
            if bool(unit_need_solve.any().item()):
                solve_u_host = [bool(x) for x in unit_need_solve.detach().cpu().tolist()]
                do_solve = any(solve_u_host)
            else:
                solve_u_host = [False] * B
                do_solve = False
        else:
            # Case C (mixed host cadence, e.g. out-of-phase or unstable unit): check once whether
            # any non-cadence unit triggered cap/mm/dev replan, then slice buckets to exact due rows
            # so out-of-phase units never force 2x solves across the whole batch.
            cad_t = torch.tensor(cadence_host, dtype=torch.bool, device=dev)
            if bool((unit_need_solve & (~cad_t)).any().item()):
                solve_u_host = [bool(x) for x in unit_need_solve.detach().cpu().tolist()]
            else:
                solve_u_host = cadence_host
            do_solve = any(solve_u_host)

        if do_solve:
            if self.wired_closed_loop and fz is None:
                c = batch.c
                t_task = batch.task(batch.seg_at(ki), ki)
            else:
                fz = fz if fz is not None else batch.freeze_at(ki)
                c = fz.c
                t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=dev))
            # Bind free-response & zone coordinates strictly to the cached model's linearization scale0 (#246)!
            scale_ref = self._sr.scale0.to(device=dev, dtype=state.yt.dtype).clamp_min(1e-12)
            tgt = state.target
            z_lo_rel = (t_task["lo"] - tgt) / scale_ref
            z_hi_rel = (t_task["hi"] - tgt) / scale_ref
            if cached_w_info is not None:
                stick_mv = cached_w_info["stick_mv"]
                slew_mult = cached_w_info["slew_mult"].to(dev, batch.dtype)
            elif fz is not None:
                stick_mv, slew_mult = _active_actuator_faults(fz)
            else:
                stick_mv, slew_mult = _active_actuator_faults_at(batch, ki)
            if wired_mode:
                assert wp_pos_now is not None and wp_slew_now is not None and is_outer_now is not None
                if cached_w_info is not None:
                    ulo_eff = cached_w_info["wp_lo_norm"].to(dev, state.u.dtype)
                    uhi_eff = cached_w_info["wp_hi_norm"].to(dev, state.u.dtype)
                else:
                    geom_f = compute_write_point_geometry(fz if fz is not None else batch, k=ki, dtype=state.u.dtype)
                    ulo_eff = geom_f["wp_lo_norm"].to(dev, state.u.dtype)
                    uhi_eff = geom_f["wp_hi_norm"].to(dev, state.u.dtype)
                if (
                    batch.cap is not None
                    and cap_vis_lo is not None
                    and cap_vis_hi is not None
                    and cap_pub_lo is not None
                    and cap_pub_hi is not None
                ):
                    cv_lo_d = cap_vis_lo & (~is_outer_now)
                    cv_hi_d = cap_vis_hi & (~is_outer_now)
                    pub_cap = SimpleNamespace(cap_lo=cap_pub_lo, cap_hi=cap_pub_hi)
                    ulo_eff, uhi_eff, _conflict = command_bounds(ulo_eff, uhi_eff, pub_cap, cv_lo_d, cv_hi_d)
                slew = wp_slew_now
                pos_ref = wp_pos_now
                slew_scale_eff = torch.where(is_outer_now, torch.ones_like(slew_mult), slew_mult)
            else:
                slew = c["slew"].clamp_min(1e-12)
                pos_ref = state.u
                ulo_eff = t_task["ulo"]
                uhi_eff = t_task["uhi"]
                if (
                    batch.cap is not None
                    and cap_vis_lo is not None
                    and cap_vis_hi is not None
                    and cap_pub_lo is not None
                    and cap_pub_hi is not None
                ):
                    pub_cap = SimpleNamespace(cap_lo=cap_pub_lo, cap_hi=cap_pub_hi)
                    ulo_eff, uhi_eff, _conflict = command_bounds(
                        ulo_eff, uhi_eff, pub_cap, cap_vis_lo, cap_vis_hi
                    )
                slew_scale_eff = slew_mult
            u_lo_rel = (ulo_eff - pos_ref) / slew
            u_hi_rel = (uhi_eff - pos_ref) / slew
            mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype) * mm_plant_b.to(batch.dtype)

            plan_new = torch.zeros((self._h_plan, B, batch.nmv), dtype=state.u.dtype, device=dev)
            for s_i, (idx_g, slv_g) in enumerate(self._solvers):
                meta_idx = self._solver_meta[s_i].get("idx_list") if s_i < len(self._solver_meta) else None
                idx_list = meta_idx if meta_idx is not None else [int(u) for u in idx_g.detach().cpu().tolist()]
                loc_list = [i for i, u in enumerate(idx_list) if solve_u_host[u]]
                if not loc_list:
                    continue
                yf_g = self._gather_solver_y_free(s_i, y_free_buckets)
                if len(loc_list) == len(idx_list):
                    idx_s = idx_g
                    slv_use = slv_g
                    yf_use = yf_g
                else:
                    need_loc = torch.tensor(loc_list, dtype=torch.long, device=dev)
                    idx_s = torch.tensor([idx_list[i] for i in loc_list], dtype=torch.long, device=dev)
                    slv_use = slv_g.slice_rows(need_loc)
                    yf_use = yf_g[need_loc]
                y_free_rel_g = (yf_use - tgt[idx_s, None, :]) / scale_ref[idx_s, None, :]
                solve_kw = dict(
                    y_target=torch.zeros_like(tgt[idx_s]),
                    cv_is_tracked=c["trk"][idx_s],
                    cv_is_zone=c["zon"][idx_s],
                    cv_priority=t_task["cvw"][idx_s],
                    cv_mask=c["rowm"][idx_s],
                    z_lo=z_lo_rel[idx_s],
                    z_hi=z_hi_rel[idx_s],
                    u_lo_rel=u_lo_rel[idx_s],
                    u_hi_rel=u_hi_rel[idx_s],
                    mv_mask=mvm_eff[idx_s],
                    slew_scale=slew_scale_eff[idx_s],
                    full_plan=True,
                )
                if self.wired_closed_loop and isinstance(slv_use, DMCSolver):
                    X_g = _fast_dmc_solve(
                        slv_use, y_free_rel_g,
                        has_zone=self._has_zone, has_integ=self._has_integ_batch, has_zone_sr=self._has_zone_sr,
                        trk_c_idx=self._trk_c_idx, zon_c_idx=self._zon_c_idx, zon_sr_c_idx=self._zon_sr_c_idx,
                        **solve_kw,
                    )
                elif isinstance(slv_use, _BlockDiagonalDMCSolver):
                    X_g = slv_use.solve(
                        y_free_rel_g,
                        has_zone=self._has_zone, has_integ=self._has_integ_batch, has_zone_sr=self._has_zone_sr,
                        **solve_kw,
                    )
                else:
                    X_g = slv_use.solve(y_free_rel_g, **solve_kw)
                u_knots_g = torch.minimum(
                    torch.maximum(pos_ref[idx_s, None, :] + X_g * slew[idx_s, None, :], ulo_eff[idx_s, None, :]),
                    uhi_eff[idx_s, None, :],
                )
                j_idx_g = self._solver_meta[s_i]["j_idx"]
                plan_new[:, idx_s, :] = u_knots_g[:, j_idx_g, :].transpose(0, 1).contiguous()

            # Branchless plan & timestamp update (0 `.item()`, 0 `.nonzero()`!)
            k_fill = torch.full_like(self._last_plan_k_vec, ki)
            self._last_plan_k_vec = torch.where(unit_need_solve, k_fill, self._last_plan_k_vec)
            self._plan_u = (
                plan_new
                if self._plan_u is None
                else torch.where(unit_need_solve[None, :, None], plan_new, self._plan_u)
            )
            for u, did_u in enumerate(solve_u_host):
                if did_u:
                    self._last_plan_k_host[u] = ki
            self._last_plan_k = ki
        else:
            if cached_w_info is not None:
                stick_mv = cached_w_info["stick_mv"]
                slew_mult = cached_w_info["slew_mult"].to(dev, batch.dtype)
            else:
                stick_mv, slew_mult = _active_actuator_faults_at(batch, ki)

        if self._plan_u is None:
            z_act = torch.zeros((B, batch.nmv), device=dev, dtype=torch.float32)
            z_plan = torch.zeros((B, batch.nmv, len(self.PLAN_OFFSETS)), device=dev, dtype=torch.float32)
            return z_act, z_plan
        ar_b = torch.arange(B, device=dev, dtype=torch.long)
        max_off = self._plan_u.shape[0] - 1
        off_vec = (ki - self._last_plan_k_vec).clamp(0, max_off)
        c = batch.c
        if wired_mode:
            assert wp_pos_now is not None and wp_slew_now is not None
            pos_emit = wp_pos_now
            slew_eff = wp_slew_now
        else:
            pos_emit = state.u
            slew_eff = (c["slew"] * slew_mult).clamp_min(1e-12)
        mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype) * mm_plant_b.to(batch.dtype)

        u_now = self._plan_u[off_vec, ar_b]
        a_plant_0 = ((u_now - pos_emit) / slew_eff).clamp(-1.0, 1.0) * mvm_eff
        if self._stu_dev_replan_tol > 0.0:
            self._prev_ora_target_u = (pos_emit + a_plant_0 * slew_eff).detach().clone()
        a_pub_0 = permute_action(a_plant_0, batch.mv_perm) if batch.mv_perm is not None else a_plant_0
        s_dev = s_sign_pub.to(device=dev, dtype=torch.float32)
        mm_dev = mm_pub_emit.to(device=dev, dtype=torch.float32)
        a_can_0 = (a_pub_0.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

        mm_plan_dev = mm_pub_t.to(device=dev, dtype=torch.float32)
        plan_list = []
        for df in self.PLAN_OFFSETS:
            idx_f = (off_vec + df).clamp_max(max_off)
            u_f = self._plan_u[idx_f, ar_b]
            a_df = ((u_f - pos_emit) / (float(df) * slew_eff)).clamp(-1.0, 1.0) * mvm_eff
            a_df_pub = permute_action(a_df, batch.mv_perm) if batch.mv_perm is not None else a_df
            plan_list.append((a_df_pub.float() * s_dev * mm_plan_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0))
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

        Uses a fixed canonical supervision horizon `L_ref = min(self.aux_horizon, L_avail)` (default 128)
        completely decoupled from batch-dependent planning horizon expansion (#226). Caches static
        permuted `(g_pub_base, s_prof_base, is_rhp_base)` once per relinearization (~50x faster!)
        and applies live causal `~stick_mv`, `s_sign_pub`, and `mv_mask_pub` per step.
        """
        if self._sr is None:
            return None
        sr = self._sr
        dev = sr.S_pub.device
        sr_id = id(sr)

        if self._sr_base_cache is None or self._sr_base_cache[0] != sr_id:
            L_avail = sr.S_pub.shape[1] - 1
            L_ref = min(self.aux_horizon, L_avail)
            zwr = sr.zone_weight_ratio_pub.float()
            S_bf = (sr.S_pub[:, : L_ref + 1].float() * zwr[:, None, :, None]).clamp(-150.0, 150.0)
            g_local = S_bf[:, L_ref].clamp(-150.0, 150.0)
            S_end = S_bf[:, L_ref]
            early_hi = min(max(2, L_ref), 64)
            s_early_min = (S_bf[:, 1:early_hi] * torch.sign(S_end)[:, None, :, :]).amin(dim=1)
            is_rhp = ((S_end.abs() > 0.15) & (s_early_min < -0.10 * S_end.abs())).float()
            lag_idxs = [min(lag, L_ref) for lag in self.PROF_LAGS]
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
