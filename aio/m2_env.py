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
    _select_move_times,
    effective_horizon,
    step_responses,
)
from hflash.control.oracle import (
    ExactLinearNow,
    _active_actuator_faults,
    _calm_free_response_exact_steps,
    calm_free_response_linear,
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
from hflash.wiring import ROLE_OUTER_PI_SP, compute_write_point_geometry, init_wiring_state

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
def fast_calm_free_response_linear(
    fz: ProcessBatch,
    st: SimState,
    k: int,
    P: int,
    ex_fallback: Optional[ExactLinearNow] = None,
) -> torch.Tensor:
    """Thin delegate to per-row independent cuFFT `hflash.control.oracle.calm_free_response_linear` (#346)."""
    if len(fz.mech_groups) == 0 and P >= 1:
        y_fft = calm_free_response_linear(fz, st, k, P)
        if y_fft is not None:
            return y_fft
        # All linear rows required exact step-by-step fallback (or P < 4); run directly without
        # re-invoking calm_free_response_linear (#346).
        return _calm_free_response_exact_steps(fz, st, k, P)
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


@torch.no_grad()
def _spd_batch_fast(Hm: torch.Tensor, gm: torch.Tensor) -> torch.Tensor:
    """Fast batched SPD solve in FP64 with ill-conditioned jitter fallback."""
    n_var = int(Hm.shape[-1])
    if n_var == 0:
        return gm.new_zeros(gm.shape)
    rhs = gm.unsqueeze(-1)
    if n_var <= 32:
        X0, info = torch.linalg.solve_ex(Hm, rhs)
    else:
        L, info = torch.linalg.cholesky_ex(Hm)
        X0 = torch.cholesky_solve(rhs, L)
    X0 = X0.squeeze(-1)
    bad = (info != 0) | (~torch.isfinite(X0).all(dim=-1))
    if bool(bad.any().item()):
        idx_b = bad.nonzero().flatten()
        Hb = Hm[idx_b].double()
        gb = gm[idx_b].double().unsqueeze(-1)
        reg = 1e-8 * Hb.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1).clamp_min(1.0)
        eye = torch.eye(n_var, dtype=torch.float64, device=Hm.device)[None, :, :]
        Xb = torch.linalg.solve_ex(Hb + reg[:, None, None] * eye, gb)[0].squeeze(-1)
        X0 = X0.clone()
        X0[idx_b] = Xb.to(Hm.dtype)
    return X0.nan_to_num(0.0, 0.0, 0.0)


@torch.no_grad()
def _pdas_box_huber_solve(
    Hn: torch.Tensor,
    gn: torch.Tensor,
    lon: torch.Tensor,
    hin: torch.Tensor,
    mov: torch.Tensor,
    x0: torch.Tensor,
    *,
    Azn: Optional[torch.Tensor] = None,
    zln: Optional[torch.Tensor] = None,
    zhn: Optional[torch.Tensor] = None,
    zfn: Optional[torch.Tensor] = None,
    hzn: Optional[torch.Tensor] = None,
    huber_delta: float = 0.0,
    max_iters: int = 10,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Zero-sequential-linesearch batched active-set Newton solver for box + Huber-zone QP.

    Eliminates the 22-step sequential Python `_qp_linesearch` loop by evaluating the exact
    first-blocking-bound step, 4 projected-arc Newton steps, and preconditioned PGD in a single
    batched matmul, shrinking converged rows every 2 iterations.
    """
    Bn, n_var = gn.shape
    dev, dt = gn.device, gn.dtype
    eye_n = torch.eye(n_var, device=dev, dtype=dt)[None, :, :]
    alphas = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], device=dev, dtype=dt)
    xc_all = torch.minimum(torch.maximum(x0, lon), hin)
    x_unclamped_all = x0.clone()
    has_z = Azn is not None
    active = torch.arange(Bn, device=dev, dtype=torch.long)

    def _batch_obj(idx_a: torch.Tensor, Xc_k: torch.Tensor) -> torch.Tensor:
        Ha, ga = Hn[idx_a], gn[idx_a]
        HX = Ha @ Xc_k
        obj = 0.5 * (Xc_k * HX).sum(dim=1) - (ga[:, :, None] * Xc_k).sum(dim=1)
        if has_z and Azn is not None and zln is not None and zhn is not None and zfn is not None:
            pzk = Azn[idx_a] @ Xc_k
            v_lo = (zln[idx_a][:, :, None] - pzk).clamp_min(0.0)
            v_hi = (pzk - zhn[idx_a][:, :, None]).clamp_min(0.0)
            zv = torch.where(zfn[idx_a][:, :, None], v_lo + v_hi, torch.zeros_like(pzk))
            if huber_delta > 0.0 and hzn is not None:
                hz = hzn[idx_a][:, :, None]
                zp = torch.where(zv <= hz, 0.5 * zv * zv, hz * (zv - 0.5 * hz))
            else:
                zp = 0.5 * zv * zv
            obj = obj + zp.sum(dim=1)
        return obj

    for it in range(max_iters):
        if active.numel() == 0:
            break
        Ha, ga = Hn[active], gn[active]
        loa, hia, mova = lon[active], hin[active], mov[active]
        xc = xc_all[active]
        Hx = (Ha @ xc.unsqueeze(-1)).squeeze(-1)
        Hc, gc, grad = Ha, ga, Hx - ga
        if has_z and Azn is not None and zln is not None and zhn is not None and zfn is not None:
            Aza, zla, zha, zfa = Azn[active], zln[active], zhn[active], zfn[active]
            pz = (Aza @ xc.unsqueeze(-1)).squeeze(-1)
            z_lo_a = (pz < zla) & zfa
            z_hi_a = (pz > zha) & zfa
            z_a = z_lo_a | z_hi_a
            z_t = torch.where(z_lo_a, zla, zha)
            z_s = torch.where(z_lo_a, pz - zla, torch.where(z_hi_a, pz - zha, torch.zeros_like(pz)))
            z_v = z_s.abs()
            if huber_delta > 0.0 and hzn is not None:
                hza = hzn[active]
                # Exact Huber IRLS quadratic majorizer: w_z = min(1, hza / |z_s|) on active zone violations.
                # Matches the exact Huber gradient `w_z * z_s == clamp(z_s, -hza, hza)` everywhere,
                # equals exact semismooth Newton inside |z_s| <= hza, and guarantees monotone descent
                # at alpha=1 even deep inside the linear Huber tail!
                w_z = torch.where(z_v <= hza, torch.ones_like(z_v), hza / z_v.clamp_min(1e-12)) * z_a.to(dt)
                z_d = torch.clamp(z_s, -hza, hza) * z_a.to(dt)
            else:
                w_z = z_a.to(dt)
                z_d = z_s
            Aw = Aza * w_z.sqrt()[:, :, None]
            Hc = Hc + Aw.transpose(1, 2) @ Aw
            gc = gc + (Aza.transpose(1, 2) @ (w_z * z_t).unsqueeze(-1)).squeeze(-1)
            grad = grad + (Aza.transpose(1, 2) @ z_d.unsqueeze(-1)).squeeze(-1)

        # True KKT-consistent active set: lock bounds currently active with outward gradient (or violated on prev step)
        xu_prev = x_unclamped_all[active]
        wall_hi = mova & (xc >= hia - 1e-6) & (grad < 0.0)
        wall_lo = mova & (xc <= loa + 1e-6) & (grad > 0.0)
        out_hi = mova & (xu_prev > hia + 1e-6) & (xc >= hia - 1e-5) & (grad <= 1e-5)
        out_lo = mova & (xu_prev < loa - 1e-6) & (xc <= loa + 1e-5) & (grad >= -1e-5)
        act_hi = wall_hi | out_hi
        act_lo = wall_lo | out_lo
        fix = act_hi | act_lo | (~mova)
        x_fix = torch.where(act_hi, hia, torch.where(act_lo, loa, torch.where(~mova, xc, torch.zeros_like(xc))))
        free = (~fix).to(dt)
        A_sys = Hc * free[:, :, None] * free[:, None, :] + eye_n * fix.to(dt)[:, :, None]
        rhs = torch.where(fix, x_fix, gc - (Hc @ x_fix.unsqueeze(-1)).squeeze(-1))
        x_new = _spd_batch_fast(A_sys, rhs)

        # Vectorized 1-shot 7-candidate parallel descent (zero sequential line search!)
        d_raw = x_new - xc
        step_hi = torch.where(d_raw > 1e-12, (hia - xc).clamp_min(0.0) / d_raw.clamp_min(1e-12), torch.ones_like(d_raw))
        step_lo = torch.where(d_raw < -1e-12, (loa - xc).clamp_max(0.0) / d_raw.clamp_max(-1e-12), torch.ones_like(d_raw))
        a_box = torch.minimum(step_hi, step_lo).amin(-1).clamp(0.0, 1.0)
        x_box = torch.minimum(torch.maximum(xc + a_box[:, None] * d_raw, loa), hia)
        cand_4 = torch.minimum(
            torch.maximum(xc[:, :, None] + d_raw[:, :, None] * alphas[None, None, :], loa[:, :, None]),
            hia[:, :, None],
        )
        hd = Hc.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)
        x_pg = torch.minimum(torch.maximum(xc - grad / hd, loa), hia)
        cands = torch.cat((xc.unsqueeze(-1), cand_4, x_box.unsqueeze(-1), x_pg.unsqueeze(-1)), dim=-1)
        objs = _batch_obj(active, cands)
        best_i = objs.argmin(dim=-1)
        xc_next = torch.gather(cands, 2, best_i[:, None, None].expand(-1, n_var, 1)).squeeze(-1)
        xc_all[active] = xc_next
        x_unclamped_all[active] = x_new

        if it >= 2 and (it % 2 == 0):
            # Shrink active rows based on step size & projected-gradient KKT residual
            pg_hi = mova & (xc_next < hia - 1e-6)
            pg_lo = mova & (xc_next > loa + 1e-6)
            step_small = (xc_next - xc).abs().amax(dim=-1) < tol
            # Only retire rows that took a small step AND have small KKT residual (when step=0 on xc)
            pg_viol = torch.maximum(
                torch.where(pg_hi, (-grad).clamp_min(0.0), torch.zeros_like(grad)),
                torch.where(pg_lo, grad.clamp_min(0.0), torch.zeros_like(grad)),
            ).amax(dim=-1)
            kkt_tol = 1e-4 * (gc.abs().amax(dim=-1) + (hd * xc_next.abs()).amax(dim=-1) + 1.0)
            done_a = step_small & ((pg_viol <= kkt_tol) | (best_i == 0))
            if bool(done_a.any().item()):
                keep = ~done_a
                if not bool(keep.any().item()):
                    break
                active = active[keep]
    return xc_all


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
) -> torch.Tensor:
    """Fast vectorized FP32/FP64 DMC QP solve matching `DMCSolver` objective without sequential line search."""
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
    dt = torch.float64
    if P != slv.P:
        y_free = (
            y_free[:, : slv.P]
            if P > slv.P
            else torch.cat((y_free, y_free[:, -1:].expand(B, slv.P - P, ncv)), dim=1)
        )
    m64 = mv_mask.to(dev, dt)
    trk = (cv_is_tracked > 0.5) & (cv_mask > 0.5)
    zon = (cv_is_zone > 0.5) & (cv_mask > 0.5)
    zwr = slv.zone_weight_ratio.to(dev, dt).clamp_min(1e-6)

    # 1. Steady-state target optimization layer (strictly FP64 to preserve 50x integrating-rate conditioning)
    half_span = 0.5 * (z_hi.to(dev, dt) - z_lo.to(dev, dt)).clamp_min(0.0)
    backoff = torch.minimum(torch.full_like(half_span, slv.zone_backoff) / zwr, 0.2 * half_span) * zon.to(dt)
    zlo_b = torch.where(z_lo.to(dev, dt) > -1e5, z_lo.to(dev, dt) + backoff, z_lo.to(dev, dt))
    zhi_b = torch.where(z_hi.to(dev, dt) < 1e5, z_hi.to(dev, dt) - backoff, z_hi.to(dev, dt))

    if slv.use_steady_layer:
        G = slv._G_ss.to(dt) * m64[:, None, :]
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
        w_trk_s = torch.where(slv.integ & trk, w_trk_s * 50.0, w_trk_s)
        w_trk_s = torch.where(slv.integ & zon, math.sqrt(slv.zone_weight) * zwr * 50.0, w_trk_s)
        w_zon_s = math.sqrt(slv.zone_weight) * zwr * zon.to(dt)
        J_s = w_trk_s[:, :, None] * G
        e_s = w_trk_s * (y_ss_want - y_ss_free)
        H0_s = J_s.transpose(1, 2) @ J_s
        diag_sc = H0_s.diagonal(dim1=1, dim2=2).amax(-1).clamp_min(1.0)
        H0_s = H0_s + torch.diag_embed(1.0 - m64 + 1e-6 * diag_sc[:, None])
        g0_s = (J_s.transpose(1, 2) @ e_s.unsqueeze(-1)).squeeze(-1)
        lo_s = torch.minimum(u_lo_rel.to(dev, dt) * m64, u_hi_rel.to(dev, dt) * m64)
        hi_s = torch.maximum(u_lo_rel.to(dev, dt) * m64, u_hi_rel.to(dev, dt) * m64)
        x_s = _spd_batch_fast(H0_s, g0_s)
        y_ss = y_ss_free + (G @ x_s.unsqueeze(-1)).squeeze(-1)
        zon_sr = zon & (~slv.integ)
        need_s = ((x_s < lo_s - 1e-7) | (x_s > hi_s + 1e-7)).any(-1) | (
            ((y_ss < zlo_b - 1e-7) | (y_ss > zhi_b + 1e-7)) & zon_sr
        ).any(-1)
        if bool(need_s.any().item()):
            idx_s = need_s.nonzero().flatten()
            mov_s = (m64[idx_s] > 0.5) & ((hi_s[idx_s] - lo_s[idx_s]) > 1e-12)
            has_zs = bool(zon_sr[idx_s].any().item())
            if has_zs:
                wzn = w_zon_s[idx_s]
                Az_s = wzn[:, :, None] * G[idx_s]
                zl_s = (zlo_b[idx_s] - y_ss_free[idx_s]) * wzn
                zh_s = (zhi_b[idx_s] - y_ss_free[idx_s]) * wzn
                zf_s = zon_sr[idx_s]
            else:
                Az_s = zl_s = zh_s = zf_s = None
            xc_s = _pdas_box_huber_solve(
                H0_s[idx_s], g0_s[idx_s], lo_s[idx_s], hi_s[idx_s], mov_s, x_s[idx_s],
                Azn=Az_s, zln=zl_s, zhn=zh_s, zfn=zf_s, huber_delta=0.0, max_iters=12, tol=1e-6,
            )
            x_c = torch.minimum(torch.maximum(x_s, lo_s), hi_s).index_copy(0, idx_s, xc_s)
            y_reach = y_ss_free + (G @ x_c.unsqueeze(-1)).squeeze(-1)
            constrained = need_s[:, None]
            tgt_eff = torch.where(constrained & trk & (~slv.integ), y_reach, y_target.to(dev, dt))
            zlo_eff = torch.where(constrained & zon_sr, torch.minimum(zlo_b, y_reach), zlo_b)
            zhi_eff = torch.where(constrained & zon_sr, torch.maximum(zhi_b, y_reach), zhi_b)
        else:
            tgt_eff, zlo_eff, zhi_eff = y_target.to(dev, dt), zlo_b, zhi_b
    else:
        tgt_eff, zlo_eff, zhi_eff = y_target.to(dev, dt), zlo_b, zhi_b

    # 2. Dynamic QP assembly (fast FP32 Huber-IRLS PDAS on float32 solvers; FP64 steady_targets already secured conditioning!)
    dt_q = torch.float32 if slv._use_cuda_f32_gemm else torch.float64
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
    n_var = slv.M * slv.nmv
    A_X_q = slv._A_X_f32 if (dt_q == torch.float32 and slv._A_X_f32 is not None) else slv._A_X.to(dt_q)
    A_w = (A_X_q * wt_full[:, :, :, None]).reshape(B, slv.P * ncv, n_var)
    E_w = (wt_full * err_free).reshape(B, slv.P * ncv, 1)
    H_track = A_w.transpose(1, 2) @ A_w
    g_track = (A_w.transpose(1, 2) @ E_w).squeeze(-1)
    m_q = m64.to(dt_q)

    has_zone = bool(zon.any().item())
    if has_zone:
        zwr_q = zwr.to(dt_q)
        if slv._has_var_horizon and slv._zl_idx_b is not None and slv._zdt_sqrt_b is not None and slv._zl_valid_b is not None:
            ar_b = torch.arange(B, device=dev, dtype=torch.long)[:, None]
            yz_free = y_free[ar_b, slv._zl_idx_b, :].to(dt_q)
            zdt_s = slv._zdt_sqrt_b.to(dt_q)
            nz_use = slv._nz
            wz_grid = math.sqrt(slv.zone_weight) * zdt_s[:, :, None] * (zwr_q * zon.to(dt_q))[:, None, :]
            zon_flat = (zon[:, None, :] & slv._zl_valid_b[:, :, None]).reshape(B, -1)
            hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[:, :, None].expand(B, nz_use, ncv).reshape(B, -1)
        else:
            yz_free = y_free[:, [t - 1 for t in slv.ZL], :].to(dt_q)
            zdt_s = slv._ZDT_sqrt.to(dt_q)
            nz_use = len(slv.ZL)
            wz_grid = math.sqrt(slv.zone_weight) * zdt_s[None, :, None] * (zwr_q * zon.to(dt_q))[:, None, :]
            zon_flat = zon[:, None, :].expand(B, nz_use, ncv).reshape(B, -1)
            hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[None, :, None].expand(B, nz_use, ncv).reshape(B, -1)
        Az_X_q = slv._Az_X_f32 if (dt_q == torch.float32 and slv._Az_X_f32 is not None) else slv._Az_X.to(dt_q)
        Az = (Az_X_q * wz_grid[:, :, :, None]).reshape(B, nz_use * ncv, n_var)
        H_for_scale = H_track + 0.1 * (Az.transpose(1, 2) @ Az)
        zlo_g = ((zlo_eff.to(dt_q)[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
        zhi_g = ((zhi_eff.to(dt_q)[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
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
    if has_zone and Az is not None and zlo_g is not None and zhi_g is not None and zon_flat is not None:
        pz = (Az @ X.unsqueeze(-1)).squeeze(-1)
        need = need | (((pz < zlo_g) | (pz > zhi_g)) & zon_flat).any(-1)

    if bool(need.any().item()):
        idx_n = need.nonzero().flatten()
        mov = (m_q[idx_n] > 0.5).repeat(1, slv.M) & ((hi[idx_n] - lo[idx_n]) > 1e-9)
        xc = _pdas_box_huber_solve(
            H[idx_n], g[idx_n], lo[idx_n], hi[idx_n], mov, X[idx_n],
            Azn=(Az[idx_n] if (has_zone and Az is not None) else None),
            zln=(zlo_g[idx_n] if (has_zone and zlo_g is not None) else None),
            zhn=(zhi_g[idx_n] if (has_zone and zhi_g is not None) else None),
            zfn=(zon_flat[idx_n] if (has_zone and zon_flat is not None) else None),
            hzn=(hz_thresh[idx_n] if (has_zone and hz_thresh is not None) else None),
            huber_delta=slv.huber_delta,
            max_iters=10,
            tol=(1e-4 if dt_q == torch.float32 else 1e-5),
        )
        X = X.clone()
        X[idx_n] = xc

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
        for cvs, mvs in components:
            by_shape.setdefault((len(cvs), len(mvs)), []).append((cvs, mvs))
            for ci in cvs:
                for mi in mvs:
                    block_mask[ci, mi] = True
        self._block_mask = block_mask

        groups: list[dict[str, Any]] = []
        for (ck, mk), comps in by_shape.items():
            K = len(comps)
            cv_idx = torch.tensor([c for c, _ in comps], dtype=torch.long, device=self.device)  # (K, ck)
            mv_idx = torch.tensor([m for _, m in comps], dtype=torch.long, device=self.device)  # (K, mk)
            mv_flat = mv_idx.reshape(-1)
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
            groups.append(
                {
                    "K": K,
                    "ck": ck,
                    "mk": mk,
                    "cv_idx": cv_idx,
                    "mv_idx": mv_idx,
                    "mv_flat": mv_flat,
                    "ar_k": torch.arange(K, dtype=torch.long, device=self.device),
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
        sub_groups: list[dict[str, Any]] = []
        for g in self._groups:
            K = int(g["K"])
            sub_idx = (idx[:, None] * K + g["ar_k"][None, :]).reshape(-1)
            sub_groups.append({**g, "slv": g["slv"].slice_rows(sub_idx)})
        sub._groups = sub_groups
        return sub

    def can_update_rows(self, S_sub: torch.Tensor) -> bool:
        """Return True iff `S_sub` introduces zero new non-zero entries outside existing blocks."""
        off_mask = ~self._block_mask
        if not bool(off_mask.any().item()):
            return True
        return not bool((S_sub[:, : self.P + 1].abs().amax(dim=(0, 1))[off_mask] > 1e-12).any().item())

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
    ) -> torch.Tensor:
        B, P_in, _ = y_free.shape
        out_shape = (B, self.M, self.nmv) if full_plan else (B, self.nmv)
        X_out = torch.zeros(out_shape, dtype=self.dtype, device=self.device)
        ss_is_tensor = isinstance(slew_scale, torch.Tensor)
        for g in self._groups:
            K, ck, mk = int(g["K"]), int(g["ck"]), int(g["mk"])
            cv_idx, mv_idx, mv_flat = g["cv_idx"], g["mv_idx"], g["mv_flat"]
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
            )
    return DMCSolver(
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
        self._has_unstab = bool(unstab_u.any().item())
        if self.causal_cap_observability and batch.cap is not None:
            nr_mask = ~batch.cap.expose_obs.to(device=dev, dtype=torch.bool)
            self._has_no_readback = bool(nr_mask.any().item())
            self._no_readback_u = nr_mask if self._has_no_readback else None
            self._no_readback_cap_id = id(batch.cap)
        else:
            self._has_no_readback = False
            self._no_readback_u = None
            self._no_readback_cap_id = -1
        self._prev_cap_on = None
        self._cap_seen_mask = None
        self._prev_mm_mask = None
        ms_vec = torch.where(unstab_u, torch.full_like(ms_vec, float(self.unstable_move_suppression)), ms_vec)
        if self.wired_closed_loop and batch.wiring_spec is not None:
            has_outer_u = (
                (batch.wiring_spec.role_id.to(dev) == ROLE_OUTER_PI_SP) & (batch.c["mvm"].to(dev) > 0.5)
            ).any(dim=-1)
            ms_outer = torch.full_like(ms_vec, float(self.nonlinear_move_suppression))
            ms_vec = torch.where(has_outer_u & (~unstab_u), torch.maximum(ms_vec, ms_outer), ms_vec)
        self._is_nonlinear = bool(nl_u.any().item())
        self._eff_ms_vec = ms_vec
        self._eff_ms = float(ms_vec.max().item()) if B > 0 else float(self.move_suppression)

        self._eff_relin_vec = torch.where(
            nl_u,
            torch.full((B,), self.relinearize_every, dtype=torch.long, device=dev),
            torch.full((B,), max(self.relinearize_every, 128), dtype=torch.long, device=dev),
        )
        self._last_relin_k_vec = torch.full((B,), -10**9, dtype=torch.long, device=dev)
        self._last_plan_k_vec = torch.full((B,), -10**9, dtype=torch.long, device=dev)
        self._eff_h_vec = torch.full((B,), self.horizon, dtype=torch.long, device=dev)
        self._eff_h = self.horizon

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
        self._stu_mask_u = student_mask.bool() if student_mask is not None else None
        self._stu_dev_replan_tol = max(0.0, float(stu_dev_replan_tol))

    def _compute_calm_free(
        self, fz_use: ProcessBatch, state: SimState, k: int, P: int
    ) -> torch.Tensor:
        assert self._ex is not None
        if self.causal_cap_observability and fz_use.cap is not None:
            ann_act = fz_use.cap.active & fz_use.cap.narrow_lim.to(device=fz_use.cap.active.device, dtype=torch.bool)[:, None]
            if not bool(torch.equal(ann_act, fz_use.cap.active)):
                cap_pub = fz_use.cap.clone()
                cap_pub.active = ann_act
                fz_use = fz_use.with_cap(cap_pub)
        if self.wired_closed_loop and fz_use.wiring_spec is not None:
            dev_w = fz_use.device
            w_sp = fz_use.wiring_spec
            has_outer_u = ((w_sp.role_id.to(dev_w) == ROLE_OUTER_PI_SP) & (fz_use.c["mvm"].to(dev_w) > 0.5)).any(dim=-1)
            ws_cur = getattr(state, "wiring_state", None)
            if ws_cur is not None:
                has_outer_u = has_outer_u | ws_cur.has_in_flight_mask.to(dev_w).any(dim=-1)
            use_fast_wired_calm = (len(fz_use.mech_groups) == 0) and (fz_use.nseg == 1)
            calm_wired_fn = calm_free_response_wired_linear if use_fast_wired_calm else _calm_free_response_exact_steps
            if bool(has_outer_u.all().item()):
                return calm_wired_fn(fz_use, state, k, P)
            if bool(has_outer_u.any().item()):
                idx_w = has_outer_u.nonzero().flatten()
                idx_u = (~has_outer_u).nonzero().flatten()
                y_w = calm_wired_fn(fz_use.select_units(idx_w), _slice_sim_state_m2(state, idx_w), k, P)
                y_u = self._compute_calm_free_unwired(fz_use.select_units(idx_u), _slice_sim_state_m2(state, idx_u), k, P)
                out = torch.empty((fz_use.n, P, fz_use.ncv), dtype=y_w.dtype, device=y_w.device)
                out[idx_w] = y_w
                out[idx_u] = y_u.to(dtype=out.dtype, device=out.device)
                return out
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
    ) -> list[torch.Tensor]:
        """Propagate per-bucket free responses strictly at each bucket's own horizon `P_g` (#256)."""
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
                self._has_no_readback = bool(nr_mask.any().item())
                self._no_readback_u = nr_mask if self._has_no_readback else None
                self._no_readback_cap_id = cap_id
            no_readback_u = self._no_readback_u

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

        batched_calm_by_bkt: dict[int, torch.Tensor] = {}
        if self.wired_closed_loop and len(self._bucket_free) > 1:
            calm_req: list[tuple[int, torch.Tensor, int]] = []
            for bkt_i, bkt in enumerate(self._bucket_free):
                idx_g = bkt["idx"]
                P_b = int(bkt["P"])
                Bg = int(idx_g.numel())
                can_calm_g = (~no_readback_u[idx_g]) if no_readback_u is not None else torch.ones(Bg, dtype=torch.bool, device=dev)
                yf_cur = bkt["yf"]
                inv_rows = bkt.get("invalid_rows")
                need_init_all = (
                    yf_cur is None
                    or bkt["prev_u"] is None
                    or yf_cur.shape != (Bg, P_b + 1, state.yt.shape[1])
                    or k != self._last_step_k + 1
                )
                if need_init_all:
                    if self.calm_sync_every > 0:
                        rc_g = can_calm_g
                    elif force_calm_mask is not None:
                        rc_g = force_calm_mask.to(dev)[idx_g] & can_calm_g
                    else:
                        rc_g = torch.zeros(Bg, dtype=torch.bool, device=dev)
                else:
                    rc_g = torch.zeros(Bg, dtype=torch.bool, device=dev)
                    if self.calm_sync_every > 0:
                        if k % self.calm_sync_every == 0:
                            rc_g.fill_(True)
                        if inv_rows is not None:
                            rc_g = rc_g | inv_rows
                    if force_calm_mask is not None:
                        rc_g = rc_g | force_calm_mask.to(dev)[idx_g]
                    rc_g = rc_g & can_calm_g
                if bool(rc_g.any().item()):
                    glob_c = idx_g if bool(rc_g.all().item()) else idx_g[rc_g.nonzero().flatten()]
                    calm_req.append((bkt_i, glob_c, P_b))
            if len(calm_req) >= 2:
                if fz_use is None:
                    fz_use = batch.freeze_at(k)
                p_max_c = max(p_b for _, _, p_b in calm_req)
                all_glob = torch.cat([g for _, g, _ in calm_req], dim=0)
                if int(all_glob.numel()) == batch.n and bool(torch.equal(all_glob, torch.arange(batch.n, device=dev, dtype=torch.long))):
                    y_all_c = self._compute_calm_free(fz_use, state, k, p_max_c)
                else:
                    y_all_c = self._compute_calm_free(fz_use.select_units(all_glob), _slice_sim_state_m2(state, all_glob), k, p_max_c)
                off_c = 0
                for bkt_i, glob_c, p_b in calm_req:
                    cnt = int(glob_c.numel())
                    batched_calm_by_bkt[bkt_i] = y_all_c[off_c : off_c + cnt, :p_b]
                    off_c += cnt

        for bkt_i, bkt in enumerate(self._bucket_free):
            idx_g: torch.Tensor = bkt["idx"]
            P: int = int(bkt["P"])
            Bg = int(idx_g.numel())
            yt_g = state.yt[idx_g]
            if wired_track_all is not None:
                can_calm_g = (~no_readback_u[idx_g]) if no_readback_u is not None else torch.ones(Bg, dtype=torch.bool, device=dev)
                xv_g = wired_track_all[idx_g]
            elif no_readback_u is not None:
                nr_g = no_readback_u[idx_g]
                can_calm_g = ~nr_g
                xv_g = torch.where(nr_g[:, None], state.u[idx_g], state.xv[idx_g])
            else:
                nr_g = None
                can_calm_g = torch.ones(Bg, dtype=torch.bool, device=dev)
                xv_g = state.xv[idx_g]
            d_g = state.d[idx_g] if state.d is not None else None
            integ = integ_all[idx_g]
            yf_cur: Optional[torch.Tensor] = bkt["yf"]
            inv_rows: Optional[torch.Tensor] = bkt.get("invalid_rows")

            need_init_all = (
                yf_cur is None
                or bkt["prev_u"] is None
                or yf_cur.shape != (Bg, P + 1, yt_g.shape[1])
                or k != self._last_step_k + 1
            )
            if need_init_all:
                if self.calm_sync_every > 0:
                    init_calm = can_calm_g
                elif force_calm_mask is not None:
                    init_calm = force_calm_mask.to(dev)[idx_g] & can_calm_g
                else:
                    init_calm = torch.zeros(Bg, dtype=torch.bool, device=dev)

                if bool(init_calm.all().item()):
                    if bkt_i in batched_calm_by_bkt:
                        yf_c = batched_calm_by_bkt[bkt_i]
                    else:
                        if fz_use is None:
                            fz_use = batch.freeze_at(k)
                        if Bg == batch.n:
                            yf_c = self._compute_calm_free(fz_use, state, k, P)
                        else:
                            yf_c = self._compute_calm_free(fz_use.select_units(idx_g), _slice_sim_state_m2(state, idx_g), k, P)
                    yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                else:
                    yf = yt_g[:, None, :].expand(Bg, P + 1, yt_g.shape[1]).clone()
                    if bool(init_calm.any().item()):
                        loc_c = init_calm.nonzero().flatten()
                        glob_c = idx_g[loc_c]
                        if bkt_i in batched_calm_by_bkt:
                            yf.index_copy_(0, loc_c, torch.cat((yt_g[loc_c, None, :], batched_calm_by_bkt[bkt_i]), dim=1))
                        else:
                            if fz_use is None:
                                fz_use = batch.freeze_at(k)
                            if glob_c.numel() == batch.n:
                                yf_c = self._compute_calm_free(fz_use, state, k, P)
                                yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                            else:
                                st_sub = _slice_sim_state_m2(state, glob_c)
                                yf_sub = self._compute_calm_free(fz_use.select_units(glob_c), st_sub, k, P)
                                yf.index_copy_(0, loc_c, torch.cat((st_sub.yt[:, None, :], yf_sub), dim=1))
                bkt["yf"] = yf
                bkt["prev_u"] = xv_g.clone()
                bkt["prev_d"] = d_g.clone() if d_g is not None else None
                bkt["invalid_rows"] = None
                out_yfs.append(yf[:, 1:])
                continue

            # Build per-row calm-sync & flat-reset masks BEFORE choosing fast full-bucket vs subset path (#304)
            fcm_g = force_calm_mask.to(dev)[idx_g] if force_calm_mask is not None else None
            row_calm = torch.zeros(Bg, dtype=torch.bool, device=dev)
            if self.calm_sync_every > 0:
                if k % self.calm_sync_every == 0:
                    row_calm.fill_(True)
                if inv_rows is not None:
                    row_calm = row_calm | inv_rows
            if fcm_g is not None:
                row_calm = row_calm | fcm_g
            row_calm = row_calm & can_calm_g

            if bool(row_calm.all().item()):
                if bkt_i in batched_calm_by_bkt:
                    yf_c = batched_calm_by_bkt[bkt_i]
                else:
                    if fz_use is None:
                        fz_use = batch.freeze_at(k)
                    if Bg == batch.n:
                        yf_c = self._compute_calm_free(fz_use, state, k, P)
                    else:
                        yf_c = self._compute_calm_free(fz_use.select_units(idx_g), _slice_sim_state_m2(state, idx_g), k, P)
                yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                bkt["yf"] = yf
                bkt["prev_u"] = xv_g.clone()
                bkt["prev_d"] = d_g.clone() if d_g is not None else None
                bkt["invalid_rows"] = None
                out_yfs.append(yf_c)
                continue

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
            t_grid = torch.arange(P + 1, dtype=dt, device=dev)[None, :, None]
            sr_corr = (self.obs_gain * innov)[:, None, :]
            ig_corr = (self.integ_l1 * innov)[:, None, :] + (self.integ_l2 * innov)[:, None, :] * t_grid
            yf = yf + torch.where(integ[:, None, :], ig_corr, sr_corr)

            flat_g = (inv_rows & (~row_calm)) if inv_rows is not None else None
            if flat_g is not None and bool(flat_g.any().item()):
                loc_f = flat_g.nonzero().flatten()
                yf = yf.clone()
                yf.index_copy_(0, loc_f, yt_g[loc_f, None, :].expand(-1, P + 1, -1))

            if bool(row_calm.any().item()):
                loc_c = row_calm.nonzero().flatten()
                glob_c = idx_g[loc_c]
                if bkt_i in batched_calm_by_bkt:
                    yf = yf.clone()
                    yf.index_copy_(0, loc_c, torch.cat((yt_g[loc_c, None, :], batched_calm_by_bkt[bkt_i]), dim=1))
                else:
                    if fz_use is None:
                        fz_use = batch.freeze_at(k)
                    if glob_c.numel() == batch.n:
                        yf_c = self._compute_calm_free(fz_use, state, k, P)
                        yf = torch.cat((yt_g[:, None, :], yf_c), dim=1)
                    else:
                        st_sub = _slice_sim_state_m2(state, glob_c)
                        yf_sub = self._compute_calm_free(fz_use.select_units(glob_c), st_sub, k, P)
                        yf = yf.clone()
                        yf.index_copy_(0, loc_c, torch.cat((st_sub.yt[:, None, :], yf_sub), dim=1))

            bkt["yf"] = yf
            bkt["prev_u"] = xv_g.clone()
            bkt["prev_d"] = d_g.clone() if d_g is not None else None
            bkt["invalid_rows"] = None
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

        # 1. Free-response buckets stay strictly grouped by exact integer `P` (#256/#262) so every
        # unit keeps its exact free-response recursion and per-row history across mid-rollout regroups.
        free_buckets_map: dict[int, list[int]] = {}
        for u_i, h_u in enumerate(h_list):
            free_buckets_map.setdefault(h_u, []).append(u_i)

        old_bkt_by_unit: dict[int, tuple[int, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
        for ob in self._bucket_free:
            if ob.get("yf") is not None and ob.get("prev_u") is not None:
                inv_ob: Optional[torch.Tensor] = ob.get("invalid_rows")
                inv_list = inv_ob.detach().cpu().tolist() if inv_ob is not None else None
                for loc_i, u_i in enumerate(ob["idx"].detach().cpu().tolist()):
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
                inv_g = torch.tensor([not ok for ok in valid_flags], dtype=torch.bool, device=dev)
            else:
                yf_g = pu_g = pd_g = None
                inv_g = None
            bucket_free.append(
                {
                    "idx": idx_g,
                    "P": Pg,
                    "S_sh": S_sh_g,
                    "Sdq_sh": Sdq_sh_g,
                    "yf": yf_g,
                    "prev_u": pu_g,
                    "prev_d": pd_g,
                    "invalid_rows": inv_g,
                }
            )

        # 2. Merge DMCSolvers across units sharing the EXACT same MT decision grid (#266), keeping
        # exact per-unit horizon `horizon_vec` and `move_suppression` with a bounded 64 MiB A_X workspace!
        mt_groups: dict[tuple[int, ...], list[int]] = {}
        for u_i, h_u in enumerate(h_list):
            mt_groups.setdefault(_select_move_times(h_u), []).append(u_i)

        solvers: list[tuple[torch.Tensor, DMCSolver]] = []
        solver_meta: list[dict[str, Any]] = []
        t_plan_ar = torch.arange(self._h_plan, device=dev, dtype=torch.long)
        # Scale A_X workspace budget on high-VRAM GPUs (>=40 GB) / large-RAM hosts so 48x20 B=32 merges cleanly
        # into 1 batched solve instead of shattering into 6 tiny serial chunks!
        if dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= 40 * (1024 ** 3):
            max_ws_bytes = 512 * 1024 * 1024
        else:
            max_ws_bytes = 256 * 1024 * 1024
        ncv_s, nmv_s = int(sr.S_pub.shape[2]), int(sr.S_pub.shape[3])

        for mt_key, mt_units in mt_groups.items():
            # Sort units by horizon inside each MT group so workspace chunks minimize P_max padding!
            mt_sorted = sorted(mt_units, key=lambda u: (h_list[u], u))
            m_len = len(mt_key)
            pos = 0
            while pos < len(mt_sorted):
                # Greedily grow chunk while keeping `chunk_len * P_max * ncv * M * nmv * 8 <= 64 MiB`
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
                    if P_bkt == P_max_g and len(srcs) == int(bucket_free[only_bkt]["idx"].numel()) and srcs == dsts:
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
                        "P_max": P_max_g,
                        "direct_bkt": direct_bkt,
                        "gather": gather_specs,
                        "j_idx": j_idx_g,
                    }
                )

        self._solvers = solvers
        self._solver_meta = solver_meta
        self._bucket_free = bucket_free
        self._solver = solvers[0][1]
        self._S_sh = bucket_free[0]["S_sh"]
        self._Sdq_sh = bucket_free[0]["Sdq_sh"]
        if self._is_mech and self._ex is not None:
            fz_m = fz_use if fz_use is not None else batch.freeze_at(k)
            P0_m = fz_m.params(torch.zeros(fz_m.n, dtype=torch.long, device=fz_m.device))
            self._ex._mech_ss = self._ex._build_mech_ss(fz_m, state, P0_m)

    def _try_partial_solver_update(
        self, batch: ProcessBatch, state: SimState, idx_rel: torch.Tensor
    ) -> bool:
        """Update ONLY `idx_rel` rows of existing solvers and free-response buckets in-place."""
        if self._sr is None or not self._solvers or not self._bucket_free:
            return False
        sr = self._sr
        dev = batch.device
        rel_mask = torch.zeros(batch.n, dtype=torch.bool, device=dev)
        rel_mask[idx_rel.to(dev)] = True

        # Pre-check block structure compatibility before mutating any solver
        solver_hits: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
        for idx_g, slv_g in self._solvers:
            hit_g = rel_mask[idx_g]
            if not bool(hit_g.any().item()):
                continue
            loc_g = hit_g.nonzero().flatten()
            glob_g = idx_g[loc_g]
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
            hit_b = rel_mask[idx_b]
            if not bool(hit_b.any().item()):
                continue
            loc_b = hit_b.nonzero().flatten()
            glob_b = idx_b[loc_b]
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
        self, batch: ProcessBatch, fz: Optional[ProcessBatch], state: SimState, k: int, build_solver: bool
    ) -> tuple[Optional[ProcessBatch], Optional[torch.Tensor]]:
        dev = batch.device
        B = batch.n
        assert self._eff_relin_vec is not None and self._last_relin_k_vec is not None
        seg = batch.seg_at(k)
        first_lin = self._sr is None or self._last_seg is None
        wired_mode = self.wired_closed_loop and (batch.wiring_spec is not None)
        tr_pre_pub: Optional[torch.Tensor] = None
        pi_pre_pub: Optional[torch.Tensor] = None
        wired_topo_changed = torch.zeros(B, dtype=torch.bool, device=dev)
        wired_hard_changed = torch.zeros(B, dtype=torch.bool, device=dev)
        inner_pi_now: Optional[torch.Tensor] = None
        fault_sig_now: Optional[torch.Tensor] = None
        if wired_mode:
            tr_p0, pi_p0, disp_p0, w_info0 = _wired_port_masks_plant(batch, state, k, Y_cl=None)
            mp_w = batch.mv_perm
            tr_pre_pub = _permute_mv(tr_p0, mp_w, dim=1)
            pi_pre_pub = _permute_mv(pi_p0, mp_w, dim=1)
            disp_pre_pub = _permute_mv(disp_p0, mp_w, dim=1)
            self._wired_step_cache = (int(k), disp_pre_pub, w_info0)
            inner_pi_now = w_info0["inner_pi_active"]
            stk_now, sm_now = w_info0["stick_mv"], w_info0["slew_mult"]
            fault_sig_now = torch.cat((stk_now.to(torch.float32), sm_now.to(torch.float32)), dim=-1)
            if (not first_lin) and self._prev_wired_pi_pre is not None and self._prev_wired_pi_pre.shape == pi_pre_pub.shape:
                unit_since_w = int(k) - self._last_relin_k_vec
                wired_hard = torch.zeros(B, dtype=torch.bool, device=dev)
                if self._prev_wired_inner_pi is not None and self._prev_wired_inner_pi.shape == inner_pi_now.shape:
                    wired_hard = wired_hard | (inner_pi_now != self._prev_wired_inner_pi).any(dim=-1)
                if self._prev_wired_fault_sig is not None and self._prev_wired_fault_sig.shape == fault_sig_now.shape:
                    wired_hard = wired_hard | ((fault_sig_now - self._prev_wired_fault_sig).abs() > 1e-4).any(dim=-1)
                wired_hard_changed = wired_hard
                # Immediate relinearization on structural inner-PI/fault change; bounded cooldown on transient
                # slew/rail toggles (untrusted ports are already masked out immediately via `trusted_pub`).
                wired_pi_gained = (pi_pre_pub & (~self._prev_wired_pi_pre)).any(dim=-1)
                wired_pi_lost = ((~pi_pre_pub) & self._prev_wired_pi_pre).any(dim=-1)
                wired_topo_changed = wired_hard | (wired_pi_gained & (unit_since_w >= 16)) | (wired_pi_lost & (unit_since_w >= 64))

        if first_lin:
            unit_seg_trig = torch.ones(B, dtype=torch.bool, device=dev)
            unit_need = torch.ones(B, dtype=torch.bool, device=dev)
        else:
            assert self._last_seg is not None
            unit_seg_changed = seg != self._last_seg
            unit_since = int(k) - self._last_relin_k_vec
            unit_seg_trig = unit_seg_changed & (unit_since >= 24)
            unit_need = unit_seg_trig | (unit_since >= self._eff_relin_vec) | wired_topo_changed

        need_any_relin = bool(unit_need.any().item())
        need_solver_init = build_solver and (self._solver is None)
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
            return fz, None

        fz_use = fz
        partial_idx_rel: Optional[torch.Tensor] = None
        horizons_unchanged = False
        if need_any_relin:
            assert self._eff_h_vec is not None
            fz_use = fz if fz is not None else batch.freeze_at(k)
            eff_h_vec_now = _per_unit_effective_horizon(fz_use, self.horizon, seg=0, margin=40, max_horizon=160)
            if self._has_unstab and self._unstab_u is not None:
                # Keep horizon well-conditioned (a_v^P <= O(30)) for genuine open-loop unstable modes (#275)
                eff_h_vec_now = torch.where(
                    self._unstab_u, eff_h_vec_now.clamp_max(min(40, self.horizon)), eff_h_vec_now
                )
            cur_sr_h = (self._sr.S_pub.shape[1] - 1) if self._sr is not None else -1
            full_relin = first_lin or bool(unit_need.all().item())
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
                        fz_use, state, k, sr, apply_public_perm=False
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
                self._last_relin_k_vec.fill_(int(k))
            else:
                assert self._sr is not None and self._last_seg is not None
                idx_rel = unit_need.nonzero().flatten()
                eff_h_rel = eff_h_vec_now[idx_rel]
                horizons_unchanged = bool(torch.equal(self._eff_h_vec[idx_rel], eff_h_rel))
                partial_idx_rel = idx_rel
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
                        fz_sub, st_sub, k, sr_sub, apply_public_perm=False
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
                self._sr = _scatter_step_response_model(self._sr, sr_sub, idx_rel)
                self._eff_h_vec.index_copy_(0, idx_rel, eff_h_rel)
                self._eff_h = int(self._eff_h_vec.max().item())
                self._last_seg.index_copy_(0, idx_rel, seg[idx_rel])
                self._last_relin_k_vec.index_fill_(0, idx_rel, int(k))
            self._sr_base_cache = None
            self._last_relin_k = int(k)

        if build_solver and (need_any_relin or need_solver_init):
            did_partial = (
                self.wired_closed_loop
                and (not need_solver_init)
                and (not self._is_mech)
                and horizons_unchanged
                and (partial_idx_rel is not None)
                and self._try_partial_solver_update(batch, state, partial_idx_rel)
            )
            if not did_partial:
                self._rebuild_solver_from_sr(batch, fz_use, state, k)
            if first_lin:
                self._plan_u = None
                self._yf = None
            elif bool((unit_seg_trig | wired_topo_changed).any().item()) and self._last_plan_k_vec is not None:
                # Only invalidate replan schedule for units whose segment or inner-PI topology changed!
                inval_u = unit_seg_trig | wired_topo_changed
                self._last_plan_k_vec = torch.where(
                    inval_u,
                    torch.full_like(self._last_plan_k_vec, -10**9),
                    self._last_plan_k_vec,
                )
        calm_trig = unit_seg_trig | wired_hard_changed
        seg_calm = None if first_lin else (calm_trig if bool(calm_trig.any().item()) else None)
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
        fz, seg_calm = self._ensure_linearized_internal(batch, None, state, k, build_solver=True)
        assert self._solver is not None and self._sr is not None and self._last_plan_k_vec is not None

        calm_mask = seg_calm
        if self._has_unstab and self._unstab_u is not None:
            calm_mask = self._unstab_u if calm_mask is None else (calm_mask | self._unstab_u)
        y_free_buckets = self._update_free_response(batch, fz, state, k, force_calm_mask=calm_mask)
        replan_thr: Any = (
            self._replan_every_vec.to(dev)
            if (self._replan_every_vec is not None and self._replan_every_vec.shape[0] == batch.n)
            else self.replan_every
        )
        unit_need_solve = (self._plan_u is None) | ((int(k) - self._last_plan_k_vec) >= replan_thr)
        if self._has_unstab and self._unstab_u is not None:
            unit_need_solve = unit_need_solve | self._unstab_u
        cap_vis_lo: Optional[torch.Tensor] = None
        cap_vis_hi: Optional[torch.Tensor] = None
        cap_pub_lo: Optional[torch.Tensor] = None
        cap_pub_hi: Optional[torch.Tensor] = None
        if batch.cap is not None:
            cap_vis_lo, cap_vis_hi, cap_pub_lo, cap_pub_hi = self._observable_cap_bounds(batch, state, k)
            cap_sig = torch.stack((cap_vis_lo, cap_vis_hi), dim=-1)
            cap_changed = (
                cap_sig.flatten(1).any(dim=-1)
                if (self._prev_cap_on is None or self._prev_cap_on.shape != cap_sig.shape)
                else (cap_sig != self._prev_cap_on).flatten(1).any(dim=-1)
            )
            self._prev_cap_on = cap_sig
            if bool(cap_changed.any().item()):
                unit_need_solve = unit_need_solve | cap_changed
        mm_pub_t = mv_mask_pub.to(device=dev, dtype=batch.dtype)
        wired_mode = self.wired_closed_loop and (batch.wiring_spec is not None)
        mm_pub_emit = mm_pub_t
        cached_w_info: Optional[dict[str, torch.Tensor]] = None
        if wired_mode:
            if self._wired_step_cache is not None and self._wired_step_cache[0] == int(k):
                disp_pub_b = self._wired_step_cache[1]
                cached_w_info = self._wired_step_cache[2]
            else:
                _, _, disp_pub_b = compute_wired_port_trust_mask(batch, state, k, Y_cl=None)
            tr_pub_b = (
                self._wired_trusted_pub.to(device=dev, dtype=torch.bool)
                if self._wired_trusted_pub is not None
                else torch.ones((batch.n, batch.nmv), device=dev, dtype=torch.bool)
            )
            mm_pub_t = mm_pub_t * tr_pub_b.to(device=dev, dtype=batch.dtype)
            mm_pub_emit = mm_pub_t * disp_pub_b.to(device=dev, dtype=batch.dtype)
        mm_plant_b = (unpermute_action(mm_pub_t, batch.mv_perm) if batch.mv_perm is not None else mm_pub_t) > 0.5
        if self._prev_mm_mask is not None and self._prev_mm_mask.shape == mm_plant_b.shape:
            mm_changed = (mm_plant_b != self._prev_mm_mask).any(dim=-1)
            if bool(mm_changed.any().item()):
                unit_need_solve = unit_need_solve | mm_changed
        self._prev_mm_mask = mm_plant_b.clone()

        wp_pos_now: Optional[torch.Tensor] = None
        wp_slew_now: Optional[torch.Tensor] = None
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
                geom_now = compute_write_point_geometry(batch, k=k, dtype=state.u.dtype)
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
            if bool(dev_hit.any().item()):
                unit_need_solve = unit_need_solve | dev_hit

        if unit_mask is not None:
            unit_need_solve = unit_need_solve & unit_mask.to(device=dev, dtype=torch.bool)

        if bool(unit_need_solve.any().item()):
            if self.wired_closed_loop and fz is None:
                c = batch.c
                t_task = batch.task(batch.seg_at(k), k)
            else:
                fz = fz if fz is not None else batch.freeze_at(k)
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
                stick_mv, slew_mult = _active_actuator_faults_at(batch, k)
            if wired_mode:
                assert wp_pos_now is not None and wp_slew_now is not None and is_outer_now is not None
                if cached_w_info is not None:
                    ulo_eff = cached_w_info["wp_lo_norm"].to(dev, state.u.dtype)
                    uhi_eff = cached_w_info["wp_hi_norm"].to(dev, state.u.dtype)
                else:
                    geom_f = compute_write_point_geometry(fz if fz is not None else batch, k=k, dtype=state.u.dtype)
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
                    if bool(cv_lo_d.any().item()) or bool(cv_hi_d.any().item()):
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
                    if bool(cap_vis_lo.any().item()) or bool(cap_vis_hi.any().item()):
                        pub_cap = SimpleNamespace(cap_lo=cap_pub_lo, cap_hi=cap_pub_hi)
                        ulo_eff, uhi_eff, _conflict = command_bounds(
                            ulo_eff, uhi_eff, pub_cap, cap_vis_lo, cap_vis_hi
                        )
                slew_scale_eff = slew_mult
            u_lo_rel = (ulo_eff - pos_ref) / slew
            u_hi_rel = (uhi_eff - pos_ref) / slew
            mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype) * mm_plant_b.to(batch.dtype)

            plan_new = torch.zeros((self._h_plan, batch.n, batch.nmv), dtype=state.u.dtype, device=dev)
            for s_i, (idx_g, slv_g) in enumerate(self._solvers):
                need_g = unit_need_solve[idx_g]
                if not bool(need_g.any().item()):
                    continue
                yf_g = self._gather_solver_y_free(s_i, y_free_buckets)
                if bool(need_g.all().item()):
                    idx_s = idx_g
                    slv_use = slv_g
                    yf_use = yf_g
                else:
                    # Partial-unit solve: solve ONLY the unstable/cap-changed rows instead of re-solving
                    # the entire chunk on every step (up to 32x-192x faster, bit-for-bit identical!).
                    need_loc = need_g.nonzero().flatten()
                    idx_s = idx_g[need_loc]
                    slv_use = slv_g.slice_rows(need_loc)
                    yf_use = yf_g[need_loc]
                y_free_rel_g = (yf_use - tgt[idx_s, None, :]) / scale_ref[idx_s, None, :]
                solve_fn = (
                    _fast_dmc_solve
                    if (self.wired_closed_loop and isinstance(slv_use, DMCSolver))
                    else (lambda _slv, _yf, **_kw: _slv.solve(_yf, **_kw))
                )
                X_g = solve_fn(
                    slv_use,
                    y_free_rel_g,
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
                u_knots_g = torch.minimum(
                    torch.maximum(pos_ref[idx_s, None, :] + X_g * slew[idx_s, None, :], ulo_eff[idx_s, None, :]),
                    uhi_eff[idx_s, None, :],
                )
                j_idx_g = self._solver_meta[s_i]["j_idx"]
                plan_new[:, idx_s, :] = u_knots_g[:, j_idx_g, :].transpose(0, 1).contiguous()
            if self._plan_u is None:
                self._plan_u = plan_new
                if bool(unit_need_solve.all().item()):
                    self._last_plan_k_vec.fill_(int(k))
                else:
                    idx_s = unit_need_solve.nonzero().flatten()
                    self._last_plan_k_vec.index_fill_(0, idx_s, int(k))
            elif bool(unit_need_solve.all().item()):
                self._plan_u = plan_new
                self._last_plan_k_vec.fill_(int(k))
            else:
                idx_s = unit_need_solve.nonzero().flatten()
                self._plan_u = self._plan_u.clone()
                self._plan_u[:, idx_s, :] = plan_new[:, idx_s, :]
                self._last_plan_k_vec.index_fill_(0, idx_s, int(k))
            self._last_plan_k = int(k)
        else:
            if cached_w_info is not None:
                stick_mv = cached_w_info["stick_mv"]
                slew_mult = cached_w_info["slew_mult"].to(dev, batch.dtype)
            else:
                stick_mv, slew_mult = _active_actuator_faults_at(batch, k)

        if self._plan_u is None:
            z_act = torch.zeros((batch.n, batch.nmv), device=dev, dtype=torch.float32)
            z_plan = torch.zeros((batch.n, batch.nmv, len(self.PLAN_OFFSETS)), device=dev, dtype=torch.float32)
            return z_act, z_plan
        B = batch.n
        ar_b = torch.arange(B, device=dev, dtype=torch.long)
        max_off = self._plan_u.shape[0] - 1
        off_vec = (int(k) - self._last_plan_k_vec).clamp(0, max_off)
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
