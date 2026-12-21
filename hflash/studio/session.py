"""Live simulation session engine, paired Arena runner, and 7-gate conformance runner for Hflash Studio.

Runs strictly under `torch.no_grad()` on CPU float32 for snappy single-unit interactivity
(~0.5-4 ms per decision step) with strict RFC-8259 JSON outputs (zero NaN/Infinity).
"""
from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from hflash.bench.audit import conform
from hflash.bench.loss import WindowScoreAccumulator
from hflash.bench.plugin import build_controller
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.bench.scale import BENCH_VERSION, FrozenScale
from hflash.control.oracle import ExactLinearNow
from hflash.core.physics_state import extract_physics_state
from hflash.core.step import observe, reset as core_reset, resume as core_resume, step as core_step
from hflash.core.types import (
    BIG,
    FAULT_KINDS,
    HORIZON,
    L_FAIL,
    FaultSpec,
    ProcessBatch,
    SimState,
    StepOut,
)
from hflash.envs.single_env import resolve_env_id
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR
from hflash.plants.registry import REGISTRY
from hflash.studio.catalog import EVENT_META, SCHEMATIC_MAP, infer_var_unit

UnitsMode = Literal["physical", "normalized"]


def _f(val: Any, digits: int = 5) -> float:
    """Convert any scalar to a strictly finite rounded float."""
    x = float(val)
    if not math.isfinite(x):
        return 0.0
    return round(x, digits)


def _flist(arr: Sequence[Any] | torch.Tensor | np.ndarray, digits: int = 5) -> list[float]:
    if isinstance(arr, torch.Tensor):
        seq = arr.detach().cpu().tolist()
    elif isinstance(arr, np.ndarray):
        seq = arr.tolist()
    else:
        seq = list(arr)
    return [_f(v, digits) for v in seq]


def _opt_limit(val: float, digits: int = 5) -> Optional[float]:
    if not math.isfinite(val) or abs(val) > 1e5:
        return None
    return round(float(val), digits)


def _phys_affine(batch: ProcessBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(cv_off, cv_sc, mv_off, mv_sc)` of shape `(ncv,)` / `(nmv,)` in canonical order."""
    pm = batch.meta.get("phys_map")
    if pm is not None:
        return (
            pm["cv_offset"][0].to(device=batch.device, dtype=batch.dtype),
            pm["cv_scale"][0].to(device=batch.device, dtype=batch.dtype),
            pm["mv_offset"][0].to(device=batch.device, dtype=batch.dtype),
            pm["mv_scale"][0].to(device=batch.device, dtype=batch.dtype),
        )
    return (
        torch.zeros(batch.ncv, device=batch.device, dtype=batch.dtype),
        torch.ones(batch.ncv, device=batch.device, dtype=batch.dtype),
        torch.zeros(batch.nmv, device=batch.device, dtype=batch.dtype),
        torch.ones(batch.nmv, device=batch.device, dtype=batch.dtype),
    )


_BATCH_CACHE: dict[tuple[str, int, Optional[str], bool, bool], tuple[ProcessBatch, str, str]] = {}
_BATCH_CACHE_LOCK = threading.Lock()
_BATCH_CACHE_MAX = 64


def _build_single_batch(
    target_id: str,
    *,
    seed: int = 0,
    dims: Optional[str] = None,
    permute_slots: bool = False,
    include_contrib: bool = True,
) -> tuple[ProcessBatch, str, str]:
    """Build (with bounded LRU cache) a single-episode (`n=1`) `ProcessBatch` for any mechanistic or generated scene.

    Returns `(batch, source_kind, canonical_name)`.
    """
    cache_key = (str(target_id), int(seed), str(dims) if dims is not None else None, bool(permute_slots), bool(include_contrib))
    with _BATCH_CACHE_LOCK:
        hit = _BATCH_CACHE.get(cache_key)
    if hit is not None:
        return copy.copy(hit[0]), hit[1], hit[2]

    kind, spec = resolve_env_id(target_id)
    if kind == "mech":
        plants = spec["plants"]
        pname = plants[0] if isinstance(plants, (tuple, list)) and len(plants) == 1 else str(plants)
        batch = MB.build_mech(
            1,
            seed=int(seed),
            plants=plants,
            dims="compact" if dims is None else dims,
            device="cpu",
            dtype=torch.float32,
            permute_slots=bool(permute_slots),
            canonical_order=not bool(permute_slots),
            include_contrib=bool(include_contrib),
        )
        res = (batch, "mech", pname)
    else:
        d_arg = dims or spec.get("dims") or "12x5"
        fam = spec.get("family")
        mix = spec.get("mixture")
        batch = PR.build(
            1,
            seed=int(seed),
            dims=d_arg,
            family=fam,
            mixture=mix,
            device="cpu",
            dtype=torch.float32,
            permute_slots=bool(permute_slots),
        )
        res = (batch, "prior", str(fam or mix or target_id))

    with _BATCH_CACHE_LOCK:
        if len(_BATCH_CACHE) >= _BATCH_CACHE_MAX:
            _BATCH_CACHE.pop(next(iter(_BATCH_CACHE)))
        _BATCH_CACHE[cache_key] = res
    return copy.copy(res[0]), res[1], res[2]


def _extract_struct_and_events(
    batch: ProcessBatch,
    *,
    plant_name: str,
    units: UnitsMode,
    extra_events: Optional[list[dict[str, Any]]] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract active CV/MV structure, coupling, schedule segments, and event markers."""
    c = batch.c
    cv_off, cv_sc, mv_off, mv_sc = _phys_affine(batch)
    use_phys = units == "physical"

    active_rows = [r for r in range(batch.ncv) if float(c["rowm"][0, r]) > 0.5]
    active_mvs = [j for j in range(batch.nmv) if float(c["mvm"][0, j]) > 0.5]
    if not active_rows:
        active_rows = list(range(batch.ncv))
    if not active_mvs:
        active_mvs = list(range(batch.nmv))

    pair_mat = c["link"][0]
    p0 = batch.params(torch.zeros(1, dtype=torch.long, device=batch.device))
    t0 = batch.task(torch.zeros(1, dtype=torch.long, device=batch.device))
    K0 = p0["K"][0]
    dead0 = p0["dead"][0]

    rows_info: list[dict[str, Any]] = []
    for pos, r in enumerate(active_rows):
        if float(c["trk"][0, r]) > 0.5:
            role = "tracked"
        elif float(c["zon"][0, r]) > 0.5:
            role = "zone"
        else:
            role = "dv"
        rname = batch.row_names[r] if r < len(batch.row_names) else f"cv_{r}"
        mv_hits = [active_mvs.index(int(m)) for m in (pair_mat[r] > 0.5).nonzero().flatten().tolist() if int(m) in active_mvs]
        band_raw = float(c["bandf"][0, r])
        band_disp = band_raw * float(cv_sc[r]) if use_phys else 1.0
        rows_info.append(
            {
                "slot": pos,
                "index": r,
                "name": rname,
                "unit": infer_var_unit(plant_name, rname, units),
                "role": role,
                "integrating": bool(float(c["integ"][0, r]) > 0.5),
                "stock": bool(float(c["stock"][0, r]) > 0.5) if "stock" in c else False,
                "curve_kind": int(c["curve_kind"][0, r].item()) if "curve_kind" in c else 0,
                "analyzer_period": int(round(float(c["an_T"][0, r].item()))) if "an_T" in c else 0,
                "band": _f(band_disp, 5),
                "paired_mv": mv_hits[0] if mv_hits else None,
            }
        )

    mvs_info: list[dict[str, Any]] = []
    for pos, j in enumerate(active_mvs):
        mname = batch.mv_names[j] if j < len(batch.mv_names) else f"mv_{j}"
        row_hits = [active_rows.index(int(r)) for r in (pair_mat[:, j] > 0.5).nonzero().flatten().tolist() if int(r) in active_rows]
        slew_raw = float(c["slew"][0, j])
        u_lo_raw = float(t0["ulo"][0, j])
        u_hi_raw = float(t0["uhi"][0, j])
        if use_phys:
            slew_disp = slew_raw * float(mv_sc[j])
            u_lo_disp = float(mv_off[j]) + u_lo_raw * float(mv_sc[j])
            u_hi_disp = float(mv_off[j]) + u_hi_raw * float(mv_sc[j])
        else:
            span = max(u_hi_raw - u_lo_raw, 1e-6)
            slew_disp = 2.0 * min(slew_raw, span) / span
            u_lo_disp = -1.0
            u_hi_disp = 1.0
        mvs_info.append(
            {
                "slot": pos,
                "index": j,
                "name": mname,
                "unit": infer_var_unit(plant_name, mname, units),
                "slew": _f(slew_disp, 5),
                "u_lo": _f(u_lo_disp, 5),
                "u_hi": _f(u_hi_disp, 5),
                "sign": int(round(float(c["psign"][0, j]))),
                "paired_cv": row_hits[0] if row_hits else None,
            }
        )

    # Initial coupling matrix K[active_rows, active_mvs] & dead_time[active_rows, active_mvs]
    gain_mat = [[_f(K0[r, j].item(), 4) for j in active_mvs] for r in active_rows]
    dead_mat = [[int(round(float(dead0[r, j].item()))) for j in active_mvs] for r in active_rows]

    events: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for e in range(batch.nseg):
        sk = int(batch.seg_k[0, e].item())
        if sk >= BIG:
            continue
        t_seg = batch.task(torch.full((1,), e, dtype=torch.long, device=batch.device))
        lo_s: list[Optional[float]] = []
        hi_s: list[Optional[float]] = []
        for r in active_rows:
            lo_raw = float(t_seg["lo"][0, r].item())
            hi_raw = float(t_seg["hi"][0, r].item())
            if use_phys:
                lo_s.append(_opt_limit(float(cv_off[r]) + lo_raw * float(cv_sc[r]), 5) if abs(lo_raw) <= 1e5 else None)
                hi_s.append(_opt_limit(float(cv_off[r]) + hi_raw * float(cv_sc[r]), 5) if abs(hi_raw) <= 1e5 else None)
            else:
                sc = max(float(t_seg["scale"][0, r].item()), 1e-6)
                tgt = float(t_seg["tgt"][0, r].item())
                lo_s.append(_opt_limit((lo_raw - tgt) / sc, 4) if abs(lo_raw) <= 1e5 else None)
                hi_s.append(_opt_limit((hi_raw - tgt) / sc, 4) if abs(hi_raw) <= 1e5 else None)
        segments.append({"k": sk, "lo": lo_s, "hi": hi_s})
        if e >= 1:
            kid = int(batch.kinds[0, e].item())
            if kid >= 0:
                em = EVENT_META.get(kid, {"key": "event", "cat": "other", "label": f"Event {kid}", "label_zh": f"事件 {kid}"})
                events.append(
                    {
                        "k": sk,
                        "t_s": _f(sk * float(c["dt"][0].item()), 2),
                        "kind_id": kid,
                        "key": em["key"],
                        "cat": em["cat"],
                        "label": em["label"],
                        "label_zh": em["label_zh"],
                        "ramp": int(round(float(batch.ramp[0, e].item()))),
                        "operator": False,
                    }
                )
    if extra_events:
        events.extend(extra_events)
        events.sort(key=lambda x: x["k"])

    dt_s = float(c["dt"][0].item())
    struct = {
        "plant_id": plant_name,
        "schematic": SCHEMATIC_MAP.get(plant_name, "universal"),
        "dt_s": _f(dt_s, 3),
        "k_first": int(batch.k_first[0].item()),
        "units": units,
        "ncv": len(active_rows),
        "nmv": len(active_mvs),
        "active_rows": active_rows,
        "active_mvs": active_mvs,
        "rows": rows_info,
        "mvs": mvs_info,
        "gain_matrix": gain_mat,
        "dead_matrix": dead_mat,
    }
    return struct, events, segments


def _active_faults_summary(batch: ProcessBatch, k: int, active_rows: list[int], active_mvs: list[int]) -> list[dict[str, Any]]:
    """Summarize active and scheduled FaultSpec slots for UI display."""
    fs = batch.faults
    if fs is None:
        return []
    out: list[dict[str, Any]] = []
    for slot in range(fs.n_slots):
        if not bool(fs.active[0, slot].item()):
            continue
        kid = int(fs.kind[0, slot].item())
        k0 = int(fs.k0[0, slot].item())
        dur = int(fs.dur[0, slot].item())
        param = float(fs.param[0, slot].item())
        rm = fs.row_mask[0, slot]
        mm = fs.mv_mask[0, slot]
        cv_hits = [active_rows.index(int(r)) for r in rm.nonzero().flatten().tolist() if int(r) in active_rows]
        mv_hits = [active_mvs.index(int(m)) for m in mm.nonzero().flatten().tolist() if int(m) in active_mvs]
        status = "active" if (k0 <= k < k0 + dur) else ("scheduled" if k < k0 else "cleared")
        out.append(
            {
                "slot": slot,
                "kind": FAULT_KINDS[kid] if 0 <= kid < len(FAULT_KINDS) else str(kid),
                "k0": k0,
                "dur": dur,
                "k_end": k0 + dur,
                "param": _f(param, 4),
                "cv_slots": cv_hits,
                "mv_slots": mv_hits,
                "status": status,
            }
        )
    return out


def _map_tick(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    *,
    units: UnitsMode,
    unpaired: bool,
    active_rows: list[int],
    active_mvs: list[int],
    out: Optional[StepOut] = None,
    action: Optional[torch.Tensor] = None,
    window: int = 0,
) -> dict[str, Any]:
    """Serialize one simulation tick (`k`) in consistent display coordinates."""
    cv_off, cv_sc, mv_off, mv_sc = _phys_affine(batch)
    c = batch.c
    dt_s = float(c["dt"][0].item())
    seg = batch.seg_at(min(k, HORIZON - 1))
    t_now = batch.task(seg, min(k, HORIZON - 1))
    obs = observe(batch, state, min(k, HORIZON - 1), units=units, unpaired=unpaired)

    use_phys = units == "physical"

    def _cv_disp(raw_vec: torch.Tensor, *, centered_target: Optional[torch.Tensor] = None) -> list[float]:
        vals: list[float] = []
        for r in active_rows:
            v = float(raw_vec[r].item())
            if use_phys:
                vals.append(_f(float(cv_off[r]) + v * float(cv_sc[r]), 5))
            else:
                tgt = float((centered_target[r] if centered_target is not None else state.target[0, r]).item())
                sc = max(float(t_now["scale"][0, r].item()), 1e-6)
                vals.append(_f((v - tgt) / sc, 4))
        return vals

    def _mv_disp(raw_vec: torch.Tensor) -> list[float]:
        vals: list[float] = []
        for j in active_mvs:
            u = float(raw_vec[j].item())
            if use_phys:
                vals.append(_f(float(mv_off[j]) + u * float(mv_sc[j]), 5))
            else:
                ulo = float(t_now["ulo"][0, j].item())
                uhi = float(t_now["uhi"][0, j].item())
                span = max(uhi - ulo, 1e-6)
                vals.append(_f(2.0 * (u - ulo) / span - 1.0, 4))
        return vals

    # Measured & target values from canonical state (consistent with X-Ray y_true)
    known = ((state.bad[0] <= 0) & (~state.dropped[0]))
    y_meas_disp = _cv_disp(state.y[0])
    y_true_disp = _cv_disp(state.yt[0])
    target_disp = _cv_disp(state.target[0])

    band = c["bandf"][0]
    if out is not None:
        ref_raw = out.ref[0]
        ok_lo_raw = out.ref[0] + (out.alo[0] - 1.0) * band
        ok_hi_raw = out.ref[0] + (out.ahi[0] + 1.0) * band
        zlo_raw = out.zlo[0]
        zhi_raw = out.zhi[0]
        outside_list = [bool(out.outside[0, r].item()) for r in active_rows]
        loss_v = _f(out.loss[0].item(), 5)
        cost_v = _f(out.cost[0].item(), 5)
        track_v = _f(out.track[0].item(), 5)
        zone_v = _f(out.zone[0].item(), 5)
        move_v = _f(out.move[0].item(), 5)
    else:
        ref_raw = t_now["rtgt"][0]
        ok_lo_raw = ref_raw - band
        ok_hi_raw = ref_raw + band
        zlo_raw = t_now["lo"][0]
        zhi_raw = t_now["hi"][0]
        outside_list = [False for _ in active_rows]
        loss_v = cost_v = track_v = zone_v = move_v = 0.0

    lo_disp: list[Optional[float]] = []
    hi_disp: list[Optional[float]] = []
    for r in active_rows:
        lv = float(zlo_raw[r].item())
        hv = float(zhi_raw[r].item())
        if use_phys:
            lo_disp.append(_opt_limit(float(cv_off[r]) + lv * float(cv_sc[r]), 5) if abs(lv) <= 1e5 else None)
            hi_disp.append(_opt_limit(float(cv_off[r]) + hv * float(cv_sc[r]), 5) if abs(hv) <= 1e5 else None)
        else:
            tgt = float(state.target[0, r].item())
            sc = max(float(t_now["scale"][0, r].item()), 1e-6)
            lo_disp.append(_opt_limit((lv - tgt) / sc, 4) if abs(lv) <= 1e5 else None)
            hi_disp.append(_opt_limit((hv - tgt) / sc, 4) if abs(hv) <= 1e5 else None)

    u_lo_disp = _mv_disp(t_now["ulo"][0])
    u_hi_disp = _mv_disp(t_now["uhi"][0])

    return {
        "k": int(k),
        "t_s": _f(k * dt_s, 2),
        "window": int(window),
        "seg": int(seg[0].item()),
        "failed": bool(state.fail[0].item()),
        "tripped": bool(state.tripped[0].item()),
        "loss": loss_v,
        "cost": cost_v,
        "track": track_v,
        "zone": zone_v,
        "move": move_v,
        "y_meas": y_meas_disp,
        "y_true": y_true_disp,
        "target": target_disp,
        "ref": _cv_disp(ref_raw),
        "ok_lo": _cv_disp(ok_lo_raw),
        "ok_hi": _cv_disp(ok_hi_raw),
        "lo": lo_disp,
        "hi": hi_disp,
        "outside": outside_list,
        "known": [bool(known[r].item()) for r in active_rows],
        "age": [int(round(float(state.age[0, r].item()))) if float(c["an_T"][0, r].item()) > 0 else 0 for r in active_rows],
        "u_cmd": _mv_disp(state.u[0]),
        "u_act": _mv_disp(state.ua[0]),
        "valve_stem": _mv_disp(state.xv[0]),
        "u_lo": u_lo_disp,
        "u_hi": u_hi_disp,
        "action": [_f(action[0, j].item(), 4) for j in active_mvs] if action is not None else [0.0 for _ in active_mvs],
        "obs_cv_value": [_f(obs["cv_value"][0, r].item(), 4) for r in active_rows] if batch.row_perm is None else _flist(obs["cv_value"][0, : len(active_rows)], 4),
    }


def _extract_xray(
    batch: ProcessBatch,
    state: SimState,
    k: int,
    active_rows: list[int],
    active_mvs: list[int],
) -> dict[str, Any]:
    """Build privileged X-Ray `PhysicsState` snapshot for the Studio inspector."""
    ps = extract_physics_state(batch, state, min(k, HORIZON - 1))
    seg = batch.seg_at(min(k, HORIZON - 1))
    P_now = batch.params(seg, min(k, HORIZON - 1))
    K_now = P_now["K"][0]

    # Compact transport delay pipeline preview (up to 24 most recent taps x active MVs)
    n_taps = min(24, int(ps.delay_buffer.shape[1]))
    buf_preview = [
        [_f(ps.delay_buffer[0, tap, j].item(), 3) for tap in range(n_taps)]
        for j in active_mvs
    ]
    dead_now = [
        [int(ps.dead_time_steps[0, r, j].item()) for j in active_mvs]
        for r in active_rows
    ]
    gain_now = [
        [_f(K_now[r, j].item(), 4) for j in active_mvs]
        for r in active_rows
    ]
    mech_x_list = _flist(ps.mech_x[0][:16], 4) if ps.mech_x is not None else None
    return {
        "time_scale": _f(ps.time_scale[0].item(), 4),
        "is_mech": bool(ps.is_mech[0].item()),
        "n_mech_states": int(ps.mech_x.shape[-1]) if ps.mech_x is not None else 0,
        "mech_x_sample": mech_x_list,
        "disturbance_true": _flist(ps.disturbance_true[0], 4),
        "dead_steps": dead_now,
        "gain_matrix": gain_now,
        "delay_taps": n_taps,
        "delay_buffer": buf_preview,
    }


@dataclass
class StudioSession:
    """One live interactive plant control session inside Hflash Studio."""

    session_id: str
    target_id: str
    source_kind: str
    plant_name: str
    seed: int
    units: UnitsMode
    unpaired: bool
    permute_slots: bool
    horizon: int
    controller_id: str
    batch: ProcessBatch
    state: SimState
    k: int = 0
    window: int = 0
    controller: Any = None
    controller_privileged: bool = False
    active_rows: list[int] = field(default_factory=list)
    active_mvs: list[int] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    extra_events: list[dict[str, Any]] = field(default_factory=list)
    scorer: Optional[WindowScoreAccumulator] = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        if self.scorer is None:
            self.scorer = WindowScoreAccumulator.from_batch(self.batch, horizon=self.horizon)

    @property
    def outside_steps(self) -> int:
        assert self.scorer is not None
        return int(self.scorer.unit_summary(0, horizon=self.horizon)["official"]["outside_cv_steps"])

    @property
    def active_cv_steps(self) -> int:
        assert self.scorer is not None
        return int(self.scorer.unit_summary(0, horizon=self.horizon)["official"]["active_cv_steps"])

    def _init_controller(self, controller_id: str) -> None:
        self.controller_id = controller_id
        if controller_id == "manual":
            self.controller = None
            self.controller_privileged = False
            return
        if controller_id == "exact_linear_now":
            ctl: Any = ExactLinearNow(horizon=40, relinearize_every=15)
            meta: dict[str, Any] = {"name": "exact_linear_now", "privileged": True}
        else:
            ctl, meta = build_controller(controller_id, batch=self.batch, horizon=40)
        is_priv = bool(meta.get("privileged", False))
        if is_priv:
            ctl.reset(self.batch)
        else:
            ctl.reset(self.batch.public_spec(units=self.units, unpaired=self.unpaired))
        self.controller = ctl
        self.controller_privileged = is_priv

    def switch_controller(self, controller_id: str) -> None:
        with self.lock:
            self._init_controller(controller_id)

    def set_units(self, units: UnitsMode) -> None:
        with self.lock:
            if units == self.units:
                return
            self.units = units
            # Re-commission public controller on new units so coordinates match cleanly
            self._init_controller(self.controller_id)
            # Re-project current tick for consistent display
            self.history = [
                _map_tick(
                    self.batch,
                    self.state,
                    self.k,
                    units=self.units,
                    unpaired=self.unpaired,
                    active_rows=self.active_rows,
                    active_mvs=self.active_mvs,
                    window=self.window,
                )
            ]

    def summary_metrics(self) -> dict[str, Any]:
        assert self.scorer is not None
        rec = self.scorer.unit_summary(0, horizon=self.horizon)
        off = rec["official"]
        act = rec["actual"]
        failed = bool(off["failed"] or self.state.fail[0].item())
        tripped = bool(off["tripped"] or self.state.tripped[0].item())
        off_loss = None if off["mean_loss"] is None else _f(off["mean_loss"], 4)
        off_in_spec = None if off["in_spec_pct"] is None else _f(off["in_spec_pct"], 2)
        act_loss = None if act["mean_loss"] is None else _f(act["mean_loss"], 4)
        act_in_spec = None if act["in_spec_pct"] is None else _f(act["in_spec_pct"], 2)
        return {
            "k": self.k,
            "horizon": self.horizon,
            "window": self.window,
            "done": bool(self.k >= self.horizon or failed or tripped),
            "safe": not (failed or tripped),
            "failed": failed,
            "tripped": tripped,
            "score_status": off["status"],
            "mean_loss": off_loss,
            "unit_loss_h5": _f(off["unit_loss_h5"], 4),
            "in_spec_pct": off_in_spec,
            "scored_steps": int(off["scored_steps"]),
            "outside_steps": int(off["outside_cv_steps"]),
            "active_cv_steps": int(off["active_cv_steps"]),
            "official": {
                **off,
                "mean_loss": off_loss,
                "unit_loss_h5": _f(off["unit_loss_h5"], 4),
                "in_spec_pct": off_in_spec,
            },
            "actual": {
                **act,
                "mean_loss": act_loss,
                "in_spec_pct": act_in_spec,
            },
        }

    def snapshot(self, *, include_history: bool = True) -> dict[str, Any]:
        with self.lock:
            struct, events, segments = _extract_struct_and_events(
                self.batch,
                plant_name=self.plant_name,
                units=self.units,
                extra_events=self.extra_events,
            )
            return {
                "session_id": self.session_id,
                "target_id": self.target_id,
                "source_kind": self.source_kind,
                "plant_name": self.plant_name,
                "seed": self.seed,
                "units": self.units,
                "unpaired": self.unpaired,
                "permute_slots": self.permute_slots,
                "controller_id": self.controller_id,
                "controller_privileged": self.controller_privileged,
                "struct": struct,
                "events": events,
                "segments": segments,
                "metrics": self.summary_metrics(),
                "active_faults": _active_faults_summary(self.batch, self.k, self.active_rows, self.active_mvs),
                "xray": _extract_xray(self.batch, self.state, self.k, self.active_rows, self.active_mvs),
                "latest": self.history[-1] if self.history else None,
                "history": self.history if include_history else None,
            }

    def _compute_manual_action(
        self,
        *,
        manual_action: Optional[Sequence[float]] = None,
        manual_u_target: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        a = torch.zeros(1, self.batch.nmv, dtype=self.batch.dtype, device=self.batch.device)
        if manual_action is not None:
            for pos, j in enumerate(self.active_mvs):
                if pos < len(manual_action):
                    a[0, j] = max(-1.0, min(1.0, float(manual_action[pos])))
            return a

        if manual_u_target is not None:
            _, _, mv_off, mv_sc = _phys_affine(self.batch)
            seg = self.batch.seg_at(min(self.k, HORIZON - 1))
            t_now = self.batch.task(seg, min(self.k, HORIZON - 1))
            slew = self.batch.c["slew"][0]
            for pos, j in enumerate(self.active_mvs):
                if pos >= len(manual_u_target):
                    continue
                target_disp = float(manual_u_target[pos])
                if self.units == "physical":
                    target_raw = (target_disp - float(mv_off[j])) / max(float(mv_sc[j]), 1e-9)
                else:
                    ulo = float(t_now["ulo"][0, j].item())
                    uhi = float(t_now["uhi"][0, j].item())
                    target_raw = ulo + 0.5 * (target_disp + 1.0) * (uhi - ulo)
                u_now = float(self.state.u[0, j].item())
                s_j = max(float(slew[j].item()), 1e-6)
                a[0, j] = max(-1.0, min(1.0, (target_raw - u_now) / s_j))
        return a

    @torch.no_grad()
    def step_many(
        self,
        n_steps: int = 1,
        *,
        controller_id: Optional[str] = None,
        manual_action: Optional[Sequence[float]] = None,
        manual_u_target: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        with self.lock:
            if controller_id is not None and controller_id != self.controller_id:
                self._init_controller(controller_id)

            steps_clamped = max(1, min(int(n_steps), 60))
            new_ticks: list[dict[str, Any]] = []
            assert self.scorer is not None

            for _ in range(steps_clamped):
                if self.k >= self.horizon or bool(self.state.fail[0].item()) or bool(self.state.tripped[0].item()):
                    break
                obs = observe(self.batch, self.state, self.k, units=self.units, unpaired=self.unpaired)
                if self.controller_id == "manual" or manual_action is not None or manual_u_target is not None:
                    a = self._compute_manual_action(manual_action=manual_action, manual_u_target=manual_u_target)
                    unperm = False
                elif self.controller_privileged:
                    raw_a = self.controller.act(self.batch, self.state, self.k, obs)
                    a = raw_a if isinstance(raw_a, torch.Tensor) else torch.as_tensor(raw_a, dtype=self.batch.dtype)
                    a = a.reshape(1, self.batch.nmv).to(device=self.batch.device, dtype=self.batch.dtype)
                    unperm = True
                else:
                    raw_a = self.controller.act(obs)
                    a = raw_a if isinstance(raw_a, torch.Tensor) else torch.as_tensor(raw_a, dtype=self.batch.dtype)
                    a = a.reshape(1, self.batch.nmv).to(device=self.batch.device, dtype=self.batch.dtype)
                    unperm = True

                bad_a = ~torch.isfinite(a).all(dim=-1)
                next_st, out = core_step(self.batch, self.state, a, self.k, guard_mode="adaptive", unpermute=unperm)
                self.scorer.update(self.k, out.loss, out.outside.sum(dim=-1), bad_a | out.fail, out.trip)

                self.state = next_st
                self.k += 1
                tick = _map_tick(
                    self.batch,
                    self.state,
                    self.k,
                    units=self.units,
                    unpaired=self.unpaired,
                    active_rows=self.active_rows,
                    active_mvs=self.active_mvs,
                    out=out,
                    action=a,
                    window=self.window,
                )
                self.history.append(tick)
                new_ticks.append(tick)

            return {
                "session_id": self.session_id,
                "controller_id": self.controller_id,
                "ticks": new_ticks,
                "metrics": self.summary_metrics(),
                "active_faults": _active_faults_summary(self.batch, self.k, self.active_rows, self.active_mvs),
                "xray": _extract_xray(self.batch, self.state, self.k, self.active_rows, self.active_mvs),
            }

    def inject_fault(
        self,
        *,
        kind: str,
        slot_idx: int,
        dur: int = 30,
        param: float = 0.0,
        flagged: bool = True,
    ) -> dict[str, Any]:
        """Inject a declarative FaultSpec starting immediately at the current step `k`."""
        with self.lock:
            if kind not in FAULT_KINDS:
                raise ValueError(f"Unknown fault kind {kind!r}; expected one of {FAULT_KINDS}")
            is_mv_fault = kind in ("stick", "slew_degrade")
            row_idx = None
            mv_idx = None
            if is_mv_fault:
                if not (0 <= slot_idx < len(self.active_mvs)):
                    raise ValueError(f"MV slot {slot_idx} out of range")
                mv_idx = self.active_mvs[slot_idx]
                target_label = self.batch.mv_names[mv_idx]
            else:
                if not (0 <= slot_idx < len(self.active_rows)):
                    raise ValueError(f"CV slot {slot_idx} out of range")
                row_idx = self.active_rows[slot_idx]
                target_label = self.batch.row_names[row_idx]

            fs_new = FaultSpec.from_single(
                batch_size=1,
                ncv=self.batch.ncv,
                nmv=self.batch.nmv,
                kind=kind,
                k0=self.k,
                dur=max(1, min(int(dur), 300)),
                row_idx=row_idx,
                mv_idx=mv_idx,
                param=float(param),
                flagged=bool(flagged),
                device=self.batch.device,
                dtype=self.batch.dtype,
            )
            combined = FaultSpec.combine([self.batch.faults, fs_new]) if self.batch.faults is not None else fs_new
            self.batch = self.batch.with_faults(combined)
            dt_s = float(self.batch.c["dt"][0].item())
            self.extra_events.append(
                {
                    "k": self.k,
                    "t_s": _f(self.k * dt_s, 2),
                    "kind_id": -2,
                    "key": f"fault_{kind}",
                    "cat": "fault",
                    "label": f"Fault: {kind} on {target_label} ({dur} steps)",
                    "label_zh": f"注入故障：{kind} @ {target_label}（{dur} 步）",
                    "ramp": 0,
                    "operator": True,
                }
            )
            return self.snapshot(include_history=False)

    def clear_faults(self) -> dict[str, Any]:
        with self.lock:
            self.batch = self.batch.with_faults(None)
            return self.snapshot(include_history=False)

    def nudge_setpoint(self, *, cv_slot: int, delta_bands: float) -> dict[str, Any]:
        """Interactive operator setpoint bump by `delta_bands` tolerance bands from current step onward."""
        with self.lock:
            if not (0 <= cv_slot < len(self.active_rows)):
                raise ValueError(f"CV slot {cv_slot} out of range")
            r = self.active_rows[cv_slot]
            band_raw = float(self.batch.c["bandf"][0, r].item())
            delta_raw = float(delta_bands) * band_raw
            seg_now = int(self.batch.seg_at(min(self.k, HORIZON - 1))[0].item())
            T_new = self.batch.T.clone()
            for q in ("tgt", "rtgt"):
                if q in self.batch.tlay:
                    a, b, _ = self.batch.tlay[q]
                    T_new[0, seg_now:, a + r] = T_new[0, seg_now:, a + r] + delta_raw
            self.batch.T = T_new
            st = self.state.clone()
            st.target[0, r] = st.target[0, r] + delta_raw
            st.thist[0, :, r] = st.thist[0, :, r] + delta_raw
            st.rhist[0, :, r] = st.rhist[0, :, r] + delta_raw
            self.state = st
            rname = self.batch.row_names[r]
            dt_s = float(self.batch.c["dt"][0].item())
            sign_str = f"+{delta_bands:g}" if delta_bands >= 0 else f"{delta_bands:g}"
            self.extra_events.append(
                {
                    "k": self.k,
                    "t_s": _f(self.k * dt_s, 2),
                    "kind_id": -3,
                    "key": "op_sp",
                    "cat": "setpoint",
                    "label": f"Operator SP {rname} {sign_str} band",
                    "label_zh": f"人工调整设定值 {rname} {sign_str} 倍容差带",
                    "ramp": 0,
                    "operator": True,
                }
            )
            return self.snapshot(include_history=False)

    @torch.no_grad()
    def next_window(self) -> dict[str, Any]:
        """Advance to the next continuous own-stay operating window using `next_window` + `resume`."""
        with self.lock:
            if self.source_kind == "mech":
                nb = MB.next_mech_window(self.batch)
            else:
                nb = PR.next_window(self.batch)
            self.batch = nb
            self.state = core_resume(nb, self.state)
            self.window += 1
            self.k = 0
            self.extra_events = []
            self.scorer = WindowScoreAccumulator.from_batch(nb, horizon=self.horizon)
            if self.controller is not None:
                if self.controller_privileged:
                    if hasattr(self.controller, "resume"):
                        self.controller.resume(nb)
                    else:
                        self.controller.reset(nb)
                else:
                    spec = nb.public_spec(units=self.units, unpaired=self.unpaired)
                    if hasattr(self.controller, "resume"):
                        self.controller.resume(spec)
                    else:
                        self.controller.reset(spec)
            tick0 = _map_tick(
                self.batch,
                self.state,
                0,
                units=self.units,
                unpaired=self.unpaired,
                active_rows=self.active_rows,
                active_mvs=self.active_mvs,
                window=self.window,
            )
            self.history = [tick0]
            return self.snapshot(include_history=True)


class SessionManager:
    """Thread-safe registry of active Hflash Studio sessions (bounded LRU)."""

    def __init__(self, max_sessions: int = 16) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, StudioSession] = {}
        self._order: list[str] = []
        self._max = max(2, int(max_sessions))

    @torch.no_grad()
    def create(
        self,
        *,
        target_id: str = "QTank-v1",
        seed: int = 0,
        units: UnitsMode = "physical",
        controller_id: str = "static_mpc",
        dims: Optional[str] = None,
        horizon: int = 360,
        unpaired: bool = False,
        permute_slots: bool = False,
        include_contrib: bool = True,
    ) -> StudioSession:
        batch, source_kind, plant_name = _build_single_batch(
            target_id,
            seed=seed,
            dims=dims,
            permute_slots=permute_slots,
            include_contrib=include_contrib,
        )
        state = core_reset(batch)
        active_rows = [r for r in range(batch.ncv) if float(batch.c["rowm"][0, r]) > 0.5] or list(range(batch.ncv))
        active_mvs = [j for j in range(batch.nmv) if float(batch.c["mvm"][0, j]) > 0.5] or list(range(batch.nmv))

        sid = uuid.uuid4().hex[:12]
        sess = StudioSession(
            session_id=sid,
            target_id=target_id,
            source_kind=source_kind,
            plant_name=plant_name,
            seed=int(seed),
            units=units,
            unpaired=bool(unpaired),
            permute_slots=bool(permute_slots),
            horizon=max(40, min(int(horizon), HORIZON)),
            controller_id=controller_id,
            batch=batch,
            state=state,
            active_rows=active_rows,
            active_mvs=active_mvs,
        )
        sess._init_controller(controller_id)
        tick0 = _map_tick(
            batch,
            state,
            0,
            units=units,
            unpaired=bool(unpaired),
            active_rows=active_rows,
            active_mvs=active_mvs,
            window=0,
        )
        sess.history.append(tick0)

        with self._lock:
            self._sessions[sid] = sess
            self._order.append(sid)
            while len(self._order) > self._max:
                old = self._order.pop(0)
                self._sessions.pop(old, None)
        return sess

    def get(self, session_id: str) -> StudioSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown session_id {session_id!r}")
            return self._sessions[session_id]


@torch.no_grad()
def run_arena(
    *,
    target_id: str = "QTank-v1",
    seed: int = 0,
    steps: int = 160,
    units: UnitsMode = "physical",
    unpaired: bool = False,
    dims: Optional[str] = None,
    controllers: Sequence[str] = ("hold", "static_mpc", "adaptive_mpc"),
    include_contrib: bool = True,
) -> dict[str, Any]:
    """Run paired identical-episode, identical-noise comparison across selected controllers."""
    t_start = time.perf_counter()
    n_steps = max(40, min(int(steps), HORIZON))
    batch, source_kind, plant_name = _build_single_batch(
        target_id,
        seed=seed,
        dims=dims,
        permute_slots=False,
        include_contrib=include_contrib,
    )
    struct, events, segments = _extract_struct_and_events(batch, plant_name=plant_name, units=units)
    active_rows: list[int] = struct["active_rows"]
    active_mvs: list[int] = struct["active_mvs"]
    cv_off, cv_sc, mv_off, mv_sc = _phys_affine(batch)
    use_phys = units == "physical"

    ctl_list = list(dict.fromkeys([c for c in controllers if c != "manual"]))
    if "hold" not in ctl_list:
        ctl_list.insert(0, "hold")

    pub_runner = PublicRunner(units=units, unpaired=bool(unpaired))
    priv_runner = PrivilegedRunner(units=units, unpaired=bool(unpaired))

    raw_results: dict[str, Any] = {}
    timings: dict[str, float] = {}
    for cid in ctl_list:
        t0 = time.perf_counter()
        if cid == "exact_linear_now":
            ctl: Any = ExactLinearNow(horizon=40, relinearize_every=15)
            meta: dict[str, Any] = {"name": "exact_linear_now", "privileged": True}
        else:
            ctl, meta = build_controller(cid, batch=batch, horizon=40)
        is_priv = bool(meta.get("privileged", False))
        runner = priv_runner if is_priv else pub_runner
        res = runner.run([batch], ctl, steps=n_steps, trace_indices=[0])
        raw_results[cid] = (res, is_priv)
        timings[cid] = round(time.perf_counter() - t0, 3)

    hold_loss = float(raw_results["hold"][0].unit_losses[0].item())
    has_oracle_anchor = "exact_linear_now" in raw_results
    oracle_loss = float(raw_results["exact_linear_now"][0].unit_losses[0].item()) if has_oracle_anchor else None
    scale: Optional[FrozenScale] = None
    if has_oracle_anchor and oracle_loss is not None and oracle_loss <= hold_loss + 1e-9:
        scale = FrozenScale.from_anchors(
            [hold_loss],
            [oracle_loss],
            suite=f"studio:{plant_name}",
            anchor_sources=("exact_linear_now",),
        )

    def _map_cv_trace(seq: list[list[float]], targets_seq: list[list[float]], k_idx: int) -> list[float]:
        seg = batch.seg_at(min(k_idx, HORIZON - 1))
        t_now = batch.task(seg, min(k_idx, HORIZON - 1))
        vals: list[float] = []
        for r in active_rows:
            v = float(seq[r])
            if use_phys:
                vals.append(_f(float(cv_off[r]) + v * float(cv_sc[r]), 5))
            else:
                sc = max(float(t_now["scale"][0, r].item()), 1e-6)
                tgt = float(targets_seq[r])
                vals.append(_f((v - tgt) / sc, 4))
        return vals

    def _map_mv_trace(u_vec: list[float], k_idx: int) -> list[float]:
        seg = batch.seg_at(min(k_idx, HORIZON - 1))
        t_now = batch.task(seg, min(k_idx, HORIZON - 1))
        vals: list[float] = []
        for j in active_mvs:
            u = float(u_vec[j])
            if use_phys:
                vals.append(_f(float(mv_off[j]) + u * float(mv_sc[j]), 5))
            else:
                ulo = float(t_now["ulo"][0, j].item())
                uhi = float(t_now["uhi"][0, j].item())
                span = max(uhi - ulo, 1e-6)
                vals.append(_f(2.0 * (u - ulo) / span - 1.0, 4))
        return vals

    ctl_payloads: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    for cid in ctl_list:
        res, is_priv = raw_results[cid]
        assert res.trace is not None
        unit_loss = float(res.unit_losses[0].item())
        aiogym_score: Optional[float] = None
        if scale is not None:
            card = scale.scorecard(
                res.unit_losses,
                safe_pct=res.safe_pct,
                in_spec_pct=res.in_spec_pct,
                controller=cid,
                privileged=is_priv,
                official=False,
                n_bootstrap=200,
            )
            aiogym_score = _f(card["aiogym_score"], 2)
        # Honest relative reduction vs Hold (never masquerading as Frozen Oracle 0-100)
        rel_vs_hold = _f(100.0 * (hold_loss - unit_loss) / max(hold_loss, 1e-6), 2) if hold_loss > 1e-6 else 0.0

        y_true_t: list[list[float]] = []
        y_meas_t: list[list[float]] = []
        target_t: list[list[float]] = []
        ref_t: list[list[float]] = []
        ok_lo_t: list[list[float]] = []
        ok_hi_t: list[list[float]] = []
        u_t: list[list[float]] = []
        outside_t: list[list[int]] = []
        loss_t: list[float] = []

        for step_idx, row in enumerate(res.trace):
            tg = row["target"][0]
            y_true_t.append(_map_cv_trace(row["y_true"][0], tg, step_idx))
            y_meas_t.append(_map_cv_trace(row["y_meas"][0], tg, step_idx))
            target_t.append(_map_cv_trace(tg, tg, step_idx))
            ref_t.append(_map_cv_trace(row["ref"][0], tg, step_idx))
            ok_lo_t.append(_map_cv_trace(row["ok_lo"][0], tg, step_idx))
            ok_hi_t.append(_map_cv_trace(row["ok_hi"][0], tg, step_idx))
            u_t.append(_map_mv_trace(row["u"][0], step_idx))
            outside_t.append([int(row["outside"][0][r]) for r in active_rows])
            loss_t.append(_f(row["loss"][0], 5))

        score_rec = res.score_records or {}
        off_rec = score_rec.get("official", {})
        act_rec = score_rec.get("actual", {})
        unit_status = (off_rec.get("unit_statuses") or ["scored"])[0]
        unit_scored_steps = int((off_rec.get("scored_steps_per_unit") or [0])[0])
        failed_0 = bool(res.failed[0, 0].item())
        tripped_0 = bool(res.tripped[0, 0].item())
        arena_mean_loss: Optional[float] = (
            _f(unit_loss, 4) if (unit_scored_steps > 0 or failed_0 or tripped_0) else None
        )
        summary = {
            "controller": cid,
            "privileged": is_priv,
            "aiogym_score": aiogym_score if unit_scored_steps > 0 else None,
            "rel_vs_hold_pct": rel_vs_hold if unit_scored_steps > 0 else None,
            "score_status": unit_status,
            "scored_steps": unit_scored_steps,
            "mean_loss": arena_mean_loss,
            "unit_loss_h5": _f(unit_loss, 4),
            "safe_pct": _f(res.safe_pct, 2),
            "in_spec_pct": None if res.in_spec_pct is None else _f(res.in_spec_pct, 2),
            "official": {
                "status": unit_status,
                "scored_steps": unit_scored_steps,
                "outside_cv_steps": int(off_rec.get("outside_cv_steps", 0)),
                "active_cv_steps": int(off_rec.get("active_cv_steps", 0)),
                "mean_loss": arena_mean_loss,
                "in_spec_pct": None if res.in_spec_pct is None else _f(res.in_spec_pct, 2),
            },
            "actual": {
                "executed_steps": int((act_rec.get("executed_steps_per_unit") or [n_steps])[0]),
                "outside_cv_steps": int(act_rec.get("outside_cv_steps", 0)),
                "active_cv_steps": int(act_rec.get("active_cv_steps", 0)),
                "in_spec_pct": None if act_rec.get("in_spec_pct") is None else _f(act_rec["in_spec_pct"], 2),
            },
            "failed": failed_0,
            "tripped": tripped_0,
            "elapsed_s": timings[cid],
        }
        leaderboard.append(summary)
        ctl_payloads[cid] = {
            **summary,
            "y_true": y_true_t,
            "y_meas": y_meas_t,
            "target": target_t,
            "ref": ref_t,
            "ok_lo": ok_lo_t,
            "ok_hi": ok_hi_t,
            "u": u_t,
            "outside": outside_t,
            "loss": loss_t,
        }

    leaderboard.sort(
        key=lambda r: (
            r["failed"] or r["tripped"],
            r["mean_loss"] is None,
            r["mean_loss"] if r["mean_loss"] is not None else float("inf"),
        )
    )

    return {
        "schema": "hflash-studio-arena/1.0",
        "version": BENCH_VERSION,
        "target_id": target_id,
        "source_kind": source_kind,
        "plant_name": plant_name,
        "seed": int(seed),
        "steps": n_steps,
        "units": units,
        "unpaired": bool(unpaired),
        "has_oracle_anchor": scale is not None,
        "hold_loss": _f(hold_loss, 4),
        "oracle_loss": _f(oracle_loss, 4) if oracle_loss is not None else None,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "struct": struct,
        "events": events,
        "segments": segments,
        "leaderboard": leaderboard,
        "controllers": ctl_payloads,
    }


def run_conformance(steps: int = 16) -> dict[str, Any]:
    """Run all 7 automated anti-cheat conformance gates live."""
    t0 = time.perf_counter()
    gates = conform(steps=max(8, min(int(steps), 64)))
    total_s = time.perf_counter() - t0
    passed = all(g.passed for g in gates)
    return {
        "schema": "hflash-studio-conformance/1.0",
        "version": BENCH_VERSION,
        "passed": passed,
        "n_passed": sum(1 for g in gates if g.passed),
        "n_total": len(gates),
        "total_elapsed_s": round(total_s, 4),
        "gates": [
            {
                "name": g.name,
                "passed": bool(g.passed),
                "detail": str(g.detail),
                "elapsed_s": round(float(g.elapsed_s), 4),
            }
            for g in gates
        ],
    }
