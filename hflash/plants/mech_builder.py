"""Mechanistic ProcessBatch builder and lightweight SHA-1-verified freeze/thaw serializer for hflash.

Wraps registered mechanistic plants from `core_suite`, `modern_suite`, `pretrain_suite` and `contrib_suite`
into a standard teacher-free `ProcessBatch` compatible with `hflash.core.step`, `PhysicsState`,
`observe(units='normalized'|'physical')`, and multi-window `next_window` continuation.

`freeze_mech` / `thaw_mech` persists ONLY `plant_names`, compiled table SHA-1 fingerprints,
routing/scaling tensors, per-segment equipment parameters `P`, initial states `x0`, and sparse
exact-change shell segment tensors — achieving < 1.5 MB for 64 plants x 8 segments with
bit-for-bit deterministic thaw and < 1 s load time.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import weakref
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.core.linear_kernel import CURVE_MONOTONE, valve_flow, valve_flow_inv
from hflash.core.rng import Rng
from hflash.core.types import (
    BIG,
    DMAX,
    FAULT_SLEW_DEGRADE,
    HORIZON,
    NSEG,
    CapSpec,
    FaultSpec,
    MechGroupRuntime,
    ProcessBatch,
    flatten_fields,
    pack_layout,
)
from hflash.engine.expr import canonicalize_fingerprint_meta, update_hash_compiled_table
from hflash.engine.solver import Mech, Plant, one
from hflash.plants import prior as PR
from hflash.plants.registry import get_plant, pool, resolve_plants

F = torch.float64
TINT: float = 100.0
BUCKET: int = 300
DEAD_P: float = 0.50
DEAD_MAX: int = 8
PACE: tuple[float, float] = (0.5, 1.0)
PACE_LEVEL: float = 0.8
VALVE_DEFAULT: dict[str, float] = dict(curve=0.30, lag=0.50, stick=0.40, wear=0.25)
START_ROUNDS: int = 32
TASK_ROUNDS: int = 6
EXC_ROUNDS: int = 8
EXC_TOL: float = 1e-5
EXC_BAND: float = 5e-4
LAGS: int = 240
WALK: dict[str, Any] = dict(iters=12, minstep=1 / 8)
MARGIN_MOVE, MARGIN_STEP, MARGIN_RATIO = 5.0, 0.1, 4.0
REACH_WAIT, REACH_SETTLE, REACH_MAX = 0.5, 3.0, 300
REACH_TOL, REACH_SHARE, REACH_EVERY = 2.0, 0.25, 4
REACH_PACK = 0.8
FOLLOW = 1e-6

_PACE_CACHE: weakref.WeakKeyDictionary[Plant, tuple[float, bool]] = weakref.WeakKeyDictionary()
_FP_CACHE: weakref.WeakKeyDictionary[Plant, str] = weakref.WeakKeyDictionary()
_NOMINAL_STEADY_CACHE: weakref.WeakKeyDictionary[Plant, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = weakref.WeakKeyDictionary()


def _nominal_steady(q: Plant) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached nominal steady state `(xn (1, nx), yn (1, ny), ok (1,))` per symbolic Plant (float64 CPU)."""
    hit = _NOMINAL_STEADY_CACHE.get(q)
    if hit is None:
        M1 = Mech([q], n=1, dtype=F)
        xn, _, ok = M1.steady(M1.wnom, M1.pnom)
        yn = M1.y(xn, M1.wnom, M1.pnom)
        hit = (xn.detach().clone(), yn.detach().clone(), ok.detach().clone())
        _NOMINAL_STEADY_CACHE[q] = hit
    return hit

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.bool: "bool",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


# ---------------------------------------------------------------- table SHA-1 fingerprinting
def _canon_opt_num(v: Any) -> Any:
    """Coerce an optional scalar or sequence of optional scalars to floats (preserving `None`)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [None if x is None else float(x) for x in v]
    return float(v)


def _compute_plant_fingerprint(plant: Plant) -> str:
    """Compute an uncached cross-platform canonical SHA-1 fingerprint of a symbolic `Plant`."""
    h = hashlib.sha1()
    meta_payload = dict(
        name=str(plant.name),
        dt=float(plant.dt),
        time_unit=float(plant.time_unit),
        substeps=int(plant.substeps),
        refresh=bool(plant.refresh),
        nx=int(plant.nx),
        nw=int(plant.nw),
        np=int(plant.np),
        ny=int(plant.ny),
        xs=[
            (str(s["name"]), float(s["lo"]), float(s["hi"]), float(s["scale"]), float(s["mass"]))
            for s in plant.xs
        ],
        ws=[
            (
                str(w["name"]),
                str(w["kind"]),
                float(w["lo"]),
                float(w["hi"]),
                float(w["nom"]),
                float(w.get("slew", 0.0)),
                bool(w.get("measured", False)),
            )
            for w in plant.ws
        ],
        ps=[
            (str(p["name"]), float(p["nom"]), float(p["lo"]), float(p["hi"]))
            for p in plant.ps
        ],
        ys=[
            (
                str(o["name"]),
                _canon_opt_num(o.get("range")),
                _canon_opt_num(o.get("band")),
                _canon_opt_num(o.get("lo")),
                _canon_opt_num(o.get("hi")),
                _canon_opt_num(o.get("trip")),
            )
            for o in plant.ys
        ],
    )
    meta_hdr = json.dumps(
        canonicalize_fingerprint_meta(meta_payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    h.update(meta_hdr.encode("utf-8"))
    for kind in ("f", "fj", "y"):
        h.update(f"|{kind}:".encode("ascii"))
        update_hash_compiled_table(h, plant.table(kind))
    return h.hexdigest()


def plant_fingerprint(plant: Plant) -> str:
    """Compute a deterministic cross-platform canonical SHA-1 fingerprint of a symbolic `Plant`."""
    if plant in _FP_CACHE:
        return _FP_CACHE[plant]
    digest = _compute_plant_fingerprint(plant)
    _FP_CACHE[plant] = digest
    return digest


# ---------------------------------------------------------------- plant introspection helpers
def _levels(q: Plant) -> tuple[float, bool]:
    """Cached `(pace_cap, has_fast_following_cv)` per symbolic `Plant` (treated as immutable once built)."""
    hit = _PACE_CACHE.get(q)
    if hit is None:
        M = Mech([q], n=1, dtype=F)
        Gr = M.gains(M.x0, M.wnom, M.pnom)[5][0]

        def rate(integ: bool, per: float) -> float:
            vals = [
                per * abs(float(Gr[j, i])) * (w["hi"] - w["lo"]) / o["band"]
                for j, o in enumerate(q.ys)
                if bool(o.get("integ")) == integ and not o.get("dv")
                for i, w in enumerate(q.ws)
                if w["kind"] == "mv"
            ]
            return max(vals, default=0.0)

        g = rate(True, 100.0)
        hit = (PACE_LEVEL * PR.GAIN_MAX / g if g > 0 else math.inf, g > 0 and rate(False, 1.0) > FOLLOW)
        _PACE_CACHE[q] = hit
    return hit


def _pace_max(plants: Sequence[Plant], pace_hi: float) -> torch.Tensor:
    return torch.tensor([min(pace_hi, _levels(q)[0]) for q in plants], dtype=F)


def _auto_dims(plants: Sequence[Plant], dims: Optional[Union[str, Sequence[int]]]) -> tuple[int, int, int, int]:
    max_nmv = max(sum(w["kind"] == "mv" for w in q.ws) for q in plants)
    max_nd = max(sum(w["kind"] == "load" and w.get("measured") for w in q.ws) for q in plants)
    max_nq = max(sum(w["kind"] == "load" and not w.get("measured") for w in q.ws) for q in plants)
    if dims is None:
        if max_nmv <= 5 and max_nd <= 2:
            return (12, 5, 2, 2)
        if max_nmv <= 10 and max_nd <= 4:
            return (24, 10, 4, 4)
        max_nz = max(
            sum(
                (not o.get("dv"))
                and (not o.get("track"))
                and (math.isfinite(o.get("lo", -math.inf)) or math.isfinite(o.get("hi", math.inf)) or (o.get("trip") is not None))
                for o in q.ys
            )
            for q in plants
        )
        nd_s = max(8, max_nd, max_nq)
        return (max(48, max_nmv + max_nz + max_nd), max(20, max_nmv), nd_s, nd_s)
    if dims == "compact":
        max_nz = max(
            sum(
                (not o.get("dv"))
                and (not o.get("track"))
                and (math.isfinite(o.get("lo", -math.inf)) or math.isfinite(o.get("hi", math.inf)) or (o.get("trip") is not None))
                for o in q.ys
            )
            for q in plants
        )
        nd_slot = max(max_nd, max_nq)
        ncv = max(max_nmv, max_nmv + max_nz + max_nd)
        return (ncv, max_nmv, nd_slot, nd_slot)
    return PR.resolve_dims(dims)


def _meta(plants: Sequence[Plant], nw: int, ny: int) -> dict[str, torch.Tensor]:
    P = len(plants)
    z = lambda m, v=0.0: torch.full((P, m), v, dtype=F)  # noqa: E731
    max_np = max(max(q.np for q in plants), 1)
    t = dict(
        ikind=torch.full((P, nw), 3, dtype=torch.long),
        ilo=z(nw),
        ihi=z(nw, 1.0),
        inom=z(nw),
        islew=z(nw, 1.0),
        ouse=torch.zeros(P, ny, dtype=torch.bool),
        otrk=torch.zeros(P, ny, dtype=torch.bool),
        oint=torch.zeros(P, ny, dtype=torch.bool),
        oby=torch.full((P, ny), -1, dtype=torch.long),
        rlo=z(ny),
        rhi=z(ny, 1.0),
        oband=z(ny, 1.0),
        tlo=z(ny),
        thi=z(ny, 1.0),
        olo=z(ny, -math.inf),
        ohi=z(ny, math.inf),
        decl_lo=z(ny, -math.inf),
        decl_hi=z(ny, math.inf),
        plo=z(max_np),
        phi=z(max_np),
        pev=z(max_np),
        dt=torch.tensor([q.dt for q in plants], dtype=F),
        olev=torch.tensor([_levels(q)[1] for q in plants], dtype=torch.bool),
    )
    for i, q in enumerate(plants):
        for j, w in enumerate(q.ws):
            t["ikind"][i, j] = 0 if w["kind"] == "mv" else (1 if w.get("measured") else 2)
            t["ilo"][i, j], t["ihi"][i, j], t["inom"][i, j] = w["lo"], w["hi"], w["nom"]
            t["islew"][i, j] = w.get("slew", 1.0)
        for j, o in enumerate(q.ys):
            if o.get("dv"):
                continue
            t["ouse"][i, j], t["otrk"][i, j], t["oint"][i, j] = True, bool(o.get("track")), bool(o.get("integ"))
            t["rlo"][i, j], t["rhi"][i, j] = o["range"]
            t["oband"][i, j] = o["band"]
            t["tlo"][i, j], t["thi"][i, j] = o.get("target", o["range"])
            lo_v = float(o.get("lo", -math.inf))
            hi_v = float(o.get("hi", math.inf))
            t["decl_lo"][i, j], t["decl_hi"][i, j] = lo_v, hi_v
            if o.get("trip") is not None:
                tr_lo, tr_hi = float(o["trip"][0]), float(o["trip"][1])
                if not math.isfinite(lo_v) and math.isfinite(tr_lo):
                    lo_v = tr_lo + 2.0 * float(o["band"])
                if not math.isfinite(hi_v) and math.isfinite(tr_hi):
                    hi_v = tr_hi - 2.0 * float(o["band"])
            t["olo"][i, j], t["ohi"][i, j] = lo_v, hi_v
            if o.get("by"):
                t["oby"][i, j] = [w["name"] for w in q.ws].index(o["by"])
        for j, s in enumerate(q.ps):
            t["plo"][i, j], t["phi"][i, j], t["pev"][i, j] = s["lo"], s["hi"], float(s.get("event", True))
    return t


def _mech_pairing(G: torch.Tensor, integ: torch.Tensor, mvm: torch.Tensor, by: Optional[torch.Tensor] = None):
    NMV = mvm.shape[1]
    k = G.shape[0]
    ar = torch.arange(k)
    act = mvm > 0
    G = torch.where(act[:, :, None] & act[:, None, :], G, torch.zeros_like(G))
    todo, free = (integ[:, :NMV] > 0) & act, act.clone()
    held_m = torch.zeros(k, NMV, NMV, dtype=torch.bool)
    named = None if by is None or not bool((by >= 0).any()) else (by[:, :, None] < 0) | (by[:, :, None] == torch.arange(NMV)[None, None])
    for _ in range(NMV):
        size = G.abs() * todo[:, :, None] * free[:, None, :]
        if named is not None:
            size = size * named
        flat = size.flatten(1).argmax(1)
        rr, mm = flat // NMV, flat % NMV
        has = todo.any(1) & (size.flatten(1).amax(1) > 0)
        if not bool(has.any()):
            break
        i, rr, mm = ar[has], rr[has], mm[has]
        piv = G[i, rr, mm]
        Gi = G[i] - G[i, :, mm][:, :, None] * G[i, rr, :][:, None, :] / piv[:, None, None]
        Gi[torch.arange(i.numel()), rr, :] = 0.0
        Gi[torch.arange(i.numel()), :, mm] = 0.0
        G[i] = Gi
        held_m[i, rr, mm] = True
        todo[i, rr] = False
        free[i, mm] = False
    B = torch.where(held_m, torch.ones_like(G), G)
    order = PR.best_pairing(B, mvm)
    Bm = torch.where(act[:, :, None] & act[:, None, :], B, torch.eye(NMV, dtype=F)[None])
    Bi, bad = torch.linalg.inv_ex(Bm)
    lam = torch.gather(Bm * Bi.transpose(1, 2), 1, order[:, None, :])[:, 0]
    return order, torch.where(act & (bad == 0)[:, None], lam, torch.ones_like(lam))


def _put(old, new, idx, ok):
    got = idx[ok]

    def put(a, b):
        a = a.clone()
        a[got] = b[ok].to(a.dtype)
        return a

    return tuple({key: put(a[key], b[key]) for key in a} if isinstance(a, dict) else put(a, b) for a, b in zip(old, new))


def _pick(c: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(c.view(-1, *([1] * (a.dim() - 1))), a, b)


# ---------------------------------------------------------------- MechGroup (episode generator for one plant bucket)
class MechGroup:
    """Episodes sharing one batched `Mech` solver with shell mapping and true-plant operability checks."""

    def __init__(
        self,
        M: Mech,
        t: dict[str, torch.Tensor],
        dims: tuple[int, int, int, int],
        *,
        valve_cfg: Optional[dict[str, float]] = None,
        canonical_order: bool = False,
        fast_train: bool = False,
    ):
        self.M = M
        self.t = t
        self.k = M.n
        self.size = tuple(dims)
        self.dims = PR.sizes_of(dims)
        self.valve_cfg = dict(VALVE_DEFAULT if valve_cfg is None else valve_cfg)
        self.canonical_order = canonical_order
        self.fast_train = bool(fast_train)

    @classmethod
    def draw(
        cls,
        r: Rng,
        plants: list[Plant],
        pid: torch.Tensor,
        dims: tuple[int, int, int, int],
        *,
        pace_range: tuple[float, float] = PACE,
        valve_cfg: Optional[dict[str, float]] = None,
        canonical_order: bool = False,
        add_delay: bool = True,
        dv_delay_max: int = 0,
        fast_train: bool = False,
    ) -> "MechGroup":
        NCV, NMV, ND, NQ, NDQ, NU = PR.sizes_of(dims)
        p_lo, p_hi = pace_range
        p_max = _pace_max(plants, p_hi)[pid].clamp_min(p_lo)
        pace = torch.full((pid.numel(),), p_hi, dtype=F) if p_lo >= p_hi else (p_lo * (p_max / p_lo) ** r.u(pid.numel()))
        M = Mech(plants, pid, dtype=F, pace=pace, more=2 if p_hi > 1.0 else 1)
        k, nw, ny = M.n, M.nw, M.ny
        t = {q: v[pid] for q, v in _meta(plants, nw, ny).items()}
        t["pid"], t["pace"], t["tint"] = pid.clone(), pace, TINT / pace
        t["dt"], t["islew"] = t["dt"] * pace, t["islew"] * pace[:, None]

        def rank(mask: torch.Tensor, first: Optional[torch.Tensor] = None) -> torch.Tensor:
            if canonical_order:
                base = torch.arange(mask.shape[1], dtype=F)[None].expand(k, -1) / max(mask.shape[1], 1)
            else:
                base = r.u(k, mask.shape[1])
            score = base + 10.0 * (~mask).to(F) - (0.0 if first is None else 5.0 * first.to(F))
            return torch.argsort(torch.argsort(score, -1), -1)

        ismv, ism, isq = t["ikind"] == 0, t["ikind"] == 1, t["ikind"] == 2
        smv, sm, sq = rank(ismv), rank(ism), rank(isq)
        nm = ismv.sum(1)
        if int(nm.max()) > NMV or int(nm.min()) < 1:
            raise ValueError(f"Plant with {int(nm.max())} MVs does not fit dims {dims} (NMV={NMV})")
        chan = torch.full((k, nw), NU, dtype=torch.long)
        chan = torch.where(ismv, smv, chan)
        if ND > 0:
            chan = torch.where(ism & (sm < ND), NMV + sm, chan)
        if NQ > 0:
            chan = torch.where(isq & (sq < NQ), NMV + ND + sq, chan)
        nd = (ism & (sm < ND)).sum(1) if ND > 0 else torch.zeros(k, dtype=torch.long)
        nq = (isq & (sq < NQ)).sum(1) if NQ > 0 else torch.zeros(k, dtype=torch.long)

        strk = rank(t["otrk"], t["oint"])
        chosen = t["otrk"] & (strk < nm[:, None])
        assert bool((chosen.sum(1) == nm).all()), "every mechanistic plant needs one tracked output per MV"
        assert not bool((t["oint"] & ~chosen).any()), "every integrating output must be tracked"
        row = rank(chosen)
        zc = t["ouse"] & ~chosen & (torch.isfinite(t["olo"]) | torch.isfinite(t["ohi"]))
        sz = rank(zc)
        max_z = torch.minimum(torch.full_like(nm, max(0, NCV - NMV)), (NCV - nm - nd).clamp_min(0))
        zsel = zc & (sz < max_z[:, None])
        nz = zsel.sum(1)
        orow = torch.full((k, ny), NCV, dtype=torch.long)
        orow = torch.where(chosen, row, orow)
        orow = torch.where(zsel, nm[:, None] + sz, orow)

        span = t["ihi"] - t["ilo"]
        half = torch.minimum(t["ihi"] - t["inom"], t["inom"] - t["ilo"]) / 1.5
        used = chan < NU
        t.update(
            chan=chan,
            orow=orow,
            nm=nm,
            nz=nz,
            nd=nd,
            nq=nq,
            wbase=torch.where(ismv, t["ilo"], t["inom"]),
            wscale=torch.where(ismv, span, half) * used.to(F),
            rspan=t["rhi"] - t["rlo"],
        )
        ar = torch.arange(k)
        fidx = torch.zeros(k, NMV, dtype=torch.long)
        ridx = torch.zeros(k, NMV, dtype=torch.long)
        for j in range(nw):
            mk = ismv[:, j]
            fidx[ar[mk], smv[mk, j]] = j
        for j in range(ny):
            mk = chosen[:, j]
            ridx[ar[mk], row[mk, j]] = j
        t.update(fidx=fidx, ridx=ridx, fm=torch.arange(NMV)[None] < nm[:, None])
        slot = torch.where(t["oby"] >= 0, torch.gather(chan, 1, t["oby"].clamp_min(0)), torch.full_like(t["oby"], -1))
        t["rby"] = torch.full((k, NCV + 1), -1, dtype=torch.long).scatter(1, orow, slot)[:, :NMV]
        if add_delay:
            dmax_e = torch.where(r.bern(DEAD_P, k), r.logu(k, lo=1.0, hi=DEAD_MAX + 0.99), torch.zeros(k, dtype=F))
            t["din"] = torch.where(ismv, (r.u(k, nw) * (dmax_e[:, None] + 1.0)).floor().clamp(0, DMAX), torch.zeros(k, nw, dtype=F)).long()
        else:
            t["din"] = torch.zeros(k, nw, dtype=torch.long)
        if int(dv_delay_max) > 0:
            # Opt-in independent upstream DV transport deadtime (#462); uses a forked RNG so
            # default dv_delay_max=0 is 100% bit-identical to frozen Hflash packs.
            r_dv = r.fork()
            dv_cap = min(int(dv_delay_max), int(DMAX))
            is_dv = (~ismv) & (chan >= NMV) & (chan < NMV + ND)
            dv_din = (r_dv.u(k, nw) * float(dv_cap + 1)).floor().clamp(0, dv_cap).long()
            t["din"] = torch.where(is_dv, dv_din, t["din"])
        return cls(M, t, dims, valve_cfg=valve_cfg, canonical_order=canonical_order, fast_train=fast_train)

    def view(self, idx: torch.Tensor) -> "MechGroup":
        return MechGroup(
            self.M.sub(idx),
            {q: v[idx] for q, v in self.t.items()},
            self.size,
            valve_cfg=self.valve_cfg,
            canonical_order=self.canonical_order,
            fast_train=self.fast_train,
        )

    def rows(self, val: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        NCV = self.dims[0]
        out = torch.full((self.k, NCV + 1), fill, dtype=F)
        return out.scatter(1, self.t["orow"], val.to(F))[:, :NCV]

    def chans(self, val: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        NU = self.dims[5]
        out = torch.full((self.k, NU + 1), fill, dtype=F)
        return out.scatter(1, self.t["chan"], val.to(F))[:, :NU]

    def win(self, ue: torch.Tensor, dlev: torch.Tensor) -> torch.Tensor:
        t = self.t
        src = torch.cat((ue, dlev, torch.zeros(self.k, 1, dtype=F)), 1)
        return t["wbase"] + t["wscale"] * torch.gather(src, 1, t["chan"])

    def flows(self, w: torch.Tensor) -> torch.Tensor:
        NMV = self.dims[1]
        t = self.t
        return self.chans((w - t["wbase"]) / t["wscale"].clamp_min(1e-300))[:, :NMV]

    def masks(self):
        NCV, NMV, ND, NQ, _, _ = self.dims
        t = self.t
        ar, am = torch.arange(NCV)[None], torch.arange(NMV)[None]
        nm, nz, nd, nq = (t[q][:, None] for q in ("nm", "nz", "nd", "nq"))
        trk = (ar < nm).to(F)
        zon = ((ar >= nm) & (ar < nm + nz)).to(F)
        dvr = ((ar >= nm + nz) & (ar < nm + nz + nd)).to(F)
        mvm = (am < nm).to(F)
        dact = (
            torch.cat((torch.arange(ND)[None] < nd, torch.arange(NQ)[None] < nq), 1).to(F)
            if (ND + NQ) > 0
            else torch.zeros(self.k, 0, dtype=F)
        )
        return trk, zon, dvr, mvm, dact, (ar - (nm + nz)).clamp(0, max(ND - 1, 0))

    def physical_affine(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(cv_offset, cv_scale, mv_offset, mv_scale)` mapping shell [0,1] <-> physical engineering units."""
        NCV, NMV, ND, _, _, _ = self.dims
        t = self.t
        cv_off = self.rows(t["rlo"], 0.0)
        cv_sc = self.rows(t["rspan"], 1.0)
        # For measured DV rows, map [-1, 1] -> inom + y * wscale
        if ND > 0:
            trk, zon, dvr, _, _, dvsel = self.masks()
            dv_off_ch = self.chans(t["wbase"], 0.0)[:, NMV : NMV + ND]
            dv_sc_ch = self.chans(t["wscale"], 1.0)[:, NMV : NMV + ND]
            dv_off = torch.gather(dv_off_ch, 1, dvsel)
            dv_sc = torch.gather(dv_sc_ch, 1, dvsel)
            cv_off = torch.where(dvr > 0, dv_off, cv_off)
            cv_sc = torch.where(dvr > 0, dv_sc, cv_sc)
        mv_off = self.chans(t["wbase"], 0.0)[:, :NMV]
        mv_sc = self.chans(t["wscale"], 1.0)[:, :NMV]
        return cv_off, cv_sc, mv_off, mv_sc

    def channel_names(self, episode: int = 0) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return physical channel names `(row_names, mv_names)` for episode `episode`."""
        NCV, NMV, ND, _, _, _ = self.dims
        ep = int(episode)
        plant_e = self.M.plants[int(self.t["pid"][ep])]
        rnames = [f"cv_{i}" for i in range(NCV)]
        mnames = [f"mv_{j}" for j in range(NMV)]
        orow_e = self.t["orow"][ep].tolist()
        chan_e = self.t["chan"][ep].tolist()
        for j, o in enumerate(plant_e.ys):
            r = orow_e[j]
            if r < NCV:
                rnames[r] = str(o["name"])
        for j, w in enumerate(plant_e.ws):
            c_idx = chan_e[j]
            if w["kind"] == "mv" and c_idx < NMV:
                mnames[c_idx] = str(w["name"])
            elif w["kind"] == "load" and w.get("measured") and NMV <= c_idx < NMV + ND:
                dv_slot = int(self.t["nm"][ep]) + int(self.t["nz"][ep]) + (c_idx - NMV)
                if dv_slot < NCV:
                    rnames[dv_slot] = str(w["name"])
        return tuple(rnames), tuple(mnames)

    def channel_units(self, episode: int = 0) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return physical engineering unit strings `(row_units, mv_units)` for episode `episode`."""
        NCV, NMV, ND, _, _, _ = self.dims
        ep = int(episode)
        plant_e = self.M.plants[int(self.t["pid"][ep])]
        runits = ["" for _ in range(NCV)]
        munits = ["" for _ in range(NMV)]
        orow_e = self.t["orow"][ep].tolist()
        chan_e = self.t["chan"][ep].tolist()
        for j, o in enumerate(plant_e.ys):
            r = orow_e[j]
            if r < NCV:
                runits[r] = str(o.get("unit", ""))
        # Map load leaf index -> optional unit declared on a `dv=True` output referencing that load
        dv_out_unit_by_w: dict[int, str] = {}
        nodes = getattr(getattr(plant_e, "g", None), "nodes", ())
        for o in plant_e.ys:
            if o.get("dv") and o.get("unit"):
                nid = o.get("node")
                if isinstance(nid, int) and 0 <= nid < len(nodes):
                    nd = nodes[nid]
                    if nd[0] == "in" and nd[1] == "w":
                        dv_out_unit_by_w[int(nd[2])] = str(o.get("unit", ""))
        for j, w in enumerate(plant_e.ws):
            c_idx = chan_e[j]
            if w["kind"] == "mv" and c_idx < NMV:
                munits[c_idx] = str(w.get("unit", ""))
            elif w["kind"] == "load" and w.get("measured") and NMV <= c_idx < NMV + ND:
                dv_slot = int(self.t["nm"][ep]) + int(self.t["nz"][ep]) + (c_idx - NMV)
                if dv_slot < NCV:
                    u_load = str(w.get("unit", "")).strip()
                    runits[dv_slot] = u_load if u_load else dv_out_unit_by_w.get(j, "")
        return tuple(runits), tuple(munits)

    def declared_cv_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(declared_cv_lo, declared_cv_hi)` `(k, NCV)` in physical units aligned to canonical CV slots."""
        trk, zon, _, _, _, _ = self.masks()
        decl_lo_raw = self.rows(self.t["decl_lo"], -math.inf)
        decl_hi_raw = self.rows(self.t["decl_hi"], math.inf)
        zon_lo = self.rows(self.t["olo"], -math.inf)
        zon_hi = self.rows(self.t["ohi"], math.inf)
        neg_inf = torch.full_like(decl_lo_raw, -math.inf)
        pos_inf = torch.full_like(decl_hi_raw, math.inf)
        dlo = torch.where(trk > 0, decl_lo_raw, torch.where(zon > 0, zon_lo, neg_inf))
        dhi = torch.where(trk > 0, decl_hi_raw, torch.where(zon > 0, zon_hi, pos_inf))
        return dlo, dhi

    def track_limit_bounds_norm(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(lo_norm, hi_norm, has_lo, has_hi)` `(k, NCV)` for tracked CVs with declared `lo`/`hi`."""
        trk, _, _, _, _, _ = self.masks()
        trk_b = trk > 0
        decl_lo = self.rows(self.t["decl_lo"], -math.inf)
        decl_hi = self.rows(self.t["decl_hi"], math.inf)
        rlo = self.rows(self.t["rlo"], 0.0)
        rhi = self.rows(self.t["rhi"], 1.0)
        rspan = (rhi - rlo).clamp_min(1e-12)
        has_lo = trk_b & torch.isfinite(decl_lo)
        has_hi = trk_b & torch.isfinite(decl_hi)
        lo_clip = torch.minimum(torch.maximum(torch.where(has_lo, decl_lo, rlo), rlo), rhi)
        hi_clip = torch.minimum(torch.maximum(torch.where(has_hi, decl_hi, rhi), rlo), rhi)
        lo_norm = ((lo_clip - rlo) / rspan).clamp(0.0, 1.0)
        hi_norm = ((hi_clip - rlo) / rspan).clamp(0.0, 1.0)
        return lo_norm, hi_norm, has_lo, has_hi

    def model(self, q: Mapping[str, torch.Tensor], x: torch.Tensor, w: torch.Tensor, mp: torch.Tensor):
        NCV, NMV, _, _, _, NU = self.dims
        t, k = self.t, self.k
        _, _, Phi, _, Gv, Gr, y = self.M.gains(x, w, mp, levels=t["oint"] & t["olev"][:, None], return_y=True)
        G = torch.where(t["oint"][:, :, None], t["tint"][:, None, None] * Gr, Gv) * t["wscale"][:, None, :] / t["rspan"][:, :, None]
        K = torch.zeros(k, NCV + 1, NU + 1, dtype=F)
        K[torch.arange(k)[:, None, None], t["orow"][:, :, None], t["chan"][:, None, :]] = G
        K = K[:, :NCV, :NU]
        v = self.rows((y - t["rlo"]) / t["rspan"])
        base = (K * torch.cat((self.flows(w), q["dlev"]), 1)[:, None, :]).sum(-1)
        q2 = dict(q)
        q2["K"] = K
        q2["bias"] = torch.where(q["integ"] > 0, -base, v - base) * q["prc"]
        fin = torch.isfinite(Phi).flatten(1).all(-1)
        with one(Phi):
            rho = torch.linalg.eigvals(torch.where(fin[:, None, None], Phi, 2.0 * torch.eye(Phi.shape[-1], dtype=F)[None])).abs().amax(-1)
        allow_u = torch.tensor(
            [bool(getattr(self.M.plants[int(pid_i)], "allow_unstable", False)) for pid_i in t["pid"].tolist()],
            dtype=torch.bool,
            device=rho.device,
        )
        # For open-loop unstable equilibria (rho > 1 + 1e-5), the equilibrium sensitivity D - C A^{-1} B
        # can have the OPPOSITE sign to the actual causal finite-horizon step response (#295).
        # Compute finite-horizon operational response `K_op` (16-step linear step response) for pairing
        # and controller action-direction labels `psign` while preserving exact `K` for steady-state balance.
        K_op = K
        is_unstab = fin & (rho > (1.0 + 1e-5)) & allow_u
        if bool(is_unstab.any()):
            S_lin = self.M.responses(x, w, mp, 16)[:, 16]  # (k, ny, nw)
            G_op = S_lin * t["wscale"][:, None, :] / t["rspan"][:, :, None]
            K_op_full = torch.zeros(k, NCV + 1, NU + 1, dtype=F)
            K_op_full[torch.arange(k)[:, None, None], t["orow"][:, :, None], t["chan"][:, None, :]] = G_op
            K_op = torch.where(is_unstab[:, None, None], K_op_full[:, :NCV, :NU], K)
        q2["K_op"] = K_op
        rho_cap = torch.where(allow_u, torch.full_like(rho, 1.15), torch.full_like(rho, 1.0 + 1e-6))
        return q2, v, rho <= rho_cap

    @staticmethod
    def signs(q: Mapping[str, torch.Tensor]) -> torch.Tensor:
        NMV = q["link"].shape[2]
        K_dir = q.get("K_op", q["K"])
        s = torch.sign((K_dir[:, :, :NMV] * q["link"]).sum(1))
        return ((s == q["psign"]) | (q["mvm"] == 0) | (q["psign"] == 0)).all(-1)

    def margin(self, q, x, w, mp, v, ok):
        _, NMV, _, _, _, _ = self.dims
        i = ok.nonzero().flatten()
        if i.numel() == 0:
            return ok
        sub = lambda a: a[i]  # noqa: E731
        link, mvm, K, integ, bandf = (sub(q[key]) for key in ("link", "mvm", "K", "integ", "bandf"))
        m = i.numel()
        prow = link.argmax(1)
        mvm_b = mvm > 0
        Kp = torch.gather(K[:, :, :NMV], 1, prow[:, :, None].expand(m, NMV, NMV))
        ig = (torch.gather(integ, 1, prow) > 0) & mvm_b
        band = torch.gather(bandf, 1, prow)
        ue = self.flows(w)[i]
        d = torch.minimum(torch.full_like(band, MARGIN_STEP), MARGIN_MOVE * band / Kp.diagonal(dim1=1, dim2=2).abs().clamp_min(1e-12))
        e, j = (mvm_b & ~ig).nonzero(as_tuple=True)
        if e.numel() == 0:
            return ok
        h = e.numel()
        e, j = e.repeat(2), j.repeat(2)
        sg = torch.cat((torch.ones(h, dtype=F), -torch.ones(h, dtype=F)))
        ar = torch.arange(2 * h)
        eye = torch.eye(NMV, dtype=F)[None]
        A = torch.where(ig[:, :, None], Kp, eye)[e]
        rhs = torch.where(ig[e], torch.zeros(2 * h, NMV, dtype=F), torch.nn.functional.one_hot(j, NMV).to(F))
        du = torch.linalg.solve_ex(A, rhs[..., None])[0][..., 0].nan_to_num(0.0, 0.0, 0.0)
        room = torch.where(du * sg[:, None] > 0, 1.0 - ue[e], ue[e]) / du.abs().clamp_min(1e-12)
        de = sg * torch.minimum(d[e, j], 0.9 * torch.where(ig[e], room, torch.full_like(room, math.inf)).amin(-1))
        u1 = ue[e].clone()
        u1[ar, j] = (u1[ar, j] + de).clamp(0.0, 1.0)
        de = u1[ar, j] - ue[e, j]
        pred = (Kp[e] @ du[..., None])[ar, j, 0] * de
        rows = i[e]
        g = self.view(rows)
        tt = g.t
        lrow = torch.gather(tt["ridx"], 1, prow[e])
        y0 = self.M.y(x, w, mp)[i]
        gt = lambda a, b: torch.gather(a, 1, b)  # noqa: E731
        w1 = g.win(u1, q["dlev"][rows])
        if bool(ig.any()):
            x1, w1, conv = g.M.steady(
                w1,
                mp[rows],
                free=tt["fidx"],
                rows=lrow,
                fmask=ig[e],
                targets=gt(y0[e], lrow),
                band=gt(tt["oband"], lrow),
                wlo=gt(tt["ilo"], tt["fidx"]),
                whi=gt(tt["ihi"], tt["fidx"]),
                start=(x[rows], w[rows], mp[rows]),
            )
        else:
            x1, w1, conv = g.M.steady(w1, mp[rows], start=(x[rows], w[rows], mp[rows]))
        v1 = g.rows((g.M.y(x1.nan_to_num(0.0, 0.0, 0.0), w1, mp[rows]) - tt["rlo"]) / tt["rspan"])
        actual = (v1 - v[rows])[ar, prow[e, j]]
        rr = actual / torch.where(pred.abs() > 1e-300, pred, torch.full_like(pred, 1e-300))
        fine = (conv & torch.isfinite(rr) & (rr >= 1.0 / MARGIN_RATIO) & (rr <= MARGIN_RATIO)) | (de.abs() < 1e-9)
        bad = torch.zeros(m, dtype=F).index_add_(0, e, (~fine).to(F)) > 0
        out = ok.clone()
        out[i] = ~bad
        return out

    def settle(self, q, tgt, mp, start):
        _, NMV, _, _, _, _ = self.dims
        t = self.t
        g = lambda a, i: torch.gather(a, 1, i)  # noqa: E731
        tphys = g(t["rlo"], t["ridx"]) + g(t["rspan"], t["ridx"]) * tgt[:, :NMV]
        w1 = self.win(self.flows(start[1]) if start is not None else torch.zeros(self.k, NMV, dtype=F), q["dlev"])
        x, w, conv = self.M.steady(
            w1,
            mp,
            free=t["fidx"],
            rows=t["ridx"],
            fmask=t["fm"],
            targets=tphys,
            band=g(t["oband"], t["ridx"]),
            wlo=g(t["ilo"], t["fidx"]),
            whi=g(t["ihi"], t["fidx"]),
            start=start,
            **WALK,
        )
        x = x.nan_to_num(0.0, 0.0, 0.0)
        w = torch.where(torch.isfinite(w), w, w1)
        q2, v, stable = self.model(q, x, w, mp)
        ok, info = PR.operable_interior(q2, tgt)
        trk = q2["trk"] > 0
        ok = ok & conv & stable & (((tgt >= q2["tlo"] - 1e-9) & (tgt <= q2["thi"] + 1e-9)) | ~trk).all(-1)
        if "psign" in q2:
            ok = ok & self.signs(q2)
            if not self.fast_train:
                ok = self.margin(q2, x, w, mp, v, ok)
        return q2, info, x, w, ok

    def reach(self, p, mp, x0, w0, x1, w1, ok):
        NCV = self.dims[0]
        allow_u = torch.tensor(
            [bool(getattr(self.M.plants[int(pid_i)], "allow_unstable", False)) for pid_i in self.t["pid"].tolist()],
            dtype=torch.bool,
            device=ok.device,
        )
        i = (ok & ~allow_u).nonzero().flatten()
        if i.numel() == 0:
            return ok
        g = self.view(i)
        t = g.t
        sub = lambda a: a[i]  # noqa: E731
        slew, mvm, T, dl = (sub(p[key]) for key in ("slew", "mvm", "T", "dlev"))
        mq, xa, xb, wa, wb = (sub(a) for a in (mp, x0, x1, w0, w1))
        ua, ub = g.flows(wa), g.flows(wb)
        wait = PR.up(REACH_WAIT * T)
        travel = PR.up(((ub - ua).abs() / slew * mvm).amax(-1))
        rmax = 64 if self.fast_train else REACH_MAX
        H = PR.up(wait + travel + REACH_SETTLE * T).clamp_max(rmax)
        y1 = g.M.y(xb, wb, mq)
        use = ((t["orow"] < NCV) & ~t["oint"]).to(F)
        x = xa.clone()
        peak = torch.zeros(i.numel(), dtype=F)
        end = torch.full((i.numel(),), math.inf, dtype=F)
        act = torch.arange(i.numel())
        adv_gm = "fixed" if self.fast_train else "adaptive"
        for s in range(1, int(H.max()) + 1):
            on = H >= s
            if int(on.sum()) <= REACH_PACK * act.numel():
                keep = on.nonzero().flatten()
                g, t, act, x = g.view(keep), {key: v[keep] for key, v in t.items()}, act[keep], x[keep]
                slew, dl, mq, ua, ub, wait, H, y1, use = (a[keep] for a in (slew, dl, mq, ua, ub, wait, H, y1, use))
            tau = (s - wait).clamp_min(0.0)[:, None] * slew
            w = g.win(ua + torch.minimum(torch.maximum(ub - ua, -tau), tau), dl)
            x, y_cur = g.M.advance(x, w, mq, guard_mode=adv_gm, return_y=True)
            last = s >= H
            if s % REACH_EVERY == 0 or bool((last & ~torch.isfinite(end[act])).any()):
                dist = (((y_cur - y1).abs() / t["oband"]) * use).amax(-1).nan_to_num(1e30, 1e30, 1e30)
                peak[act] = torch.where(last, peak[act], torch.maximum(peak[act], dist))
                end[act] = torch.where(last & ~torch.isfinite(end[act]), dist, end[act])
        out = ok.clone()
        out[i] = end <= torch.maximum(torch.full_like(peak, REACH_TOL), REACH_SHARE * peak)
        return out

    def settle_constrained(self, q, tgt, mp, start, info):
        ue, cur = info["ue"], start
        ok = ~(q["integ"] > 0).any(-1)
        good = lambda u: torch.isfinite(u).all(-1)  # noqa: E731
        done = torch.zeros(self.k, dtype=torch.bool)
        okc = torch.zeros(self.k, dtype=torch.bool)
        rt, zal = tgt.clone(), torch.zeros_like(tgt)
        x, w = cur[0], cur[1]
        v = info["v"]
        for _ in range(EXC_ROUNDS):
            ue = torch.where((ok & good(ue))[:, None], ue, self.flows(cur[1])).clamp(0.0, 1.0)
            x, w, conv = self.M.steady(self.win(ue, q["dlev"]), mp, start=cur)
            ok = ok & conv
            x = torch.where(ok[:, None], x.nan_to_num(0.0, 0.0, 0.0), cur[0])
            w = torch.where(ok[:, None], w, cur[1])
            q, v, stable = self.model(q, x, w, mp)
            okc, info, rt, zal = PR.check_constrained_or_parked(q, tgt)
            d = ((info["ue"] - ue).abs() * q["mvm"]).amax(-1).nan_to_num(1.0, 1.0, 1.0)
            dv = torch.where(q["trk"] > 0, (rt - v).abs() / q["bandf"], torch.zeros_like(v)).amax(-1).nan_to_num(1.0, 1.0, 1.0)
            done = (d < EXC_TOL) & (dv < EXC_BAND)
            if bool((done | ~ok).all()):
                break
            ue, cur = info["ue"], (x, w, mp)
        ok = ok & okc & stable & done & self.signs(q)
        if not self.fast_train:
            ok = self.margin(q, x, w, mp, v, ok)
        q["rtgt"], q["zal"] = rt, zal
        return q, info, x, w, ok

    def response(self, x, w, mp, aa, mvm, dact, lags: int = LAGS) -> torch.Tensor:
        NCV, NMV, _, _, NDQ, NU = self.dims
        t, k = self.t, self.k
        _, _, A, B, C, D = self.M.linearise(x, w, mp)
        Phi, Gam = self.M.discrete(A, B)
        if bool(t["olev"].any()):
            lev = (t["oint"] & t["olev"][:, None])[:, :, None]
            S = self.M.follow(self.M.lasting(Phi), C, lev[:, :, 0])
            C = torch.where(t["olev"][:, None, None] & ~lev, C - S @ (C * lev), C)
            D = torch.where(t["olev"][:, None, None] & ~lev, D - S @ (D * lev), D)
        ar = torch.arange(k)
        Gc = torch.zeros(k, self.M.nx, NU + 1, dtype=F)
        Gc[ar[:, None, None], torch.arange(self.M.nx)[None, :, None], t["chan"][:, None, :]] = Gam * t["wscale"][:, None, :]
        Cr = torch.zeros(k, NCV + 1, self.M.nx, dtype=F)
        Cr[ar[:, None], t["orow"]] = C / t["rspan"][:, :, None]
        Dr = torch.zeros(k, NCV + 1, NU + 1, dtype=F)
        Dr[ar[:, None, None], t["orow"][:, :, None], t["chan"][:, None, :]] = D * t["wscale"][:, None, :] / t["rspan"][:, :, None]
        Gc, Cr, Dr = Gc[:, :, :NU], Cr[:, :NCV], Dr[:, :NCV, :NU]
        slope = torch.cat((mvm, dact), 1)
        a = torch.cat((aa, torch.zeros(k, NDQ, dtype=F)), 1)
        din = self.chans(t["din"].to(F))
        integ = (self.rows(t["oint"].to(F)) > 0)[:, :, None]
        X = torch.zeros(k, self.M.nx, NU, dtype=F)
        Fr = torch.zeros(k, lags + 1, NCV, NU, dtype=F)
        prev = torch.zeros(k, NCV, NU, dtype=F)
        for s in range(1, lags + 1):
            u = slope * torch.where(s - din >= 1, 1.0 - a ** (s - din).clamp_min(0.0), torch.zeros_like(a))
            X = Phi @ X + Gc * u[:, None, :]
            Y = Cr @ X + Dr * u[:, None, :]
            Fr[:, s] = torch.where(integ, t["tint"][:, None, None] * (Y - prev), Y)
            prev = Y
        return Fr

    def timescale(self, p, x, w, mp):
        _, NMV, _, _, _, _ = self.dims
        k = self.k
        Fr = self.response(x, w, mp, torch.zeros(k, NMV, dtype=F), p["mvm"], p["dact"])
        row = p["link"].argmax(1)
        s = torch.gather(Fr[:, :, :, :NMV], 2, row[:, None, None, :].expand(k, Fr.shape[1], 1, NMV))[:, :, 0, :]
        end = s[:, -1]
        r_n = s / torch.where(end.abs() > 1e-12, end, torch.ones_like(end))[:, None]
        t63 = torch.where((r_n >= 0.632).any(1), (r_n >= 0.632).to(torch.int64).argmax(1), torch.full((k, NMV), s.shape[1] - 1)).to(F)
        ig = torch.gather(p["integ"][:, :NMV], 1, row) > 0
        t63 = torch.where(ig | (p["mvm"] == 0), torch.ones_like(t63), t63)
        slow = (((s[:, -1] - s[:, -41]).abs() > 0.05 * s.abs().amax(1)) & ~ig & (p["mvm"] > 0)).any(-1)
        return t63.amax(-1).clamp(PR.T_RANGE[0], 100.0), slow

    def _start(self, r: Rng):
        NCV, NMV, ND, NQ, NDQ, NU = self.dims
        t, k = self.t, self.k
        U = r.u
        vc_cfg = self.valve_cfg
        r.bind(k)
        trk, zon, dvr, mvm, dact, dvsel = self.masks()
        prc, rstf = trk + zon, torch.zeros(k, NCV, dtype=F)
        z = lambda *s, v=0.0: torch.full((k, *s), v, dtype=F)  # noqa: E731
        band = self.rows(t["oband"] / t["rspan"], 0.02)
        nrm = lambda a, fill: self.rows((a - t["rlo"]) / t["rspan"], fill)  # noqa: E731
        lo, hi = nrm(t["olo"], -math.inf), nrm(t["ohi"], math.inf)
        inf = z(NCV, v=math.inf)
        ismv = t["ikind"] == 0
        slew = self.chans(torch.where(ismv, t["islew"] / (t["ihi"] - t["ilo"]).clamp_min(1e-12), torch.ones_like(t["ilo"])), 1.0)[:, :NMV].clamp(0.002, 0.5)
        dead = self.chans(t["din"].to(F))[:, None, :].expand(k, NCV, NU) * prc[:, :, None]
        p: dict[str, torch.Tensor] = dict(
            nm=t["nm"].to(F),
            trk=trk,
            zon=zon,
            dvr=dvr,
            prc=prc,
            mvm=mvm,
            dact=dact,
            uact=torch.cat((mvm, dact), 1),
            dvsel=dvsel.to(F),
            link=z(NCV, NMV),
            rst=rstf,
            spr=z(NMV),
            stock=z(NCV),
            iz=z(NCV),
            K=z(NCV, NU),
            p1r=z(NCV, NU, v=-0.2),
            p1i=z(NCV, NU),
            p2r=z(NCV, NU, v=-0.4),
            p2i=z(NCV, NU),
            beta=z(NCV, NU),
            first=z(NCV, NU, v=1.0),
            dead=dead.clone(),
            integ=self.rows(t["oint"].to(F)) * trk,
            tint=t["tint"][:, None].expand(k, NCV).clone(),
            lam=z(NCV),
            vc=z(NCV, v=0.5),
            nlag=z(NCV),
            tlag=z(NCV, v=1.0),
            wa=z(NCV),
            wb=z(NCV, v=0.5),
            wc=z(NCV, v=0.12),
            curve_kind=torch.full((k, NCV), CURVE_MONOTONE, dtype=torch.long),
            curve_br=z(NCV, v=1.0),
            bias=z(NCV),
            bandf=band,
            sband=band.clone(),
            disp_lo=z(NCV, v=0.0),
            disp_hi=z(NCV, v=1.0),
            gam=torch.where(r.bern(vc_cfg["curve"], k, NMV), U(k, NMV, lo=0.6, hi=1.7), z(NMV, v=1.0)),
            aa=torch.where(
                r.bern(vc_cfg["lag"], k, NMV),
                torch.exp(
                    -1.0
                    / (
                        r.logu(k, NMV, lo=0.3, hi=3.0)
                        if float(vc_cfg.get("lag_scale", 1.0)) == 1.0
                        else r.logu(
                            k,
                            NMV,
                            lo=0.3 * float(vc_cfg["lag_scale"]),
                            hi=3.0 * float(vc_cfg["lag_scale"]),
                        )
                    )
                ),
                z(NMV),
            )
            * mvm,
            slew=slew,
            c_seat=z(NMV),
            warp=z(),
            jload=z(),
            uref=z(v=0.5),
            kap=z(v=1.0),
            dlev=z(NDQ),
            lo=torch.where(zon > 0, lo, -inf),
            hi=torch.where(zon > 0, hi, inf),
            cvw=PR.draw_priority(r, trk, rstf),
            dt=t["dt"].clone(),
            T=z(v=10.0),
            rth=z(v=0.1),
            store=z(),
            arch=z(v=float(PR.ARCH.index("mechanism"))),
            linear=z(),
            mech=(t["pid"] + 1).to(F),
            fcap=z(NMV, v=1.0),
            fs=z(NMV),
            fd=z(NMV),
            ulo=z(NMV, v=PR.ULO),
            uhi=z(NMV, v=PR.UHI),
            u_margin=z(v=PR.U_MARGIN),
            u_peak=z(NMV),
            zal=z(NCV),
            tlo=torch.where(trk > 0, nrm(t["tlo"], 0.0), z(NCV)),
            thi=torch.where(trk > 0, nrm(t["thi"], 1.0), z(NCV, v=1.0)),
            mv_gain=z(NMV, v=1.0),
            din_shift=z(1, v=0.0),
        )
        ar = torch.arange(k)
        for j in range(NMV):
            p["link"][ar, j, j] = mvm[:, j]

        # Reuse cached nominal steady state per unique Plant (eliminates redundant Newton solves!)
        ny_m = self.M.ny
        yn_list, ok_list = [], []
        for q_pl in self.M.plants:
            _, yn1, ok1 = _nominal_steady(q_pl)
            if yn1.shape[1] < ny_m:
                yn1 = torch.nn.functional.pad(yn1, (0, ny_m - yn1.shape[1]))
            yn_list.append(yn1)
            ok_list.append(ok1)
        yn_all = torch.cat(yn_list, dim=0)[t["pid"]]
        okn = torch.cat(ok_list, dim=0)[t["pid"]]
        vn = self.rows((yn_all - t["rlo"]) / t["rspan"])
        tnom = torch.where(okn[:, None], torch.minimum(torch.maximum(vn, p["tlo"]), p["thi"]), 0.5 * (p["tlo"] + p["thi"])) * trk

        def cand(g: MechGroup, rc: Rng, pc: dict[str, torch.Tensor], tn_c: torch.Tensor, nominal: bool = False):
            tc, kc, Uc = g.t, g.k, rc.u
            zc = lambda *s, v=0.0: torch.full((kc, *s), v, dtype=F)  # noqa: E731
            trk_c, mvm_c, dact_c, pnom_c = pc["trk"], pc["mvm"], pc["dact"], g.M.pnom
            arc = torch.arange(kc)
            mp = pnom_c.clone() if nominal else tc["plo"] + (tc["phi"] - tc["plo"]) * Uc(kc, pnom_c.shape[1])
            dl = (
                zc(NDQ)
                if (nominal or NDQ == 0)
                else torch.cat((Uc(kc, ND, lo=-1.0, hi=1.0), Uc(kc, NQ, lo=-0.5, hi=0.5)), 1) * dact_c
            )
            tg = tn_c if nominal else (pc["tlo"] + (pc["thi"] - pc["tlo"]) * Uc(kc, NCV)) * trk_c
            q = dict(pc)
            q["dlev"] = dl
            q["rtgt"] = tg.clone()
            if nominal:
                # Allow nominal point of plants whose published nominal MV sits close to 0% or 100%
                q["ulo"] = torch.zeros_like(q["ulo"])
                q["uhi"] = torch.ones_like(q["uhi"])
                q["u_margin"] = torch.full_like(q["u_margin"], 0.005)
            q, info, x, w, ok = g.settle(q, tg, mp, None)
            K_dir = q.get("K_op", q["K"])
            G_pair = K_dir[:, :NMV, :NMV]
            order, lam = _mech_pairing(torch.where(torch.isfinite(G_pair), G_pair, torch.zeros_like(G_pair)), q["integ"], mvm_c, tc["rby"])
            link = zc(NCV, NMV)
            for j in range(NMV):
                link[arc, order[:, j], j] = mvm_c[:, j]
            q["link"] = link
            q["psign"] = torch.sign((K_dir[:, :, :NMV] * link).sum(1)) * mvm_c
            both = (trk_c[:, :NMV, None] > 0) & (mvm_c > 0)[:, None, :]
            q["fcap"] = 0.5 * PR.STICK_MAX / (info["G"].abs() * both).amax(1).clamp_min(1e-9)
            _st_sc = float(vc_cfg.get("stick_scale", 1.0))
            fs = (
                torch.where(rc.bern(vc_cfg["stick"], kc, NMV), Uc(kc, NMV, lo=0.002, hi=0.02), zc(NMV)) * mvm_c
                if _st_sc == 1.0
                else torch.where(rc.bern(vc_cfg["stick"], kc, NMV), Uc(kc, NMV, lo=0.002 * _st_sc, hi=0.02 * _st_sc), zc(NMV)) * mvm_c
            )
            q["fs"] = torch.minimum(fs, q["fcap"] if _st_sc == 1.0 else q["fcap"] * max(1.0, _st_sc))
            q["fd"] = q["fs"] * Uc(kc, NMV, lo=0.3, hi=1.0)
            ok = ok & ((lam >= PR.RGA_MIN).all(-1) | rc.bern(0.03, kc) | torch.full((kc,), nominal, dtype=torch.bool))
            if not nominal and not g.fast_train:
                ok = g.margin(q, x, w, mp, g.rows((g.M.y(x, w, mp) - tc["rlo"]) / tc["rspan"]), ok)
            return q, tg, info, mp, x, w, ok

        best = cand(self, r, p, tnom)
        for it in range(START_ROUNDS + 1):
            bad = (~best[-1]).nonzero().flatten()
            if bad.numel() == 0:
                break
            new = cand(self.view(bad), r.sub(bad), {key: v[bad] for key, v in p.items()}, tnom[bad], nominal=(it == START_ROUNDS))
            best = _put(best, new, bad, new[-1])
        return best

    def start(self, r: Rng):
        t, k = self.t, self.k
        r.bind(k)
        best = self._start(r)
        for _ in range(TASK_ROUNDS):
            bad = (~best[-1]).nonzero().flatten()
            if bad.numel() == 0:
                break
            rs = r.sub(bad)
            g = MechGroup.draw(
                rs,
                self.M.plants,
                t["pid"][bad],
                self.size,
                valve_cfg=self.valve_cfg,
                canonical_order=self.canonical_order,
                fast_train=self.fast_train,
            )
            new = g._start(rs)
            self.t = t = {key: v.index_copy(0, bad, g.t[key]) for key, v in t.items()}
            self.M = Mech(self.M.plants, t["pid"], dtype=F, _base=self.M._base, pace=t["pace"], more=self.M.more)
            best = _put(best, new, bad, torch.ones_like(new[-1]))
        if not bool(best[-1].all()):
            names = sorted({self.M.plants[int(i)].name for i in t["pid"][~best[-1]]})
            raise RuntimeError(f"no operable start for {int((~best[-1]).sum())} of {k} mechanistic episodes on {names}")
        p, tgt, info, mp, x, w, _ = best
        p = PR.derive(p)
        T, slow = self.timescale(p, x, w, mp)
        p["T"] = T
        p["rth"] = (self.chans(t["din"].to(F))[:, : p["mvm"].shape[1]] * p["mvm"]).sum(-1) / p["mvm"].sum(-1).clamp_min(1.0) / T
        self.slow = slow
        return p, tgt, info, mp, x, w

    def event(self, r: Rng, p, info, tgt, mp, kind, alpha, base=None, menu: Optional[PR.Menu] = None, turn=None):
        _, NMV, _, _, _, _ = self.dims
        t, k = self.t, self.k
        U = r.u
        k1 = kind[:, None]
        is_pr = (kind == PR.PROC) | (kind == PR.BOTH)
        heavy = (menu is not None) and (menu.heavy > 0 or menu.shift > 0)
        perm_shift = (menu is not None) and (menu.shift > 0)
        q = dict(p)
        a1 = alpha[:, None]
        npar = mp.shape[1]
        has = (t["phi"] > t["plo"]).to(F) * t["pev"]
        pick_p = r.bern(0.75 if heavy else 0.30, k, npar) | r.one_of(has > 0)
        plo, phi = t["plo"], t["phi"]
        if menu is not None and menu.proc != 1.0:
            nom = self.M.pnom
            plo = torch.where(plo > 0, torch.maximum(nom + (plo - nom) * menu.proc, 0.25 * plo), nom + (plo - nom) * menu.proc)
            phi = nom + (phi - nom) * menu.proc
        mpc = torch.where(is_pr[:, None] & pick_p & (has > 0), mp + a1 * (plo + (phi - plo) * U(k, npar) - mp), mp)
        if heavy:
            # Keep open-loop integrating plants (e.g. boiler drum level) gentle on mp drift so Hold never integrates into trip
            has_ig = (p["integ"] > 0).any(-1)[:, None]
            mpc = torch.where(has_ig & is_pr[:, None] & pick_p & (has > 0), mp + 0.20 * a1 * (plo + (phi - plo) * U(k, npar) - mp), mpc)
        sh = r.bern(self.valve_cfg["wear"], k, 2) & is_pr[:, None]
        if menu is not None and menu.drop:
            sh = sh & torch.tensor([name not in menu.drop for name in ("curve", "friction")])[None]
        if heavy:
            # Monotone realistic industrial installed-valve-authority drift (±35%–65%, no 3.8x blowups)
            already_hi = p["mv_gain"] > 1.05
            already_lo = p["mv_gain"] < 0.95
            go_hi = torch.where(already_hi, torch.ones_like(already_hi), torch.where(already_lo, torch.zeros_like(already_lo), r.bern(0.50, k, NMV)))
            target_gain = torch.where(go_hi, U(k, NMV, lo=1.35, hi=1.65), U(k, NMV, lo=0.55, hi=0.72))
            _gd_sc = float(self.valve_cfg.get("gain_drift_scale", 1.0))
            if _gd_sc != 1.0:
                target_gain = (1.0 + _gd_sc * (target_gain - 1.0)).clamp(0.30, 2.40)
            q["mv_gain"] = torch.where(
                is_pr[:, None] & (p["mvm"] > 0),
                p["mv_gain"] + a1 * (target_gain - p["mv_gain"]),
                p["mv_gain"],
            )
            target_din = r.randint(1, 2, k).to(F)[:, None]
            q["din_shift"] = torch.where(
                is_pr[:, None],
                torch.maximum(p["din_shift"], (a1 * target_din).round()),
                p["din_shift"],
            )
            wear_mv = (
                (r.bern(0.40, k, NMV) | r.one_of(p["mvm"] > 0)).to(F)
                * p["mvm"]
                * sh[:, 1, None].to(F)
            )
            _st_sc_ev = float(self.valve_cfg.get("stick_scale", 1.0))
            fs = (
                torch.minimum(a1 * U(k, NMV, lo=0.002, hi=0.012), 0.60 * p["fcap"])
                if _st_sc_ev == 1.0
                else torch.minimum(a1 * U(k, NMV, lo=0.002 * _st_sc_ev, hi=0.012 * _st_sc_ev), min(1.5, 0.60 * _st_sc_ev) * p["fcap"])
            )
            q["fs"] = torch.where(wear_mv > 0, torch.maximum(p["fs"], fs), p["fs"])
            q["fd"] = torch.where(wear_mv > 0, torch.minimum(torch.maximum(p["fd"], fs * U(k, NMV, lo=0.35, hi=0.90)), q["fs"]), p["fd"])
        else:
            q["gam"] = torch.where(sh[:, 0, None] & (p["gam"] != 1.0), (p["gam"] * torch.exp(a1 * U(k, NMV, lo=-0.22, hi=0.22))).clamp(0.6, 1.7), p["gam"])
            one_mv = torch.nn.functional.one_hot(r.randint(0, NMV - 1, k), NMV).to(F) * p["mvm"] * sh[:, 1, None].to(F)
            fs = torch.minimum(a1 * U(k, NMV, lo=0.002, hi=0.02), p["fcap"])
            q["fs"] = torch.where(one_mv > 0, torch.maximum(p["fs"], fs), p["fs"])
            q["fd"] = torch.where(one_mv > 0, torch.minimum(torch.maximum(p["fd"], fs * U(k, NMV, lo=0.3, hi=1.0)), q["fs"]), p["fd"])
        if base is not None and not perm_shift:
            back = (r.bern(PR.RESTORE_P, k) & is_pr)[:, None]
            mpc = torch.where(back, torch.where(pick_p & (has > 0), base[1], mp), mpc)
            valves = r.bern(0.50, k)[:, None]
            for key in ("gam", "fs", "fd"):
                q[key] = torch.where(back, torch.where(valves, base[0][key], p[key]), q[key])
        tn, _ = PR.draw_move(r, p, info, tgt, menu, turn)
        trk = p["trk"] > 0
        tn = torch.where(trk, torch.minimum(torch.maximum(tn, p["tlo"]), p["thi"]), tn)
        is_sp = (kind == PR.SP) | (kind == PR.BOTH)
        big = ~is_sp | (((tn - tgt).abs() / p["bandf"] * p["trk"]).amax(-1) >= PR.MOVE_MIN * (1.0 if menu is None else min(1.0, menu.move)))
        tn = torch.where(is_sp[:, None], tn, tgt)
        is_ld = (kind == PR.LOAD) | (kind == PR.DV)
        dl, eff = PR.draw_load(r, p, info, tgt, kind == PR.DV, menu)
        big = big & (~is_ld | (eff >= PR.LOAD_MIN * (1.0 if menu is None else min(1.0, menu.step))))
        q["dlev"] = torch.where(is_ld[:, None], dl, p["dlev"])
        q["cvw"] = torch.where(k1 == PR.PRIO, PR.draw_priority(r, p["trk"], p["rst"], prob=1.0), p["cvw"])
        y, b = info["y"], p["bandf"]
        lo = y - b * r.logu(k, tgt.shape[1], lo=1.5, hi=40.0)
        hi = y + b * r.logu(k, tgt.shape[1], lo=1.5, hi=40.0)
        q["lo"] = torch.where((k1 == PR.LIMIT) & torch.isfinite(p["lo"]), lo, p["lo"])
        q["hi"] = torch.where((k1 == PR.LIMIT) & torch.isfinite(p["hi"]), hi, p["hi"])
        return q, tn, big, mpc

    def episode(self, r: Rng, exc_p: float, tail=None, keep=None, menu: Optional[PR.Menu] = None, nseg: int = NSEG):
        k = self.k
        seg_k = torch.full((k, nseg), BIG, dtype=torch.long)
        kinds = torch.full((k, nseg), -1, dtype=torch.long)
        delay = torch.zeros(k, nseg, dtype=torch.long)
        ramp = torch.zeros(k, nseg, dtype=torch.long)
        if menu is not None and menu.exc is not None:
            exc_p = menu.exc
        lz = torch.zeros(k, dtype=torch.long)
        if tail is None:
            cur = self.start(r)
            hist = [cur]
            seg_k[:, 0] = 0
            before, before_m, last_m = cur, (lz - 1, lz - 1, lz, lz), (lz, lz - 1, lz, lz)
        else:
            r.bind(k)
            before, cur = tail["before"], tail["cur"]
            hist = [tail["base"], before, cur]
            before_m = tuple(x.clone() for x in tail["before_m"])
            last_m = tuple(x.clone() for x in tail["last_m"])
            before_m[0].sub_(HORIZON)
            last_m[0].sub_(HORIZON)
            for j, mm in ((1, before_m), (2, last_m)):
                seg_k[:, j], kinds[:, j], delay[:, j], ramp[:, j] = mm
            seg_k[:, 0] = seg_k[:, 1] - 1
        p = cur[0]
        mix = PR.event_kinds(r, p, menu=menu)
        none_ev = torch.zeros(k, dtype=torch.bool)
        speed = torch.ones(k, dtype=F)
        if menu is not None:
            mix, speed, none_ev = PR.pacing(mix, menu)
        ts = PR.settling(p)
        glo, ghi = ts.clamp(40.0, 150.0), (2.5 * ts).clamp(80.0, 300.0)
        if tail is None:
            kk = r.randint(PR.FIRST_EVENT[0], PR.FIRST_EVENT[1], k)
            away = torch.zeros(k, dtype=torch.bool)
            home = cur
            nsp = lz.clone()
        else:
            kk = (tail["k"] - HORIZON).clamp_min(1)
            away, home, nsp = tail["away"].clone(), tail["home"], tail["turn"].clone()

        merge = lambda cond, new, old: tuple({key: _pick(cond, a[key], b[key]) for key in b} if isinstance(b, dict) else _pick(cond, a, b) for a, b in zip(new, old))  # noqa: E731
        shift_quota: Optional[torch.Tensor] = None
        if menu is not None and menu.shift > 0:
            q_val = 1 if float(menu.shift) <= 1.0 else int(round(float(menu.shift)))
            shift_quota = torch.where(r.bern(min(1.0, float(menu.shift)), k), torch.full((k,), q_val, dtype=torch.long), torch.zeros(k, dtype=torch.long))
        for e in range(len(hist), nseg):
            p, tgt, info, mp, x, w = cur
            exists = (kk < HORIZON - 30) & ~none_ev
            kind = r.cat_rows(mix)
            if shift_quota is not None:
                force_shift = (shift_quota > 0) & exists & ~away
                shift_kind = torch.where(r.bern(0.55, k), torch.full_like(kind, PR.BOTH), torch.full_like(kind, PR.PROC))
                kind = torch.where(force_shift, shift_kind, kind)
            ok = torch.zeros(k, dtype=torch.bool)
            nxt = cur
            for a_val in PR.ALPHA:
                idx = (exists & ~ok & ~away).nonzero().flatten()
                if idx.numel() == 0:
                    break
                g = self.view(idx)
                sub = lambda a_: {key: v[idx] for key, v in a_.items()} if isinstance(a_, dict) else a_[idx]  # noqa: E731
                pc, tc, big, mpc = g.event(
                    r.sub(idx),
                    sub(p),
                    sub(info),
                    tgt[idx],
                    mp[idx],
                    kind[idx],
                    torch.full((idx.numel(),), a_val, dtype=F),
                    None if tail is None else (sub(hist[0][0]), hist[0][3][idx]),
                    menu,
                    nsp[idx] if menu is not None and menu.turn else None,
                )
                pc, infc, xc, wc, okc = g.settle(pc, tc, mpc, (x[idx], w[idx], mp[idx]))
                okc = g.reach(pc, mpc, x[idx], w[idx], xc, wc, okc & big)
                nxt = _put(nxt, (pc, tc, infc, mpc, xc, wc), idx, okc)
                ok[idx[okc]] = True
            pn = nxt[0]
            pn["rtgt"] = torch.where(ok[:, None] & (pn["trk"] > 0), nxt[1], pn["rtgt"])
            nsp = nsp + (ok & ((kind == PR.SP) | (kind == PR.BOTH))).long()
            if shift_quota is not None:
                did_shift = ok & ((kind == PR.PROC) | (kind == PR.BOTH))
                shift_quota = (shift_quota - did_shift.long()).clamp_min(0)
            out = torch.zeros(k, dtype=torch.bool)
            gone = torch.zeros(k, dtype=torch.bool)
            if menu is not None and menu.pulse > 0:
                gone = ok & ((kind == PR.LOAD) | (kind == PR.DV) | (kind == PR.PROC)) & r.bern(menu.pulse, k)
            idx = (exists & ~away & ~gone & r.bern(exc_p, k)).nonzero().flatten() if e < nseg - 1 else out.nonzero().flatten()
            for _ in range(PR.EXC_TRIES):
                if idx.numel() == 0:
                    break
                sub = lambda a_: {key: v[idx] for key, v in a_.items()} if isinstance(a_, dict) else a_[idx]  # noqa: E731
                px, tx, infx, kx, okx = PR.draw_excursion(r.sub(idx), sub(p), sub(info), tgt[idx])
                g = self.view(idx)
                px, infx, xx, wx, okc = g.settle_constrained(px, tx, mp[idx], (x[idx], w[idx], mp[idx]), infx)
                okx = g.reach(px, mp[idx], x[idx], w[idx], xx, wx, okx & okc)
                nxt = _put(nxt, (px, tx, infx, mp[idx], xx, wx), idx, okx)
                kind = _put((kind,), (kx,), idx, okx)[0]
                out[idx[okx]] = True
                idx = idx[~okx]
            ok = ok | out
            home = merge(out | gone, cur, home)
            back = away & exists
            nxt = merge(back, home, nxt)
            kind = torch.where(back, torch.full_like(kind, PR.RETURN), kind)
            ok = ok | back
            away = (away & ~exists) | out | gone
            before, before_m = merge(exists, cur, before), merge(exists, last_m, before_m)
            prev, cur = cur, nxt
            p, tgt, info, mp, x, w = cur
            hist.append(cur)
            seg_k[:, e] = torch.where(exists, kk, torch.full_like(kk, BIG))
            kinds[:, e] = torch.where(ok, kind, torch.full_like(kind, -1))
            delay[:, e] = r.randint(PR.RENEW[0], PR.RENEW[1], k)
            gap = (glo + (ghi - glo) * r.u(k)).floor().long()
            if menu is not None:
                gap = PR.down(gap.to(F) / speed).long().clamp_min(PR.MIN_GAP)
            ramp[:, e] = torch.where(r.bern(PR.RAMP_P, k), torch.minimum(r.logu(k, lo=5.0, hi=120.0), 0.8 * gap.to(F)).long(), torch.zeros_like(gap))
            travel = ((info["un"] - prev[2]["un"]).abs() / p["slew"] * p["mvm"]).amax(-1)
            gap = torch.maximum(gap, PR.down(PR.TRAVEL * travel + 0.5 * glo / (1.0 if menu is None else speed)).long())
            stay_t = PR.down(PR.lineout(p, prev[2], info, ramp[:, e].to(F)) + PR.STAY * ts).long()
            gap = torch.where(out, torch.maximum(gap, stay_t), gap)
            last_m = merge(exists, (kk, kinds[:, e], delay[:, e], ramp[:, e]), last_m)
            kk = torch.where(exists, kk + gap, kk)
        if keep is not None:
            keep.update(base=hist[0], before=before, before_m=before_m, last_m=last_m, cur=cur, home=home, away=away, k=kk, turn=nsp)
        segs, tgts, infos, mps, xs, ws = ([h[i] for h in hist] for i in range(6))
        return (segs, tgts, infos, seg_k, kinds, delay, ramp), (torch.stack(mps, 1), torch.stack(xs, 1), torch.stack(ws, 1))


# ---------------------------------------------------------------- build_mech & next_mech_window
def _draw_mech_actuator_faults(
    r: Rng,
    p0: Mapping[str, torch.Tensor],
    k_first: torch.Tensor,
    prob: float,
    dev: torch.device,
    dtype: torch.dtype,
) -> Optional[FaultSpec]:
    """Attach strictly actuator-side slew-degradation FaultSpec (sluggish/fouled control valves).

    Never alters Hold (which makes zero moves) and never injects synthetic sensor spoofing.
    """
    if prob <= 0.0:
        return None
    n, ncv = p0["trk"].shape
    nmv = p0["mvm"].shape[1]
    slots = 2
    mvm_b = p0["mvm"] > 0
    nm = mvm_b.sum(-1)
    has_f = r.bern(min(1.0, float(prob)), n) & (nm >= 1)
    if not bool(has_f.any()):
        return None

    active = torch.zeros(n, slots, dtype=torch.bool)
    kind = torch.full((n, slots), FAULT_SLEW_DEGRADE, dtype=torch.long)
    row_mask = torch.zeros(n, slots, ncv, dtype=torch.bool)
    mv_mask = torch.zeros(n, slots, nmv, dtype=torch.bool)
    k0 = torch.zeros(n, slots, dtype=torch.long)
    dur = torch.zeros(n, slots, dtype=torch.long)
    param = torch.ones(n, slots, dtype=F)
    flagged = torch.zeros(n, slots, dtype=torch.bool)

    m1 = r.one_of(mvm_b)
    m2_cand = mvm_b & ~m1
    m2 = r.one_of(torch.where(m2_cand.any(1, keepdim=True), m2_cand, mvm_b))

    k_lo = torch.maximum(k_first.cpu().long(), torch.full((n,), 35, dtype=torch.long)).clamp_max(HORIZON - 120)
    d0 = r.randint(140, 260, n)
    span0 = (HORIZON - 40 - d0 - k_lo).clamp_min(1).to(F)
    k_s0 = (k_lo.to(F) + r.u(n) * span0).floor().long().clamp(35, HORIZON - 90)
    a0 = r.u(n, lo=0.40, hi=0.65)

    active[:, 0] = has_f
    mv_mask[:, 0] = torch.where(has_f[:, None], m1, mv_mask[:, 0])
    k0[:, 0] = torch.where(has_f, k_s0, k0[:, 0])
    dur[:, 0] = torch.where(has_f, d0, dur[:, 0])
    param[:, 0] = torch.where(has_f, a0, param[:, 0])

    has_s2 = has_f & (nm >= 2) & r.bern(0.45, n)
    d1 = r.randint(120, 240, n)
    k_s1 = (k_s0 + r.randint(10, 70, n)).clamp(45, HORIZON - 80)
    a1 = r.u(n, lo=0.45, hi=0.70)
    active[:, 1] = has_s2
    mv_mask[:, 1] = torch.where(has_s2[:, None], m2, mv_mask[:, 1])
    k0[:, 1] = torch.where(has_s2, k_s1, k0[:, 1])
    dur[:, 1] = torch.where(has_s2, d1, dur[:, 1])
    param[:, 1] = torch.where(has_s2, a1, param[:, 1])

    return FaultSpec(
        active=active.to(dev),
        kind=kind.to(dev),
        row_mask=row_mask.to(dev),
        mv_mask=mv_mask.to(dev),
        k0=k0.to(dev),
        dur=dur.to(dev),
        param=param.to(dev, dtype),
        flagged=flagged.to(dev),
    )


def _assemble_mech_batch(
    *,
    n: int,
    seed: int,
    dims: tuple[int, int, int, int],
    groups: list[MechGroup],
    parts: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
    res: list[tuple],
    tails: list[dict[str, Any]],
    field: dict[str, torch.Tensor],
    s0: int,
    nseg: int,
    dmax: int,
    device: Union[str, torch.device],
    dtype: torch.dtype,
    permute_slots: bool,
    blind: bool,
    quiet: bool,
    exc_p: float,
    menu: Optional[PR.Menu],
    r_init: Rng,
    r_perm: Rng,
    row_perm_override: Optional[torch.Tensor] = None,
    mv_perm_override: Optional[torch.Tensor] = None,
    window_idx: int = 0,
    actuator_fault_prob: float = 0.0,
    faults_prob: float = 0.0,
    u_anchor_override: Optional[torch.Tensor] = None,
    q_anchor_override: Optional[torch.Tensor] = None,
    fast_train: bool = False,
    preserve_track_limits: bool = False,
) -> ProcessBatch:
    NCV, NMV, ND, NQ, NDQ, NU = PR.sizes_of(dims)
    cat = lambda xs: {q: torch.cat([x[q] for x in xs]) for q in xs[0]} if isinstance(xs[0], dict) else torch.cat(xs)  # noqa: E731
    segs = [cat([o[0][e] for o in res]) for e in range(nseg)]
    tgts = [cat([o[1][e] for o in res]) for e in range(nseg)]
    infos = [cat([o[2][e] for o in res]) for e in range(nseg)]
    seg_k = cat([o[3] for o in res])
    kinds = cat([o[4] for o in res])
    ramp = cat([o[6] for o in res])

    if quiet:
        field = {k_: torch.zeros_like(v_) for k_, v_ in field.items()}
    if menu is not None and menu.wander != 1.0 and NDQ > 0:
        field = dict(field)
        field["ou_s"] = field["ou_s"] * menu.wander
        field["per_amp"] = field["per_amp"] * menu.wander
        field["pulse_amp"] = field["pulse_amp"] * menu.wander

    dev = torch.device(device)
    to = lambda a: a.to(dev, dtype)  # noqa: E731
    p0 = segs[0]
    heavy_drift = (menu is not None) and (menu.heavy > 0 or menu.shift > 0)
    seg_fields = (PR.SEG_FIELDS + ("mv_gain", "din_shift")) if heavy_drift else PR.SEG_FIELDS
    lay, _ = pack_layout(p0, seg_fields)
    P_flat = to(torch.stack([flatten_fields(p, seg_fields) for p in segs], 1))
    tasks = [PR.task_arrays(p, t) for p, t in zip(segs, tgts)]
    decl_lo_all = torch.cat([g.declared_cv_limits()[0] for g in groups], 0)
    decl_hi_all = torch.cat([g.declared_cv_limits()[1] for g in groups], 0)
    if preserve_track_limits:
        trk_lo_n_parts, trk_hi_n_parts, trk_hlo_parts, trk_hhi_parts = [], [], [], []
        for g in groups:
            ln, hn, hlo, hhi = g.track_limit_bounds_norm()
            trk_lo_n_parts.append(ln)
            trk_hi_n_parts.append(hn)
            trk_hlo_parts.append(hlo)
            trk_hhi_parts.append(hhi)
        trk_lo_n = torch.cat(trk_lo_n_parts, 0)
        trk_hi_n = torch.cat(trk_hi_n_parts, 0)
        trk_has_lo = torch.cat(trk_hlo_parts, 0)
        trk_has_hi = torch.cat(trk_hhi_parts, 0)
        for tk in tasks:
            tk["lo"] = torch.where(trk_has_lo, trk_lo_n, tk["lo"])
            tk["hi"] = torch.where(trk_has_hi, trk_hi_n, tk["hi"])
            tk["plo"] = torch.where(trk_has_lo, trk_lo_n, tk["plo"])
            tk["phi"] = torch.where(trk_has_hi, trk_hi_n, tk["phi"])
    hold_k = (seg_k + PR.compute_allowances(segs, infos, tasks, field, seg_k, kinds, ramp)).to(dev)
    tlay, _ = pack_layout(tasks[0], PR.TASK_FIELDS)
    T_flat = to(torch.stack([flatten_fields(t, PR.TASK_FIELDS) for t in tasks], 1))
    seg_k_d, kinds_d, ramp_d = seg_k.to(dev), kinds.to(dev), to(ramp)
    k_first = seg_k_d[:, s0 + 1].clamp(0, HORIZON) if nseg > s0 + 1 else torch.zeros(n, dtype=torch.long, device=dev)
    line = [PR.lineout(p0, infos[max(e - 1, 0)], infos[e], ramp[:, e].to(F)) for e in range(nseg)]
    settled_k = (seg_k + PR.up(torch.stack(line, 1)).long()).to(dev)

    keep_c = (
        "trk",
        "zon",
        "dvr",
        "prc",
        "mvm",
        "dact",
        "uact",
        "link",
        "rst",
        "spr",
        "stock",
        "iz",
        "integ",
        "tint",
        "lam",
        "vc",
        "nlag",
        "bias",
        "bandf",
        "sband",
        "aa",
        "slew",
        "c_seat",
        "warp",
        "uref",
        "kap",
        "dt",
        "nm",
        "T",
        "rth",
        "store",
        "arch",
        "linear",
        "mech",
        "psign",
    )
    c: dict[str, torch.Tensor] = {q: to(p0[q]) for q in keep_c}
    c.update({q: to(v) for q, v in field.items()})
    c["rowm"] = to(((p0["prc"] + p0["dvr"]) > 0).to(F))
    c["jload"] = p0["jload"].long().to(dev)
    c["dvsel"] = p0["dvsel"].long().to(dev)
    c["curve_kind"] = p0["curve_kind"].long().to(dev)
    c["mrow"] = to(p0["prc"] * (p0["mech"] > 0)[:, None].to(F))

    # Build MechGroupRuntime list + initial mechanistic state mx
    mgs: list[MechGroupRuntime] = []
    max_nx = max((g.M.nx for g in groups), default=1)
    mx = torch.zeros(n, max_nx, dtype=dtype, device=dev)
    plant_names_per_ep: list[str] = []
    unit_row_names: list[tuple[str, ...]] = []
    unit_mv_names: list[tuple[str, ...]] = []
    unit_row_units: list[tuple[str, ...]] = []
    unit_mv_units: list[tuple[str, ...]] = []
    cv_offs, cv_scs, mv_offs, mv_scs = [], [], [], []
    for g, (a_off, gP, gxs, _) in zip(groups, parts):
        t = g.t
        idx_g = (a_off + torch.arange(g.k, dtype=torch.long)).to(dev)
        x0_g = to(gxs[:, s0])
        mgs.append(
            MechGroupRuntime(
                idx=idx_g,
                ar=torch.arange(g.k, dtype=torch.long, device=dev),
                m=Mech(g.M.plants, t["pid"], device=dev, dtype=dtype, _base=g.M._base, pace=t["pace"], more=g.M.more),
                din=t["din"].to(dev),
                chan=t["chan"].to(dev),
                wbase=to(t["wbase"]),
                wscale=to(t["wscale"]),
                rlo=to(t["rlo"]),
                rspan=to(t["rspan"]),
                orow=t["orow"].to(dev),
                P=to(gP),
                x0=x0_g,
            )
        )
        mx[idx_g, : g.M.nx] = x0_g
        plant_names_per_ep.extend(g.M.plants[int(pid_i)].name for pid_i in t["pid"].tolist())
        for ep_local in range(g.k):
            rn_ep, mn_ep = g.channel_names(ep_local)
            ru_ep, mu_ep = g.channel_units(ep_local)
            unit_row_names.append(rn_ep)
            unit_mv_names.append(mn_ep)
            unit_row_units.append(ru_ep)
            unit_mv_units.append(mu_ep)
        co, cs, mo, ms = g.physical_affine()
        cv_offs.append(co)
        cv_scs.append(cs)
        mv_offs.append(mo)
        mv_scs.append(ms)

    phys_map = dict(
        cv_offset=to(torch.cat(cv_offs, 0)),
        cv_scale=to(torch.cat(cv_scs, 0)),
        mv_offset=to(torch.cat(mv_offs, 0)),
        mv_scale=to(torch.cat(mv_scs, 0)),
    )

    un, v = infos[s0]["un"], infos[s0]["v"]
    if window_idx == 0 and not heavy_drift:
        off = r_init.bern(0.0 if quiet else 0.50, n)[:, None]
        u0 = torch.where(off, torch.minimum(torch.maximum(un + r_init.u(n, NMV, lo=-0.15, hi=0.15), p0["ulo"]), p0["uhi"]), un) * p0["mvm"]
    else:
        u0 = un * p0["mvm"]
    if heavy_drift:
        u_anc = u_anchor_override if u_anchor_override is not None else u0
        q_anc = q_anchor_override if q_anchor_override is not None else valve_flow(u0, p0["gam"], p0["mvm"])
        c["u_anchor"] = to(u_anc)
        c["q_anchor"] = to(q_anc)
    else:
        u_anc = q_anc = None
    start = dict(un=to(un), u=to(u0), v=to(v), ue=to(infos[s0]["ue"]), tgt=to(tgts[s0]), mx=mx)

    if row_perm_override is not None:
        row_perm = row_perm_override.to(dev, torch.long)
        mv_perm = mv_perm_override.to(dev, torch.long) if mv_perm_override is not None else None
    elif permute_slots:
        row_perm = torch.argsort(r_perm.u(n, NCV), dim=-1).to(dev)
        mv_perm = torch.argsort(r_perm.u(n, NMV), dim=-1).to(dev)
    else:
        row_perm = None
        mv_perm = None

    # Friendly channel names when homogeneous single plant
    unique_names = set(plant_names_per_ep)
    if len(unique_names) == 1 and len(groups) == 1:
        rnames, mnames = groups[0].channel_names()
    else:
        rnames = tuple(f"cv_{i}" for i in range(NCV))
        mnames = tuple(f"mv_{j}" for j in range(NMV))

    mech_tail = dict(
        groups=groups,
        tails=tails,
        field={k_: v_.clone() for k_, v_ in field.items()},
        dims=dims,
        nseg=nseg,
        dmax=dmax,
        exc_p=exc_p,
        quiet=quiet,
        blind=blind,
        permute_slots=permute_slots,
        row_perm=row_perm.cpu() if row_perm is not None else None,
        mv_perm=mv_perm.cpu() if mv_perm is not None else None,
        menu=menu,
        seed=int(seed),
        window=window_idx,
        actuator_fault_prob=float(actuator_fault_prob),
        faults_prob=float(faults_prob),
        u_anchor=u_anc.cpu() if u_anc is not None else None,
        q_anchor=q_anc.cpu() if q_anc is not None else None,
        fast_train=bool(fast_train),
        preserve_track_limits=bool(preserve_track_limits),
    )

    fault_parts: list[FaultSpec] = []
    if float(actuator_fault_prob) > 0.0:
        fs_act = _draw_mech_actuator_faults(r_init.fork(), p0, k_first, float(actuator_fault_prob), dev, dtype)
        if fs_act is not None:
            fault_parts.append(fs_act)
    if float(faults_prob) > 0.0:
        fs_gen = PR.draw_faults(r_init.fork(), p0, k_first.cpu(), prob=float(faults_prob))
        if bool(fs_gen.active.any()):
            fault_parts.append(fs_gen.to(dev, dtype))
    if len(fault_parts) == 0:
        fault_spec = None
    elif len(fault_parts) == 1:
        fault_spec = fault_parts[0]
    else:
        fault_spec = FaultSpec.combine(fault_parts)

    batch = ProcessBatch(
        n=n,
        dims=dims,
        P=P_flat,
        lay=lay,
        T=T_flat,
        tlay=tlay,
        c=c,
        start=start,
        seg_k=seg_k_d,
        kinds=kinds_d,
        ramp=ramp_d,
        hold_k=hold_k,
        k_first=k_first,
        settled_k=settled_k,
        tgt_ramp=None,
        s0=s0,
        dmax=dmax,
        seed=int(seed) + 90_001,
        mech_groups=mgs,
        faults=fault_spec,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=blind,
        row_names=rnames,
        mv_names=mnames,
        meta=dict(
            plant_names=tuple(plant_names_per_ep),
            unit_plant_names=tuple(plant_names_per_ep),
            unit_row_names=tuple(unit_row_names),
            unit_mv_names=tuple(unit_mv_names),
            unit_row_units=tuple(unit_row_units),
            unit_mv_units=tuple(unit_mv_units),
            declared_cv_lo=to(decl_lo_all),
            declared_cv_hi=to(decl_hi_all),
            preserve_track_limits=bool(preserve_track_limits),
            phys_map=phys_map,
            mech_tail=mech_tail,
            window=window_idx,
        ),
    )

    # Guard off-equilibrium k=0 MV perturbations against unavoidable Hold startup trips
    # Slice ONLY episodes with nonzero initial offset and shrink ONLY tripping episodes!
    if window_idx == 0:
        off_mask = (start["u"] - start["un"]).abs().amax(-1) > 1e-9
        if bool(off_mask.any()):
            from hflash.core.step import reset as _sim_reset, step_pure as _sim_step_pure

            u_nom = start["un"].clone()
            u_cur = start["u"].clone()
            du_orig = u_cur - u_nom
            cand_idx = off_mask.nonzero().flatten()
            guard_steps = 16
            for shrink in (0.5, 0.25, 0.0):
                if cand_idx.numel() == 0:
                    break
                batch.start["u"] = u_cur
                sub_b = batch if cand_idx.numel() == n else batch.select_units(cand_idx.tolist())
                st_chk = _sim_reset(sub_b, calm=True)
                zero_a = torch.zeros(sub_b.n, NMV, dtype=batch.dtype, device=dev)
                bad_sub = torch.zeros(sub_b.n, dtype=torch.bool, device=dev)
                for kk in range(guard_steps):
                    st_chk, out_chk = _sim_step_pure(
                        sub_b, st_chk, zero_a, kk, guard_mode="adaptive_fast", calm=True, unpermute=False
                    )
                    bad_sub = bad_sub | out_chk.fail | out_chk.trip
                if not bool(bad_sub.any()):
                    break
                bad_global = cand_idx[bad_sub]
                u_cur[bad_global] = u_nom[bad_global] + shrink * du_orig[bad_global]
                cand_idx = bad_global
            batch.start["u"] = u_cur

    return batch


def build_mech(
    n: int,
    seed: int = 0,
    plants: Union[str, Sequence[Union[str, Plant]]] = ("qtank",),
    dims: Optional[Union[str, Sequence[int]]] = None,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    nseg: int = NSEG,
    dmax: int = DMAX,
    permute_slots: bool = True,
    include_contrib: bool = True,
    weights: Optional[Sequence[float]] = None,
    exc_p: float = PR.EXC_P,
    quiet: bool = False,
    blind: bool = False,
    menu: Optional[PR.Menu] = None,
    pace_range: tuple[float, float] = PACE,
    valve_cfg: Optional[dict[str, float]] = None,
    canonical_order: bool = False,
    add_delay: bool = True,
    dv_delay_max: int = 0,
    stratified: bool = False,
    actuator_fault_prob: float = 0.0,
    faults_prob: float = 0.0,
    periodic_disturbance: bool = False,
    fast_train: bool = False,
    preserve_track_limits: bool = False,
) -> ProcessBatch:
    """Wrap any 1..38+ registered mechanistic plant families into a standard `ProcessBatch`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    plant_objs = pool(plants, include_contrib=include_contrib)
    if not plant_objs:
        raise ValueError("plants must resolve to at least one Plant")
    dims_4 = _auto_dims(plant_objs, dims)

    r = Rng(seed, device="cpu", dtype=F)
    rc, rf, ri, rp = r.fork(), r.fork(), r.fork(), r.fork()
    if stratified and weights is None:
        rc.bind(n)
        n_fams = len(plant_objs)
        reps, rem = divmod(n, n_fams)
        parts_pid = [torch.arange(n_fams, dtype=torch.long).repeat(reps)] if reps > 0 else []
        if rem > 0:
            r_rem = Rng(seed ^ 0x9E3779B9, device="cpu", dtype=F)
            perm = torch.argsort(r_rem.u(n_fams))[:rem]
            parts_pid.append(perm.to(torch.long))
        pid = torch.sort(torch.cat(parts_pid)).values
    else:
        pid = torch.sort(rc.cat(n, weights or (1.0,) * len(plant_objs))).values
    tab_sizes = [int(q.table("fj").count.sum()) for q in plant_objs]
    # Split small-plant buckets by (substeps, refresh) so fast plants never pay 16x stiff-plant substeps!
    bucket_keys: dict[tuple[int, int, int], int] = {}
    plant_buckets: list[int] = []
    for i, (q, s) in enumerate(zip(plant_objs, tab_sizes)):
        bkey = (0, int(q.substeps), int(q.refresh)) if s <= BUCKET else (i + 1, int(q.substeps), int(q.refresh))
        if bkey not in bucket_keys:
            bucket_keys[bkey] = len(bucket_keys)
        plant_buckets.append(bucket_keys[bkey])
    bucket = torch.tensor(plant_buckets, dtype=torch.long)[pid]

    groups: list[MechGroup] = []
    parts: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    res: list[tuple] = []
    tails: list[dict[str, Any]] = []
    offset = 0
    for b_id in bucket.unique().tolist():
        ids = pid[bucket == b_id]
        use = ids.unique().tolist()
        k_g = int(ids.numel())
        sub_plants = [plant_objs[i] for i in use]
        local_pid = torch.searchsorted(torch.tensor(use, dtype=torch.long), ids)
        rg = rc.sub(offset + torch.arange(k_g))
        g = MechGroup.draw(
            rg,
            sub_plants,
            local_pid,
            dims_4,
            pace_range=pace_range,
            valve_cfg=valve_cfg,
            canonical_order=canonical_order,
            add_delay=add_delay,
            dv_delay_max=dv_delay_max,
            fast_train=fast_train,
        )
        tl: dict[str, Any] = {}
        ep_out, (gP, gxs, gws) = g.episode(rg, exc_p, tail=None, keep=tl, menu=menu, nseg=nseg)
        groups.append(g)
        parts.append((offset, gP, gxs, gws))
        res.append(ep_out)
        tails.append(tl)
        offset += k_g

    segs0 = {q: torch.cat([o[0][0][q] for o in res]) for q in res[0][0][0]}
    infos0 = {q: torch.cat([o[2][0][q] for o in res]) for q in res[0][2][0]}
    field, _ = PR.draw_field(rf, segs0, infos0, family=("periodic_disturbance" if periodic_disturbance else "standard_v2"))

    return _assemble_mech_batch(
        n=n,
        seed=seed,
        dims=dims_4,
        groups=groups,
        parts=parts,
        res=res,
        tails=tails,
        field=field,
        s0=0,
        nseg=nseg,
        dmax=dmax,
        device=device,
        dtype=dtype,
        permute_slots=permute_slots,
        blind=blind,
        quiet=quiet,
        exc_p=exc_p,
        menu=menu,
        r_init=ri,
        r_perm=rp,
        window_idx=0,
        actuator_fault_prob=actuator_fault_prob,
        faults_prob=faults_prob,
        fast_train=fast_train,
        preserve_track_limits=bool(preserve_track_limits),
    )


def next_mech_window(
    batch: ProcessBatch,
    *,
    seed: Optional[int] = None,
    menu: Optional[PR.Menu] = None,
    nseg: Optional[int] = None,
) -> ProcessBatch:
    """Create the next `HORIZON`-step continuation window on the exact same mechanistic plants."""
    if not batch.continuable:
        raise ValueError(
            "Mechanistic ProcessBatch is frozen/replay-only or missing continuation state (continuable=False); "
            "cannot call next_mech_window(). Slice pre-materialized windows with select_units() instead."
        )
    if "_continuation_root" in batch.meta:
        root: ProcessBatch = batch.meta["_continuation_root"]
        cont_idx: torch.Tensor = batch.meta["_continuation_idx"]
        next_root = next_mech_window(root, seed=seed, menu=menu, nseg=nseg)
        if next_root.device != batch.device or next_root.dtype != batch.dtype:
            next_root = next_root.to(device=batch.device, dtype=batch.dtype)
        out_sub = next_root.select_units(cont_idx)
        if "unpaired" in batch.meta:
            out_sub.meta["unpaired"] = batch.meta["unpaired"]
        return out_sub

    mt = batch.meta.get("mech_tail")
    if mt is None:
        raise ValueError("Mechanistic ProcessBatch does not carry `mech_tail` in batch.meta")
    s_next = (int(mt["seed"]) + 1009) if seed is None else int(seed)
    nseg_use = int(nseg or mt["nseg"])
    menu_use = mt["menu"] if menu is None else menu
    r = Rng(s_next, device="cpu", dtype=F)
    rc, ri, rp = r.fork(), r.fork(), r.fork()
    rc.bind(batch.n)

    groups: list[MechGroup] = list(mt["groups"])
    prev_tails = list(mt["tails"])
    parts: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    res: list[tuple] = []
    new_tails: list[dict[str, Any]] = []
    offset = 0
    for g, ptl in zip(groups, prev_tails):
        rg = rc.sub(offset + torch.arange(g.k))
        tl: dict[str, Any] = {}
        ep_out, (gP, gxs, gws) = g.episode(rg, mt["exc_p"], tail=ptl, keep=tl, menu=menu_use, nseg=nseg_use)
        parts.append((offset, gP, gxs, gws))
        res.append(ep_out)
        new_tails.append(tl)
        offset += g.k

    field = {k_: v_.clone() for k_, v_ in mt["field"].items()}
    if "per_ph" in field and field["per_ph"].numel() > 0:
        field["per_ph"] = torch.remainder(field["per_ph"] + field["per_w"] * HORIZON, 2.0 * math.pi)
    if "pulse_ph" in field and field["pulse_ph"].numel() > 0:
        field["pulse_ph"] = torch.remainder(field["pulse_ph"] + field["pulse_w"] * HORIZON, 2.0 * math.pi)
    if "an_ph" in field:
        field["an_ph"] = torch.remainder(field["an_ph"] + HORIZON, field["an_T"].clamp_min(1.0))

    return _assemble_mech_batch(
        n=batch.n,
        seed=s_next,
        dims=mt["dims"],
        groups=groups,
        parts=parts,
        res=res,
        tails=new_tails,
        field=field,
        s0=PR.CARRIED - 1,
        nseg=nseg_use,
        dmax=mt["dmax"],
        device=batch.device,
        dtype=batch.dtype,
        permute_slots=mt["permute_slots"],
        blind=mt["blind"],
        quiet=mt["quiet"],
        exc_p=mt["exc_p"],
        menu=menu_use,
        r_init=ri,
        r_perm=rp,
        row_perm_override=mt["row_perm"],
        mv_perm_override=mt["mv_perm"],
        window_idx=int(mt["window"]) + 1,
        actuator_fault_prob=float(mt.get("actuator_fault_prob", 0.0)),
        faults_prob=float(mt.get("faults_prob", 0.0)),
        u_anchor_override=mt.get("u_anchor"),
        q_anchor_override=mt.get("q_anchor"),
        fast_train=bool(mt.get("fast_train", False)),
        preserve_track_limits=bool(mt.get("preserve_track_limits", False)),
    )


# ---------------------------------------------------------------- freeze_mech / thaw_mech (<1.5 MB for 64x8)
def _pack_sparse_segments(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lossless bit-for-bit sparse segment-change encoding for `(B, nseg, D)` arrays."""
    base = np.ascontiguousarray(arr[:, 0])
    nseg = arr.shape[1]
    if nseg <= 1:
        empty_i = np.zeros(0, dtype=np.uint32)
        empty_v = np.zeros(0, dtype=arr.dtype)
        return base, np.zeros(0, dtype=np.int64), empty_i, empty_v
    counts: list[int] = []
    idxs: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    # Hashes distinguish +0.0 and -0.0 even when floating-point comparisons do not.
    bits = arr.view(f"u{arr.itemsize}")
    for s in range(1, nseg):
        chg = bits[:, s] != bits[:, s - 1]
        flat_i = np.flatnonzero(chg).astype(np.uint32)
        counts.append(int(flat_i.size))
        idxs.append(flat_i)
        vals.append(arr[:, s].ravel()[flat_i])
    return (
        base,
        np.asarray(counts, dtype=np.int64),
        np.concatenate(idxs) if idxs else np.zeros(0, dtype=np.uint32),
        np.concatenate(vals) if vals else np.zeros(0, dtype=arr.dtype),
    )


def _unpack_sparse_segments(
    base: np.ndarray,
    counts: np.ndarray,
    flat_idx: np.ndarray,
    flat_val: np.ndarray,
    nseg: int,
) -> np.ndarray:
    out = np.empty((base.shape[0], nseg, base.shape[1]), dtype=base.dtype)
    out[:, 0] = base
    pos = 0
    for s in range(1, nseg):
        cur = out[:, s - 1].copy()
        cnt = int(counts[s - 1])
        if cnt > 0:
            idx = flat_idx[pos : pos + cnt]
            cur.ravel()[idx] = flat_val[pos : pos + cnt]
            pos += cnt
        out[:, s] = cur
    return out


def _declared_cv_limits_from_mech_groups(
    n: int,
    ncv: int,
    mgs: Sequence[MechGroupRuntime],
    c: Mapping[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct `(declared_cv_lo, declared_cv_hi)` `(n, ncv)` in physical units from thawed `MechGroupRuntime`s."""
    decl_lo = torch.full((n, ncv), -math.inf, dtype=dtype, device=device)
    decl_hi = torch.full((n, ncv), math.inf, dtype=dtype, device=device)
    trk_b = c["trk"].detach().cpu() > 0.5 if "trk" in c else None
    zon_b = c["zon"].detach().cpu() > 0.5 if "zon" in c else None
    for g in mgs:
        idx_l = g.idx.detach().cpu().tolist()
        pid_l = g.m.pid.detach().cpu().tolist()
        orow_l = g.orow.detach().cpu().tolist()
        for loc_i, (u_i, pid_i) in enumerate(zip(idx_l, pid_l)):
            pl = g.m.plants[int(pid_i)]
            orow_u = orow_l[loc_i]
            for j, o in enumerate(pl.ys):
                if o.get("dv"):
                    continue
                r = int(orow_u[j])
                if r >= ncv:
                    continue
                lo_v = float(o.get("lo", -math.inf))
                hi_v = float(o.get("hi", math.inf))
                is_zon = bool(zon_b[u_i, r].item()) if zon_b is not None else (not bool(o.get("track")))
                is_trk = bool(trk_b[u_i, r].item()) if trk_b is not None else bool(o.get("track"))
                if is_zon and o.get("trip") is not None:
                    tr_lo, tr_hi = float(o["trip"][0]), float(o["trip"][1])
                    if not math.isfinite(lo_v) and math.isfinite(tr_lo):
                        lo_v = tr_lo + 2.0 * float(o["band"])
                    if not math.isfinite(hi_v) and math.isfinite(tr_hi):
                        hi_v = tr_hi - 2.0 * float(o["band"])
                if is_trk or is_zon:
                    decl_lo[u_i, r] = lo_v
                    decl_hi[u_i, r] = hi_v
    return decl_lo, decl_hi


def freeze_mech(
    batches: Union[ProcessBatch, Sequence[ProcessBatch]],
    path: Union[str, pathlib.Path],
    *,
    meta: Optional[dict[str, Any]] = None,
) -> pathlib.Path:
    """Serialize one or more mechanistic `ProcessBatch` objects to a compact SHA-1-verified `.npz` archive.

    Stores ONLY `plant_names`, compiled table SHA-1 fingerprints, routing/scaling tensors, per-segment
    equipment parameters `P`, initial states `x0`, and lossless sparse-change shell segment tensors.
    64 plants x 8 segments typically serializes to 150-400 KB (well under 1.5 MB).
    """
    from hflash.plants.compositional_mech import compositional_plant_descriptor

    is_list = not isinstance(batches, ProcessBatch)
    blist: list[ProcessBatch] = list(batches) if is_list else [batches]  # type: ignore[arg-type]
    if not blist:
        raise ValueError("freeze_mech requires at least one ProcessBatch")

    arrays: dict[str, np.ndarray] = {}
    plant_fps: dict[str, str] = {}
    plant_generators: dict[str, dict[str, Any]] = {}
    batch_headers: list[dict[str, Any]] = []

    for bi, b in enumerate(blist):
        pfx = f"b{bi}_"
        # Sparse exact-change encoding of shell P and T
        P_np = b.P.detach().cpu().numpy()
        P0, Pcnt, Pidx, Pval = _pack_sparse_segments(P_np)
        arrays[f"{pfx}P0"] = P0
        arrays[f"{pfx}Pcnt"] = Pcnt
        arrays[f"{pfx}Pidx"] = Pidx
        arrays[f"{pfx}Pval"] = Pval

        T_np = b.T.detach().cpu().numpy()
        T0, Tcnt, Tidx, Tval = _pack_sparse_segments(T_np)
        arrays[f"{pfx}T0"] = T0
        arrays[f"{pfx}Tcnt"] = Tcnt
        arrays[f"{pfx}Tidx"] = Tidx
        arrays[f"{pfx}Tval"] = Tval

        c_keys = sorted(b.c.keys())
        for ck in c_keys:
            arrays[f"{pfx}c_{ck}"] = b.c[ck].detach().cpu().numpy()
        s_keys = sorted(b.start.keys())
        for sk in s_keys:
            arrays[f"{pfx}s_{sk}"] = b.start[sk].detach().cpu().numpy()

        for q in ("seg_k", "kinds", "ramp", "hold_k", "k_first", "settled_k"):
            arrays[f"{pfx}{q}"] = getattr(b, q).detach().cpu().numpy()
        if b.tgt_ramp is not None:
            arrays[f"{pfx}tgt_ramp"] = b.tgt_ramp.detach().cpu().numpy()
        if b.row_perm is not None:
            arrays[f"{pfx}row_perm"] = b.row_perm.detach().cpu().numpy()
        if b.mv_perm is not None:
            arrays[f"{pfx}mv_perm"] = b.mv_perm.detach().cpu().numpy()
        if b.family_id is not None:
            arrays[f"{pfx}family_id"] = b.family_id.detach().cpu().numpy()
        if isinstance(b.seed, torch.Tensor):
            arrays[f"{pfx}seed_t"] = b.seed.detach().cpu().numpy()
        if b.faults is not None:
            for fk in ("active", "kind", "row_mask", "mv_mask", "k0", "dur", "param", "flagged"):
                arrays[f"{pfx}f_{fk}"] = getattr(b.faults, fk).detach().cpu().numpy()
        if b.cap is not None:
            for ck in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
                arrays[f"{pfx}cap_{ck}"] = getattr(b.cap, ck).detach().cpu().numpy()

        phys_map = b.meta.get("phys_map")
        if phys_map is not None:
            for pk_m, pv_m in phys_map.items():
                arrays[f"{pfx}pm_{pk_m}"] = pv_m.detach().cpu().numpy()

        # Mechanistic groups: ONLY plant_names, fingerprints, routing/scaling, P, x0!
        grp_headers: list[dict[str, Any]] = []
        for gi, g in enumerate(b.mech_groups):
            gpfx = f"{pfx}g{gi}_"
            pnames = [q.name for q in g.m.plants]
            for q in g.m.plants:
                fp = plant_fingerprint(q)
                if q.name in plant_fps and plant_fps[q.name] != fp:
                    raise ValueError(
                        f"freeze_mech encountered multiple distinct Plant instances sharing name {q.name!r}"
                    )
                plant_fps[q.name] = fp
                gen_desc = compositional_plant_descriptor(q, batch_meta=b.meta)
                if gen_desc is not None:
                    prev_desc = plant_generators.get(q.name)
                    if prev_desc is not None and prev_desc["plant_fingerprint"] != gen_desc["plant_fingerprint"]:
                        raise ValueError(
                            f"freeze_mech encountered conflicting compositional descriptors for plant {q.name!r}"
                        )
                    plant_generators[q.name] = gen_desc
            grp_headers.append(
                dict(
                    plant_names=pnames,
                    more=int(g.m.more),
                    guard_mode=str(g.m.guard_mode),
                )
            )
            arrays[f"{gpfx}idx"] = g.idx.detach().cpu().numpy()
            arrays[f"{gpfx}pid"] = g.m.pid.detach().cpu().numpy()
            arrays[f"{gpfx}pace"] = g.m.pace.detach().cpu().numpy()
            arrays[f"{gpfx}din"] = g.din.detach().cpu().numpy()
            arrays[f"{gpfx}chan"] = g.chan.detach().cpu().numpy()
            arrays[f"{gpfx}wbase"] = g.wbase.detach().cpu().numpy()
            arrays[f"{gpfx}wscale"] = g.wscale.detach().cpu().numpy()
            arrays[f"{gpfx}rlo"] = g.rlo.detach().cpu().numpy()
            arrays[f"{gpfx}rspan"] = g.rspan.detach().cpu().numpy()
            arrays[f"{gpfx}orow"] = g.orow.detach().cpu().numpy()
            arrays[f"{gpfx}P"] = g.P.detach().cpu().numpy()
            arrays[f"{gpfx}x0"] = g.x0.detach().cpu().numpy()

        bh_entry: dict[str, Any] = dict(
            n=b.n,
            dims=[b.ncv, b.nmv, b.nd, b.nq],
            nseg=b.nseg,
            s0=b.s0,
            dmax=b.dmax,
            blind=b.blind,
            unpaired=bool(b.meta.get("unpaired", False)),
            dtype=_DTYPE_TO_NAME[b.dtype],
            lay={k_: [a, e, list(s)] for k_, (a, e, s) in b.lay.items()},
            tlay={k_: [a, e, list(s)] for k_, (a, e, s) in b.tlay.items()},
            c_keys=c_keys,
            s_keys=s_keys,
            row_names=list(b.row_names),
            mv_names=list(b.mv_names),
            seed_is_tensor=isinstance(b.seed, torch.Tensor),
            seed_int=0 if isinstance(b.seed, torch.Tensor) else int(b.seed),
            has_tgt_ramp=b.tgt_ramp is not None,
            has_row_perm=b.row_perm is not None,
            has_mv_perm=b.mv_perm is not None,
            has_family_id=b.family_id is not None,
            has_faults=b.faults is not None,
            has_cap=b.cap is not None,
            has_phys_map=phys_map is not None,
            plant_names=list(b.meta.get("plant_names", ())),
            window=int(b.meta.get("window", 0)),
            groups=grp_headers,
        )
        for ukey in ("unit_row_names", "unit_mv_names", "unit_row_units", "unit_mv_units"):
            uvals = b.meta.get(ukey)
            if isinstance(uvals, (list, tuple)) and len(uvals) == b.n:
                bh_entry[ukey] = [list(x) for x in uvals]
        upnames = b.meta.get("unit_plant_names")
        if isinstance(upnames, (list, tuple)) and len(upnames) == b.n:
            bh_entry["unit_plant_names"] = [str(x) for x in upnames]
        if bool(b.meta.get("preserve_track_limits", False)):
            bh_entry["preserve_track_limits"] = True
        if isinstance(b.meta.get("compositional_mech"), Mapping):
            bh_entry["compositional_mech"] = json.loads(json.dumps(dict(b.meta["compositional_mech"]), default=list))
        if isinstance(b.meta.get("conservation_spec"), Mapping):
            bh_entry["conservation_spec"] = json.loads(json.dumps(dict(b.meta["conservation_spec"]), default=list))
        batch_headers.append(bh_entry)

    header: dict[str, Any] = dict(
        format="hflash-mech-v1",
        is_list=is_list,
        plant_fingerprints=plant_fps,
        batches=batch_headers,
    )
    if plant_generators:
        header["plant_generators"] = plant_generators
    if meta is not None:
        header["meta"] = dict(meta)
    arrays["__header__"] = np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8)

    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    return out_path


def thaw_mech(
    path: Union[str, pathlib.Path],
    *,
    device: Union[str, torch.device] = "cpu",
    include_contrib: bool = True,
    verify_fingerprint: bool = True,
    plant_registry: Optional[Mapping[str, Union[Callable[[], Plant], Plant]]] = None,
    allow_registry_override: bool = False,
) -> Union[ProcessBatch, list[ProcessBatch]]:
    """Load a frozen mechanistic archive, verify compiled-table SHA-1 fingerprints, and rebuild `ProcessBatch`."""
    dev = torch.device(device)
    with np.load(pathlib.Path(path), allow_pickle=False) as z:
        hdr_bytes = z["__header__"].tobytes()
        header = json.loads(hdr_bytes.decode("utf-8"))
        if header.get("format") != "hflash-mech-v1":
            raise ValueError(f"Unsupported frozen mech archive format: {header.get('format')!r}")

        # Rebuild & SHA-1/SHA-256 verify every referenced Plant once via shared resolver + self-describing generators (#526, #558)
        fps_expected: dict[str, str] = header["plant_fingerprints"]
        plant_generators: dict[str, Any] = header.get("plant_generators") or {}
        plant_map: dict[str, Plant] = {}
        if fps_expected:
            from hflash.plants.registry import REGISTRY as _BUILTIN_REGISTRY

            names_sorted = sorted(fps_expected.keys())
            ext_keys = set(str(k) for k in plant_registry.keys()) if plant_registry is not None else set()
            # Always run registry collision check when caller supplies plant_registry
            reg_or_unknown = [
                pn for pn in names_sorted if (pn in ext_keys) or (pn in _BUILTIN_REGISTRY) or (pn not in plant_generators)
            ]
            resolved_map: dict[str, Plant] = {}
            if reg_or_unknown or ext_keys:
                resolved_map.update(
                    resolve_plants(
                        reg_or_unknown,
                        plant_registry=plant_registry,
                        include_contrib=include_contrib,
                        allow_override=allow_registry_override,
                    )
                )
            gen_needed = [pn for pn in names_sorted if pn not in resolved_map and pn in plant_generators]
            if gen_needed or (verify_fingerprint and plant_generators):
                from hflash.plants.compositional_mech import (
                    compositional_plant_fingerprint,
                    resolve_compositional_plant_from_descriptor,
                )

                for pname in gen_needed:
                    resolved_map[pname] = resolve_compositional_plant_from_descriptor(
                        pname,
                        plant_generators[pname],
                        verify_fingerprint=verify_fingerprint,
                    )
                if verify_fingerprint:
                    for pname in names_sorted:
                        if pname in plant_generators and pname not in gen_needed:
                            desc = plant_generators[pname]
                            exp_sha256 = desc.get("plant_fingerprint") if isinstance(desc, Mapping) else None
                            if not isinstance(exp_sha256, str) or len(exp_sha256.strip()) != 64:
                                raise ValueError(f"Malformed generator descriptor plant_fingerprint for {pname!r}")
                            got_sha256 = compositional_plant_fingerprint(resolved_map[pname])
                            if got_sha256.lower() != exp_sha256.strip().lower():
                                raise ValueError(
                                    f"Compositional plant_fingerprint SHA-256 mismatch for {pname!r}: "
                                    f"archive has {exp_sha256}, resolved plant has {got_sha256}"
                                )
            for pname in names_sorted:
                pobj = resolved_map[pname]
                if verify_fingerprint:
                    actual = plant_fingerprint(pobj)
                    if actual != fps_expected[pname]:
                        raise ValueError(
                            f"Compiled table SHA-1 mismatch for plant {pname!r}: "
                            f"archive has {fps_expected[pname]}, current code produces {actual}"
                        )
                plant_map[pname] = pobj

        def _t(arr: np.ndarray, dt: Optional[torch.dtype] = None) -> torch.Tensor:
            t_ = torch.from_numpy(np.ascontiguousarray(arr))
            if dt is not None:
                return t_.to(device=dev, dtype=dt)
            return t_.to(device=dev)

        rebuilt: list[ProcessBatch] = []
        for bi, bh in enumerate(header["batches"]):
            pfx = f"b{bi}_"
            dt = _NAME_TO_DTYPE[bh["dtype"]]
            nseg = int(bh["nseg"])
            P_np = _unpack_sparse_segments(z[f"{pfx}P0"], z[f"{pfx}Pcnt"], z[f"{pfx}Pidx"], z[f"{pfx}Pval"], nseg)
            T_np = _unpack_sparse_segments(z[f"{pfx}T0"], z[f"{pfx}Tcnt"], z[f"{pfx}Tidx"], z[f"{pfx}Tval"], nseg)
            P_t = _t(P_np, dt)
            T_t = _t(T_np, dt)
            lay = {k_: (int(v[0]), int(v[1]), tuple(int(x) for x in v[2])) for k_, v in bh["lay"].items()}
            tlay = {k_: (int(v[0]), int(v[1]), tuple(int(x) for x in v[2])) for k_, v in bh["tlay"].items()}
            c = {ck: _t(z[f"{pfx}c_{ck}"]) for ck in bh["c_keys"]}
            start = {sk: _t(z[f"{pfx}s_{sk}"]) for sk in bh["s_keys"]}
            seg_k = _t(z[f"{pfx}seg_k"], torch.long)
            kinds = _t(z[f"{pfx}kinds"], torch.long)
            ramp = _t(z[f"{pfx}ramp"], dt)
            hold_k = _t(z[f"{pfx}hold_k"], torch.long)
            k_first = _t(z[f"{pfx}k_first"], torch.long)
            settled_k = _t(z[f"{pfx}settled_k"], torch.long)
            tgt_ramp = _t(z[f"{pfx}tgt_ramp"], torch.long) if bh["has_tgt_ramp"] else None
            row_perm = _t(z[f"{pfx}row_perm"], torch.long) if bh["has_row_perm"] else None
            mv_perm = _t(z[f"{pfx}mv_perm"], torch.long) if bh["has_mv_perm"] else None
            family_id = _t(z[f"{pfx}family_id"], torch.long) if bh["has_family_id"] else None
            seed = _t(z[f"{pfx}seed_t"], torch.int64) if bh["seed_is_tensor"] else int(bh["seed_int"])

            faults = None
            if bh["has_faults"]:
                faults = FaultSpec(
                    active=_t(z[f"{pfx}f_active"], torch.bool),
                    kind=_t(z[f"{pfx}f_kind"], torch.long),
                    row_mask=_t(z[f"{pfx}f_row_mask"], torch.bool),
                    mv_mask=_t(z[f"{pfx}f_mv_mask"], torch.bool),
                    k0=_t(z[f"{pfx}f_k0"], torch.long),
                    dur=_t(z[f"{pfx}f_dur"], torch.long),
                    param=_t(z[f"{pfx}f_param"], dt),
                    flagged=_t(z[f"{pfx}f_flagged"], torch.bool),
                )

            mgs: list[MechGroupRuntime] = []
            for gi, gh in enumerate(bh["groups"]):
                gpfx = f"{pfx}g{gi}_"
                pobjs = [plant_map[pn] for pn in gh["plant_names"]]
                pid_t = torch.from_numpy(np.ascontiguousarray(z[f"{gpfx}pid"])).long()
                pace_t = torch.from_numpy(np.ascontiguousarray(z[f"{gpfx}pace"])).double()
                M = Mech(
                    pobjs,
                    pid_t,
                    device=dev,
                    dtype=dt,
                    pace=pace_t,
                    more=int(gh["more"]),
                    guard_mode=gh["guard_mode"],
                )
                idx_t = _t(z[f"{gpfx}idx"], torch.long)
                mgs.append(
                    MechGroupRuntime(
                        idx=idx_t,
                        ar=torch.arange(idx_t.numel(), dtype=torch.long, device=dev),
                        m=M,
                        din=_t(z[f"{gpfx}din"], torch.long),
                        chan=_t(z[f"{gpfx}chan"], torch.long),
                        wbase=_t(z[f"{gpfx}wbase"], dt),
                        wscale=_t(z[f"{gpfx}wscale"], dt),
                        rlo=_t(z[f"{gpfx}rlo"], dt),
                        rspan=_t(z[f"{gpfx}rspan"], dt),
                        orow=_t(z[f"{gpfx}orow"], torch.long),
                        P=_t(z[f"{gpfx}P"], dt),
                        x0=_t(z[f"{gpfx}x0"], dt),
                    )
                )

            meta: dict[str, Any] = dict(
                plant_names=tuple(bh["plant_names"]),
                window=int(bh["window"]),
                frozen_format="hflash-mech-v1",
                frozen_replay_only=True,
                continuable=False,
                unpaired=bool(bh.get("unpaired", False)),
            )
            if "unit_plant_names" in bh:
                meta["unit_plant_names"] = tuple(str(x) for x in bh["unit_plant_names"])
            for ukey in ("unit_row_names", "unit_mv_names", "unit_row_units", "unit_mv_units"):
                if ukey in bh:
                    meta[ukey] = tuple(tuple(str(x) for x in row) for row in bh[ukey])
            if "preserve_track_limits" in bh:
                meta["preserve_track_limits"] = bool(bh["preserve_track_limits"])
            if "compositional_mech" in bh:
                meta["compositional_mech"] = dict(bh["compositional_mech"])
            if "conservation_spec" in bh:
                meta["conservation_spec"] = dict(bh["conservation_spec"])
            if mgs:
                dlo_m, dhi_m = _declared_cv_limits_from_mech_groups(
                    int(bh["n"]), int(bh["dims"][0]), mgs, c, dev, dt
                )
                meta["declared_cv_lo"] = dlo_m
                meta["declared_cv_hi"] = dhi_m
            if bh["has_phys_map"]:
                meta["phys_map"] = {
                    pk_m: _t(z[f"{pfx}pm_{pk_m}"], dt) for pk_m in ("cv_offset", "cv_scale", "mv_offset", "mv_scale")
                }

            cap: Optional[CapSpec] = None
            cap_fields = ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim")
            cap_keys_in_z = [f"{pfx}cap_{ck}" for ck in cap_fields if f"{pfx}cap_{ck}" in z.files]
            if bool(bh.get("has_cap", False)) or cap_keys_in_z:
                missing_c = [ck for ck in cap_fields if f"{pfx}cap_{ck}" not in z.files]
                if missing_c:
                    raise ValueError(f"Incomplete CapSpec in mech pack batch {bi}: missing {missing_c}")
                raw_cap = {ck: torch.from_numpy(z[f"{pfx}cap_{ck}"]) for ck in cap_fields}
                for ck in ("active", "expose_obs", "narrow_lim"):
                    if raw_cap[ck].dtype != torch.bool:
                        raise ValueError(f"Mech pack CapSpec.{ck} dtype mismatch: {raw_cap[ck].dtype} != torch.bool")
                for ck in ("k0", "dur"):
                    if raw_cap[ck].dtype not in (torch.int32, torch.int64):
                        raise ValueError(f"Mech pack CapSpec.{ck} dtype mismatch: {raw_cap[ck].dtype} != int32/int64")
                for ck in ("cap_lo", "cap_hi"):
                    if not raw_cap[ck].is_floating_point():
                        raise ValueError(f"Mech pack CapSpec.{ck} dtype mismatch: {raw_cap[ck].dtype} not float")
                cap_d = {
                    "active": raw_cap["active"].to(device=dev, dtype=torch.bool),
                    "k0": raw_cap["k0"].to(device=dev, dtype=torch.long),
                    "dur": raw_cap["dur"].to(device=dev, dtype=torch.long),
                    "cap_lo": raw_cap["cap_lo"].to(device=dev, dtype=dt),
                    "cap_hi": raw_cap["cap_hi"].to(device=dev, dtype=dt),
                    "expose_obs": raw_cap["expose_obs"].to(device=dev, dtype=torch.bool),
                    "narrow_lim": raw_cap["narrow_lim"].to(device=dev, dtype=torch.bool),
                }
                n_b = int(bh["n"])
                nmv_b = int(bh["dims"][1])
                for ck in ("active", "k0", "dur", "cap_lo", "cap_hi"):
                    if tuple(cap_d[ck].shape) != (n_b, nmv_b):
                        raise ValueError(f"Mech pack CapSpec.{ck} shape mismatch: {tuple(cap_d[ck].shape)} != {(n_b, nmv_b)}")
                for ck in ("expose_obs", "narrow_lim"):
                    if tuple(cap_d[ck].shape) != (n_b,):
                        raise ValueError(f"Mech pack CapSpec.{ck} shape mismatch: {tuple(cap_d[ck].shape)} != {(n_b,)}")
                cap = CapSpec(**cap_d)

            rebuilt.append(
                ProcessBatch(
                    n=int(bh["n"]),
                    dims=tuple(int(x) for x in bh["dims"]),  # type: ignore[arg-type]
                    P=P_t,
                    lay=lay,
                    T=T_t,
                    tlay=tlay,
                    c=c,
                    start=start,
                    seg_k=seg_k,
                    kinds=kinds,
                    ramp=ramp,
                    hold_k=hold_k,
                    k_first=k_first,
                    settled_k=settled_k,
                    tgt_ramp=tgt_ramp,
                    s0=int(bh["s0"]),
                    dmax=int(bh["dmax"]),
                    seed=seed,
                    mech_groups=mgs,
                    faults=faults,
                    cap=cap,
                    row_perm=row_perm,
                    mv_perm=mv_perm,
                    blind=bool(bh["blind"]),
                    row_names=bh["row_names"],
                    mv_names=bh["mv_names"],
                    family_id=family_id,
                    meta=meta,
                )
            )
    return rebuilt if header["is_list"] else rebuilt[0]


__all__ = [
    "MechGroup",
    "build_mech",
    "freeze_mech",
    "next_mech_window",
    "plant_fingerprint",
    "thaw_mech",
]
