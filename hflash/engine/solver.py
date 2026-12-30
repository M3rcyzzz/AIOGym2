"""Generic batched GPU-accelerated ODE/DAE mechanistic solver for hflash.

A plant is a `Plant`: states, inputs (MVs and loads), parameters, right-hand sides and outputs written as
symbolic expressions (`hflash.engine.expr`). `Mech` packs the compiled tables of the plants in a batch
(one per episode, of arbitrary structure, padded to a common layout) and provides:

  f, fj, y      right-hand sides, exact analytical Jacobian df/dx, and outputs
  advance       one decision via L-stable two-stage ROS2 (Verwer et al. 1999) with algebraic DAE Newton
                projection under `torch.no_grad()`.
                Three accuracy guard modes (`guard_mode`):
                  - 'adaptive' (eval/audit default): Shampine + Richardson multi-level episode refinement
                  - 'static_guarded' (GPU fast batched rollouts): zero `.nonzero()`, zero CPU-GPU sync,
                    branchless `torch.where` selection between coarse (S) and 4x fine (4*S, refresh=True)
                  - 'fixed': fixed `substeps` without refinement (for step-size convergence studies)
  steady        batched damped Newton with exact Jacobian and continuation homotopy
  linearise / linearize, discrete, gains, responses, sub, tripped
"""
from dataclasses import dataclass
import math
from typing import Literal, Optional
import numpy as np
import torch
import torch.nn.functional as F

from hflash.engine.expr import CLS, E, Graph, TINY, compile_table

GAMMA = 1.0 + 1.0 / math.sqrt(2.0)
INF = float("inf")
BIG = 96                         # batched CPU LU above this order runs single-threaded (`one`)
ERR_TOL, REFINE, AHEAD, RICH_OWN = 1.0, 4, 8, 2.0
GUARD = 2
GUARD_MODES = ("adaptive", "adaptive_fast", "static_guarded", "fixed")
TRIP_CHECK_MODES = ("endpoint", "intra_step")


@dataclass(frozen=True)
class TripAudit:
    """Per-episode interlock check diagnostics for one decision interval."""

    hit: torch.Tensor          # (n,) bool: whether any interlock violated during [0, pace]
    first_hit_t: torch.Tensor  # (n,) float: earliest crossing time in [0, pace] (NaN if no hit)
    trip_var: torch.Tensor     # (n,) long: output channel index of earliest crossing (-1 if no hit)
    min_margin: torch.Tensor   # (n,) float: minimum signed margin across interlocks (< 0 iff violated)
    resolved: torch.Tensor     # (n,) bool: True iff a hit was found OR [0, pace] was certified safe
    mode: str                  # "endpoint" | "intra_step"
    unresolved_t0: Optional[torch.Tensor] = None  # (n,) float: start of unresolved subinterval (NaN if resolved)
    unresolved_t1: Optional[torch.Tensor] = None  # (n,) float: end of unresolved subinterval (NaN if resolved)
STATS = None                     # optional list to collect plain-step error estimates (n,)
_PACKED_CACHE: dict = {}         # bounded cache of Packed tables keyed by table identities & device/dtype
_PACKED_CACHE_MAX = 512
TINY_F32 = 1e-12                 # float32 safe floor so TINY_F32**2 = 1e-24 never underflows in Jacobians

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _triton = None
    _tl = None
    _HAS_TRITON = False

_TRITON_OP_MAP: dict[str, int] = {
    "mul": 4,
    "div": 5,
    "exp": 6,
    "log": 7,
    "sqrt": 8,
    "abs": 9,
    "sign": 10,
    "relu": 11,
    "step": 12,
    "tanh": 13,
    "softplus": 14,
}

if _HAS_TRITON:
    @_triton.jit
    def _triton_dag_kernel(
        RT_ptr,
        stride_reg,
        b_idx_ptr,
        op_ptr,
        out_ptr,
        a0_ptr,
        a1_ptr,
        a2_ptr,
        a3_ptr,
        c0_ptr,
        c1_ptr,
        c2_ptr,
        c3_ptr,
        bias_ptr,
        N_BATCH,
        N_OPS,
        TINY_V: _tl.constexpr,
        EXP_LIM: _tl.constexpr,
        USE_IDX: _tl.constexpr,
        BLOCK_B: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        offs = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        mask = offs < N_BATCH
        b = _tl.load(b_idx_ptr + offs, mask=mask, other=0) if USE_IDX else offs
        for i in range(N_OPS):
            code = _tl.load(op_ptr + i)
            oreg = _tl.load(out_ptr + i)
            i0 = _tl.load(a0_ptr + i)
            v0 = _tl.load(RT_ptr + i0 * stride_reg + b, mask=mask, other=0.0)
            if code == 0:
                res = v0 * _tl.load(c0_ptr + i) + _tl.load(bias_ptr + i)
            elif code == 1:
                i1 = _tl.load(a1_ptr + i)
                v1 = _tl.load(RT_ptr + i1 * stride_reg + b, mask=mask, other=0.0)
                res = v0 * _tl.load(c0_ptr + i) + v1 * _tl.load(c1_ptr + i) + _tl.load(bias_ptr + i)
            elif code == 2:
                i1 = _tl.load(a1_ptr + i)
                i2 = _tl.load(a2_ptr + i)
                i3 = _tl.load(a3_ptr + i)
                v1 = _tl.load(RT_ptr + i1 * stride_reg + b, mask=mask, other=0.0)
                v2 = _tl.load(RT_ptr + i2 * stride_reg + b, mask=mask, other=0.0)
                v3 = _tl.load(RT_ptr + i3 * stride_reg + b, mask=mask, other=0.0)
                res = (
                    v0 * _tl.load(c0_ptr + i)
                    + v1 * _tl.load(c1_ptr + i)
                    + v2 * _tl.load(c2_ptr + i)
                    + v3 * _tl.load(c3_ptr + i)
                    + _tl.load(bias_ptr + i)
                )
            elif code == 3:
                i1 = _tl.load(a1_ptr + i)
                i2 = _tl.load(a2_ptr + i)
                i3 = _tl.load(a3_ptr + i)
                v1 = _tl.load(RT_ptr + i1 * stride_reg + b, mask=mask, other=0.0)
                v2 = _tl.load(RT_ptr + i2 * stride_reg + b, mask=mask, other=0.0)
                v3 = _tl.load(RT_ptr + i3 * stride_reg + b, mask=mask, other=0.0)
                prev = _tl.load(RT_ptr + oreg * stride_reg + b, mask=mask, other=0.0)
                res = (
                    prev
                    + v0 * _tl.load(c0_ptr + i)
                    + v1 * _tl.load(c1_ptr + i)
                    + v2 * _tl.load(c2_ptr + i)
                    + v3 * _tl.load(c3_ptr + i)
                )
            elif code == 4:
                i1 = _tl.load(a1_ptr + i)
                v1 = _tl.load(RT_ptr + i1 * stride_reg + b, mask=mask, other=0.0)
                res = v0 * v1
            elif code == 5:
                i1 = _tl.load(a1_ptr + i)
                v1 = _tl.load(RT_ptr + i1 * stride_reg + b, mask=mask, other=1.0)
                safe_b = _tl.where(_tl.abs(v1) < TINY_V, _tl.where(v1 >= 0.0, TINY_V, -TINY_V), v1)
                res = v0 / safe_b
            elif code == 6:
                res = _tl.exp(_tl.clamp(v0, -EXP_LIM, EXP_LIM))
            elif code == 7:
                res = _tl.log(_tl.maximum(v0, TINY_V))
            elif code == 8:
                res = _tl.sqrt(_tl.maximum(v0, 0.0))
            elif code == 9:
                res = _tl.abs(v0)
            elif code == 10:
                res = _tl.where(v0 > 0.0, 1.0, _tl.where(v0 < 0.0, -1.0, 0.0))
            elif code == 11:
                res = _tl.maximum(v0, 0.0)
            elif code == 12:
                res = _tl.where(v0 > 0.0, 1.0, 0.0)
            elif code == 13:
                ax = _tl.abs(v0)
                e2 = _tl.exp(_tl.clamp(-2.0 * ax, -EXP_LIM, 0.0))
                t = (1.0 - e2) / (1.0 + e2)
                res = _tl.where(v0 >= 0.0, t, -t)
            else:
                res = _tl.maximum(v0, 0.0) + _tl.log(1.0 + _tl.exp(_tl.clamp(-_tl.abs(v0), -EXP_LIM, 0.0)))
            _tl.store(RT_ptr + oreg * stride_reg + b, res, mask=mask)


def _compile_triton_flat_plant(pk, plant_i: int) -> dict:
    """Compile one plant's DAG levels into contiguous GPU bytecode arrays for single-launch Triton execution."""
    op_codes: list[int] = []
    out_r: list[int] = []
    a0_l: list[int] = []
    a1_l: list[int] = []
    a2_l: list[int] = []
    a3_l: list[int] = []
    c0_l: list[float] = []
    c1_l: list[float] = []
    c2_l: list[float] = []
    c3_l: list[float] = []
    bias_l: list[float] = []

    def emit(code, oreg, a0=1, a1=1, a2=1, a3=1, c0=0.0, c1=0.0, c2=0.0, c3=0.0, b=0.0):
        op_codes.append(code)
        out_r.append(oreg)
        a0_l.append(a0)
        a1_l.append(a1)
        a2_l.append(a2)
        a3_l.append(a3)
        c0_l.append(c0)
        c1_l.append(c1)
        c2_l.append(c2)
        c3_l.append(c3)
        bias_l.append(b)

    for lv in pk.levels:
        for o0, o1, name, a in lv:
            K = o1 - o0
            if name == "lin":
                idx, coef, c0 = a
                M = coef.shape[-1]
                idx_row = idx.view(K, M) if pk.shared else idx[plant_i].view(K, M)
                cf_row = coef[0 if pk.shared else plant_i]
                b_row = c0[0 if pk.shared else plant_i]
                idx2 = idx_row.cpu().tolist()
                cf2 = cf_row.cpu().tolist()
                b2 = b_row.cpu().tolist()
                for k in range(K):
                    terms = [(idx2[k][m], cf2[k][m]) for m in range(M) if cf2[k][m] != 0.0]
                    bias = b2[k]
                    oreg = o0 + k
                    nt = len(terms)
                    if nt == 0:
                        emit(0, oreg, 1, c0=0.0, b=bias)
                    elif nt == 1:
                        emit(0, oreg, terms[0][0], c0=terms[0][1], b=bias)
                    elif nt == 2:
                        emit(1, oreg, terms[0][0], terms[1][0], c0=terms[0][1], c1=terms[1][1], b=bias)
                    else:
                        t0 = terms[:4]
                        while len(t0) < 4:
                            t0.append((1, 0.0))
                        emit(
                            2,
                            oreg,
                            t0[0][0],
                            t0[1][0],
                            t0[2][0],
                            t0[3][0],
                            t0[0][1],
                            t0[1][1],
                            t0[2][1],
                            t0[3][1],
                            bias,
                        )
                        pos = 4
                        while pos < nt:
                            tc = terms[pos : pos + 4]
                            while len(tc) < 4:
                                tc.append((1, 0.0))
                            emit(
                                3,
                                oreg,
                                tc[0][0],
                                tc[1][0],
                                tc[2][0],
                                tc[3][0],
                                tc[0][1],
                                tc[1][1],
                                tc[2][1],
                                tc[3][1],
                                0.0,
                            )
                            pos += 4
            elif name in ("mul", "div"):
                code = _TRITON_OP_MAP[name]
                i0 = (a[0] if pk.shared else a[0][plant_i]).cpu().tolist()
                i1 = (a[1] if pk.shared else a[1][plant_i]).cpu().tolist()
                for k in range(K):
                    emit(code, o0 + k, i0[k], i1[k])
            else:
                code = _TRITON_OP_MAP[name]
                i0 = (a[0] if pk.shared else a[0][plant_i]).cpu().tolist()
                for k in range(K):
                    emit(code, o0 + k, i0[k])

    dev = pk._tiny_pos.device
    dt = pk._tiny_pos.dtype
    ti = lambda v: torch.tensor(v, device=dev, dtype=torch.int32)  # noqa: E731
    tf = lambda v: torch.tensor(v, device=dev, dtype=dt)  # noqa: E731
    return dict(
        n_ops=len(op_codes),
        op=ti(op_codes),
        out=ti(out_r),
        a0=ti(a0_l),
        a1=ti(a1_l),
        a2=ti(a2_l),
        a3=ti(a3_l),
        c0=tf(c0_l),
        c1=tf(c1_l),
        c2=tf(c2_l),
        c3=tf(c3_l),
        bias=tf(bias_l),
    )


class one:
    """Single-thread guard for large CPU batched LU factorisations on builds with threaded MKL issues."""

    def __init__(self, A):
        self.on = A.device.type == "cpu" and A.dim() > 2 and A.shape[-1] > BIG and A.shape[0] > 1

    def __enter__(self):
        if self.on:
            self.n = torch.get_num_threads()
            torch.set_num_threads(1)

    def __exit__(self, *a):
        if self.on:
            torch.set_num_threads(self.n)


class Plant:
    """One plant as symbolic data. Time in `time_unit` seconds; a decision lasts `dt` seconds."""

    def __init__(self, name, dt, time_unit=1.0, substeps=1, refresh=False, allow_unstable=False):
        self.name = name
        self.dt = float(dt)
        self.time_unit = float(time_unit)
        self.substeps = int(substeps)
        self.refresh = bool(refresh)
        self.allow_unstable = bool(allow_unstable)
        self.g = Graph()
        self.xs, self.ws, self.ps, self.ys = [], [], [], []
        self.rhs = {}
        self._tab = {}

    # ---- declarations
    def state(self, name, x0, lo=-INF, hi=INF, scale=None, algebraic=False, maxstep=INF):
        """A state, its nominal value, physical bounds and typical scale. algebraic: 0 = f."""
        self.xs.append(
            dict(
                name=name,
                x0=float(x0),
                lo=float(lo),
                hi=float(hi),
                scale=float(scale if scale is not None else max(abs(x0), 1e-3)),
                mass=0.0 if algebraic else 1.0,
                maxstep=float(maxstep),
            )
        )
        return E(self.g, self.g.leaf("x", len(self.xs) - 1))

    def mv(self, name, lo, hi, slew, nom=None, unit="", **meta):
        """A manipulated input in physical units: range, largest move per decision, nominal value, optional unit & port metadata."""
        entry = dict(
            name=name,
            kind="mv",
            lo=float(lo),
            hi=float(hi),
            slew=float(slew),
            nom=float((lo + hi) / 2 if nom is None else nom),
        )
        if unit:
            entry["unit"] = str(unit)
        if meta:
            entry.update(meta)
        self.ws.append(entry)
        return E(self.g, self.g.leaf("w", len(self.ws) - 1))

    def load(self, name, nom, lo, hi, measured=False, unit="", **meta):
        """A load (disturbance) input: nominal value, range, and optional physical unit."""
        entry = dict(
            name=name,
            kind="load",
            lo=float(lo),
            hi=float(hi),
            nom=float(nom),
            measured=bool(measured),
        )
        if unit:
            entry["unit"] = str(unit)
        if meta:
            entry.update(meta)
        self.ws.append(entry)
        return E(self.g, self.g.leaf("w", len(self.ws) - 1))

    def param(self, name, nom, lo=None, hi=None, event=True):
        """An equipment parameter: nominal value and range."""
        self.ps.append(
            dict(
                name=name,
                nom=float(nom),
                lo=float(nom if lo is None else lo),
                hi=float(nom if hi is None else hi),
                event=bool(event),
            )
        )
        return E(self.g, self.g.leaf("p", len(self.ps) - 1))

    def const(self, v):
        return E(self.g, self.g.const(v))

    def der(self, x, expr):
        """dx/dt = expr (for an algebraic state: 0 = expr)."""
        nd = self.g.nodes[x.i]
        assert nd[0] == "in" and nd[1] == "x" and nd[2] not in self.rhs
        self.rhs[nd[2]] = expr.i if isinstance(expr, E) else self.g.const(expr)

    def out(self, name, expr, **meta):
        """An output row: measured or computed quantity (meta: range, band, limits, trip, etc.)."""
        self.ys.append(dict(name=name, node=expr.i if isinstance(expr, E) else self.g.const(expr), **meta))

    # ---- sizes and tables
    @property
    def nx(self):
        return len(self.xs)

    @property
    def nw(self):
        return len(self.ws)

    @property
    def np(self):
        return len(self.ps)

    @property
    def ny(self):
        return len(self.ys)

    def table(self, kind):
        """'f': right-hand sides; 'fj': with df/dx; 'y': outputs; 'lin': f, y and every first derivative."""
        if kind not in self._tab:
            # Copy the symbolic graph so compiling one table kind (e.g. 'lin') never
            # mutates node IDs or the compiled SHA-1 fingerprint of another (e.g. 'fj').
            g = self.g.copy()
            assert sorted(self.rhs) == list(range(self.nx)), f"{self.name}: every state needs a right-hand side"
            f = [self.rhs[i] for i in range(self.nx)]
            y = [o["node"] for o in self.ys]
            outs, idx = {}, {}
            if kind in ("f", "fj", "lin"):
                outs["f"] = f
            if kind in ("y", "lin"):
                outs["y"] = y
            if kind in ("fj", "lin"):
                xl = [g.leaf("x", i) for i in range(self.nx)]
                wl = [g.leaf("w", i) for i in range(self.nw)] if kind == "lin" else []
                D = g.diff(f + (y if kind == "lin" else []), xl + wl)
                for q, rows, cols in (("fx", f, xl), ("fw", f, wl), ("yx", y, xl), ("yw", y, wl)):
                    if q != "fx" and kind != "lin":
                        continue
                    ent = [(a, b, D[r][c]) for a, r in enumerate(rows) for b, c in enumerate(cols) if c in D[r]]
                    outs[q] = [e[2] for e in ent]
                    idx[q] = np.array([(a, b) for a, b, _ in ent], dtype=np.int64).reshape(-1, 2)
            t = compile_table(g, outs)
            t.idx = idx
            t._digest = None
            self._tab[kind] = t
        return self._tab[kind]

    def nominal(self):
        """x0, w nominal, p nominal as float64 rows."""
        t = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
        return t([s["x0"] for s in self.xs]), t([w["nom"] for w in self.ws]), t([p["nom"] for p in self.ps])


def _exp_safe(v: torch.Tensor) -> torch.Tensor:
    lim = 60.0 if v.dtype == torch.float32 else 80.0
    return torch.exp(v.clamp(-lim, lim))


def _log_safe(v: torch.Tensor) -> torch.Tensor:
    floor = TINY_F32 if v.dtype == torch.float32 else TINY
    return torch.log(v.clamp_min(floor))


_FN = dict(
    exp=_exp_safe,
    log=_log_safe,
    sqrt=lambda v: torch.sqrt(v.clamp_min(0.0)),
    abs=torch.abs,
    sign=torch.sign,
    relu=torch.relu,
    step=lambda v: (v > 0).to(v.dtype),
    tanh=torch.tanh,
    softplus=F.softplus,
)


class Packed:
    """The tables of P plants in one layout: per level and class, operand registers (P, K, ...)."""

    def __init__(self, tabs, nx, nw, npar, dims, device, dtype):
        L = max(t.count.shape[0] for t in tabs)
        count = np.zeros((L, len(CLS)), dtype=np.int64)
        for t in tabs:
            count[: t.count.shape[0]] = np.maximum(count[: t.count.shape[0]], t.count)
        base = 2 + nx + nw + npar + np.concatenate(([0], np.cumsum(count.reshape(-1))[:-1]))
        self.nreg = int(2 + nx + nw + npar + count.sum())
        self.nx, self.nw, self.npar = int(nx), int(nw), int(npar)
        lead = np.array([0, 2, 2 + nx, 2 + nx + nw])  # spaces -1 (fixed), -2 x, -3 w, -4 p

        def reg(a):
            sp, ix = a[..., 0], a[..., 1]
            return np.where(sp < 0, lead[np.clip(-sp - 1, 0, 3)], base[np.clip(sp, 0, None)]) + ix

        P, M = len(tabs), tabs[0].M
        self.shared = P == 1
        self._num_plants = P
        self._base_pk = self
        self._pid = None
        self._triton_flat = None
        self._triton_groups = None
        self.tiny_val = TINY_F32 if dtype == torch.float32 else TINY
        self._tiny_pos = torch.tensor(self.tiny_val, device=device, dtype=dtype)
        self._tiny_neg = torch.tensor(-self.tiny_val, device=device, dtype=dtype)
        to = lambda a, flt=False: torch.as_tensor(a, device=device, dtype=dtype if flt else torch.long)  # noqa: E731
        self.levels = []
        n_cls = len(CLS)
        for l in range(1, L):
            lv = []
            for c, name in enumerate(CLS):
                K = int(count[l, c])
                if not K:
                    continue
                o0 = int(base[l * n_cls + c])
                o1 = o0 + K
                if name == "lin":
                    idx = np.ones((P, K, M), dtype=np.int64)
                    coef = np.zeros((P, K, M))
                    c0 = np.zeros((P, K))
                    for i, t in enumerate(tabs):
                        if (l, c) in t.ops:
                            r, cf, z = t.ops[(l, c)]
                            idx[i, : len(r)], coef[i, : len(r)], c0[i, : len(r)] = reg(r), cf, z
                    idx_t = to(idx.reshape(P, K * M))
                    coef_t = to(coef, True)
                    c0_t = to(c0, True)
                    if self.shared:
                        lv.append((o0, o1, name, (idx_t[0], coef_t, c0_t)))
                    else:
                        lv.append((o0, o1, name, (idx_t, coef_t, c0_t)))
                else:
                    na = 1 if name in _FN else 2
                    idx = np.zeros((P, K, na), dtype=np.int64)  # padding: f(1), 0*0 and 0/1
                    if name == "mul":
                        idx[:] = 1
                    elif name == "div":
                        idx[:, :, 0] = 1
                    for i, t in enumerate(tabs):
                        if (l, c) in t.ops:
                            r = t.ops[(l, c)][0]
                            idx[i, : len(r)] = reg(r)
                    if self.shared:
                        lv.append((o0, o1, name, tuple(to(idx[0, :, j]) for j in range(na))))
                    else:
                        lv.append((o0, o1, name, tuple(to(idx[:, :, j]) for j in range(na))))
            if lv:
                self.levels.append(lv)
        self.out, self.pos = {}, {}
        for q in tabs[0].outs:
            n = max(len(t.outs[q]) for t in tabs) if q not in dims or isinstance(dims[q], tuple) else dims[q]
            idx = np.ones((P, n), dtype=np.int64)  # padding: the zero register
            pos = np.zeros((P, n), dtype=np.int64)
            for i, t in enumerate(tabs):
                idx[i, : len(t.outs[q])] = reg(t.outs[q])
                if q in t.idx:
                    pos[i, : len(t.outs[q])] = t.idx[q][:, 0] * dims[q][1] + t.idx[q][:, 1]
            self.out[q] = to(idx)
            if q in tabs[0].idx:
                self.pos[q] = to(pos)

    def take(self, pid):
        """The tables per episode (pid: the plant of every episode); with one plant, shared by all."""
        if self.shared:
            return self
        s = object.__new__(Packed)
        s.nreg = self.nreg
        s.nx, s.nw, s.npar = self.nx, self.nw, self.npar
        s.shared = False
        s._num_plants = self._num_plants
        s._base_pk = self._base_pk
        s._pid = pid
        s._triton_flat = None
        s._triton_groups = None
        s.tiny_val = self.tiny_val
        s._tiny_pos = self._tiny_pos
        s._tiny_neg = self._tiny_neg
        s.levels = [[(o0, o1, name, tuple(a[pid] for a in arr)) for o0, o1, name, arr in lv] for lv in self.levels]
        s.out, s.pos = {q: v[pid] for q, v in self.out.items()}, {q: v[pid] for q, v in self.pos.items()}
        return s


def _run_triton(pk, x, w, p):
    """Execute Packed DAG on CUDA float32 in a single coalesced Triton kernel per unique plant."""
    n = x.shape[0]
    RT = x.new_empty(pk.nreg, n)
    RT[0].fill_(1.0)
    RT[1].fill_(0.0)
    nx, nw, npar = x.shape[1], w.shape[1], p.shape[1]
    RT[2 : 2 + nx].copy_(x.T)
    RT[2 + nx : 2 + nx + nw].copy_(w.T)
    RT[2 + nx + nw : 2 + nx + nw + npar].copy_(p.T)
    stride_reg = RT.stride(0)
    base_pk = pk._base_pk
    if base_pk._triton_flat is None:
        base_pk._triton_flat = [_compile_triton_flat_plant(base_pk, q) for q in range(base_pk._num_plants)]
    if pk.shared:
        flat = base_pk._triton_flat[0]
        if flat["n_ops"] > 0:
            block_b = 32 if n <= 32 else (64 if n <= 64 else 128)
            grid = ((n + block_b - 1) // block_b,)
            _triton_dag_kernel[grid](
                RT,
                stride_reg,
                flat["op"],  # unused when USE_IDX=False (same int32 ptr type)
                flat["op"],
                flat["out"],
                flat["a0"],
                flat["a1"],
                flat["a2"],
                flat["a3"],
                flat["c0"],
                flat["c1"],
                flat["c2"],
                flat["c3"],
                flat["bias"],
                n,
                flat["n_ops"],
                pk.tiny_val,
                60.0,
                False,
                BLOCK_B=block_b,
            )
    else:
        if pk._triton_groups is None:
            pid_cpu = pk._pid.detach().cpu()
            groups = []
            for q in range(base_pk._num_plants):
                idx_q = (pid_cpu == q).nonzero().flatten()
                if idx_q.numel() > 0:
                    groups.append((base_pk._triton_flat[q], idx_q.to(device=x.device, dtype=torch.int32)))
            pk._triton_groups = groups
        for flat, idx_q in pk._triton_groups:
            nq = int(idx_q.numel())
            if flat["n_ops"] == 0 or nq == 0:
                continue
            block_b = 32 if nq <= 32 else (64 if nq <= 64 else 128)
            grid = ((nq + block_b - 1) // block_b,)
            _triton_dag_kernel[grid](
                RT,
                stride_reg,
                idx_q,
                flat["op"],
                flat["out"],
                flat["a0"],
                flat["a1"],
                flat["a2"],
                flat["a3"],
                flat["c0"],
                flat["c1"],
                flat["c2"],
                flat["c3"],
                flat["bias"],
                nq,
                flat["n_ops"],
                pk.tiny_val,
                60.0,
                True,
                BLOCK_B=block_b,
            )
    return RT.T


def run(pk, x, w, p):
    """Evaluate all registers (n, nreg) of packed tables at states x, inputs w, and parameters p."""
    if _HAS_TRITON and x.is_cuda and x.dtype == torch.float32 and (pk.shared or pk._pid is not None):
        return _run_triton(pk, x, w, p)
    n = x.shape[0]
    R = x.new_empty(n, pk.nreg)
    R[:, 0] = 1.0
    R[:, 1] = 0.0
    nx, nw, npar = x.shape[1], w.shape[1], p.shape[1]
    R[:, 2 : 2 + nx] = x
    R[:, 2 + nx : 2 + nx + nw] = w
    R[:, 2 + nx + nw : 2 + nx + nw + npar] = p
    tiny_v = pk.tiny_val
    tiny_pos = pk._tiny_pos
    tiny_neg = pk._tiny_neg
    if pk.shared:
        for lv in pk.levels:
            for o0, o1, name, a in lv:
                if name == "lin":
                    idx, coef, c0 = a
                    R[:, o0:o1] = (R.index_select(1, idx).view(n, *coef.shape[1:]) * coef).sum(-1) + c0
                elif name == "mul":
                    R[:, o0:o1] = R.index_select(1, a[0]) * R.index_select(1, a[1])
                elif name == "div":
                    b = R.index_select(1, a[1])
                    safe_b = torch.where(b.abs() < tiny_v, torch.where(b >= 0, tiny_pos, tiny_neg), b)
                    R[:, o0:o1] = R.index_select(1, a[0]) / safe_b
                else:
                    R[:, o0:o1] = _FN[name](R.index_select(1, a[0]))
    else:
        for lv in pk.levels:
            for o0, o1, name, a in lv:
                if name == "lin":
                    idx, coef, c0 = a
                    R[:, o0:o1] = (torch.gather(R, 1, idx.expand(n, -1)).view(n, *coef.shape[1:]) * coef).sum(-1) + c0
                elif name == "mul":
                    R[:, o0:o1] = torch.gather(R, 1, a[0].expand(n, -1)) * torch.gather(R, 1, a[1].expand(n, -1))
                elif name == "div":
                    b = torch.gather(R, 1, a[1].expand(n, -1))
                    safe_b = torch.where(b.abs() < tiny_v, torch.where(b >= 0, tiny_pos, tiny_neg), b)
                    R[:, o0:o1] = torch.gather(R, 1, a[0].expand(n, -1)) / safe_b
                else:
                    R[:, o0:o1] = _FN[name](torch.gather(R, 1, a[0].expand(n, -1)))
    return R


def _out(pk, R, q):
    idx = pk.out[q]
    if idx.shape[0] == 1:
        if R.stride(0) == 1 and R.stride(1) >= R.shape[0]:
            return R.T.index_select(0, idx[0]).T.contiguous()
        return R.index_select(1, idx[0])
    return torch.gather(R, 1, idx.expand(R.shape[0], -1))


def _mat(pk, R, q, rows, cols):
    v = _out(pk, R, q)
    return torch.zeros(R.shape[0], rows * cols, dtype=R.dtype, device=R.device).scatter_add(
        1, pk.pos[q].expand(R.shape[0], -1), v
    ).view(-1, rows, cols)


class Mech:
    """Batched mechanistic simulator over one or more symbolic `Plant` definitions."""

    def __init__(
        self,
        plants,
        pid=None,
        n=None,
        device="cpu",
        dtype=torch.float32,
        _base=None,
        pace=None,
        more=1,
        guard_mode="adaptive",
    ):
        if guard_mode not in GUARD_MODES:
            raise ValueError(f"guard_mode must be one of {GUARD_MODES}, got {guard_mode!r}")
        self.plants = plants
        self._base = {} if _base is None else _base
        self.pid = torch.zeros(n, dtype=torch.long) if pid is None else torch.as_tensor(pid, dtype=torch.long)
        self.n = self.pid.numel()
        self.device = torch.device(device)
        self.dtype = dtype
        self.guard_mode = guard_mode
        self.nx, self.nw, self.np, self.ny = (max(getattr(q, a) for q in plants) for a in ("nx", "nw", "np", "ny"))
        self.np = max(self.np, 1)
        self._pk = {}

        def tab(attr, key, pad, size):
            return torch.tensor(
                [[r[key] for r in getattr(q, attr)] + [pad] * (size - len(getattr(q, attr))) for q in plants],
                dtype=torch.float64,
            )[self.pid]

        self.x0, self.xlo, self.xhi = tab("xs", "x0", 0.0, self.nx), tab("xs", "lo", -INF, self.nx), tab("xs", "hi", INF, self.nx)
        self.xscale, self.mass = tab("xs", "scale", 1.0, self.nx), tab("xs", "mass", 1.0, self.nx)
        self.xmask = (torch.arange(self.nx)[None] < torch.tensor([q.nx for q in plants])[self.pid][:, None]).double()
        self.wnom, self.wlo, self.whi = tab("ws", "nom", 0.0, self.nw), tab("ws", "lo", 0.0, self.nw), tab("ws", "hi", 0.0, self.nw)
        self.pnom = tab("ps", "nom", 0.0, self.np)
        self.pace = torch.ones(self.n, dtype=torch.float64) if pace is None else torch.as_tensor(pace, dtype=torch.float64).cpu()
        self.h = torch.tensor([q.dt / q.time_unit for q in plants], dtype=torch.float64)[self.pid] * self.pace
        self.more = int(more)
        self.substeps = max(q.substeps for q in plants) * self.more
        self.refresh = any(q.refresh for q in plants)
        to = lambda a: a.to(self.device, dtype)  # noqa: E731
        self.zstep = torch.where(self.mass > 0, torch.full_like(self.mass, INF), tab("xs", "maxstep", INF, self.nx))
        self.alg = bool((self.mass == 0).any())
        trip = lambda j, pad: torch.tensor(  # noqa: E731
            [[float(o.get("trip", (-INF, INF))[j]) for o in q.ys] + [pad] * (self.ny - q.ny) for q in plants],
            dtype=torch.float64,
        )[self.pid]
        self.r = dict(
            xlo=to(self.xlo),
            xhi=to(self.xhi),
            mass=to(self.mass),
            h=to(self.h)[:, None],
            zstep=to(self.zstep),
            am=to(1.0 - self.mass),
            ascale=to(self.xscale),
            trlo=to(trip(0, -INF)),
            trhi=to(trip(1, INF)),
        )
        self.n_alg_max = int((self.mass == 0).sum(-1).max().item()) if self.alg else 0
        self.trips = any("trip" in o for q in plants for o in q.ys)

    def to(self, device=None, dtype=None):
        """Return a Mech running on the requested device and dtype, sharing cached base tables."""
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        if dev == self.device and dt == self.dtype:
            return self
        return Mech(
            self.plants,
            self.pid,
            device=dev,
            dtype=dt,
            _base=self._base,
            pace=self.pace,
            more=self.more,
            guard_mode=self.guard_mode,
        )

    def pack(self, kind, build=False, *, device=None, dtype=None):
        if device is None and dtype is None:
            dev, dt = (torch.device("cpu"), torch.float64) if build else (self.device, self.dtype)
        else:
            dev = torch.device(device) if device is not None else self.device
            dt = dtype if dtype is not None else self.dtype
        key = (kind, str(dev), dt)
        if key not in self._pk:
            dims = dict(
                f=self.nx,
                y=self.ny,
                fx=(self.nx, self.nx),
                fw=(self.nx, self.nw),
                yx=(self.ny, self.nx),
                yw=(self.ny, self.nw),
            )
            bk = (kind, str(dev), dt)
            if bk not in self._base:
                tabs = [q.table(kind) for q in self.plants]
                # Key by structural SHA-1 content digest so unpickled / reconstructed plants
                # hit _PACKED_CACHE 100% without relying on object identity.
                gkey = (tuple(t.content_digest() for t in tabs), self.nx, self.nw, self.np, self.ny, kind, str(dev), dt)
                pk_base = _PACKED_CACHE.get(gkey)
                if pk_base is None:
                    pk_base = Packed(tabs, self.nx, self.nw, self.np, dims, dev, dt)
                    if len(_PACKED_CACHE) >= _PACKED_CACHE_MAX:
                        _PACKED_CACHE.clear()
                    _PACKED_CACHE[gkey] = pk_base
                self._base[bk] = pk_base
            self._pk[key] = self._base[bk].take(self.pid.to(dev))
        return self._pk[key]

    def sub(self, idx):
        """The same plants for a subset of the episodes (idx: episode indices)."""
        return Mech(
            self.plants,
            self.pid[idx.cpu()],
            device=self.device,
            dtype=self.dtype,
            _base=self._base,
            pace=self.pace[idx.cpu()],
            more=self.more,
            guard_mode=self.guard_mode,
        )

    # ---- evaluation
    @torch.no_grad()
    def f(self, x, w, p):
        pk = self.pack("f")
        return _out(pk, run(pk, x, w, p), "f")

    @torch.no_grad()
    def fj(self, x, w, p):
        pk = self.pack("fj")
        R = run(pk, x, w, p)
        return _out(pk, R, "f"), _mat(pk, R, "fx", self.nx, self.nx)

    @torch.no_grad()
    def y(self, x, w, p):
        pk = self.pack("y")
        return _out(pk, run(pk, x, w, p), "y")

    @torch.no_grad()
    def linearise(self, x, w, p, rows=None, *, on_device=False):
        """f, y, A = df/dx, B = df/dw, C = dy/dx, D = dy/dw.

        Defaults to CPU float64 for build-time accuracy; pass `on_device=True` to evaluate
        directly on `x.device` (in `float64` if `x` is float64 or `x.dtype` on GPU) with zero host sync.
        """
        if on_device:
            dev = x.device
            dt = torch.float64 if x.dtype == torch.float64 else x.dtype
            pk = self.pack("lin", device=dev, dtype=dt)
            if rows is not None:
                pk = _rows(pk, rows.to(dev) if isinstance(rows, torch.Tensor) else rows)
            R = run(pk, x.to(dev, dt), w.to(dev, dt), p.to(dev, dt))
        else:
            pk = self.pack("lin", True)
            if rows is not None:
                pk = _rows(pk, rows)
            R = run(pk, x.double().cpu(), w.double().cpu(), p.double().cpu())
        m = lambda q, a, b: _mat(pk, R, q, a, b)  # noqa: E731
        return (
            _out(pk, R, "f"),
            _out(pk, R, "y"),
            m("fx", self.nx, self.nx),
            m("fw", self.nx, self.nw),
            m("yx", self.ny, self.nx),
            m("yw", self.ny, self.nw),
        )

    linearize = linearise

    def tripped(self, y):
        """(n,) bool: whether any output y (n, ny, physical units) violates a declared `trip=(lo, hi)` interlock."""
        trlo = self.r["trlo"]
        trhi = self.r["trhi"]
        if y.dtype != trlo.dtype:
            trlo = trlo.to(y.dtype)
            trhi = trhi.to(y.dtype)
        return ((y < trlo) | (y > trhi)).any(-1)

    def _trip_margins(self, y):
        """Return `(min_margin (n,), argmin_var (n,))` in physical output units (< 0 iff tripped)."""
        n = y.shape[0]
        dev, dt = y.device, y.dtype
        if not self.trips or y.shape[-1] == 0:
            return torch.full((n,), INF, dtype=dt, device=dev), torch.full((n,), -1, dtype=torch.long, device=dev)
        trlo = self.r["trlo"].to(device=dev, dtype=dt)
        trhi = self.r["trhi"].to(device=dev, dtype=dt)
        has_lo = trlo > -1e20
        has_hi = trhi < 1e20
        m_lo = torch.where(has_lo, y - trlo, torch.full_like(y, INF))
        m_hi = torch.where(has_hi, trhi - y, torch.full_like(y, INF))
        m_ch = torch.minimum(m_lo, m_hi)
        min_m, min_v = m_ch.min(dim=-1)
        has_any = (has_lo | has_hi).any(dim=-1)
        min_v = torch.where(has_any, min_v, torch.full_like(min_v, -1))
        return min_m, min_v

    @torch.no_grad()
    def _ros2_single_step(self, x, w, p, dt_col, *, static=False):
        """Advance one L-stable ROS2 step with per-episode step sizes `dt_col (n, 1)`."""
        r = self.r
        dt_safe = dt_col.clamp_min(1e-12)
        mass_gh = r["mass"] / (GAMMA * dt_safe)
        f, J = self.fj(x, w, p)
        W = torch.diag_embed(mass_gh) - J
        with one(W):
            LU, piv, _ = torch.linalg.lu_factor_ex(W)
        with one(LU):
            k1 = torch.linalg.lu_solve(LU, piv, (f / GAMMA)[..., None])[..., 0]
        fm = self.f(x + k1, w, p)
        with one(LU):
            k2 = torch.linalg.lu_solve(LU, piv, ((fm - 2.0 * r["mass"] * k1 / dt_safe) / GAMMA)[..., None])[..., 0]
        dx = 1.5 * k1 + 0.5 * k2
        if self.alg:
            dx = torch.minimum(torch.maximum(dx, -r["zstep"]), r["zstep"])
        x1 = torch.minimum(torch.maximum(x + dx, r["xlo"]), r["xhi"])
        if self.alg:
            x1 = self._algebraic(x1, w, p, static=static)
        active = dt_col[:, 0] > 0.0
        return torch.where(active[:, None], x1, x)

    @torch.no_grad()
    def _trip_margin_slope(self, x, w, p, m_cur, tau_u):
        """Instantaneous directional time-derivative dm/dt along continuous ODE flow (per-unit, #254)."""
        if self.alg:
            return None
        r = self.r
        f_cur = self.f(x, w, p)
        dif = (r["mass"] > 0).to(x.dtype)
        dx_dt = (f_cur / r["mass"].clamp_min(1e-12)) * dif
        eps = (1e-6 * tau_u).clamp(1e-9, 1e-5)
        x_eps = torch.minimum(torch.maximum(x + eps[:, None] * dx_dt, r["xlo"]), r["xhi"])
        m_eps, _ = self._trip_margins(self.y(x_eps, w, p))
        return ((m_eps - m_cur) / eps).nan_to_num(0.0, 0.0, 0.0)

    @torch.no_grad()
    def _check_intra_step_trip(self, x0, w, p, S_acc, y_end, *, max_substeps: int = 256) -> TripAudit:
        """Per-unit certified continuous intra-step interlock monitor over `[0, pace]` (#241, #254)."""
        n = x0.shape[0]
        dev, dt = x0.device, x0.dtype
        nan_v = torch.full((n,), float("nan"), dtype=dt, device=dev)
        if not self.trips:
            return TripAudit(
                hit=torch.zeros(n, dtype=torch.bool, device=dev),
                first_hit_t=nan_v,
                trip_var=torch.full((n,), -1, dtype=torch.long, device=dev),
                min_margin=torch.full((n,), INF, dtype=dt, device=dev),
                resolved=torch.ones(n, dtype=torch.bool, device=dev),
                mode="intra_step",
                unresolved_t0=nan_v.clone(),
                unresolved_t1=nan_v.clone(),
            )

        r = self.r
        pace = r["h"][:, 0].to(device=dev, dtype=dt)
        y0 = self.y(x0, w, p)
        m_prev, v_prev = self._trip_margins(y0)
        hit = m_prev < 0.0
        first_hit_t = torch.where(hit, torch.zeros(n, dtype=dt, device=dev), nan_v.clone())
        trip_var = torch.where(hit, v_prev, torch.full((n,), -1, dtype=torch.long, device=dev))
        min_margin = m_prev.clone()

        # Per-unit initial fast timescale estimate (independent of batch neighbors)
        _, J0 = self.fj(x0, w, p)
        dif = (r["mass"] > 0).to(dt)
        rate_max = ((J0.abs().sum(dim=-1) / r["mass"].clamp_min(1e-12)) * dif).amax(dim=-1)
        tau_fast = 1.0 / rate_max.clamp_min(1e-6)
        h_max_u = pace / 8.0
        h_min_u = (pace * 1e-6).clamp_min(1e-12)
        dt_cur = torch.minimum(h_max_u, (0.15 * tau_fast).clamp(h_min_u, h_max_u))

        t_cur = torch.zeros(n, dtype=dt, device=dev)
        x_cur = x0.clone()
        cum_err = torch.zeros(n, dtype=dt, device=dev)
        has_unres = torch.zeros(n, dtype=torch.bool, device=dev)
        unres_t0 = nan_v.clone()
        unres_t1 = nan_v.clone()

        n_iters = max(1, int(max_substeps))
        for _ in range(n_iters):
            rem = (pace - t_cur).clamp_min(0.0)
            active = (~hit) & (rem > (1e-9 * pace.clamp_min(1e-12)))
            if not bool(active.any()):
                break
            dt_step = torch.where(active, torch.minimum(dt_cur, rem), torch.zeros_like(dt_cur))
            half_step = 0.5 * dt_step

            # One full step vs two half-steps gives BOTH Richardson ODE accuracy AND midpoint extremum resolution
            x_b1 = self._ros2_single_step(x_cur, w, p, dt_step[:, None], static=False)
            x_m = self._ros2_single_step(x_cur, w, p, half_step[:, None], static=False)
            x_b2 = self._ros2_single_step(x_m, w, p, half_step[:, None], static=False)

            m_b1, _ = self._trip_margins(self.y(x_b1, w, p))
            m_m, v_m = self._trip_margins(self.y(x_m, w, p))
            m_b2, v_b2 = self._trip_margins(self.y(x_b2, w, p))
            e_loc = (m_b2 - m_b1).abs() / 3.0
            if not self.alg:
                x_adv = torch.minimum(torch.maximum((4.0 * x_b2 - x_b1) / 3.0, r["xlo"]), r["xhi"])
                m_adv, v_adv = self._trip_margins(self.y(x_adv, w, p))
            else:
                x_adv = x_b2
                m_adv, v_adv = m_b2, v_b2

            # Certify negative crossings above local ODE error (prevents coarse-step false positives while
            # forcing step halving right into narrow negative dips like comp 0.9915..0.9919)
            at_floor = dt_step <= 2.0 * h_min_u
            hit_err_guard = e_loc
            mid_neg = active & (~hit) & (m_m < 0.0)
            mid_hit = mid_neg & (((-m_m) > hit_err_guard) | at_floor)
            if bool(mid_hit.any()):
                denom_m = (m_prev.clamp_min(0.0) - m_m).clamp_min(1e-12)
                frac_m = (m_prev.clamp_min(0.0) / denom_m).clamp(0.0, 1.0)
                first_hit_t = torch.where(mid_hit, t_cur + frac_m * half_step, first_hit_t)
                trip_var = torch.where(mid_hit, v_m, trip_var)
                min_margin = torch.where(mid_hit, torch.minimum(min_margin, m_m), min_margin)
                hit = hit | mid_hit

            end2_neg = active & (~hit) & (m_b2 < 0.0)
            end2_hit = end2_neg & (((-m_b2) > hit_err_guard) | at_floor)
            if bool(end2_hit.any()):
                denom_e = (m_m.clamp_min(0.0) - m_b2).clamp_min(1e-12)
                frac_e = (m_m.clamp_min(0.0) / denom_e).clamp(0.0, 1.0)
                first_hit_t = torch.where(end2_hit, t_cur + half_step + frac_e * half_step, first_hit_t)
                trip_var = torch.where(end2_hit, v_b2, trip_var)
                min_margin = torch.where(end2_hit, torch.minimum(min_margin, m_b2), min_margin)
                hit = hit | end2_hit

            adv_neg = active & (~hit) & (m_adv < 0.0)
            adv_hit = adv_neg & (((-m_adv) > hit_err_guard) | at_floor)
            if bool(adv_hit.any()):
                denom_a = (m_m.clamp_min(0.0) - m_adv).clamp_min(1e-12)
                frac_a = (m_m.clamp_min(0.0) / denom_a).clamp(0.0, 1.0)
                first_hit_t = torch.where(adv_hit, t_cur + half_step + frac_a * half_step, first_hit_t)
                trip_var = torch.where(adv_hit, v_adv, trip_var)
                min_margin = torch.where(adv_hit, torch.minimum(min_margin, m_adv), min_margin)
                hit = hit | adv_hit

            still = active & (~hit)
            if not bool(still.any()):
                break

            unverified_neg = mid_neg | end2_neg | adv_neg
            hh_safe = half_step.clamp_min(1e-12)
            s_l = (m_m - m_prev) / hh_safe
            s_r = (m_b2 - m_m) / hh_safe
            curv = (s_r - s_l).abs()

            gdot_a = self._trip_margin_slope(x_cur, w, p, m_prev, tau_fast)
            gdot_m = self._trip_margin_slope(x_m, w, p, m_m, tau_fast)
            gdot_b = self._trip_margin_slope(x_b2, w, p, m_b2, tau_fast)
            if gdot_a is None or gdot_m is None or gdot_b is None:
                mono_l = ((s_l <= 0.0) & (s_r <= 0.0)) | ((s_l >= 0.0) & (s_r >= 0.0))
                mono_r = mono_l
                curv_l = curv
                curv_r = curv
                dip_l = torch.where((s_l < 0.0) & (s_r > 0.0), 0.5 * half_step * torch.maximum(-s_l, s_r), torch.zeros_like(s_l))
                dip_r = dip_l
            else:
                mono_l = ((gdot_a <= 0.0) & (gdot_m <= 0.0) & (s_l <= 0.0)) | ((gdot_a >= 0.0) & (gdot_m >= 0.0) & (s_l >= 0.0))
                mono_r = ((gdot_m <= 0.0) & (gdot_b <= 0.0) & (s_r <= 0.0)) | ((gdot_m >= 0.0) & (gdot_b >= 0.0) & (s_r >= 0.0))
                curv_l = torch.maximum((gdot_m - gdot_a).abs(), curv)
                curv_r = torch.maximum((gdot_b - gdot_m).abs(), curv)
                turn_l = (gdot_a < 0.0) & ((gdot_m > 0.0) | (s_l > 0.0))
                turn_r = (gdot_m < 0.0) & ((gdot_b > 0.0) | (s_r > 0.0))
                dip_l = torch.where(turn_l, 0.5 * half_step * torch.maximum(-gdot_a, torch.maximum(gdot_m, s_l).clamp_min(0.0)), torch.zeros_like(s_l))
                dip_r = torch.where(turn_r, 0.5 * half_step * torch.maximum(-gdot_m, torch.maximum(gdot_b, s_r).clamp_min(0.0)), torch.zeros_like(s_r))

            is_nonmono = (~mono_l) | (~mono_r)
            lb_l = torch.where(mono_l, torch.minimum(m_prev, m_m), torch.minimum(m_prev, m_m) - dip_l - 0.125 * half_step * curv_l)
            lb_r = torch.where(mono_r, torch.minimum(m_m, m_b2), torch.minimum(m_m, m_b2) - dip_r - 0.125 * half_step * curv_r)
            m_min3 = torch.minimum(torch.minimum(m_prev, m_m), torch.minimum(m_b2, m_adv))
            e_step = (0.15 * e_loc) if (not self.alg) else e_loc
            err_next = cum_err + e_step
            # Monotone approach uses a small floor so approaching margin->0+ steps cleanly across 0 without Zeno stall;
            # non-monotone (trough/turning) intervals certify both local ODE accuracy and global margin lower bound!
            approaching = (m_b2 < m_prev) | is_nonmono
            ode_tol = torch.where(
                is_nonmono,
                (0.05 * m_min3.clamp_min(0.0)).clamp(1e-6, 2e-5),
                torch.where(
                    approaching,
                    (0.02 * m_min3.clamp_min(0.0)).clamp(2e-6, 2e-5),
                    torch.maximum(0.05 * m_min3.clamp_min(0.0), torch.full_like(m_min3, 5e-5)),
                ),
            )
            ode_ok = (e_loc <= ode_tol) & ((~is_nonmono) | (err_next < 0.5 * m_min3.clamp_min(0.0)))
            trough_ok = (~is_nonmono) | (((lb_l - err_next) > 0.0) & ((lb_r - err_next) > 0.0))

            safe_cert = (
                still
                & (~unverified_neg)
                & ode_ok
                & trough_ok
                & torch.isfinite(m_m)
                & torch.isfinite(m_b2)
                & torch.isfinite(m_adv)
            )
            can_halve = still & (~safe_cert) & (~at_floor)
            hit_floor = still & (~safe_cert) & at_floor
            advance_u = safe_cert | hit_floor

            if bool(hit_floor.any()):
                first_un = hit_floor & (~has_unres)
                unres_t0 = torch.where(first_un, t_cur, unres_t0)
                unres_t1 = torch.where(first_un, t_cur + dt_step, unres_t1)
                has_unres = has_unres | hit_floor

            min_margin = torch.where(advance_u, torch.minimum(min_margin, torch.minimum(m_m, torch.minimum(m_b2, m_adv))), min_margin)
            x_next_state = torch.where(safe_cert[:, None], x_adv, x_b2)
            m_next_val = torch.where(safe_cert, m_adv, m_b2)

            t_cur = torch.where(advance_u, t_cur + dt_step, t_cur)
            x_cur = torch.where(advance_u[:, None], x_next_state, x_cur)
            m_prev = torch.where(advance_u, m_next_val, m_prev)
            cum_err = torch.where(advance_u, err_next, cum_err)

            grow = torch.where(m_b2 < 0.05, torch.full_like(dt_cur, 1.25), torch.full_like(dt_cur, 1.60))
            dt_next = torch.where(
                can_halve,
                0.5 * dt_step,
                torch.where(safe_cert, torch.minimum(h_max_u, dt_step * grow), dt_cur),
            )
            dt_cur = torch.where(still, dt_next.clamp(h_min_u, h_max_u), dt_cur)

        # Unfinished units after substep budget exhaustion remain explicitly unresolved
        not_done = (~hit) & (t_cur < pace * (1.0 - 1e-6))
        if bool(not_done.any()):
            first_nd = not_done & (~has_unres)
            unres_t0 = torch.where(first_nd, t_cur, unres_t0)
            unres_t1 = torch.where(first_nd, pace, unres_t1)
            has_unres = has_unres | not_done

        # Ensure intra-step is always a strict superset of accepted endpoint check
        m_end, v_end = self._trip_margins(y_end)
        min_margin = torch.minimum(min_margin, m_end)
        end_hit = (~hit) & (m_end < 0.0)
        if bool(end_hit.any()):
            first_hit_t = torch.where(end_hit, pace, first_hit_t)
            trip_var = torch.where(end_hit, v_end, trip_var)
            hit = hit | end_hit

        covered_all = t_cur >= pace * (1.0 - 1e-6)
        resolved = hit | (covered_all & (~has_unres) & torch.isfinite(min_margin))
        unres_t0 = torch.where(resolved, nan_v, unres_t0)
        unres_t1 = torch.where(resolved, nan_v, unres_t1)
        return TripAudit(
            hit=hit,
            first_hit_t=first_hit_t,
            trip_var=trip_var,
            min_margin=min_margin,
            resolved=resolved,
            mode="intra_step",
            unresolved_t0=unres_t0,
            unresolved_t1=unres_t1,
        )

    # ---- one decision
    def atol(self):
        """State and output error tolerances in output-band units (`atol`: (n, nx), `oband`: (n, ny))."""
        if "atol" not in self.r:
            if "atol" not in self._base:
                P = len(self.plants)
                Mp = Mech(self.plants, torch.arange(P), dtype=torch.float64, _base=self._base)
                _, _, A, B, C, _ = Mp.linearise(Mp.x0, Mp.wnom, Mp.pnom)
                Phi, _ = Mp.discrete(A, B)
                S, Ck = C.abs(), C
                for _ in range(AHEAD):
                    Ck = Ck @ Phi
                    S = torch.maximum(S, Ck.abs().nan_to_num(INF, INF, INF))
                task = lambda o: o.get("track") or o.get("integ") or "lo" in o or "hi" in o  # noqa: E731
                band = torch.tensor(
                    [
                        [float(o.get("band", INF)) if task(o) else INF for o in q.ys] + [INF] * (self.ny - q.ny)
                        for q in self.plants
                    ],
                    dtype=torch.float64,
                )
                a = (band[:, :, None] / S.clamp_min(1e-300)).amin(1)
                self._base["atol"] = torch.where(Mp.mass > 0, a, torch.full_like(a, INF))
                self._base["oband"] = band
            self.r["atol"] = self._base["atol"][self.pid].to(self.device, self.dtype)
            self.r["oband"] = self._base["oband"][self.pid].to(self.device, self.dtype)
        return self.r["atol"], self.r["oband"]

    def _use_cuda_branchless_adaptive_fast(self, x: torch.Tensor, S: int) -> bool:
        """Whether CUDA `adaptive_fast` should use zero-sync branchless 4x guard instead of host `.item()` sync."""
        if not x.is_cuda:
            return False
        if torch.cuda.is_current_stream_capturing():
            return True
        return int(S) <= 4 and int(self.nx) <= 24

    @torch.no_grad()
    def _advance_adaptive_fast_coarse(self, x, w, p, S=None, refresh=None):
        """Zero-sync coarse pass for `adaptive_fast`; returns `(x1, y1, need, S_eff, alg_st)`."""
        S_eff = int(S or self.substeps)
        ref = self.refresh if refresh is None else bool(refresh)
        alg_st = bool(self.alg and x.is_cuda)
        x1, err, y1 = self._run(x, w, p, S_eff, ref, static=True, alg_static=alg_st)
        if STATS is not None:
            STATS.append(err.cpu())
        need = (err > ERR_TOL) & torch.isfinite(x).all(-1)
        return x1, y1, need, S_eff, alg_st

    @torch.no_grad()
    def _advance_adaptive_fast_refine(self, x, w, p, S_eff, alg_st, x1, y1, need):
        """Refinement pass for `adaptive_fast` (called only when `need.any()` is True)."""
        bad = need.nonzero().flatten()
        k, xc, yc = REFINE, x1, y1
        s_acc = int(S_eff)
        while bad.numel():
            sub = self if bad.numel() == self.n else self.sub(bad)
            xb, wb, pb = x[bad], w[bad], p[bad]
            xr, e, yr = sub._run(xb, wb, pb, S_eff * k, True, static=True, alg_static=alg_st)
            s_acc = max(s_acc, int(S_eff * k))
            if bad.numel() == self.n:
                x1, y1 = xr, yr
            else:
                x1 = x1.index_copy(0, bad, xr)
                y1 = y1.index_copy(0, bad, yr)
            if k >= REFINE**3:
                break
            atol, band = self.atol()
            d = ((xr - xc[bad]).abs() / atol[bad]).nan_to_num(INF, INF, INF).amax(-1)
            dy = ((yr - yc[bad]).abs() / band[bad]).nan_to_num(INF, INF, INF).amax(-1)
            keep = (torch.maximum(d, dy) / (REFINE**2 - 1) > ERR_TOL) | (e > RICH_OWN * ERR_TOL)
            bad, xc, yc, k = bad[keep], x1, y1, k * REFINE
        return x1, y1, s_acc

    @torch.no_grad()
    def advance(
        self,
        x,
        w,
        p,
        substeps=None,
        refresh=None,
        guard=None,
        guard_mode=None,
        static_depth=1,
        return_y=False,
        trip_check: Literal["endpoint", "intra_step"] = "endpoint",
        return_trip_info: bool = False,
        trip_max_substeps: int = 256,
    ):
        """Advance states by one decision with inputs held constant under `torch.no_grad()`.

        Args:
            substeps: explicit substep count (defaults to plant's own `self.substeps`).
            refresh: recompute Jacobian at every substep (defaults to `self.refresh`).
            guard: legacy bool override (True -> 'adaptive', False -> 'fixed') when `guard_mode` is None.
            guard_mode: 'adaptive' | 'adaptive_fast' | 'static_guarded' | 'fixed'. Defaults to `self.guard_mode`
                        (or 'fixed' when explicit `substeps` is given without `guard`/`guard_mode`).
            static_depth: number of 4x refinement levels in 'static_guarded' mode (default 1: S vs 4*S).
            return_y: if True, returns `(x1, y1)` reusing the terminal `self.y(x1, w, p)` computed during guard checks.
            trip_check: 'endpoint' (v1 default) or 'intra_step' (continuous boundary-layer interlock check).
            return_trip_info: if True, appends a `TripAudit` to the return tuple (`(x1, y1, audit)` or `(x1, audit)`).
        """
        if trip_check not in TRIP_CHECK_MODES:
            raise ValueError(f"trip_check must be one of {TRIP_CHECK_MODES}, got {trip_check!r}")
        S = substeps or self.substeps
        if guard_mode is None:
            if guard is not None:
                mode = "adaptive" if guard else "fixed"
            elif substeps is not None:
                mode = "fixed"
            else:
                mode = self.guard_mode
        else:
            mode = guard_mode
        if mode not in GUARD_MODES:
            raise ValueError(f"guard_mode must be one of {GUARD_MODES}, got {mode!r}")

        ref = self.refresh if refresh is None else bool(refresh)
        need_y = bool(return_y or return_trip_info)
        s_acc = int(S)

        if mode == "fixed":
            if STATS is not None:
                x1, err, y1 = self._run(x, w, p, S, ref, static=True)
                STATS.append(err.cpu())
            else:
                x1 = self._run_fixed(x, w, p, S, ref)
                y1 = self.y(x1, w, p) if need_y else None
        elif mode == "static_guarded":
            # Zero .nonzero(), zero CPU-GPU sync: branchless torch.where refinement.
            x1, err, y1 = self._run(x, w, p, S, ref, static=True)
            if STATS is not None:
                STATS.append(err.cpu())
            finite_x = torch.isfinite(x).all(-1)
            need = (err > ERR_TOL) & finite_x
            k = REFINE
            atol, band = self.atol()
            for lvl in range(max(1, int(static_depth))):
                xr, e_fine, yr = self._run(x, w, p, S * k, True, static=True)
                x_prev, y_prev = x1, y1
                x1 = torch.where(need[:, None], xr, x1)
                y1 = torch.where(need[:, None], yr, y1)
                s_acc = max(s_acc, int(S * k))
                if lvl + 1 >= static_depth:
                    break
                d = ((xr - x_prev).abs() / atol).nan_to_num(INF, INF, INF).amax(-1)
                dy = ((yr - y_prev).abs() / band).nan_to_num(INF, INF, INF).amax(-1)
                still = (torch.maximum(d, dy) / (REFINE**2 - 1) > ERR_TOL) | (e_fine > RICH_OWN * ERR_TOL)
                need = need & still
                k *= REFINE
        elif mode == "adaptive_fast":
            # Branchless coarse step (zero per-substep syncs on ODEs and CUDA DAEs).
            # On CUDA during graph capture or on small/medium plants (S <= 4, nx <= 24),
            # run zero-sync branchless 4x guard so GPU rollout streams never stall on `.item()`.
            x1, y1, need, S_eff, alg_st = self._advance_adaptive_fast_coarse(x, w, p, S, ref)
            if self._use_cuda_branchless_adaptive_fast(x, S_eff):
                xr, _, yr = self._run(x, w, p, S_eff * REFINE, True, static=True, alg_static=alg_st)
                x1 = torch.where(need[:, None], xr, x1)
                y1 = torch.where(need[:, None], yr, y1)
                s_acc = max(s_acc, int(S_eff * REFINE))
            elif bool(need.any()):
                x1, y1, s_acc = self._advance_adaptive_fast_refine(x, w, p, S_eff, alg_st, x1, y1, need)
        else:
            # 'adaptive': Shampine + Richardson multi-level episode-selective refinement
            x1, err, y1 = self._run(x, w, p, S, ref, static=False)
            if STATS is not None:
                STATS.append(err.cpu())
            bad = ((err > ERR_TOL) & torch.isfinite(x).all(-1)).nonzero().flatten()
            k, xc, yc = REFINE, x1, y1
            while bad.numel():
                sub = self if bad.numel() == self.n else self.sub(bad)
                xb, wb, pb = x[bad], w[bad], p[bad]
                xr, e, yr = sub._run(xb, wb, pb, S * k, True, static=False)
                s_acc = max(s_acc, int(S * k))
                if bad.numel() == self.n:
                    x1, y1 = xr, yr
                else:
                    x1 = x1.index_copy(0, bad, xr)
                    y1 = y1.index_copy(0, bad, yr)
                if k >= REFINE**3:
                    break
                atol, band = self.atol()
                d = ((xr - xc[bad]).abs() / atol[bad]).nan_to_num(INF, INF, INF).amax(-1)
                dy = ((yr - yc[bad]).abs() / band[bad]).nan_to_num(INF, INF, INF).amax(-1)
                keep = (torch.maximum(d, dy) / (REFINE**2 - 1) > ERR_TOL) | (e > RICH_OWN * ERR_TOL)
                bad, xc, yc, k = bad[keep], x1, y1, k * REFINE

        if not return_trip_info:
            return (x1, y1) if return_y else x1

        assert y1 is not None
        if trip_check == "intra_step":
            audit = self._check_intra_step_trip(x, w, p, s_acc, y1, max_substeps=trip_max_substeps)
        else:
            m_end, v_end = self._trip_margins(y1)
            hit_e = m_end < 0.0
            pace = self.r["h"][:, 0].to(device=x.device, dtype=x.dtype)
            audit = TripAudit(
                hit=hit_e,
                first_hit_t=torch.where(hit_e, pace, torch.full_like(pace, float("nan"))),
                trip_var=torch.where(hit_e, v_end, torch.full_like(v_end, -1)),
                min_margin=m_end,
                resolved=torch.ones(x.shape[0], dtype=torch.bool, device=x.device),
                mode="endpoint",
            )
        return (x1, y1, audit) if return_y else (x1, audit)

    @torch.no_grad()
    def _run_fixed(self, x, w, p, S, refresh):
        """Zero-sync pure S-substep ROS2 fast path without Shampine error estimation or extra y() calls."""
        r = self.r
        h = r["h"] / S
        mass_gh = r["mass"] / (GAMMA * h)
        inv_g = 1.0 / GAMMA
        two_m_h = 2.0 * r["mass"] / h
        LU = piv = None
        for s in range(S):
            if s == 0 or refresh:
                f, J = self.fj(x, w, p)
                W = torch.diag_embed(mass_gh) - J
                with one(W):
                    LU, piv, _ = torch.linalg.lu_factor_ex(W)
            else:
                f = self.f(x, w, p)
            with one(LU):
                k1 = torch.linalg.lu_solve(LU, piv, (f * inv_g)[..., None])[..., 0]
            fm = self.f(x + k1, w, p)
            with one(LU):
                k2 = torch.linalg.lu_solve(LU, piv, ((fm - two_m_h * k1) * inv_g)[..., None])[..., 0]
            dx = 1.5 * k1 + 0.5 * k2
            if self.alg:
                dx = torch.minimum(torch.maximum(dx, -r["zstep"]), r["zstep"])
            x = torch.minimum(torch.maximum(x + dx, r["xlo"]), r["xhi"])
            if self.alg:
                alg_st = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
                x = self._algebraic(x, w, p, static=alg_st)
        return x

    @torch.no_grad()
    def _run(self, x, w, p, S, refresh, static=False, alg_static=None):
        """S substeps of ROS2. Returns (states, per-episode error estimate in output bands, y_end)."""
        r = self.r
        atol, band = self.atol()
        h = r["h"] / S
        dif = r["mass"] > 0
        err = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        esum, last = torch.zeros_like(x), None
        mass_gh = r["mass"] / (GAMMA * h)
        use_alg_static = static if alg_static is None else bool(alg_static)

        def judge(f1):
            nonlocal err, esum
            solve_lu, J_cur, x0, x1, f0, fm, k1, k2, dx = last
            jdx = r["mass"] * dx / (GAMMA * h) - (1.5 * f0 + 0.5 * fm - r["mass"] * k1 / h) / GAMMA
            cut_mask = (x1 != x0 + dx).any(-1)
            if static or x.device.type != "cpu":
                jdx = torch.where(cut_mask[:, None], (J_cur @ (x1 - x0)[..., None])[..., 0], jdx)
            else:
                cut = cut_mask.nonzero().flatten()
                if cut.numel():
                    jdx = jdx.index_copy(0, cut, (J_cur[cut] @ (x1 - x0)[cut][..., None])[..., 0])
            off = (f1 - f0 - jdx) * dif
            e = solve_lu(torch.stack((r["mass"] * (k1 + k2) / (2.0 * GAMMA * h), off), -1), cols=True)
            err = err + (e.abs().sum(-1) / atol).nan_to_num(INF, INF, INF).amax(-1)
            esum = esum + e.sum(-1)

        for s in range(S):
            if s == 0 or refresh:
                f, J = self.fj(x, w, p)
                if last is not None:
                    judge(f)
                W = torch.diag_embed(mass_gh) - J
                with one(W):
                    LU, piv, _ = torch.linalg.lu_factor_ex(W)

                def solve(b, cols=False, LU=LU, piv=piv):
                    with one(LU):
                        return torch.linalg.lu_solve(LU, piv, b if cols else b[..., None])[..., slice(None) if cols else 0]
            else:
                f = self.f(x, w, p)
                judge(f)

            k1 = solve(f / GAMMA)
            fm = self.f(x + k1, w, p)
            k2 = solve((fm - 2.0 * r["mass"] * k1 / h) / GAMMA)
            dx = 1.5 * k1 + 0.5 * k2
            if self.alg:
                dx = torch.minimum(torch.maximum(dx, -r["zstep"]), r["zstep"])
            x1 = torch.minimum(torch.maximum(x + dx, r["xlo"]), r["xhi"])
            if self.alg:
                x1 = self._algebraic(x1, w, p, static=use_alg_static)
            last = (solve, J, x, x1, f, fm, k1, k2, dx)
            x = x1

        judge(self.f(x, w, p))
        y_end = self.y(x, w, p)
        ey = (self.y(x - esum, w, p) - y_end).abs()
        err = torch.maximum(err, (ey / band).nan_to_num(INF, INF, INF).amax(-1))
        return x, err, y_end

    @torch.no_grad()
    def _algebraic(self, x, w, p, iters=None, tol=None, static=False):
        """Damped Newton projection onto algebraic equations (mass == 0) with singular-Jacobian safety."""
        r = self.r
        am = r["am"]
        is_f64 = x.dtype == torch.float64
        if tol is None:
            tol = 1e-11 if is_f64 else 1e-6
        if iters is None:
            iters = 16 if is_f64 else (4 if static else 8)
        clip = lambda v: torch.minimum(torch.maximum(v, r["xlo"]), r["xhi"])  # noqa: E731
        res = lambda v: (v * am / r["ascale"]).abs().amax(-1, keepdim=True).nan_to_num(INF, INF, INF)  # noqa: E731
        scalar_alg = self.n_alg_max == 1
        diag_pad = torch.diag_embed(1.0 - am) if not scalar_alg else None
        tiny_v = TINY_F32 if not is_f64 else TINY

        xk = x
        r0 = None
        if not static:
            r0 = res(self.f(xk, w, p))
            if bool((r0 <= tol).all()):
                return torch.where(am > 0, xk, x)

        for _ in range(iters):
            f, J = self.fj(xk, w, p)
            if r0 is None:
                r0 = res(f)
            if scalar_alg:
                jdiag = J.diagonal(dim1=-2, dim2=-1)
                safe_j = torch.where(jdiag.abs() < tiny_v, torch.where(jdiag >= 0, jdiag.new_full((), tiny_v), jdiag.new_full((), -tiny_v)), jdiag)
                dz = torch.where(am > 0, -f / safe_j, torch.zeros_like(f)).nan_to_num(0.0, 0.0, 0.0)
            else:
                A = J * am[:, :, None] * am[:, None, :] + diag_pad
                A_fin = torch.isfinite(A).flatten(1).all(-1)
                eye_pad = torch.eye(self.nx, dtype=x.dtype, device=x.device)[None]
                A_safe = torch.where(A_fin[:, None, None], A, eye_pad.expand_as(A))
                with one(A_safe):
                    lu, piv, info = torch.linalg.lu_factor_ex(A_safe)
                    dz = torch.linalg.lu_solve(lu, piv, (-f * am).nan_to_num(0.0, 0.0, 0.0)[..., None])[..., 0]
                sing = (info != 0) | (~A_fin)
                dz = torch.where(sing[:, None], torch.zeros_like(dz), dz).nan_to_num(0.0, 0.0, 0.0)
            dz = torch.minimum(torch.maximum(dz, -r["zstep"]), r["zstep"])
            x1, x2 = clip(xk + dz), clip(xk + dz * 0.25)
            r1 = res(self.f(x1, w, p))
            better1 = r1 < r0
            if static or not bool(better1.all()):
                r2 = res(self.f(x2, w, p))
                better2 = (~better1) & (r2 < r0)
                x_cand = torch.where(better1, x1, torch.where(better2, x2, xk))
                r_cand = torch.where(better1, r1, torch.where(better2, r2, r0))
            else:
                x_cand = x1
                r_cand = r1
            move = r0 > tol
            xk = torch.where(move, x_cand, xk)
            r0 = torch.where(move, r_cand, r0)
            if not static and bool((r0 <= tol).all()):
                break

        return torch.where(am > 0, xk, x)

    # ---- build tools (float64, CPU)
    def steady(
        self,
        w,
        p,
        x0=None,
        free=None,
        rows=None,
        targets=None,
        band=None,
        wlo=None,
        whi=None,
        homotopy=1,
        iters=40,
        tol=1e-8,
        start=None,
        fmask=None,
        minstep=1 / 256,
    ):
        """Solve f(x, w, p) = 0 by damped Newton with exact Jacobian and continuation homotopy."""
        n, nx = self.n, self.nx
        f64 = lambda a: a.double().cpu()  # noqa: E731
        w1, p1 = f64(w), f64(p)
        nf = 0 if free is None else (len(free) if isinstance(free, (list, tuple)) else free.shape[1])
        if nf:
            idx = lambda a: (  # noqa: E731
                torch.tensor(a, dtype=torch.long)[None].expand(n, -1) if isinstance(a, (list, tuple)) else a.long().cpu()
            )
            free, rows = idx(free), idx(rows)
            fm = torch.ones(n, nf, dtype=torch.bool) if fmask is None else fmask.bool().cpu()
            t1, bd = f64(targets), f64(band)
            wlo = torch.gather(self.wlo, 1, free) if wlo is None else f64(wlo)
            whi = torch.gather(self.whi, 1, free) if whi is None else f64(whi)
        if start is not None:
            xs, w0, p0 = (f64(a) for a in start)
            x = xs.clone() if x0 is None else f64(x0).clone()
        else:
            w0, p0 = self.wnom, self.pnom
            x = f64(self.x0 if x0 is None else x0).clone()
            if nf:
                xs, _, okn = self.steady(w0, p0, iters=iters, tol=tol)
                x = torch.where(okn[:, None], xs, x)
        if nf:
            t0 = torch.gather(self.linearise(x, w0, p0)[1], 1, rows)
        lo = torch.cat((self.xlo, torch.where(fm, wlo, torch.full_like(wlo, -INF))), 1) if nf else self.xlo
        hi = torch.cat((self.xhi, torch.where(fm, whi, torch.full_like(whi, INF))), 1) if nf else self.xhi
        walk = homotopy > 1 or nf or start is not None
        z = torch.cat((x, torch.where(fm, torch.gather(w0, 1, free), torch.zeros_like(wlo))), 1) if nf else x
        lam = torch.zeros(n, 1, dtype=torch.float64) if walk else torch.ones(n, 1, dtype=torch.float64)
        step_sz = torch.full((n, 1), 1.0 / homotopy, dtype=torch.float64)
        ok = torch.zeros(n, dtype=torch.bool)
        eye = torch.eye(nf, dtype=torch.float64)[None] if nf else None

        def inputs(ws, z_cur):
            if not nf:
                return ws
            return torch.cat((ws, ws[:, :1]), 1).scatter(
                1, torch.where(fm, free, torch.full_like(free, ws.shape[1])), z_cur[:, nx:]
            )[:, : ws.shape[1]]

        xsc, xm = self.xscale, self.xmask
        ms = torch.cat((self.zstep, torch.full_like(wlo, INF)), 1) if nf else self.zstep
        zsc = (
            torch.cat((xsc, torch.where(fm, (whi - wlo).clamp_min(1e-12), torch.ones_like(wlo))), 1)
            if nf
            else xsc
        )
        for _ in range(64 if walk else 1):
            live = (~ok & (step_sz[:, 0] >= minstep)).nonzero().flatten()
            if live.numel() == 0:
                break
            lt = (lam + step_sz).clamp_max(1.0)
            ws, ps = w0 + lt * (w1 - w0), p0 + lt * (p1 - p0)
            ts = t0 + lt * (t1 - t0) if nf else None

            def res(z_cur, sel=None):
                r_idx = live if sel is None else live[sel]
                wr = ws[r_idx]
                if nf:
                    fr, rw, fmr, bdr = free[r_idx], rows[r_idx], fm[r_idx], bd[r_idx]
                    wr = torch.cat((wr, wr[:, :1]), 1).scatter(
                        1, torch.where(fmr, fr, torch.full_like(fr, wr.shape[1])), z_cur[:, nx:]
                    )[:, : wr.shape[1]]
                f_v, y_v, A, B, C, D = self.linearise(
                    z_cur[:, :nx], wr, ps[r_idx], rows=None if r_idx.numel() == n else r_idx
                )
                F_v = f_v / xsc[r_idx]
                J_v = A / xsc[r_idx][:, :, None] + torch.diag_embed(1.0 - xm[r_idx])
                if nf:
                    cols = fr[:, None, :]
                    Fy = torch.where(fmr, (torch.gather(y_v, 1, rw) - ts[r_idx]) / bdr, z_cur[:, nx:])
                    Jxz = torch.gather(B, 2, cols.expand(-1, nx, -1)) / xsc[r_idx][:, :, None] * fmr[:, None, :]
                    Jyx = torch.gather(C, 1, rw[:, :, None].expand(-1, -1, nx)) / bdr[:, :, None] * fmr[:, :, None]
                    Dr = torch.gather(
                        torch.gather(D, 1, rw[:, :, None].expand(-1, -1, D.shape[2])),
                        2,
                        cols.expand(-1, nf, -1),
                    )
                    Jyz = torch.where(
                        fmr[:, :, None] & fmr[:, None, :],
                        Dr / bdr[:, :, None],
                        eye * (~fmr)[:, :, None],
                    )
                    F_v = torch.cat((F_v, Fy), 1)
                    J_v = torch.cat((torch.cat((J_v, Jxz), 2), torch.cat((Jyx, Jyz), 2)), 1)
                return F_v, J_v

            zn, oks = newton(res, z[live], lo[live], hi[live], iters, tol, ms[live], zsc[live])
            g = live[oks]
            z[g] = zn[oks]
            lam[g] = lt[g]
            ok[g] = lam[g, 0] >= 1.0
            step_sz[g] = 2.0 * step_sz[g]
            bad = live[~oks]
            step_sz[bad] = step_sz[bad] / 2.0
        return z[:, :nx], inputs(w0 + lam * (w1 - w0) if walk else w1.clone(), z), ok

    def discrete(self, A, B, substeps=None):
        """Decision map of `advance` on the linearised plant: x+ = Phi x + Gam w (deviations).

        Runs on `A.device` / `A.dtype` using safe `lu_factor_ex` and O(log S) binary exponentiation!
        """
        S = int(substeps or self.substeps)
        dev, dt = A.device, A.dtype
        h = (self.h.to(dev, dt) / S)[:, None, None]
        eye = torch.eye(self.nx, dtype=dt, device=dev)[None]
        M = torch.diag_embed(self.mass.to(dev, dt))
        Kmat = M - GAMMA * h * A
        with one(Kmat):
            lu, piv, info = torch.linalg.lu_factor_ex(Kmat)
            bad = info != 0
            if dev.type == "cpu" and bool(bad.any()):
                K_reg = Kmat + 1e-12 * eye
                lu_r, piv_r, _ = torch.linalg.lu_factor_ex(K_reg)
                lu = torch.where(bad[:, None, None], lu_r, lu)
                piv = torch.where(bad[:, None], piv_r, piv)
            # Solve W @ [h*A, h*B, M] in one batched LU solve instead of explicit inverse!
            rhs = torch.cat((h * A, h * B, M), dim=2)
            sol = torch.linalg.lu_solve(lu, piv, rhs)
        nx, nw = self.nx, self.nw
        P = sol[:, :, :nx]
        Q = sol[:, :, nx : nx + nw]
        WM = sol[:, :, nx + nw :]
        T = 2.0 * eye + 0.5 * P - WM
        Ph, Gh = eye + T @ P, T @ Q
        if S == 1:
            return Ph, Gh
        # O(log S) binary exponentiation for (Ph, Gh)^S (exact linear map composition!)
        Phi = eye.expand(A.shape[0], nx, nx).clone()
        Gam = torch.zeros_like(Gh)
        cur_p, cur_g = Ph, Gh
        rem = S
        while rem > 0:
            if rem & 1:
                Gam = cur_p @ Gam + cur_g
                Phi = cur_p @ Phi
            rem >>= 1
            if rem > 0:
                cur_g = cur_p @ cur_g + cur_g
                cur_p = cur_p @ cur_p
        return Phi, Gam

    def gains(self, x, w, p, doublings=14, levels=None, return_y=False):
        """At a steady point: C, D, Phi, Gam, steady gains Gv and integrating rates Gr (optional y)."""
        _, y, A, B, C, D = self.linearise(x, w, p)
        Phi, Gam = self.discrete(A, B)
        # Classify non-decaying / open-loop unstable equilibria BEFORE doubling (#295):
        # For unstable equilibria (rho > 1 + 1e-5), Phi^(2^doublings) diverges and would switch
        # definitions depending on float64 overflow. Compute the exact algebraic equilibrium
        # sensitivity D + C (I - Phi)^{-1} Gam (discrete equivalent of D - C A^{-1} B) directly,
        # while keeping doubling intact for stable & designated integrating units (rho <= 1 + 1e-5).
        fin_phi = torch.isfinite(Phi).flatten(1).all(-1)
        eye_x = torch.eye(Phi.shape[-1], dtype=Phi.dtype, device=Phi.device)[None]
        Phi_safe = torch.where(fin_phi[:, None, None], Phi, 2.0 * eye_x)
        rho = torch.linalg.eigvals(Phi_safe).abs().amax(dim=-1)
        unstable_u = (~fin_phi) | (rho > (1.0 + 1e-5))

        Gv = torch.zeros((Phi.shape[0], C.shape[1], Gam.shape[2]), dtype=Phi.dtype, device=Phi.device)
        Gr = torch.zeros_like(Gv)
        Pk = Phi.clone()

        stable_u = ~unstable_u
        if bool(stable_u.any()):
            Pk_s, X_s = Phi[stable_u], Gam[stable_u]
            for _ in range(doublings):
                X_s, Pk_s = X_s + Pk_s @ X_s, Pk_s @ Pk_s
            Gv_s, Gr_s = C[stable_u] @ X_s + D[stable_u], C[stable_u] @ (Pk_s @ Gam[stable_u])
            Gv[stable_u] = Gv_s
            Gr[stable_u] = Gr_s
            Pk[stable_u] = Pk_s
            bad_s = ~torch.isfinite(Gv_s).flatten(1).all(-1) | ~torch.isfinite(Gr_s).flatten(1).all(-1)
            if bool(bad_s.any()):
                s_idx = stable_u.nonzero().flatten()[bad_s]
                unstable_u = unstable_u.clone()
                unstable_u[s_idx] = True

        if bool(unstable_u.any()):
            X_ss, info_ss = torch.linalg.solve_ex(eye_x - Phi[unstable_u], Gam[unstable_u])
            if bool((info_ss != 0).any()):
                X_ss = torch.linalg.pinv(eye_x - Phi[unstable_u], rtol=1e-9) @ Gam[unstable_u]
            Gv[unstable_u] = C[unstable_u] @ X_ss + D[unstable_u]
            Gr[unstable_u] = C[unstable_u] @ Gam[unstable_u]

        if levels is not None and bool(levels.any()):
            lev_u = levels & (~unstable_u)[:, None]
            if bool(lev_u.any()):
                lev = lev_u[:, :, None]
                off = Gv - (2**doublings) * Gr
                Gv = torch.where(lev_u.any(-1)[:, None, None] & ~lev, off - self.follow(Pk, C, lev_u) @ (off * lev), Gv)
        if return_y:
            return C, D, Phi, Gam, Gv, Gr, y
        return C, D, Phi, Gam, Gv, Gr

    @staticmethod
    def lasting(Phi, doublings=14):
        for _ in range(doublings):
            Phi = Phi @ Phi
        return Phi

    @staticmethod
    def follow(Pk, C, levels):
        return (C @ Pk) @ torch.linalg.pinv((C * levels[:, :, None]) @ Pk, rtol=1e-9)

    def responses(self, x, w, p, L, substeps=None, *, on_device=None):
        """(n, L+1, ny, nw) unit step responses of the linearised decision map."""
        use_dev = (x.device.type != "cpu") if on_device is None else bool(on_device)
        _, _, A, B, C, D = self.linearise(x, w, p, on_device=use_dev)
        Phi, Gam = self.discrete(A, B, substeps)
        n, nx, nw = Gam.shape
        ny = C.shape[1]
        X_all = torch.empty(n, L, nx, nw, dtype=Gam.dtype, device=Gam.device)
        X = torch.zeros_like(Gam)
        for t in range(L):
            X = Phi @ X + Gam
            X_all[:, t] = X
        # Single batched matmul C @ X_all + D across all L lags!
        Y_pos = torch.matmul(C[:, None, :, :], X_all) + D[:, None, :, :]
        return torch.cat((torch.zeros(n, 1, ny, nw, dtype=D.dtype, device=D.device), Y_pos), dim=1)

    def linear_decision_map(self, x, w, p, substeps=None, *, on_device=None):
        """Return `(f, y, Phi, Gam, C, D)` of the linearised decision map on `x.device` (for fast state-space rollouts)."""
        use_dev = (x.device.type != "cpu") if on_device is None else bool(on_device)
        f, y, A, B, C, D = self.linearise(x, w, p, on_device=use_dev)
        Phi, Gam = self.discrete(A, B, substeps)
        return f, y, Phi, Gam, C, D


def _rows(pk, rows):
    if pk.shared:
        return pk
    s = object.__new__(Packed)
    s.nreg = pk.nreg
    s.nx, s.nw, s.npar = pk.nx, pk.nw, pk.npar
    s.shared = False
    s._num_plants = pk._num_plants
    s._base_pk = pk._base_pk
    s._pid = None if pk._pid is None else pk._pid[rows]
    s._triton_flat = None
    s._triton_groups = None
    s.tiny_val = pk.tiny_val
    s._tiny_pos = pk._tiny_pos
    s._tiny_neg = pk._tiny_neg
    pick = lambda a: a if a.shape[0] == 1 else a[rows]  # noqa: E731
    s.levels = [[(o0, o1, name, tuple(pick(a) for a in arr)) for o0, o1, name, arr in lv] for lv in pk.levels]
    s.out, s.pos = {q: pick(v) for q, v in pk.out.items()}, {q: pick(v) for q, v in pk.pos.items()}
    return s


STEPS = (1.0, 0.5, 0.2, 0.05)


def newton(res, z, lo, hi, iters=40, tol=1e-8, maxstep=None, scale=None):
    """Damped Newton solver for a batch of square nonlinear systems."""
    z = torch.minimum(torch.maximum(z.clone(), lo), hi)
    F_v, J = res(z)
    nrm = F_v.abs().amax(-1).nan_to_num(INF, INF, INF)
    stuck = torch.zeros_like(nrm, dtype=torch.bool)
    eye = torch.eye(J.shape[-1], dtype=J.dtype)[None]
    short = torch.tensor(STEPS[1:], dtype=z.dtype)
    ns = short.numel()
    sc = torch.ones_like(z) if scale is None else scale
    big = lambda v: v.abs().amax(-1).nan_to_num(INF, INF, INF)  # noqa: E731
    for _ in range(iters):
        act = ((nrm >= tol) & ~stuck).nonzero().flatten()
        if act.numel() == 0:
            break
        Ja = J[act]
        Ja = torch.where(torch.isfinite(Ja).flatten(1).all(-1)[:, None, None], Ja, eye.expand_as(Ja))
        with one(Ja):
            lu, piv, info = torch.linalg.lu_factor_ex(Ja)
        sing = (info != 0)[:, None]

        def step_fn(Fv, rows=None):
            a, b = (lu, piv) if rows is None else (lu[rows], piv[rows])
            with one(a):
                dz = torch.linalg.lu_solve(a, b, -Fv.nan_to_num(0.0, 0.0, 0.0)[..., None])[..., 0]
            return torch.where(sing if rows is None else sing[rows], torch.zeros_like(dz), dz).nan_to_num(0.0, 0.0, 0.0)

        dz = step_fn(F_v[act])
        if maxstep is not None:
            dz = torch.minimum(torch.maximum(dz, -maxstep[act]), maxstep[act])
        size = big(dz / sc[act])
        zn = torch.minimum(torch.maximum(z[act] + dz, lo[act]), hi[act])
        Fn, Jn = res(zn, act)
        nn = big(Fn)
        better = (big(step_fn(Fn) / sc[act]) < size) | (nn < tol)
        b = act[better]
        z[b], F_v[b], J[b], nrm[b] = zn[better], Fn[better], Jn[better], nn[better]
        rest = (~better).nonzero().flatten()
        if rest.numel():
            i = act[rest]
            m = i.numel()
            zc = torch.minimum(
                torch.maximum(z[i][:, None] + short[None, :, None] * dz[rest][:, None], lo[i][:, None]),
                hi[i][:, None],
            ).reshape(m * ns, -1)
            rep = rest.repeat_interleave(ns)
            Fc, Jc = res(zc, i.repeat_interleave(ns))
            nc = big(Fc)
            good = ((big(step_fn(Fc, rep) / sc[act][rep]) < size[rep]) | (nc < tol)).view(m, ns)
            pick = torch.arange(m) * ns + good.to(torch.int64).argmax(1)
            ok_any = good.any(1)
            b = i[ok_any]
            z[b], F_v[b], J[b], nrm[b] = zc[pick][ok_any], Fc[pick][ok_any], Jc[pick][ok_any], nc[pick][ok_any]
            stuck[i[~ok_any]] = True
    return z, nrm < 1e3 * tol
