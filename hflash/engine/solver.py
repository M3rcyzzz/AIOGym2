"""Generic batched differentiable ODE/DAE mechanistic solver for hflash.

A plant is a `Plant`: states, inputs (MVs and loads), parameters, right-hand sides and outputs written as
symbolic expressions (`hflash.engine.expr`). `Mech` packs the compiled tables of the plants in a batch
(one per episode, of arbitrary structure, padded to a common layout) and provides:

  f, fj, y      right-hand sides, Jacobian df/dx, and outputs
  advance       one decision via L-stable two-stage ROS2 (Verwer et al. 1999) with algebraic DAE Newton
                projection and exact Implicit Function Theorem (IFT) backward pass at algebraic roots.
                Honest differentiable contract:
                  - exact_jac_grad=False (default): frozen-Jacobian ROS2 adjoint (fast, O(1) LU solve);
                    DAE roots remain exact IFT.
                  - exact_jac_grad=True: differentiates through df/dx in W = M/(gamma*h) - J as well,
                    enabling exact `torch.autograd.gradcheck` and ablation studies.
                Three accuracy guard modes (`guard_mode`):
                  - 'adaptive' (eval/audit default): Shampine + Richardson multi-level episode refinement
                  - 'static_guarded' (GPU torch.compile / fast mixed training): zero `.nonzero()`, zero
                    CPU-GPU sync, branchless `torch.where` selection between coarse (S) and 4x fine
                    (4*S, refresh=True) steps
                  - 'fixed': fixed `substeps` without refinement (for step-size convergence studies)
  steady        batched damped Newton with exact Jacobian and continuation homotopy
  linearise / linearize, discrete, gains, responses, sub, tripped
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from hflash.engine.expr import CLS, E, Graph, TINY, compile_table

GAMMA = 1.0 + 1.0 / math.sqrt(2.0)
INF = float("inf")
BIG = 96                         # batched CPU LU above this order runs single-threaded (`one`)
ERR_TOL, REFINE, AHEAD, RICH_OWN = 1.0, 4, 8, 2.0
GUARD = 2
GUARD_MODES = ("adaptive", "static_guarded", "fixed")
STATS = None                     # optional list to collect plain-step error estimates (n,)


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

    def __init__(self, name, dt, time_unit=1.0, substeps=1, refresh=False):
        self.name = name
        self.dt = float(dt)
        self.time_unit = float(time_unit)
        self.substeps = int(substeps)
        self.refresh = bool(refresh)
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

    def mv(self, name, lo, hi, slew, nom=None):
        """A manipulated input in physical units: range, largest move per decision, nominal value."""
        self.ws.append(
            dict(
                name=name,
                kind="mv",
                lo=float(lo),
                hi=float(hi),
                slew=float(slew),
                nom=float((lo + hi) / 2 if nom is None else nom),
            )
        )
        return E(self.g, self.g.leaf("w", len(self.ws) - 1))

    def load(self, name, nom, lo, hi, measured=False):
        """A load (disturbance) input: nominal value and range."""
        self.ws.append(
            dict(
                name=name,
                kind="load",
                lo=float(lo),
                hi=float(hi),
                nom=float(nom),
                measured=bool(measured),
            )
        )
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
            g = self.g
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
            self._tab[kind] = t
        return self._tab[kind]

    def nominal(self):
        """x0, w nominal, p nominal as float64 rows."""
        t = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
        return t([s["x0"] for s in self.xs]), t([w["nom"] for w in self.ws]), t([p["nom"] for p in self.ps])


_FN = dict(
    exp=lambda v: torch.exp(v.clamp(-80.0, 80.0)),
    log=lambda v: torch.log(v.clamp_min(TINY)),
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
        lead = np.array([0, 2, 2 + nx, 2 + nx + nw])  # spaces -1 (fixed), -2 x, -3 w, -4 p

        def reg(a):
            sp, ix = a[..., 0], a[..., 1]
            return np.where(sp < 0, lead[np.clip(-sp - 1, 0, 3)], base[np.clip(sp, 0, None)]) + ix

        P, M = len(tabs), tabs[0].M
        to = lambda a, flt=False: torch.as_tensor(a, device=device, dtype=dtype if flt else torch.long)  # noqa: E731
        self.levels = []
        for l in range(1, L):
            lv = []
            for c, name in enumerate(CLS):
                K = int(count[l, c])
                if not K:
                    continue
                if name == "lin":
                    idx = np.ones((P, K, M), dtype=np.int64)
                    coef = np.zeros((P, K, M))
                    c0 = np.zeros((P, K))
                    for i, t in enumerate(tabs):
                        if (l, c) in t.ops:
                            r, cf, z = t.ops[(l, c)]
                            idx[i, : len(r)], coef[i, : len(r)], c0[i, : len(r)] = reg(r), cf, z
                    lv.append((name, (to(idx.reshape(P, K * M)), to(coef, True), to(c0, True))))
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
                    lv.append((name, tuple(to(idx[:, :, j]) for j in range(na))))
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
        if self.out[next(iter(self.out))].shape[0] == 1:
            return self
        s = object.__new__(Packed)
        s.nreg = self.nreg
        s.levels = [[(name, tuple(a[pid] for a in arr)) for name, arr in lv] for lv in self.levels]
        s.out, s.pos = {q: v[pid] for q, v in self.out.items()}, {q: v[pid] for q, v in self.pos.items()}
        return s


def run(pk, x, w, p):
    """Evaluate all registers (n, nreg) of packed tables at states x, inputs w, and parameters p."""
    n = x.shape[0]
    one_reg = x.new_ones(n, 1)
    R = torch.cat((one_reg, torch.zeros_like(one_reg), x, w, p), 1)
    G = lambda i: torch.gather(R, 1, i.expand(n, -1))  # noqa: E731
    for lv in pk.levels:
        parts = []
        for name, a in lv:
            if name == "lin":
                idx, coef, c0 = a
                parts.append((G(idx).view(n, *coef.shape[1:]) * coef).sum(-1) + c0)
            elif name == "mul":
                parts.append(G(a[0]) * G(a[1]))
            elif name == "div":
                # Preserve sign of b across zero so negative tiny denominators do not flip sign!
                b = G(a[1])
                tiny_signed = torch.where(b >= 0, torch.full_like(b, TINY), torch.full_like(b, -TINY))
                safe_b = torch.where(b.abs() < TINY, tiny_signed, b)
                parts.append(G(a[0]) / safe_b)
            else:
                parts.append(_FN[name](G(a[0])))
        R = torch.cat([R] + parts, 1)
    return R


def _out(pk, R, q):
    return torch.gather(R, 1, pk.out[q].expand(R.shape[0], -1))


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
        exact_jac_grad=False,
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
        self.exact_jac_grad = bool(exact_jac_grad)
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
            trlo=trip(0, -INF).to(self.device),
            trhi=trip(1, INF).to(self.device),
        )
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
            exact_jac_grad=self.exact_jac_grad,
        )

    def pack(self, kind, build=False):
        key = (kind, build)
        if key not in self._pk:
            dims = dict(
                f=self.nx,
                y=self.ny,
                fx=(self.nx, self.nx),
                fw=(self.nx, self.nw),
                yx=(self.ny, self.nx),
                yw=(self.ny, self.nw),
            )
            dev, dt = (torch.device("cpu"), torch.float64) if build else (self.device, self.dtype)
            bk = (kind, str(dev), dt)
            if bk not in self._base:
                self._base[bk] = Packed([q.table(kind) for q in self.plants], self.nx, self.nw, self.np, dims, dev, dt)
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
            exact_jac_grad=self.exact_jac_grad,
        )

    # ---- evaluation
    def f(self, x, w, p):
        pk = self.pack("f")
        return _out(pk, run(pk, x, w, p), "f")

    def fj(self, x, w, p):
        pk = self.pack("fj")
        R = run(pk, x, w, p)
        return _out(pk, R, "f"), _mat(pk, R, "fx", self.nx, self.nx)

    def y(self, x, w, p):
        pk = self.pack("y")
        return _out(pk, run(pk, x, w, p), "y")

    def linearise(self, x, w, p, rows=None):
        """f, y, A = df/dx, B = df/dw, C = dy/dx, D = dy/dw (float64, CPU); rows: subset of episodes."""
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
        return ((y.double() < self.r["trlo"]) | (y.double() > self.r["trhi"])).any(-1)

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

    def advance(
        self,
        x,
        w,
        p,
        substeps=None,
        refresh=None,
        guard=None,
        guard_mode=None,
        exact_jac_grad=None,
        static_depth=1,
    ):
        """Advance states by one decision with inputs held constant.

        Args:
            substeps: explicit substep count (defaults to plant's own `self.substeps`).
            refresh: recompute Jacobian at every substep (defaults to `self.refresh`).
            guard: legacy bool override (True -> 'adaptive', False -> 'fixed') when `guard_mode` is None.
            guard_mode: 'adaptive' | 'static_guarded' | 'fixed'. Defaults to `self.guard_mode`
                        (or 'fixed' when explicit `substeps` is given without `guard`/`guard_mode`).
            exact_jac_grad: if True, keep autograd gradients through df/dx in W (for exact gradcheck).
            static_depth: number of 4x refinement levels in 'static_guarded' mode (default 1: S vs 4*S).
        """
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

        ejg = self.exact_jac_grad if exact_jac_grad is None else bool(exact_jac_grad)
        ref = self.refresh if refresh is None else bool(refresh)

        if mode == "fixed":
            x1, err = self._run(x, w, p, S, ref, exact_jac_grad=ejg, static=False)
            if STATS is not None:
                STATS.append(err.detach().cpu())
            return x1

        if mode == "static_guarded":
            # Zero .nonzero(), zero CPU-GPU sync: branchless torch.where refinement.
            x1, err = self._run(x, w, p, S, ref, exact_jac_grad=ejg, static=True)
            if STATS is not None:
                STATS.append(err.detach().cpu())
            finite_x = torch.isfinite(x).all(-1)
            need = (err > ERR_TOL) & finite_x
            k = REFINE
            atol, band = self.atol()
            for lvl in range(max(1, int(static_depth))):
                xr, e_fine = self._run(x, w, p, S * k, True, exact_jac_grad=ejg, static=True)
                x_prev = x1
                x1 = torch.where(need[:, None], xr, x1)
                if lvl + 1 >= static_depth:
                    break
                with torch.no_grad():
                    xo, xn = x_prev.detach(), xr.detach()
                    d = ((xn - xo).abs() / atol).nan_to_num(INF, INF, INF).amax(-1)
                    dy = ((self.y(xn, w, p) - self.y(xo, w, p)).abs() / band).nan_to_num(INF, INF, INF).amax(-1)
                    still = (torch.maximum(d, dy) / (REFINE**2 - 1) > ERR_TOL) | (e_fine > RICH_OWN * ERR_TOL)
                need = need & still
                k *= REFINE
            return x1

        # 'adaptive': Shampine + Richardson multi-level episode-selective refinement
        x1, err = self._run(x, w, p, S, ref, exact_jac_grad=ejg, static=False)
        if STATS is not None:
            STATS.append(err.detach().cpu())
        bad = ((err > ERR_TOL) & torch.isfinite(x).all(-1)).nonzero().flatten()
        k, xc = REFINE, x1
        while bad.numel():
            sub = self if bad.numel() == self.n else self.sub(bad)
            xb, wb, pb = x[bad], w[bad], p[bad]
            xr, e = sub._run(xb, wb, pb, S * k, True, exact_jac_grad=ejg, static=False)
            x1 = xr if bad.numel() == self.n else x1.index_copy(0, bad, xr)
            if k >= REFINE**3:
                break
            with torch.no_grad():
                atol, band = self.atol()
                xo, xn = xc[bad].detach(), xr.detach()
                d = ((xn - xo).abs() / atol[bad]).nan_to_num(INF, INF, INF).amax(-1)
                dy = ((sub.y(xn, wb, pb) - sub.y(xo, wb, pb)).abs() / band[bad]).nan_to_num(INF, INF, INF).amax(-1)
                keep = (torch.maximum(d, dy) / (REFINE**2 - 1) > ERR_TOL) | (e > RICH_OWN * ERR_TOL)
            bad, xc, k = bad[keep], x1, k * REFINE
        return x1

    def _run(self, x, w, p, S, refresh, exact_jac_grad=False, static=False):
        """S substeps of ROS2. Returns (states, per-episode error estimate in output bands)."""
        r = self.r
        atol, band = self.atol()
        h = r["h"] / S
        dif = r["mass"] > 0
        err = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        esum, last = torch.zeros_like(x).detach(), None

        def judge(f1):
            nonlocal err, esum
            with torch.no_grad():
                solve_ng, J_ng, x0, x1, f0, fm, k1, k2, dx = last
                jdx = r["mass"] * dx / (GAMMA * h) - (1.5 * f0 + 0.5 * fm - r["mass"] * k1 / h) / GAMMA
                cut_mask = (x1 != x0 + dx).any(-1)
                if static:
                    jdx = torch.where(cut_mask[:, None], (J_ng @ (x1 - x0)[..., None])[..., 0], jdx)
                else:
                    cut = cut_mask.nonzero().flatten()
                    if cut.numel():
                        jdx = jdx.index_copy(0, cut, (J_ng[cut] @ (x1 - x0)[cut][..., None])[..., 0])
                off = (f1.detach() - f0 - jdx) * dif
                e = solve_ng(torch.stack((r["mass"] * (k1 + k2) / (2.0 * GAMMA * h), off), -1), cols=True)
                err = err + (e.abs().sum(-1) / atol).nan_to_num(INF, INF, INF).amax(-1)
                esum = esum + e.sum(-1)

        for s in range(S):
            if s == 0 or refresh:
                f, J = self.fj(x, w, p)
                if not exact_jac_grad:
                    J = J.detach()
                if last is not None:
                    judge(f)
                W = torch.diag_embed(r["mass"] / (GAMMA * h)) - J
                W_det = W.detach()
                with one(W_det):
                    LU_ng, piv_ng, _ = torch.linalg.lu_factor_ex(W_det)

                def solve_ng(b, cols=False, LU=LU_ng, piv=piv_ng):
                    with one(LU):
                        return torch.linalg.lu_solve(LU, piv, b if cols else b[..., None])[..., slice(None) if cols else 0]

                if exact_jac_grad:
                    def solve(b, W_cur=W):
                        with one(W_cur):
                            return torch.linalg.solve(W_cur, b[..., None])[..., 0]
                else:
                    def solve(b, LU=LU_ng, piv=piv_ng):
                        with one(LU):
                            return torch.linalg.lu_solve(LU, piv, b[..., None])[..., 0]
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
                x1 = self._algebraic(x1, w, p, static=static)
            last = (solve_ng, J.detach(), x.detach(), x1.detach(), f.detach(), fm.detach(), k1.detach(), k2.detach(), dx.detach())
            x = x1

        with torch.no_grad():
            xd = x.detach()
            judge(self.f(xd, w, p))
            ey = (self.y(xd - esum, w, p) - self.y(xd, w, p)).abs()
            err = torch.maximum(err, (ey / band).nan_to_num(INF, INF, INF).amax(-1))
        return x, err

    def _algebraic(self, x, w, p, iters=None, tol=None, static=False):
        """Damped Newton on algebraic equations (mass == 0) + exact Implicit Function Theorem backward hook.

        In forward mode, Newton converges the algebraic root z* under `torch.no_grad()` (zero host sync
        when `static=True`). If autograd is enabled, one linear solve with the exact root Jacobian
        attaches the exact IFT derivative dz*/d(x_diff, w, p) = -J_zz^{-1} df_z/d(x_diff, w, p) without
        altering the forward root value.
        """
        r = self.r
        am = r["am"]
        is_f64 = x.dtype == torch.float64
        if tol is None:
            tol = 1e-11 if is_f64 else 1e-6
        if iters is None:
            iters = 16 if is_f64 else 8
        clip = lambda v: torch.minimum(torch.maximum(v, r["xlo"]), r["xhi"])  # noqa: E731
        res = lambda v: (v * am / r["ascale"]).abs().amax(-1, keepdim=True)  # noqa: E731

        with torch.no_grad():
            xk = x.detach()
            wk = w.detach()
            pk = p.detach()
            r0 = None
            for _ in range(iters):
                f, J = self.fj(xk, wk, pk)
                r0 = res(f) if r0 is None else r0
                A = J * am[:, :, None] * am[:, None, :] + torch.diag_embed(1.0 - am)
                with one(A):
                    dz = torch.linalg.solve(A, (-f * am)[..., None])[..., 0]
                dz = torch.minimum(torch.maximum(dz, -r["zstep"]), r["zstep"])
                x1, x2 = clip(xk + dz), clip(xk + dz * 0.25)
                r1 = res(self.f(x1, wk, pk))
                better = r1 < r0
                if static or not bool(better.all()):
                    r1 = torch.where(better, r1, res(self.f(x2, wk, pk)))
                move = r0 > tol
                xk = torch.where(move, torch.where(better, x1, x2), xk)
                r0 = torch.where(move, r1, r0)
                if not static and bool((r0 <= tol).all()):
                    break

        am_bool = am > 0
        x_in = torch.where(am_bool, xk, x)
        if not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad or p.requires_grad)):
            return x_in

        # Exact Implicit Function Theorem (IFT) backward attachment at the converged algebraic root.
        f_root, J_root = self.fj(x_in, w, p)
        A_root = (J_root * am[:, :, None] * am[:, None, :]).detach() + torch.diag_embed(1.0 - am)
        with one(A_root):
            dz_ift = torch.linalg.solve(A_root, (-f_root * am)[..., None])[..., 0]
        interior = am_bool & (xk > r["xlo"]) & (xk < r["xhi"])
        dz_ift = torch.where(interior, dz_ift, torch.zeros_like(dz_ift))
        # Forward value is exact `x_in`; backward gradient is exact IFT through `dz_ift`.
        return x_in + (dz_ift - dz_ift.detach())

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
        """Decision map of `advance` on the linearised plant: x+ = Phi x + Gam w (deviations)."""
        S = substeps or self.substeps
        h = (self.h / S)[:, None, None]
        eye = torch.eye(self.nx, dtype=torch.float64)[None]
        M = torch.diag_embed(self.mass)
        with one(A):
            W = torch.linalg.inv(M - GAMMA * h * A)
        P, Q = W @ (h * A), W @ (h * B)
        T = 2.0 * eye + 0.5 * P - W @ M
        Ph, Gh = eye + T @ P, T @ Q
        Phi, Gam = Ph, Gh
        for _ in range(S - 1):
            Phi, Gam = Ph @ Phi, Ph @ Gam + Gh
        return Phi, Gam

    def gains(self, x, w, p, doublings=14, levels=None):
        """At a steady point: C, D, Phi, Gam, steady gains Gv and integrating rates Gr."""
        _, _, A, B, C, D = self.linearise(x, w, p)
        Phi, Gam = self.discrete(A, B)
        Pk, X = Phi, Gam
        for _ in range(doublings):
            X, Pk = X + Pk @ X, Pk @ Pk
        Gv, Gr = C @ X + D, C @ (Pk @ Gam)
        if levels is not None and bool(levels.any()):
            lev = levels[:, :, None]
            off = Gv - (2**doublings) * Gr
            Gv = torch.where(levels.any(-1)[:, None, None] & ~lev, off - self.follow(Pk, C, levels) @ (off * lev), Gv)
        return C, D, Phi, Gam, Gv, Gr

    @staticmethod
    def lasting(Phi, doublings=14):
        for _ in range(doublings):
            Phi = Phi @ Phi
        return Phi

    @staticmethod
    def follow(Pk, C, levels):
        return (C @ Pk) @ torch.linalg.pinv((C * levels[:, :, None]) @ Pk, rtol=1e-9)

    def responses(self, x, w, p, L, substeps=None):
        """(n, L+1, ny, nw) unit step responses of the linearised decision map."""
        _, _, A, B, C, D = self.linearise(x, w, p)
        Phi, Gam = self.discrete(A, B, substeps)
        out, X = [torch.zeros_like(D)], torch.zeros_like(Gam)
        for _ in range(L):
            X = Phi @ X + Gam
            out.append(C @ X + D)
        return torch.stack(out, 1)


def _rows(pk, rows):
    s = object.__new__(Packed)
    s.nreg = pk.nreg
    pick = lambda a: a if a.shape[0] == 1 else a[rows]  # noqa: E731
    s.levels = [[(name, tuple(pick(a) for a in arr)) for name, arr in lv] for lv in pk.levels]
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
