"""Dynamic flowsheet unit primitives compiled to `hflash.engine.solver.Plant` tables.

Units: kmol, kJ, K, kPa, m, model time in `time_unit` seconds (an hour by default).
Includes safety interlock (`trip=`) limits on column top pressure, flooding dP, and drum/sump levels.
"""
import copy
import hashlib
import json
import math
import os
import pathlib
import threading
import torch

from hflash.engine import props as PP
from hflash.engine.expr import E, clamp, exp, log, maximum, minimum, relu, sqrt, step
from hflash.engine.props import R, dot
from hflash.engine.solver import INF, Mech, Plant

GRAV = 9.80665
NOMINAL = pathlib.Path(__file__).with_name("nominal.json")
CPW = 75.4                       # liquid water, kJ/(kmol K)


class Stream:
    """A flow of material: F (kmol per time unit), composition, molar enthalpy."""

    def __init__(self, F, z, h):
        self.F, self.z, self.h = F, z, h


class Liquid:
    """A liquid holdup: moles of every species and temperature (states)."""

    def __init__(self, fs, name, pkg, n0, T0, k=None):
        P, M0 = fs.P, float(sum(n0))
        self.fs, self.name, self.pkg, self.k = fs, name, pkg, k
        self.n = [P.state(f"{name}.{s}", v, lo=0.0, scale=M0) for s, v in zip(pkg.species, n0)]
        self.T = P.state(f"{name}.T", T0, lo=pkg.d.get("Tlo", 200.0) - 80.0, hi=pkg.d.get("Thi", 600.0) + 80.0, scale=10.0)
        self.M = maximum(sum(self.n[1:], self.n[0]), 1e-9 * M0).held if pkg.nc > 1 else self.n[0]
        self.x = [v / self.M for v in self.n] if pkg.nc > 1 else [1.0]
        self.hli = pkg.hl_i(self.T, self.x)
        self.hl = dot(self.x, self.hli).held if pkg.nc > 1 else self.hli[0]
        self.vol = dot(self.n, pkg.vl_i(self.T)).held
        self.mass = dot(self.n, pkg.mw)
        self.dn, self.dH = [0.0] * pkg.nc, 0.0
        self._vle = None
        fs.nodes.append(self)

    def _eq(self):
        if self._vle is None:
            pk = self.pkg
            P, y = pk.bubble(self.x, self.T, self.k)
            hv = dot(y, pk.hv_i(self.T, P)).held
            self._vle = dict(P=P, y=y, hv=hv, rhov=P / (pk.z(y) * R * self.T), mwv=pk.mwm(y))
        return self._vle

    P = property(lambda self: self._eq()["P"])
    y = property(lambda self: self._eq()["y"])
    hv = property(lambda self: self._eq()["hv"])
    rhov = property(lambda self: self._eq()["rhov"])
    mwv = property(lambda self: self._eq()["mwv"])

    def liquid(self, F):
        return Stream(F, self.x, self.hl)

    def vapour(self, F):
        return Stream(F, self.y, self.hv)

    def add(self, s, sign=1.0):
        for i in range(self.pkg.nc):
            self.dn[i] = self.dn[i] + sign * (s.F * s.z[i])
        self.dH = self.dH + sign * (s.F * s.h)

    def heat(self, Q):
        self.dH = self.dH + Q

    def close(self):
        P, pk = self.fs.P, self.pkg
        for v, d in zip(self.n, self.dn):
            P.der(v, d)
        P.der(self.T, (self.dH - dot(self.hli, self.dn)) / (dot(self.n, pk.cpl_i(self.T)) + self.M * pk.cpe(self.x, self.T)))


class Flowsheet:
    def __init__(self, name, dt, time_unit=3600.0, substeps=1, refresh=False):
        self.P = Plant(name, dt, time_unit=time_unit, substeps=substeps, refresh=refresh)
        self.tu, self.nodes = float(time_unit), []
        self.mv, self.load, self.param, self.out, self.state = self.P.mv, self.P.load, self.P.param, self.P.out, self.P.state

    def liquid(self, pkg, name, n0, T0, k=None):
        return Liquid(self, name, pkg, n0, T0, k)

    def move(self, s, src=None, dst=None):
        if src is not None:
            src.add(s, -1.0)
        if dst is not None:
            dst.add(s)
        return s

    def close(self, settle=True):
        for nd in self.nodes:
            nd.close()
        if settle:
            nominal(self.P)
        return self.P


# ---------------------------------------------------------------- resistances
def root(dp, d0):
    """Regularized square-root flow resistance: dp / sqrt(dp + d0) for dp > 0, 0 otherwise."""
    q = relu(dp)
    return q / sqrt(q + d0)


def weir(fs, t, area, lw, hw, c=1.84):
    """Liquid over a tray weir (Francis formula), kmol per time unit."""
    how = relu(t.vol / area - hw)
    return (c * lw * fs.tu) * how * sqrt(how) * t.M / t.vol


def holes(fs, lo, up, ah, xi=1.9, head=0.0, cf=1.0, d0=0.01):
    """Vapour up through tray perforations against upper pressure and liquid head (kPa)."""
    return (ah * math.sqrt(2e3 / xi) * fs.tu) * cf * sqrt(lo.rhov / lo.mwv) * root(lo.P - up.P - head, d0)


def wet(t, area, beta=0.6):
    """Aerated liquid hydrostatic pressure on a tray (kPa)."""
    return (beta * GRAV / (1e3 * area)) * t.mass


def valve(cv, x, dp, d0=1.0):
    """Linear-trim valve: flow = cv * x * sqrt(dp)."""
    return cv * x * root(dp, d0)


def pumped(cv, x, dp, head, kq, d0=1.0):
    """Pump curve (head - kq * F^2) and control valve in series against pressure rise dp."""
    return cv * x * root(head - dp, d0) / sqrt(1.0 + kq * (cv * x) * (cv * x))


def tsat(pkg, P, i=0):
    """Boiling temperature of pure species i at P (inverted Antoine)."""
    a, b, c = pkg.ant[i]
    return b / (a - log(P)) - c


def cooler(F, Th, Tc, ua0, F0, share=0.5, cp=CPW):
    """Condenser/cooler duty with F^0.8 film conductance scaling."""
    ua = ua0 / ((1.0 - share) + share * exp(-0.8 * log(F / F0)))
    return F * cp * (Th - Tc) * (1.0 - exp(-ua / (F * cp)))


def pi(fs, name, e, kc, ti, lo=0.0, hi=1.0, bias=0.5):
    """Base-layer PI controller with conditional-integration anti-windup."""
    I = fs.state(f"{name}.I", 0.0, scale=1.0)
    raw = bias + kc * (e + I / ti)
    out = clamp(raw, lo, hi)
    fs.P.der(I, e * (1.0 - step(raw - hi) * step(e * kc) - step(lo - raw) * step(-e * kc)))
    return out


# ---------------------------------------------------------------- nominal steady state
def signature(P):
    """Hash of the plant's equations and nominal declarations."""
    h = hashlib.sha1()
    h.update(repr(P.g.nodes).encode())
    h.update(repr([(q, P.rhs[q]) for q in sorted(P.rhs)]).encode())
    h.update(repr([(w["kind"], w["nom"]) for w in P.ws] + [p["nom"] for p in P.ps]).encode())
    return h.hexdigest()[:16]


def settle(P, hours=60.0, tol=1e-7, verbose=False):
    """Integrate the plant to rest from its design point and polish with Newton."""
    M = Mech([P], n=1, dtype=torch.float64)
    x, w, p = M.x0.clone(), M.wnom.clone(), M.pnom.clone()
    h = M.h[0].item() * P.time_unit / 3600.0
    S, t, res = 64, 0.0, math.inf
    while t < hours:
        xn = M.advance(x, w, p, substeps=S, refresh=True)
        move = float(((xn - x) / M.xscale).abs().max()) if bool(torch.isfinite(xn).all()) else math.inf
        if move > 0.5 and S < 4096:
            S *= 2
            continue
        x, t = xn, t + h
        if move < 0.05 and S > 1:
            S //= 2
        res = float((M.f(x, w, p) / M.xscale).abs().max())
        if verbose and round(t / h) % 60 == 0:
            print(P.name, f"{t:.1f} h, substeps {S}, residual {res:.2e}")
        if res < tol:
            break
    if not math.isfinite(res):
        raise RuntimeError(f"{P.name}: the design point does not settle")
    xs, _, ok = M.steady(w, p, x0=x, tol=1e-9)
    x = xs if bool(ok.all()) else x
    return x[0].tolist(), float((M.f(x, w, p) / M.xscale).abs().max())


def _stored():
    if not NOMINAL.exists():
        return {}
    try:
        return json.loads(NOMINAL.read_text())
    except (OSError, ValueError):
        return {}


def _store(name, got):
    tmp = NOMINAL.with_name(f".{NOMINAL.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        data = _stored()
        data[name] = got
        tmp.write_text(json.dumps(data, indent=0, sort_keys=True) + "\n")
        os.replace(tmp, NOMINAL)
    except OSError:
        pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _apply(P, got):
    for s, v in zip(P.xs, got["x"]):
        s["x0"] = float(v)
    for q, v in zip(P.ws, got.get("w", ())):
        q["nom"] = float(v)


def nominal(P):
    """Apply cached steady state matching `signature(P)` or settle and store it."""
    sig, got = signature(P), _stored().get(P.name)
    if got is None or got["sig"] != sig or len(got["x"]) != P.nx:
        x, res = settle(P)
        got = dict(sig=sig, residual=res, x=x)
        _store(P.name, got)
    _apply(P, got)
    return got


def trim(P, x, free, rows, targets):
    """Trim free inputs to put specified outputs on target."""
    M = Mech([P], n=1, dtype=torch.float64)
    wi = [[q["name"] for q in P.ws].index(v) for v in free]
    ri = [[o["name"] for o in P.ys].index(v) for v in rows]
    t = lambda v: torch.tensor([v], dtype=torch.float64)  # noqa: E731
    xs, w, ok = M.steady(
        M.wnom,
        M.pnom,
        free=wi,
        rows=ri,
        targets=t(list(targets)),
        band=t([P.ys[i]["band"] for i in ri]),
        start=(t(x), M.wnom, M.pnom),
    )
    return xs, w, M, bool(ok.all())


def probe(P, exprs, x, w=None, p=None):
    """Evaluate arbitrary expressions of `P` at states x."""
    Q = copy.copy(P)
    Q.ys = [dict(name=str(i), node=(e.i if isinstance(e, E) else P.g.const(e))) for i, e in enumerate(exprs)]
    Q._tab = {}
    M = Mech([Q], n=x.shape[0], dtype=torch.float64)
    return M.y(x.double(), M.wnom if w is None else w.double(), M.pnom if p is None else p.double())


# ---------------------------------------------------------------- distillation
def column(name, pkg, nstage, nfeed, F, z, TF, P, D, L, lk, hk, spec=(2.0, 2.0), design=True, **kw):
    """Rigorous pressure-driven tray distillation column sized and trimmed to product spec."""
    if not design:
        return _column(name, pkg, nstage, nfeed, F, z, TF, P, D, L, lk, hk, **kw)
    key = hashlib.sha1(
        repr((json.dumps(pkg.d, sort_keys=True), nstage, nfeed, F, z, TF, P, D, L, lk, hk, spec, sorted(kw.items()))).encode()
    ).hexdigest()[:16]
    got = _stored().get(name)
    if got is not None and got.get("key") == key:
        Pl = _column(name, pkg, nstage, nfeed, F, z, TF, P, got["D"], got["L"], lk, hk, **kw)
        if signature(Pl) == got["sig"]:
            _apply(Pl, got)
            return Pl
    for _ in range(8):
        Pl = _column(name, pkg, nstage, nfeed, F, z, TF, P, D, L, lk, hk, **kw)
        sig = signature(Pl)
        x, _ = settle(Pl)
        xs, w, M, ok = trim(Pl, x, ("reflux", "steam", "cooling"), ("yD", "yB", "P"), (spec[0], spec[1], P))
        y = dict(zip([o["name"] for o in Pl.ys], M.y(xs, w, M.pnom)[0].tolist()))
        if ok and abs(y["L"] / L - 1.0) < 0.05 and abs(y["D"] / D - 1.0) < 0.05:
            break
        L, D = (y["L"] if ok else max(y["L"], 1.15 * L)), y["D"]
    else:
        raise RuntimeError(f"{name}: no design puts both products on specification")
    got = dict(
        key=key,
        sig=sig,
        D=D,
        L=L,
        x=xs[0].tolist(),
        w=w[0].tolist(),
        residual=float((M.f(xs, w, M.pnom) / M.xscale).abs().max()),
    )
    _store(name, got)
    _apply(Pl, got)
    return Pl


def _column(
    name,
    pkg,
    nstage,
    nfeed,
    F,
    z,
    TF,
    P,
    D,
    L,
    lk,
    hk,
    dt=60.0,
    substeps=2,
    eff=0.7,
    imp=0.01,
    steam=None,
    Ph=1000.0,
    Tcw=303.0,
    bands=None,
    hydraulic=None,
    tight=False,
):
    st = PP.package("steam") if steam is None else steam
    nc, tu = pkg.nc, 3600.0
    fs = Flowsheet(name, dt, time_unit=tu, substeps=substeps, refresh=True)
    ilk, ihk = pkg.index(lk), pkg.index(hk)
    B = F - D
    light = [i <= ilk for i in range(nc)]
    zl = sum(v for v, q in zip(z, light) if q)
    xd = [(v / zl * (1 - imp) if q else 0.0) for v, q in zip(z, light)]
    xb = [(0.0 if q else v / (1 - zl) * (1 - imp)) for v, q in zip(z, light)]
    xd[ihk], xb[ilk] = imp, imp
    nreal = 1.0 / eff
    V = L + D
    Td = pkg.bubble_T(xd, P)
    yt = xd
    rhov = P * pkg.mwm(yt) / (pkg.z(yt) * R * (Td + 5.0))
    rhol = pkg.mwm(xd) / pkg.vl(xd, Td)
    uf = 0.07 * math.sqrt((rhol - rhov) / rhov) * (1.0 if hydraulic is None else hydraulic.get("csb", 1.0))
    area = V * pkg.mwm(yt) / rhov / 3600.0 / (0.75 * uf)
    dia = math.sqrt(area / 0.8 * 4 / math.pi)
    lw, hw, ah = 0.73 * dia, 0.05, 0.1 * area
    xi = 1.9 if hydraulic is None else hydraulic.get("xi", 1.9)
    dpd = xi * rhov * (V * pkg.mwm(yt) / rhov / 3600.0 / ah) ** 2 / 2 / 1e3
    how = lambda q: (q / (1.84 * lw)) ** (2 / 3)  # noqa: E731
    Ls, Lr = L + F, L
    xf = list(z)
    dpt = lambda x, Lq, T: nreal * (dpd + 0.6 * GRAV * (hw + how(Lq * pkg.vl(x, T) / 3600.0)) * pkg.mwm(x) / pkg.vl(x, T) / 1e3)  # noqa: E731
    dp_r, dp_s = dpt(xd, Lr, Td), dpt(xb, Ls, Td + 40.0)
    dp_line = 5.0 if hydraulic is None else hydraulic.get("line", 5.0)
    Pt = P + dp_line
    Pb = Pt + dp_r * (nstage - nfeed) + dp_s * nfeed
    Tb = pkg.bubble_T(xb, Pb)
    hF = pkg.hl(xf, TF)
    Qc = V * (pkg.hv(yt, Td + 5.0, P) - pkg.hl(xd, Td))
    Qr = Qc + D * pkg.hl(xd, Td) + B * pkg.hl(xb, Tb) - F * hF
    Vb = Qr / (pkg.hv(xb, Tb, Pb) - pkg.hl(xb, Tb))

    xl = fs.mv("reflux", 0.0, 1.0, 0.02, 0.55)
    xs = fs.mv("steam", 0.0, 1.0, 0.02, 0.6)
    xc = fs.mv("cooling", 0.0, 1.0, 0.02, 0.6)
    Fl = fs.load("F", F, 0.8 * F, 1.2 * F, measured=True)
    dz = fs.load("zF", 0.0, -0.06, 0.06)
    Tf = fs.load("TF", TF, TF - 12.0, TF + 12.0)
    Tw = fs.load("Tcw", Tcw, Tcw - 8.0, Tcw + 6.0)
    Phd = fs.load("Psteam", Ph, 0.9 * Ph, 1.08 * Ph)
    uar, uac = fs.param("ua_reb", 1.0, 0.7, 1.05), fs.param("ua_cond", 1.0, 0.7, 1.05)
    ktr = fs.param("tray_dp", 1.0, 0.9, 1.4, event=False)
    kv = fs.param("volatility", 1.0, 0.94, 1.06, event=False)
    cvl = fs.param("cv_reflux", 1.0, 0.9, 1.1)
    kfac = [kv if i == ilk else 1.0 for i in range(nc)]

    def prof(j):
        a = j / (nstage + 1.0)
        lx = [math.log(max(u, 1e-6)) * (1 - a) + math.log(max(v, 1e-6)) * a for u, v in zip(xb, xd)]
        x = [math.exp(v) for v in lx]
        s = sum(x)
        x = [v / s for v in x]
        Pj = Pb - (Pb - Pt) * (j - 0.0) / nstage if j <= nstage else P
        return x, pkg.bubble_T(x, Pj), Pj

    Md, Mb = (L + D) * 5.0 / 60.0, (B + Vb) * 4.0 / 60.0
    vd, vb = 2 * Md * pkg.vl(xd, Td), 2 * Mb * pkg.vl(xb, Tb)
    x0, T0, _ = prof(0)
    sump = fs.liquid(pkg, "sump", [Mb * v for v in x0], T0, kfac)
    trays = []
    for j in range(1, nstage + 1):
        x0, T0, _ = prof(j)
        Lq = Ls if j <= nfeed else Lr
        m = nreal * area * (hw + how(Lq * pkg.vl(x0, T0) / 3600.0)) / pkg.vl(x0, T0)
        trays.append(fs.liquid(pkg, f"t{j}", [m * v for v in x0], T0, kfac))
    drum = fs.liquid(pkg, "drum", [Md * v for v in xd], Td, kfac)
    area_s = nreal * area

    cf = 1.0 / (nreal * ktr) ** 0.5 if isinstance(ktr, float) else exp(-0.5 * log(nreal * ktr))
    d0 = 0.02 * nreal * dpd
    lows = [sump] + trays
    Vs, Lq = [], []
    for j in range(nstage):
        lo, up = lows[j], trays[j]
        Vs.append(fs.move(lo.vapour(holes(fs, lo, up, ah, xi, head=wet(up, area_s) * nreal, cf=cf, d0=d0)), lo, up).F)
    top = trays[-1]
    cline = V / math.sqrt(dp_line * P / (pkg.z(yt) * R * (Td + 5.0)) / pkg.mwm(yt))
    Vs.append(fs.move(top.vapour(cline * sqrt(top.rhov / top.mwv) * root(top.P - drum.P, 0.02 * dp_line)), top, drum).F)
    for j in range(nstage):
        t = trays[j]
        Lq.append(fs.move(t.liquid(weir(fs, t, area_s, lw, hw)), t, lows[j]).F)
    head_r = 300.0
    cv_r = L / 0.55 / math.sqrt((head_r - (Pt - P)) / (1.0 + 0.25))
    kq_r = 0.25 / (cv_r * 0.55) ** 2
    Lf = pumped(cv_r * cvl, xl, top.P - drum.P, head_r, kq_r, d0=0.01 * head_r)
    fs.move(drum.liquid(Lf), drum, top)
    Lq.append(Lf)
    lvd, lvb = drum.vol / vd, sump.vol / vb
    kl = 4.0 if tight else 2.0
    Df = (2 * D) * clamp(0.5 + kl * (lvd - 0.5), 0.0, 1.0)
    Bf = (2 * B) * clamp(0.5 + kl * (lvb - 0.5), 0.0, 1.0)
    fs.move(drum.liquid(Df), drum)
    fs.move(sump.liquid(Bf), sump)
    zl_, zh_ = zl, 1 - zl
    zf = [(v * (1 + dz / zl_) if q else v * (1 - dz / zh_)) for v, q in zip(z, light)]
    fs.move(Stream(Fl, zf, pkg.hl(zf, Tf)), None, trays[nfeed - 1])
    dTr = 25.0
    Ts0 = Tb + dTr
    Ps0 = float(st.bubble([1.0], Ts0)[0])
    Ps0 = min(Ps0, 0.8 * Ph)
    Ts0 = float(st.bubble_T([1.0], Ps0))
    ua_r = Qr / (Ts0 - Tb)
    latent = lambda T, P_s: st.hv([1.0], T, P_s) - st.hl([1.0], T)  # noqa: E731
    Fs0 = Qr / float(latent(Ts0, Ps0))
    cv_s = Fs0 / 0.6 / math.sqrt(Ph - Ps0)
    Ps = fs.state("shell.P", Ps0, lo=1.0, hi=3000.0, scale=Ps0)
    Tsh = tsat(st, Ps)
    Qreb = (ua_r * uar) * relu(Tsh - sump.T)
    fs.P.der(Ps, (R * Ts0 / 2.0) * (valve(cv_s, xs, Phd - Ps, d0=0.01 * Ph) - Qreb / latent(Tsh, Ps)))
    sump.heat(Qreb)
    dTw = 10.0
    Fw0 = Qc / (CPW * dTw)
    eps = dTw / (Td - Tcw)
    ua_c = -math.log(1 - eps) * Fw0 * CPW
    Fcw = (Fw0 / 0.6) * maximum(xc, 0.02)
    Qcond = cooler(Fcw, drum.T, Tw, ua_c * uac, Fw0)
    drum.heat(-Qcond)

    b = dict(y=0.1, P=0.01 * P, dp=0.5, T=1.0, L=0.03)
    b.update(bands or {})
    LN10 = math.log(10.0)
    heavy_top = sum([drum.x[i] for i in range(nc) if not light[i]][1:], [drum.x[i] for i in range(nc) if not light[i]][0])
    light_bot = sum([sump.x[i] for i in range(nc) if light[i]][1:], [sump.x[i] for i in range(nc) if light[i]][0])
    fs.out("yD", -log(clamp(heavy_top, 1e-9, 1.0)) / LN10, range=(1.0, 3.5), band=b["y"], track=True, target=(1.5, 2.6))
    fs.out("yB", -log(clamp(light_bot, 1e-9, 1.0)) / LN10, range=(1.0, 3.5), band=b["y"], track=True, target=(1.5, 2.6))
    # Overpressure / underpressure relief trip at 0.65x..1.30x design pressure
    fs.out("P", top.P, range=(0.8 * P, 1.2 * P), band=b["P"], track=True, target=(0.92 * P, 1.08 * P), trip=(0.65 * P, 1.30 * P))
    dpn = Pb - Pt
    # Severe tray flooding differential-pressure trip at 2.2x design dP (soft limit 1.5x)
    fs.out("dP", sump.P - top.P, range=(0.0, 2.5 * dpn), band=0.02 * dpn, hi=1.5 * dpn, trip=(-INF, 2.2 * dpn))
    fs.out("TB", sump.T, range=(Tb - 30.0, Tb + 30.0), band=b["T"], hi=Tb + 12.0)
    fs.out("LD", lvd, range=(0.0, 1.0), band=b["L"], lo=0.2, hi=0.8, trip=(0.05, 0.95))
    fs.out("LB", lvb, range=(0.0, 1.0), band=b["L"], lo=0.2, hi=0.8, trip=(0.05, 0.95))
    fs.out("F", Fl, range=(0.7 * F, 1.3 * F), band=0.01 * F, dv=True)
    fs.out("L", Lf, range=(0.0, 2.5 * L), band=0.01 * L)
    fs.out("D", Df, range=(0.0, 2 * D), band=0.01 * D)
    fs.out("B", Bf, range=(0.0, 2 * B), band=0.01 * B)
    fs.out("Qr", Qreb, range=(0.0, 2.5 * Qr), band=0.01 * Qr)
    fs.out("Qc", Qcond, range=(0.0, 2.5 * Qc), band=0.01 * Qc)
    fs.out("Vb", Vs[0], range=(0.0, 2.5 * Vb), band=0.01 * Vb)
    for j in (nstage // 4, nfeed, 3 * nstage // 4):
        fs.out(f"T{j}", trays[j - 1].T, range=(Td - 20.0, Tb + 20.0), band=b["T"])
    P_ = fs.close(settle=False)
    P_.design = dict(
        F=F, D=D, B=B, L=L, V=V, Vb=Vb, Qc=Qc, Qr=Qr, P=P, Pt=Pt, Pb=Pb, Td=Td, Tb=Tb,
        area=area, dia=dia, lw=lw, hw=hw, ah=ah, dp_tray=(dp_r + dp_s) / 2 / nreal,
        drum=vd, sump=vb, ua_reb=ua_r, ua_cond=ua_c, cv_steam=cv_s, cv_reflux=cv_r, cw=Fw0 / 0.6,
        light=light, lk=ilk, hk=ihk, nstage=nstage, nfeed=nfeed,
    )
    P_.units = dict(stages=[sump] + trays + [drum], V=Vs, L=Lq, D=Df, B=Bf, feed=(Fl, zf, pkg.hl(zf, Tf)), Qr=Qreb, Qc=Qcond)
    return P_
