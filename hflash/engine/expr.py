"""Plant equations as symbolic data (zero torch dependency).

A plant is written once as symbolic expressions (`Graph`, `E`): states x, inputs w (MVs and loads),
parameters p, the right-hand sides dx/dt = f(x, w, p) and the outputs y = g(x, w, p). From them come, by
symbolic differentiation with shared subexpressions, the Jacobian df/dx the integrator needs and the full
linearisation (df/dw, dy/dx, dy/dw) the build tools need. `compile_table` turns any set of expressions into
a table: per level, lists of operations on registers (linear combinations, products, quotients and unary
functions). The engine (`hflash.engine.solver`) runs tables; it has no plant-specific code.

Operations:
  lin    c0 + sum c_i r_i                      mul   r_a r_b                div   r_a / r_b
  exp, log, sqrt, abs, sign, relu, step (1 where r > 0), tanh, softplus
min, max, clamp, where, smooth_relu/maximum/minimum/clamp and real powers are composed from them.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any
import numpy as np

UN = ("exp", "log", "sqrt", "abs", "sign", "relu", "step", "tanh", "softplus")
CLS = ("lin", "mul", "div") + UN
INLINE = 4                       # a sum of up to this many terms is merged into the sum that uses it
TINY = 1e-30

# Cross-platform canonical float quantization for compiled-table fingerprints (#872).
# 34 significand bits (~10.2 decimal significant digits; quantization step <= 1.16e-10 relative,
# half-bin tolerance ~5.8e-11 relative): invariant to 1-ULP (~2e-16) libm/constant-folding drift
# and float64 Newton steady-state solver drift (~2e-14 in bsm1), while strictly sensitive to any
# genuine physics, parameter, or equation change (>= 1e-9).
FINGERPRINT_MANTISSA_BITS: int = 34
_FP_SCALE: int = 1 << FINGERPRINT_MANTISSA_BITS
_FP_HALF_SCALE: int = 1 << (FINGERPRINT_MANTISSA_BITS - 1)
_FP_SENTINEL_EXP: int = 1 << 30


def canonical_float_pair(value: float) -> tuple[int, int]:
    """Map an IEEE-754 float to an architecture-invariant `(mantissa_q, exp)` integer pair.

    Normalizes `-0.0 -> (0, 0)`, encodes non-finite values with fixed sentinel pairs, and rounds
    finite nonzero significands (`math.frexp`, IEEE round-half-to-even) to
    `FINGERPRINT_MANTISSA_BITS` bits so cross-platform 1-ULP..1e-14 drift hashes identically
    while genuine physics/parameter changes (>= 1e-9) diverge.
    """
    x = float(value)
    if math.isnan(x):
        return (0, -_FP_SENTINEL_EXP)
    if math.isinf(x):
        return (1 if x > 0.0 else -1, _FP_SENTINEL_EXP)
    if x == 0.0:
        return (0, 0)
    m, exp = math.frexp(x)
    q = int(round(m * _FP_SCALE))
    if abs(q) == _FP_SCALE:
        q = _FP_HALF_SCALE if q > 0 else -_FP_HALF_SCALE
        exp += 1
    return (q, int(exp))


def canonical_float_str(value: float) -> str:
    """Architecture-invariant string tag for a float via `canonical_float_pair`."""
    q, exp = canonical_float_pair(value)
    if exp == -_FP_SENTINEL_EXP:
        return "f:nan"
    if exp == _FP_SENTINEL_EXP:
        return "f:+inf" if q > 0 else "f:-inf"
    return f"f:{q}p{exp}"


def canonicalize_fingerprint_meta(obj: Any) -> Any:
    """Recursively canonicalize floating-point values in plant metadata for JSON fingerprinting."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return canonical_float_str(float(obj))
    if isinstance(obj, (list, tuple)):
        return [canonicalize_fingerprint_meta(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): canonicalize_fingerprint_meta(v) for k, v in obj.items()}
    return obj


def update_hash_canonical_array(h: Any, arr: Any) -> None:
    """Update hash object `h` with a cross-platform canonical representation of array `arr`.

    - Floating arrays: cast to `float64`, normalize `-0.0 -> +0.0`, quantize finite nonzero
      significands via `np.frexp` + `np.rint` to `FINGERPRINT_MANTISSA_BITS` bits, encode
      non-finite values with fixed sentinels, and hash little-endian `<i8` `(q, exp)` pairs.
    - Boolean arrays: hash exact `u1` (`uint8` 0/1) bytes.
    - Integer arrays: hash exact little-endian `<i8` / `<u8` bytes (invariant to platform int
      widths and host endianness).
    Includes canonical kind and shape framing so concatenation boundaries are unambiguous.
    """
    a = np.ascontiguousarray(arr)
    shape_hdr = ",".join(str(d) for d in a.shape)
    if np.issubdtype(a.dtype, np.floating):
        flat = np.ascontiguousarray(a, dtype=np.float64).ravel()
        n = flat.size
        q = np.zeros(n, dtype="<i8")
        exp = np.zeros(n, dtype="<i8")
        finite = np.isfinite(flat)
        nz = finite & (flat != 0.0)
        if nz.any():
            m, e_raw = np.frexp(flat[nz])
            qi = np.rint(m * float(_FP_SCALE)).astype(np.int64)
            ei = e_raw.astype(np.int64)
            carry = np.abs(qi) == _FP_SCALE
            if carry.any():
                qi[carry] = np.where(qi[carry] > 0, _FP_HALF_SCALE, -_FP_HALF_SCALE)
                ei[carry] += 1
            q[nz] = qi
            exp[nz] = ei
        if not finite.all():
            nan_m = np.isnan(flat)
            if nan_m.any():
                q[nan_m] = 0
                exp[nan_m] = -_FP_SENTINEL_EXP
            pinf_m = np.isposinf(flat)
            if pinf_m.any():
                q[pinf_m] = 1
                exp[pinf_m] = _FP_SENTINEL_EXP
            ninf_m = np.isneginf(flat)
            if ninf_m.any():
                q[ninf_m] = -1
                exp[ninf_m] = _FP_SENTINEL_EXP
        h.update(f"f({shape_hdr}):".encode("ascii"))
        h.update(q.tobytes())
        h.update(exp.tobytes())
    elif np.issubdtype(a.dtype, np.bool_):
        b = np.ascontiguousarray(a, dtype=np.uint8)
        h.update(f"b({shape_hdr}):".encode("ascii"))
        h.update(b.tobytes())
    elif np.issubdtype(a.dtype, np.signedinteger):
        iv = np.ascontiguousarray(a, dtype="<i8")
        h.update(f"i({shape_hdr}):".encode("ascii"))
        h.update(iv.tobytes())
    elif np.issubdtype(a.dtype, np.unsignedinteger):
        uv = np.ascontiguousarray(a, dtype="<u8")
        h.update(f"u({shape_hdr}):".encode("ascii"))
        h.update(uv.tobytes())
    else:
        h.update(f"o({a.dtype.str};{shape_hdr}):".encode("ascii"))
        h.update(a.tobytes())


def update_hash_compiled_table(h: Any, tab: "Table", *, include_idx: bool = True) -> None:
    """Update hash object `h` with a cross-platform canonical digest of compiled `Table`."""
    h.update(f"M={int(tab.M)};count:".encode("ascii"))
    update_hash_canonical_array(h, np.asarray(tab.count, dtype="<i8"))
    h.update(b"|ops:")
    for op_key in sorted(tab.ops.keys()):
        h.update(f"{int(op_key[0])}:{int(op_key[1])}:".encode("ascii"))
        for arr in tab.ops[op_key]:
            update_hash_canonical_array(h, arr)
    h.update(b"|outs:")
    for out_k in sorted(tab.outs.keys()):
        h.update(f"{out_k}:".encode("ascii"))
        update_hash_canonical_array(h, np.asarray(tab.outs[out_k], dtype="<i8"))
    if include_idx:
        idx = getattr(tab, "idx", None) or {}
        h.update(b"|idx:")
        for idx_k in sorted(idx.keys()):
            h.update(f"{idx_k}:".encode("ascii"))
            update_hash_canonical_array(h, np.asarray(idx[idx_k], dtype="<i8"))


def _fold(op, v):
    if op == "exp":
        return math.exp(min(max(v, -80.0), 80.0))
    if op == "log":
        return math.log(max(v, TINY))
    if op == "sqrt":
        return math.sqrt(max(v, 0.0))
    if op == "abs":
        return abs(v)
    if op == "sign":
        return float((v > 0) - (v < 0))
    if op == "relu":
        return max(v, 0.0)
    if op == "step":
        return float(v > 0)
    if op == "tanh":
        return math.tanh(v)
    if op == "softplus":
        if v > 40.0:
            return float(v)
        if v < -40.0:
            return math.exp(v)
        return math.log1p(math.exp(v))
    raise ValueError(f"unknown unary op {op!r}")


class Graph:
    """Expression nodes, each stored once: ('in', kind, i), ('lin', c0, ((c, node), ...)), ('mul', a, b),
    ('div', a, b), (unary, a), ('hold', a). Arguments are node numbers; a node's arguments come before it."""

    def __init__(self):
        self.nodes, self.key = [], {}

    def copy(self):
        c = Graph()
        c.nodes = list(self.nodes)
        c.key = dict(self.key)
        return c

    def _node(self, nd):
        i = self.key.get(nd)
        if i is None:
            i = len(self.nodes)
            self.nodes.append(nd)
            self.key[nd] = i
        return i

    def leaf(self, kind, i):
        return self._node(("in", kind, i))

    def const(self, v):
        return self._node(("lin", float(v) + 0.0, ()))

    def value(self, i):
        nd = self.nodes[i]
        return nd[1] if nd[0] == "lin" and not nd[2] else None

    def _terms(self, i):
        """The node as c0 + sum of terms: a short sum is taken apart, anything else is one term."""
        nd = self.nodes[i]
        if nd[0] == "lin" and len(nd[2]) <= INLINE:
            return nd[1], nd[2]
        return 0.0, ((1.0, i),)

    def lincomb(self, c0, terms):
        """c0 + sum c node over (c, node) pairs, merged and stored in canonical form."""
        acc = {}
        for c, i in terms:
            if c == 0.0:
                continue
            b0, bt = self._terms(i)
            c0 += c * b0
            for d, j in bt:
                acc[j] = acc.get(j, 0.0) + c * d
        t = tuple(sorted((float(c) + 0.0, j) for j, c in acc.items() if c != 0.0))
        if len(t) == 1 and t[0][0] == 1.0 and c0 == 0.0:
            return t[0][1]
        return self._node(("lin", float(c0) + 0.0, tuple((c, j) for c, j in t)))

    def add(self, i, j):
        return self.lincomb(0.0, ((1.0, i), (1.0, j)))

    def scale(self, i, s):
        return self.lincomb(0.0, ((s, i),))

    def _factor(self, i):
        """The node as s times a node (a scaled single term gives up its factor)."""
        nd = self.nodes[i]
        if nd[0] == "lin" and nd[1] == 0.0 and len(nd[2]) == 1:
            return nd[2][0]
        return 1.0, i

    def mul(self, i, j):
        vi, vj = self.value(i), self.value(j)
        if vi is not None:
            return self.scale(j, vi)
        if vj is not None:
            return self.scale(i, vj)
        (si, bi), (sj, bj) = self._factor(i), self._factor(j)
        return self.scale(self._node(("mul", min(bi, bj), max(bi, bj))), si * sj)

    def div(self, i, j):
        vi, vj = self.value(i), self.value(j)
        if vj is not None:
            return self.scale(i, 1.0 / vj)
        if vi == 0.0:
            return i
        (si, bi), (sj, bj) = ((vi, self.const(1.0)) if vi is not None else self._factor(i)), self._factor(j)
        return self.scale(self._node(("div", bi, bj)), si / sj)

    def un(self, op, i):
        v = self.value(i)
        if v is not None:
            return self.const(_fold(op, v))
        return self._node((op, i))

    def hold(self, i):
        """The same value as one term: a long sum used in many places is computed once."""
        return i if self.nodes[i][0] != "lin" else self._node(("hold", i))

    def args(self, i):
        nd = self.nodes[i]
        if nd[0] == "in":
            return ()
        if nd[0] == "lin":
            return tuple(j for _, j in nd[2])
        return nd[1:]

    def reach(self, roots):
        seen, stack = set(), list(roots)
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                stack.extend(self.args(i))
        return sorted(seen)

    def diff(self, roots, wrt):
        """{node: {leaf: node}} for every node the roots depend on: its derivative with respect to each of the
        leaves `wrt` it depends on (absent: zero)."""
        wrt, one, D = set(wrt), self.const(1.0), {}
        for i in self.reach(roots):
            nd = self.nodes[i]
            op = nd[0]
            if op == "in":
                D[i] = {i: one} if i in wrt else {}
            elif op == "lin":
                acc = {}
                for c, k in nd[2]:
                    for v, d in D[k].items():
                        acc.setdefault(v, []).append((c, d))
                D[i] = {v: self.lincomb(0.0, t) for v, t in sorted(acc.items())}
            elif op == "hold":
                D[i] = D[nd[1]]
            elif op in ("mul", "div"):
                a, b = nd[1], nd[2]
                out = {}
                for v in sorted(set(D[a]) | set(D[b])):
                    if op == "mul":
                        t = [(1.0, self.mul(b, D[a][v]))] if v in D[a] else []
                        if v in D[b]:
                            t.append((1.0, self.mul(a, D[b][v])))
                        out[v] = self.lincomb(0.0, t)
                    else:
                        t = [(1.0, D[a][v])] if v in D[a] else []
                        if v in D[b]:
                            t.append((-1.0, self.mul(i, D[b][v])))
                        out[v] = self.div(self.lincomb(0.0, t), b)
                D[i] = out
            elif op == "exp":
                D[i] = {v: self.mul(i, d) for v, d in D[nd[1]].items()}
            elif op == "log":
                D[i] = {v: self.div(d, nd[1]) for v, d in D[nd[1]].items()}
            elif op == "sqrt":
                D[i] = {v: self.div(d, self.scale(i, 2.0)) for v, d in D[nd[1]].items()}
            elif op == "abs":
                D[i] = {v: self.mul(self.un("sign", nd[1]), d) for v, d in D[nd[1]].items()}
            elif op == "relu":
                D[i] = {v: self.mul(self.un("step", nd[1]), d) for v, d in D[nd[1]].items()}
            elif op == "tanh":
                D[i] = {v: self.mul(self.lincomb(1.0, ((-1.0, self.mul(i, i)),)), d) for v, d in D[nd[1]].items()}
            elif op == "softplus":
                # d/dx softplus(x) = sigmoid(x) = 0.5 * (1 + tanh(0.5 * x)), overflow-free for all real x
                sig = self.lincomb(0.5, ((0.5, self.un("tanh", self.scale(nd[1], 0.5))),))
                D[i] = {v: self.mul(sig, d) for v, d in D[nd[1]].items()}
            else:  # sign, step: flat
                D[i] = {}
        return D


class E:
    """An expression: a node of a graph with the arithmetic operators."""

    __slots__ = ("g", "i")

    def __init__(self, g, i):
        self.g, self.i = g, i

    def _id(self, o):
        return o.i if isinstance(o, E) else self.g.const(o)

    def __add__(self, o):
        return E(self.g, self.g.add(self.i, self._id(o)))

    __radd__ = __add__

    def __sub__(self, o):
        return E(self.g, self.g.lincomb(0.0, ((1.0, self.i), (-1.0, self._id(o)))))

    def __rsub__(self, o):
        return E(self.g, self.g.lincomb(0.0, ((-1.0, self.i), (1.0, self._id(o)))))

    def __neg__(self):
        return E(self.g, self.g.scale(self.i, -1.0))

    def __mul__(self, o):
        return E(self.g, self.g.mul(self.i, self._id(o)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return E(self.g, self.g.div(self.i, self._id(o)))

    def __rtruediv__(self, o):
        return E(self.g, self.g.div(self._id(o), self.i))

    def __pow__(self, o):
        if isinstance(o, E):
            v = self.g.value(o.i)
            if v is None:
                return exp(o * log(self))
            o = v
        if o == 1.0:
            return self
        if o == 0.0:
            return E(self.g, self.g.const(1.0))
        if o == 0.5:
            return sqrt(self)
        if o == -1.0:
            return 1.0 / self
        if float(o).is_integer() and 2 <= o <= 4:
            r = self
            for _ in range(int(o) - 1):
                r = r * self
            return r
        return exp(o * log(self))

    @property
    def held(self):
        return E(self.g, self.g.hold(self.i))


def _un(op):
    def f(a):
        return E(a.g, a.g.un(op, a.i))

    return f


exp, abs_, sign, relu, step, tanh = (_un(q) for q in ("exp", "abs", "sign", "relu", "step", "tanh"))


def softplus(a, beta=1.0):
    """Smooth C-infinity approximation to relu(a): log(1 + exp(beta * a)) / beta."""
    if not isinstance(a, E):
        b = float(beta)
        v = b * float(a)
        return _fold("softplus", v) / b
    if beta == 1.0:
        return E(a.g, a.g.un("softplus", a.i))
    b = float(beta)
    return E(a.g, a.g.un("softplus", (b * a).i)) * (1.0 / b)


def smooth_relu(a, beta=20.0):
    """Smooth alternative to relu(a) using softplus with sharpness `beta`."""
    return softplus(a, beta=beta)


def log(a, eps=TINY):
    """log(max(a, eps))."""
    return E(a.g, a.g.un("log", (eps + relu(a - eps)).i))


def sqrt(a, eps=1e-12):
    """sqrt(max(a, eps)): the slope stays finite at zero."""
    return E(a.g, a.g.un("sqrt", (eps + relu(a - eps)).i))


def maximum(a, b):
    a, b = (a, b) if isinstance(a, E) else (b, a)
    return a + relu(b - a)


def minimum(a, b):
    a, b = (a, b) if isinstance(a, E) else (b, a)
    return a - relu(a - b)


def clamp(a, lo=None, hi=None):
    if lo is not None:
        a = maximum(a, lo)
    if hi is not None:
        a = minimum(a, hi)
    return a


def smooth_maximum(a, b, beta=20.0):
    """Smooth alternative to maximum(a, b)."""
    a, b = (a, b) if isinstance(a, E) else (b, a)
    return a + smooth_relu(b - a, beta=beta)


def smooth_minimum(a, b, beta=20.0):
    """Smooth alternative to minimum(a, b)."""
    a, b = (a, b) if isinstance(a, E) else (b, a)
    return a - smooth_relu(a - b, beta=beta)


def smooth_clamp(a, lo=None, hi=None, beta=20.0):
    """Smooth alternative to clamp(a, lo, hi)."""
    if lo is not None:
        a = smooth_maximum(a, lo, beta=beta)
    if hi is not None:
        a = smooth_minimum(a, hi, beta=beta)
    return a


def where(c, a, b):
    """a where c > 0, else b."""
    return b + step(c) * (a - b)


# ---------------------------------------------------------------- compilation
class Table:
    """A compiled set of expressions. Registers: 1, 0, the states, the inputs, the parameters, then the
    nodes level by level and class by class. `count` (levels, classes) is the table's shape; operands are
    kept as symbolic addresses (space, index) so that tables of different shapes can share one layout:
    space -1 a fixed register (0: one, 1: zero), -2 x, -3 w, -4 p, else level*len(CLS)+class."""

    def __init__(self, count, ops, outs, M):
        self.count, self.ops, self.outs, self.M = count, ops, outs, M
        self._digest = None

    @property
    def nodes(self):
        return int(self.count.sum())

    def content_digest(self) -> bytes:
        """Cached SHA-1 digest of structural table contents (M, count, ops, outs, idx)."""
        d = getattr(self, "_digest", None)
        if d is not None:
            return d
        h = hashlib.sha1()
        h.update(f"M={int(self.M)};".encode("ascii"))
        cnt = np.ascontiguousarray(self.count, dtype=np.int64)
        h.update(f"count:{cnt.shape};".encode("ascii"))
        h.update(cnt.tobytes())
        h.update(b"|ops:")
        for key in sorted(self.ops.keys()):
            h.update(f"{key[0]},{key[1]}:".encode("ascii"))
            for arr in self.ops[key]:
                a = np.ascontiguousarray(arr)
                h.update(f"{a.dtype.str}:{a.shape}:".encode("ascii"))
                h.update(a.tobytes())
        h.update(b"|outs:")
        for q in sorted(self.outs.keys()):
            a = np.ascontiguousarray(self.outs[q], dtype=np.int64)
            h.update(f"{q}:{a.shape}:".encode("ascii"))
            h.update(a.tobytes())
        idx = getattr(self, "idx", None)
        if idx:
            h.update(b"|idx:")
            for q in sorted(idx.keys()):
                a = np.ascontiguousarray(idx[q], dtype=np.int64)
                h.update(f"{q}:{a.shape}:".encode("ascii"))
                h.update(a.tobytes())
        d = h.digest()
        self._digest = d
        return d


def compile_table(g, outs, M=4):
    """outs: {name: [node, ...]}. Returns a Table whose outputs are the registers of those nodes."""
    sub = {}

    def res(i):
        """The node to compute for i: holds resolved, sums of more than M terms split into sums of sums."""
        j = sub.get(i)
        if j is not None:
            return j
        nd = g.nodes[i]
        if nd[0] == "hold":
            j = res(nd[1])
        elif nd[0] == "lin" and len(nd[2]) > M:
            t = [(c, res(k)) for c, k in nd[2]]
            while len(t) > M:
                t = [
                    (1.0, g._node(("lin", 0.0, tuple(t[a : a + M])))) if len(t[a : a + M]) > 1 else t[a]
                    for a in range(0, len(t), M)
                ]
            j = g._node(("lin", nd[1], tuple(t)))
        elif nd[0] == "lin":
            j = g._node(("lin", nd[1], tuple((c, res(k)) for c, k in nd[2])))
        elif nd[0] == "in":
            j = i
        else:
            j = g._node((nd[0],) + tuple(res(k) for k in nd[1:]))
        sub[i] = j
        return j

    roots = {q: [res(i) for i in v] for q, v in outs.items()}
    order = g.reach([i for v in roots.values() for i in v])
    level = {}
    for i in order:
        nd = g.nodes[i]
        level[i] = 0 if nd[0] == "in" else 1 + max((level[j] for j in g.args(i)), default=0)
    L = max(level.values(), default=0)
    slots = [[[] for _ in CLS] for _ in range(L + 1)]
    place = {}
    for i in order:
        nd = g.nodes[i]
        if nd[0] == "in":
            place[i] = (-2 - "xwp".index(nd[1]), nd[2])
        elif g.value(i) in (0.0, 1.0):  # the two fixed registers
            place[i] = (-1, int(g.value(i) == 0.0))
        else:
            c = CLS.index(nd[0])
            place[i] = (level[i] * len(CLS) + c, len(slots[level[i]][c]))
            slots[level[i]][c].append(i)
    addr = place.__getitem__
    ops = {}
    for l in range(1, L + 1):
        for c, name in enumerate(CLS):
            ids = slots[l][c]
            if not ids:
                continue
            if name == "lin":
                ref = np.full((len(ids), M, 2), (-1, 1), dtype=np.int64)
                coef = np.zeros((len(ids), M))
                c0 = np.zeros(len(ids))
                for a, i in enumerate(ids):
                    c0[a] = g.nodes[i][1]
                    for b, (cf, j) in enumerate(g.nodes[i][2]):
                        ref[a, b], coef[a, b] = addr(j), cf
                ops[(l, c)] = (ref, coef, c0)
            else:
                ops[(l, c)] = (np.array([[addr(j) for j in g.nodes[i][1:]] for i in ids], dtype=np.int64),)
    count = np.array([[len(s) for s in lv] for lv in slots], dtype=np.int64)
    return Table(count, ops, {q: np.array([addr(i) for i in v], dtype=np.int64).reshape(-1, 2) for q, v in roots.items()}, M)
