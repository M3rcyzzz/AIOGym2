"""Pure-function GPU-batched forward physics stepping kernel for hflash.

Key properties:
  - Always executes under `torch.no_grad()` and enforces FP32 (or FP64) precision with
    `torch.amp.autocast(..., enabled=False)` so mixed-precision contexts never degrade physics.
  - Supports arbitrary `(ncv, nmv)` dimensions and `DMAX` delay buffers with fractional
    dead-time linear interpolation for variable-delay throughput coupling.
  - Zero-singularity regularized valve flow curve `valve_flow(u, gam, mvm, eps_u=0.025)` +
    low-opening seat stiction amplification `c_seat`.
  - Four smooth output nonlinearity families (`curve_kind` in {0: monotone, 1: asymmetric_exp,
    2: gain_reversal, 3: ph_sigmoid}), defaulting to classic monotone Wiener at zero overhead.
  - Multi-harmonic periodic + smooth periodic pulse disturbance channels.
  - Integrable zone CVs (`zon > 0` and `integ > 0`, compatible with `STOCK` conservation chains).
  - Pure `torch.where` declarative concurrent `FaultSpec` execution across all 6 fault kinds.
"""
from __future__ import annotations

import math
from typing import Literal, Optional

import torch

from hflash.core.limits import command_bounds
from hflash.core.types import (
    BIG,
    FAULT_BAD,
    FAULT_DRIFT,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    FAULT_SLEW_DEGRADE,
    FAULT_STICK,
    L_FAIL,
    FaultSpec,
    ProcessBatch,
    SimState,
    StepOut,
)

HUBER: float = 3.0
LEV_STOP: tuple[float, float] = (-0.5, 1.5)
EPS_U: float = 0.025        # regularized valve-seat offset: finite positive slope at u = 0
PIN: float = 0.02           # MV out-of-service threshold (same convention as in_service)

CURVE_MONOTONE: int = 0
CURVE_ASYMMETRIC_EXP: int = 1
CURVE_GAIN_REVERSAL: int = 2
CURVE_PH_SIGMOID: int = 3


_SCALAR_CACHE: dict[tuple[float, torch.device, torch.dtype], torch.Tensor] = {}
_SCALAR_CACHE_MAX: int = 64


def _scalar_const(val: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return torch.tensor(val, device=device, dtype=dtype)
    key = (float(val), device, dtype)
    cached = _SCALAR_CACHE.get(key)
    if cached is None:
        if len(_SCALAR_CACHE) >= _SCALAR_CACHE_MAX:
            _SCALAR_CACHE.clear()
        cached = torch.tensor(val, device=device, dtype=dtype)
        _SCALAR_CACHE[key] = cached
    return cached


def huber(x: torch.Tensor, d: float | torch.Tensor = HUBER) -> torch.Tensor:
    """Quadratic up to `d`, linear beyond `d` (exact quadratic cost inside `d`)."""
    ax = x.abs()
    return torch.where(ax <= d, x * x, 2.0 * d * ax - d * d)


# ---------------------------------------------------------------- valve flow curve
def valve_flow(u: torch.Tensor, gam: torch.Tensor, mvm: torch.Tensor, eps_u: float = EPS_U) -> torch.Tensor:
    """Zero-singularity regularized valve flow curve on [0, 1]: q(0) = 0, q(1) = 1, finite q'(0) > 0."""
    u_pos = u.clamp_min(0.0)
    e0 = eps_u**gam
    e1 = (1.0 + eps_u) ** gam
    q = ((u_pos + eps_u) ** gam - e0) / (e1 - e0).clamp_min(1e-12)
    return q * mvm


def valve_flow_deriv(u: torch.Tensor, gam: torch.Tensor, eps_u: float = EPS_U) -> torch.Tensor:
    """Exact derivative dq/du of `valve_flow`."""
    u_pos = u.clamp_min(0.0)
    e0 = eps_u**gam
    e1 = (1.0 + eps_u) ** gam
    return gam * ((u_pos + eps_u) ** (gam - 1.0)) / (e1 - e0).clamp_min(1e-12)


def valve_flow_inv(q: torch.Tensor, gam: torch.Tensor, eps_u: float = EPS_U) -> torch.Tensor:
    """Exact closed-form inverse u(q) of `valve_flow`."""
    g_safe = gam.clamp_min(1e-12)
    e0 = eps_u**g_safe
    e1 = (1.0 + eps_u) ** g_safe
    inner = (q * (e1 - e0) + e0).clamp_min(1e-18)
    return inner ** (1.0 / g_safe) - eps_u


def valve_authority(q: torch.Tensor, q0: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """C^1 monotone bijective installed-valve-authority curve on [0, 1] anchored at q0 with slope `gain` at q0.

    Maps 0 -> 0, q0 -> q0, 1 -> 1 strictly monotonically with zero premature saturation clamping.
    Exact identity when gain == 1.
    """
    g = gain.clamp(0.15, 6.0)
    q_c = q.clamp(0.0, 1.0)
    q0_c = q0.clamp(1e-4, 1.0 - 1e-4)
    hi = q_c >= q0_c
    sp = ((q_c - q0_c) / (1.0 - q0_c)).clamp(0.0, 1.0)
    sm = ((q0_c - q_c) / q0_c).clamp(0.0, 1.0)
    fp = q0_c + (1.0 - q0_c) * (g * sp) / (1.0 + (g - 1.0) * sp).clamp_min(1e-9)
    fm = q0_c - q0_c * (g * sm) / (1.0 + (g - 1.0) * sm).clamp_min(1e-9)
    return torch.where(hi, fp, fm).clamp(0.0, 1.0)


def valve_authority_deriv(q: torch.Tensor, q0: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Exact C^1 analytical derivative d(valve_authority)/dq > 0 everywhere on [0, 1]."""
    g = gain.clamp(0.15, 6.0)
    q_c = q.clamp(0.0, 1.0)
    q0_c = q0.clamp(1e-4, 1.0 - 1e-4)
    hi = q_c >= q0_c
    sp = ((q_c - q0_c) / (1.0 - q0_c)).clamp(0.0, 1.0)
    sm = ((q0_c - q_c) / q0_c).clamp(0.0, 1.0)
    s = torch.where(hi, sp, sm)
    denom = (1.0 + (g - 1.0) * s).clamp_min(1e-6)
    return g / (denom * denom)


# ---------------------------------------------------------------- 4-family smooth output curves
def apply_output_curve(
    v: torch.Tensor,
    wa: torch.Tensor,
    curve_kind: Optional[torch.Tensor] = None,
    wb: Optional[torch.Tensor] = None,
    wc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply smooth per-row output nonlinearity `curve_kind` in {0, 1, 2, 3}.

    When `curve_kind` is None, runs the classic monotone quadratic Wiener map at zero overhead.
    """
    w = v - 0.5
    h0 = 0.5 + w + wa * w * w.abs()
    if curve_kind is None:
        return h0

    # Family 1: asymmetric exponential (high-purity distillation) with C1 tangent extension outside [-0.5, 1.5]
    vc = v.clamp(-0.5, 1.5)
    small_a = wa.abs() < 1e-4
    a_safe = torch.where(small_a, torch.ones_like(wa), wa).clamp(-10.0, 10.0)
    ea = torch.exp(a_safe)
    eav = torch.exp((a_safe * vc).clamp(-15.0, 15.0))
    denom1 = ea - 1.0
    h1_exact = (eav - 1.0) / denom1
    hp1_exact = a_safe * eav / denom1
    h1_taylor = vc + 0.5 * wa * vc * (vc - 1.0)
    hp1_taylor = 1.0 + wa * (vc - 0.5)
    h1_c = torch.where(small_a, h1_taylor, h1_exact)
    hp1_c = torch.where(small_a, hp1_taylor, hp1_exact)
    h1 = h1_c + hp1_c * (v - vc)

    # Family 2: non-monotonic local gain reversal (bounded fold at v* = wb, value y* = wc)
    vb = wb if wb is not None else torch.full_like(v, 0.5)
    vc_p = wc if wc is not None else torch.full_like(v, 0.5)
    delta = v - vb
    d2 = delta * delta
    h2 = vc_p + wa * d2 / (1.0 + 0.5 * d2)

    # Family 3: steep pH titration S-curve with buffer floor eta = wc
    k_ph = wa.clamp(-25.0, 25.0)
    v0_ph = wb if wb is not None else torch.full_like(v, 0.5)
    eta_ph = (wc if wc is not None else torch.full_like(v, 0.12)).clamp(1e-3, 0.99)
    sv = eta_ph * v + (1.0 - eta_ph) * torch.sigmoid(k_ph * (v - v0_ph))
    s0 = (1.0 - eta_ph) * torch.sigmoid(-k_ph * v0_ph)
    s1 = eta_ph + (1.0 - eta_ph) * torch.sigmoid(k_ph * (1.0 - v0_ph))
    h3 = (sv - s0) / (s1 - s0).clamp_min(1e-6)

    out = torch.where(curve_kind == CURVE_ASYMMETRIC_EXP, h1, h0)
    out = torch.where(curve_kind == CURVE_GAIN_REVERSAL, h2, out)
    out = torch.where(curve_kind == CURVE_PH_SIGMOID, h3, out)
    return out


def output_curve_deriv(
    v: torch.Tensor,
    wa: torch.Tensor,
    curve_kind: Optional[torch.Tensor] = None,
    wb: Optional[torch.Tensor] = None,
    wc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact analytical derivative dh/dv of `apply_output_curve`."""
    hp0 = 1.0 + 2.0 * wa * (v - 0.5).abs()
    if curve_kind is None:
        return hp0

    vc = v.clamp(-0.5, 1.5)
    small_a = wa.abs() < 1e-4
    a_safe = torch.where(small_a, torch.ones_like(wa), wa).clamp(-10.0, 10.0)
    hp1 = torch.where(small_a, 1.0 + wa * (vc - 0.5), a_safe * torch.exp((a_safe * vc).clamp(-15.0, 15.0)) / (torch.exp(a_safe) - 1.0))

    vb = wb if wb is not None else torch.full_like(v, 0.5)
    delta = v - vb
    denom2 = 1.0 + 0.5 * delta * delta
    hp2 = 2.0 * wa * delta / (denom2 * denom2)

    k_ph = wa.clamp(-25.0, 25.0)
    v0_ph = wb if wb is not None else torch.full_like(v, 0.5)
    eta_ph = (wc if wc is not None else torch.full_like(v, 0.12)).clamp(1e-3, 0.99)
    sig = torch.sigmoid(k_ph * (v - v0_ph))
    s0 = (1.0 - eta_ph) * torch.sigmoid(-k_ph * v0_ph)
    s1 = eta_ph + (1.0 - eta_ph) * torch.sigmoid(k_ph * (1.0 - v0_ph))
    hp3 = (eta_ph + (1.0 - eta_ph) * k_ph * sig * (1.0 - sig)) / (s1 - s0).clamp_min(1e-6)

    out = torch.where(curve_kind == CURVE_ASYMMETRIC_EXP, hp1, hp0)
    out = torch.where(curve_kind == CURVE_GAIN_REVERSAL, hp2, out)
    out = torch.where(curve_kind == CURVE_PH_SIGMOID, hp3, out)
    return out


def output_curve_inv(
    y: torch.Tensor,
    wa: torch.Tensor,
    curve_kind: Optional[torch.Tensor] = None,
    wb: Optional[torch.Tensor] = None,
    wc: Optional[torch.Tensor] = None,
    branch: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form / safeguarded-Newton inverse v = h^{-1}(y) returning (v, valid_mask)."""
    z0 = y - 0.5
    disc0 = 1.0 + 4.0 * wa * z0.abs()
    v0_out = 0.5 + torch.sign(z0) * 2.0 * z0.abs() / (1.0 + torch.sqrt(disc0.clamp_min(0.0)))
    ok0 = disc0 > 0.0
    if curve_kind is None:
        return v0_out, ok0

    # Family 1: exact log inverse
    small_a = wa.abs() < 1e-4
    a_safe = torch.where(small_a, torch.ones_like(wa), wa).clamp(-10.0, 10.0)
    arg1 = 1.0 + y * (torch.exp(a_safe) - 1.0)
    ok1 = small_a | (arg1 > 1e-12)
    v1_exact = torch.log(arg1.clamp_min(1e-12)) / a_safe
    v1_out = torch.where(small_a, y - 0.5 * wa * y * (y - 1.0), v1_exact)

    # Family 2: closed-form branch inverse v = v* + branch * sqrt(z / (1 - 0.5 * z))
    vb = wb if wb is not None else torch.full_like(y, 0.5)
    vc_p = wc if wc is not None else torch.full_like(y, 0.5)
    br = branch if branch is not None else torch.ones_like(y)
    a2_safe = torch.where(wa.abs() < 1e-9, torch.ones_like(wa), wa)
    z2 = (y - vc_p) / a2_safe
    ok2 = (wa.abs() >= 1e-9) & (z2 >= 0.0) & (z2 < 1.999)
    rad = (z2.clamp_min(0.0) / (1.0 - 0.5 * z2.clamp(0.0, 1.999)).clamp_min(1e-9)).clamp_min(0.0)
    v2_out = vb + br * torch.sqrt(rad)

    # Family 3: 14-step branchless safeguarded Newton started at inflection point v0_ph
    # (global max slope guarantees monotonic quadratic convergence to < 1e-15 in float64)
    k_ph = wa.clamp(-25.0, 25.0)
    v0_ph = wb if wb is not None else torch.full_like(y, 0.5)
    eta_ph = (wc if wc is not None else torch.full_like(y, 0.12)).clamp(1e-3, 0.99)
    s0 = (1.0 - eta_ph) * torch.sigmoid(-k_ph * v0_ph)
    s1 = eta_ph + (1.0 - eta_ph) * torch.sigmoid(k_ph * (1.0 - v0_ph))
    span3 = (s1 - s0).clamp_min(1e-6)
    lo3 = torch.minimum(torch.full_like(y, -2.0), y - 2.0)
    hi3 = torch.maximum(torch.full_like(y, 3.0), y + 2.0)
    v3 = v0_ph.clone()
    for _ in range(14):
        sig = torch.sigmoid(k_ph * (v3 - v0_ph))
        fv = (eta_ph * v3 + (1.0 - eta_ph) * sig - s0) / span3 - y
        dfv = (eta_ph + (1.0 - eta_ph) * k_ph * sig * (1.0 - sig)) / span3
        lo3 = torch.where(fv < 0.0, v3, lo3)
        hi3 = torch.where(fv >= 0.0, v3, hi3)
        cand = v3 - fv / dfv.clamp_min(1e-9)
        inside = (cand >= lo3) & (cand <= hi3)
        nxt = torch.where(inside, cand, 0.5 * (lo3 + hi3))
        v3 = torch.where(fv == 0.0, v3, nxt)
    ok3 = torch.isfinite(v3)

    v_out = torch.where(curve_kind == CURVE_ASYMMETRIC_EXP, v1_out, v0_out)
    v_out = torch.where(curve_kind == CURVE_GAIN_REVERSAL, v2_out, v_out)
    v_out = torch.where(curve_kind == CURVE_PH_SIGMOID, v3, v_out)
    ok_out = torch.where(curve_kind == CURVE_ASYMMETRIC_EXP, ok1, ok0)
    ok_out = torch.where(curve_kind == CURVE_GAIN_REVERSAL, ok2, ok_out)
    ok_out = torch.where(curve_kind == CURVE_PH_SIGMOID, ok3, ok_out)
    return v_out, ok_out


def compute_y_true(
    v: torch.Tensor,
    P: dict[str, torch.Tensor],
    d: torch.Tensor,
    c: dict[str, torch.Tensor],
    *,
    nd: Optional[int] = None,
    use_non_monotone: Optional[bool] = None,
    buf: Optional[torch.Tensor] = None,
    nmv: Optional[int] = None,
) -> torch.Tensor:
    """Map internal CV states `v` and disturbances `d` to true CV values `y_true`.

    When opt-in `c["dv_sens_delay"]` is present and `buf` is supplied, measured DV rows
    (`c["dvr"] > 0`) read causally delayed upstream disturbance samples from `buf` so
    `ProcessBatch` natively expresses upstream DV sensor clock/comm lag without altering
    any default/frozen pack (`dv_sens_delay` absent => bit-exact existing path).
    """
    nd_eff = (d.shape[1] // 2) if nd is None else int(nd)
    ck = None if use_non_monotone is False else c.get("curve_kind")
    y = apply_output_curve(
        v,
        P["wa"],
        curve_kind=ck,
        wb=P.get("wb", c.get("wb")),
        wc=P.get("wc", c.get("wc")),
    )
    if nd_eff > 0 and d.shape[1] >= nd_eff and "dvsel" in c:
        if buf is not None and "dv_sens_delay" in c:
            d_lag = c["dv_sens_delay"].to(device=buf.device, dtype=torch.long).clamp(0, buf.shape[1] - 1)
            nmv_eff = (buf.shape[2] - d.shape[1]) if nmv is None else int(nmv)
            d_col = (nmv_eff + c["dvsel"].clamp(0, nd_eff - 1)).clamp(0, buf.shape[2] - 1)
            b_idx = torch.arange(buf.shape[0], device=buf.device)[:, None].expand_as(d_lag)
            dv_vals = buf[b_idx, d_lag, d_col].to(dtype=y.dtype, device=y.device)
        else:
            dv_vals = torch.gather(d[:, :nd_eff], 1, c["dvsel"].clamp(0, nd_eff - 1))
        y = torch.where(c["dvr"] > 0, dv_vals, y)
    return y * c["rowm"]


def _stable_pow_cpu(base: torch.Tensor, exp: torch.Tensor, *, align: int = 64) -> torch.Tensor:
    """Batch-size-invariant elementwise `base ** exp` on CPU (#795).

    PyTorch CPU `pow` dispatches full SIMD chunks to vectorized libm/SLEEF and any trailing
    remainder elements to scalar `std::pow`, which can differ by 1 ULP across batch sizes
    or row indices (e.g. row 0 vs row 16 of a 21-row batch). Padding the flattened CPU input
    with `1.0 ** 1.0 = 1.0` to a multiple of `align` (64, dividing NEON/SSE/AVX2/AVX-512
    vector unroll widths for both FP32 and FP64) routes every row through the exact same
    vectorized kernel with zero overhead on GPU devices and bit-exact parity on aligned batches.
    """
    if base.device.type != "cpu" and exp.device.type != "cpu":
        return base ** exp
    b_t, e_t = torch.broadcast_tensors(base, exp)
    flat_b = b_t.reshape(-1)
    flat_e = e_t.reshape(-1)
    n = flat_b.numel()
    rem = n % align
    if rem == 0:
        return base ** exp
    pad = align - rem
    out = (
        torch.nn.functional.pad(flat_b, (0, pad), value=1.0)
        ** torch.nn.functional.pad(flat_e, (0, pad), value=1.0)
    )[:n]
    return out.reshape(b_t.shape)


def compute_phi(
    xv: torch.Tensor,
    d: torch.Tensor,
    c: dict[str, torch.Tensor],
    *,
    nd: Optional[int] = None,
) -> torch.Tensor:
    """Throughput-dependent time scale factor `phi` clamped to [0.33, 3.0]."""
    nd_eff = (d.shape[1] // 2) if nd is None else int(nd)
    src = torch.cat((xv, (d[:, :nd_eff] + 1.0) * 0.5), dim=1) if (nd_eff > 0 and d.shape[1] >= nd_eff) else xv
    load = torch.gather(src, 1, c["jload"][:, None].clamp(0, max(src.shape[1] - 1, 0)))[:, 0].clamp(0.0, 1.0)
    w = _stable_pow_cpu((load + 0.25) / (c["uref"] + 0.25), c["kap"])
    return torch.where(c["warp"] > 0, w, 1.0).clamp(0.33, 3.0)


def _in_service(ulo: torch.Tensor, uhi: torch.Tensor) -> torch.Tensor:
    return (uhi - ulo) > (2.5 * PIN)


def plug_flow_lag(dead: torch.Tensor, phi_hist: torch.Tensor, dmax: int) -> torch.Tensor:
    """Monotone plug-flow transport lag `m_eff in [0, dmax]` solving `int_{k-m_eff}^k phi(s) ds = dead`.

    Guarantees non-retreating departure times `k - m_eff(k)` whenever `phi > 0` and nominal
    dead time `dead` is constant, and reduces identically to `dead / phi0` under constant flow.
    """
    B = phi_hist.shape[0]
    dt, dev = phi_hist.dtype, phi_hist.device
    cum = torch.zeros((B, dmax + 1), dtype=dt, device=dev)
    cum[:, 1:] = phi_hist[:, :-1].clamp_min(1e-6).cumsum(dim=1)
    orig_shape = dead.shape
    q = dead.to(dtype=dt, device=dev).reshape(B, -1).clamp_min(0.0)
    hi_idx = torch.searchsorted(cum, q, right=True).clamp(1, dmax)
    lo_idx = hi_idx - 1
    c_lo = torch.gather(cum, 1, lo_idx)
    c_hi = torch.gather(cum, 1, hi_idx)
    frac = ((q - c_lo) / (c_hi - c_lo).clamp_min(1e-12)).clamp(0.0, 1.0)
    lag = (lo_idx.to(dt) + frac).clamp(0.0, float(dmax))
    lag = torch.where(q <= 0.0, 0.0, lag)
    lag = torch.where(q >= cum[:, -1:], float(dmax), lag)
    return lag.reshape(orig_shape)


def _reference(
    st: SimState,
    P: dict[str, torch.Tensor],
    phi: torch.Tensor,
    c: dict[str, torch.Tensor],
    t: dict[str, torch.Tensor],
    dmax: int,
    *,
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    phi_hist: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    nmv = c["mvm"].shape[1]
    K = P["K"][:, :, :nmv].abs()
    can = ((c["mvm"] > 0) & _in_service(t["ulo"], t["uhi"]))[:, None, :] & (K > 0) & (K >= 0.05 * K.amax(-1, keepdim=True))
    dead_mv = P["dead"][:, :, :nmv]
    din_shift = P.get("din_shift")
    if din_shift is not None:
        dead_mv = dead_mv + din_shift.reshape(phi.shape[0], 1, 1).round()
    if delay_mode == "plug_flow" and phi_hist is not None:
        d = plug_flow_lag(dead_mv, phi_hist, dmax).round().clamp(0, dmax)
    else:
        d = (dead_mv / phi[:, None, None]).round().clamp(0, dmax)
    d = torch.where(can, d, float(dmax)).amin(-1)
    d = torch.where(c["prc"] > 0, d, 0.0).long()[:, None, :]
    return tuple(torch.gather(getattr(st, q), 1, d)[:, 0] for q in ("thist", "alo", "ahi", "lo", "hi", "rhist"))


def _eval_periodic_disturbance(c: dict[str, torch.Tensor], k: int, base: torch.Tensor) -> Optional[torch.Tensor]:
    """Evaluate single-sinusoid, multi-harmonic periodic, and smooth periodic pulse disturbances."""
    has_sin = "sin_amp" in c
    has_per = "per_amp" in c
    has_pulse = "pulse_amp" in c
    if not (has_sin or has_per or has_pulse):
        return None
    out: Optional[torch.Tensor] = None
    t_next = float(k + 1)
    if has_sin:
        out = c["sin_amp"] * torch.sin(c["sin_w"] * t_next + c["sin_ph"])
    if has_per:
        per_w = c["per_w"] if "per_w" in c else c["per_freq"]
        per_ph = c["per_ph"] if "per_ph" in c else c["per_phase"]
        term = c["per_amp"] * torch.sin(per_w * t_next + per_ph)
        term_red = term.sum(dim=-1) if term.ndim == 3 else term
        out = term_red if out is None else (out + term_red)
    if has_pulse:
        duty = c["pulse_duty"]
        sharp = c["pulse_sharp"]
        arg = torch.cos(c["pulse_w"] * t_next + c["pulse_ph"]) - torch.cos(math.pi * duty)
        p_term = c["pulse_amp"] * 0.5 * (1.0 + torch.tanh(sharp * arg))
        out = p_term if out is None else (out + p_term)
    return out


@torch.no_grad()
def _prep_mech_group_inputs(
    g,
    batch: ProcessBatch,
    mx: torch.Tensor,
    buf: torch.Tensor,
    seg: torch.Tensor,
    k: int,
    din_shift: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    i, ar, m = g.idx, g.ar, g.m
    if din_shift is not None:
        is_mv = g.chan < batch.nmv
        din_eff = torch.where(is_mv, g.din + din_shift[i].round().long(), g.din).clamp(0, batch.dmax)
    else:
        din_eff = g.din.clamp_max(batch.dmax)
    nu = batch.nu
    chan_c = g.chan.clamp_max(max(nu - 1, 0))
    valid_ch = (g.chan < nu).to(buf.dtype)
    win = g.wbase + (g.wscale * valid_ch) * buf[i[:, None], din_eff, chan_c]
    sg = seg[i]
    if batch.nseg > 1:
        w_ramp = ((k + 1 - batch.seg_k[i, sg]).to(buf.dtype) / batch.ramp[i, sg].clamp_min(1.0)).clamp(0.0, 1.0)[:, None]
        p0, p1 = g.P[ar, (sg - 1).clamp_min(0)], g.P[ar, sg]
        pb = p0 + w_ramp * (p1 - p0)
    else:
        pb = g.P[ar, 0]
    return mx[i, : m.nx], win, pb


@torch.no_grad()
def _step_one_mech_group(
    g,
    batch: ProcessBatch,
    mx: torch.Tensor,
    buf: torch.Tensor,
    seg: torch.Tensor,
    k: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    din_shift: Optional[torch.Tensor],
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
):
    m = g.m
    x0, win, pb = _prep_mech_group_inputs(g, batch, mx, buf, seg, k, din_shift)
    if trip_check == "intra_step" and m.trips:
        x, yb, t_audit = m.advance(
            x0,
            win,
            pb,
            guard_mode=guard_mode,
            return_y=True,
            trip_check="intra_step",
            return_trip_info=True,
        )
        tr = t_audit.hit
        unres = ~t_audit.resolved
    else:
        x, yb = m.advance(
            x0,
            win,
            pb,
            guard_mode=guard_mode,
            return_y=True,
        )
        tr = m.tripped(yb) if m.trips else None
        unres = None
    vb = (yb - g.rlo) / g.rspan.clamp_min(1e-12)
    return g, x, vb, tr, unres


@torch.no_grad()
def _advance_mech_groups(
    batch: ProcessBatch,
    st: SimState,
    buf: torch.Tensor,
    seg: torch.Tensor,
    k: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    din_shift: Optional[torch.Tensor] = None,
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    ncv = batch.ncv
    n, mx = batch.n, st.mx
    vm = torch.zeros(n, ncv + 1, dtype=buf.dtype, device=buf.device)
    trip = torch.zeros(n, dtype=torch.bool, device=buf.device)
    trip_unres = torch.zeros(n, dtype=torch.bool, device=buf.device) if trip_check == "intra_step" else None
    groups = batch.mech_groups

    if guard_mode == "adaptive_fast" and trip_check != "intra_step" and len(groups) > 1:
        # Pipeline ALL groups' branchless coarse passes back-to-back first, then perform at most
        # ONE combined host check across all non-branchless groups (0 syncs on small/medium CUDA groups!).
        staged = []
        pending_any: list[torch.Tensor] = []
        pending_pos: list[int] = []
        for idx_g, g in enumerate(groups):
            m = g.m
            x0, win, pb = _prep_mech_group_inputs(g, batch, mx, buf, seg, k, din_shift)
            x1, y1, need, S_eff, alg_st = m._advance_adaptive_fast_coarse(x0, win, pb)
            if m._use_cuda_branchless_adaptive_fast(x0, S_eff):
                xr, _, yr = m._run(x0, win, pb, S_eff * 4, True, static=True, alg_static=alg_st)
                x1 = torch.where(need[:, None], xr, x1)
                y1 = torch.where(need[:, None], yr, y1)
                staged.append((g, x0, win, pb, x1, y1, need, S_eff, alg_st, False))
            else:
                staged.append((g, x0, win, pb, x1, y1, need, S_eff, alg_st, True))
                pending_any.append(need.any())
                pending_pos.append(idx_g)
        if pending_any:
            any_flags = torch.stack(pending_any)
            if bool(any_flags.any()):
                flags_list = any_flags.tolist()
                for pos_i, flag in zip(pending_pos, flags_list):
                    if flag:
                        g, x0, win, pb, x1, y1, need, S_eff, alg_st, _ = staged[pos_i]
                        x1, y1, _ = g.m._advance_adaptive_fast_refine(x0, win, pb, S_eff, alg_st, x1, y1, need)
                        staged[pos_i] = (g, x0, win, pb, x1, y1, need, S_eff, alg_st, False)
        for g, _x0, _win, _pb, x, yb, _need, _S_eff, _alg_st, _ in staged:
            i, m = g.idx, g.m
            if m.trips:
                trip = trip.index_put((i,), m.tripped(yb))
            vb = (yb - g.rlo) / g.rspan.clamp_min(1e-12)
            vm = vm.index_put((i[:, None].expand_as(g.orow), g.orow), vb)
            mx = mx.index_copy(0, i, torch.nn.functional.pad(x, (0, mx.shape[1] - m.nx)))
        return vm[:, :ncv], mx, trip, trip_unres

    # Run groups sequentially on CPU: PyTorch's small-op DAG interpreter holds the Python GIL
    # heavily, so ThreadPoolExecutor causes ~15x GIL + set_num_threads thrashing across groups.
    for g in groups:
        g, x, vb, tr, unres = _step_one_mech_group(g, batch, mx, buf, seg, k, guard_mode, din_shift, trip_check=trip_check)
        i, m = g.idx, g.m
        if tr is not None:
            trip = trip.index_put((i,), tr)
        if trip_unres is not None and unres is not None:
            trip_unres = trip_unres.index_put((i,), unres)
        vm = vm.index_put((i[:, None].expand_as(g.orow), g.orow), vb)
        mx = mx.index_copy(0, i, torch.nn.functional.pad(x, (0, mx.shape[1] - m.nx)))
    return vm[:, :ncv], mx, trip, trip_unres


_STEP_CUR_TASK_KEYS: tuple[str, ...] = ("ulo", "uhi", "cvw")
_STEP_NEXT_TASK_KEYS: tuple[str, ...] = ("tgt", "rtgt", "lo", "hi", "alo", "ahi", "blo", "bhi")


@torch.no_grad()
def step_linear(
    batch: ProcessBatch,
    st: SimState,
    action: torch.Tensor,
    k: int,
    *,
    z_norm: torch.Tensor,
    u_uni: torch.Tensor,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    delay_mode: Literal["instantaneous", "plug_flow"] = "instantaneous",
    trip_check: Literal["endpoint", "intra_step"] = "endpoint",
    _seg: Optional[torch.Tensor] = None,
    _t_cur: Optional[dict[str, torch.Tensor]] = None,
) -> tuple[SimState, StepOut]:
    """Advance one decision step in FP32/FP64 under `torch.no_grad()` with autocast disabled."""
    if delay_mode not in ("instantaneous", "plug_flow"):
        raise ValueError(f"delay_mode must be 'instantaneous' or 'plug_flow', got {delay_mode!r}")
    if trip_check not in ("endpoint", "intra_step"):
        raise ValueError(f"trip_check must be 'endpoint' or 'intra_step', got {trip_check!r}")
    dev_type = action.device.type if action.device.type in ("cuda", "cpu", "mps", "xpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        phys_dtype = st.u.dtype if st.u.dtype in (torch.float32, torch.float64) else torch.float32
        a = action if (action.device == batch.device and action.dtype == phys_dtype) else action.to(device=batch.device, dtype=phys_dtype)
        z = z_norm if (z_norm.device == batch.device and z_norm.dtype == phys_dtype) else z_norm.to(device=batch.device, dtype=phys_dtype)
        uu = u_uni if (u_uni.device == batch.device and u_uni.dtype == phys_dtype) else u_uni.to(device=batch.device, dtype=phys_dtype)

        ncv, nmv, nd, nq, ndq, nu = batch.dims
        c, n, dmax = batch.c, batch.n, batch.dmax
        seg = batch.seg_at(k) if _seg is None else _seg
        P = batch.params(seg, k)
        t = batch.task(seg, k, subset=_STEP_CUR_TASK_KEYS) if _t_cur is None else _t_cur

        # Immediate NaN/Inf action guard (does not poison other episodes)
        z0_s = _scalar_const(0.0, batch.device, phys_dtype)
        o1_s = _scalar_const(1.0, batch.device, phys_dtype)
        fin_a = torch.isfinite(a)
        bad_action = ~fin_a.all(dim=-1)
        a_safe = torch.where(fin_a, a, z0_s)

        zq = z[:, :ndq]
        zw = z[:, ndq : ndq + ncv]
        zc = z[:, ndq + ncv : ndq + 2 * ncv]
        zo = z[:, ndq + 2 * ncv : ndq + 3 * ncv]
        u1 = uu[:, :ncv]
        u2 = uu[:, ncv : 2 * ncv]
        u3 = uu[:, 2 * ncv : 3 * ncv]
        u4 = uu[:, 3 * ncv : 4 * ncv]
        u5 = uu[:, 4 * ncv : 5 * ncv]

        # ---- declarative concurrent FaultSpec masks at decision k (fast-path skipped when None)
        fault: Optional[FaultSpec] = batch.faults
        has_faults = fault is not None and fault.n_slots > 0
        if has_faults:
            assert fault is not None
            on = fault.active & (k >= fault.k0) & (k < fault.k0 + fault.dur)  # (B, F)
            k_slot = fault.kind
            f_param = fault.param if fault.param.dtype == phys_dtype else fault.param.to(phys_dtype)
            # 4: slew_degrade
            is_slew = (on & (k_slot == FAULT_SLEW_DEGRADE))[:, :, None] & fault.mv_mask
            slew_mult = torch.where(is_slew, f_param[:, :, None].clamp(1e-3, 1.0), o1_s).amin(dim=1)
            # 3: stick
            stick_mv = ((on & (k_slot == FAULT_STICK))[:, :, None] & fault.mv_mask).any(dim=1)
            # 0: bad (active across exact [k0, k0 + dur) window, including frozen lookahead!)
            is_bad_f = (on & (k_slot == FAULT_BAD))[:, :, None] & fault.row_mask
            rem_f = (fault.k0 + fault.dur - k).clamp_min(1).to(phys_dtype)[:, :, None]
            bad_fault_rem = torch.where(is_bad_f, rem_f, z0_s).amax(dim=1)
            # 1: freeze
            freeze_row = ((on & (k_slot == FAULT_FREEZE))[:, :, None] & fault.row_mask).any(dim=1)
            # 2: drift (respects frozen constant-offset mode k0 < 0 & dur >= BIG // 2)
            frac = ((k + 1 - fault.k0).to(phys_dtype) / fault.dur.clamp_min(1).to(phys_dtype)).clamp(0.0, 1.0)
            frozen_drift = (fault.k0 < 0) & (fault.dur >= (BIG // 2))
            frac = torch.where(frozen_drift, o1_s, frac)
            is_drift = (on & (k_slot == FAULT_DRIFT))[:, :, None] & fault.row_mask
            drift_add = torch.where(is_drift, (f_param * frac)[:, :, None], z0_s).sum(dim=1)
            # 5: dropout (flagged vs silent)
            is_drop = (on & (k_slot == FAULT_DROPOUT))[:, :, None] & fault.row_mask
            p_slot = f_param[:, :, None].clamp(0.0, 1.0)
            fl_slot = fault.flagged[:, :, None]
            drop_flag_prob = torch.where(is_drop & fl_slot, p_slot, z0_s).amax(dim=1)
            drop_silent_prob = torch.where(is_drop & ~fl_slot, p_slot, z0_s).amax(dim=1)
        else:
            slew_mult = None
            stick_mv = None
            bad_fault_rem = None
            freeze_row = None
            drift_add = None
            drop_flag_prob = None
            drop_silent_prob = None

        # ---- MVs: slew & limits, positioner lag, seat-dependent friction, inner-loop saturation, valve flow
        mvm = c["mvm"]
        u0 = st.u
        sl_nom = c["slew"]
        sl_eff = sl_nom * slew_mult if slew_mult is not None else sl_nom
        ulo_eff = t["ulo"]
        uhi_eff = t["uhi"]
        cap = batch.cap
        cap_on: Optional[torch.Tensor] = None
        if cap is not None:
            cap_on = cap.active_at(k)
            nar = cap_on & cap.narrow_lim[:, None]
            ulo_eff, uhi_eff, _conflict = command_bounds(ulo_eff, uhi_eff, cap, nar, nar)
        uc = u0 + a_safe * sl_eff * mvm
        ut = torch.minimum(torch.maximum(uc, ulo_eff), uhi_eff)
        u = u0 + torch.minimum(torch.maximum(ut - u0, -sl_eff), sl_eff) * mvm

        ua = c["aa"] * st.ua + (1.0 - c["aa"]) * u
        dl = ua - st.xv
        fs_eff = P["fs"]
        if "c_seat" in c:
            fs_eff = fs_eff * (1.0 + c["c_seat"] * torch.exp(-st.xv.clamp_min(0.0) / 0.12))
        xv = torch.where(dl.abs() > fs_eff, ua - torch.sign(dl) * P["fd"], st.xv).clamp(0.0, 1.0)
        if stick_mv is not None:
            xv = torch.where(stick_mv, st.xv, xv)
        mv_sat_next: Optional[torch.Tensor] = None
        if cap is not None and cap_on is not None:
            c_lo = cap.cap_lo.to(phys_dtype)
            c_hi = cap.cap_hi.to(phys_dtype)
            xv_clamped = torch.minimum(torch.maximum(xv, c_lo), c_hi)
            xv = torch.where(cap_on, xv_clamped, xv)
            sat_hi = cap_on & (ua >= c_hi - 1e-4)
            sat_lo = cap_on & (ua <= c_lo + 1e-4)
            mv_sat_next = (sat_hi.to(phys_dtype) - sat_lo.to(phys_dtype)) * mvm
        mvf = c.get("mvf", mvm)
        q_raw = valve_flow(xv, P["gam"], mvf)
        if "mv_gain" in P and "q_anchor" in c:
            ue = valve_authority(q_raw, c["q_anchor"], P["mv_gain"]) * mvf
        else:
            ue = q_raw

        # ---- disturbances: OU wander + scheduled level + multi-harmonic/pulse periodic channels
        if ndq > 0:
            ou = c["ou_a"] * st.ou + c["ou_s"] * zq
            d_per = _eval_periodic_disturbance(c, k, ou)
            d_sum = P["dlev"] + ou
            if d_per is not None:
                d_sum = d_sum + d_per
            d = d_sum.clamp(-1.8, 1.8) * c["dact"]
            w = torch.cat((ue, d), dim=1)
        else:
            ou = st.ou
            d = st.d
            w = ue

        buf = torch.cat((w[:, None], st.buf[:, :-1]), dim=1)

        # ---- pair dynamics at load-dependent time scale with smooth fractional dead-time interpolation
        phi = compute_phi(xv, d, c, nd=nd)
        prev_phi_hist = st.phi_hist if st.phi_hist is not None else st.phi[:, None].expand(n, dmax + 1)
        phi_hist = torch.cat((phi[:, None], prev_phi_hist[:, :-1]), dim=1)
        e = phi[:, None, None]
        if delay_mode == "plug_flow":
            df = plug_flow_lag(P["dead"], phi_hist, dmax)
        else:
            df = (P["dead"] / e).clamp(0.0, float(dmax))
        v0 = st.v

        if batch._has_all_mech is True:
            sr, si, l1, l2, odr, od = st.sr, st.si, st.l1, st.l2, st.odr, st.od
            v = torch.zeros_like(v0)
            fl = torch.zeros_like(v0)
        else:
            d0 = df.floor().long()
            d1 = (d0 + 1).clamp_max(dmax)
            frac_d = df - d0.to(phys_dtype)
            buf_exp = buf.transpose(1, 2)[:, None].expand(n, ncv, nu, dmax + 1)
            u01_d = torch.gather(buf_exp, 3, torch.stack((d0, d1), dim=-1))
            ud = ((1.0 - frac_d) * u01_d[..., 0] + frac_d * u01_d[..., 1])[..., None]

            e_m = e[..., None]
            m = torch.exp(torch.stack((P["p1r"], P["p2r"]), dim=-1) * e_m)
            ang = torch.stack((P["p1i"], P["p2i"]), dim=-1) * e_m
            lr = m * torch.cos(ang)
            li = m * torch.sin(ang)
            sr = lr * st.sr - li * st.si + (1.0 - lr) * ud
            si = lr * st.si + li * st.sr - li * ud
            cr = torch.stack((P["c0r"], P["c1r"]), dim=-1)
            ci = torch.stack((P["c0i"], P["c1i"]), dim=-1)
            mode = (cr * sr - ci * si).sum(dim=-1)

            # ---- rows: drift, per-segment or static bias, extra lags, integrating (tracked OR zone), output curve
            odr = c["od_a"] * st.odr + c["od_s"] * zo
            od = c["od_l"] * st.od + (1.0 - c["od_l"]) * odr
            km = P["K"] * mode
            bias = P["bias"] if "bias" in P else c["bias"]
            fast = km.sum(dim=-1) + bias + od
            al = torch.exp(-phi[:, None] / P["tlag"].clamp_min(1e-12))
            bl = 1.0 - al
            l1 = al * st.l1 + bl * fast
            l2 = al * st.l2 + bl * l1
            fl = torch.where(c["nlag"] == 0, fast, torch.where(c["nlag"] == 1, l1, l2))

            vs = (v0 + (fl + c["lam"] * (v0 - c["vc"])) / c["tint"].clamp_min(1e-12)).clamp(*LEV_STOP)
            # Applies cleanly to BOTH tracked integrating rows and integrable zone CVs (`zon > 0` & `integ > 0`)
            v = torch.where(c["integ"] > 0, vs, fl)

        mx = st.mx
        trip = torch.zeros(n, dtype=torch.bool, device=batch.device)
        trip_unres: Optional[torch.Tensor] = (
            torch.zeros(n, dtype=torch.bool, device=batch.device) if trip_check == "intra_step" else None
        )
        if batch.mech_groups:
            vm, mx, trip, trip_unres = _advance_mech_groups(
                batch, st, buf, seg, k, guard_mode=guard_mode, din_shift=P.get("din_shift"), trip_check=trip_check
            )
            mr = c["mrow"] > 0
            v = torch.where(mr, vm, v)
            fl = torch.where(mr, torch.where(c["integ"] > 0, (vm - v0) * c["tint"], vm), fl)
            tripped = st.tripped | trip
        else:
            tripped = st.tripped

        bad_x = (
            ~torch.isfinite(v).all(dim=-1)
            | (v.abs() > 50.0).any(dim=-1)
            | ~torch.isfinite(sr).flatten(1).all(dim=-1)
            | ~torch.isfinite(mx).all(dim=-1)
        )
        mx = mx.nan_to_num(0.0, 0.0, 0.0)
        fail = st.fail | bad_action | bad_x
        v = v.clamp(-60.0, 60.0).nan_to_num(0.0, 0.0, 0.0)
        sr, si, l1, l2, fl = (x.nan_to_num(0.0, 0.0, 0.0) for x in (sr, si, l1, l2, fl))

        yt = compute_y_true(v, P, d, c, nd=nd, use_non_monotone=batch._has_non_monotone, buf=buf, nmv=nmv)
        trip_lo_hit: Optional[torch.Tensor] = None
        trip_hi_hit: Optional[torch.Tensor] = None
        trip_margin_lo: Optional[torch.Tensor] = None
        trip_margin_hi: Optional[torch.Tensor] = None
        if "trip_lo" in c and "trip_hi" in c:
            row_active = c["rowm"] > 0
            trip_lo_hit = row_active & (yt < c["trip_lo"])
            trip_hi_hit = row_active & (yt > c["trip_hi"])
            inf_s = _scalar_const(float("inf"), batch.device, phys_dtype)
            trip_margin_lo = torch.where(row_active, yt - c["trip_lo"], inf_s)
            trip_margin_hi = torch.where(row_active, c["trip_hi"] - yt, inf_s)
            syn_trip = (trip_lo_hit | trip_hi_hit).any(dim=-1)
            trip = trip | syn_trip
            tripped = tripped | syn_trip

        # ---- instruments: sensor lag, white/colored noise, quantization, analyzer hold, spikes, bad/dropout/freeze/drift
        ys = c["as"] * st.ys + (1.0 - c["as"]) * yt
        cn = c["cn_a"] * st.cn + c["cn_s"] * zc
        ym = ys + c["nw"] * zw + cn
        q = c["quant"]
        ym = torch.where(q > 0, torch.round(ym / q.clamp_min(1e-9)) * q, ym)
        an_T = c["an_T"]
        an = an_T > 0
        # Sampled-and-delayed analyzer pipeline (#739):
        # On each scheduled tick (t = k + 1 with (t + an_ph) % an_T == 0), the prior pending
        # sample `st.pend` publishes into `held` with `age = an_T`, while the current measured
        # (and quantized) sample `ym` enters `pend` for a 1-period (`an_T`-tick) analysis delay.
        # Under `reset(..., cold_start_held_sample="observed")`, both `held` and `pend` start at
        # tick-0 `y0`, so all un-refreshed ticks up to and including the first sampling tick
        # `t_1 in {1..an_T}` (where `age` increases from `t_1 - 1` to `an_T`) hold `y0`
        # bit-for-bit, and the first post-reset lab result `ym(t_1)` publishes at `t_2 = t_1 + an_T`
        # when `age` drops from `2 * an_T - 1` to `an_T`. Spikes, bad quality, freeze, drift, and
        # dropouts are applied below AFTER analyzer hold and remain fully active.
        tick = an & (torch.remainder(k + 1 + c["an_ph"], an_T.clamp_min(1.0)) == 0)
        held = torch.where(tick, st.pend, st.held)
        pend = torch.where(tick, ym, st.pend)
        age = torch.where(tick, an_T, st.age + an.to(phys_dtype))
        ym = torch.where(an, held, ym)
        spike_sgn = (u3 >= 0.5).to(phys_dtype) * 2.0 - 1.0
        ym = torch.where(u1 < c["spike"], ym + c["sband"] * (3.0 + 5.0 * u2) * spike_sgn, ym)

        bad_stoch = torch.where((st.bad <= 0) & (u4 < c["bad"]), 5.0 + torch.floor(26.0 * u3), (st.bad - 1.0).clamp_min(0.0))
        if has_faults:
            assert bad_fault_rem is not None and drop_flag_prob is not None and drop_silent_prob is not None
            assert freeze_row is not None and drift_add is not None
            bad = torch.where(bad_fault_rem > 0, torch.maximum(bad_stoch, bad_fault_rem), bad_stoch)
            isbad = bad > 0
            dropped_flag = u5 < drop_flag_prob
            dropped_silent = (~dropped_flag) & (u5 < (drop_flag_prob + drop_silent_prob))
            hold_reading = isbad | dropped_flag | dropped_silent
            last = torch.where(hold_reading | freeze_row, st.last, ym)
            y_base = torch.where(hold_reading, st.last, ym)
            # Freeze (no flag) holds published `st.y`, while drift (no flag) adds on top of
            # un-drifted `y_base`. Never overwrite `last` with drifted `st.y` while frozen so
            # post-freeze dropout + drift cannot double-stack or leave residual drift (#804).
            y = torch.where(freeze_row, st.y, y_base + drift_add)
        else:
            bad = bad_stoch
            isbad = bad > 0
            dropped_flag = torch.zeros(n, ncv, dtype=torch.bool, device=batch.device)
            last = torch.where(isbad, st.last, ym)
            y = torch.where(isbad, last, ym)

        # ---- cost on true values against delayed reachable reference
        # Semantics (#727):
        #   - `ref` (from `thist`) is the delayed literal public work-order target (`cv_target`),
        #     giving `err = (yt - ref) / band * trk`.
        #   - `rref` (from `rhist`) is the delayed feasible steady-state reference (`rtgt`).
        #   - On resting economic-push rows (`c["rst"] > 0`), the official H5 physical loss `J`
        #     evaluates `erc = (yt - rref) / band` (and `huber_d = HUBER`) so an infeasible push
        #     target clamped by active constraints is scored against the feasible steady point.
        #     When constraints bind, `erc` can intentionally differ from or oppose the literal
        #     public `cv_target` error. Neither `rst` nor `rhist` is leaked into public `observe()`;
        #     use `hflash.bench.audit.compute_public_work_order_audit` (or
        #     `RolloutResult.work_order_audit`) to audit both errors separately.
        ref, alo, ahi, zlo, zhi, rref = _reference(
            st, P, phi, c, t, dmax, delay_mode=delay_mode, phi_hist=phi_hist
        )
        band = c["bandf"].clamp_min(1e-12)
        err = (yt - ref) / band * c["trk"]
        rst = c["rst"] > 0
        erc = torch.where(rst, (yt - rref) / band, err)
        has_lo_lim = (c["zon"] > 0) | ((c["trk"] > 0) & (zlo > -5e5))
        has_hi_lim = (c["zon"] > 0) | ((c["trk"] > 0) & (zhi < 5e5))
        viol_lo = torch.where(has_lo_lim, (zlo - yt).clamp_min(0.0), z0_s)
        viol_hi = torch.where(has_hi_lim, (yt - zhi).clamp_min(0.0), z0_s)
        viol = (viol_lo + viol_hi) / band * c["prc"]
        mv_move = (u - u0) / sl_nom.clamp_min(1e-12) * mvm
        n_row = (c["trk"] + c["zon"]).sum(dim=-1).clamp_min(1.0)
        track = (t["cvw"] * erc * erc).sum(dim=-1) / n_row
        zone = 10.0 * (viol * viol).sum(dim=-1) / n_row
        move = 0.001 * (mv_move * mv_move).sum(dim=-1) / n_row

        raw_cost = track + zone + move
        huber_d = HUBER + torch.where(rst, z0_s, torch.maximum(-alo, ahi))
        raw_loss = ((t["cvw"] * huber(erc, huber_d)).sum(dim=-1) + 10.0 * huber(viol).sum(dim=-1)) / n_row + move

        fail_pen_s = _scalar_const(L_FAIL, batch.device, phys_dtype)
        stopped = fail | tripped
        loss = torch.where(stopped, fail_pen_s, raw_loss)
        cost = torch.where(stopped, fail_pen_s, raw_cost)

        # ---- state published for decision k + 1 (single seg_at + task query reused for allowance!)
        seg_next = batch.seg_at(k + 1)
        tn = batch.task(seg_next, k + 1, subset=_STEP_NEXT_TASK_KEYS)
        target = tn["tgt"]
        nlo, nhi = batch.allowance_from_task(seg_next, tn, k + 1)
        dead_steps = df.round().long()

        xv_hist: Optional[torch.Tensor]
        if st.xv_hist is not None:
            xv_hist = torch.cat((xv[:, None], st.xv_hist[:, :-1]), dim=1)
        elif (batch.wiring_spec is None) and ("rb_mode" in c):
            prev_xv_hist = st.xv[:, None, :].expand(n, max(dmax, 1) + 2, nmv)
            xv_hist = torch.cat((xv[:, None], prev_xv_hist[:, :-1]), dim=1)
        else:
            xv_hist = None

        new_st = SimState(
            u=u,
            prev_u=u0,
            ua=ua,
            xv=xv,
            prev_xv=st.xv,
            xv_hist=xv_hist,
            buf=buf,
            sr=sr,
            si=si,
            l1=l1,
            l2=l2,
            v=v,
            fl=fl,
            mx=mx,
            ou=ou,
            d=d,
            odr=odr,
            od=od,
            ys=ys,
            cn=cn,
            held=held,
            pend=pend,
            age=age,
            bad=bad,
            dropped=dropped_flag,
            last=last,
            y=y,
            prev_y=st.y,
            yt=yt,
            target=target,
            last_target=st.target,
            thist=torch.cat((target[:, None], st.thist[:, :-1]), dim=1),
            rhist=torch.cat((tn["rtgt"][:, None], st.rhist[:, :-1]), dim=1),
            alo=torch.cat((nlo[:, None], st.alo[:, :-1]), dim=1),
            ahi=torch.cat((nhi[:, None], st.ahi[:, :-1]), dim=1),
            lo=torch.cat((tn["lo"][:, None], st.lo[:, :-1]), dim=1),
            hi=torch.cat((tn["hi"][:, None], st.hi[:, :-1]), dim=1),
            fail=fail,
            tripped=tripped,
            phi=phi,
            dead_steps=dead_steps,
            phi_hist=phi_hist,
            mv_sat=mv_sat_next if mv_sat_next is not None else torch.zeros_like(u),
        )

        outside = (
            (((err < alo - 1.0) | (err > ahi + 1.0)) & (c["trk"] > 0))
            | ((viol > ahi) & (c["zon"] > 0))
            | ((viol > 0.0) & (c["trk"] > 0))
        )
        out = StepOut(
            loss=loss,
            outside=outside,
            cost=cost,
            ref=ref,
            alo=alo,
            ahi=ahi,
            fail=fail,
            trip=trip,
            track=track,
            zone=zone,
            move=move,
            err=err,
            erc=erc,
            viol=viol,
            zlo=zlo,
            zhi=zhi,
            trip_unresolved=trip_unres,
            trip_lo_hit=trip_lo_hit,
            trip_hi_hit=trip_hi_hit,
            trip_margin_lo=trip_margin_lo,
            trip_margin_hi=trip_margin_hi,
        )
        return new_st, out
