"""Comprehensive tests for hflash protocol, engine, core forward kernel, and 30-plant suites."""
from __future__ import annotations

import ast
import importlib
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from hflash.core import (
    CURVE_ASYMMETRIC_EXP,
    CURVE_GAIN_REVERSAL,
    CURVE_MONOTONE,
    CURVE_PH_SIGMOID,
    DMAX,
    FAULT_BAD,
    FAULT_DRIFT,
    FAULT_DROPOUT,
    FAULT_FREEZE,
    FAULT_SLEW_DEGRADE,
    FAULT_STICK,
    L_FAIL,
    FaultSpec,
    MechGroupRuntime,
    ProcessBatch,
    Rng,
    apply_output_curve,
    extract_physics_state,
    observe,
    output_curve_deriv,
    output_curve_inv,
    rand_stateless,
    randn_stateless,
    reset,
    resume,
    step,
    step_noise_stateless,
    step_pure,
    valve_flow,
    valve_flow_inv,
)
from hflash.core.types import flatten_fields, pack_layout
from hflash.engine import Mech, Plant, expr as X
from hflash.plants import CONTRIB_META, CONTRIB_PLANTS, CORE_META, CORE_PLANTS
from hflash.protocol import (
    OBS_KEYS,
    OBS_KEYS_V2,
    OBS_KEYS_V3,
    PublicSpec,
    Tiers,
    apply_permutation,
    apply_unpaired,
    build_obs,
    make_spec,
    narrow,
    permute_action,
    unpermute_action,
)


# ---------------------------------------------------------------- helpers for building clean ProcessBatches
def make_test_batch(
    *,
    n: int = 2,
    ncv: int = 4,
    nmv: int = 2,
    nd: int = 1,
    nq: int = 1,
    nseg: int = 2,
    dmax: int = 16,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
    seed: int = 12345,
    warp: float = 0.0,
    dead_val: float = 2.0,
    integrable_zone: bool = False,
    curve_kinds: list[int] | None = None,
    periodic: bool = False,
    tgt_ramp_val: int = 0,
    seg_bias: bool = False,
    c_seat: float = 0.0,
    row_perm: torch.Tensor | None = None,
    mv_perm: torch.Tensor | None = None,
    fs_val: float = 0.0,
    fd_val: float = 0.0,
    gam_val: float = 1.0,
    slew_val: float = 0.1,
    ulo_val: float = 0.05,
    uhi_val: float = 0.95,
    u0_val: float = 0.5,
) -> ProcessBatch:
    dev = torch.device(device)
    ndq = nd + nq
    nu = nmv + ndq

    def z(*s, val=0.0, dt=dtype):
        return torch.full((n, *s), val, dtype=dt, device=dev)

    # Row layout: 0..nmv-1 tracked, nmv zone (optionally integrating), nmv+1 DV (if ncv > nmv+1)
    trk = z(ncv)
    trk[:, :nmv] = 1.0
    zon = z(ncv)
    if ncv > nmv:
        zon[:, nmv] = 1.0
    dvr = z(ncv)
    if ncv > nmv + 1 and nd > 0:
        dvr[:, nmv + 1] = 1.0
    prc = trk + zon
    rowm = (prc + dvr).clamp_max(1.0)
    mvm = z(nmv, val=1.0)
    dact = z(ndq, val=1.0)
    link = z(ncv, nmv)
    for j in range(nmv):
        link[:, j, j] = 1.0

    K = z(ncv, nu)
    for j in range(nmv):
        K[:, j, j] = 0.8
        K[:, j, (j + 1) % nmv] = 0.15
    if ncv > nmv:
        K[:, nmv, 0] = 0.6
        if nmv > 1:
            K[:, nmv, 1] = -0.4
    if ndq > 0:
        K[:, : nmv + 1, nmv:] = 0.25

    integ = z(ncv)
    if integrable_zone and ncv > nmv:
        integ[:, nmv] = 1.0

    seg0 = dict(
        K=K,
        p1r=z(ncv, nu, val=-0.3),
        p1i=z(ncv, nu, val=0.0),
        p2r=z(ncv, nu, val=-0.6),
        p2i=z(ncv, nu, val=0.0),
        c0r=z(ncv, nu, val=1.0),
        c0i=z(ncv, nu, val=0.0),
        c1r=z(ncv, nu, val=0.0),
        c1i=z(ncv, nu, val=0.0),
        dead=z(ncv, nu, val=dead_val) * prc[:, :, None],
        gam=z(nmv, val=gam_val),
        fs=z(nmv, val=fs_val),
        fd=z(nmv, val=fd_val),
        tlag=z(ncv, val=2.0),
        wa=z(ncv, val=0.2),
        wb=z(ncv, val=0.5),
        wc=z(ncv, val=0.15),
        dlev=z(ndq, val=0.0),
    )
    if seg_bias:
        seg0["bias"] = z(ncv, val=0.02)

    if curve_kinds is not None:
        # Pick physically well-scaled parameters for each curve kind
        for i, ck in enumerate(curve_kinds):
            if ck == CURVE_ASYMMETRIC_EXP:
                seg0["wa"][:, i] = 2.0
            elif ck == CURVE_GAIN_REVERSAL:
                seg0["wa"][:, i] = 2.5
                seg0["wb"][:, i] = 0.45
                seg0["wc"][:, i] = 0.2
            elif ck == CURVE_PH_SIGMOID:
                seg0["wa"][:, i] = 8.0
                seg0["wb"][:, i] = 0.5
                seg0["wc"][:, i] = 0.12

    seg_fields = tuple(seg0.keys())
    lay, _ = pack_layout(seg0, seg_fields)

    segs = [seg0]
    for s_idx in range(1, nseg):
        s_next = {k: v.clone() for k, v in seg0.items()}
        if seg_bias:
            s_next["bias"] = seg0["bias"] + 0.05 * s_idx
        segs.append(s_next)
    P_flat = torch.stack([flatten_fields(s, seg_fields) for s in segs], dim=1)

    t0 = dict(
        tgt=z(ncv, val=0.5) * trk + z(ncv, val=0.5) * zon,
        plo=z(ncv, val=0.2) * zon + z(ncv, val=-1.0) * dvr,
        phi=z(ncv, val=0.8) * zon + z(ncv, val=1.0) * (1.0 - zon),
        scale=z(ncv, val=0.05) * trk + z(ncv, val=0.3) * zon + z(ncv, val=1.0) * (1.0 - prc),
        cvw=z(ncv, val=1.0) * trk,
        lo=z(ncv, val=0.2) * zon + z(ncv, val=-1e6) * (1.0 - zon),
        hi=z(ncv, val=0.8) * zon + z(ncv, val=1e6) * (1.0 - zon),
        ulo=z(nmv, val=ulo_val),
        uhi=z(nmv, val=uhi_val),
        rtgt=z(ncv, val=0.5) * trk + z(ncv, val=0.5) * zon,
        alo=z(ncv, val=0.0),
        ahi=z(ncv, val=0.0),
        blo=z(ncv, val=0.0),
        bhi=z(ncv, val=0.0),
    )
    task_fields = tuple(t0.keys())
    tlay, _ = pack_layout(t0, task_fields)
    tasks = [t0]
    for s_idx in range(1, nseg):
        tn = {k: v.clone() for k, v in t0.items()}
        tn["tgt"] = t0["tgt"] + (0.15 * s_idx) * trk
        tn["rtgt"] = tn["tgt"].clone()
        tasks.append(tn)
    T_flat = torch.stack([flatten_fields(t, task_fields) for t in tasks], dim=1)

    seg_k = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    if nseg > 1:
        seg_k[:, 1:] = 5
    kinds = torch.full((n, nseg), -1, dtype=torch.long, device=dev)
    if nseg > 1:
        kinds[:, 1:] = 0
    ramp = z(nseg, val=0.0)
    hold_k = seg_k.clone()
    tgt_ramp = torch.full((n, nseg), tgt_ramp_val, dtype=torch.long, device=dev) if tgt_ramp_val > 0 else None

    c: dict[str, torch.Tensor] = dict(
        trk=trk,
        zon=zon,
        dvr=dvr,
        prc=prc,
        rowm=rowm,
        mvm=mvm,
        dact=dact,
        link=link,
        rst=z(ncv, val=0.0),
        integ=integ,
        tint=z(ncv, val=20.0),
        lam=z(ncv, val=0.0),
        vc=z(ncv, val=0.5),
        nlag=z(ncv, val=1.0),
        bias=z(ncv, val=0.02),
        bandf=z(ncv, val=0.05),
        sband=z(ncv, val=0.05),
        aa=z(nmv, val=0.2),
        slew=z(nmv, val=slew_val),
        warp=torch.full((n,), warp, dtype=dtype, device=dev),
        jload=torch.zeros(n, dtype=torch.long, device=dev),
        uref=torch.full((n,), 0.5, dtype=dtype, device=dev),
        kap=torch.full((n,), 1.0, dtype=dtype, device=dev),
        dt=torch.full((n,), 10.0, dtype=dtype, device=dev),
        dvsel=torch.zeros(n, ncv, dtype=torch.long, device=dev),
        psign=z(nmv, val=1.0),
        ou_a=z(ndq, val=0.95),
        ou_s=z(ndq, val=0.02),
        od_a=z(ncv, val=0.95),
        od_s=z(ncv, val=0.0),
        od_l=z(ncv, val=0.5),
        nw=z(ncv, val=0.005) * prc,
        cn_a=z(ncv, val=0.9),
        cn_s=z(ncv, val=0.0),
        as_=z(ncv, val=0.0),
        quant=z(ncv, val=0.0),
        an_T=z(ncv, val=0.0),
        an_ph=z(ncv, val=0.0),
        spike=z(ncv, val=0.0),
        bad=z(ncv, val=0.0),
        mech=torch.zeros(n, dtype=dtype, device=dev),
        mrow=z(ncv, val=0.0),
    )
    c["as"] = c.pop("as_")
    if c_seat > 0.0:
        c["c_seat"] = z(nmv, val=c_seat)
    if curve_kinds is not None:
        ck_t = torch.tensor(curve_kinds, dtype=torch.long, device=dev)[None, :].expand(n, ncv).clone()
        c["curve_kind"] = ck_t
    if periodic and ndq > 0:
        c["per_amp"] = torch.tensor([0.10, 0.05, 0.03], dtype=dtype, device=dev)[None, None, :].expand(n, ndq, 3).clone()
        c["per_w"] = torch.tensor([0.05, 0.10, 0.25], dtype=dtype, device=dev)[None, None, :].expand(n, ndq, 3).clone()
        c["per_ph"] = torch.zeros(n, ndq, 3, dtype=dtype, device=dev)
        c["pulse_amp"] = z(ndq, val=0.08)
        c["pulse_w"] = z(ndq, val=0.2)
        c["pulse_ph"] = z(ndq, val=0.0)
        c["pulse_duty"] = z(ndq, val=0.3)
        c["pulse_sharp"] = z(ndq, val=5.0)

    un = z(nmv, val=u0_val)
    ue = valve_flow(un, seg0["gam"], mvm)
    start = dict(un=un, u=un.clone(), ue=ue, v=z(ncv, val=0.5) * prc, tgt=t0["tgt"].clone())

    return ProcessBatch(
        n=n,
        dims=(ncv, nmv, nd, nq),
        P=P_flat,
        lay=lay,
        T=T_flat,
        tlay=tlay,
        c=c,
        start=start,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        tgt_ramp=tgt_ramp,
        dmax=dmax,
        seed=seed,
        row_perm=row_perm,
        mv_perm=mv_perm,
    )


def make_mech_batch(plant_name: str = "qtank", n: int = 2, dtype: torch.dtype = torch.float64) -> ProcessBatch:
    """Wrap a mechanistic Plant inside a ProcessBatch for unified linear/mechanistic stepping tests."""
    P_plant = CORE_PLANTS[plant_name]()
    M = Mech([P_plant], n=n, dtype=dtype)
    x0, w0, p0 = P_plant.nominal()
    x0 = x0.expand(n, -1).to(dtype).clone()
    p_seg = p0.expand(n, -1)[:, None, :].to(dtype).clone()
    nmv = sum(w["kind"] == "mv" for w in P_plant.ws)
    nd = sum(w["kind"] == "load" and w.get("measured") for w in P_plant.ws)
    nq = sum(w["kind"] == "load" and not w.get("measured") for w in P_plant.ws)
    ncv = P_plant.ny
    batch = make_test_batch(n=n, ncv=ncv, nmv=nmv, nd=nd, nq=nq, nseg=1, dmax=8, dtype=dtype, u0_val=0.3)
    batch.c["mech"] = torch.ones(n, dtype=dtype)
    batch.c["mrow"] = batch.c["prc"].clone()
    batch.start["mx"] = x0.clone()

    # Map all MVs to shell channels 0..nmv-1
    chan = torch.arange(P_plant.nw, dtype=torch.long)[None, :].expand(n, -1).clone()
    din = torch.zeros(n, P_plant.nw, dtype=torch.long)
    wbase = torch.tensor([[w["lo"] if w["kind"] == "mv" else w["nom"] for w in P_plant.ws]], dtype=dtype).expand(n, -1).clone()
    wscale = torch.tensor([[w["hi"] - w["lo"] if w["kind"] == "mv" else 0.0 for w in P_plant.ws]], dtype=dtype).expand(n, -1).clone()
    rlo = torch.tensor([[o["range"][0] for o in P_plant.ys]], dtype=dtype).expand(n, -1).clone()
    rspan = torch.tensor([[o["range"][1] - o["range"][0] for o in P_plant.ys]], dtype=dtype).expand(n, -1).clone()
    orow = torch.arange(P_plant.ny, dtype=torch.long)[None, :].expand(n, -1).clone()
    grp = MechGroupRuntime(
        idx=torch.arange(n, dtype=torch.long),
        ar=torch.arange(n, dtype=torch.long),
        m=M,
        din=din,
        chan=chan,
        wbase=wbase,
        wscale=wscale,
        rlo=rlo,
        rspan=rspan,
        orow=orow,
        P=p_seg,
        x0=x0,
    )
    batch.mech_groups = [grp]
    return batch


# ==============================================================================
# 1. Hygiene, zero aio imports, zero forbidden terms, zero hard torch dep in protocol
# ==============================================================================
def test_zero_aio_imports_in_hflash():
    root = pathlib.Path("hflash")
    py_files = sorted(root.rglob("*.py"))
    assert len(py_files) >= 20
    for path in py_files:
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "aio" and not alias.name.startswith("aio."), f"forbidden import in {path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "aio" and not mod.startswith("aio."), f"forbidden from-import in {path}: {mod}"
        assert not re.search(r"import_module\s*\(\s*['\"]aio", src), f"dynamic aio import in {path}"


def test_zero_forbidden_terminology_in_hflash():
    root = pathlib.Path("hflash")
    bad_word = "a" + "p" + "c"
    for path in sorted(root.rglob("*.py")):
        src = path.read_text()
        m = re.search(bad_word, src, re.IGNORECASE)
        assert m is None, f"forbidden terminology in {path}: {src[max(0, m.start() - 20) : m.end() + 20]!r}"


def test_protocol_zero_torch_hard_dependency():
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import numpy as np; "
        "from hflash.protocol import PublicSpec, make_spec, build_obs, apply_permutation, "
        "unpermute_action, apply_unpaired, narrow, Tiers, OBS_KEYS; "
        "spec = make_spec(3, 2, dt=5.0, row_perm=[2, 0, 1], mv_perm=[1, 0]); "
        "assert spec.permuted and spec.mv_names == ('mv_1', 'mv_0'); "
        "a = np.array([0.25, -0.75], dtype=np.float32); "
        "assert np.allclose(spec.unpermute_action(a), [-0.75, 0.25]); "
        "lo, hi = narrow(0.0, 1.0, 0.6, 0.05, 1); assert hi < 1.0; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


# ==============================================================================
# 2. Protocol: Obs (normalized / physical), permutations, unpaired, cascade
# ==============================================================================
def test_obs_normalized_physical_unpaired_and_permutation():
    y = np.array([[0.55, 0.40, 0.70]], dtype=np.float32)
    prev_y = np.array([[0.50, 0.42, 0.65]], dtype=np.float32)
    tgt = np.array([[0.50, 0.50, 0.50]], dtype=np.float32)
    ptgt = np.array([[0.45, 0.50, 0.50]], dtype=np.float32)
    lo = np.array([[0.0, 0.0, 0.2]], dtype=np.float32)
    hi = np.array([[1.0, 1.0, 0.8]], dtype=np.float32)
    scale = np.array([[0.05, 0.05, 0.30]], dtype=np.float32)
    kw = dict(
        y=y,
        prev_y=prev_y,
        target=tgt,
        prev_target=ptgt,
        lo=lo,
        hi=hi,
        scale=scale,
        cv_mask=np.ones((1, 3), np.float32),
        cv_is_tracked=np.array([[1.0, 1.0, 0.0]], np.float32),
        cv_is_zone=np.array([[0.0, 0.0, 1.0]], np.float32),
        cv_is_dv=np.zeros((1, 3), np.float32),
        cv_known=np.array([[1.0, 0.0, 1.0]], np.float32),
        cv_age=np.array([[2.0, 0.0, 0.0]], np.float32),
        cv_priority=np.array([[1.5, 1.0, 0.0]], np.float32),
        u=np.array([[0.75, 0.25]], np.float32),
        prev_u=np.array([[0.70, 0.30]], np.float32),
        u_lo=np.array([[0.0, 0.0]], np.float32),
        u_hi=np.array([[1.0, 1.0]], np.float32),
        slew=np.array([[0.1, 0.2]], np.float32),
        mv_mask=np.ones((1, 2), np.float32),
        pairing=np.array([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], np.float32),
        gain_sign=np.array([[1.0, -1.0]], np.float32),
        dt=np.array([10.0], np.float32),
    )
    obs_norm = build_obs(**kw, units="normalized")
    assert set(obs_norm.keys()) == set(OBS_KEYS)
    assert np.isclose(obs_norm["cv_value"][0, 0], 1.0, atol=1e-5)
    assert obs_norm["cv_value"][0, 1] == 0.0  # masked when cv_known == 0
    assert obs_norm["cv_prev"][0, 1] == 0.0
    assert np.allclose(obs_norm["mv_pos"], [[0.5, -0.5]])
    assert np.allclose(obs_norm["mv_lo"], [[-1.0, -1.0]])
    assert np.allclose(obs_norm["mv_hi"], [[1.0, 1.0]])

    obs_phys = build_obs(**kw, units="physical")
    assert np.isclose(obs_phys["cv_value"][0, 0], 0.55)
    assert obs_phys["cv_value"][0, 1] == 0.0  # unknown still masked
    assert np.isclose(obs_phys["cv_age"][0, 0], 20.0)  # 2 steps * 10s
    assert np.allclose(obs_phys["mv_pos"], [[0.75, 0.25]])

    obs_unp = apply_unpaired(obs_norm)
    assert np.all(obs_unp["pairing"] == 0.0)
    assert np.all(obs_unp["gain_sign"] == 0.0)

    # Batched torch permutation + unpermute_action roundtrip
    rperm = torch.tensor([[2, 0, 1], [1, 2, 0]])
    mperm = torch.tensor([[1, 0], [0, 1]])
    a_orig = torch.tensor([[0.3, -0.6], [0.1, 0.8]], requires_grad=True)
    a_perm = permute_action(a_orig, mperm)
    a_back = unpermute_action(a_perm, mperm)
    assert torch.allclose(a_back, a_orig)
    (a_back * torch.tensor([[2.0, 3.0], [4.0, 5.0]])).sum().backward()
    assert torch.allclose(a_orig.grad, torch.tensor([[2.0, 3.0], [4.0, 5.0]]))

    obs_t = {k: torch.as_tensor(v).repeat(2, *([1] * (v.ndim - 1))) for k, v in obs_norm.items()}
    obs_p = apply_permutation(obs_t, row_perm=rperm, mv_perm=mperm)
    # Episode 0: row 0 -> old row 2 (zone), row 1 -> old row 0 (paired with old mv 0, which is now mv 1)
    assert obs_p["cv_is_zone"][0, 0] == 1.0
    assert obs_p["pairing"][0, 1, 1] == 1.0
    assert obs_p["gain_sign"][0, 0] == -1.0


def test_cascade_tiers_with_semantic_obs():
    seen_obs = []

    class DummyCtl:
        def reset(self):
            pass

        def step(self, obs):
            seen_obs.append(obs)
            return np.zeros(obs["mv_pos"].shape[-1])

    tiers = [
        dict(
            every=4,
            dt=40.0,
            rows=[dict(name="T", band=1.0, lo=300.0, hi=400.0)],
            mvs=[dict(name="F", lo=0.0, hi=10.0, slew=1.0, pair="T", sign=1.0)],
        ),
        dict(
            every=1,
            dt=10.0,
            rows=[dict(name="F", band=0.5, lo=0.0, hi=10.0)],
            mvs=[dict(name="v", lo=0.0, hi=1.0, slew=0.1, pair="F", sign=1.0)],
        ),
    ]
    t = Tiers(tiers, DummyCtl)
    t.reset({"v": 0.5})
    out = t.step(0, {"T": 350.0, "F": 5.0}, {"T": 355.0})
    assert "v" in out and len(seen_obs) == 2
    assert set(seen_obs[0].keys()) == set(OBS_KEYS)


# ==============================================================================
# 3. Engine: expr tanh/softplus, div cross-zero fix, symbolic linearise (ODE+DAE), guard modes
# ==============================================================================
def test_expr_tanh_and_softplus_symbolic_diff():
    P = Plant("smooth_test", dt=1.0)
    x = P.state("x", 0.5)
    u = P.mv("u", -5.0, 5.0, 0.5, 0.2)
    P.param("k", 1.0)
    P.der(x, -X.softplus(x - u, beta=2.0) + X.tanh(x + 0.5 * u))
    P.out("y", X.smooth_clamp(x, -2.0, 2.0, beta=5.0), range=(-3.0, 3.0), band=0.1, track=True)

    M = Mech([P], n=1, dtype=torch.float64)
    # Test finite & accurate symbolic derivatives against finite differences across [-50, 50]
    for xv in (-50.0, -0.5, 0.0, 0.7, 50.0):
        xt = torch.tensor([[xv]], dtype=torch.float64)
        wt = torch.tensor([[0.3]], dtype=torch.float64)
        pt = torch.tensor([[1.0]], dtype=torch.float64)
        f, y, A, B, C, D = M.linearize(xt, wt, pt)
        assert torch.isfinite(f).all() and torch.isfinite(A).all() and torch.isfinite(C).all()
        eps = 1e-6
        fp = M.f(xt + eps, wt, pt)
        fm = M.f(xt - eps, wt, pt)
        fd_a = (fp - fm) / (2.0 * eps)
        assert torch.allclose(A[0, 0, 0], fd_a[0, 0], atol=1e-6, rtol=1e-5)


def test_engine_div_cross_zero_preserves_sign():
    P = Plant("div_sign", dt=1.0)
    x = P.state("x", 1.0)
    b = P.mv("b", -1.0, 1.0, 0.1, 0.0)
    P.param("p", 1.0)
    P.der(x, -x)
    P.out("inv_b", 1.0 / b, range=(-1e31, 1e31), band=1.0)

    M = Mech([P], n=4, dtype=torch.float64)
    xt = torch.ones(4, 1, dtype=torch.float64)
    wt = torch.tensor([[-1e-35], [-1e-32], [1e-32], [1e-35]], dtype=torch.float64)
    pt = torch.ones(4, 1, dtype=torch.float64)
    y = M.y(xt, wt, pt)[:, 0]
    assert torch.isfinite(y).all()
    assert y[0] < 0 and y[1] < 0, f"negative tiny denominators flipped sign: {y.tolist()}"
    assert y[2] > 0 and y[3] > 0, f"positive tiny denominators had wrong sign: {y.tolist()}"
    assert math.isclose(float(y[0]), -1.0 / X.TINY, rel_tol=1e-12)
    assert math.isclose(float(y[3]), 1.0 / X.TINY, rel_tol=1e-12)


@pytest.mark.parametrize("plant_name", ["qtank", "vdv", "ph"])
def test_engine_symbolic_linearise_and_no_grad_advance(plant_name: str):
    """Verify exact analytical symbolic Jacobians (A, B, C, D) against central finite differences
    on ODE (qtank, vdv) and DAE (ph), and confirm Mech.advance executes strictly under no_grad."""
    P = CORE_PLANTS[plant_name]()
    M = Mech([P], n=1, dtype=torch.float64)
    x0, w0, p0 = P.nominal()
    xs, _, ok = M.steady(w0, p0)
    assert bool(ok.all())
    w_in = (w0 + 0.02 * (M.whi - M.wlo) * (torch.arange(M.nw, dtype=torch.float64)[None] % 2 == 0).double()).clone()
    w_in = torch.minimum(torch.maximum(w_in, M.wlo + 1e-3), M.whi - 1e-3)

    f_val, y_val, A, B, C, D = M.linearise(xs, w_in, p0)
    assert all(torch.isfinite(t).all() for t in (f_val, y_val, A, B, C, D))

    eps = 1e-6
    for j in range(M.nx):
        dx = torch.zeros_like(xs)
        dx[0, j] = eps
        fd_f = (M.f(xs + dx, w_in, p0) - M.f(xs - dx, w_in, p0)) / (2.0 * eps)
        fd_y = (M.y(xs + dx, w_in, p0) - M.y(xs - dx, w_in, p0)) / (2.0 * eps)
        assert torch.allclose(A[:, :, j], fd_f, atol=1e-4, rtol=1e-3)
        assert torch.allclose(C[:, :, j], fd_y, atol=1e-4, rtol=1e-3)
    for j in range(M.nw):
        dw = torch.zeros_like(w_in)
        dw[0, j] = eps
        fd_f = (M.f(xs, w_in + dw, p0) - M.f(xs, w_in - dw, p0)) / (2.0 * eps)
        fd_y = (M.y(xs, w_in + dw, p0) - M.y(xs, w_in - dw, p0)) / (2.0 * eps)
        assert torch.allclose(B[:, :, j], fd_f, atol=1e-4, rtol=1e-3)
        assert torch.allclose(D[:, :, j], fd_y, atol=1e-4, rtol=1e-3)

    # Pure no_grad guarantee even when caller passes requires_grad=True tensors
    x_live = xs.clone().requires_grad_(True)
    w_live = w_in.clone().requires_grad_(True)
    x1 = M.advance(x_live, w_live, p0, substeps=2, refresh=True, guard_mode="fixed")
    assert torch.isfinite(x1).all() and not x1.requires_grad


def test_engine_static_guarded_zero_sync_and_accuracy(monkeypatch):
    """Verify static_guarded performs zero .nonzero() / .item() calls and matches adaptive accuracy."""
    for plant_name in ("qtank", "ph", "excstr"):
        P = CORE_PLANTS[plant_name]()
        M_adapt = Mech([P], n=4, dtype=torch.float64, guard_mode="adaptive")
        M_stat = Mech([P], n=4, dtype=torch.float64, guard_mode="static_guarded")
        # Warm up static atol cache once (allowed before step loop)
        M_stat.atol()

        x0, w0, p0 = P.nominal()
        x = x0.expand(4, -1).clone()
        w = w0.expand(4, -1).clone()
        p = p0.expand(4, -1).clone()
        # Drive large varied MV steps across the 4 episodes
        mv_idx = [i for i, q in enumerate(P.ws) if q["kind"] == "mv"]
        for e in range(4):
            frac = (e - 1.5) * 0.12
            for j in mv_idx:
                w[e, j] = min(max(w[e, j] + frac * (P.ws[j]["hi"] - P.ws[j]["lo"]), P.ws[j]["lo"]), P.ws[j]["hi"])

        x_ad = M_adapt.advance(x, w, p, guard_mode="adaptive")

        # Forbid Tensor.nonzero and Tensor.item during static_guarded advance
        orig_nonzero = torch.Tensor.nonzero
        orig_item = torch.Tensor.item
        sync_calls = []

        def _forbid_nonzero(self, *args, **kwargs):
            sync_calls.append("nonzero")
            return orig_nonzero(self, *args, **kwargs)

        def _forbid_item(self, *args, **kwargs):
            sync_calls.append("item")
            return orig_item(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "nonzero", _forbid_nonzero)
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        try:
            x_st = M_stat.advance(x, w, p, guard_mode="static_guarded")
        finally:
            monkeypatch.setattr(torch.Tensor, "nonzero", orig_nonzero)
            monkeypatch.setattr(torch.Tensor, "item", orig_item)

        assert sync_calls == [], f"{plant_name} static_guarded performed host-sync ops: {sync_calls}"
        _, oband = M_adapt.atol()
        dy_bands = ((M_adapt.y(x_st, w, p) - M_adapt.y(x_ad, w, p)).abs() / oband).nan_to_num(0.0).amax().item()
        assert dy_bands < 1.0, f"{plant_name} static_guarded diverged from adaptive by {dy_bands:.3f} bands"


# ==============================================================================
# 4. Core: Stateless PRNG, full forward physics, hard MV clamp, autocast,
#          PhysicsState, NaN/Inf fail, FaultSpec all 6 kinds
# ==============================================================================
def test_stateless_prng_determinism_and_counterfactual_step_pure():
    z1 = randn_stateless(42, 7, (8, 16), dtype=torch.float64)
    z2 = randn_stateless(42, 7, (8, 16), dtype=torch.float64)
    z3 = randn_stateless(42, 8, (8, 16), dtype=torch.float64)
    assert torch.equal(z1, z2)
    assert not torch.equal(z1, z3)
    assert torch.isfinite(z1).all()

    u1 = rand_stateless(99, 0, (10000,), dtype=torch.float32)
    assert float(u1.min()) >= 0.0 and float(u1.max()) < 1.0
    assert abs(float(u1.mean()) - 0.5) < 0.02

    # Per-episode seed invariance to batch size
    seeds = torch.tensor([111, 222, 333], dtype=torch.int64)
    full = randn_stateless(seeds, 5, (3, 10))
    single = randn_stateless(seeds[1:2], 5, (1, 10))
    assert torch.equal(full[1:2], single)

    # Rng construction determinism
    r1, r2 = Rng(777), Rng(777)
    assert torch.equal(r1.normal(4, 5), r2.normal(4, 5))

    # Counterfactual step_pure: same (batch, state, k) -> exact same noise, no state mutation
    batch = make_test_batch(n=2, seed=2026)
    st0 = reset(batch)
    st0_snap = st0.clone()
    a1 = torch.zeros(2, 2)
    a2 = torch.full((2, 2), 0.5)
    s1a, o1a = step_pure(batch, st0, a1, k=0)
    s2, _ = step_pure(batch, st0, a2, k=0)
    s1b, o1b = step_pure(batch, st0, a1, k=0)
    assert torch.equal(st0.y, st0_snap.y) and torch.equal(st0.u, st0_snap.u)
    assert torch.equal(s1a.y, s1b.y) and torch.equal(o1a.loss, o1b.loss)
    assert not torch.equal(s1a.u, s2.u)


def test_linear_kernel_full_physics_and_curves():
    """Verify full forward physics across all 4 output curves, fractional delay,
    regularized valve flow, integrable zone CV, periodic/pulse disturbances, per-seg bias, and tgt_ramp."""
    batch = make_test_batch(
        n=2,
        ncv=4,
        nmv=2,
        nd=1,
        nq=1,
        nseg=2,
        dmax=12,
        dtype=torch.float64,
        warp=1.0,
        dead_val=2.3,
        integrable_zone=True,
        curve_kinds=[CURVE_MONOTONE, CURVE_ASYMMETRIC_EXP, CURVE_GAIN_REVERSAL, CURVE_PH_SIGMOID],
        periodic=True,
        tgt_ramp_val=6,
        seg_bias=True,
        gam_val=1.6,
        fs_val=0.0,
        fd_val=0.0,
        u0_val=0.35,
    )
    st = reset(batch, calm=True)
    a_seq = torch.tensor(
        [
            [[0.2, -0.15], [-0.1, 0.25]],
            [[0.1, 0.2], [0.15, -0.2]],
            [[-0.2, 0.1], [0.05, 0.1]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    for k in range(3):
        st, out = step(batch, st, a_seq[k], k=k, calm=True)
        assert torch.isfinite(out.loss).all() and not out.loss.requires_grad and not st.u.requires_grad

    # Closed-form inverses and derivatives of valve_flow and all 4 output curves
    u_pts = torch.linspace(0.0, 1.0, 9, dtype=torch.float64)
    for g in (0.5, 1.0, 2.2):
        gam = torch.full_like(u_pts, g)
        q = valve_flow(u_pts, gam, torch.ones_like(u_pts))
        assert torch.allclose(q[0], torch.tensor(0.0, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(q[-1], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(valve_flow_inv(q, gam), u_pts, atol=1e-11)

    v_pts = torch.tensor([[0.25, 0.72, 0.65, 0.40]], dtype=torch.float64)
    ck = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    wa = torch.tensor([[0.3, 2.2, 2.5, 10.0]], dtype=torch.float64)
    wb = torch.tensor([[0.5, 0.5, 0.40, 0.50]], dtype=torch.float64)
    wc = torch.tensor([[0.0, 0.0, 0.20, 0.12]], dtype=torch.float64)
    y_pts = apply_output_curve(v_pts, wa, ck, wb, wc)
    v_rec, ok_rec = output_curve_inv(y_pts, wa, ck, wb, wc, branch=torch.ones_like(v_pts))
    assert bool(ok_rec.all()) and torch.allclose(v_rec, v_pts, atol=1e-10)
    # Gain reversal changes sign across v* = wb
    hp_lo = output_curve_deriv(torch.tensor([[0.2]]), torch.tensor([[2.5]]), torch.tensor([[2]]), torch.tensor([[0.5]]), torch.tensor([[0.2]]))
    hp_hi = output_curve_deriv(torch.tensor([[0.8]]), torch.tensor([[2.5]]), torch.tensor([[2]]), torch.tensor([[0.5]]), torch.tensor([[0.2]]))
    assert float(hp_lo) < 0.0 and float(hp_hi) > 0.0


def test_hard_mv_limits_and_no_grad_contract():
    """Verify MV bounds clamp cleanly and step() produces pure no_grad tensors."""
    batch_hi = make_test_batch(n=1, ncv=2, nmv=1, nd=0, nq=0, u0_val=0.95, ulo_val=0.05, uhi_val=0.95, slew_val=0.1)
    st_hi = reset(batch_hi, calm=True)
    a_up = torch.tensor([[0.5]], requires_grad=True)
    st1, out1 = step(batch_hi, st_hi, a_up, k=0, calm=True)
    assert math.isclose(float(st1.u.item()), 0.95, abs_tol=1e-6)
    assert not st1.u.requires_grad and not out1.loss.requires_grad

    batch_lo = make_test_batch(n=1, ncv=2, nmv=1, nd=0, nq=0, u0_val=0.05, ulo_val=0.05, uhi_val=0.95, slew_val=0.1)
    st_lo = reset(batch_lo, calm=True)
    st2, out2 = step(batch_lo, st_lo, torch.tensor([[-0.5]]), k=0, calm=True)
    assert math.isclose(float(st2.u.item()), 0.05, abs_tol=1e-6)
    assert not st2.u.requires_grad and not out2.loss.requires_grad


def test_fp32_autocast_guard():
    batch = make_test_batch(n=2, dtype=torch.float32)
    st = reset(batch, calm=True)
    a_fp32 = torch.tensor([[0.2, -0.3], [-0.1, 0.4]], dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        a_bf16 = a_fp32.to(torch.bfloat16)
        st1, out1 = step(batch, st, a_bf16, k=0, calm=True)
    assert st1.u.dtype == torch.float32
    assert st1.v.dtype == torch.float32
    assert st1.buf.dtype == torch.float32
    assert out1.loss.dtype == torch.float32
    assert torch.isfinite(out1.loss).all() and not out1.loss.requires_grad


def test_nan_inf_action_sets_fail_and_lfail():
    batch = make_test_batch(n=3, nmv=2, dtype=torch.float32)
    st = reset(batch, calm=True)
    a = torch.tensor([[float("nan"), 0.0], [float("inf"), -0.1], [0.2, -0.2]], dtype=torch.float32)
    st1, out = step(batch, st, a, k=0, calm=True)
    assert out.fail.tolist() == [True, True, False]
    assert st1.fail.tolist() == [True, True, False]
    assert float(out.loss[0]) == L_FAIL and float(out.cost[0]) == L_FAIL
    assert float(out.loss[1]) == L_FAIL and float(out.cost[1]) == L_FAIL
    assert math.isfinite(float(out.loss[2])) and float(out.loss[2]) < L_FAIL


def test_physics_state_delay_buffer_and_mech():
    # Linear batch: PhysicsState exposes delay_buffer and linear_modes cleanly under no_grad
    batch = make_test_batch(n=2, dead_val=3.0, dtype=torch.float32)
    st = reset(batch, calm=True)
    a0 = torch.tensor([[0.2, -0.1], [0.1, 0.2]], dtype=torch.float32)
    a1 = torch.zeros(2, 2, dtype=torch.float32)
    st, _ = step(batch, st, a0, k=0, calm=True)
    st, _ = step(batch, st, a1, k=1, calm=True)
    ps = extract_physics_state(batch, st, k=2)
    assert not bool(ps.is_mech.any())
    assert not ps.delay_buffer.requires_grad
    assert ps.linear_modes is not None and all(torch.isfinite(m).all() for m in ps.linear_modes)
    assert torch.isfinite(ps.delay_buffer).all()

    # Mechanistic batch: PhysicsState exposes mech_x cleanly under no_grad
    mb = make_mech_batch("qtank", n=2, dtype=torch.float64)
    mst = reset(mb, calm=True)
    ma0 = torch.tensor([[0.25, -0.25], [-0.1, 0.2]], dtype=torch.float64)
    mst1, _ = step(mb, mst, ma0, k=0, guard_mode="fixed", calm=True)
    mps = extract_physics_state(mb, mst1, k=1)
    assert bool(mps.is_mech.all())
    assert mps.mech_x is not None and torch.isfinite(mps.mech_x).all() and not mps.mech_x.requires_grad


def test_process_batch_helpers_and_slot_permutation_step():
    rperm = torch.tensor([[3, 1, 0, 2], [2, 0, 3, 1]])
    mperm = torch.tensor([[1, 0], [1, 0]])
    batch = make_test_batch(n=2, ncv=4, nmv=2, nseg=2, row_perm=rperm, mv_perm=mperm)
    assert not hasattr(batch, "Fr")  # zero teacher overhead
    spec = batch.public_spec(units="normalized", unpaired=False, episode=0)
    assert isinstance(spec, PublicSpec) and spec.permuted

    # pin_memory (including CPU-only no-accelerator fallback), to, freeze_at, resume
    import hflash.core.types as _htypes

    pinned = batch.pin_memory()
    orig_has_acc = _htypes._has_pin_accelerator
    try:
        _htypes._has_pin_accelerator = lambda: False
        cpu_only_pinned = batch.pin_memory()
        assert cpu_only_pinned.P.device.type == "cpu"
    finally:
        _htypes._has_pin_accelerator = orig_has_acc
    moved = pinned.to("cpu", torch.float64)
    assert moved.dtype == torch.float64
    frozen = batch.freeze_at(k=5)
    assert frozen.nseg == 1

    st0 = reset(batch, calm=True)
    obs0 = observe(batch, st0, k=0, units="normalized", unpaired=False)
    assert set(obs0.keys()) == set(OBS_KEYS_V3)
    assert obs0["cv_lo_active"].shape == obs0["cv_lo"].shape
    assert obs0["cv_hi_active"].shape == obs0["cv_hi"].shape
    assert set(observe(batch, st0, k=0, obs_version="v2").keys()) == set(OBS_KEYS_V2)
    assert set(observe(batch, st0, k=0, obs_version="v1").keys()) == set(OBS_KEYS)
    # Action in permuted frame [mv1_move, mv0_move] = [0.5, -0.2] -> canonical mv0 gets -0.2, mv1 gets +0.5
    a_pub = torch.tensor([[0.5, -0.2], [0.5, -0.2]])
    st1, _ = step(batch, st0, a_pub, k=0, calm=True)
    du = st1.u - st0.u
    assert float(du[0, 0]) < 0.0 and float(du[0, 1]) > 0.0

    # resume resets failed episode cleanly
    st_bad = st1.replace(fail=torch.tensor([True, False]))
    st_res = resume(batch, st_bad, calm=True)
    assert st_res.fail.tolist() == [False, False]
    assert torch.allclose(st_res.u[0], batch.start["u"][0])
    assert torch.allclose(st_res.u[1], st1.u[1])

    # resume ALSO resets tripped-only episode (fail=False, tripped=True) cleanly!
    st_trip = st1.replace(fail=torch.tensor([False, False]), tripped=torch.tensor([True, False]))
    st_res_t = resume(batch, st_trip, calm=True)
    assert st_res_t.tripped.tolist() == [False, False]
    assert st_res_t.fail.tolist() == [False, False]
    assert torch.allclose(st_res_t.u[0], batch.start["u"][0])
    assert torch.allclose(st_res_t.u[1], st1.u[1])


def test_48x20_loss_row_averaging_and_trip_charges_lfail():
    """Verify per-row Huber loss averaging keeps 48x20 well below L_FAIL and trip immediately charges L_FAIL."""
    from hflash.bench.loss import step_huber_loss

    # 1. 48x20 batch with all active rows deviated by 4 bands -> single-step loss must stay << L_FAIL (500.0)
    b48 = make_test_batch(n=2, ncv=48, nmv=20, nd=4, nq=4, nseg=1, dead_val=0.0, dtype=torch.float64)
    # Mark rows 20..43 as zone rows too (total 44 active process rows: 20 tracked + 24 zone)
    b48.c["zon"][:, 20:44] = 1.0
    b48.c["prc"] = (b48.c["trk"] + b48.c["zon"]).clamp_max(1.0)
    b48.c["rowm"] = (b48.c["prc"] + b48.c["dvr"]).clamp_max(1.0)
    # Shift target by 4 bands on tracked rows and set zone limits 4 bands away from y=0.5
    t0 = b48.task(torch.zeros(2, dtype=torch.long))
    t0_mod = {k: v.clone() for k, v in t0.items()}
    t0_mod["tgt"] = t0["tgt"] + 4.0 * b48.c["bandf"] * b48.c["trk"]
    t0_mod["rtgt"] = t0_mod["tgt"].clone()
    t0_mod["hi"] = torch.where(b48.c["zon"] > 0, torch.full_like(t0["hi"], 0.30), t0["hi"])  # 4 bands below 0.5
    b48.T[:, 0, :] = flatten_fields(t0_mod, tuple(b48.tlay.keys()))
    st48 = reset(b48, calm=True)
    # Force yt = 0.5 on active rows by resetting bias so steady-state v == 0.5 at u0
    st48, out48 = step(b48, st48, torch.zeros(2, 20, dtype=torch.float64), k=0, calm=True)
    assert not bool(out48.fail.any()) and not bool(out48.trip.any())
    assert float(out48.loss.max()) < 200.0, f"48x20 4-band deviation saturated L_FAIL: {out48.loss.tolist()}"
    # Exact parity with hflash.bench.loss.step_huber_loss
    mv_m = torch.zeros(2, 20, dtype=torch.float64)
    l_ref = step_huber_loss(
        out48.erc,
        out48.viol,
        mv_m,
        t0_mod["cvw"],
        out48.alo,
        out48.ahi,
        b48.c["rst"],
        trk=b48.c["trk"],
        zon=b48.c["zon"],
    )
    assert torch.allclose(out48.loss, l_ref, atol=1e-10, rtol=1e-10)

    # 2. Mechanistic safety interlock `trip` (with fail=False) immediately charges L_FAIL = 500.0 in out.loss!
    mb = make_mech_batch("excstr", n=2, dtype=torch.float64)
    st_m = reset(mb, calm=True)
    # Push episode 0 reactor temperature state well past excstr trip limit (420 K) while keeping episode 1 nominal
    P_ex = CORE_PLANTS["excstr"]()
    t_idx = [i for i, s in enumerate(P_ex.xs) if s["name"] == "T"][0]
    mx_push = st_m.mx.clone()
    mx_push[0, t_idx] = 435.0
    st_m = st_m.replace(mx=mx_push)
    st_m1, out_m1 = step(mb, st_m, torch.zeros(2, mb.nmv, dtype=torch.float64), k=0, calm=True)
    assert out_m1.trip.tolist() == [True, False]
    assert out_m1.fail.tolist() == [False, False]
    assert st_m1.tripped.tolist() == [True, False]
    assert float(out_m1.loss[0]) == L_FAIL and float(out_m1.cost[0]) == L_FAIL
    assert float(out_m1.loss[1]) < L_FAIL


def test_fault_spec_all_six_kinds_and_compound():
    base = make_test_batch(n=1, ncv=4, nmv=2, nd=1, nq=1, dead_val=0.0, slew_val=0.1, u0_val=0.5)
    act = torch.tensor([[0.8, 0.8]])

    # 0. bad: holds reading & sets cv_known = 0
    f_bad = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="bad", k0=1, dur=3, row_idx=0)
    b_bad = base.with_faults(f_bad)
    st = reset(b_bad, calm=True)
    st, _ = step(b_bad, st, act, k=0, calm=True)
    y_before = st.y[0, 0].clone()
    st, _ = step(b_bad, st, act, k=1, calm=True)
    obs_b = observe(b_bad, st, k=2)
    assert obs_b["cv_known"][0, 0] == 0.0
    assert torch.isclose(st.y[0, 0], y_before)

    # 1. freeze: holds reading with cv_known == 1 (no flag!)
    f_frz = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="freeze", k0=1, dur=4, row_idx=0)
    b_frz = base.with_faults(f_frz)
    st = reset(b_frz, calm=True)
    st, _ = step(b_frz, st, act, k=0, calm=True)
    y_frz = st.y[0, 0].clone()
    for kk in (1, 2, 3):
        st, _ = step(b_frz, st, act, k=kk, calm=True)
        assert torch.isclose(st.y[0, 0], y_frz)
        assert observe(b_frz, st, k=kk + 1)["cv_known"][0, 0] == 1.0
    assert not torch.isclose(st.yt[0, 0], y_frz)  # true value kept moving!

    # 2. drift: linear bias walks to +0.25 over 5 steps, no flag
    f_drf = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="drift", k0=0, dur=5, row_idx=0, param=0.25)
    b_drf = base.with_faults(f_drf)
    st_clean, st_drf = reset(base, calm=True), reset(b_drf, calm=True)
    for kk in range(5):
        st_clean, _ = step(base, st_clean, act, k=kk, calm=True)
        st_drf, _ = step(b_drf, st_drf, act, k=kk, calm=True)
    assert torch.isclose(st_drf.y[0, 0] - st_clean.y[0, 0], torch.tensor(0.25), atol=1e-5)
    assert observe(b_drf, st_drf, k=5)["cv_known"][0, 0] == 1.0

    # 3. stick: valve stem xv does not move while active
    f_stk = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="stick", k0=0, dur=3, mv_idx=0)
    b_stk = base.with_faults(f_stk)
    st = reset(b_stk, calm=True)
    xv0 = st.xv[0, 0].clone()
    st, _ = step(b_stk, st, act, k=0, calm=True)
    assert torch.isclose(st.xv[0, 0], xv0)
    assert st.xv[0, 1] > xv0  # un-faulted MV1 moved normally

    # 4. slew_degrade: scales actual slew to 0.2x, public mv_slew remains nominal
    f_slw = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="slew_degrade", k0=0, dur=3, mv_idx=0, param=0.2)
    b_slw = base.with_faults(f_slw)
    st = reset(b_slw, calm=True)
    obs_nom = observe(b_slw, st, k=0, units="physical")
    assert torch.isclose(obs_nom["mv_slew"][0, 0], torch.tensor(0.1))  # nominal published!
    st1, _ = step(b_slw, st, torch.tensor([[1.0, 1.0]]), k=0, calm=True)
    assert torch.isclose(st1.u[0, 0] - st.u[0, 0], torch.tensor(0.02), atol=1e-6)  # degraded 0.2 * 0.1
    assert torch.isclose(st1.u[0, 1] - st.u[0, 1], torch.tensor(0.10), atol=1e-6)  # normal MV1

    # 5. dropout (flagged & silent)
    f_drp = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="dropout", k0=1, dur=10, row_idx=0, param=1.0, flagged=True)
    b_drp = base.with_faults(f_drp)
    st = reset(b_drp, calm=True)
    st, _ = step(b_drp, st, act, k=0, calm=True)
    y0 = st.y[0, 0].clone()
    st, _ = step(b_drp, st, act, k=1, calm=True)
    assert torch.isclose(st.y[0, 0], y0) and observe(b_drp, st, k=2)["cv_known"][0, 0] == 0.0

    # 6. Compound concurrent 3-slot fault: stick MV0 + slew_degrade MV1 + drift CV1 simultaneously!
    f_comp = FaultSpec.combine(
        [
            FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="stick", k0=0, dur=4, mv_idx=0),
            FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="slew_degrade", k0=0, dur=4, mv_idx=1, param=0.25),
            FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="drift", k0=0, dur=4, row_idx=1, param=-0.4),
        ]
    )
    assert f_comp.n_slots == 3
    b_comp = base.with_faults(f_comp)
    st = reset(b_comp, calm=True)
    st1, _ = step(b_comp, st, torch.tensor([[1.0, 1.0]]), k=0, calm=True)
    assert torch.isclose(st1.xv[0, 0], st.xv[0, 0])  # MV0 stuck
    assert torch.isclose(st1.u[0, 1] - st.u[0, 1], torch.tensor(0.025), atol=1e-6)  # MV1 degraded 0.25x
    assert st1.y[0, 1] < st1.yt[0, 1] - 0.05  # CV1 drifting negative


# ==============================================================================
# 5. Plant suites (24 core MIT + 6 contrib) & literature safety interlocks
# ==============================================================================
def test_plant_suites_inventory_and_license_notices():
    assert len(CORE_PLANTS) == 24
    assert len(CONTRIB_PLANTS) == 6
    assert set(CORE_PLANTS).isdisjoint(set(CONTRIB_PLANTS))
    assert set(CORE_META.keys()) == set(CORE_PLANTS.keys())
    assert set(CONTRIB_META.keys()) == set(CONTRIB_PLANTS.keys())
    for name, meta in CORE_META.items():
        assert meta["license"] == "MIT", name
    for name, meta in CONTRIB_META.items():
        mod = importlib.import_module(str(meta["module"]))
        assert hasattr(mod, "LICENSE_NOTICE") and len(mod.LICENSE_NOTICE) > 40, name


def test_all_30_plants_build_and_evaluate():
    for suite in (CORE_PLANTS, CONTRIB_PLANTS):
        for name, factory in suite.items():
            P = factory()
            assert isinstance(P, Plant) and P.nx > 0 and P.ny > 0, name
            M = Mech([P], n=1, dtype=torch.float64)
            x, w, p = P.nominal()
            f = M.f(x, w, p)
            y = M.y(x, w, p)
            assert torch.isfinite(f).all(), f"{name}: non-finite nominal rhs"
            assert torch.isfinite(y).all(), f"{name}: non-finite nominal y"


@pytest.mark.parametrize(
    "name,w_extreme,p_extreme,max_steps",
    [
        ("excstr", [375.0, 60.0, 1.1, 360.0], [0.8, 1.15], 30),
        ("boiler", [1.0, 0.0, 0.0, 1.1, 0.8], None, 20),
        ("boiler2", [160.0, 20.0, 0.2, 265.0], None, 25),
        ("comp", [18.0, 1.0, 278.0, 1.03], [1.08, 1.0, 1.0, 1.0], 20),
        ("amm", [0.08, 0.32, 0.30, 215.0, 60.0, 262.0, 0.065], [1.1, 1.1, 1.0], 35),
        ("btcol", [0.0, 1.0, 0.0, 120.0, 0.0, None, None, None], None, 15),
        ("meoh", [0.0, 1.0, 0.0, 240.0, 0.0, None, None, None], None, 15),
        ("debut", [0.0, 1.0, 0.0, 600.0, 0.0, None, None, None], None, 15),
    ],
)
def test_high_risk_plant_interlocks_zero_false_trip_and_runaway_trip(name, w_extreme, p_extreme, max_steps):
    P = CORE_PLANTS[name]()
    M = Mech([P], n=1, dtype=torch.float64)
    assert M.trips, f"{name} must declare trip= safety interlocks"
    x, w, p = P.nominal()
    # Nominal operation: zero false trips over 10 decisions
    xn = x.clone()
    assert not bool(M.tripped(M.y(xn, w, p)).item()), f"{name} tripped at nominal x0!"
    for _ in range(10):
        xn = M.advance(xn, w, p)
        assert not bool(M.tripped(M.y(xn, w, p)).item()), f"{name} false-tripped during nominal operation!"

    # Runaway push to extremes: interlock must trigger
    we = w.clone()
    for j, val in enumerate(w_extreme):
        if val is not None:
            we[0, j] = val
    pe = p.clone()
    if p_extreme is not None:
        for j, val in enumerate(p_extreme):
            pe[0, j] = val
    xe = x.clone()
    tripped = False
    for _ in range(max_steps):
        xe = M.advance(xe, we, pe)
        ye = M.y(xe, we, pe)
        if bool(M.tripped(ye).item()):
            tripped = True
            break
    assert tripped, f"{name} interlock failed to trip under runaway push within {max_steps} steps"


def test_expr_diff_deterministic_plant_fingerprint_across_hash_seeds():
    """Compiled symbolic tables and SHA-1 plant_fingerprint must be invariant to PYTHONHASHSEED."""
    code = (
        "from hflash.plants.core_suite import CORE_PLANTS; "
        "from hflash.plants.mech_builder import plant_fingerprint; "
        "print(plant_fingerprint(CORE_PLANTS['bsm1']()))"
    )
    fps = []
    for hseed in ("1", "42", "99991"):
        env = dict(__import__("os").environ, PYTHONHASHSEED=hseed)
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
        fps.append(proc.stdout.strip())
    assert len(set(fps)) == 1, f"Non-deterministic bsm1 plant_fingerprint across PYTHONHASHSEED: {fps}"


def test_mech_u0_startup_perturbation_never_trips_hold():
    """Off-equilibrium k=0 MV perturbations in build_mech must never cause unavoidable Hold startup trips."""
    from hflash.plants.mech_builder import build_mech

    batch = build_mech(4, seed=505_001, plants=("fccu",), dims=(12, 5, 2, 2), device="cpu")
    st = reset(batch, calm=True)
    zero_a = torch.zeros(batch.n, batch.nmv, dtype=batch.dtype)
    for k in range(16):
        st, out = step(batch, st, zero_a, k, guard_mode="adaptive", calm=True, unpermute=True)
        assert not bool(out.trip.any()), f"Hold tripped on fccu at startup step k={k}"
        assert not bool(out.fail.any()), f"Hold failed on fccu at startup step k={k}"


def test_select_units_bit_exact_linear_and_mech():
    """ProcessBatch.select_units must reproduce full-batch trajectories bit-for-bit."""
    from hflash.plants import prior
    from hflash.plants.mech_builder import build_mech

    b_lin = prior.build(8, seed=12345, dims="12x5", device="cpu")
    picks = [1, 5, 6]
    b_sub = b_lin.select_units(picks)
    st_f, st_s = reset(b_lin), reset(b_sub)
    for k in range(12):
        a_f = torch.full((b_lin.n, b_lin.nmv), 0.15 * ((-1) ** k), dtype=b_lin.dtype)
        a_s = a_f[picks]
        st_f, out_f = step(b_lin, st_f, a_f, k, guard_mode="adaptive", unpermute=True)
        st_s, out_s = step(b_sub, st_s, a_s, k, guard_mode="adaptive", unpermute=True)
        assert torch.allclose(out_f.loss[picks], out_s.loss, atol=1e-6, rtol=1e-6)
        assert torch.allclose(st_f.yt[picks], st_s.yt, atol=1e-6, rtol=1e-6)

    b_m = build_mech(6, seed=23456, plants=("boiler", "wo"), dims=(12, 5, 2, 2), device="cpu")
    mpicks = [1, 4]
    b_ms = b_m.select_units(mpicks)
    assert b_ms.meta["plant_names"] == [b_m.meta["plant_names"][i] for i in mpicks]
    st_mf, st_ms = reset(b_m), reset(b_ms)
    for k in range(8):
        a_f = torch.zeros(b_m.n, b_m.nmv, dtype=b_m.dtype)
        a_s = a_f[mpicks]
        st_mf, out_mf = step(b_m, st_mf, a_f, k, guard_mode="adaptive", unpermute=True)
        st_ms, out_ms = step(b_ms, st_ms, a_s, k, guard_mode="adaptive", unpermute=True)
        assert torch.allclose(out_mf.loss[mpicks], out_ms.loss, atol=1e-6, rtol=1e-6)


def test_mech_industrial_drift_anchored_gain_and_freeze_roundtrip(tmp_path):
    """Industrial-drift mech suites carry operating-point-anchored mv_gain + din_shift and round-trip via freeze_mech."""
    from hflash.bench.suites import build_suite_batches
    from hflash.plants.mech_builder import freeze_mech, thaw_mech

    b0 = build_suite_batches("mech-heldout", n_units=2, n_windows=1, seed=505_001, device="cpu")[0]
    assert "mv_gain" in b0.lay and "din_shift" in b0.lay
    assert "u_anchor" in b0.c and "q_anchor" in b0.c
    p_end = b0.params(torch.full((b0.n,), b0.nseg - 1, dtype=torch.long))
    assert float((p_end["mv_gain"] - 1.0).abs().max().item()) > 0.25

    pack = freeze_mech([b0], tmp_path / "mech_drift.npz")
    b1 = thaw_mech(pack, device="cpu")[0]
    st0, st1 = reset(b0), reset(b1)
    for k in range(10):
        a = torch.full((b0.n, b0.nmv), 0.1 * ((-1) ** k), dtype=b0.dtype)
        st0, out0 = step(b0, st0, a, k, guard_mode="adaptive", unpermute=True)
        st1, out1 = step(b1, st1, a, k, guard_mode="adaptive", unpermute=True)
        assert torch.allclose(out0.loss, out1.loss, atol=1e-6, rtol=1e-6)
        assert torch.allclose(st0.yt, st1.yt, atol=1e-6, rtol=1e-6)


def test_plant_fingerprint_order_independent():
    """Calling table('lin') before table('fj') must not mutate Graph node IDs or plant_fingerprint()."""
    from hflash.plants.mech_builder import plant_fingerprint

    build_bsm1 = CORE_PLANTS["bsm1"]
    p_fresh = build_bsm1()
    p_after_lin = build_bsm1()
    p_after_lin.table("lin")
    assert plant_fingerprint(p_fresh) == plant_fingerprint(p_after_lin)


def test_core_engine_bugfixes_and_fast_modes(monkeypatch):
    """Regression suite for PR 1 core & engine fixes (nd!=nq, fault compounding/freeze, phys_map slice, DAE safety, fast modes)."""
    from hflash.envs import VecEnv
    from hflash.plants.mech_builder import build_mech

    # 1. nd != nq (nd=2, nq=0 and nd=1, nq=3) must not crash or disable DV rows
    b_asym = make_test_batch(n=2, ncv=4, nmv=2, nd=2, nq=0, dead_val=0.0, slew_val=0.1, u0_val=0.5)
    st_a = reset(b_asym, calm=True)
    st_a1, out_a1 = step(b_asym, st_a, torch.zeros(2, 2), k=0, calm=True)
    assert torch.isfinite(out_a1.loss).all() and torch.isfinite(st_a1.yt).all()

    # 2. Concurrent FAULT_DRIFT + FAULT_DROPOUT must NOT compound drift quadratically; FAULT_BAD dur=1 must fire!
    base = make_test_batch(n=1, ncv=4, nmv=2, nd=1, nq=1, dead_val=0.0, slew_val=0.1, u0_val=0.5)
    f_combo = FaultSpec.combine(
        [
            FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="drift", k0=0, dur=4, row_idx=0, param=0.4),
            FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="dropout", k0=0, dur=4, row_idx=0, param=1.0, flagged=True),
        ]
    )
    b_combo = base.with_faults(f_combo)
    st_c = reset(b_combo, calm=True)
    y0_val = float(st_c.y[0, 0].item())
    for kk in range(4):
        st_c, _ = step(b_combo, st_c, torch.zeros(1, 2), k=kk, calm=True)
    # At k=3 (4th step), drift = 0.4 linearly (NOT 0.1 + 0.2 + 0.3 + 0.4 = 1.0!)
    assert abs(float(st_c.y[0, 0].item()) - (y0_val + 0.4)) < 1e-4

    # FAULT_BAD with dur=1 must fire for exactly 1 tick and heal on next tick
    f_b1 = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="bad", k0=1, dur=1, row_idx=0)
    b_b1 = base.with_faults(f_b1)
    st_b = reset(b_b1, calm=True)
    st_b, _ = step(b_b1, st_b, torch.zeros(1, 2), k=0, calm=True)
    assert observe(b_b1, st_b, k=1)["cv_known"][0, 0] == 1.0
    st_b, _ = step(b_b1, st_b, torch.zeros(1, 2), k=1, calm=True)
    assert observe(b_b1, st_b, k=2)["cv_known"][0, 0] == 0.0
    st_b, _ = step(b_b1, st_b, torch.zeros(1, 2), k=2, calm=True)
    assert observe(b_b1, st_b, k=3)["cv_known"][0, 0] == 1.0

    # FaultSpec.freeze_at preserves active FAULT_DRIFT causal bias (not reset to 0!)
    f_drf = FaultSpec.from_single(batch_size=1, ncv=4, nmv=2, kind="drift", k0=0, dur=4, row_idx=0, param=0.4)
    b_drf_fz = base.with_faults(f_drf).freeze_at(1)  # causal frac at k=1 is (1+1)/4 = 0.5 -> bias +0.2
    st_f0, st_fz = reset(base, calm=True), reset(b_drf_fz, calm=True)
    st_f0, _ = step(base, st_f0, torch.zeros(1, 2), k=5, calm=True)
    st_fz, _ = step(b_drf_fz, st_fz, torch.zeros(1, 2), k=5, calm=True)
    assert abs(float((st_fz.y[0, 0] - st_f0.y[0, 0]).item()) - 0.2) < 1e-4

    # 3. select_units slices meta['phys_map'] cleanly so physical observe() works on subsets
    b_m = build_mech(4, seed=9991, plants=("qtank", "ph"), dims=(12, 5, 2, 2), device="cpu")
    b_ms = b_m.select_units([1, 3])
    st_ms = reset(b_ms, calm=True)
    obs_phys = observe(b_ms, st_ms, k=0, units="physical")
    assert obs_phys["cv_value"].shape == (2, 12) and torch.isfinite(obs_phys["cv_value"]).all()

    # 4. Mech guard_mode='fixed' zero-sync fast path & 'adaptive_fast' parity & discrete O(log S)
    P_bsm = CORE_PLANTS["bsm1"]()
    M_bsm = Mech([P_bsm], n=1, dtype=torch.float64)
    x0, w0, p0 = P_bsm.nominal()
    _, _, A, B, _, _ = M_bsm.linearise(x0, w0, p0)
    Phi_fast, Gam_fast = M_bsm.discrete(A, B)
    assert torch.isfinite(Phi_fast).all() and torch.isfinite(Gam_fast).all()
    # Compare against naive 1-substep composition S=48
    Ph1, Gh1 = M_bsm.discrete(A, B, substeps=1)
    h_s = (M_bsm.h / M_bsm.substeps)[:, None, None]
    eye = torch.eye(M_bsm.nx, dtype=torch.float64)[None]
    W_ref = torch.linalg.inv(torch.diag_embed(M_bsm.mass) - (1.0 + 1.0 / math.sqrt(2.0)) * h_s * A)
    Pr, Qr = W_ref @ (h_s * A), W_ref @ (h_s * B)
    Tr = 2.0 * eye + 0.5 * Pr - W_ref @ torch.diag_embed(M_bsm.mass)
    Ph_s, Gh_s = eye + Tr @ Pr, Tr @ Qr
    Phi_ref, Gam_ref = Ph_s, Gh_s
    for _ in range(M_bsm.substeps - 1):
        Phi_ref, Gam_ref = Ph_s @ Phi_ref, Ph_s @ Gam_ref + Gh_s
    assert torch.allclose(Phi_fast, Phi_ref, atol=1e-10, rtol=1e-10)
    assert torch.allclose(Gam_fast, Gam_ref, atol=1e-10, rtol=1e-10)

    # DAE singular-Jacobian safety on ph: must not raise LinAlgError
    P_ph = CORE_PLANTS["ph"]()
    M_ph = Mech([P_ph], n=2, dtype=torch.float64, guard_mode="fixed")
    xp, wp, pp = P_ph.nominal()
    xp2 = xp.expand(2, -1).clone()
    xp2[0] = float("nan")
    x_safe = M_ph.advance(xp2, wp.expand(2, -1), pp.expand(2, -1), guard_mode="fixed")
    assert torch.isfinite(x_safe[1]).all()

    # 5. VecEnv info masks match permuted obs masks
    env = VecEnv("standard_v2", num_envs=4, seed=77, permute_slots=True, tensors=True)
    obs_v, info_v = env.reset()
    assert torch.equal(info_v["mv_mask"], obs_v["mv_mask"] > 0)
    assert torch.equal(info_v["cv_mask"], obs_v["cv_mask"] > 0)
    obs_v1, _, _, _, info_v1 = env.step(torch.zeros(4, env.nmv))
    assert torch.equal(info_v1["mv_mask"], obs_v1["mv_mask"] > 0)
    assert torch.equal(info_v1["cv_mask"], obs_v1["cv_mask"] > 0)
