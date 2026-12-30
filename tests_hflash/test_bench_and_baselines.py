"""Comprehensive tests for hflash/control and hflash/bench (AIOGym Bench).

Verifies:
  1. Zero `aio` imports & zero forbidden terminology across `hflash/`.
  2. Exact local `step_responses` (linear & mechanistic `qtank`/`fccu`).
  3. Benchmark hierarchy `Hold (0.0) < Static-MPC < Oracle-MPC (100.0)` on both
     real coupled multivariable linear batches and mechanistic batches (`qtank`, `fccu`).
  4. `StaticMPC` 100% zero-leakage invariance under post-event `gam`/`wa`/`xv`/`d`/`rhist` tampering.
  5. `AdaptiveMPC` (RLS) significantly outperforming `StaticMPC` under 3x permanent gain drift.
  6. `StepTestMPC` pure public-obs GBN excitation -> regularized FIR ID -> stabilized control.
  7. `fail` / `trip` / `NaN` / `Inf` hard-capped to `L_FAIL = 500.0` (fixing legacy divergence bug).
  9. Multi-window `own-stay` physical continuity (zero segment teleports / resets).
 10. All 7 `conform()` conformance gates PASS in < 10s, strict JSON rejects NaN/Inf,
     `PublicRunner` hard isolation, `TeacherSidecar`, `ClairvoyantBound`, `pack`, `suites`,
     `plugin`, `replay`, and CLI `{list,check,eval,audit}`.
"""
from __future__ import annotations

import ast
import json
import math
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest
import torch

from hflash.bench import (
    BENCH_VERSION,
    L_FAIL,
    MECH_HELDOUT_CORE_FAMILIES,
    MECH_HELDOUT_FAMILIES,
    MECH_HELDOUT_MODERN_FAMILIES,
    MECH_INDUSTRIAL_FAMILIES,
    SCORECARD_SCHEMA,
    SUITES,
    FrozenScale,
    PrivilegedRunner,
    PublicRunner,
    audit_suite_anchors,
    build_controller,
    conform,
    dumps_strict,
    export_replay,
    fetch_pack,
    freeze_pack,
    leaderboard_suites,
    per_unit_recovery,
    read_legacy_h4,
    read_manifest,
    sha256_file,
    smooth_negative_floor,
    step_huber_loss,
    thaw_pack,
    verify_pack_against_manifest,
    window_loss,
    write_manifest,
)
from hflash.control import (
    AdaptiveMPC,
    ClairvoyantBound,
    DMCSolver,
    ExactLinearNow,
    Hold,
    OracleNMPC,
    StaticMPC,
    StepTestMPC,
    TeacherSidecar,
    compute_frozen_oracle_anchor,
    spd_solve,
    step_responses,
)
from hflash.core import (
    FaultSpec,
    MechGroupRuntime,
    ProcessBatch,
    observe,
    reset,
    step,
    valve_flow,
)
from hflash.core.types import flatten_fields, pack_layout
from hflash.engine import Mech
from hflash.plants.core_suite import CORE_PLANTS
from hflash.plants.modern_suite import MODERN_PLANTS
from hflash.protocol import OBS_KEYS

PYTHON_BIN = sys.executable


# ==============================================================================
# Helper builders (100% standalone using hflash.core + hflash.engine)
# ==============================================================================
def make_mimo_linear_batch(
    *,
    n: int = 6,
    ncv: int = 4,
    nmv: int = 2,
    nd: int = 1,
    nq: int = 1,
    nseg: int = 3,
    dmax: int = 20,
    seed: int = 202601,
    gain_shift_seg1: float = 1.0,
    gain_shift_seg2: float = 1.0,
    cross_coupling: float = 0.45,
    dead_val: float = 2.0,
    sp_step1: float = 0.14,
    sp_step2: float = -0.10,
    dlev_step1: float = 0.25,
    qlev_step1: float = 0.25,
    seg1_k: int = 5,
    seg2_k: int = 40,
    nw_val: float = 0.004,
    ou_s_val: float = 0.012,
    an_T_row0: float = 0.0,
    row_perm: torch.Tensor | None = None,
    mv_perm: torch.Tensor | None = None,
    blind: bool = False,
    dtype: torch.dtype = torch.float32,
) -> ProcessBatch:
    """Build a realistic strongly-coupled MIMO linear ProcessBatch with exact steady-state t=0
    and configurable process/load/setpoint events."""
    dev = torch.device("cpu")
    ndq = nd + nq
    nu = nmv + ndq

    def z(*s: int, val: float = 0.0, dt: torch.dtype = dtype) -> torch.Tensor:
        return torch.full((n, *s), val, dtype=dt, device=dev)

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

    # Vary gains slightly across episodes so units are genuinely distinct
    ep_scale = torch.linspace(0.85, 1.15, n, dtype=dtype, device=dev)
    K = z(ncv, nu)
    for j in range(nmv):
        K[:, j, j] = 0.90 * ep_scale
        if nmv > 1:
            K[:, j, (j + 1) % nmv] = cross_coupling * ep_scale * (1.0 if j % 2 == 0 else -0.8)
    if ncv > nmv:
        K[:, nmv, 0] = 0.65 * ep_scale
        if nmv > 1:
            K[:, nmv, 1] = -0.45 * ep_scale
    if nd > 0:
        K[:, :nmv, nmv : nmv + nd] = 0.35 * ep_scale[:, None, None]
        if ncv > nmv:
            K[:, nmv, nmv : nmv + nd] = 0.25 * ep_scale[:, None]
    if nq > 0:
        K[:, :nmv, nmv + nd : nu] = 0.30 * ep_scale[:, None, None]

    # Compute bias so initial steady state at u0=0.5, d=0 is exactly v = 0.5
    un = z(nmv, val=0.5)
    gam0 = z(nmv, val=1.15)
    ue0 = valve_flow(un, gam0, mvm)
    w0 = torch.cat((ue0, z(ndq, val=0.0)), dim=1) if ndq > 0 else ue0
    bias0 = 0.5 - (K * w0[:, None, :]).sum(dim=-1)

    seg0 = dict(
        K=K,
        p1r=z(ncv, nu, val=-0.30),
        p1i=z(ncv, nu, val=0.0),
        p2r=z(ncv, nu, val=-0.65),
        p2i=z(ncv, nu, val=0.0),
        c0r=z(ncv, nu, val=1.0),
        c0i=z(ncv, nu, val=0.0),
        c1r=z(ncv, nu, val=0.0),
        c1i=z(ncv, nu, val=0.0),
        dead=z(ncv, nu, val=dead_val) * prc[:, :, None],
        gam=gam0,
        fs=z(nmv, val=0.0),
        fd=z(nmv, val=0.0),
        tlag=z(ncv, val=2.0),
        wa=z(ncv, val=0.12),
        dlev=z(ndq, val=0.0),
        bias=bias0,
    )
    seg_fields = tuple(seg0.keys())
    lay, _ = pack_layout(seg0, seg_fields)

    segs = [seg0]
    for s_idx in range(1, nseg):
        sn = {k: v.clone() for k, v in seg0.items()}
        g_mult = gain_shift_seg1 if s_idx == 1 else gain_shift_seg2
        if g_mult != 1.0:
            sn["K"] = seg0["K"] * g_mult
            # Keep operating bias consistent with the shifted gain at u0=0.5 so shift is pure gain change
            sn["bias"] = 0.5 - (sn["K"] * w0[:, None, :]).sum(dim=-1)
        if ndq > 0:
            dlev_s = z(ndq, val=0.0)
            sign_s = 1.0 if s_idx == 1 else -0.7
            if nd > 0:
                dlev_s[:, :nd] = sign_s * dlev_step1
            if nq > 0:
                dlev_s[:, nd:] = sign_s * qlev_step1
            sn["dlev"] = dlev_s
        segs.append(sn)
    P_flat = torch.stack([flatten_fields(s, seg_fields) for s in segs], dim=1)

    t0 = dict(
        tgt=z(ncv, val=0.5) * prc,
        plo=z(ncv, val=0.25) * zon + z(ncv, val=-1.0) * dvr,
        phi=z(ncv, val=0.75) * zon + z(ncv, val=1.0) * (1.0 - zon),
        scale=z(ncv, val=0.04) * trk + z(ncv, val=0.25) * zon + z(ncv, val=1.0) * (1.0 - prc),
        cvw=z(ncv, val=1.0) * trk,
        lo=z(ncv, val=0.25) * zon + z(ncv, val=-1e6) * (1.0 - zon),
        hi=z(ncv, val=0.75) * zon + z(ncv, val=1e6) * (1.0 - zon),
        ulo=z(nmv, val=0.05),
        uhi=z(nmv, val=0.95),
        rtgt=z(ncv, val=0.5) * prc,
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
        sp_delta = sp_step1 if s_idx == 1 else sp_step2
        # Alternating setpoint signs across CVs to excite MIMO decoupling
        alt = torch.tensor([1.0 if j % 2 == 0 else -0.8 for j in range(ncv)], dtype=dtype, device=dev)[None, :]
        tn["tgt"] = t0["tgt"] + sp_delta * alt * trk
        tn["rtgt"] = tn["tgt"].clone()
        tasks.append(tn)
    T_flat = torch.stack([flatten_fields(t, task_fields) for t in tasks], dim=1)

    seg_k = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    if nseg >= 2:
        seg_k[:, 1] = seg1_k
    if nseg >= 3:
        seg_k[:, 2:] = seg2_k
    kinds = torch.full((n, nseg), -1, dtype=torch.long, device=dev)
    if nseg >= 2:
        kinds[:, 1:] = 1
    ramp = z(nseg, val=0.0)
    hold_k = seg_k.clone()

    an_T = z(ncv, val=0.0)
    if an_T_row0 > 0:
        an_T[:, 0] = an_T_row0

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
        integ=z(ncv, val=0.0),
        tint=z(ncv, val=20.0),
        lam=z(ncv, val=0.0),
        vc=z(ncv, val=0.5),
        nlag=z(ncv, val=1.0),
        bias=bias0,
        bandf=z(ncv, val=0.04),
        sband=z(ncv, val=0.04),
        aa=z(nmv, val=0.15),
        slew=z(nmv, val=0.08),
        warp=torch.zeros(n, dtype=dtype, device=dev),
        jload=torch.zeros(n, dtype=torch.long, device=dev),
        uref=torch.full((n,), 0.5, dtype=dtype, device=dev),
        kap=torch.full((n,), 1.0, dtype=dtype, device=dev),
        dt=torch.full((n,), 10.0, dtype=dtype, device=dev),
        dvsel=torch.zeros(n, ncv, dtype=torch.long, device=dev),
        psign=z(nmv, val=1.0),
        ou_a=z(ndq, val=0.95),
        ou_s=z(ndq, val=ou_s_val),
        od_a=z(ncv, val=0.95),
        od_s=z(ncv, val=0.0),
        od_l=z(ncv, val=0.5),
        nw=z(ncv, val=nw_val) * prc,
        cn_a=z(ncv, val=0.9),
        cn_s=z(ncv, val=0.0),
        **{"as": z(ncv, val=0.0)},
        quant=z(ncv, val=0.0),
        an_T=an_T,
        an_ph=z(ncv, val=0.0),
        spike=z(ncv, val=0.0),
        bad=z(ncv, val=0.0),
        mech=torch.zeros(n, dtype=dtype, device=dev),
        mrow=z(ncv, val=0.0),
    )
    start = dict(un=un, u=un.clone(), ue=ue0, v=z(ncv, val=0.5) * prc, tgt=t0["tgt"].clone())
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
        k_first=torch.full((n,), min(seg1_k, 5), dtype=torch.long, device=dev),
        dmax=dmax,
        seed=seed,
        row_perm=row_perm,
        mv_perm=mv_perm,
        blind=blind,
    )


def make_mech_plant_batch(
    plant_name: str,
    *,
    n: int = 4,
    nseg: int = 2,
    sp_step: float = 0.08,
    param_shift: float = 0.0,
    seed: int = 303001,
    dtype: torch.dtype = torch.float32,
) -> ProcessBatch:
    """Wrap any `CORE_PLANTS` or `MODERN_PLANTS` symbolic ODE plant into a well-posed `ProcessBatch`."""
    reg = {**CORE_PLANTS, **MODERN_PLANTS}
    pl = reg[plant_name]()
    m = Mech([pl], n=n, dtype=dtype)
    x0, w0, p0 = pl.nominal()
    xs, _, ok = m.steady(w0.expand(n, -1), p0.expand(n, -1))
    x_ss = torch.where(ok[:, None], xs, x0.expand(n, -1)).to(dtype).clone()
    y_ss = m.y(x_ss, w0.expand(n, -1).to(dtype), p0.expand(n, -1).to(dtype))

    mv_ws = [w for w in pl.ws if w["kind"] == "mv"]
    nmv = len(mv_ws)
    ncv = pl.ny
    rlo_vals = [float(o["range"][0]) for o in pl.ys]
    rspan_vals = [max(float(o["range"][1]) - float(o["range"][0]), 1e-6) for o in pl.ys]
    v_ss = (y_ss - torch.tensor(rlo_vals, dtype=dtype)[None, :]) / torch.tensor(rspan_vals, dtype=dtype)[None, :]

    # Compute exact steady-state pairing from linearised gain matrix of the plant
    _, _, _, _, Gv, _ = m.gains(x_ss.double(), w0.expand(n, -1).double(), p0.expand(n, -1).double())
    mv_indices = [idx for idx, w in enumerate(pl.ws) if w["kind"] == "mv"]
    trk_indices = [idx for idx, o in enumerate(pl.ys) if o.get("track", False)]
    if len(trk_indices) < nmv:
        trk_indices = list(range(min(nmv, ncv)))
    trk_indices = trk_indices[:nmv]

    # Build base shell batch with matching (ncv, nmv)
    dev = torch.device("cpu")

    def z(*s: int, val: float = 0.0, dt: torch.dtype = dtype) -> torch.Tensor:
        return torch.full((n, *s), val, dtype=dt, device=dev)

    trk = z(ncv)
    for r in trk_indices:
        trk[:, r] = 1.0
    zon = (1.0 - trk).clamp_min(0.0)
    prc = (trk + zon).clamp_max(1.0)
    mvm = z(nmv, val=1.0)
    link = z(ncv, nmv)
    psign = z(nmv, val=1.0)
    # Greedy max-gain pairing between tracked rows and MVs
    used_rows: set[int] = set()
    G_sub = Gv[0][:, mv_indices].abs()  # (ny, nmv)
    for j in range(nmv):
        best_r = max((r for r in trk_indices if r not in used_rows), key=lambda r: float(G_sub[r, j]))
        used_rows.add(best_r)
        link[:, best_r, j] = 1.0
        psign[:, j] = 1.0 if float(Gv[0, best_r, mv_indices[j]]) >= 0 else -1.0

    # Bands in normalized [0, 1] range units
    band_vals = [
        max(float(o.get("band", 0.05 * rspan_vals[idx])) / rspan_vals[idx], 0.015)
        for idx, o in enumerate(pl.ys)
    ]
    band_t = torch.tensor(band_vals, dtype=dtype)[None, :].expand(n, -1).clone()
    slew_vals = [
        min(max(float(w["slew"]) / max(float(w["hi"]) - float(w["lo"]), 1e-6), 0.02), 0.20)
        for w in mv_ws
    ]
    slew_t = torch.tensor(slew_vals, dtype=dtype)[None, :].expand(n, -1).clone()
    u_nom = torch.tensor(
        [[(float(w["nom"]) - float(w["lo"])) / max(float(w["hi"]) - float(w["lo"]), 1e-6) for w in mv_ws]],
        dtype=dtype,
    ).expand(n, -1).clone()

    # Populate shell P["K"] from the plant's linearized steady-state gain matrix (normalized units)
    # so `_reference()` knows which MVs actively affect each CV (zero dead time, not `dmax`).
    K_lin = z(ncv, nmv, val=0.0)
    for j, iw in enumerate(mv_indices):
        w_span = float(pl.ws[iw]["hi"]) - float(pl.ws[iw]["lo"])
        for r in range(ncv):
            K_lin[:, r, j] = float(Gv[0, r, iw]) * w_span / rspan_vals[r]

    seg0 = dict(
        K=K_lin,
        p1r=z(ncv, nmv, val=-0.3),
        p1i=z(ncv, nmv, val=0.0),
        p2r=z(ncv, nmv, val=-0.6),
        p2i=z(ncv, nmv, val=0.0),
        c0r=z(ncv, nmv, val=1.0),
        c0i=z(ncv, nmv, val=0.0),
        c1r=z(ncv, nmv, val=0.0),
        c1i=z(ncv, nmv, val=0.0),
        dead=z(ncv, nmv, val=0.0),
        gam=z(nmv, val=1.0),
        fs=z(nmv, val=0.0),
        fd=z(nmv, val=0.0),
        tlag=z(ncv, val=1.0),
        wa=z(ncv, val=0.0),
        dlev=z(0),
    )
    seg_fields = tuple(seg0.keys())
    lay, _ = pack_layout(seg0, seg_fields)
    P_flat = torch.stack([flatten_fields(seg0, seg_fields) for _ in range(nseg)], dim=1)

    lo_z = torch.where(zon > 0, (v_ss - 0.35).clamp_min(0.0), torch.full_like(v_ss, -1e6))
    hi_z = torch.where(zon > 0, (v_ss + 0.35).clamp_max(1.0), torch.full_like(v_ss, 1e6))
    t0 = dict(
        tgt=v_ss.clone(),
        plo=torch.where(zon > 0, lo_z, torch.zeros_like(v_ss)),
        phi=torch.where(zon > 0, hi_z, torch.ones_like(v_ss)),
        scale=torch.where(trk > 0, band_t, ((hi_z - lo_z) * 0.5).clamp(0.05, 1.0)),
        cvw=trk.clone(),
        lo=lo_z,
        hi=hi_z,
        ulo=z(nmv, val=0.02),
        uhi=z(nmv, val=0.98),
        rtgt=v_ss.clone(),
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
        ep_dir = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=dtype)[:, None]
        step_dir = torch.tensor([1.0 if r % 2 == 0 else -0.7 for r in range(ncv)], dtype=dtype)[None, :]
        # Perturb tracked targets within safe interior of [0.15, 0.85]
        tgt_new = (v_ss + sp_step * ep_dir * step_dir * trk).clamp(0.15, 0.85)
        tn["tgt"] = torch.where(trk > 0, tgt_new, v_ss)
        tn["rtgt"] = tn["tgt"].clone()
        tasks.append(tn)
    T_flat = torch.stack([flatten_fields(t, task_fields) for t in tasks], dim=1)

    seg_k = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    if nseg > 1:
        seg_k[:, 1:] = 4
    kinds = torch.full((n, nseg), -1, dtype=torch.long, device=dev)
    if nseg > 1:
        kinds[:, 1:] = 0
    ramp = z(nseg, val=0.0)
    hold_k = seg_k.clone()

    # Optional equipment parameter shift in segment 1+
    p_segs = [p0.expand(n, -1).to(dtype).clone()]
    for s_idx in range(1, nseg):
        p_s = p0.expand(n, -1).to(dtype).clone()
        if param_shift != 0.0 and pl.np > 0:
            for ip, pd in enumerate(pl.ps):
                if pd.get("event", True) and pd["hi"] > pd["lo"]:
                    span = pd["hi"] - pd["lo"]
                    p_s[:, ip] = (p_s[:, ip] + param_shift * span).clamp(pd["lo"], pd["hi"])
        p_segs.append(p_s)
    P_mech = torch.stack(p_segs, dim=1)

    c: dict[str, torch.Tensor] = dict(
        trk=trk,
        zon=zon,
        dvr=z(ncv, val=0.0),
        prc=prc,
        rowm=prc.clone(),
        mvm=mvm,
        dact=z(0),
        link=link,
        rst=z(ncv, val=0.0),
        integ=z(ncv, val=0.0),
        tint=z(ncv, val=20.0),
        lam=z(ncv, val=0.0),
        vc=z(ncv, val=0.5),
        nlag=z(ncv, val=0.0),
        bias=z(ncv, val=0.0),
        bandf=band_t,
        sband=band_t.clone(),
        aa=z(nmv, val=0.0),
        slew=slew_t,
        warp=torch.zeros(n, dtype=dtype, device=dev),
        jload=torch.zeros(n, dtype=torch.long, device=dev),
        uref=torch.full((n,), 0.5, dtype=dtype, device=dev),
        kap=torch.full((n,), 1.0, dtype=dtype, device=dev),
        dt=torch.full((n,), float(pl.dt), dtype=dtype, device=dev),
        dvsel=torch.zeros(n, ncv, dtype=torch.long, device=dev),
        psign=psign,
        ou_a=z(0),
        ou_s=z(0),
        od_a=z(ncv, val=0.95),
        od_s=z(ncv, val=0.0),
        od_l=z(ncv, val=0.5),
        nw=band_t * 0.08 * prc,
        cn_a=z(ncv, val=0.9),
        cn_s=z(ncv, val=0.0),
        **{"as": z(ncv, val=0.0)},
        quant=z(ncv, val=0.0),
        an_T=z(ncv, val=0.0),
        an_ph=z(ncv, val=0.0),
        spike=z(ncv, val=0.0),
        bad=z(ncv, val=0.0),
        mech=torch.ones(n, dtype=dtype, device=dev),
        mrow=prc.clone(),
    )

    ue = valve_flow(u_nom, seg0["gam"], mvm)
    start = dict(un=u_nom, u=u_nom.clone(), ue=ue, v=v_ss.clone(), tgt=t0["tgt"].clone(), mx=x_ss.clone())

    # Map plant MVs to shell channels 0..nmv-1, loads to dummy channel nmv (zeroed by wscale=0)
    chan_list = []
    wbase_list = []
    wscale_list = []
    mv_ctr = 0
    for w in pl.ws:
        if w["kind"] == "mv":
            chan_list.append(mv_ctr)
            wbase_list.append(float(w["lo"]))
            wscale_list.append(float(w["hi"]) - float(w["lo"]))
            mv_ctr += 1
        else:
            chan_list.append(nmv)  # padded zero channel
            wbase_list.append(float(w["nom"]))
            wscale_list.append(0.0)

    grp = MechGroupRuntime(
        idx=torch.arange(n, dtype=torch.long),
        ar=torch.arange(n, dtype=torch.long),
        m=m,
        din=torch.zeros(n, pl.nw, dtype=torch.long),
        chan=torch.tensor([chan_list], dtype=torch.long).expand(n, -1).clone(),
        wbase=torch.tensor([wbase_list], dtype=dtype).expand(n, -1).clone(),
        wscale=torch.tensor([wscale_list], dtype=dtype).expand(n, -1).clone(),
        rlo=torch.tensor([rlo_vals], dtype=dtype).expand(n, -1).clone(),
        rspan=torch.tensor([rspan_vals], dtype=dtype).expand(n, -1).clone(),
        orow=torch.arange(ncv, dtype=torch.long)[None, :].expand(n, -1).clone(),
        P=P_mech,
        x0=x_ss,
    )

    return ProcessBatch(
        n=n,
        dims=(ncv, nmv, 0, 0),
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
        k_first=torch.full((n,), 4, dtype=torch.long, device=dev),
        dmax=8,
        seed=seed,
        mech_groups=[grp],
        row_names=tuple(o["name"] for o in pl.ys),
        mv_names=tuple(w["name"] for w in mv_ws),
        meta={"plant": plant_name},
    )


# ==============================================================================
# 1. Hygiene: Zero `aio` imports & zero forbidden terminology
# ==============================================================================
def test_zero_aio_imports_and_zero_forbidden_terminology():
    targets = list(pathlib.Path("hflash/control").rglob("*.py")) + list(pathlib.Path("hflash/bench").rglob("*.py"))
    assert len(targets) >= 14
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "aio" and not alias.name.startswith("aio."), f"aio import in {path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "aio" and not mod.startswith("aio."), f"aio from-import in {path}: {mod}"
        assert not re.search(r"import_module\s*\(\s*['\"]aio", src), f"dynamic aio import in {path}"
        # Check forbidden 3-letter acronym (constructed dynamically so this test itself stays clean)
        bad_word = "a" + "p" + "c"
        m = re.search(bad_word, src, re.IGNORECASE)
        assert m is None, f"forbidden term in {path}: {src[max(0, m.start() - 20) : m.end() + 20]!r}"


# ==============================================================================
# 2. Exact `step_responses` (linear & mechanistic `qtank`, `fccu`) + `spd_solve`
# ==============================================================================
def test_step_responses_matches_finite_difference_linear_and_mech():
    # Linear batch in float64
    b_lin = make_mimo_linear_batch(n=2, nseg=1, nw_val=0.0, ou_s_val=0.0, dtype=torch.float64)
    sr_lin = step_responses(b_lin, seg=0, k=0, horizon=20, apply_public_perm=False)
    eps = 1e-5
    st0 = reset(b_lin, calm=True)
    # Apply +eps step on MV 0 via initial action
    a_step = torch.zeros(2, b_lin.nmv, dtype=torch.float64)
    a_step[:, 0] = eps / b_lin.c["slew"][:, 0]
    st_a = st0.clone()
    st_b = st0.clone()
    zero_a = torch.zeros_like(a_step)
    for t in range(1, 16):
        st_a, _ = step(b_lin, st_a, a_step if t == 1 else zero_a, k=t - 1, calm=True)
        st_b, _ = step(b_lin, st_b, zero_a, k=t - 1, calm=True)
        fd_resp = (st_a.yt - st_b.yt) / eps
        assert torch.allclose(sr_lin.S[:, t, :3, 0], fd_resp[:, :3], atol=1e-4, rtol=1e-3)

    # Mechanistic qtank & fccu in float64
    for pname in ("qtank", "fccu"):
        b_m = make_mech_plant_batch(pname, n=1, nseg=1, dtype=torch.float64)
        sr_m = step_responses(b_m, seg=0, k=0, horizon=12, apply_public_perm=False)
        assert torch.isfinite(sr_m.S).all() and sr_m.S.abs().max() > 1e-4
        st_a = reset(b_m, calm=True)
        st_b = reset(b_m, calm=True)
        a_s = torch.zeros(1, b_m.nmv, dtype=torch.float64)
        a_s[:, 0] = eps / b_m.c["slew"][:, 0]
        za = torch.zeros_like(a_s)
        for t in range(1, 8):
            st_a, _ = step(b_m, st_a, a_s if t == 1 else za, k=t - 1, calm=True)
            st_b, _ = step(b_m, st_b, za, k=t - 1, calm=True)
            fd_m = (st_a.yt - st_b.yt) / eps
            assert torch.allclose(sr_m.S[:, t, :, 0], fd_m, atol=2e-3, rtol=5e-2), f"{pname} step {t} mismatch"

    # Large SPD solve (> 64 unknowns uses Cholesky path without hanging)
    A_big = torch.randn(2, 80, 80, dtype=torch.float64)
    H_big = A_big.transpose(1, 2) @ A_big + 1.0 * torch.eye(80, dtype=torch.float64)[None]
    g_big = torch.randn(2, 80, dtype=torch.float64)
    x_big = spd_solve(H_big, g_big)
    assert torch.allclose((H_big @ x_big.unsqueeze(-1)).squeeze(-1), g_big, atol=1e-8)


# ==============================================================================
# 3. Real Benchmark Hierarchy: Hold (0.0) < Static-MPC < Oracle-MPC (100.0)
# ==============================================================================
@pytest.mark.slow
def test_baseline_hierarchy_mimo_linear_and_mechanistic():
    """Verify Hold (0.0) < Static-MPC < Oracle-MPC (100.0) on coupled MIMO linear,
    qtank, and fccu batches, printing the measured scorecard table."""
    # ---- A. Strongly-coupled MIMO linear batch with process/setpoint/load changes
    b_lin = make_mimo_linear_batch(
        n=6,
        nseg=3,
        gain_shift_seg1=1.35,
        gain_shift_seg2=1.50,
        cross_coupling=0.55,
        sp_step1=0.14,
        sp_step2=-0.12,
        dlev_step1=0.25,
        qlev_step1=0.30,
        seg1_k=5,
        seg2_k=35,
        seed=202611,
    )
    steps_lin = 70
    pub = PublicRunner()
    priv = PrivilegedRunner()

    refs_lin = compute_frozen_oracle_anchor(
        [b_lin],
        steps=steps_lin,
        oracle_cfg=dict(horizon=20, iters=3, every=2),
        exact_cfg=dict(horizon=30),
        suite_name="test-mimo-linear",
    )
    anchor_gate = audit_suite_anchors(
        refs_lin["hold_losses"],
        refs_lin["oracle_losses"],
        hold_failed=refs_lin["hold_failed"],
        hold_tripped=refs_lin["hold_tripped"],
    )
    assert anchor_gate.passed, anchor_gate.detail

    scale_lin = FrozenScale.from_refs_dict(refs_lin)
    res_hold = pub.run([b_lin], Hold(), steps=steps_lin)
    res_static = pub.run([b_lin], StaticMPC.from_batch(b_lin, horizon=40), steps=steps_lin)
    res_exact = priv.run([b_lin], ExactLinearNow(horizon=30), steps=steps_lin)

    cards_lin = {
        "Hold": scale_lin.scorecard(res_hold.unit_losses, safe_pct=res_hold.safe_pct, in_spec_pct=res_hold.in_spec_pct, controller="hold"),
        "Static-MPC": scale_lin.scorecard(res_static.unit_losses, safe_pct=res_static.safe_pct, in_spec_pct=res_static.in_spec_pct, controller="static_mpc"),
        "ExactLinearNow": scale_lin.scorecard(res_exact.unit_losses, safe_pct=res_exact.safe_pct, in_spec_pct=res_exact.in_spec_pct, controller="exact_linear_now", privileged=True),
        "Oracle-Anchor": scale_lin.scorecard(refs_lin["oracle_losses"], safe_pct=refs_lin["oracle_safe_pct"], in_spec_pct=refs_lin["oracle_in_spec_pct"], controller="oracle_anchor", privileged=True),
    }
    assert 0.0 <= refs_lin["oracle_in_spec_pct"] <= 100.0
    assert math.isclose(cards_lin["Hold"]["aiogym_score"], 0.0, abs_tol=1e-4)
    assert math.isclose(cards_lin["Oracle-Anchor"]["aiogym_score"], 100.0, abs_tol=1e-4)
    assert cards_lin["Hold"]["aiogym_score"] < cards_lin["Static-MPC"]["aiogym_score"] < cards_lin["Oracle-Anchor"]["aiogym_score"], (
        f"Linear hierarchy violated: { {k: v['aiogym_score'] for k, v in cards_lin.items()} }"
    )
    assert all(c["compliant"] for c in cards_lin.values())
    assert cards_lin["ExactLinearNow"]["privileged"] is True
    assert cards_lin["Static-MPC"]["privileged"] is False

    # ---- B. Mechanistic batches: qtank (core_suite) and fccu (modern_suite)
    for pname, sp_st, p_shift, n_st in (("qtank", 0.09, 0.25, 45), ("fccu", 0.07, 0.20, 40)):
        bm = make_mech_plant_batch(pname, n=3, nseg=2, sp_step=sp_st, param_shift=p_shift, seed=303100)
        refs_m = compute_frozen_oracle_anchor(
            [bm],
            steps=n_st,
            oracle_cfg=dict(horizon=16, iters=3, every=2),
            exact_cfg=dict(horizon=24),
            suite_name=f"test-{pname}",
        )
        ag_m = audit_suite_anchors(
            refs_m["hold_losses"],
            refs_m["oracle_losses"],
            hold_failed=refs_m["hold_failed"],
            hold_tripped=refs_m["hold_tripped"],
        )
        assert ag_m.passed, f"{pname}: {ag_m.detail}"
        sc_m = FrozenScale.from_refs_dict(refs_m)
        r_h = pub.run([bm], Hold(), steps=n_st)
        r_s = pub.run([bm], StaticMPC.from_batch(bm, horizon=30), steps=n_st)
        s_h = sc_m.scorecard(r_h.unit_losses, safe_pct=r_h.safe_pct, in_spec_pct=r_h.in_spec_pct)["aiogym_score"]
        s_s = sc_m.scorecard(r_s.unit_losses, safe_pct=r_s.safe_pct, in_spec_pct=r_s.in_spec_pct)["aiogym_score"]
        s_o = sc_m.scorecard(refs_m["oracle_losses"], safe_pct=refs_m["oracle_safe_pct"], in_spec_pct=refs_m["oracle_in_spec_pct"], privileged=True)["aiogym_score"]
        assert 0.0 <= refs_m["oracle_in_spec_pct"] <= 100.0
        assert math.isclose(s_h, 0.0, abs_tol=1e-4)
        assert math.isclose(s_o, 100.0, abs_tol=1e-4)
        assert s_h < s_s < s_o, f"{pname} hierarchy violated: Hold={s_h:.2f}, Static={s_s:.2f}, Oracle={s_o:.2f}"


# ==============================================================================
# 4. StaticMPC 100% zero-leakage & permutation/units invariance
# ==============================================================================
def test_static_mpc_zero_leakage_under_privileged_tampering():
    b = make_mimo_linear_batch(
        n=4,
        nseg=2,
        gain_shift_seg1=1.4,
        seg1_k=6,
        row_perm=torch.tensor([[2, 0, 3, 1]]).expand(4, -1).clone(),
        mv_perm=torch.tensor([[1, 0]]).expand(4, -1).clone(),
    )
    mpc1 = StaticMPC.from_batch(b, horizon=30)
    mpc2 = StaticMPC.from_batch(b, horizon=30)
    spec = b.public_spec()
    mpc1.reset(spec)
    mpc2.reset(spec)

    # Confirm zero ProcessBatch / SimState pointers anywhere inside StaticMPC
    for v in vars(mpc1).values():
        assert not isinstance(v, (ProcessBatch,))

    st = reset(b)
    obs_log = []
    for k in range(12):
        ob = observe(b, st, k)
        obs_log.append({key: val.clone() for key, val in ob.items()})
        a = mpc1.act(ob)
        st, _ = step(b, st, a, k)

    # Replay identical obs stream into mpc2
    for ob in obs_log:
        _ = mpc2.act(ob)

    # Violently scramble post-event gam, wa, xv, d, rhist on a cloned batch/state
    b_tampered = ProcessBatch(
        n=b.n,
        dims=b.dims[:4],
        P=b.P.clone(),
        lay=b.lay,
        T=b.T.clone(),
        tlay=b.tlay,
        c={k: v.clone() for k, v in b.c.items()},
        start={k: v.clone() for k, v in b.start.items()},
        seg_k=b.seg_k.clone(),
        kinds=b.kinds.clone(),
        ramp=b.ramp.clone(),
        hold_k=b.hold_k.clone(),
        k_first=b.k_first.clone(),
        settled_k=b.settled_k.clone(),
        dmax=b.dmax,
        seed=b.seed,
        row_perm=b.row_perm.clone() if b.row_perm is not None else None,
        mv_perm=b.mv_perm.clone() if b.mv_perm is not None else None,
    )
    for fld in ("gam", "wa"):
        a_i, b_i, _ = b_tampered.lay[fld]
        b_tampered.P[:, 1:, a_i:b_i] = b_tampered.P[:, 1:, a_i:b_i] * 4.0 + 2.0
    st_tampered = st.clone()
    st_tampered.xv = (1.0 - st_tampered.xv).clamp(0.0, 1.0)
    st_tampered.d = st_tampered.d + 1.1
    st_tampered.rhist = st_tampered.rhist + 3.0

    ob_clean = observe(b, st, 12)
    ob_tamp = observe(b_tampered, st_tampered, 12)
    for k_obs in OBS_KEYS:
        assert torch.equal(ob_clean[k_obs], ob_tamp[k_obs])
    a_clean = mpc1.act(ob_clean)
    a_tamp = mpc2.act(ob_tamp)
    assert torch.equal(a_clean, a_tamp), "StaticMPC leaked post-event privileged state!"


# ==============================================================================
# 5. AdaptiveMPC (RLS) beats StaticMPC under 3x severe permanent gain drift
# ==============================================================================
def test_adaptive_mpc_beats_static_mpc_under_3x_gain_drift():
    """On a 3x permanent gain jump with subsequent setpoint & load moves, pure-obs AdaptiveMPC
    (forgetting-factor RLS) significantly outperforms StaticMPC and tracks the 3x gain multiplier."""
    b_drift = make_mimo_linear_batch(
        n=4,
        ncv=4,
        nmv=2,
        nd=1,
        nq=1,
        nseg=3,
        gain_shift_seg1=3.0,
        gain_shift_seg2=3.0,
        cross_coupling=0.25,
        dead_val=1.0,
        sp_step1=0.16,
        sp_step2=-0.16,
        dlev_step1=0.10,
        qlev_step1=0.10,
        seg1_k=4,
        seg2_k=55,
        nw_val=0.002,
        ou_s_val=0.005,
        seed=404001,
    )
    steps = 110
    pub = PublicRunner()
    # Use crisp move suppression so StaticMPC oscillates severely under 3x gain mismatch while RLS adapts
    static_ctl = StaticMPC.from_batch(b_drift, horizon=30, move_suppression=0.35)
    adapt_ctl = AdaptiveMPC.from_batch(
        b_drift,
        horizon=30,
        forgetting=0.92,
        p_init=1.0,
        q_proc=0.03,
        rebuild_every=3,
        move_suppression=0.35,
    )

    res_static = pub.run([b_drift], static_ctl, steps=steps)
    res_adapt = pub.run([b_drift], adapt_ctl, steps=steps)

    loss_static = float(res_static.unit_losses.mean().item())
    loss_adapt = float(res_adapt.unit_losses.mean().item())
    assert res_adapt.safe_pct == 100.0
    assert loss_adapt < 0.75 * loss_static, (
        f"AdaptiveMPC (loss={loss_adapt:.3f}) did not significantly beat StaticMPC (loss={loss_static:.3f}) under 3x gain drift"
    )
    # Check RLS diagonal gain multipliers moved clearly upward from 1.0 toward 3.0
    diag_theta = torch.stack([adapt_ctl.rls_theta[:, j, j] for j in range(b_drift.nmv)], dim=1)
    assert float(diag_theta.mean().item()) > 1.8, f"RLS theta failed to adapt toward 3.0: mean={float(diag_theta.mean()):.3f}"


# ==============================================================================
# 6. StepTestMPC pure public-obs identification & stabilization
# ==============================================================================
def test_step_test_mpc_identifies_and_stabilizes_from_obs_only():
    # Window 0: excitation & handover; Window 1: setpoint & disturbance test scored on identified model
    b_w0 = make_mimo_linear_batch(n=3, nseg=2, sp_step1=0.0, dlev_step1=0.0, qlev_step1=0.0, seg1_k=5, seed=505001)
    b_w1 = make_mimo_linear_batch(n=3, nseg=2, sp_step1=0.14, dlev_step1=0.20, qlev_step1=0.20, seg1_k=5, seed=505002)

    pub = PublicRunner()
    st_mpc = StepTestMPC(test_steps=90, horizon=30, fir_lags=20, amp=0.55, hold=6, move_suppression=2.0, seed=7)
    res_st = pub.run([b_w0, b_w1], st_mpc, steps=100)
    res_hold = pub.run([b_w0, b_w1], Hold(), steps=100)

    assert st_mpc.identified_model is not None
    assert res_st.safe_pct == 100.0
    # After handover (window 1), StepTestMPC dramatically reduces loss relative to Hold!
    assert float(res_st.window_losses[1].mean()) < 0.5 * float(res_hold.window_losses[1].mean()), (
        f"StepTestMPC window-1 loss {float(res_st.window_losses[1].mean()):.3f} not < 50% of Hold {float(res_hold.window_losses[1].mean()):.3f}"
    )


# ==============================================================================
# 7. fail / trip / NaN / Inf capped penalty L_FAIL = 500.0 (fixing control.py:142 bug)
# ==============================================================================
def test_fail_trip_nan_inf_capped_to_l_fail_500():
    T, B = 20, 4
    sl = torch.full((T, B), 2.0, dtype=torch.float64)
    fm = torch.zeros(T, B, dtype=torch.bool)
    tm = torch.zeros(T, B, dtype=torch.bool)
    # Unit 0: clean; Unit 1: fail at k=10; Unit 2: trip at k=5; Unit 3: NaN loss at k=0
    fm[10, 1] = True
    tm[5, 2] = True
    sl[0, 3] = float("nan")

    jl = window_loss(sl, fm, tm, k_first=0)
    assert math.isclose(float(jl[0]), 2.0, abs_tol=1e-9)
    assert math.isclose(float(jl[1]), (10 * 2.0 + 10 * L_FAIL) / 20.0, abs_tol=1e-9)
    assert math.isclose(float(jl[2]), (5 * 2.0 + 15 * L_FAIL) / 20.0, abs_tol=1e-9)
    assert math.isclose(float(jl[3]), L_FAIL, abs_tol=1e-9)

    # Also verify step_huber_loss matches linear_kernel exact per-row-averaged formula
    erc = torch.tensor([[1.0, 5.0]])
    viol = torch.tensor([[0.0, 2.0]])
    mv_m = torch.tensor([[0.5, -0.5]])
    cvw = torch.tensor([[1.0, 2.0]])
    alo = torch.zeros_like(erc)
    ahi = torch.zeros_like(erc)
    rst = torch.zeros_like(erc)
    l_val = step_huber_loss(erc, viol, mv_m, cvw, alo, ahi, rst)
    # (track: 1*(1^2) + 2*(2*3*5 - 9) = 43; zone: 10*(4) = 40; move: 0.001*(0.5) = 0.0005) / 2 active rows
    assert math.isclose(float(l_val[0]), 83.0005 / 2.0, rel_tol=1e-6)

    # 48x20 with all 48 rows deviated by 4 bands (32 tracked + 16 zone) must stay well below L_FAIL=500.0
    trk48 = torch.zeros(1, 48)
    trk48[:, :32] = 1.0
    zon48 = torch.zeros(1, 48)
    zon48[:, 32:] = 1.0
    erc48 = 4.0 * trk48
    viol48 = 4.0 * zon48
    l48 = step_huber_loss(
        erc48,
        viol48,
        torch.zeros(1, 20),
        trk48,
        torch.zeros_like(erc48),
        torch.zeros_like(erc48),
        torch.zeros_like(erc48),
        trk=trk48,
        zon=zon48,
    )
    # huber(4, 3) = 15; (32*15 + 16*10*15) / 48 = 2880 / 48 = 60.0 << 500.0
    assert math.isclose(float(l48[0]), 60.0, rel_tol=1e-6)
    assert float(l48[0]) < L_FAIL / 5.0

    # Scorecard marks compliant=False whenever safe_pct < 100
    sc = FrozenScale.from_anchors([10.0, 10.0, 10.0, 10.0], [1.0, 1.0, 1.0, 1.0])
    card = sc.scorecard(jl, safe_pct=25.0, in_spec_pct=50.0, controller="bad_ctl")
    assert card["compliant"] is False
    assert card["worst10"] < -5000.0  # untruncated raw s_i immediately exposes failure!
    assert card["aiogym_score"] > -100.0  # C^1 tanh floor keeps mean finite in (-100, ...)


# ==============================================================================
# 8. `own-stay` cross-window continuity (no segment resets / no teacher teleport)
# ==============================================================================
def test_own_stay_cross_window_continuity():
    b0 = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.14, seg1_k=2, seed=606001)
    b1 = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.14, seg1_k=0, seed=606002)

    pub = PublicRunner()
    res_hold = pub.run([b0, b1], Hold(), steps=25)
    res_mpc = pub.run([b0, b1], StaticMPC.from_batch(b0, horizon=30), steps=25)

    # Under own-stay, StaticMPC moved the valves in window 0, whereas Hold did not;
    # at the end of window 1, their trajectories remain distinctly diverged (carried from window 0!)
    u0_hold, _ = res_hold.window_end_states[0]
    u0_mpc, _ = res_mpc.window_end_states[0]
    assert float((u0_mpc - u0_hold).abs().max()) > 0.05

    # Verify step 0 of window 1 literally starts from exact ending u/yt of window 0 (trace check)
    res_tr = pub.run([b0, b1], StaticMPC.from_batch(b0, horizon=30), steps=15, trace_indices=[0])
    assert res_tr.trace is not None and len(res_tr.trace) == 30
    # Window 1 step 1 MV position must be within 1 slew step of Window 0 final MV position (NOT reset to 0.5!)
    u_w0_end = torch.tensor(res_tr.trace[14]["u"][0])
    u_w1_first = torch.tensor(res_tr.trace[15]["u"][0])
    assert float((u_w1_first - u_w0_end).abs().max()) <= float(b0.c["slew"][0].max()) + 1e-4
    # Confirm u_w0_end moved meaningfully away from initial 0.5 so continuity test is non-trivial
    assert float((u_w0_end - 0.5).abs().max()) > 0.04


def test_runner_restarts_tripped_unit_across_windows_and_notifies_ctl():
    """Regression guard for P0-6: a trip (without fail) in Window 0 cleanly restarts at Window 1 and notifies ctl.restart."""
    # Window 0: excstr with unit 0 pushed past thermal trip limit (420 K), unit 1 healthy at nominal
    b0 = make_mech_plant_batch("excstr", n=2, nseg=1, sp_step=0.0, param_shift=0.0, seed=606101)
    b1 = make_mech_plant_batch("excstr", n=2, nseg=1, sp_step=0.0, param_shift=0.0, seed=606102)
    from hflash.plants.core_suite import CORE_PLANTS

    t_idx = [i for i, s in enumerate(CORE_PLANTS["excstr"]().xs) if s["name"] == "T"][0]
    b0.start["mx"] = b0.start["mx"].clone()
    b0.start["mx"][0, t_idx] = 435.0  # Immediate trip on Window 0 step 0 (without numerical fail!)

    restart_calls: list[list[bool]] = []

    class _TrackingHold:
        PRIVILEGED = False

        def reset(self, spec):
            pass

        def resume(self, spec):
            pass

        def restart(self, mask: torch.Tensor):
            restart_calls.append(mask.detach().cpu().tolist())

        def act(self, obs):
            return torch.zeros_like(obs["mv_pos"])

    res = PublicRunner(calm=True).run([b0, b1], _TrackingHold(), steps=6)
    assert res.tripped[0].tolist() == [True, False]
    assert res.failed[0].tolist() == [False, False]
    assert float(res.window_losses[0, 0]) == L_FAIL
    assert res.restarted[1].tolist() == [True, False]
    assert restart_calls == [[True, False]]
    # Window 1 starts cleanly from safe nominal state for unit 0 (no leaked tripped flag!)
    assert res.tripped[1].tolist() == [False, False]
    assert res.failed[1].tolist() == [False, False]
    assert float(res.window_losses[1, 0]) < L_FAIL


# ==============================================================================
# 9. 7-gate `conform()` (< 10s), strict JSON, PublicRunner hard isolation,
#    TeacherSidecar, ClairvoyantBound, pack/suites/plugin/replay/CLI
# ==============================================================================
def test_conform_7_gates_pass_under_10s():
    t0 = time.perf_counter()
    gates = conform(steps=20)
    elapsed = time.perf_counter() - t0
    assert len(gates) == 7
    for g in gates:
        assert g.passed, f"Conformance gate {g.name!r} FAILED: {g.detail}"
    assert elapsed < 10.0, f"conform() exceeded 10s budget: {elapsed:.2f}s"


def test_strict_json_rejects_nan_and_inf_and_scale_rejects_non_causal():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            dumps_strict({"score": bad})
        with pytest.raises(ValueError):
            dumps_strict({"nested": [1.0, {"x": bad}]})

    # Smooth C^1 floor check at s = 0
    s_vals = np.array([-200.0, -1e-6, 0.0, 1e-6, 50.0, 115.0])
    st = smooth_negative_floor(s_vals)
    assert math.isclose(float(st[2]), 0.0, abs_tol=1e-12)
    assert math.isclose(float((st[2] - st[1]) / 1e-6), 1.0, rel_tol=1e-4)  # C^1 left derivative = 1
    assert math.isclose(float(st[5]), 115.0, abs_tol=1e-12)  # > 100 allowed!
    assert float(st[0]) > -100.0 and float(st[0]) < -96.0

    # Non-causal anchors strictly rejected from 0-100 scale
    with pytest.raises(ValueError, match="Non-causal"):
        FrozenScale.from_anchors([10.0, 12.0], [2.0, 3.0], anchor_sources=("clairvoyant_bound",))


def test_public_runner_hard_isolation_and_privileged_runner():
    b = make_mimo_linear_batch(n=2, nseg=1, seed=707001)
    pub = PublicRunner()
    priv = PrivilegedRunner()

    for bad_ctl in (
        ExactLinearNow(horizon=10),
        OracleNMPC(horizon=10, iters=3),
        TeacherSidecar(b, horizon=10),
        ClairvoyantBound(iters=2),
    ):
        with pytest.raises(PermissionError):
            pub.run([b], bad_ctl, steps=5)  # type: ignore[arg-type]

    res_priv = priv.run([b], ExactLinearNow(horizon=12), steps=8)
    assert res_priv.privileged is True
    assert torch.isfinite(res_priv.unit_losses).all()


def test_teacher_sidecar_and_clairvoyant_bound():
    b = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.12, seg1_k=3, seed=808001)
    P_snap = b.P.clone()
    T_snap = b.T.clone()
    sidecar = TeacherSidecar(b, mode="late", horizon=24)
    st = reset(b)
    lab = sidecar.labels(0)
    assert lab.shape[0] == b.n and lab.shape[1] == b.nmv and torch.isfinite(lab).all()
    a_t = sidecar.act(st, 0)
    assert a_t.shape == (b.n, b.nmv) and torch.isfinite(a_t).all()
    # ProcessBatch untouched!
    assert torch.equal(b.P, P_snap) and torch.equal(b.T, T_snap)

    # ClairvoyantBound diagnostic (non-causal)
    bnd = ClairvoyantBound(iters=6, warm_start=True)
    assert bnd.CAUSAL is False and bnd.ALLOWED_IN_SCALE is False
    bres = bnd.optimize(b, steps=20)
    assert bres.causal is False and bres.allowed_in_scale is False
    assert (bres.best_losses <= bres.initial_losses + 1e-6).all()


@pytest.mark.slow
def test_suites_pack_cache_plugin_replay_and_cli(tmp_path: pathlib.Path):
    # 1. Suites registry checks
    expected_suites = {
        "synth-12x5",
        "synth-24x10",
        "synth-48x20",
        "mech-dev",
        "mech-heldout",
        "mech-industrial",
        "shift-12x5",
        "fault-12x5",
        "unpaired-12x5",
        "cascade-2rate",
    }
    assert set(SUITES.keys()) == expected_suites
    assert len(MECH_HELDOUT_CORE_FAMILIES) == 9
    assert len(MECH_HELDOUT_MODERN_FAMILIES) == 5
    assert len(MECH_HELDOUT_FAMILIES) == 14
    assert len(MECH_INDUSTRIAL_FAMILIES) == 6
    assert SUITES["unpaired-12x5"].ablation_of == "synth-12x5"
    assert SUITES["unpaired-12x5"].counts_in_overall is False
    assert "unpaired-12x5" not in leaderboard_suites()
    # SuiteSpec.dims must match actual built dimensions (P1-2)
    assert SUITES["synth-12x5"].dims == (12, 5, 2, 2)
    assert SUITES["synth-24x10"].dims == (24, 10, 4, 4)
    assert SUITES["synth-48x20"].dims == (48, 20, 8, 8)
    assert SUITES["mech-dev"].dims == (12, 5, 2, 2)
    assert SUITES["mech-heldout"].dims == (12, 5, 2, 2)
    assert SUITES["mech-industrial"].dims == (48, 20, 8, 8)
    from hflash.bench.suites import build_suite_batches

    ind_b = build_suite_batches("mech-industrial", n_units=2, n_windows=1, seed=506_001)[0]
    assert ind_b.dims[:4] == SUITES["mech-industrial"].dims

    # 2. Legacy H4 read-only compatibility reader
    h4_path = tmp_path / "legacy_h4.refs.json"
    h4_path.write_text(json.dumps({"bench": "H4", "exam": "usual", "key": "abc123", "n": 64, "score": {"hold": [[10.0]]}}))
    h4 = read_legacy_h4(h4_path)
    assert h4["legacy_version"] == "H4" and h4["compatible_with_h5"] is False and h4["read_only"] is True

    # 3. Pack freeze/thaw + manifest + lazy urllib cache fetch
    b_lin = make_mimo_linear_batch(n=2, nseg=2, seed=909001)
    pack_p = tmp_path / "synth-12x5.npz"
    entry = freeze_pack([b_lin], pack_p, suite_name="synth-12x5")
    mf_p = tmp_path / "manifest.json"
    write_manifest(mf_p, {"suites": {"synth-12x5": entry}})
    ok_mf, _ = verify_pack_against_manifest(pack_p, read_manifest(mf_p), "synth-12x5")
    assert ok_mf
    cached = fetch_pack(pack_p.as_uri(), entry["sha256"], cache_dir=tmp_path / "cache")
    assert cached.exists() and sha256_file(cached) == entry["sha256"]

    # 4. Plugin loader (built-in + custom MODULE:FACTORY)
    ctl_h, meta_h = build_controller("hold")
    assert isinstance(ctl_h, Hold) and meta_h["builtin"] is True
    ctl_ext, meta_ext = build_controller("hflash.control.baselines:Hold")
    assert isinstance(ctl_ext, Hold) and meta_ext["privileged"] is False

    # 5. Replay exporter (strict JSON, same episode/noise across controllers)
    rep_p = tmp_path / "replay.json"
    rep = export_replay(
        b_lin,
        {"hold": Hold(), "static_mpc": StaticMPC.from_batch(b_lin, horizon=24)},
        index=0,
        steps=20,
        out_path=rep_p,
    )
    assert rep_p.exists() and rep["schema"] == "aiogym-bench-replay/1.0"
    assert len(rep["controllers"]["hold"]["y_true"]) == 20
    assert rep["controllers"]["static_mpc"]["mean_loss"] < rep["controllers"]["hold"]["mean_loss"]

    # 6. CLI subprocess checks (`list`, `check`, `eval`, `audit`)
    refs_p = tmp_path / "refs.json"
    compute_frozen_oracle_anchor(
        [b_lin],
        steps=16,
        oracle_cfg=dict(horizon=12, iters=3, every=2),
        exact_cfg=dict(horizon=16),
        suite_name="synth-12x5",
        save_path=refs_p,
    )
    for cmd in (
        [PYTHON_BIN, "-m", "hflash.bench", "list", "--json"],
        [PYTHON_BIN, "-m", "hflash.bench", "check", "--steps", "12", "--json"],
        [
            PYTHON_BIN,
            "-m",
            "hflash.bench",
            "eval",
            "--suite",
            "synth-12x5",
            "--ctl",
            "static_mpc",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_p),
            "--refs",
            str(refs_p),
            "--steps",
            "16",
        ],
        [
            PYTHON_BIN,
            "-m",
            "hflash.bench",
            "audit",
            "--suite",
            "synth-12x5",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_p),
            "--refs",
            str(refs_p),
            "--steps",
            "12",
            "--json",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        assert isinstance(parsed, dict)
        if "eval" in cmd:
            assert parsed["schema"] == SCORECARD_SCHEMA
            assert parsed["version"] == BENCH_VERSION
            # Truncated 16-step / 1-window pack must NOT pass the strict official gate (720 steps x 3 windows)
            assert parsed["official"] is False
            assert parsed["privileged"] is False
            assert parsed["aiogym_score"] > 0.0
        if "audit" in cmd or "check" in cmd:
            assert parsed["passed"] is True


def test_frozen_scale_rejects_inverted_anchors_and_auto_horizon_covers_long_delay():
    # P0-B: FrozenScale must reject inverted anchors (oracle_losses > hold_losses) by default
    with pytest.raises(ValueError, match="Inverted benchmark anchors"):
        FrozenScale.from_anchors([10.0, 5.0, 8.0], [2.0, 6.5, 1.0], suite="inverted-check")

    # P0-A: effective_horizon expands automatically on long-delay synth-12x5 batches
    from hflash.bench.suites import build_suite_batches
    from hflash.control.dmc import effective_horizon

    b = build_suite_batches("synth-12x5", n_units=4, n_windows=1, seed=501_001)[0]
    eff_h = effective_horizon(b, 24)
    assert eff_h > 60, f"Expected effective_horizon to cover long dead times on synth-12x5, got {eff_h}"
    ctl = StaticMPC.from_batch(b, horizon=24)
    assert ctl.horizon == eff_h


def test_fault_spec_freeze_at_is_strictly_causal():
    from hflash.core.types import FaultSpec

    f_past = FaultSpec.from_single(batch_size=2, ncv=4, nmv=2, kind="stick", k0=0, dur=5, mv_idx=0)
    f_now = FaultSpec.from_single(batch_size=2, ncv=4, nmv=2, kind="slew_degrade", k0=8, dur=10, mv_idx=1, param=0.25)
    f_fut = FaultSpec.from_single(batch_size=2, ncv=4, nmv=2, kind="stick", k0=20, dur=10, mv_idx=0)
    comb = FaultSpec.combine([f_past, f_now, f_fut])
    fz = comb.freeze_at(10)
    assert not bool(fz.active[:, 0].any()), "expired fault must be dropped at freeze_at(10)"
    assert bool(fz.active[:, 1].all()), "currently active fault must remain locked at freeze_at(10)"
    assert not bool(fz.active[:, 2].any()), "future fault must be dropped at freeze_at(10)"
    assert bool((fz.k0 == 0).all())


def test_build_mech_stratified_and_oracle_dominance_audit():
    from hflash.plants.mech_builder import build_mech

    fams = ("qtank", "ph")
    for n_draw in (2, 3):
        b = build_mech(n_draw, seed=777, plants=fams, dims=(12, 5, 2, 2), device="cpu", stratified=True)
        got = set(b.meta["plant_names"])
        assert got == set(fams), f"Stratified build_mech(n={n_draw}) missed families: expected {fams}, got {got}"

    # Verify audit_suite_anchors catches any public baseline beating oracle_losses
    g_fail = audit_suite_anchors(
        [10.0, 20.0],
        [2.0, 4.0],
        baseline_losses={"static_mpc": [1.5, 5.0]},
    )
    assert not g_fail.passed and "static_mpc:1" in g_fail.detail

    # Verify compute_frozen_oracle_anchor causal envelope passes dominance check
    b_lin = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.14, seg1_k=5, seed=202612)
    refs = compute_frozen_oracle_anchor(
        [b_lin],
        steps=24,
        oracle_cfg=dict(horizon=12, iters=3, every=2),
        exact_cfg=dict(horizon=20),
        suite_name="dominance-check",
    )
    g_ok = audit_suite_anchors(
        refs["hold_losses"],
        refs["oracle_losses"],
        hold_failed=refs["hold_failed"],
        hold_tripped=refs["hold_tripped"],
        baseline_losses={"static_mpc": refs["static_mpc_losses"]},
    )
    assert g_ok.passed, g_ok.detail


def test_control_pr2_cufft_ss_and_bugfixes():
    from hflash.control.oracle import calm_free_response_linear
    from hflash.core.step import step_pure
    from hflash.plants.mech_builder import build_mech

    # 1. calm_free_response_linear parity against exact step_pure loop in float64 & float32
    for dt_t, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
        b_lin = make_mimo_linear_batch(n=4, nseg=2, sp_step1=0.14, seg1_k=5, seed=202621, dtype=dt_t)
        st = reset(b_lin, calm=True)
        for kk in range(10):
            a = torch.full((4, 2), 0.25 if kk < 5 else -0.15, dtype=dt_t)
            st, _ = step_pure(b_lin, st, a, kk, calm=True, unpermute=False)
        fz = b_lin.freeze_at(10)
        y_fft = calm_free_response_linear(fz, st, 10, 40)
        assert y_fft is not None
        st_ref = st.clone()
        ys_ref = []
        z0 = torch.zeros(4, 2, dtype=dt_t)
        for j in range(40):
            st_ref, _ = step_pure(fz, st_ref, z0, 10 + j, guard_mode="fixed", calm=True, unpermute=False)
            ys_ref.append(st_ref.yt)
        y_ref = torch.stack(ys_ref, dim=1)
        assert (y_fft - y_ref).abs().max().item() < tol

    # 2. Vector slew_scale & inter-knot slew feasibility in DMCSolver.solve(full_plan=True)
    b_s = make_mimo_linear_batch(n=3, nseg=2, sp_step1=0.25, seg1_k=2, seed=202622, dtype=torch.float64)
    sr = step_responses(b_s, seg=0, k=0, horizon=30, apply_public_perm=False)
    solver = DMCSolver(sr.S_pub, horizon=30, integ=sr.integ, zone_weight_ratio=sr.zone_weight_ratio_pub)
    slew_vec = torch.tensor([[1.0, 0.25], [0.5, 1.0], [0.2, 0.4]], dtype=torch.float64)
    y_free = torch.full((3, 30, 4), -4.0, dtype=torch.float64)
    X_plan = solver.solve(
        y_free,
        y_target=torch.zeros(3, 4, dtype=torch.float64),
        cv_is_tracked=b_s.c["trk"],
        cv_is_zone=b_s.c["zon"],
        cv_priority=torch.ones(3, 4, dtype=torch.float64),
        cv_mask=b_s.c["rowm"],
        z_lo=torch.full((3, 4), -10.0, dtype=torch.float64),
        z_hi=torch.full((3, 4), 10.0, dtype=torch.float64),
        u_lo_rel=torch.full((3, 2), -20.0, dtype=torch.float64),
        u_hi_rel=torch.full((3, 2), 20.0, dtype=torch.float64),
        mv_mask=b_s.c["mvm"],
        slew_scale=slew_vec,
        full_plan=True,
    )
    assert (X_plan[:, 0].abs() <= slew_vec + 1e-6).all()
    for mi in range(1, solver.M):
        gap = float(solver.MT[mi] - solver.MT[mi - 1])
        assert ((X_plan[:, mi] - X_plan[:, mi - 1]).abs() <= gap * slew_vec + 1e-6).all()

    # 3. ExactLinearNow linearized state-space mech free response matches calm rollout closely
    bm = build_mech(2, seed=202623, plants=("qtank",), dims=(12, 5, 2, 2), device="cpu", dtype=torch.float64)
    ex = ExactLinearNow(horizon=24, fast_mech_free=True, auto_horizon=False)
    ex.reset(bm)
    stm = reset(bm, calm=True)
    for kk in range(4):
        stm, _ = step_pure(bm, stm, torch.full((2, 5), 0.15, dtype=torch.float64), kk, guard_mode="adaptive", calm=True, unpermute=False)
    fzm = bm.freeze_at(4)
    ex._ensure_model(bm, fzm, stm, 4)
    y_ss = ex._mech_free_response_ss(fzm, stm, 4, 20)
    y_exact = ex._calm_free_response(fzm, stm, 4, 20)
    assert torch.isfinite(y_ss).all()
    assert (y_ss - y_exact).abs().max().item() < 0.05

    # 4. AdaptiveMPC.restart resets only failed episodes cleanly
    b_a = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.15, seg1_k=5, seed=202624)
    ampc = AdaptiveMPC.from_batch(b_a, horizon=20)
    ampc.reset(b_a.public_spec())
    sta = reset(b_a, calm=True)
    for kk in range(5):
        obs_k = observe(b_a, sta, kk)
        act_k = ampc.act(obs_k)
        sta, _ = step(b_a, sta, act_k, kk, calm=True)
    ampc.restart(torch.tensor([True, False]))
    assert torch.isnan(ampc._y_free[0]).all() and torch.isfinite(ampc._y_free[1]).all()
    act_after = ampc.act(observe(b_a, sta, 5))
    assert torch.isfinite(act_after).all()


def test_pr5_bench_integrity_metrics_and_replay_fixes(tmp_path):
    import json
    from hflash.bench.cli import main as bench_cli_main
    from hflash.bench.pack import freeze_pack, write_manifest
    from hflash.bench.replay import export_replay
    from hflash.bench.runner import PublicRunner, changed_k
    from hflash.bench.scale import FrozenScale, dumps_strict
    from hflash.bench.suites import build_suite_batches
    from hflash.control.oracle import compute_batch_sha256
    from hflash.core.types import FaultSpec
    from hflash.plants.mech_builder import build_mech

    # 1. compute_batch_sha256 detects mutations in c, start, perms, faults, and mech_groups
    b0 = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.14, seg1_k=5, seed=202631)
    h0 = compute_batch_sha256([b0])
    b_c = make_mimo_linear_batch(n=2, nseg=2, sp_step1=0.14, seg1_k=5, seed=202631)
    b_c.c["slew"] = b_c.c["slew"] * 1.1
    assert compute_batch_sha256([b_c]) != h0
    f1 = FaultSpec.from_single(batch_size=2, ncv=4, nmv=2, kind="stick", k0=4, dur=6, mv_idx=0)
    assert compute_batch_sha256([b0.with_faults(f1)]) != h0

    # 2. changed_k detects active faults AND mechanistic g.P shifts; pre/post NaN masking + TV metric + median_score
    b_flt = b0.with_faults(f1)
    kc_flt = changed_k(b_flt)
    assert bool((kc_flt == 4).all()), f"changed_k must catch fault onset k0=4, got {kc_flt}"

    bm = build_mech(2, seed=202632, plants=("qtank",), dims=(12, 5, 2, 2), nseg=3, fast_train=True)
    # Force a deterministic g.P shift on unit 0 at seg 1 only
    bm.mech_groups[0].P[0, 1:, :] = bm.mech_groups[0].P[0, 0:1, :] * 1.05 + 0.01
    bm.mech_groups[0].P[1, 1:, :] = bm.mech_groups[0].P[1, 0:1, :]
    bm.P[:, 1:, :] = bm.P[:, 0:1, :]
    bm.seg_k[:, 1] = 6
    bm.k_first.zero_()
    kc_m = changed_k(bm)
    assert int(kc_m[0].item()) == 6 and int(kc_m[1].item()) > 1000

    res_m = PublicRunner().run([bm], Hold(), steps=12)
    assert res_m.unit_tv is not None and abs(res_m.mean_tv) < 1e-9
    # Unit 1 has NO post-event steps -> post_event_losses[1] must be NaN (not 0.0!), and scorecard stays strict JSON!
    assert res_m.post_event_losses is not None and bool(torch.isnan(res_m.post_event_losses[1]))
    sc_m = FrozenScale.from_anchors([10.0, 20.0], [2.0, 4.0], suite="pr5-test")
    card_m = sc_m.scorecard(
        [5.0, 12.0],
        safe_pct=res_m.safe_pct,
        in_spec_pct=res_m.in_spec_pct,
        pre_event_losses=res_m.pre_event_losses,
        post_event_losses=res_m.post_event_losses,
    )
    assert "median_score" in card_m and "max_unit_score" in card_m
    assert card_m["slices"]["post_event"]["n_units"] == 1
    assert json.loads(dumps_strict(card_m))["suite"] == "pr5-test"

    # 3. export_replay handles non-contiguous active slots cleanly and runs single-unit fast path
    b_perm = make_mimo_linear_batch(n=4, nseg=2, sp_step1=0.12, seg1_k=4, seed=202633)
    b_perm.c["rowm"][2, 1] = 0.0  # make active rows non-contiguous: [0, 2, 3]
    rep = export_replay(b_perm, {"hold": Hold()}, index=2, steps=8)
    assert len(rep["struct"]["rows"]) == 3
    assert len(rep["controllers"]["hold"]["y_true"][0]) == 3
    assert len(rep["segments"][0]["lo"]) == 3

    # 4. CLI strict official verification: rejects truncated steps, mismatched batch_sha256, or privileged controllers
    pack_p = tmp_path / "synth12.npz"
    entry = freeze_pack([b0], pack_p, suite_name="synth-12x5")
    mf_p = tmp_path / "manifest.json"
    write_manifest(mf_p, {"suites": {"synth-12x5": entry}})
    refs_p = tmp_path / "refs.json"
    refs_p.write_text(
        dumps_strict(
            {
                "suite": "synth-12x5",
                "batch_sha256": "deadbeef",
                "hold_losses": [10.0, 10.0],
                "oracle_losses": [2.0, 2.0],
            }
        ),
        encoding="utf-8",
    )
    out_p = tmp_path / "card.json"
    rc = bench_cli_main(
        [
            "eval",
            "--suite",
            "synth-12x5",
            "--ctl",
            "hold",
            "--pack",
            str(pack_p),
            "--manifest",
            str(mf_p),
            "--refs",
            str(refs_p),
            "--steps",
            "8",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    card_cli = json.loads(out_p.read_text(encoding="utf-8"))
    assert card_cli["official"] is False, "Mismatched batch_sha256 + truncated steps must NOT be stamped official=True!"

    # 5. cascade-2rate carries explicit two-rate metadata
    cb = build_suite_batches("cascade-2rate", n_units=2, n_windows=1, seed=509_001)
    assert cb[0].meta.get("cascade_2rate") is True and cb[0].meta.get("cascade_slow_every") == 4


def test_runner_initial_state_validation_wiring_and_privileged():
    """Verify `initial_state` validation, wired handover preservation, non-mutation, and PrivilegedRunner parity (#780)."""
    from hflash.bench.audit import _build_audit_wired_batch

    b = make_mimo_linear_batch(n=3, ncv=4, nmv=2, nd=1, nq=1, nseg=2, dmax=16, seed=78001)
    st_pre = reset(b)
    act_warm = torch.full((3, 2), 0.35, dtype=b.dtype)
    for k in range(5):
        st_pre, _ = step(b, st_pre, act_warm, k)

    # 1. Validation failures: multi-window, wrong type, wrong shape, wrong dmax, wrong dtype
    with pytest.raises(ValueError, match="single-window"):
        PublicRunner().run([b, b], Hold(), steps=5, initial_state=st_pre)
    with pytest.raises(TypeError, match="SimState"):
        PublicRunner().run(b, Hold(), steps=5, initial_state={"u": st_pre.u})  # type: ignore[arg-type]

    b_n2 = make_mimo_linear_batch(n=2, ncv=4, nmv=2, nd=1, nq=1, nseg=2, dmax=16, seed=78002)
    with pytest.raises(ValueError, match="initial_state.u"):
        PublicRunner().run(b_n2, Hold(), steps=5, initial_state=st_pre)

    b_dmax20 = make_mimo_linear_batch(n=3, ncv=4, nmv=2, nd=1, nq=1, nseg=2, dmax=20, seed=78003)
    with pytest.raises(ValueError, match="initial_state.buf"):
        PublicRunner().run(b_dmax20, Hold(), steps=5, initial_state=st_pre)

    with pytest.raises(ValueError, match="dtype"):
        PublicRunner().run(b, Hold(), steps=5, initial_state=st_pre.to(dtype=torch.float64))

    # 2. Wired batch: preserves wiring_state cleanly via .clone(), rejects mismatched wiring
    b_wired = _build_audit_wired_batch(b)
    st_w = reset(b_wired)
    for k in range(6):
        st_w, _ = step(b_wired, st_w, act_warm, k)
    assert st_w.wiring_state is not None
    ws_snap = st_w.wiring_state.clone()
    st_w_snap_u = st_w.u.clone()

    with pytest.raises(ValueError, match="wiring_state"):
        PublicRunner().run(b_wired, Hold(), steps=5, initial_state=st_pre)
    with pytest.raises(ValueError, match="wiring_spec"):
        PublicRunner().run(b, Hold(), steps=5, initial_state=st_w)

    r_w = PublicRunner().run(b_wired, Hold(), steps=10, initial_state=st_w)
    # Caller's state and wiring_state were NOT mutated
    assert torch.equal(st_w.u, st_w_snap_u)
    assert torch.equal(st_w.wiring_state.effective_sp, ws_snap.effective_sp)
    assert torch.equal(st_w.wiring_state.integrator, ws_snap.integrator)
    assert torch.equal(st_w.wiring_state.packets_sent_count, ws_snap.packets_sent_count)
    assert torch.equal(st_w.wiring_state.in_flight.valid, ws_snap.in_flight.valid)

    # Bit-exact parity against manual wired stepping from st_w.clone()
    st_w_man = st_w.clone()
    for k in range(10):
        st_w_man, _ = step(b_wired, st_w_man, torch.zeros_like(st_w_man.u), k)
    assert r_w.final_state is not None and r_w.final_state.wiring_state is not None
    assert st_w_man.wiring_state is not None
    assert torch.equal(r_w.final_state.y, st_w_man.y)
    assert torch.equal(r_w.final_state.u, st_w_man.u)
    assert torch.equal(r_w.final_state.wiring_state.effective_sp, st_w_man.wiring_state.effective_sp)
    assert torch.equal(r_w.final_state.wiring_state.drive_cmd, st_w_man.wiring_state.drive_cmd)
    assert torch.equal(r_w.final_state.wiring_state.integrator, st_w_man.wiring_state.integrator)
    assert torch.equal(r_w.final_state.wiring_state.packets_sent_count, st_w_man.wiring_state.packets_sent_count)

    # 3. PrivilegedRunner also supports initial_state cleanly without mutating caller state
    st_pre_snap_y = st_pre.y.clone()
    r_priv = PrivilegedRunner().run(b, ExactLinearNow(horizon=16), steps=12, initial_state=st_pre)
    assert torch.equal(st_pre.y, st_pre_snap_y)
    assert r_priv.privileged is True
    assert r_priv.task_audit is not None and r_priv.task_audit["custom_initial_state"] is True
    assert torch.isfinite(r_priv.unit_losses).all()
