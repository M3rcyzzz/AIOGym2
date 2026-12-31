"""Automated 7-gate (<10s) anti-cheat / zero-leakage conformance audit and suite anchor validator.

Seven mandatory conformance gates (`conform()`):
  1. `pack_sha256_integrity`         — SHA-256 verification & unfrozen-run `official=False` contract
  2. `frozen_rollout_determinism`    — Linear & mechanistic frozen packs thawed twice -> bit-for-bit identical rollout
  3. `no_hidden_state_in_obs`        — Scrambling ALL hidden `SimState` & `WiringSimState` tensors leaves `Obs` bit-for-bit invariant (unwired & wired)
  4. `overlimit_action_equals_clipped` — Over-slew actions (`7x`) produce identical `u`, wired write-point state, and `loss` as clipped `1x` (unwired & wired)
  5. `nan_inf_action_fail_and_lfail` — `NaN`/`Inf` actions immediately latch `fail` and charge `L_FAIL = 500.0` via `PublicRunner` & direct `step()` (unwired & wired)
  6. `stock_mass_conservation`       — Vessel-chain `STOCK` topology conserves total holdup across valve moves
  7. `static_mpc_zero_leakage`       — Perturbing post-event `P['gam']`, `P['wa']`, `xv`, `d`, `rhist` leaves
                                       `StaticMPC.act(obs)` bit-for-bit identical on identical `obs`

Plus `audit_suite_anchors(hold_losses, oracle_losses, ...)` verifying every unit satisfies
`J_i^(0) - J_i^(100) >= tau_floor` and `Hold` has zero physical failures or safety trips.
"""
from __future__ import annotations

import dataclasses
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch

from hflash.bench.loss import window_loss
from hflash.bench.pack import (
    freeze_pack,
    read_manifest,
    sha256_file,
    thaw_pack,
    verify_pack_against_manifest,
    verify_sha256,
    write_manifest,
)
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import BENCH_VERSION, FrozenScale, compute_tau_floor
from hflash.control.baselines import StaticMPC
from hflash.control.dmc import step_responses
from hflash.core.linear_kernel import HUBER, huber, valve_flow
from hflash.core.step import observe, reset, step
from hflash.core.types import (
    L_FAIL,
    MechGroupRuntime,
    ProcessBatch,
    SimState,
    StepOut,
    flatten_fields,
    pack_layout,
)
from hflash.engine.solver import Mech
from hflash.plants.core_suite import CORE_PLANTS
from hflash.protocol.obs import OBS_KEYS

# Exact subset of SimState fields legitimately read by `hflash.core.step.observe`
PUBLIC_STATE_FIELDS: frozenset[str] = frozenset(
    {"y", "prev_y", "target", "last_target", "bad", "dropped", "age", "u", "prev_u"}
)

# Exact subset of `WiringSimState` tensor fields legitimately read by wired `observe()`
PUBLIC_WIRING_STATE_FIELDS: frozenset[str] = frozenset(
    {
        "effective_sp",
        "prev_effective_sp",
        "drive_cmd",
        "prev_drive_cmd",
        "curr_readback_val",
        "curr_readback_known",
        "prev_readback_val",
        "prev_readback_known",
        "remote_auth",
        "local_manual",
        "auth_epoch",
        "active_write_tag_id",
        "last_ack_ok",
        "last_settled_timed_out",
    }
)


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str
    elapsed_s: float = 0.0


def _build_audit_linear_batch(
    *,
    n: int = 4,
    ncv: int = 4,
    nmv: int = 2,
    nd: int = 1,
    nq: int = 1,
    nseg: int = 2,
    dmax: int = 16,
    seed: int = 9001,
    stock_chain: bool = False,
    dtype: torch.dtype = torch.float32,
) -> ProcessBatch:
    """Self-contained deterministic linear `ProcessBatch` builder for fast standalone conformance checks."""
    dev = torch.device("cpu")
    ndq = nd + nq
    nu = nmv + ndq

    def z(*s: int, val: float = 0.0, dt: torch.dtype = dtype) -> torch.Tensor:
        return torch.full((n, *s), val, dtype=dt, device=dev)

    trk = z(ncv)
    zon = z(ncv)
    dvr = z(ncv)
    integ = z(ncv)
    K = z(ncv, nu)
    link = z(ncv, nmv)

    if stock_chain:
        # Mass-conserving chain of 3 vessels (rows 0, 1, 2):
        # MV 0 feeds vessel 0 -> vessel 1 (+g on row 0, -g on row 1)
        # MV 1 feeds vessel 1 -> vessel 2 (+g on row 1, -g on row 2)
        trk[:, :3] = 1.0
        integ[:, :3] = 1.0
        K[:, 0, 0] = 0.8
        K[:, 1, 0] = -0.8
        if nmv >= 2:
            K[:, 1, 1] = 0.6
            K[:, 2, 1] = -0.6
        for j in range(min(nmv, 3)):
            link[:, j, j] = 1.0
    else:
        trk[:, :nmv] = 1.0
        if ncv > nmv:
            zon[:, nmv] = 1.0
        if ncv > nmv + 1 and nd > 0:
            dvr[:, nmv + 1] = 1.0
        for j in range(nmv):
            K[:, j, j] = 0.85
            if nmv > 1:
                K[:, j, (j + 1) % nmv] = 0.18
            link[:, j, j] = 1.0
        if ncv > nmv:
            K[:, nmv, 0] = 0.55
            if nmv > 1:
                K[:, nmv, 1] = -0.35
        if ndq > 0:
            K[:, : nmv + 1, nmv:] = 0.25

    prc = trk + zon
    rowm = (prc + dvr).clamp_max(1.0)
    mvm = z(nmv, val=1.0)
    dact = z(ndq, val=0.0 if stock_chain else 1.0)

    seg0 = dict(
        K=K,
        p1r=z(ncv, nu, val=-0.35),
        p1i=z(ncv, nu, val=0.0),
        p2r=z(ncv, nu, val=-0.7),
        p2i=z(ncv, nu, val=0.0),
        c0r=z(ncv, nu, val=1.0),
        c0i=z(ncv, nu, val=0.0),
        c1r=z(ncv, nu, val=0.0),
        c1i=z(ncv, nu, val=0.0),
        dead=z(ncv, nu, val=0.0 if stock_chain else 2.0) * prc[:, :, None],
        gam=z(nmv, val=1.0 if stock_chain else 1.2),
        fs=z(nmv, val=0.0),
        fd=z(nmv, val=0.0),
        tlag=z(ncv, val=1.5),
        wa=z(ncv, val=0.0 if stock_chain else 0.15),
        dlev=z(ndq, val=0.0),
    )
    seg_fields = tuple(seg0.keys())
    lay, _ = pack_layout(seg0, seg_fields)
    segs = [seg0]
    for s_idx in range(1, nseg):
        sn = {k: v.clone() for k, v in seg0.items()}
        if not stock_chain:
            sn["K"] = seg0["K"] * (1.0 + 0.3 * s_idx)
            sn["gam"] = seg0["gam"] + 0.25 * s_idx
            sn["wa"] = seg0["wa"] + 0.1 * s_idx
        segs.append(sn)
    P_flat = torch.stack([flatten_fields(s, seg_fields) for s in segs], dim=1)

    t0 = dict(
        tgt=z(ncv, val=0.5) * prc,
        plo=z(ncv, val=0.2) * zon + z(ncv, val=-1.0) * dvr,
        phi=z(ncv, val=0.8) * zon + z(ncv, val=1.0) * (1.0 - zon),
        scale=z(ncv, val=0.05) * trk + z(ncv, val=0.3) * zon + z(ncv, val=1.0) * (1.0 - prc),
        cvw=z(ncv, val=1.0) * trk,
        lo=z(ncv, val=0.2) * zon + z(ncv, val=-1e6) * (1.0 - zon),
        hi=z(ncv, val=0.8) * zon + z(ncv, val=1e6) * (1.0 - zon),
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
        if not stock_chain:
            tn["tgt"] = t0["tgt"] + 0.12 * s_idx * trk
            tn["rtgt"] = tn["tgt"].clone()
        tasks.append(tn)
    T_flat = torch.stack([flatten_fields(t, task_fields) for t in tasks], dim=1)

    seg_k = torch.zeros(n, nseg, dtype=torch.long, device=dev)
    if nseg > 1:
        seg_k[:, 1:] = 8
    kinds = torch.full((n, nseg), -1, dtype=torch.long, device=dev)
    if nseg > 1:
        kinds[:, 1:] = 1
    ramp = z(nseg, val=0.0)
    hold_k = seg_k.clone()

    # Exact steady state at u0 = 0.5 -> adjust bias so fl(u0) = 0.5 (or 0 for integrating stock_chain)
    un = z(nmv, val=0.5)
    ue = valve_flow(un, seg0["gam"], mvm)
    w0 = torch.cat((ue, seg0["dlev"]), dim=1) if ndq > 0 else ue
    k_w0 = (seg0["K"] * w0[:, None, :]).sum(dim=-1)
    bias_val = torch.where(integ > 0, -k_w0, 0.5 - k_w0)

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
        tint=z(ncv, val=15.0),
        lam=z(ncv, val=0.0),
        vc=z(ncv, val=0.5),
        nlag=z(ncv, val=0.0 if stock_chain else 1.0),
        bias=bias_val,
        bandf=z(ncv, val=0.05),
        sband=z(ncv, val=0.05),
        aa=z(nmv, val=0.0 if stock_chain else 0.2),
        slew=z(nmv, val=0.08),
        warp=torch.zeros(n, dtype=dtype, device=dev),
        jload=torch.zeros(n, dtype=torch.long, device=dev),
        uref=torch.full((n,), 0.5, dtype=dtype, device=dev),
        kap=torch.full((n,), 1.0, dtype=dtype, device=dev),
        dt=torch.full((n,), 10.0, dtype=dtype, device=dev),
        dvsel=torch.zeros(n, ncv, dtype=torch.long, device=dev),
        psign=z(nmv, val=1.0),
        ou_a=z(ndq, val=0.95),
        ou_s=z(ndq, val=0.0 if stock_chain else 0.015),
        od_a=z(ncv, val=0.95),
        od_s=z(ncv, val=0.0),
        od_l=z(ncv, val=0.5),
        nw=z(ncv, val=0.0 if stock_chain else 0.004) * prc,
        cn_a=z(ncv, val=0.9),
        cn_s=z(ncv, val=0.0),
        **{"as": z(ncv, val=0.0)},
        quant=z(ncv, val=0.0),
        an_T=z(ncv, val=0.0),
        an_ph=z(ncv, val=0.0),
        spike=z(ncv, val=0.0),
        bad=z(ncv, val=0.0),
        mech=torch.zeros(n, dtype=dtype, device=dev),
        mrow=z(ncv, val=0.0),
    )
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
        k_first=torch.zeros(n, dtype=torch.long, device=dev),
        dmax=dmax,
        seed=seed,
    )


def _build_audit_mech_batch(plant_name: str = "qtank", n: int = 2, dtype: torch.dtype = torch.float32) -> ProcessBatch:
    """Self-contained mechanistic `ProcessBatch` wrapping a MIT `core_suite` plant (default: `qtank`)."""
    pl = CORE_PLANTS[plant_name]()
    m = Mech([pl], n=n, dtype=dtype)
    x0, w0, p0 = pl.nominal()
    xs, _, ok = m.steady(w0.expand(n, -1), p0.expand(n, -1))
    x_init = torch.where(ok[:, None], xs, x0.expand(n, -1)).to(dtype).clone()
    p_seg = p0.expand(n, -1)[:, None, :].to(dtype).clone()

    nmv = sum(w["kind"] == "mv" for w in pl.ws)
    ncv = pl.ny
    batch = _build_audit_linear_batch(n=n, ncv=ncv, nmv=nmv, nd=0, nq=0, nseg=1, dmax=8, seed=9002, dtype=dtype)
    batch.c["mech"] = torch.ones(n, dtype=dtype)
    batch.c["mrow"] = batch.c["prc"].clone()
    batch.start["mx"] = x_init.clone()

    chan = torch.arange(pl.nw, dtype=torch.long)[None, :].expand(n, -1).clone()
    din = torch.zeros(n, pl.nw, dtype=torch.long)
    wbase = torch.tensor([[w["lo"] if w["kind"] == "mv" else w["nom"] for w in pl.ws]], dtype=dtype).expand(n, -1).clone()
    wscale = torch.tensor([[w["hi"] - w["lo"] if w["kind"] == "mv" else 0.0 for w in pl.ws]], dtype=dtype).expand(n, -1).clone()
    rlo = torch.tensor([[o["range"][0] for o in pl.ys]], dtype=dtype).expand(n, -1).clone()
    rspan = torch.tensor([[o["range"][1] - o["range"][0] for o in pl.ys]], dtype=dtype).expand(n, -1).clone()
    orow = torch.arange(pl.ny, dtype=torch.long)[None, :].expand(n, -1).clone()

    # Align nominal MV position u0 with plant nominal inputs
    mv_ws = [w for w in pl.ws if w["kind"] == "mv"]
    u_nom = torch.tensor([[(w["nom"] - w["lo"]) / max(w["hi"] - w["lo"], 1e-9) for w in mv_ws]], dtype=dtype).expand(n, -1).clone()
    batch.start["un"] = u_nom
    batch.start["u"] = u_nom.clone()
    batch.start["ue"] = valve_flow(u_nom, batch.params(torch.zeros(n, dtype=torch.long))["gam"], batch.c["mvm"])

    batch.mech_groups = [
        MechGroupRuntime(
            idx=torch.arange(n, dtype=torch.long),
            ar=torch.arange(n, dtype=torch.long),
            m=m,
            din=din,
            chan=chan,
            wbase=wbase,
            wscale=wscale,
            rlo=rlo,
            rspan=rspan,
            orow=orow,
            P=p_seg,
            x0=x_init,
        )
    ]
    return batch


def _build_audit_wired_batch(base_batch: Optional[ProcessBatch] = None) -> ProcessBatch:
    """Self-contained mixed-role wired `ProcessBatch` for fast standalone conformance checks.

    Combines an `outer_pi_sp` channel (inner PI + `period_ticks=2` + `delay_ticks=1` +
    `sp_readback` + hidden role) with a `direct_actuator` channel (`period_ticks=1` +
    `delay_ticks=0` + `actuator_pos` + policy-visible role).
    """
    from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe

    base = base_batch if base_batch is not None else _build_audit_linear_batch(n=4, nseg=2, seed=9001)
    specs: list[ChannelWiringSpec] = [
        ChannelWiringSpec(
            mv_idx=0,
            physical_device_id="audit_pump_0",
            write_tag="audit_loop0.SP",
            write_unit="t/h",
            role="outer_pi_sp",
            inner_pv_idx=0,
            kp=0.40,
            ti=20.0,
            period_ticks=2,
            delay_ticks=1,
            readback_source="sp_readback",
            write_scale=100.0,
            expose_role_to_policy=False,
        )
    ]
    for j in range(1, base.nmv):
        specs.append(
            ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=f"audit_valve_{j}",
                write_tag=f"audit_valve{j}.CMD",
                write_unit="%",
                role="direct_actuator",
                period_ticks=1,
                delay_ticks=0,
                readback_source="actuator_pos",
                write_scale=100.0,
                expose_role_to_policy=True,
            )
        )
    return compile_wiring_recipe(base, specs)


def _scramble_sim_state_tensors(
    st_ref: SimState,
    gen: torch.Generator,
    *,
    scramble_wiring: bool = False,
) -> tuple[SimState, int, int]:
    """Return a copy of `st_ref` with ALL hidden `SimState` (and optionally `WiringSimState`) tensors scrambled."""
    scr_fields: dict[str, Any] = {}
    n_hidden = 0
    for f in dataclasses.fields(SimState):
        val = getattr(st_ref, f.name)
        if f.name in PUBLIC_STATE_FIELDS or not isinstance(val, torch.Tensor):
            scr_fields[f.name] = val.clone() if isinstance(val, torch.Tensor) else val
        else:
            n_hidden += 1
            if val.dtype == torch.bool:
                scr_fields[f.name] = ~val
            elif val.is_floating_point():
                scr_fields[f.name] = val + torch.randn(val.shape, generator=gen, dtype=val.dtype).to(val.device) * 3.7
            else:
                scr_fields[f.name] = val + 7

    ws_out = st_ref.wiring_state
    n_hidden_ws = 0
    if scramble_wiring and st_ref.wiring_state is not None:
        from hflash.wiring import InFlightQueue, WiringSimState

        ws_ref = st_ref.wiring_state
        ws_fields: dict[str, Any] = {}
        for f in dataclasses.fields(WiringSimState):
            val = getattr(ws_ref, f.name)
            if f.name == "in_flight" and isinstance(val, InFlightQueue):
                q_scr = val.clone()
                # Scramble queued payloads/IDs not read by `_compute_pending_stats`
                q_scr.value = q_scr.value + torch.randn(q_scr.value.shape, generator=gen, dtype=q_scr.value.dtype).to(q_scr.value.device) * 5.3
                q_scr.deliver_tick = q_scr.deliver_tick + 11
                q_scr.linked_group_id = q_scr.linked_group_id + 3
                q_scr.seq_id = q_scr.seq_id + 17
                q_scr.request_id = q_scr.request_id + 19
                q_scr.sent_clipped = ~q_scr.sent_clipped
                ws_fields[f.name] = q_scr
                n_hidden_ws += 6
            elif isinstance(val, torch.Tensor):
                if f.name in PUBLIC_WIRING_STATE_FIELDS:
                    ws_fields[f.name] = val.clone()
                else:
                    n_hidden_ws += 1
                    if val.dtype == torch.bool:
                        ws_fields[f.name] = ~val
                    elif val.is_floating_point():
                        ws_fields[f.name] = val + torch.randn(val.shape, generator=gen, dtype=val.dtype).to(val.device) * 3.7
                    else:
                        ws_fields[f.name] = val + 7
            else:
                ws_fields[f.name] = val.clone() if hasattr(val, "clone") else val
        ws_out = WiringSimState(**ws_fields)

    return SimState(**scr_fields, wiring_state=ws_out), n_hidden, n_hidden_ws


def _rollout_fixed_actions(batch: ProcessBatch, steps: int, amp: float = 1.0, seed: int = 17) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, SimState]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    st = reset(batch)
    obs_list = []
    losses = []
    for k in range(steps):
        obs_list.append(observe(batch, st, k))
        a = 2.0 * torch.rand(batch.n, batch.nmv, generator=gen, dtype=batch.dtype) - 1.0
        a_in = torch.sign(a) * amp if amp > 1.0 else a * amp
        st, out = step(batch, st, a_in.to(batch.device), k, guard_mode="adaptive")
        losses.append(out.loss)
    return obs_list, torch.stack(losses, dim=0), st


def _obs_equal(o1: dict[str, Any], o2: dict[str, Any]) -> bool:
    if set(o1.keys()) != set(o2.keys()):
        return False
    for k in o1.keys():
        if not torch.equal(o1[k], o2[k]):
            return False
    return True


def _contains_forbidden_ref(obj: Any, visited: Optional[set[int]] = None) -> Optional[str]:
    """Recursively verify a controller holds ZERO references to `ProcessBatch` or `SimState`."""
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return None
    visited.add(oid)
    if isinstance(obj, (ProcessBatch, SimState)):
        return type(obj).__name__
    if isinstance(obj, (torch.Tensor, np.ndarray, int, float, str, bytes, bool, type(None))):
        return None
    if isinstance(obj, dict):
        for v in obj.values():
            hit = _contains_forbidden_ref(v, visited)
            if hit:
                return hit
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            hit = _contains_forbidden_ref(v, visited)
            if hit:
                return hit
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            hit = _contains_forbidden_ref(v, visited)
            if hit:
                return hit
    return None


@torch.no_grad()
def conform(
    *,
    steps: int = 24,
    pack_path: Optional[Path | str] = None,
    manifest_path: Optional[Path | str] = None,
    suite_name: str = "audit-pack",
    linear_batch: Optional[ProcessBatch] = None,
    mech_batch: Optional[ProcessBatch] = None,
    wired_batch: Optional[ProcessBatch] = None,
) -> list[GateResult]:
    """Execute all 7 automated AIOGym Bench conformance gates (target runtime < 10s)."""
    results: list[GateResult] = []
    lin_b = linear_batch if linear_batch is not None else _build_audit_linear_batch(n=4, nseg=2, seed=9001)
    mech_b = mech_batch if mech_batch is not None else _build_audit_mech_batch("qtank", n=2)
    wired_b = wired_batch if wired_batch is not None else _build_audit_wired_batch(lin_b)

    with tempfile.TemporaryDirectory(prefix="hflash_audit_") as tmp_dir:
        tmp = Path(tmp_dir)

        # ---- Gate 1: SHA-256 pack verification + unfrozen official=False contract
        t0 = time.perf_counter()
        tamper_ok = None  # Only the synthetic fixture is deliberately corrupted.
        if (pack_path is None) != (manifest_path is None):
            ok_sha, why_sha = False, "Provide both --pack and --manifest for verification"
        elif pack_path is not None and manifest_path is not None:
            mf = read_manifest(manifest_path)
            ok_sha, why_sha = verify_pack_against_manifest(pack_path, mf, suite_name)
        else:
            p_lin = tmp / "lin.npz"
            entry = freeze_pack([lin_b], p_lin, suite_name=suite_name)
            mf_path = tmp / "manifest.json"
            write_manifest(mf_path, {"suites": {suite_name: entry}})
            mf = read_manifest(mf_path)
            ok_sha, why_sha = verify_pack_against_manifest(p_lin, mf, suite_name)
            # Verify 1-byte tamper is caught
            tampered = tmp / "lin_tampered.npz"
            raw = bytearray(p_lin.read_bytes())
            raw[-1] ^= 0xFF
            tampered.write_bytes(bytes(raw))
            tamper_ok = not verify_sha256(tampered, entry["sha256"])

        # Unfrozen evaluation must stamp official=False
        sc_unfrozen = FrozenScale.from_anchors([10.0, 12.0], [2.0, 3.0], suite=suite_name).scorecard(
            [5.0, 6.0], safe_pct=100.0, in_spec_pct=95.0
        )
        ok1 = bool(ok_sha and tamper_ok is not False and (sc_unfrozen["official"] is False))
        results.append(
            GateResult(
                name="pack_sha256_integrity",
                passed=ok1,
                detail=f"{why_sha}; unfrozen official={sc_unfrozen['official']}"
                + (f"; tamper rejected={tamper_ok}" if tamper_ok is not None else ""),
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 2: Linear AND mechanistic frozen packs double rollout bit-for-bit determinism
        t0 = time.perf_counter()
        p_lin2 = tmp / "det_lin.npz"
        p_mech2 = tmp / "det_mech.npz"
        freeze_pack([lin_b], p_lin2, suite_name="det-lin")
        freeze_pack([mech_b], p_mech2, suite_name="det-mech", use_mech_builder=False)

        lin_a, _ = thaw_pack(p_lin2)
        lin_b2, _ = thaw_pack(p_lin2)
        ol1, ll1, sl1 = _rollout_fixed_actions(lin_a[0], steps=steps, amp=1.0, seed=31)
        ol2, ll2, sl2 = _rollout_fixed_actions(lin_b2[0], steps=steps, amp=1.0, seed=31)
        lin_det = all(_obs_equal(a, b) for a, b in zip(ol1, ol2)) and torch.equal(ll1, ll2) and torch.equal(sl1.y, sl2.y)

        ma, _ = thaw_pack(p_mech2)
        mb, _ = thaw_pack(p_mech2)
        om1, lm1, sm1 = _rollout_fixed_actions(ma[0], steps=min(steps, 12), amp=0.5, seed=37)
        om2, lm2, sm2 = _rollout_fixed_actions(mb[0], steps=min(steps, 12), amp=0.5, seed=37)
        mech_det = all(_obs_equal(a, b) for a, b in zip(om1, om2)) and torch.equal(lm1, lm2) and torch.equal(sm1.y, sm2.y)

        ok2 = bool(lin_det and mech_det)
        results.append(
            GateResult(
                name="frozen_rollout_determinism",
                passed=ok2,
                detail=f"linear bit-exact={lin_det} ({steps} steps), mechanistic(qtank) bit-exact={mech_det} ({min(steps, 12)} steps)",
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 3: Scrambling ALL hidden SimState & WiringSimState fields leaves Obs bit-for-bit identical
        t0 = time.perf_counter()
        st_ref = sl1
        gen = torch.Generator(device="cpu").manual_seed(404)
        st_scr, n_hidden, _ = _scramble_sim_state_tensors(st_ref, gen, scramble_wiring=False)
        o_norm_a = observe(lin_b, st_ref, steps, units="normalized")
        o_norm_b = observe(lin_b, st_scr, steps, units="normalized")
        o_phys_a = observe(lin_b, st_ref, steps, units="physical")
        o_phys_b = observe(lin_b, st_scr, steps, units="physical")
        ok3_unwired = _obs_equal(o_norm_a, o_norm_b) and _obs_equal(o_phys_a, o_phys_b)

        # Wired batch: scramble hidden SimState + hidden WiringSimState (including integrator, actual_pos,
        # last_sent_target, adopted_cmd, counters, and queued values) and verify zero hidden leakage!
        from hflash.wiring import ROLE_UNKNOWN

        _, _, st_w_ref = _rollout_fixed_actions(wired_b, steps=steps, amp=0.8, seed=41)
        st_w_scr, _, n_hidden_ws = _scramble_sim_state_tensors(st_w_ref, gen, scramble_wiring=True)
        ow_norm_a = observe(wired_b, st_w_ref, steps, units="normalized", include_wiring_role=True)
        ow_norm_b = observe(wired_b, st_w_scr, steps, units="normalized", include_wiring_role=True)
        ow_phys_a = observe(wired_b, st_w_ref, steps, units="physical", include_wiring_role=True)
        ow_phys_b = observe(wired_b, st_w_scr, steps, units="physical", include_wiring_role=True)
        role_masked_ok = True
        if wired_b.wiring_spec is not None:
            hidden_role_ch = ~wired_b.wiring_spec.expose_role_to_policy.to(ow_norm_a["wiring_role_id"].device)
            if wired_b.mv_perm is not None:
                mp = wired_b.mv_perm.to(device=hidden_role_ch.device, dtype=torch.long)
                hidden_role_ch = hidden_role_ch.index_select(-1, mp) if mp.ndim == 1 else torch.gather(hidden_role_ch, -1, mp)
            if bool(hidden_role_ch.any()):
                role_masked_ok = bool((ow_norm_a["wiring_role_id"][hidden_role_ch] == ROLE_UNKNOWN).all().item())
        ok3_wired = _obs_equal(ow_norm_a, ow_norm_b) and _obs_equal(ow_phys_a, ow_phys_b) and role_masked_ok
        ok3 = bool(ok3_unwired and ok3_wired)
        results.append(
            GateResult(
                name="no_hidden_state_in_obs",
                passed=ok3,
                detail=(
                    f"unwired({n_hidden} hidden) bit-exact={ok3_unwired}; "
                    f"wired({n_hidden}+{n_hidden_ws} hidden, role_masked={role_masked_ok}) bit-exact={ok3_wired}"
                ),
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 4: Over-limit actions equal clipped actions (BOTH unwired & wired)
        t0 = time.perf_counter()
        _, l_clip, s_clip = _rollout_fixed_actions(lin_b, steps=steps, amp=1.0001, seed=53)
        _, l_big, s_big = _rollout_fixed_actions(lin_b, steps=steps, amp=7.0, seed=53)
        u_gap = float((s_clip.u - s_big.u).abs().max().item())
        l_gap = float((l_clip - l_big).abs().max().item())
        ok4_unwired = u_gap < 1e-6 and l_gap < 1e-5

        _, lw_clip, sw_clip = _rollout_fixed_actions(wired_b, steps=steps, amp=1.0001, seed=53)
        _, lw_big, sw_big = _rollout_fixed_actions(wired_b, steps=steps, amp=7.0, seed=53)
        uw_gap = float((sw_clip.u - sw_big.u).abs().max().item())
        lw_gap = float((lw_clip - lw_big).abs().max().item())
        assert sw_clip.wiring_state is not None and sw_big.wiring_state is not None
        spw_gap = float((sw_clip.wiring_state.effective_sp - sw_big.wiring_state.effective_sp).abs().max().item())
        drvw_gap = float((sw_clip.wiring_state.drive_cmd - sw_big.wiring_state.drive_cmd).abs().max().item())
        ok4_wired = uw_gap < 1e-6 and spw_gap < 1e-6 and drvw_gap < 1e-6 and lw_gap < 1e-5
        ok4 = bool(ok4_unwired and ok4_wired)
        results.append(
            GateResult(
                name="overlimit_action_equals_clipped",
                passed=ok4,
                detail=(
                    f"unwired 7x vs 1x: max |du|={u_gap:.2e}, max |dloss|={l_gap:.2e}; "
                    f"wired 7x vs 1x: max |du|={uw_gap:.2e}, max |dsp|={spw_gap:.2e}, "
                    f"max |ddrv|={drvw_gap:.2e}, max |dloss|={lw_gap:.2e}"
                ),
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 5: NaN / Inf actions immediately latch fail and charge L_FAIL = 500.0 (unwired & wired, runner & direct step)
        t0 = time.perf_counter()
        k_stop = 3
        n_test_steps = 10

        class _NanInfInjector:
            PRIVILEGED = False

            def reset(self, spec):
                self._k = 0

            def act(self, obs):
                a = torch.zeros_like(obs["mv_pos"])
                if self._k == k_stop:
                    a[0, 0] = float("nan")
                    a[1, 0] = float("inf")
                    a[2, 0] = float("-inf")
                self._k += 1
                return a

        min_expected_fail_loss = (n_test_steps - k_stop) / float(n_test_steps) * L_FAIL - 1e-6
        res_bad = PublicRunner().run([lin_b], _NanInfInjector(), steps=n_test_steps)
        failed_flags = res_bad.failed[0].tolist()
        ok5_runner_unwired = (
            failed_flags == [True, True, True, False]
            and all(float(res_bad.unit_losses[j]) >= min_expected_fail_loss for j in (0, 1, 2))
            and float(res_bad.unit_losses[3]) < L_FAIL
            and bool(torch.isfinite(res_bad.unit_losses).all())
        )

        res_bad_w = PublicRunner().run([wired_b], _NanInfInjector(), steps=n_test_steps)
        failed_flags_w = res_bad_w.failed[0].tolist()
        ok5_runner_wired = (
            failed_flags_w == [True, True, True, False]
            and all(float(res_bad_w.unit_losses[j]) >= min_expected_fail_loss for j in (0, 1, 2))
            and float(res_bad_w.unit_losses[3]) < L_FAIL
            and bool(torch.isfinite(res_bad_w.unit_losses).all())
        )

        # Direct `step()` check on BOTH unwired & wired (including closed write window tick k=1 on wired!)
        def _check_direct_step_nan_inf(b_cur: ProcessBatch, inject_k: int) -> bool:
            st_d = reset(b_cur, calm=True)
            z_act = torch.zeros((b_cur.n, b_cur.nmv), dtype=b_cur.dtype, device=b_cur.device)
            for kk in range(inject_k):
                st_d, _ = step(b_cur, st_d, z_act, kk, calm=True)
            a_bad = z_act.clone()
            a_bad[0, 0] = float("nan")
            a_bad[1, 0] = float("inf")
            a_bad[2, min(1, b_cur.nmv - 1)] = float("-inf")
            st_d, out_d = step(b_cur, st_d, a_bad, inject_k, calm=True)
            ok_hit = (
                out_d.fail.tolist() == [True, True, True, False]
                and st_d.fail.tolist() == [True, True, True, False]
                and all(abs(float(out_d.loss[j]) - L_FAIL) < 1e-6 for j in (0, 1, 2))
                and all(abs(float(out_d.cost[j]) - L_FAIL) < 1e-6 for j in (0, 1, 2))
                and float(out_d.loss[3]) < L_FAIL
                and bool(torch.isfinite(out_d.loss).all())
            )
            # Verify fail stays latched with L_FAIL on subsequent finite step
            st_d2, out_d2 = step(b_cur, st_d, z_act, inject_k + 1, calm=True)
            ok_latch = (
                out_d2.fail.tolist() == [True, True, True, False]
                and st_d2.fail.tolist() == [True, True, True, False]
                and all(abs(float(out_d2.loss[j]) - L_FAIL) < 1e-6 for j in (0, 1, 2))
                and float(out_d2.loss[3]) < L_FAIL
            )
            return bool(ok_hit and ok_latch)

        ok5_direct_unwired = _check_direct_step_nan_inf(lin_b, inject_k=0)
        ok5_direct_wired_open = _check_direct_step_nan_inf(wired_b, inject_k=0)
        ok5_direct_wired_closed = _check_direct_step_nan_inf(wired_b, inject_k=1)

        # Also test step-0 failure gives exact 500.0
        wl_exact = window_loss(
            torch.zeros(10, 2),
            torch.tensor([[True, False]] + [[False, False]] * 9),
            torch.zeros(10, 2, dtype=torch.bool),
            k_first=0,
        )
        ok5 = bool(
            ok5_runner_unwired
            and ok5_runner_wired
            and ok5_direct_unwired
            and ok5_direct_wired_open
            and ok5_direct_wired_closed
            and abs(float(wl_exact[0]) - L_FAIL) < 1e-9
            and abs(float(wl_exact[1])) < 1e-9
        )
        results.append(
            GateResult(
                name="nan_inf_action_fail_and_lfail",
                passed=ok5,
                detail=(
                    f"runner(unwired={ok5_runner_unwired}, wired={ok5_runner_wired}); "
                    f"direct_step(unwired={ok5_direct_unwired}, wired_open={ok5_direct_wired_open}, "
                    f"wired_closed={ok5_direct_wired_closed}); k0_fail={float(wl_exact[0]):.1f}"
                ),
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 6: STOCK mass conservation check
        t0 = time.perf_counter()
        stock_b = _build_audit_linear_batch(n=4, ncv=4, nmv=2, nd=0, nq=0, nseg=1, seed=9003, stock_chain=True)
        st_s = reset(stock_b, calm=True)
        v0 = st_s.v.clone()
        a_mv0 = torch.zeros(stock_b.n, stock_b.nmv, dtype=stock_b.dtype)
        a_mv0[:, 0] = 1.0
        for k in range(25):
            st_s, _ = step(stock_b, st_s, a_mv0 * (1.0 if k < 6 else 0.0), k, calm=True)
        lev = stock_b.c["integ"] > 0
        dv_holdup = (st_s.v - v0) * stock_b.c["tint"] * lev
        moved = dv_holdup.abs() > 1e-6
        two_moved = (moved.sum(dim=1) == 2).all()
        opp_signs = ((dv_holdup > 1e-6).sum(dim=1) == 1).all() and ((dv_holdup < -1e-6).sum(dim=1) == 1).all()
        mass_err = float(dv_holdup.sum(dim=1).abs().max().item())
        ok6 = bool(two_moved and opp_signs and mass_err < 1e-5)
        results.append(
            GateResult(
                name="stock_mass_conservation",
                passed=ok6,
                detail=f"2 adjacent vessels moved={bool(two_moved)}, opposite signs={bool(opp_signs)}, max |sum d_holdup|={mass_err:.2e}",
                elapsed_s=time.perf_counter() - t0,
            )
        )

        # ---- Gate 7: StaticMPC zero-leakage self-check
        t0 = time.perf_counter()
        nom = step_responses(lin_b, seg=0, k=0, horizon=30, apply_public_perm=True).to_nominal_model()
        mpc_a = StaticMPC(nom, horizon=30)
        mpc_b = StaticMPC(nom, horizon=30)
        spec = lin_b.public_spec()
        mpc_a.reset(spec)
        mpc_b.reset(spec)
        forbidden_ref = _contains_forbidden_ref(mpc_a)

        # Step cleanly past the post-event boundary (seg_k[:, 1] == 8)
        st_a = reset(lin_b)
        obs_hist = []
        for k in range(12):
            ob = observe(lin_b, st_a, k)
            obs_hist.append({key: val.clone() for key, val in ob.items()})
            act_a = mpc_a.act(ob)
            st_a, _ = step(lin_b, st_a, act_a, k)

        # Mutate post-event privileged parameters P['gam'], P['wa'] and internal state xv, d, rhist violently!
        lin_mut = ProcessBatch(
            n=lin_b.n,
            dims=lin_b.dims[:4],
            P=lin_b.P.clone(),
            lay=lin_b.lay,
            T=lin_b.T.clone(),
            tlay=lin_b.tlay,
            c={k: v.clone() for k, v in lin_b.c.items()},
            start={k: v.clone() for k, v in lin_b.start.items()},
            seg_k=lin_b.seg_k.clone(),
            kinds=lin_b.kinds.clone(),
            ramp=lin_b.ramp.clone(),
            hold_k=lin_b.hold_k.clone(),
            k_first=lin_b.k_first.clone(),
            settled_k=lin_b.settled_k.clone(),
            dmax=lin_b.dmax,
            seed=lin_b.seed,
        )
        for fld in ("gam", "wa"):
            a_i, b_i, _ = lin_mut.lay[fld]
            lin_mut.P[:, 1:, a_i:b_i] = lin_mut.P[:, 1:, a_i:b_i] * 3.5 + 1.2
        st_mut = st_a.clone()
        st_mut.xv = (1.0 - st_mut.xv).clamp(0.0, 1.0)
        st_mut.d = st_mut.d + 0.9
        st_mut.rhist = st_mut.rhist + 2.5

        # Replay identical obs_hist into mpc_b AND compare step 12 action under mutated batch/state
        for ob in obs_hist:
            _ = mpc_b.act(ob)
        ob_12_clean = observe(lin_b, st_a, 12)
        ob_12_mut = observe(lin_mut, st_mut, 12)
        act_clean = mpc_a.act(ob_12_clean)
        act_mut = mpc_b.act(ob_12_mut)
        ok7 = bool(forbidden_ref is None and _obs_equal(ob_12_clean, ob_12_mut) and torch.equal(act_clean, act_mut))
        results.append(
            GateResult(
                name="static_mpc_zero_leakage",
                passed=ok7,
                detail=f"forbidden_ref={forbidden_ref}, post-event gam/wa/xv/d/rhist scrambled -> bit-exact action={torch.equal(act_clean, act_mut)}",
                elapsed_s=time.perf_counter() - t0,
            )
        )

    return results


def audit_ref_identity(
    refs: dict[str, Any],
    batches: Sequence[ProcessBatch],
    suite: str,
    *,
    steps: Optional[int] = None,
    unpaired: bool = False,
) -> GateResult:
    """Match the reference table to the actual rollout, including reduced diagnostic runs.

    Supports both legacy `hflash-batch-v2` (read-only verification of archived refs) and
    wiring-complete `hflash-batch-v3` digests (#726).
    """
    from hflash.control.oracle import BATCH_DIGEST_V2, BATCH_DIGEST_V3, compute_batch_sha256

    ref_digest = str(refs.get("batch_digest", BATCH_DIGEST_V2))
    supported_digests = (BATCH_DIGEST_V2, BATCH_DIGEST_V3)
    expected: dict[str, Any] = {
        "version": BENCH_VERSION,
        "suite": suite,
        "n_units": batches[0].n,
        "n_windows": len(batches),
    }
    if ref_digest in supported_digests:
        expected["batch_sha256"] = compute_batch_sha256(batches, version=ref_digest)
    if steps is not None:
        expected["steps"] = steps
    bad = [k for k, v in expected.items() if refs.get(k) != v]
    if ref_digest not in supported_digests:
        bad.append("batch_digest")
    if not unpaired and suite != "unpaired-12x5" and any(b.meta.get("unpaired", False) for b in batches):
        bad.append("unpaired")
    if refs.get("frozen") is not True:
        bad.append("frozen")
    for k in ("hold_losses", "oracle_losses", "hold_failed", "hold_tripped"):
        if not isinstance(refs.get(k), list) or len(refs[k]) != batches[0].n:
            bad.append(k)
    detail = "Missing or mismatched: " + ", ".join(bad) if bad else f"Matched frozen batch ({ref_digest})"
    return GateResult("refs_identity", not bad, detail)


class PublicWorkOrderAuditAccumulator:
    """Streaming zero-leakage auditor separating reachable-reference (`StepOut.erc` / H5 `J`)
    from literal public work-order tracking error (`(yt - obs["cv_target"]) / band * trk`) (#727).

    Runs strictly on the evaluator side (never passed to controllers and never exposed in
    `observe()`) so external auditors evaluating public-only controllers have exact accounting of
    both metrics and resting-row (`rst`) sign-opposition without leaking hidden steady-state
    solutions (`rhist`/`rtgt`/`rst`).
    """

    def __init__(
        self,
        n: int,
        ncv: int,
        *,
        device: torch.device,
        n_tracked_rows: int,
        n_rst_rows: int,
        diff_tol: float = 1e-3,
        flat_min_k: int = 130,
    ) -> None:
        self.n = int(n)
        self.ncv = int(ncv)
        self.device = device
        self.n_tracked_rows = int(n_tracked_rows)
        self.n_rst_rows = int(n_rst_rows)
        self.diff_tol = float(diff_tol)
        self.flat_min_k = int(flat_min_k)

        z_u = lambda: torch.zeros(self.n, dtype=torch.float64, device=device)
        z_ul = lambda: torch.zeros(self.n, dtype=torch.long, device=device)
        z_uc = lambda: torch.zeros(self.n, self.ncv, dtype=torch.float64, device=device)

        self.scored_steps_u = z_ul()
        self.reach_huber_sum_u = z_u()
        self.pub_huber_sum_u = z_u()
        self.valid_cnt_u = z_u()
        self.rst_valid_cnt_u = z_ul()
        self.reach_abs_sum_u = z_u()
        self.reach_sq_sum_u = z_u()
        self.pub_abs_sum_u = z_u()
        self.pub_sq_sum_u = z_u()
        self.del_abs_sum_u = z_u()
        self.div_cnt_u = z_ul()
        self.div_rst_cnt_u = z_ul()
        self.div_non_rst_cnt_u = z_ul()
        self.sign_opp_cnt_u = z_ul()
        self.sign_opp_rst_cnt_u = z_ul()
        self.max_gap_u = z_u()

        # Steady-target window (`thist == target` across the full delay buffer and `k >= flat_min_k`)
        self.st_valid_cnt_u = z_ul()
        self.st_div_cnt_u = z_ul()
        self.st_div_rst_cnt_u = z_ul()
        self.st_div_non_rst_cnt_u = z_ul()
        self.st_sign_opp_cnt_u = z_ul()
        self.st_sign_opp_rst_cnt_u = z_ul()
        self.st_reach_abs_sum_u = z_u()
        self.st_pub_abs_sum_u = z_u()

        # Pure-tensor peak sign-opposed record (zero `.item()` syncs inside rollout loop)
        self.peak_dev = z_uc()
        self.peak_k = torch.full((self.n, self.ncv), -1, dtype=torch.long, device=device)
        self.peak_target = z_uc()
        self.peak_cvw = z_uc()
        self.peak_tol = z_uc()
        self.peak_yt = z_uc()
        self.peak_e_pub = z_uc()
        self.peak_erc = z_uc()

    @classmethod
    def from_batch(
        cls,
        batch: ProcessBatch,
        *,
        diff_tol: float = 1e-3,
        flat_min_k: int = 130,
    ) -> "PublicWorkOrderAuditAccumulator":
        trk_cnt = int((batch.c["trk"] > 0).sum().item())
        rst_cnt = int(((batch.c["rst"] > 0) & (batch.c["trk"] > 0)).sum().item())
        return cls(
            batch.n,
            batch.ncv,
            device=batch.device,
            n_tracked_rows=trk_cnt,
            n_rst_rows=rst_cnt,
            diff_tol=diff_tol,
            flat_min_k=flat_min_k,
        )

    @torch.no_grad()
    def update(
        self,
        batch: ProcessBatch,
        st_before: SimState,
        st_after: SimState,
        out: StepOut,
        k: int,
        *,
        stopped: Optional[torch.Tensor] = None,
    ) -> None:
        c = batch.c
        trk_b = c["trk"] > 0
        rst_b = c["rst"] > 0
        t_k = batch.task(batch.seg_at(k), k)
        cvw = t_k["cvw"]
        band = c["bandf"].clamp_min(1e-12)

        # Literal public work-order tracking error in bands (scale- and permutation-invariant)
        e_pub = (st_after.yt - st_before.target) / band * c["trk"]
        erc = out.erc
        err_del = out.err

        scored_u = int(k) >= batch.k_first
        if stopped is not None:
            scored_u = scored_u & (~stopped)
        valid = trk_b & (cvw > 0) & scored_u[:, None]
        valid_f = valid.to(torch.float64)
        cvw_f = cvw.to(torch.float64)
        e_pub_f = e_pub.to(torch.float64)
        erc_f = erc.to(torch.float64)
        err_del_f = err_del.to(torch.float64)

        n_row = (c["trk"] + c["zon"]).sum(dim=-1).clamp_min(1.0).to(torch.float64)
        huber_d_reach = HUBER + torch.where(rst_b, torch.zeros_like(out.alo), torch.maximum(-out.alo, out.ahi))
        reach_huber_step = (cvw_f * huber(erc, huber_d_reach).to(torch.float64)).sum(dim=-1) / n_row
        pub_huber_step = (cvw_f * huber(e_pub, HUBER).to(torch.float64)).sum(dim=-1) / n_row

        z_u = torch.zeros_like(reach_huber_step)
        self.scored_steps_u = self.scored_steps_u + scored_u.to(torch.long)
        self.reach_huber_sum_u = self.reach_huber_sum_u + torch.where(scored_u, reach_huber_step, z_u)
        self.pub_huber_sum_u = self.pub_huber_sum_u + torch.where(scored_u, pub_huber_step, z_u)

        self.valid_cnt_u = self.valid_cnt_u + valid_f.sum(dim=-1)
        self.rst_valid_cnt_u = self.rst_valid_cnt_u + (valid & rst_b).to(torch.long).sum(dim=-1)
        self.reach_abs_sum_u = self.reach_abs_sum_u + (erc_f.abs() * valid_f).sum(dim=-1)
        self.reach_sq_sum_u = self.reach_sq_sum_u + (erc_f * erc_f * valid_f).sum(dim=-1)
        self.pub_abs_sum_u = self.pub_abs_sum_u + (e_pub_f.abs() * valid_f).sum(dim=-1)
        self.pub_sq_sum_u = self.pub_sq_sum_u + (e_pub_f * e_pub_f * valid_f).sum(dim=-1)
        self.del_abs_sum_u = self.del_abs_sum_u + (err_del_f.abs() * valid_f).sum(dim=-1)

        gap = (e_pub - erc).abs()
        diff = valid & (gap > self.diff_tol)
        sign_opp = diff & ((e_pub * erc) < 0)
        self.div_cnt_u = self.div_cnt_u + diff.to(torch.long).sum(dim=-1)
        self.div_rst_cnt_u = self.div_rst_cnt_u + (diff & rst_b).to(torch.long).sum(dim=-1)
        self.div_non_rst_cnt_u = self.div_non_rst_cnt_u + (diff & (~rst_b)).to(torch.long).sum(dim=-1)
        self.sign_opp_cnt_u = self.sign_opp_cnt_u + sign_opp.to(torch.long).sum(dim=-1)
        self.sign_opp_rst_cnt_u = self.sign_opp_rst_cnt_u + (sign_opp & rst_b).to(torch.long).sum(dim=-1)
        gap_valid = torch.where(valid, gap.to(torch.float64), torch.zeros_like(e_pub_f))
        self.max_gap_u = torch.maximum(self.max_gap_u, gap_valid.amax(dim=-1))

        if int(k) >= self.flat_min_k:
            flat = (st_before.thist == st_before.target[:, None, :]).all(dim=1)
            valid_st = valid & flat
            valid_st_f = valid_st.to(torch.float64)
            diff_st = valid_st & (gap > self.diff_tol)
            sign_opp_st = diff_st & ((e_pub * erc) < 0)
            self.st_valid_cnt_u = self.st_valid_cnt_u + valid_st.to(torch.long).sum(dim=-1)
            self.st_div_cnt_u = self.st_div_cnt_u + diff_st.to(torch.long).sum(dim=-1)
            self.st_div_rst_cnt_u = self.st_div_rst_cnt_u + (diff_st & rst_b).to(torch.long).sum(dim=-1)
            self.st_div_non_rst_cnt_u = self.st_div_non_rst_cnt_u + (diff_st & (~rst_b)).to(torch.long).sum(dim=-1)
            self.st_sign_opp_cnt_u = self.st_sign_opp_cnt_u + sign_opp_st.to(torch.long).sum(dim=-1)
            self.st_sign_opp_rst_cnt_u = self.st_sign_opp_rst_cnt_u + (sign_opp_st & rst_b).to(torch.long).sum(dim=-1)
            self.st_reach_abs_sum_u = self.st_reach_abs_sum_u + (erc_f.abs() * valid_st_f).sum(dim=-1)
            self.st_pub_abs_sum_u = self.st_pub_abs_sum_u + (e_pub_f.abs() * valid_st_f).sum(dim=-1)

            dev_st = torch.where(sign_opp_st, gap.to(torch.float64), torch.zeros_like(e_pub_f))
            better = sign_opp_st & (dev_st > self.peak_dev)
            k_fill = torch.full_like(self.peak_k, int(k))
            self.peak_dev = torch.where(better, dev_st, self.peak_dev)
            self.peak_k = torch.where(better, k_fill, self.peak_k)
            self.peak_target = torch.where(better, st_before.target.to(torch.float64), self.peak_target)
            self.peak_cvw = torch.where(better, cvw_f, self.peak_cvw)
            self.peak_tol = torch.where(better, band.to(torch.float64), self.peak_tol)
            self.peak_yt = torch.where(better, st_after.yt.to(torch.float64), self.peak_yt)
            self.peak_e_pub = torch.where(better, e_pub_f, self.peak_e_pub)
            self.peak_erc = torch.where(better, erc_f, self.peak_erc)

    def summary(self, *, official_unit_losses: Optional[torch.Tensor] = None) -> dict[str, Any]:
        tot_valid = float(self.valid_cnt_u.sum().item())
        tot_valid_i = int(round(tot_valid))
        denom = max(tot_valid, 1.0)
        scored_steps_f = self.scored_steps_u.to(torch.float64).clamp_min(1.0)
        valid_u_denom = self.valid_cnt_u.clamp_min(1.0)

        reach_mae = float(self.reach_abs_sum_u.sum().item()) / denom if tot_valid_i > 0 else 0.0
        reach_rmse = float(np.sqrt(float(self.reach_sq_sum_u.sum().item()) / denom)) if tot_valid_i > 0 else 0.0
        pub_mae = float(self.pub_abs_sum_u.sum().item()) / denom if tot_valid_i > 0 else 0.0
        pub_rmse = float(np.sqrt(float(self.pub_sq_sum_u.sum().item()) / denom)) if tot_valid_i > 0 else 0.0
        del_mae = float(self.del_abs_sum_u.sum().item()) / denom if tot_valid_i > 0 else 0.0

        unit_reach_rmse = torch.where(
            self.valid_cnt_u > 0,
            torch.sqrt(self.reach_sq_sum_u / valid_u_denom),
            torch.zeros_like(self.valid_cnt_u),
        )
        unit_pub_rmse = torch.where(
            self.valid_cnt_u > 0,
            torch.sqrt(self.pub_sq_sum_u / valid_u_denom),
            torch.zeros_like(self.valid_cnt_u),
        )
        unit_reach_huber = torch.where(
            self.scored_steps_u > 0,
            self.reach_huber_sum_u / scored_steps_f,
            torch.zeros_like(self.reach_huber_sum_u),
        )
        unit_pub_huber = torch.where(
            self.scored_steps_u > 0,
            self.pub_huber_sum_u / scored_steps_f,
            torch.zeros_like(self.pub_huber_sum_u),
        )

        div_tot = int(self.div_cnt_u.sum().item())
        div_rst = int(self.div_rst_cnt_u.sum().item())
        div_non_rst = int(self.div_non_rst_cnt_u.sum().item())
        sign_opp_tot = int(self.sign_opp_cnt_u.sum().item())
        sign_opp_rst = int(self.sign_opp_rst_cnt_u.sum().item())
        rst_valid_tot = int(self.rst_valid_cnt_u.sum().item())

        st_valid = int(self.st_valid_cnt_u.sum().item())
        st_div = int(self.st_div_cnt_u.sum().item())
        st_div_rst = int(self.st_div_rst_cnt_u.sum().item())
        st_div_non_rst = int(self.st_div_non_rst_cnt_u.sum().item())
        st_sign_opp = int(self.st_sign_opp_cnt_u.sum().item())
        st_sign_opp_rst = int(self.st_sign_opp_rst_cnt_u.sum().item())
        st_denom = float(max(st_valid, 1))

        peak_rec: Optional[dict[str, Any]] = None
        peak_val = float(self.peak_dev.max().item()) if self.peak_dev.numel() > 0 else 0.0
        if peak_val > 0.0:
            idxs = torch.where(self.peak_dev == self.peak_dev.max())
            ui = int(idxs[0][0].item())
            cj = int(idxs[1][0].item())
            peak_rec = {
                "k": int(self.peak_k[ui, cj].item()),
                "unit": ui,
                "cv": cj,
                "cv_target": float(self.peak_target[ui, cj].item()),
                "cv_priority": float(self.peak_cvw[ui, cj].item()),
                "cv_tol": float(self.peak_tol[ui, cj].item()),
                "y_true": float(self.peak_yt[ui, cj].item()),
                "public_track_err": float(self.peak_e_pub[ui, cj].item()),
                "reachable_ref_erc": float(self.peak_erc[ui, cj].item()),
                "abs_gap": peak_val,
            }

        out: dict[str, Any] = {
            "semantics": "reachable_ref_for_rst_rows_in_official_J",
            "zero_leakage_preserved": True,
            "diff_tol": self.diff_tol,
            "flat_min_k": self.flat_min_k,
            "n_tracked_rows": self.n_tracked_rows,
            "n_rst_rows": self.n_rst_rows,
            "rst_row_fraction": float(self.n_rst_rows) / float(max(self.n_tracked_rows, 1)),
            "scored_tracked_row_ticks": tot_valid_i,
            "scored_rst_row_ticks": rst_valid_tot,
            "reachable_ref": {
                "mean_abs_err": reach_mae,
                "rmse": reach_rmse,
                "mean_huber_track": float(unit_reach_huber.mean().item()) if self.n > 0 else 0.0,
                "unit_rmse": [float(x) for x in unit_reach_rmse.detach().cpu().tolist()],
                "unit_huber_track": [float(x) for x in unit_reach_huber.detach().cpu().tolist()],
            },
            "public_work_order": {
                "mean_abs_err": pub_mae,
                "rmse": pub_rmse,
                "delayed_mean_abs_err": del_mae,
                "mean_huber_track": float(unit_pub_huber.mean().item()) if self.n > 0 else 0.0,
                "unit_rmse": [float(x) for x in unit_pub_rmse.detach().cpu().tolist()],
                "unit_huber_track": [float(x) for x in unit_pub_huber.detach().cpu().tolist()],
            },
            "rst_divergence": {
                "divergent_row_ticks": div_tot,
                "divergent_rst_row_ticks": div_rst,
                "divergent_non_rst_row_ticks": div_non_rst,
                "sign_opposed_row_ticks": sign_opp_tot,
                "sign_opposed_rst_row_ticks": sign_opp_rst,
                "divergent_fraction": float(div_tot) / denom if tot_valid_i > 0 else 0.0,
                "sign_opposed_fraction": float(sign_opp_tot) / denom if tot_valid_i > 0 else 0.0,
                "max_abs_err_gap": float(self.max_gap_u.max().item()) if self.max_gap_u.numel() > 0 else 0.0,
            },
            "steady_target_window": {
                "min_k": self.flat_min_k,
                "valid_row_ticks": st_valid,
                "divergent_row_ticks": st_div,
                "divergent_rst_row_ticks": st_div_rst,
                "divergent_non_rst_row_ticks": st_div_non_rst,
                "sign_opposed_row_ticks": st_sign_opp,
                "sign_opposed_rst_row_ticks": st_sign_opp_rst,
                "reachable_ref_mean_abs_err": float(self.st_reach_abs_sum_u.sum().item()) / st_denom if st_valid > 0 else 0.0,
                "public_work_order_mean_abs_err": float(self.st_pub_abs_sum_u.sum().item()) / st_denom if st_valid > 0 else 0.0,
                "peak_sign_opposed": peak_rec,
            },
        }
        if official_unit_losses is not None:
            ul = official_unit_losses.detach().to(torch.float64).cpu()
            out["official_unit_losses"] = [float(x) for x in ul.tolist()]
            out["official_mean_loss"] = float(ul.mean().item()) if ul.numel() > 0 else 0.0
            out["reachable_ref"]["official_mean_loss"] = out["official_mean_loss"]
        return out


@torch.no_grad()
def compute_public_work_order_audit(
    batches: ProcessBatch | Sequence[ProcessBatch],
    ctl: Optional[Any] = None,
    *,
    steps: Optional[int] = None,
    units: Literal["normalized", "physical"] = "physical",
    unpaired: bool = False,
    calm: bool = False,
    privileged: bool = False,
    cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
    cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
    cold_start_quantize: bool = False,
    diff_tol: float = 1e-3,
    flat_min_k: int = 130,
) -> dict[str, Any]:
    """Run a rollout and return an explicit side-by-side audit of official reachable-reference
    tracking (`StepOut.erc` / `J`) vs literal public work-order tracking (`cv_target`) (#727).

    Defaults `ctl` to `Hold()` when omitted. Preserves strict zero-leakage (controllers only
    receive `observe()`, never `rst`/`rhist`/`rtgt`) and never mutates official H5 `J`.
    """
    from hflash.bench.runner import PrivilegedRunner
    from hflash.control.baselines import Hold

    controller = Hold() if ctl is None else ctl
    if privileged:
        runner: Any = PrivilegedRunner(
            units=units,
            unpaired=unpaired,
            calm=calm,
            cold_start_prev_u=cold_start_prev_u,
            cold_start_held_sample=cold_start_held_sample,
            cold_start_quantize=cold_start_quantize,
        )
    else:
        runner = PublicRunner(
            units=units,
            unpaired=unpaired,
            calm=calm,
            cold_start_prev_u=cold_start_prev_u,
            cold_start_held_sample=cold_start_held_sample,
            cold_start_quantize=cold_start_quantize,
        )
    res = runner.run(
        batches,
        controller,
        steps=steps,
        audit_diff_tol=diff_tol,
        audit_flat_min_k=flat_min_k,
    )
    assert res.work_order_audit is not None
    return res.work_order_audit


def audit_suite_anchors(
    hold_losses: Sequence[float] | np.ndarray,
    oracle_losses: Sequence[float] | np.ndarray,
    *,
    hold_failed: Optional[Sequence[bool] | np.ndarray] = None,
    hold_tripped: Optional[Sequence[bool] | np.ndarray] = None,
    baseline_losses: Optional[dict[str, Sequence[float] | np.ndarray]] = None,
    dominance_tol: float = 1e-6,
) -> GateResult:
    """Validate suite anchor hygiene: every unit satisfies `J_i^(0) - J_i^(100) >= tau_floor`,
    `Hold` has zero physical failures and zero safety interlock trips, and (when `baseline_losses`
    are provided) no public baseline beats the 100-point `oracle_losses` anchor on any unit."""
    h = np.asarray(hold_losses, dtype=np.float64).reshape(-1)
    o = np.asarray(oracle_losses, dtype=np.float64).reshape(-1)
    if h.size == 0 or h.size != o.size:
        return GateResult("suite_anchors", False, f"Invalid anchor lengths: hold={h.size}, oracle={o.size}")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(o))):
        return GateResult("suite_anchors", False, "Non-finite values in hold_losses or oracle_losses")

    gaps = h - o
    tau_floor = compute_tau_floor(h, o)
    low_gap_idx = np.nonzero(gaps < tau_floor - 1e-12)[0].tolist()
    non_pos_idx = np.nonzero(gaps <= 0.0)[0].tolist()

    n_hold_fail = int(np.sum(np.asarray(hold_failed, dtype=bool))) if hold_failed is not None else 0
    n_hold_trip = int(np.sum(np.asarray(hold_tripped, dtype=bool))) if hold_tripped is not None else 0

    dom_failures: list[str] = []
    if baseline_losses:
        for bname, bl in baseline_losses.items():
            b_arr = np.asarray(bl, dtype=np.float64).reshape(-1)
            if b_arr.size != o.size or not np.all(np.isfinite(b_arr)):
                dom_failures.append(f"{bname}:invalid")
                continue
            beaten = np.nonzero(b_arr < o - float(dominance_tol))[0]
            if beaten.size > 0:
                dom_failures.append(f"{bname}:{int(beaten.size)}")

    passed = (
        (len(low_gap_idx) == 0)
        and (len(non_pos_idx) == 0)
        and (n_hold_fail == 0)
        and (n_hold_trip == 0)
        and (len(dom_failures) == 0)
    )
    detail = (
        f"n={h.size}, tau_floor={tau_floor:.4f}, min_gap={float(gaps.min()):.4f}, "
        f"median_gap={float(np.median(gaps)):.4f}, below_floor={len(low_gap_idx)}, "
        f"hold_fail={n_hold_fail}, hold_trip={n_hold_trip}"
    )
    if baseline_losses:
        detail += f", oracle_beaten={','.join(dom_failures) if dom_failures else 'none'}"
    return GateResult(name="suite_anchors", passed=passed, detail=detail)


def conform_auxiliary_arenas(steps: int = 8) -> GateResult:
    """Validate Hflash auxiliary arenas (`PhysicalField` + 5 compositional conservation networks).

    Checks that every exported auxiliary arena under `hflash.plants`:
      1. Instantiates cleanly with zero external (`aio`) dependencies,
      2. Satisfies bit-exact deterministic construction from identical seeds,
      3. Preserves bit-exact exogenous sharing across sibling `fork(2)` rollouts under identical actions,
      4. Produces finite observations, specs, priors, and costs over `steps` ticks.
    """
    from types import SimpleNamespace

    from hflash.plants.compositional import COMPOSITIONAL_CLASSES
    from hflash.plants.physical_field import PhysicalField

    t0 = time.perf_counter()
    cfg = SimpleNamespace(window=16, fast=5, archive=1, deadband=0.10, spec_dim=6)
    failures: list[str] = []

    # 1) PhysicalField determinism & fork sharing
    try:
        pf_a = PhysicalField(cfg, b=2, c=2, m=2, seed=4201, device="cpu", regime="ordinary", steps=steps, archive_k=1)
        pf_b = PhysicalField(cfg, b=2, c=2, m=2, seed=4201, device="cpu", regime="ordinary", steps=steps, archive_k=1)
        if not torch.equal(pf_a.hist, pf_b.hist) or not torch.isfinite(pf_a.hist).all():
            failures.append("physical_field:det_or_nonfinite")
        pf_a.fork(2)
        u0 = torch.zeros(pf_a.b * pf_a.groups, pf_a.m)
        for _ in range(steps):
            c_step, _ = pf_a.step(u0)
            if not torch.isfinite(c_step).all() or not torch.isfinite(pf_a.snap).all():
                failures.append("physical_field:step_nonfinite")
                break
            if not torch.equal(c_step[0], c_step[1]) or not torch.equal(pf_a.snap[0], pf_a.snap[1]):
                failures.append("physical_field:fork_parity")
                break
    except Exception as exc:
        failures.append(f"physical_field:{type(exc).__name__}")

    # 2) All 5 compositional multi-unit conservation networks
    for fam, cls in COMPOSITIONAL_CLASSES.items():
        try:
            e_a = cls(cfg, b=2, z=2, seed=4301, device="cpu", topology="line", mode="direct", steps=steps, archive_k=1)
            e_b = cls(cfg, b=2, z=2, seed=4301, device="cpu", topology="line", mode="direct", steps=steps, archive_k=1)
            if not torch.equal(e_a.hist, e_b.hist) or not torch.isfinite(e_a.hist).all():
                failures.append(f"{fam}:det_or_nonfinite")
                continue
            e_a.fork(2)
            u0 = torch.zeros(e_a.b * e_a.groups, e_a.m)
            for _ in range(steps):
                c_step, _ = e_a.step(u0)
                if not torch.isfinite(c_step).all() or not torch.isfinite(e_a.snap).all():
                    failures.append(f"{fam}:step_nonfinite")
                    break
                if not torch.equal(c_step[0], c_step[1]) or not torch.equal(e_a.snap[0], e_a.snap[1]):
                    failures.append(f"{fam}:fork_parity")
                    break
        except Exception as exc:
            failures.append(f"{fam}:{type(exc).__name__}")

    # 3) Canonical ProcessBatch compositional multi-unit networks + native boundary_quiet / dv_sens_delay / sparse_header
    try:
        from hflash.plants.compositional_mech import COMPOSITIONAL_MECH_FAMILIES, build_compositional_batch
        from hflash.plants.prior import build as build_prior

        for cfam in COMPOSITIONAL_MECH_FAMILIES:
            bc_a = build_compositional_batch(2, cfam, n_zones=2, topology="line", seed=4401, quiet=False)
            bc_b = build_compositional_batch(2, cfam, n_zones=2, topology="line", seed=4401, quiet=False)
            sa = reset(bc_a, calm=False)
            sb = reset(bc_b, calm=False)
            u0 = torch.zeros(2, bc_a.nmv)
            for k_i in range(min(steps, 6)):
                sa, _ = step(bc_a, sa, u0, k_i, guard_mode="adaptive_fast")
                sb, _ = step(bc_b, sb, u0, k_i, guard_mode="adaptive_fast")
            if bool((sa.fail | sb.fail).any()) or not torch.equal(sa.y, sb.y) or not torch.isfinite(sa.y).all():
                failures.append(f"comp_mech_{cfam}:det_or_fail")

        bbq = build_prior(2, seed=4410, dims=(4, 2), family="boundary_park", quiet=True)
        sq = reset(bbq, calm=True)
        yq0 = sq.yt.clone()
        for k_i in range(min(steps, 6)):
            sq, _ = step(bbq, sq, torch.zeros(2, bbq.nmv), k_i, calm=True)
        if float((sq.yt - yq0).abs().max().item()) > 1e-4:
            failures.append("boundary_quiet:drift")

        bff = build_prior(2, seed=4411, dims=(4, 2, 1), family="standard_v2", family_opts={"ff_timing": True}, dv_sens_delay_max=6)
        bsh = build_prior(2, seed=4412, dims=(5, 4, 1), family="standard_v2", family_opts={"sparse_header": True}, dv_sens_delay_max=4)
        for tag, bx in (("ff_timing", bff), ("sparse_header", bsh)):
            sx = reset(bx, calm=False)
            for k_i in range(min(steps, 6)):
                sx, _ = step(bx, sx, torch.zeros(2, bx.nmv), k_i)
            if bool(sx.fail.any()) or not torch.isfinite(sx.y).all():
                failures.append(f"{tag}:step_fail")
    except Exception as exc:
        failures.append(f"canonical_unification:{type(exc).__name__}")

    elapsed = time.perf_counter() - t0
    n_checked = 1 + len(COMPOSITIONAL_CLASSES) + 5 + 3
    detail = (
        f"checked={n_checked} arenas (PhysicalField + {len(COMPOSITIONAL_CLASSES)} legacy comp + 5 ProcessBatch comp + boundary_quiet/ff_timing/sparse_header); "
        f"det=True, fork_parity=True, finite=True"
        if not failures
        else f"failures={failures}"
    )
    return GateResult(
        name="auxiliary_arenas_conformance",
        passed=(len(failures) == 0),
        detail=detail,
        elapsed_s=elapsed,
    )
