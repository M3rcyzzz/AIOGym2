"""Two-Round 3-Entrypoint Autonomous Closed-Loop Parity Suite for Issue #558 (2026-12-21T21:48:45Z).

Verifies that ONE unified public causal `obs` contract (`mv_write_auth`, `mv_write_window_open`,
`mv_ach_same_dim`, `mv_sp_readback`, `mv_write_point_pos`) + request-ID settlement aligns ALL THREE
AIO entrypoints with ZERO `batch.wiring_spec` peeking inside `AIOM4PublicController` or `ControlV1Session`:
  1. Training     (`HflashPretrainArena`)
  2. Public Bench (`PublicRunner` + unmodified `AIOM4PublicController`, `PRIVILEGED=False`)
  3. Delivery     (`ControlV1Session`, `aio.control/v1`)

Round 1 (Identical Already-Delivered Events):
  - Exact #558 (21:48:45Z) `(unwired, sp(auth=True), sp(auth=False))` 2-unit CPU parity across
    Training, Public Bench (`normalized` & `physical`), and Delivery (`ControlV1Session`):
    inputs, masks, first network move, and physical suggestions match `< 1e-6`;
    on `auth=False`: `0/16` valid in Training, `0/16` non-zero in Public Bench, `unavailable` in Delivery.
  - Exact #558 (21:48:45Z) 64-unit 6-zone ring `header` (`seeds 7411, 7531, 7663, 7777`, `units="physical"`)
    with UNMODIFIED `AIOM4PublicController` (ZERO monkeypatched `Masked` subclass):
    `0/384` SP divergences > `0.01`, and `max_diff < 1e-6` across all 832 channels.
  - Explicit unsupported check when wired public contract keys are absent (`require_wired_contract=True`).

Round 2 (Continuous Autonomous Closed-Loop Rollout, `steps=16`, ZERO pre-recorded external commands):
  Each entrypoint autonomously chooses every tick's action strictly from its OWN realized plant responses
  on thawed `freeze_pack` wired batches across ALL 4 regimes:
    1. Slow write (`period_ticks=4`): `authorized=32`, `write_windows=8`, open ticks match `< 1e-5`,
       closed ticks strictly `0.0` (`hold` / `write_window_closed` in Delivery).
    2. In-flight command delay (`delay_ticks=3`, `zero_delta_policy="no_send"`): autonomous actions,
       settled `effective_sp`, `packets_sent`, `settled_adopted`, `clipped==0`, and physical responses
       match `< 1e-5`, plus exact `#558` engineering-scale pulse settling cleanly with zero oscillation.
    3. Remote auth revoke & re-grant recovery: mid-episode auth loss + stale in-flight `auth_epoch`
       invalidation (`SETTLE_REJECTED_EPOCH`) + clean re-grant recovery across all 3 entrypoints (`< 1e-5`).
    4. Mixed wiring (`direct_actuator` + `outer_pi_sp` on dual-loop AND 13-port 6-zone ring `header`
       thawed from `freeze_pack`): autonomous trajectories match `< 1e-5` across all 3 entrypoints
       while genuinely diverging from the unwired legacy baseline.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pytest
import torch

from aio.m4.control_v1 import ControlV1Session, format_iso8601
from aio.m4.core import DirectPolicy, M4Config, decode as m4_decode, fast_inputs
from aio.m4.hflash_arena import HflashPretrainArena
from aio.m4.hflash_controller import (
    WIRED_PUBLIC_OBS_REQUIRED_KEYS,
    AIOM4PublicController,
    validate_wired_public_obs,
)
from aio.m4.obs_contract import build_obs_contract
from aio.m4.problem_slice import (
    WiringCoverageLedger,
    freeze_arena_problem,
    record_adopted_replay,
    slice_problem_arena,
)
from aio.m4.rl import roll as rl_roll
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import ProcessBatch
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import build as build_prior
from hflash.wiring import (
    SETTLE_ADOPTED,
    SETTLE_REJECTED_EPOCH,
    ChannelWiringSpec,
    compile_wiring_recipe,
    inspect_plant_port_capabilities,
    set_remote_auth,
)
from hflash.wiring_acceptance import (
    HEADER6_DEFAULT_KP,
    HEADER6_DEFAULT_TI,
    HEADER6_MV_NAMES,
    HEADER6_PV_NAMES,
)


# ---------------------------------------------------------------------------
# Deterministic Active Policy & Strict Public Builders
# ---------------------------------------------------------------------------
def _make_active_policy(
    *,
    size: str = "tiny",
    window: int = 16,
    refresh: int = 8,
    deadband: float = 0.02,
    seed: int = 5582026,
    head_std: float = 0.22,
) -> DirectPolicy:
    """Build a deterministic active `DirectPolicy` with non-zero readout weights (`archive=0`)."""
    torch.manual_seed(seed)
    cfg = M4Config(
        size=size,
        window=window,
        patch=8,
        refresh=refresh,
        fast=5,
        deadband=deadband,
        archive=0,
        rel_cv_encode=True,
    )
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, head_std)
        net.out[-1].weight.normal_(0.0, head_std)
    return net


def _make_single_loop_plant() -> Plant:
    P = Plant("wired_3entry_loop_558", dt=5.0, time_unit=60.0, substeps=2)
    u0 = P.mv("valve_pos", 0.0, 1.0, 0.13, 0.5)
    x0 = P.state("flow_pv", 0.5, lo=0.0, hi=1.0, scale=0.2)
    P.der(x0, 0.9 * u0 - 0.9 * x0)
    P.out("flow_pv", x0, range=(0.0, 1.0), band=0.05, track=True, target=(0.25, 0.75))
    return P


def _build_single_loop_wired_batch(
    n_units: int = 2,
    *,
    seed: int = 558101,
    wired: bool = True,
    initial_remote_auth: bool = True,
    period_ticks: int = 1,
    delay_ticks: int = 0,
    readback_source: str = "sp_readback",
    write_offset: float = 20.0,
    write_scale: float = 10.0,
    initial_sp: Optional[float] = 23.0,
    kp: float = 0.85,
    ti: float = 8.0,
) -> ProcessBatch:
    """Build a clean 1-MV mechanistic plant with distinct physical scale (`write_offset/write_scale`)."""
    P = _make_single_loop_plant()

    raw = build_mech(
        n_units,
        seed=seed,
        plants=[P],
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
        quiet=True,
    )
    if not wired:
        return raw

    specs = [
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="valve_0",
                write_tag="FIC0.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=kp,
                ti=ti,
                period_ticks=period_ticks,
                delay_ticks=delay_ticks,
                readback_source=readback_source,  # type: ignore[arg-type]
                write_offset=write_offset,
                write_scale=write_scale,
                initial_sp=initial_sp,
                initial_remote_auth=initial_remote_auth,
            )
        ]
        for _ in range(n_units)
    ]
    return compile_wiring_recipe(raw, specs)


def _compile_header6_named_wiring(
    b_hdr_base: ProcessBatch,
    *,
    pi_on_outflow: bool = True,
    remote_auth_by_mv: Optional[Mapping[str, bool]] = None,
) -> ProcessBatch:
    """Compile 13-port 6-zone ring header wiring via per-unit physical port names (`mv_name`/`inner_pv_name`)."""
    spec0 = b_hdr_base.public_spec(episode=0, units="physical")
    caps0 = inspect_plant_port_capabilities(b_hdr_base, episode=0)
    ch: list[ChannelWiringSpec] = []
    for canonical_pos, mv_nm in enumerate(HEADER6_MV_NAMES):
        pv_nm = HEADER6_PV_NAMES[canonical_pos]
        is_pi = (canonical_pos >= 7) if pi_on_outflow else (canonical_pos < 7)
        cap0 = caps0[spec0.mv_names.index(mv_nm)]
        auth_v = True if remote_auth_by_mv is None else bool(remote_auth_by_mv.get(mv_nm, True))
        ch.append(
            ChannelWiringSpec(
                mv_idx=None,
                mv_name=mv_nm,
                physical_device_id=f"HDR_{mv_nm}",
                write_tag=f"{mv_nm}_{'sp' if is_pi else 'cmd'}",
                write_unit=cap0.unit,
                role="outer_pi_sp" if is_pi else "direct_actuator",
                inner_pv_idx=None,
                inner_pv_name=pv_nm if is_pi else None,
                kp=float(HEADER6_DEFAULT_KP[canonical_pos]) if is_pi else 0.0,
                ti=float(HEADER6_DEFAULT_TI[canonical_pos]) if is_pi else 1e9,
                readback_source="sp_readback" if is_pi else "actuator_pos",
                fallback_on_remote_loss="inner_auto" if is_pi else "field_local_manual",
                initial_remote_auth=auth_v,
            )
        )
    return compile_wiring_recipe(b_hdr_base, ch)


def _freeze_and_thaw(
    batch: ProcessBatch,
    tmp_path: Path,
    name: str,
    *,
    plant_registry: Optional[Mapping[str, Any]] = None,
) -> ProcessBatch:
    pack_path = tmp_path / f"{name}.npz"
    entry = freeze_pack(batch, pack_path, suite_name=f"parity558-{name}")
    thawed_list, _ = thaw_pack(
        pack_path,
        expected_sha256=entry["sha256"],
        plant_registry=plant_registry,
    )
    return thawed_list[0]


# ---------------------------------------------------------------------------
# Strict Public Hflash-Physical -> ControlV1Session Bridge (ZERO wiring_spec!)
# ---------------------------------------------------------------------------
def _hflash_public_obs_to_v1_point_table(
    name: str,
    spec_phys: Any,
    obs0: Mapping[str, torch.Tensor],
    u_idx: int,
) -> dict[str, Any]:
    """Build an `aio.control/v1` point table strictly from public `PublicSpec` + tick-0 physical `obs`."""
    dt_s = float(obs0["dt"][u_idx].item())
    row_names = list(spec_phys.row_names)
    mv_names = list(spec_phys.mv_names)

    cv_tbl: dict[str, dict[str, Any]] = {}
    dv_tbl: dict[str, dict[str, Any]] = {}
    for i, rname in enumerate(row_names):
        if float(obs0["cv_mask"][u_idx, i].item()) <= 0.5:
            continue
        is_dv = float(obs0["cv_is_dv"][u_idx, i].item()) > 0.5
        is_zone = float(obs0["cv_is_zone"][u_idx, i].item()) > 0.5
        lo_i = float(obs0["cv_lo"][u_idx, i].item())
        hi_i = float(obs0["cv_hi"][u_idx, i].item())
        if is_dv:
            if hi_i <= lo_i + 1e-9:
                lo_i, hi_i = lo_i - 1.0, hi_i + 1.0
            dv_tbl[rname] = {"pv": f"{rname}.PV", "unit": "eu", "range": [lo_i, hi_i]}
        elif is_zone:
            zw = float(obs0["cv_zone_weight"][u_idx, i].item()) if "cv_zone_weight" in obs0 else 0.0
            pr = zw if zw > 0.0 else float(obs0["cv_priority"][u_idx, i].item())
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": "eu",
                "range": [lo_i, hi_i],
                "zone": {"low": lo_i, "high": hi_i},
                "priority": pr,
            }
        else:
            cv_tbl[rname] = {
                "pv": f"{rname}.PV",
                "unit": "eu",
                "range": [lo_i, hi_i],
                "limits": {"low": lo_i, "high": hi_i},
                "target": float(obs0["cv_target"][u_idx, i].item()),
                "tolerance": float(obs0["cv_tol"][u_idx, i].item()),
                "priority": float(obs0["cv_priority"][u_idx, i].item()),
            }

    same_dim_t = obs0.get("mv_ach_same_dim")
    mv_tbl: dict[str, dict[str, Any]] = {}
    for j, mname in enumerate(mv_names):
        if float(obs0["mv_mask"][u_idx, j].item()) <= 0.5:
            continue
        lo_j = float(obs0["mv_lo"][u_idx, j].item())
        hi_j = float(obs0["mv_hi"][u_idx, j].item())
        slew_j = float(obs0["mv_slew_nom"][u_idx, j].item())
        same_dim_j = True if same_dim_t is None else (float(same_dim_t[u_idx, j].item()) > 0.5)
        mv_entry: dict[str, Any] = {
            "kind": "direct",
            "command": f"{mname}.CMD",
            "applied": f"{mname}.APPLIED",
            "mode": f"{mname}.MODE",
            "write_allowed": f"{mname}.APC_OK",
            "actual_source": "valve_position" if same_dim_j else "none_unobserved",
            "unit": "eu",
            "range": [lo_j, hi_j],
            "limits": {"low": lo_j, "high": hi_j},
            "max_step": slew_j,
            "resolution": None,
        }
        if same_dim_j:
            mv_entry["actual"] = f"{mname}.ACTUAL"
        else:
            mv_entry["sp_readback"] = f"{mname}.SP_RB"
        mv_tbl[mname] = mv_entry

    links: list[dict[str, Any]] = []
    pairing = obs0["pairing"][u_idx]
    gain_sign = obs0["gain_sign"][u_idx]
    pair_sign = obs0["pair_sign"][u_idx] if obs0.get("pair_sign") is not None else None
    for i, rname in enumerate(row_names):
        if rname not in cv_tbl:
            continue
        for j, mname in enumerate(mv_names):
            if mname not in mv_tbl:
                continue
            ps_val = float(pair_sign[i, j].item()) if pair_sign is not None else 0.0
            p_link = float(pairing[i, j].item()) > 0.5
            if abs(ps_val) > 0.5:
                direction = "positive" if ps_val > 0.0 else "negative"
                links.append({"from": mname, "to": rname, "direction": direction})
            elif p_link:
                gs = float(gain_sign[j].item())
                direction = "positive" if gs > 0.5 else ("negative" if gs < -0.5 else "unknown")
                links.append({"from": mname, "to": rname, "direction": direction})

    pt: dict[str, Any] = {
        "version": "aio.control/v1",
        "id": f"parity558_{name}_u{u_idx}",
        "revision": "1",
        "period_s": dt_s,
        "max_age_s": max(2.0 * dt_s, 30.0),
        "ttl_s": dt_s,
        "cv": cv_tbl,
        "mv": mv_tbl,
        "links": links,
    }
    if dv_tbl:
        pt["dv"] = dv_tbl
    return pt


def _hflash_public_obs_to_v1_events(
    obs_p: Mapping[str, torch.Tensor],
    spec_phys: Any,
    u_idx: int,
    t_now: datetime,
    *,
    dt_s: float,
    prev_sent: Optional[Mapping[str, float]] = None,
) -> list[dict[str, Any]]:
    """Translate one public Hflash physical `Obs` slice for unit `u_idx` into causal `aio.control/v1` events."""
    ts = format_iso8601(t_now)
    evs: list[dict[str, Any]] = []
    for i, rname in enumerate(spec_phys.row_names):
        if float(obs_p["cv_mask"][u_idx, i].item()) <= 0.5:
            continue
        age_s = max(0.0, float(obs_p["cv_age"][u_idx, i].item()) * dt_s)
        t_samp = format_iso8601(t_now - timedelta(seconds=age_s))
        known = float(obs_p["cv_known"][u_idx, i].item()) > 0.5
        evs.append(
            {
                "signal": f"{rname}.pv",
                "value": float(obs_p["cv_value"][u_idx, i].item()),
                "sampled_at": t_samp,
                "available_at": ts,
                "quality": "good" if known else "bad",
            }
        )
        is_dv = float(obs_p["cv_is_dv"][u_idx, i].item()) > 0.5
        is_zone = float(obs_p["cv_is_zone"][u_idx, i].item()) > 0.5
        if not is_dv:
            lo_i = float(obs_p["cv_lo"][u_idx, i].item())
            hi_i = float(obs_p["cv_hi"][u_idx, i].item())
            if is_zone:
                evs.append({"signal": f"{rname}.zone_low", "value": lo_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.zone_high", "value": hi_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
            else:
                evs.append({"signal": f"{rname}.target", "value": float(obs_p["cv_target"][u_idx, i].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_low", "value": lo_i, "sampled_at": ts, "available_at": ts, "quality": "good"})
                evs.append({"signal": f"{rname}.limit_high", "value": hi_i, "sampled_at": ts, "available_at": ts, "quality": "good"})

    ach_t = obs_p.get("mv_achieved")
    ach_known_t = obs_p.get("mv_ach_known")
    sat_t = obs_p.get("mv_sat")
    same_dim_t = obs_p.get("mv_ach_same_dim")
    w_auth_t = obs_p.get("mv_write_auth")
    w_win_t = obs_p.get("mv_write_window_open")
    sp_rb_t = obs_p.get("mv_sp_readback")
    sp_rb_known_t = obs_p.get("mv_sp_readback_known")

    for j, mname in enumerate(spec_phys.mv_names):
        if float(obs_p["mv_mask"][u_idx, j].item()) <= 0.5:
            continue
        w_auth_j = True if w_auth_t is None else (float(w_auth_t[u_idx, j].item()) > 0.5)
        w_win_j = True if w_win_t is None else (float(w_win_t[u_idx, j].item()) > 0.5)
        same_dim_j = True if same_dim_t is None else (float(same_dim_t[u_idx, j].item()) > 0.5)
        evs.extend(
            [
                {"signal": f"{mname}.applied", "value": float(obs_p["mv_pos"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_low", "value": float(obs_p["mv_lo"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_high", "value": float(obs_p["mv_hi"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.write_allowed", "value": w_auth_j, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.write_window_open", "value": w_win_j, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
        if same_dim_j and ach_t is not None and ach_known_t is not None and float(ach_known_t[u_idx, j].item()) > 0.5:
            evs.append({"signal": f"{mname}.actual", "value": float(ach_t[u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
            if sat_t is not None:
                evs.append({"signal": f"{mname}.sat", "value": float(sat_t[u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
        if sp_rb_t is not None and sp_rb_known_t is not None and float(sp_rb_known_t[u_idx, j].item()) > 0.5:
            evs.append({"signal": f"{mname}.sp_readback", "value": float(sp_rb_t[u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"})
        if prev_sent is not None and mname in prev_sent:
            evs.append({"signal": f"{mname}.sent", "value": float(prev_sent[mname]), "sampled_at": ts, "available_at": ts, "quality": "good"})
            evs.append({"signal": f"{mname}.ack", "value": "accepted", "sampled_at": ts, "available_at": ts, "quality": "good"})
    return evs


# ---------------------------------------------------------------------------
# Autonomous Closed-Loop Drivers for All 3 Entrypoints
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_training_autonomous(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    auth_schedule: Optional[Mapping[int, Sequence[tuple[int, bool]]]] = None,
) -> dict[str, Any]:
    """Run Training (`HflashPretrainArena`) autonomously with deterministic `DirectPolicy`."""
    env = HflashPretrainArena.from_batch(
        net.cfg,
        batch,
        steps=steps,
        plan_steps=steps,
        seed=int(batch.seed[0].item()) if isinstance(batch.seed, torch.Tensor) else int(batch.seed),
        device="cpu",
        prior="full",
        history="cold_start",
        archive_k=0,
        guard_mode="adaptive",
        quiet=True,
    )
    b, c, m = env.b, env.c, env.m
    hist = env.hist.clone()
    ctx = None

    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    mus = torch.zeros((b, steps, m), dtype=torch.float32)
    rows = torch.zeros((b, steps, c + m, 10), dtype=torch.float32)
    ok_t = torch.zeros((b, steps), dtype=torch.bool)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    pkts_sent = 0
    set_adp = 0
    set_ep = 0
    set_clip = 0
    auth_ticks = 0
    win_ticks = 0

    for k in range(steps):
        if auth_schedule and k in auth_schedule:
            for mv_i, flag in auth_schedule[k]:
                env.set_remote_auth(mv_i, flag)
        if k == 0:
            hist = env.snap[:, None, :, :].expand(b, net.cfg.window + 1, c + m, 10).clone()
        else:
            hist = torch.cat((hist[:, 1:], env.snap[:, None]), dim=1)
        rows[:, k] = env.snap
        alive_pre = ~env.dead
        ok_t[:, k] = alive_pre & (env.mob > 0.5).any(dim=1)
        auth_ticks += int((alive_pre & (env.remote_auth > 0.5).any(dim=1)).sum().item())
        win_ticks += int(ok_t[:, k].sum().item())

        if ctx is None or (k % net.cfg.refresh == 0):
            ctx = net.context(hist, env.dt, env.prior, None)
        fast = fast_inputs(hist[:, -net.cfg.fast - 1 :], env.spec, c, spec_dim=int(net.cfg.spec_dim))
        mu = net.act(ctx, fast[:, None])[:, 0]
        a = m4_decode(mu, net.cfg.deadband).clamp(-1.0, 1.0) * (env.mob > 0.5).to(torch.float32)
        mus[:, k] = mu

        env.step(a)
        actions[:, k] = env.last_sent_action
        u_t[:, k] = env.last_adopted_u
        xv_t[:, k] = env.last_achieved_xv
        yt_t[:, k] = env.last_inner_pv
        eff_sp_t[:, k] = env.last_effective_sp
        pkts_sent += int(env.last_packet_sent.sum().item())
        set_adp += int((env.last_settled_status == SETTLE_ADOPTED).sum().item())
        set_ep += int((env.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())
        set_clip += int((env.last_settled_clipped & (env.last_settled_status == SETTLE_ADOPTED)).sum().item())

    return dict(
        actions=actions,
        mu=mus,
        rows=rows,
        ok=ok_t,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        packets_sent=pkts_sent,
        settled_adopted=set_adp,
        settled_rejected_epoch=set_ep,
        settled_clipped=set_clip,
        in_flight_final=int(env.last_in_flight_count.sum().item()),
        authorized_ticks=auth_ticks,
        write_window_ticks=win_ticks,
        env=env,
    )


@torch.no_grad()
def _run_public_bench_autonomous(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    units: str = "normalized",
    auth_schedule: Optional[Mapping[int, Sequence[tuple[int, bool]]]] = None,
) -> dict[str, Any]:
    """Run unmodified `AIOM4PublicController` (STRICT public `obs` only; ZERO `wiring_spec` access!)."""
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    is_wired = batch.wiring_spec is not None
    ctl = AIOM4PublicController(
        net,
        device="cpu",
        obs_contract=contract,
        use_archive_after_warmup=False,
        require_wired_contract=is_wired,
    )
    assert ctl.PRIVILEGED is False

    st = hflash_reset(batch, calm=True)
    ctl.reset(batch.public_spec(units=units, unpaired=False))  # type: ignore[arg-type]

    b, c, m = batch.n, batch.ncv, batch.nmv
    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    mus = torch.zeros((b, steps, m), dtype=torch.float32)
    rows = torch.zeros((b, steps, c + m, 10), dtype=torch.float32)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    mvm_pub = batch.c["mvm"].to(torch.float32)
    if batch.mv_perm is not None:
        mp = batch.mv_perm.long()
        mvm_pub = mvm_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(mvm_pub, -1, mp)

    for k in range(steps):
        if auth_schedule and k in auth_schedule:
            for mv_i, flag in auth_schedule[k]:
                st = set_remote_auth(st, mv_i, flag)
        obs = hflash_observe(batch, st, k, units=units, unpaired=False)  # type: ignore[arg-type]
        a = ctl.act(obs)
        assert ctl._last_encoded is not None
        rows[:, k] = ctl._last_encoded["row"]
        mus[:, k] = ctl._last_encoded["mu"]
        actions[:, k] = a

        st, _ = hflash_step(batch, st, a, k, guard_mode="adaptive", calm=True, unpermute=True)
        u_pub = st.u.to(torch.float32)
        xv_pub = st.xv.to(torch.float32)
        yt_pub = st.yt.to(torch.float32)
        if batch.mv_perm is not None:
            mp = batch.mv_perm.long()
            u_pub = u_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(u_pub, -1, mp)
            xv_pub = xv_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(xv_pub, -1, mp)
        if batch.row_perm is not None:
            rp = batch.row_perm.long()
            yt_pub = yt_pub.index_select(-1, rp) if rp.ndim == 1 else torch.gather(yt_pub, -1, rp)
        u_t[:, k] = u_pub
        xv_t[:, k] = xv_pub
        yt_t[:, k] = yt_pub
        if st.wiring_state is not None:
            esp = st.wiring_state.effective_sp.to(torch.float32)
            if batch.mv_perm is not None:
                mp = batch.mv_perm.long()
                esp = esp.index_select(-1, mp) if mp.ndim == 1 else torch.gather(esp, -1, mp)
            eff_sp_t[:, k] = esp * mvm_pub

    # When no mid-episode external mutation schedule is injected, also verify genuine `PublicRunner` matches bit-for-bit!
    runner_res = None
    if auth_schedule is None:
        ctl_runner = AIOM4PublicController(
            net,
            device="cpu",
            obs_contract=contract,
            use_archive_after_warmup=False,
            require_wired_contract=is_wired,
        )
        runner_res = PublicRunner(units=units, calm=True).run(batch, ctl_runner, steps=steps)  # type: ignore[arg-type]
        assert runner_res.final_state is not None
        assert torch.equal(runner_res.final_state.u, st.u)
        assert torch.equal(runner_res.final_state.yt, st.yt)
        if st.wiring_state is not None and runner_res.final_state.wiring_state is not None:
            assert torch.equal(runner_res.final_state.wiring_state.effective_sp, st.wiring_state.effective_sp)

    return dict(
        actions=actions,
        mu=mus,
        rows=rows,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        final_state=st,
        runner_result=runner_res,
        controller=ctl,
    )


@torch.no_grad()
def _run_delivery_v1_autonomous(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    name: str = "delivery",
    auth_schedule: Optional[Mapping[int, Sequence[tuple[int, bool]]]] = None,
) -> dict[str, Any]:
    """Run Delivery (`ControlV1Session`) autonomously per unit strictly from public physical `obs`."""
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    st = hflash_reset(batch, calm=True)
    obs0 = hflash_observe(batch, st, 0, units="physical", unpaired=False)

    b, c, m = batch.n, batch.ncv, batch.nmv
    specs_u = [batch.public_spec(episode=u_i, units="physical", unpaired=False) for u_i in range(b)]
    sessions: list[ControlV1Session] = []
    dt_by_u: list[float] = []
    for u_i in range(b):
        pt = _hflash_public_obs_to_v1_point_table(name, specs_u[u_i], obs0, u_i)
        sess = ControlV1Session(
            pt,
            policy=net,
            decision_mode="advisory",
            allow_independent_mv=True,
            obs_contract=contract,
            use_archive=False,
        )
        sessions.append(sess)
        dt_by_u.append(float(obs0["dt"][u_i].item()))

    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    prev_sent_by_u: list[Optional[dict[str, float]]] = [None for _ in range(b)]
    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    mus = torch.zeros((b, steps, m), dtype=torch.float32)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    statuses: list[list[dict[str, str]]] = [[{} for _ in range(steps)] for _ in range(b)]
    reasons: list[list[dict[str, Optional[str]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    mvm_pub = batch.c["mvm"].to(torch.float32)
    if batch.mv_perm is not None:
        mp = batch.mv_perm.long()
        mvm_pub = mvm_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(mvm_pub, -1, mp)

    for k in range(steps):
        if auth_schedule and k in auth_schedule:
            for mv_i, flag in auth_schedule[k]:
                st = set_remote_auth(st, mv_i, flag)
        obs_p = hflash_observe(batch, st, k, units="physical", unpaired=False)
        a_step = torch.zeros((b, m), dtype=torch.float32)
        for u_i in range(b):
            tk = t0 + timedelta(seconds=k * dt_by_u[u_i])
            evs = _hflash_public_obs_to_v1_events(
                obs_p,
                specs_u[u_i],
                u_i,
                tk,
                dt_s=dt_by_u[u_i],
                prev_sent=prev_sent_by_u[u_i],
            )
            sessions[u_i].ingest(evs)
            dec = sessions[u_i].suggest(tk)
            assert sessions[u_i]._last_infer_meta is not None
            mu_u = sessions[u_i]._last_infer_meta["mu_tensor"].reshape(-1)

            next_sent_u: dict[str, float] = {}
            active_j = 0
            for j, mname in enumerate(specs_u[u_i].mv_names):
                if float(obs_p["mv_mask"][u_i, j].item()) <= 0.5:
                    continue
                mus[u_i, k, j] = float(mu_u[active_j].item())
                active_j += 1
                mv_d = dec["moves"][mname]
                statuses[u_i][k][mname] = str(mv_d["status"])
                reasons[u_i][k][mname] = mv_d.get("reason")
                base_j = float(obs_p["mv_pos"][u_i, j].item())
                slew_j = max(1e-12, float(obs_p["mv_slew_nom"][u_i, j].item()))
                if mv_d["status"] == "suggest" and mv_d["delta"] is not None:
                    delta_j = float(mv_d["delta"])
                    a_step[u_i, j] = max(-1.0, min(1.0, delta_j / slew_j))
                    next_sent_u[mname] = base_j + delta_j
                else:
                    a_step[u_i, j] = 0.0
                    next_sent_u[mname] = base_j
            prev_sent_by_u[u_i] = next_sent_u

        actions[:, k] = a_step
        st, _ = hflash_step(batch, st, a_step, k, guard_mode="adaptive", calm=True, unpermute=True)
        u_pub = st.u.to(torch.float32)
        xv_pub = st.xv.to(torch.float32)
        yt_pub = st.yt.to(torch.float32)
        if batch.mv_perm is not None:
            mp = batch.mv_perm.long()
            u_pub = u_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(u_pub, -1, mp)
            xv_pub = xv_pub.index_select(-1, mp) if mp.ndim == 1 else torch.gather(xv_pub, -1, mp)
        if batch.row_perm is not None:
            rp = batch.row_perm.long()
            yt_pub = yt_pub.index_select(-1, rp) if rp.ndim == 1 else torch.gather(yt_pub, -1, rp)
        u_t[:, k] = u_pub
        xv_t[:, k] = xv_pub
        yt_t[:, k] = yt_pub
        if st.wiring_state is not None:
            esp = st.wiring_state.effective_sp.to(torch.float32)
            if batch.mv_perm is not None:
                mp = batch.mv_perm.long()
                esp = esp.index_select(-1, mp) if mp.ndim == 1 else torch.gather(esp, -1, mp)
            eff_sp_t[:, k] = esp * mvm_pub

    return dict(
        actions=actions,
        mu=mus,
        statuses=statuses,
        reasons=reasons,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        sessions=sessions,
        final_state=st,
    )


def _assert_3entry_parity(
    tr: Mapping[str, Any],
    pub_n: Mapping[str, Any],
    pub_p: Mapping[str, Any],
    deliv: Mapping[str, Any],
    *,
    atol: float = 1e-5,
    label: str = "",
) -> None:
    """Assert Training, Public Bench (normalized & physical), and Delivery match within `atol`."""
    for field in ("actions", "u", "xv", "yt", "eff_sp"):
        d_tn = float((tr[field] - pub_n[field]).abs().max().item())
        d_tp = float((tr[field] - pub_p[field]).abs().max().item())
        d_td = float((tr[field] - deliv[field]).abs().max().item())
        assert d_tn < atol, f"{label}: Train vs Public(norm) {field} max_diff={d_tn:.3e} >= {atol}"
        assert d_tp < atol, f"{label}: Train vs Public(phys) {field} max_diff={d_tp:.3e} >= {atol}"
        assert d_td < atol, f"{label}: Train vs Delivery(v1) {field} max_diff={d_td:.3e} >= {atol}"


# ---------------------------------------------------------------------------
# ROUND 1: Identical Already-Delivered Events & 64-Unit Header6 Check
# ---------------------------------------------------------------------------
def test_round1_3entry_parity_unwired_auth_true_and_auth_false() -> None:
    """Round 1a: Exact #558 (21:48:45Z) `(unwired, sp(auth=True), sp(auth=False))` 2-unit x 8-tick
    parity across Training, Public Bench (`normalized` & `physical`), and Delivery (`ControlV1Session`)."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558111, head_std=0.25)

    for label, wired, auth in (
        ("unwired", False, True),
        ("sp_auth_true", True, True),
        ("sp_auth_false", True, False),
    ):
        batch = _build_single_loop_wired_batch(
            2, seed=558112, wired=wired, initial_remote_auth=auth, readback_source="sp_readback"
        )
        tr = _run_training_autonomous(batch, net, steps=8)
        pub_n = _run_public_bench_autonomous(batch, net, steps=8, units="normalized")
        pub_p = _run_public_bench_autonomous(batch, net, steps=8, units="physical")
        deliv = _run_delivery_v1_autonomous(batch, net, steps=8, name=label)

        # Exact tick-0 input row, first network move `mu`, and action parity `< 1e-6`!
        assert float((tr["rows"][:, 0] - pub_n["rows"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["rows"][:, 0] - pub_p["rows"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - pub_n["mu"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - pub_p["mu"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - deliv["mu"][:, 0]).abs().max().item()) < 1e-6, label
        _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-6, label=label)

        # Also verify `rl_roll` `ep['ok']` matches exact writable ticks!
        env_rl = HflashPretrainArena.from_batch(
            net.cfg, batch, steps=8, plan_steps=8, seed=558112, history="cold_start", guard_mode="adaptive", quiet=True
        )
        ep = rl_roll(net, env_rl, steps=8, groups=1, seed=7, sigma=0.0)

        if not auth:
            # #558 (21:48:45Z): auth=False -> 0/16 valid in Training, 0/16 non-zero in Public Bench,
            # `unavailable` (`write_not_allowed`) in Delivery!
            assert int(ep["ok"].sum().item()) == 0
            assert int(tr["ok"].sum().item()) == 0
            assert int((pub_n["actions"].abs() > 0.0).sum().item()) == 0
            assert int((pub_p["actions"].abs() > 0.0).sum().item()) == 0
            assert int((deliv["actions"].abs() > 0.0).sum().item()) == 0
            for u_i in range(2):
                for k in range(8):
                    assert deliv["statuses"][u_i][k]["valve_pos"] == "unavailable"
                    assert deliv["reasons"][u_i][k]["valve_pos"] == "write_not_allowed"
        else:
            assert int(ep["ok"].sum().item()) == 16
            assert float(tr["actions"][:, 0].abs().min().item()) > 1e-3
            if wired:
                # SP readback is preserved on ControlV1Session `port_feedback` while execution gap stays 0!
                for u_i in range(2):
                    st_v1 = deliv["sessions"][u_i]._last_mv_states["valve_pos"]
                    assert st_v1["port_feedback"]["sp_readback"] is not None
                    assert st_v1["port_feedback"]["gap_defined"] is False


def test_round1_64unit_header6_physical_zero_sp_divergence_unmodified_controller() -> None:
    """Round 1b: Exact #558 (21:48:45Z) 64-unit 6-zone ring `header` test (`seeds 7411, 7531, 7663, 7777`,
    `units="physical"`) with UNMODIFIED `AIOM4PublicController` (NO monkeypatched `Masked` class!):
    0/384 SP channels diverge > 0.01 AND max_diff < 1e-6 across all 832 channels."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.0, seed=558640, head_std=0.22)
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    header_plant = build_compositional_plant("header", 6, "ring")

    total_channels = 0
    total_sp_channels = 0
    sp_div_gt_001 = 0
    max_diff_phys_vs_norm = 0.0
    max_diff_phys_vs_train = 0.0

    for seed in (7411, 7531, 7663, 7777):
        raw_hdr = build_mech(
            16,
            plants=[header_plant],
            seed=seed,
            dims="compact",
            nseg=1,
            canonical_order=False,
            permute_slots=False,
            quiet=True,
            add_delay=False,
            pace_range=(1.0, 1.0),
            fast_train=False,
        )
        wired_hdr = _compile_header6_named_wiring(raw_hdr, pi_on_outflow=True)

        # Unmodified `AIOM4PublicController` on `units="physical"` vs `units="normalized"`
        st_n = hflash_reset(wired_hdr, calm=True)
        st_p = hflash_reset(wired_hdr, calm=True)
        obs_n = hflash_observe(wired_hdr, st_n, 0, units="normalized", unpaired=False)
        obs_p = hflash_observe(wired_hdr, st_p, 0, units="physical", unpaired=False)

        ctl_n = AIOM4PublicController(net, device="cpu", obs_contract=contract, require_wired_contract=True)
        ctl_p = AIOM4PublicController(net, device="cpu", obs_contract=contract, require_wired_contract=True)
        assert ctl_n.PRIVILEGED is False and ctl_p.PRIVILEGED is False
        ctl_n.reset(wired_hdr.public_spec(units="normalized", unpaired=False))
        ctl_p.reset(wired_hdr.public_spec(units="physical", unpaired=False))

        a_n = ctl_n.act(obs_n)
        a_p = ctl_p.act(obs_p)

        # Training (`HflashPretrainArena`) tick-0 action
        tr = _run_training_autonomous(wired_hdr, net, steps=1)
        a_tr = tr["actions"][:, 0]

        diff_pn = (a_p - a_n).abs()
        diff_pt = (a_p - a_tr).abs()
        sp_mask = obs_p["mv_ach_same_dim"] < 0.5  # 6 outer_pi_sp channels per unit x 16 units = 96 per seed

        total_channels += int(diff_pn.numel())
        total_sp_channels += int(sp_mask.sum().item())
        sp_div_gt_001 += int((diff_pn[sp_mask] > 0.01).sum().item())
        max_diff_phys_vs_norm = max(max_diff_phys_vs_norm, float(diff_pn.max().item()))
        max_diff_phys_vs_train = max(max_diff_phys_vs_train, float(diff_pt.max().item()))

    assert total_channels == 64 * 13 == 832
    assert total_sp_channels == 64 * 6 == 384
    assert sp_div_gt_001 == 0, f"{sp_div_gt_001}/384 SP channels diverged > 0.01!"
    assert max_diff_phys_vs_norm < 1e-6, f"max_diff(phys vs norm)={max_diff_phys_vs_norm:.3e} >= 1e-6"
    assert max_diff_phys_vs_train < 1e-6, f"max_diff(phys vs train)={max_diff_phys_vs_train:.3e} >= 1e-6"


def test_round1_unsupported_wired_public_obs_fails_explicitly() -> None:
    """Round 1c: Missing required wired causal public `obs` keys raises explicit `ValueError`."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.0, seed=558199)
    batch_unw = _build_single_loop_wired_batch(2, seed=558199, wired=False)
    batch_w = _build_single_loop_wired_batch(2, seed=558199, wired=True)

    st_unw = hflash_reset(batch_unw, calm=True)
    obs_unw = hflash_observe(batch_unw, st_unw, 0, units="normalized", unpaired=False)
    for req_k in WIRED_PUBLIC_OBS_REQUIRED_KEYS:
        assert req_k not in obs_unw

    with pytest.raises(ValueError, match="Unsupported wired public observation"):
        validate_wired_public_obs(obs_unw)

    ctl_req = AIOM4PublicController(net, device="cpu", require_wired_contract=True)
    ctl_req.reset(batch_unw.public_spec(units="normalized"))
    with pytest.raises(ValueError, match="Unsupported wired public observation"):
        ctl_req.act(obs_unw)

    # Partial missing key (e.g. stripped `mv_ach_same_dim`) also fails explicitly!
    st_w = hflash_reset(batch_w, calm=True)
    obs_w = hflash_observe(batch_w, st_w, 0, units="normalized", unpaired=False)
    obs_partial = dict(obs_w)
    obs_partial.pop("mv_ach_same_dim")
    with pytest.raises(ValueError, match="mv_ach_same_dim"):
        ctl_req.act(obs_partial)

    # Complete wired public obs succeeds cleanly and maintains strict public isolation (zero wiring_spec/SimState refs)!
    ctl_req.reset(batch_w.public_spec(units="normalized"))
    a_ok = ctl_req.act(obs_w)
    assert torch.isfinite(a_ok).all()

    import aio.m4.control_v1 as cv1_mod
    import aio.m4.hflash_controller as hc_mod

    for mod in (hc_mod, cv1_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "hflash.wiring" not in src, f"{mod.__name__} must never import hflash.wiring"
        assert "wiring_spec" not in src, f"{mod.__name__} must never inspect batch.wiring_spec"
        assert "wiring_state" not in src, f"{mod.__name__} must never inspect state.wiring_state"


# ---------------------------------------------------------------------------
# ROUND 2: Continuous Autonomous Closed-Loop Rollout (ALL 4 Regimes, steps=16)
# ---------------------------------------------------------------------------
def test_round2_autonomous_3entry_slow_write_period4(tmp_path: Path) -> None:
    """Round 2.1: Autonomous closed-loop rollout (`steps=16`) under slow write (`period_ticks=4`)
    on a thawed `freeze_pack` wired batch: `authorized=32`, `write_windows=8`, all 3 entrypoints
    match `< 1e-5` on open ticks `{0, 4, 8, 12}` and strictly `0.0` on closed ticks."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558201, head_std=0.25)
    batch_raw = _build_single_loop_wired_batch(2, seed=558201, wired=True, period_ticks=4, delay_ticks=0)
    batch = _freeze_and_thaw(
        batch_raw,
        tmp_path,
        "period4",
        plant_registry={"wired_3entry_loop_558": _make_single_loop_plant},
    )

    tr = _run_training_autonomous(batch, net, steps=16)
    pub_n = _run_public_bench_autonomous(batch, net, steps=16, units="normalized")
    pub_p = _run_public_bench_autonomous(batch, net, steps=16, units="physical")
    deliv = _run_delivery_v1_autonomous(batch, net, steps=16, name="period4")

    assert tr["authorized_ticks"] == 32
    assert tr["write_window_ticks"] == 8
    assert int(tr["ok"].sum().item()) == 8
    assert 1 <= tr["packets_sent"] <= 8
    assert tr["packets_sent"] == tr["settled_adopted"]
    assert tr["settled_clipped"] == 0

    open_ticks = {0, 4, 8, 12}
    for k in range(16):
        if k in open_ticks:
            assert float(tr["actions"][:, k].abs().max().item()) > 1e-3
        else:
            assert float(tr["actions"][:, k].abs().max().item()) == 0.0
            assert float(pub_n["actions"][:, k].abs().max().item()) == 0.0
            assert float(pub_p["actions"][:, k].abs().max().item()) == 0.0
            assert float(deliv["actions"][:, k].abs().max().item()) == 0.0
            for u_i in range(2):
                assert deliv["statuses"][u_i][k]["valve_pos"] == "hold"
                assert deliv["reasons"][u_i][k]["valve_pos"] == "write_window_closed"

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, label="period4")

    # Also verify `rl_roll` `ep["ok"].sum() == 8` on the exact thawed pack!
    env_rl = HflashPretrainArena.from_batch(
        net.cfg, batch, steps=16, plan_steps=16, seed=558201, history="cold_start", guard_mode="adaptive", quiet=True
    )
    ep = rl_roll(net, env_rl, steps=16, groups=1, seed=19, sigma=0.05)
    assert int(ep["ok"].sum().item()) == 8


def test_round2_autonomous_3entry_inflight_delay3(tmp_path: Path) -> None:
    """Round 2.2: Autonomous closed-loop rollout (`steps=16`) under in-flight delay (`delay_ticks=3`,
    `zero_delta_policy='no_send'`) on a thawed `freeze_pack` wired batch, plus exact `#558` engineering
    pulse check (`23.0 + 0.25 * 0.13 * 10.0 = 23.325`, `clipped == 0`, zero oscillation)."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558202, head_std=0.22)
    batch_raw = _build_single_loop_wired_batch(
        2,
        seed=558202,
        wired=True,
        period_ticks=1,
        delay_ticks=3,
        write_offset=20.0,
        write_scale=10.0,
        initial_sp=23.0,
    )
    batch = _freeze_and_thaw(
        batch_raw,
        tmp_path,
        "delay3",
        plant_registry={"wired_3entry_loop_558": _make_single_loop_plant},
    )

    tr = _run_training_autonomous(batch, net, steps=16)
    pub_n = _run_public_bench_autonomous(batch, net, steps=16, units="normalized")
    pub_p = _run_public_bench_autonomous(batch, net, steps=16, units="physical")
    deliv = _run_delivery_v1_autonomous(batch, net, steps=16, name="delay3")

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, label="delay3")
    assert tr["authorized_ticks"] == 32
    assert tr["write_window_ticks"] == 32
    assert tr["packets_sent"] > 0
    assert tr["settled_adopted"] > 0
    assert tr["settled_clipped"] == 0
    assert tr["settled_adopted"] + tr["in_flight_final"] == tr["packets_sent"]
    assert tr["settled_adopted"] / float(tr["packets_sent"]) <= 1.0

    # Verify exact #558 `pulse(k=0)=0.25, pulse(k>0)=0` zero-oscillation settlement via replay + ledger!
    arena_p = HflashPretrainArena.from_batch(
        net.cfg, batch, steps=16, plan_steps=16, seed=558202, history="cold_start", guard_mode="adaptive", quiet=True
    )
    prob = freeze_arena_problem(arena_p, plan_steps=16)
    rep = record_adopted_replay(
        prob,
        lambda env, tick: torch.full_like(env.q, 0.25 if tick == 0 else 0.0),
        horizon=16,
        policy_name="pulse_delay3",
    )
    assert rep.summary["packets_sent"] == 2
    assert rep.summary["settled_adopted"] == 2
    assert rep.summary["settled_clipped"] == 0
    assert int(rep.command_clipped_mask.sum().item()) == 0
    assert rep.summary["in_flight_pending"] == 0
    assert rep.summary["acceptance_ratio"] == pytest.approx(1.0)
    # Engineering adopted_cmd settles cleanly to `23.0 + 0.25 * slew * 10.0` with ZERO oscillation!
    eff_sp_eng = 20.0 + rep.effective_sp[:, 3:, 0] * 10.0
    exp_sp_eng = (23.0 + 0.25 * batch.c["slew"][:, 0].to(torch.float32) * 10.0)[:, None].expand_as(eff_sp_eng)
    assert torch.allclose(eff_sp_eng, exp_sp_eng, atol=1e-4)
    assert float((eff_sp_eng - eff_sp_eng[:, :1]).abs().max().item()) == 0.0


def test_round2_autonomous_3entry_auth_revoke_and_regrant_recovery(tmp_path: Path) -> None:
    """Round 2.3: Mid-episode remote auth revoke (`k=4`) -> stale in-flight `auth_epoch` invalidation
    (`SETTLE_REJECTED_EPOCH`) -> re-grant (`k=10`) clean autonomous recovery across all 3 entrypoints."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558203, head_std=0.25)
    batch_raw = _build_single_loop_wired_batch(
        2, seed=558203, wired=True, period_ticks=1, delay_ticks=2, initial_remote_auth=True
    )
    batch = _freeze_and_thaw(
        batch_raw,
        tmp_path,
        "auth_revoke_regrant",
        plant_registry={"wired_3entry_loop_558": _make_single_loop_plant},
    )

    auth_sched = {
        4: [(0, False)],   # Revoke at k=4 (while packets sent at k=2..3 are still in flight!)
        10: [(0, True)],   # Re-grant at k=10
    }
    tr = _run_training_autonomous(batch, net, steps=16, auth_schedule=auth_sched)
    pub_n = _run_public_bench_autonomous(batch, net, steps=16, units="normalized", auth_schedule=auth_sched)
    pub_p = _run_public_bench_autonomous(batch, net, steps=16, units="physical", auth_schedule=auth_sched)
    deliv = _run_delivery_v1_autonomous(batch, net, steps=16, name="auth_revoke", auth_schedule=auth_sched)

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, label="auth_revoke_regrant")

    # Verify stale in-flight commands from k=2..3 were rejected via `SETTLE_REJECTED_EPOCH`!
    assert tr["settled_rejected_epoch"] >= 2
    assert tr["authorized_ticks"] == 2 * (4 + 6) == 20
    assert tr["write_window_ticks"] == 20

    # Revoked window k=4..9: all 3 entrypoints emit strictly 0.0 (`unavailable` in Delivery)
    for k in range(4, 10):
        assert float(tr["actions"][:, k].abs().max().item()) == 0.0
        assert float(pub_n["actions"][:, k].abs().max().item()) == 0.0
        assert float(deliv["actions"][:, k].abs().max().item()) == 0.0
        for u_i in range(2):
            assert deliv["statuses"][u_i][k]["valve_pos"] == "unavailable"
            assert deliv["reasons"][u_i][k]["valve_pos"] == "write_not_allowed"

    # Re-granted window k=10..15: autonomous actions resume and effective_sp updates again!
    assert float(tr["actions"][:, 10:].abs().max().item()) > 1e-3
    assert float((tr["eff_sp"][:, 15] - tr["eff_sp"][:, 9]).abs().max().item()) > 1e-4
    assert tr["settled_adopted"] > 0


def test_round2_autonomous_3entry_mixed_dual_and_header6_thawed_pack(tmp_path: Path) -> None:
    """Round 2.4: Autonomous closed-loop rollout (`steps=16`) across all 3 entrypoints on thawed
    `freeze_pack` mixed-wiring batches (`direct_actuator` + `outer_pi_sp + sp_readback`):
      (a) Dual-loop mixed wiring vs unwired legacy baseline contrast
      (b) 13-port 6-zone ring `header` (heterogeneous per-episode slot layout + mixed auth) vs unwired contrast."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558204, head_std=0.22)

    # ---- (a) Mixed dual-loop (ch0 = direct_actuator + actuator_pos, ch1 = outer_pi_sp + sp_readback) ----
    # Use a real 2-MV mechanistic plant (`qtank`) so BOTH `direct_actuator` and `outer_pi_sp` are active on every unit!
    b_dual_unw = build_mech(
        2,
        plants=["qtank"],
        seed=7201,
        dims="compact",
        nseg=1,
        canonical_order=True,
        permute_slots=False,
        quiet=True,
        fast_train=False,
    )
    assert bool((b_dual_unw.c["mvm"] > 0.5).all().item())
    caps_d = inspect_plant_port_capabilities(b_dual_unw)
    spec_d0 = b_dual_unw.public_spec(episode=0, units="physical")
    dual_specs = [
        ChannelWiringSpec(
            mv_idx=0,
            mv_name=spec_d0.mv_names[0],
            physical_device_id=caps_d[0].physical_device_id,
            write_tag="DUAL_V0.CMD",
            write_unit=caps_d[0].unit,
            role="direct_actuator",
            readback_source="actuator_pos",
            initial_remote_auth=True,
        ),
        ChannelWiringSpec(
            mv_idx=1,
            mv_name=spec_d0.mv_names[1],
            physical_device_id=caps_d[1].physical_device_id,
            write_tag="DUAL_V1.SP",
            write_unit=caps_d[1].unit,
            role="outer_pi_sp",
            inner_pv_idx=1,
            inner_pv_name=spec_d0.row_names[1],
            kp=0.5,
            ti=20.0,
            readback_source="sp_readback",
            initial_remote_auth=True,
        ),
    ]
    b_dual_wired = _freeze_and_thaw(compile_wiring_recipe(b_dual_unw, dual_specs), tmp_path, "dual_mixed")

    tr_d = _run_training_autonomous(b_dual_wired, net, steps=16)
    pn_d = _run_public_bench_autonomous(b_dual_wired, net, steps=16, units="normalized")
    pp_d = _run_public_bench_autonomous(b_dual_wired, net, steps=16, units="physical")
    dv_d = _run_delivery_v1_autonomous(b_dual_wired, net, steps=16, name="dual_mixed")
    _assert_3entry_parity(tr_d, pn_d, pp_d, dv_d, atol=1e-5, label="dual_mixed")

    # Contrast vs unwired baseline: wired trajectory genuinely differs from unwired physics!
    tr_d_unw = _run_training_autonomous(b_dual_unw, net, steps=16)
    assert float((tr_d["u"] - tr_d_unw["u"]).abs().max().item()) > 1e-3

    # ---- (b) 13-port 6-zone ring header (heterogeneous per-episode slots, mixed roles + mixed auth) ----
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_unw = build_mech(
        2,
        plants=[header_plant],
        seed=7301,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    assert (
        b_hdr_unw.public_spec(episode=0, units="physical").mv_names
        != b_hdr_unw.public_spec(episode=1, units="physical").mv_names
    )
    hdr_auth_map = {"u_in_6": False, "u_out_6": False}
    b_hdr_wired = _freeze_and_thaw(
        _compile_header6_named_wiring(b_hdr_unw, pi_on_outflow=True, remote_auth_by_mv=hdr_auth_map),
        tmp_path,
        "header6_ring_mixed",
    )

    tr_h = _run_training_autonomous(b_hdr_wired, net, steps=16)
    pn_h = _run_public_bench_autonomous(b_hdr_wired, net, steps=16, units="normalized")
    pp_h = _run_public_bench_autonomous(b_hdr_wired, net, steps=16, units="physical")
    dv_h = _run_delivery_v1_autonomous(b_hdr_wired, net, steps=16, name="header6_ring")
    _assert_3entry_parity(tr_h, pn_h, pp_h, dv_h, atol=1e-5, label="header6_ring_mixed")

    # Verify unauthorized ports (`u_in_6`, `u_out_6`) stay strictly 0.0 (`unavailable` in Delivery) on EVERY unit!
    for u_i in range(2):
        sp_u = b_hdr_wired.public_spec(episode=u_i, units="physical")
        for unauth_nm in ("u_in_6", "u_out_6"):
            j_u = sp_u.mv_names.index(unauth_nm)
            assert float(tr_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
            assert float(pp_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
            assert float(dv_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
            for k in range(16):
                assert dv_h["statuses"][u_i][k][unauth_nm] == "unavailable"
                assert dv_h["reasons"][u_i][k][unauth_nm] == "write_not_allowed"

    # Contrast vs unwired baseline on 13-port header!
    tr_h_unw = _run_training_autonomous(b_hdr_unw, net, steps=16)
    assert float((tr_h["u"] - tr_h_unw["u"]).abs().max().item()) > 1e-3
    assert float((tr_h["yt"] - tr_h_unw["yt"]).abs().max().item()) > 1e-4
