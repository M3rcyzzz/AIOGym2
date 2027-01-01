"""Final Acceptance 3-Entrypoint Proposed-Absolute Closed-Loop Parity Suite for Issue #558 (2026-12-21T23:08:27Z).

Verifies Single-Source Write-Point Projection across ALL THREE AIO entrypoints with ZERO
`batch.wiring_spec` / `state.wiring_state` peeking inside `AIOM4PublicController` or `ControlV1Session`,
ZERO test-side delta/slew cheating, and ZERO fabricated `sent`/`ack` events:
  1. Training     (`HflashPretrainArena`, stepping `command_mode="delta"`)
  2. Public Bench (`PublicRunner` + unmodified `AIOM4PublicController`, `PRIVILEGED=False`, `command_mode="delta"`)
  3. Delivery     (`ControlV1Session` projected via `aio.m4.wiring_v1_bridge`, sending ONLY
                   `move["proposed"]` via `command_mode="absolute"` and `command_mask`!)

Acceptance Matrix Covered:
  1. 64-seed single-loop `outer_pi_sp` `proposed`-absolute vs Training-delta vs Bench-delta
     under BOTH `(scale=1, offset=0)` and `(scale=10, offset=20)`: 0 opposite-direction moves,
     max target error `< 1e-6`.
  2. Unwired vs `sp_auth_true` vs `sp_auth_false` + 64-unit 6-zone ring `header` unmodified
     controller (`0/384` SP divergences > `0.01`, `max_diff < 1e-6`) + strict public isolation audit.
  3. All-direct (`direct_actuator`) & All-SP (`outer_pi_sp`) multi-step autonomous closed-loop (`< 1e-5`).
  4. Swapped mixed wiring on BOTH dual-loop (`direct/pid_sp` & `pid_sp/direct`) AND thawed
     13-port 6-zone ring `header` (`6 PI + 7 direct` & swapped `7 PI + 6 direct`, `< 1e-5`).
  5. Slow write (`period_ticks=4`): `authorized=32, writable_windows=8`, Delivery sends `proposed`
     ONLY on open windows, zero fake `sent`/`ack` on closed windows (`< 1e-5`).
  6. In-flight delay (`delay_ticks=3`, `zero_delta_policy="no_send"`) & remote auth revoke + re-grant
     (`SETTLE_REJECTED_EPOCH` recovery): Delivery sends `proposed` ONLY when authorized & non-zero delta,
     `sent`/`ack` strictly from real transport receipts, zero fake `sent`/`ack` while revoked or `no_send` (`< 1e-5`).
  7. Engineering-unit-only invariance: `(1, 0, norm)` vs `(10, 20, m3/h)` vs `(60, 0, t/h)` vs
     `(60000, 0, kg/h)` -> identical normalized action ratios (`< 1e-6`), exact affine-scaled `proposed`,
     and identical physical trajectories (`< 1e-5`).
  8. Incomplete/unknown write-point config rejection: missing `write_unit`, `write_scale`, `write_lo/hi`,
     `write_slew`, `write_tag`, `role="unknown"`, or missing wired obs keys raise explicit `ValueError`
     listing the missing fields (never guessing SP from lower-layer drive!).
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
from aio.m4.problem_slice import freeze_arena_problem, record_adopted_replay
from aio.m4.rl import roll as rl_roll
from aio.m4.wiring_v1_bridge import (
    StepTransportReceipt,
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
    extract_step_transport_receipt,
)
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import ProcessBatch
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    SETTLE_ADOPTED,
    SETTLE_NONE,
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
# Deterministic Active Policy & Plant Builders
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
    write_unit: str = "t/h",
    write_offset: float = 20.0,
    write_scale: float = 10.0,
    initial_sp: Optional[float] = 23.0,
    sp_lo: Optional[float] = None,
    sp_hi: Optional[float] = None,
    kp: float = 0.85,
    ti: float = 8.0,
) -> ProcessBatch:
    """Build a clean 1-MV mechanistic plant with explicit write-point engineering scaling."""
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
                write_unit=write_unit,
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
                sp_lo=sp_lo,
                sp_hi=sp_hi,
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
    """Compile 13-port 6-zone ring header wiring via per-unit physical port names (`mv_name`/`inner_pv_name`)
    with explicit, truthful engineering units & scales per write point."""
    ch: list[ChannelWiringSpec] = []
    for canonical_pos, mv_nm in enumerate(HEADER6_MV_NAMES):
        pv_nm = HEADER6_PV_NAMES[canonical_pos]
        is_pi = (canonical_pos >= 7) if pi_on_outflow else (canonical_pos < 7)
        auth_v = True if remote_auth_by_mv is None else bool(remote_auth_by_mv.get(mv_nm, True))
        if is_pi:
            # Distinct realistic engineering units per inner PV kind (`bar` for header pressure, `%` for tank level, `m3/h` for outflow)
            if pv_nm == "P_hdr":
                w_unit, w_off, w_sc = "bar", 0.8, 6.7
            elif pv_nm.startswith("L_tk_"):
                w_unit, w_off, w_sc = "%", 8.0, 84.0
            else:
                w_unit, w_off, w_sc = "m3/h", 0.2, 4.3
        else:
            w_unit, w_off, w_sc = "%", 0.0, 100.0
        ch.append(
            ChannelWiringSpec(
                mv_idx=None,
                mv_name=mv_nm,
                physical_device_id=f"HDR_{mv_nm}",
                write_tag=f"{mv_nm}_{'sp' if is_pi else 'cmd'}",
                write_unit=w_unit,
                write_offset=w_off,
                write_scale=w_sc,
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
# Unwired Legacy Helper (ONLY for unwired baseline contrast in Round 1a)
# ---------------------------------------------------------------------------
def _unwired_obs_to_v1_point_table(name: str, spec_phys: Any, obs0: Mapping[str, torch.Tensor], u_idx: int) -> dict[str, Any]:
    dt_s = float(obs0["dt"][u_idx].item())
    cv_tbl: dict[str, dict[str, Any]] = {}
    for i, rname in enumerate(spec_phys.row_names):
        if float(obs0["cv_mask"][u_idx, i].item()) <= 0.5:
            continue
        lo_i = float(obs0["cv_lo"][u_idx, i].item())
        hi_i = float(obs0["cv_hi"][u_idx, i].item())
        cv_tbl[rname] = {
            "pv": f"{rname}.PV",
            "unit": "eu",
            "range": [lo_i, hi_i],
            "limits": {"low": lo_i, "high": hi_i},
            "target": float(obs0["cv_target"][u_idx, i].item()),
            "tolerance": float(obs0["cv_tol"][u_idx, i].item()),
            "priority": float(obs0["cv_priority"][u_idx, i].item()),
        }
    mv_tbl: dict[str, dict[str, Any]] = {}
    for j, mname in enumerate(spec_phys.mv_names):
        if float(obs0["mv_mask"][u_idx, j].item()) <= 0.5:
            continue
        lo_j = float(obs0["mv_lo"][u_idx, j].item())
        hi_j = float(obs0["mv_hi"][u_idx, j].item())
        mv_tbl[mname] = {
            "kind": "direct",
            "command": f"{mname}.CMD",
            "applied": f"{mname}.APPLIED",
            "actual": f"{mname}.ACTUAL",
            "actual_source": "valve_position",
            "mode": f"{mname}.MODE",
            "write_allowed": f"{mname}.APC_OK",
            "unit": "eu",
            "range": [lo_j, hi_j],
            "limits": {"low": lo_j, "high": hi_j},
            "max_step": float(obs0["mv_slew_nom"][u_idx, j].item()),
            "resolution": None,
        }
    links: list[dict[str, Any]] = []
    pairing = obs0["pairing"][u_idx]
    gain_sign = obs0["gain_sign"][u_idx]
    for i, rname in enumerate(spec_phys.row_names):
        if rname not in cv_tbl:
            continue
        for j, mname in enumerate(spec_phys.mv_names):
            if mname not in mv_tbl:
                continue
            if float(pairing[i, j].item()) > 0.5:
                gs = float(gain_sign[j].item())
                direction = "positive" if gs > 0.5 else ("negative" if gs < -0.5 else "unknown")
                links.append({"from": mname, "to": rname, "direction": direction})
    return {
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


def _unwired_obs_to_v1_events(
    obs_p: Mapping[str, torch.Tensor],
    spec_phys: Any,
    u_idx: int,
    t_now: datetime,
    *,
    dt_s: float,
    prev_sent: Optional[Mapping[str, float]] = None,
) -> list[dict[str, Any]]:
    ts = format_iso8601(t_now)
    evs: list[dict[str, Any]] = []
    for i, rname in enumerate(spec_phys.row_names):
        if float(obs_p["cv_mask"][u_idx, i].item()) <= 0.5:
            continue
        age_s = max(0.0, float(obs_p["cv_age"][u_idx, i].item()))
        t_samp = format_iso8601(t_now - timedelta(seconds=age_s))
        known = float(obs_p["cv_known"][u_idx, i].item()) > 0.5
        evs.extend(
            [
                {"signal": f"{rname}.pv", "value": float(obs_p["cv_value"][u_idx, i].item()), "sampled_at": t_samp, "available_at": ts, "quality": "good" if known else "bad"},
                {"signal": f"{rname}.target", "value": float(obs_p["cv_target"][u_idx, i].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{rname}.limit_low", "value": float(obs_p["cv_lo"][u_idx, i].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{rname}.limit_high", "value": float(obs_p["cv_hi"][u_idx, i].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
    for j, mname in enumerate(spec_phys.mv_names):
        if float(obs_p["mv_mask"][u_idx, j].item()) <= 0.5:
            continue
        evs.extend(
            [
                {"signal": f"{mname}.applied", "value": float(obs_p["mv_pos"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_low", "value": float(obs_p["mv_lo"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.limit_high", "value": float(obs_p["mv_hi"][u_idx, j].item()), "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.write_allowed", "value": True, "sampled_at": ts, "available_at": ts, "quality": "good"},
                {"signal": f"{mname}.mode", "value": "auto", "sampled_at": ts, "available_at": ts, "quality": "good"},
            ]
        )
        if prev_sent is not None and mname in prev_sent:
            evs.append({"signal": f"{mname}.sent", "value": float(prev_sent[mname]), "sampled_at": ts, "available_at": ts, "quality": "good"})
            evs.append({"signal": f"{mname}.ack", "value": "accepted", "sampled_at": ts, "available_at": ts, "quality": "good"})
    return evs


# ---------------------------------------------------------------------------
# Autonomous Closed-Loop Drivers for ALL 3 Entrypoints
# ---------------------------------------------------------------------------
def _perm_mv_pub(batch: ProcessBatch, t: torch.Tensor) -> torch.Tensor:
    out = t.to(torch.float32)
    if batch.mv_perm is not None:
        mp = batch.mv_perm.long()
        out = out.index_select(-1, mp) if mp.ndim == 1 else torch.gather(out, -1, mp)
    return out


def _perm_cv_pub(batch: ProcessBatch, t: torch.Tensor) -> torch.Tensor:
    out = t.to(torch.float32)
    if batch.row_perm is not None:
        rp = batch.row_perm.long()
        out = out.index_select(-1, rp) if rp.ndim == 1 else torch.gather(out, -1, rp)
    return out


@torch.no_grad()
def _run_training_autonomous(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    auth_schedule: Optional[Mapping[int, Sequence[tuple[int, bool]]]] = None,
) -> dict[str, Any]:
    """Run Training (`HflashPretrainArena`, stepping `command_mode="delta"`) autonomously."""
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
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])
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
        if env._state.wiring_state is not None:
            adopted_cmd_t[:, k] = _perm_mv_pub(batch, env._state.wiring_state.adopted_cmd) * mvm_pub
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
        adopted_cmd=adopted_cmd_t,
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
    """Run unmodified `AIOM4PublicController` (STRICT public `obs` only; `command_mode="delta"`)."""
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
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])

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

        st, _ = hflash_step(batch, st, a, k, guard_mode="adaptive", calm=True, unpermute=True, command_mode="delta")
        u_t[:, k] = _perm_mv_pub(batch, st.u)
        xv_t[:, k] = _perm_mv_pub(batch, st.xv)
        yt_t[:, k] = _perm_cv_pub(batch, st.yt)
        if st.wiring_state is not None:
            eff_sp_t[:, k] = _perm_mv_pub(batch, st.wiring_state.effective_sp) * mvm_pub
            adopted_cmd_t[:, k] = _perm_mv_pub(batch, st.wiring_state.adopted_cmd) * mvm_pub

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
        adopted_cmd=adopted_cmd_t,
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
    """Run Delivery (`ControlV1Session`) autonomously per unit.

    CRITICAL ZERO-CHEAT GUARANTEE (wired batches):
      - Point table compiled strictly from `build_v1_point_table_from_wiring(...)`.
      - Events compiled strictly from `build_v1_events_from_wiring(..., prev_step_transport=...)`.
      - Stepping sends ONLY `move["proposed"]` via `command_mode="absolute"` and `command_mask`
        (NEVER dividing `delta` by drive slew, NEVER calling `command_mode="delta"`, NEVER sending
        a command on `"hold"` / `"unavailable"`, and NEVER fabricating `sent` or `ack`!).
    """
    is_wired = batch.wiring_spec is not None
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    st = hflash_reset(batch, calm=True)
    obs0 = hflash_observe(batch, st, 0, units="physical", unpaired=False)

    b, c, m = batch.n, batch.ncv, batch.nmv
    specs_u = [batch.public_spec(episode=u_i, units="physical", unpaired=False) for u_i in range(b)]
    sessions: list[ControlV1Session] = []
    point_tables: list[dict[str, Any]] = []
    dt_by_u: list[float] = []
    for u_i in range(b):
        if is_wired:
            pt = build_v1_point_table_from_wiring(f"parity558_{name}", batch, obs0, episode=u_i, units="physical")
        else:
            pt = _unwired_obs_to_v1_point_table(name, specs_u[u_i], obs0, u_i)
        point_tables.append(pt)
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
    prev_transport_by_u: list[Optional[dict[str, StepTransportReceipt]]] = [None for _ in range(b)]
    prev_sent_unw: list[Optional[dict[str, float]]] = [None for _ in range(b)]

    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    proposed_t = torch.full((b, steps, m), float("nan"), dtype=torch.float32)
    sent_mask_t = torch.zeros((b, steps, m), dtype=torch.bool)
    mus = torch.zeros((b, steps, m), dtype=torch.float32)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    statuses: list[list[dict[str, str]]] = [[{} for _ in range(steps)] for _ in range(b)]
    reasons: list[list[dict[str, Optional[str]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    sent_events_per_tick: list[list[dict[str, int]]] = [[{} for _ in range(steps)] for _ in range(b)]
    ack_events_per_tick: list[list[dict[str, list[str]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])
    pkts_sent = 0
    set_adp = 0
    set_ep = 0

    for k in range(steps):
        if auth_schedule and k in auth_schedule:
            for mv_i, flag in auth_schedule[k]:
                st = set_remote_auth(st, mv_i, flag)
        obs_p = hflash_observe(batch, st, k, units="physical", unpaired=False)

        proposed_step = torch.zeros((b, m), dtype=torch.float64)
        send_mask_step = torch.zeros((b, m), dtype=torch.bool)
        unw_action_step = torch.zeros((b, m), dtype=torch.float32)

        for u_i in range(b):
            tk = t0 + timedelta(seconds=k * dt_by_u[u_i])
            if is_wired:
                evs = build_v1_events_from_wiring(
                    batch,
                    obs_p,
                    st,
                    u_i,
                    tk,
                    dt_s=dt_by_u[u_i],
                    prev_step_transport=prev_transport_by_u[u_i],
                )
            else:
                evs = _unwired_obs_to_v1_events(
                    obs_p, specs_u[u_i], u_i, tk, dt_s=dt_by_u[u_i], prev_sent=prev_sent_unw[u_i]
                )

            # Audit exact emitted `sent` and `ack` events per MV for zero-fake-event assertions!
            for ev in evs:
                sig = str(ev["signal"])
                if sig.endswith(".sent"):
                    mn = sig[:-5]
                    sent_events_per_tick[u_i][k][mn] = sent_events_per_tick[u_i][k].get(mn, 0) + 1
                elif sig.endswith(".ack"):
                    mn = sig[:-4]
                    ack_events_per_tick[u_i][k].setdefault(mn, []).append(str(ev["value"]))

            sessions[u_i].ingest(evs)
            dec = sessions[u_i].suggest(tk)
            assert sessions[u_i]._last_infer_meta is not None
            mu_u = sessions[u_i]._last_infer_meta["mu_tensor"].reshape(-1)

            next_sent_unw_u: dict[str, float] = {}
            active_j = 0
            for j, mname in enumerate(specs_u[u_i].mv_names):
                if float(obs_p["mv_mask"][u_i, j].item()) <= 0.5:
                    continue
                mus[u_i, k, j] = float(mu_u[active_j].item())
                active_j += 1
                mv_d = dec["moves"][mname]
                statuses[u_i][k][mname] = str(mv_d["status"])
                reasons[u_i][k][mname] = mv_d.get("reason")
                if is_wired:
                    wp_slew_j = max(1e-12, float(obs_p["mv_write_point_slew_nom"][u_i, j].item()))
                    if mv_d["status"] == "suggest" and mv_d["proposed"] is not None:
                        prop_val = float(mv_d["proposed"])
                        proposed_step[u_i, j] = prop_val
                        send_mask_step[u_i, j] = True
                        proposed_t[u_i, k, j] = prop_val
                        actions[u_i, k, j] = max(-1.0, min(1.0, float(mv_d["delta"]) / wp_slew_j))
                    else:
                        if mv_d["proposed"] is not None:
                            proposed_t[u_i, k, j] = float(mv_d["proposed"])
                        actions[u_i, k, j] = 0.0
                else:
                    base_j = float(obs_p["mv_pos"][u_i, j].item())
                    slew_j = max(1e-12, float(obs_p["mv_slew_nom"][u_i, j].item()))
                    if mv_d["status"] == "suggest" and mv_d["delta"] is not None:
                        delta_j = float(mv_d["delta"])
                        unw_action_step[u_i, j] = max(-1.0, min(1.0, delta_j / slew_j))
                        next_sent_unw_u[mname] = base_j + delta_j
                    else:
                        unw_action_step[u_i, j] = 0.0
                        next_sent_unw_u[mname] = base_j
            prev_sent_unw[u_i] = next_sent_unw_u

        sent_mask_t[:, k] = send_mask_step
        if is_wired:
            # STRICT PROPOSED-ABSOLUTE STEPPING: sends ONLY `move["proposed"]` with `command_mode="absolute"`!
            st, _ = hflash_step(
                batch,
                st,
                proposed_step.to(dtype=batch.dtype),
                k,
                guard_mode="adaptive",
                calm=True,
                unpermute=True,
                command_mode="absolute",
                command_mask=send_mask_step,
            )
            for u_i in range(b):
                prev_transport_by_u[u_i] = extract_step_transport_receipt(batch, st, episode=u_i)
            assert st.wiring_state is not None
            pkts_sent += int(st.wiring_state.last_packet_sent.sum().item())
            set_adp += int((st.wiring_state.last_settled_status == SETTLE_ADOPTED).sum().item())
            set_ep += int((st.wiring_state.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())
        else:
            actions[:, k] = unw_action_step
            st, _ = hflash_step(batch, st, unw_action_step, k, guard_mode="adaptive", calm=True, unpermute=True)

        u_t[:, k] = _perm_mv_pub(batch, st.u)
        xv_t[:, k] = _perm_mv_pub(batch, st.xv)
        yt_t[:, k] = _perm_cv_pub(batch, st.yt)
        if st.wiring_state is not None:
            eff_sp_t[:, k] = _perm_mv_pub(batch, st.wiring_state.effective_sp) * mvm_pub
            adopted_cmd_t[:, k] = _perm_mv_pub(batch, st.wiring_state.adopted_cmd) * mvm_pub

    return dict(
        actions=actions,
        proposed=proposed_t,
        sent_mask=sent_mask_t,
        mu=mus,
        statuses=statuses,
        reasons=reasons,
        sent_events_per_tick=sent_events_per_tick,
        ack_events_per_tick=ack_events_per_tick,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        adopted_cmd=adopted_cmd_t,
        packets_sent=pkts_sent,
        settled_adopted=set_adp,
        settled_rejected_epoch=set_ep,
        point_tables=point_tables,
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
    adopted_scale: float = 1.0,
    label: str = "",
) -> None:
    """Assert Training (delta), Public Bench (norm & phys delta), and Delivery (`proposed`-absolute) match."""
    for field in ("actions", "u", "xv", "yt", "eff_sp", "adopted_cmd"):
        tol = atol * max(1.0, float(adopted_scale)) if field == "adopted_cmd" else atol
        d_tn = float((tr[field] - pub_n[field]).abs().max().item())
        d_tp = float((tr[field] - pub_p[field]).abs().max().item())
        d_td = float((tr[field] - deliv[field]).abs().max().item())
        assert d_tn < tol, f"{label}: Train vs Public(norm) {field} max_diff={d_tn:.3e} >= {tol}"
        assert d_tp < tol, f"{label}: Train vs Public(phys) {field} max_diff={d_tp:.3e} >= {tol}"
        assert d_td < tol, f"{label}: Train vs Delivery(proposed-abs) {field} max_diff={d_td:.3e} >= {tol}"


# ---------------------------------------------------------------------------
# 1. Exact #558 (23:08:27Z) 64-Seed Single-Loop outer_pi_sp Proposed-Absolute Parity
# ---------------------------------------------------------------------------
def test_round1_64seed_outer_pi_sp_proposed_absolute_zero_opposite_direction() -> None:
    """Exact #558 (23:08:27Z) 64-seed reproducer on single-loop `outer_pi_sp` (`FIC0.SP`) under
    BOTH `(scale=1.0, offset=0.0, initial_sp=0.3)` AND `(scale=10.0, offset=20.0, initial_sp=23.0)`:
    Delivery sends ONLY `move["proposed"]` via `command_mode="absolute"`.
    Asserts 0 opposite-direction moves and max target/state error `< 1e-6` across all 64 seeds."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558641, head_std=0.25)

    for scale, offset, init_sp, unit in (
        (1.0, 0.0, 0.3, "norm"),
        (10.0, 20.0, 23.0, "t/h"),
    ):
        moved_seeds = 0
        opposite_dir = 0
        max_target_err = 0.0
        max_state_err = 0.0
        distinct_drive_vs_sp_count = 0

        for seed_i in range(64):
            b = _build_single_loop_wired_batch(
                1,
                seed=1000 + seed_i,
                wired=True,
                write_unit=unit,
                write_scale=scale,
                write_offset=offset,
                initial_sp=init_sp,
            )
            st0 = hflash_reset(b, calm=True)
            assert st0.wiring_state is not None
            sp0_eng = float(st0.wiring_state.adopted_cmd[0, 0].item())
            drv0_norm = float(st0.wiring_state.drive_cmd[0, 0].item())
            sp0_norm = float(st0.wiring_state.effective_sp[0, 0].item())
            if abs(drv0_norm - sp0_norm) > 0.05:
                distinct_drive_vs_sp_count += 1

            tr = _run_training_autonomous(b, net, steps=1)
            pub_n = _run_public_bench_autonomous(b, net, steps=1, units="normalized")
            pub_p = _run_public_bench_autonomous(b, net, steps=1, units="physical")
            deliv = _run_delivery_v1_autonomous(b, net, steps=1, name=f"seed{seed_i}")

            # Verify point table is truly `kind="pid_sp"` with write-point coordinates, NOT lower-layer drive!
            mv_cfg = deliv["point_tables"][0]["mv"]["valve_pos"]
            assert mv_cfg["kind"] == "pid_sp"
            assert mv_cfg["command"] == "FIC0.SP"
            assert mv_cfg["write_address"] == "FIC0.SP"
            assert mv_cfg["unit"] == unit
            assert mv_cfg["range"] == pytest.approx([offset, offset + scale], abs=1e-6)
            assert mv_cfg["drive_limits"]["lo"] == pytest.approx(0.05, abs=1e-6)
            assert mv_cfg["drive_limits"]["hi"] == pytest.approx(0.95, abs=1e-6)

            tr_sp = float(tr["adopted_cmd"][0, 0, 0].item())
            pn_sp = float(pub_n["adopted_cmd"][0, 0, 0].item())
            pp_sp = float(pub_p["adopted_cmd"][0, 0, 0].item())
            dv_sp = float(deliv["adopted_cmd"][0, 0, 0].item())

            d_tr = tr_sp - sp0_eng
            d_dv = dv_sp - sp0_eng
            if abs(d_tr) > 1e-6:
                moved_seeds += 1
                if d_tr * d_dv < 0.0:
                    opposite_dir += 1

            max_target_err = max(max_target_err, abs(tr_sp - dv_sp), abs(tr_sp - pn_sp), abs(tr_sp - pp_sp))
            for f in ("u", "xv", "yt", "eff_sp"):
                max_state_err = max(
                    max_state_err,
                    float((tr[f] - deliv[f]).abs().max().item()),
                    float((tr[f] - pub_p[f]).abs().max().item()),
                )

        assert distinct_drive_vs_sp_count >= 50, "Expected drive_cmd != effective_sp across seeds"
        assert moved_seeds >= 40, f"Expected active policy to move on most seeds, got {moved_seeds}/64"
        assert opposite_dir == 0, f"scale={scale}, offset={offset}: {opposite_dir}/{moved_seeds} opposite-direction moves!"
        assert max_target_err < 1e-6 * max(1.0, scale), f"scale={scale}: max_target_err={max_target_err:.3e}"
        assert max_state_err < 1e-6, f"scale={scale}: max_state_err={max_state_err:.3e}"


# ---------------------------------------------------------------------------
# 2. Round 1a/1b/1c: Unwired vs Auth, 64-Unit Header6, Isolation Guard
# ---------------------------------------------------------------------------
def test_round1_3entry_parity_unwired_auth_true_and_auth_false() -> None:
    """Round 1a: `(unwired, sp(auth=True), sp(auth=False))` 2-unit x 8-tick parity across Training,
    Public Bench (`normalized` & `physical`), and Delivery (`proposed`-absolute on wired)."""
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

        assert float((tr["rows"][:, 0] - pub_n["rows"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["rows"][:, 0] - pub_p["rows"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - pub_n["mu"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - pub_p["mu"][:, 0]).abs().max().item()) < 1e-6, label
        assert float((tr["mu"][:, 0] - deliv["mu"][:, 0]).abs().max().item()) < 1e-6, label
        _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=10.0, label=label)

        env_rl = HflashPretrainArena.from_batch(
            net.cfg, batch, steps=8, plan_steps=8, seed=558112, history="cold_start", guard_mode="adaptive", quiet=True
        )
        ep = rl_roll(net, env_rl, steps=8, groups=1, seed=7, sigma=0.0)

        if not auth:
            assert int(ep["ok"].sum().item()) == 0
            assert int(tr["ok"].sum().item()) == 0
            assert int((pub_n["actions"].abs() > 0.0).sum().item()) == 0
            assert int((pub_p["actions"].abs() > 0.0).sum().item()) == 0
            assert int((deliv["actions"].abs() > 0.0).sum().item()) == 0
            assert deliv["packets_sent"] == 0
            for u_i in range(2):
                for k in range(8):
                    assert deliv["statuses"][u_i][k]["valve_pos"] == "unavailable"
                    assert deliv["reasons"][u_i][k]["valve_pos"] == "write_not_allowed"
                    # ZERO fake `sent` or `ack` events when unauthorized!
                    assert deliv["sent_events_per_tick"][u_i][k] == {}
                    assert deliv["ack_events_per_tick"][u_i][k] == {}
        else:
            assert int(ep["ok"].sum().item()) == 16
            assert float(tr["actions"][:, 0].abs().min().item()) > 1e-3
            if wired:
                assert deliv["packets_sent"] == tr["packets_sent"]
                for u_i in range(2):
                    st_v1 = deliv["sessions"][u_i]._last_mv_states["valve_pos"]
                    assert st_v1["port_feedback"]["sp_readback"] is not None
                    assert st_v1["port_feedback"]["gap_defined"] is False
                    assert abs(st_v1["port_feedback"]["sp_readback"] - st_v1["port_feedback"]["applied"]) < 1e-5


def test_round1_64unit_header6_physical_zero_sp_divergence_unmodified_controller() -> None:
    """Round 1b: 64-unit 6-zone ring `header` (`seeds 7411, 7531, 7663, 7777`, `units="physical"`)
    with UNMODIFIED `AIOM4PublicController`: 0/384 SP channels diverge > 0.01 AND max_diff < 1e-6."""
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

        tr = _run_training_autonomous(wired_hdr, net, steps=1)
        a_tr = tr["actions"][:, 0]

        diff_pn = (a_p - a_n).abs()
        diff_pt = (a_p - a_tr).abs()
        sp_mask = obs_p["mv_ach_same_dim"] < 0.5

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
    """Round 1c: Missing required wired causal public `obs` keys raises explicit `ValueError`,
    and deployment controllers remain 100% isolated from `hflash.wiring` / `wiring_spec` / `wiring_state`."""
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

    st_w = hflash_reset(batch_w, calm=True)
    obs_w = hflash_observe(batch_w, st_w, 0, units="normalized", unpaired=False)
    obs_partial = dict(obs_w)
    obs_partial.pop("mv_write_point_pos")
    with pytest.raises(ValueError, match="mv_write_point_pos"):
        ctl_req.act(obs_partial)

    ctl_req.reset(batch_w.public_spec(units="normalized"))
    a_ok = ctl_req.act(obs_w)
    assert torch.isfinite(a_ok).all()

    import aio.m4.control_v1 as cv1_mod
    import aio.m4.hflash_controller as hc_mod
    import hflash.wiring as hf_wiring_mod

    for mod in (hc_mod, cv1_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "hflash.wiring" not in src, f"{mod.__name__} must never import hflash.wiring"
        assert "wiring_spec" not in src, f"{mod.__name__} must never inspect batch.wiring_spec"
        assert "wiring_state" not in src, f"{mod.__name__} must never inspect state.wiring_state"

    wf_src = Path(hf_wiring_mod.__file__).read_text(encoding="utf-8")
    assert "import aio" not in wf_src and "from aio" not in wf_src, "hflash.wiring must stay 100% pure"


# ---------------------------------------------------------------------------
# 3. Round 2: All-Direct & All-SP Multi-Step Proposed-Absolute Parity
# ---------------------------------------------------------------------------
def test_round2_autonomous_3entry_all_direct_and_all_sp_proposed_absolute(tmp_path: Path) -> None:
    """Autonomous 16-step closed-loop on thawed `freeze_pack` batches for BOTH All-Direct and All-SP:
    Delivery sends ONLY `move["proposed"]` via `command_mode="absolute"` and matches Training/Bench `< 1e-5`."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558210, head_std=0.22)
    b_raw = build_mech(
        2,
        plants=["qtank"],
        seed=7210,
        dims="compact",
        nseg=1,
        canonical_order=True,
        permute_slots=False,
        quiet=True,
        fast_train=False,
    )
    caps = inspect_plant_port_capabilities(b_raw)
    sp0 = b_raw.public_spec(episode=0, units="physical")

    # (a) All-Direct (`direct_actuator` on both MVs with `%` 0..100 engineering scale)
    specs_direct = [
        ChannelWiringSpec(
            mv_idx=j,
            mv_name=sp0.mv_names[j],
            physical_device_id=caps[j].physical_device_id,
            write_tag=f"PUMP_{j}.CMD",
            write_unit="%",
            write_offset=0.0,
            write_scale=100.0,
            role="direct_actuator",
            readback_source="actuator_pos",
            initial_remote_auth=True,
        )
        for j in range(2)
    ]
    b_all_direct = _freeze_and_thaw(compile_wiring_recipe(b_raw, specs_direct), tmp_path, "all_direct")
    tr_d = _run_training_autonomous(b_all_direct, net, steps=16)
    pn_d = _run_public_bench_autonomous(b_all_direct, net, steps=16, units="normalized")
    pp_d = _run_public_bench_autonomous(b_all_direct, net, steps=16, units="physical")
    dv_d = _run_delivery_v1_autonomous(b_all_direct, net, steps=16, name="all_direct")
    _assert_3entry_parity(tr_d, pn_d, pp_d, dv_d, atol=1e-5, adopted_scale=100.0, label="all_direct")
    assert all(dv_d["point_tables"][0]["mv"][nm]["kind"] == "direct" for nm in sp0.mv_names)
    assert dv_d["packets_sent"] == tr_d["packets_sent"] > 0

    # (b) All-SP (`outer_pi_sp` on both MVs with `cm` offset=2.0, scale=17.0 engineering scale)
    specs_sp = [
        ChannelWiringSpec(
            mv_idx=j,
            mv_name=sp0.mv_names[j],
            physical_device_id=caps[j].physical_device_id,
            write_tag=f"LIC_{j}.SP",
            write_unit="cm",
            write_offset=2.0,
            write_scale=17.0,
            role="outer_pi_sp",
            inner_pv_idx=j,
            inner_pv_name=sp0.row_names[j],
            kp=0.55,
            ti=18.0,
            readback_source="sp_readback",
            initial_remote_auth=True,
        )
        for j in range(2)
    ]
    b_all_sp = _freeze_and_thaw(compile_wiring_recipe(b_raw, specs_sp), tmp_path, "all_sp")
    tr_s = _run_training_autonomous(b_all_sp, net, steps=16)
    pn_s = _run_public_bench_autonomous(b_all_sp, net, steps=16, units="normalized")
    pp_s = _run_public_bench_autonomous(b_all_sp, net, steps=16, units="physical")
    dv_s = _run_delivery_v1_autonomous(b_all_sp, net, steps=16, name="all_sp")
    _assert_3entry_parity(tr_s, pn_s, pp_s, dv_s, atol=1e-5, adopted_scale=17.0, label="all_sp")
    assert all(dv_s["point_tables"][0]["mv"][nm]["kind"] == "pid_sp" for nm in sp0.mv_names)
    assert dv_s["packets_sent"] == tr_s["packets_sent"] > 0
    assert float((tr_s["u"] - tr_d["u"]).abs().max().item()) > 1e-3


# ---------------------------------------------------------------------------
# 4. Round 2: Swapped Mixed Wiring (Dual-Loop AND Thawed 13-Port Header6)
# ---------------------------------------------------------------------------
def test_round2_autonomous_3entry_mixed_dual_and_header6_thawed_pack(tmp_path: Path) -> None:
    """Swapped mixed-wiring autonomous closed-loop (`steps=16`) on thawed `freeze_pack` batches:
      (a) Dual-loop `direct/pid_sp` AND swapped `pid_sp/direct`
      (b) 13-port 6-zone ring `header` `6 outflow PI + 7 direct` AND swapped `7 PI + 6 direct`."""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558204, head_std=0.22)

    # ---- (a) Dual-loop BOTH swapped directions ----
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
    caps_d = inspect_plant_port_capabilities(b_dual_unw)
    spec_d0 = b_dual_unw.public_spec(episode=0, units="physical")
    tr_d_unw = _run_training_autonomous(b_dual_unw, net, steps=16)

    for cfg_label, roles in (
        ("dual_direct_sp", ("direct_actuator", "outer_pi_sp")),
        ("dual_sp_direct", ("outer_pi_sp", "direct_actuator")),
    ):
        dual_specs = []
        for j, role_j in enumerate(roles):
            is_pi = role_j == "outer_pi_sp"
            dual_specs.append(
                ChannelWiringSpec(
                    mv_idx=j,
                    mv_name=spec_d0.mv_names[j],
                    physical_device_id=caps_d[j].physical_device_id,
                    write_tag=f"DUAL_V{j}.{'SP' if is_pi else 'CMD'}",
                    write_unit="cm" if is_pi else "%",
                    write_offset=2.0 if is_pi else 0.0,
                    write_scale=17.0 if is_pi else 100.0,
                    role=role_j,  # type: ignore[arg-type]
                    inner_pv_idx=j if is_pi else None,
                    inner_pv_name=spec_d0.row_names[j] if is_pi else None,
                    kp=0.5 if is_pi else 0.0,
                    ti=20.0 if is_pi else 1e9,
                    readback_source="sp_readback" if is_pi else "actuator_pos",
                    initial_remote_auth=True,
                )
            )
        b_dual_wired = _freeze_and_thaw(compile_wiring_recipe(b_dual_unw, dual_specs), tmp_path, cfg_label)
        tr_d = _run_training_autonomous(b_dual_wired, net, steps=16)
        pn_d = _run_public_bench_autonomous(b_dual_wired, net, steps=16, units="normalized")
        pp_d = _run_public_bench_autonomous(b_dual_wired, net, steps=16, units="physical")
        dv_d = _run_delivery_v1_autonomous(b_dual_wired, net, steps=16, name=cfg_label)
        _assert_3entry_parity(tr_d, pn_d, pp_d, dv_d, atol=1e-5, adopted_scale=100.0, label=cfg_label)
        assert dv_d["packets_sent"] == tr_d["packets_sent"] > 0
        assert float((tr_d["u"] - tr_d_unw["u"]).abs().max().item()) > 1e-3

    # ---- (b) 13-port 6-zone ring header BOTH swapped directions (heterogeneous slots + mixed auth) ----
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
    tr_h_unw = _run_training_autonomous(b_hdr_unw, net, steps=16)

    for cfg_label, pi_on_outflow in (
        ("header6_ring_6pi_7direct", True),
        ("header6_ring_7pi_6direct", False),
    ):
        b_hdr_wired = _freeze_and_thaw(
            _compile_header6_named_wiring(b_hdr_unw, pi_on_outflow=pi_on_outflow, remote_auth_by_mv=hdr_auth_map),
            tmp_path,
            cfg_label,
        )
        tr_h = _run_training_autonomous(b_hdr_wired, net, steps=16)
        pn_h = _run_public_bench_autonomous(b_hdr_wired, net, steps=16, units="normalized")
        pp_h = _run_public_bench_autonomous(b_hdr_wired, net, steps=16, units="physical")
        dv_h = _run_delivery_v1_autonomous(b_hdr_wired, net, steps=16, name=cfg_label)
        _assert_3entry_parity(tr_h, pn_h, pp_h, dv_h, atol=1e-5, adopted_scale=100.0, label=cfg_label)
        assert dv_h["packets_sent"] == tr_h["packets_sent"] > 0

        for u_i in range(2):
            sp_u = b_hdr_wired.public_spec(episode=u_i, units="physical")
            for unauth_nm in ("u_in_6", "u_out_6"):
                j_u = sp_u.mv_names.index(unauth_nm)
                assert float(tr_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
                assert float(pp_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
                assert float(dv_h["actions"][u_i, :, j_u].abs().max().item()) == 0.0
                assert not bool(dv_h["sent_mask"][u_i, :, j_u].any().item())
                for k in range(16):
                    assert dv_h["statuses"][u_i][k][unauth_nm] == "unavailable"
                    assert dv_h["reasons"][u_i][k][unauth_nm] == "write_not_allowed"
                    assert unauth_nm not in dv_h["sent_events_per_tick"][u_i][k]
                    assert unauth_nm not in dv_h["ack_events_per_tick"][u_i][k]

        assert float((tr_h["u"] - tr_h_unw["u"]).abs().max().item()) > 1e-3
        assert float((tr_h["yt"] - tr_h_unw["yt"]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# 5. Round 2: Slow Write (`period_ticks=4`) with Zero Fake Events
# ---------------------------------------------------------------------------
def test_round2_autonomous_3entry_slow_write_period4(tmp_path: Path) -> None:
    """Slow write (`period_ticks=4`, thawed `freeze_pack`, `steps=16`):
    `authorized=32`, `write_windows=8`, Delivery sends `proposed` via `command_mode="absolute"`
    ONLY on open ticks `{0, 4, 8, 12}` with ZERO fake `sent`/`ack` after closed ticks."""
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
    assert deliv["packets_sent"] == tr["packets_sent"]
    assert deliv["settled_adopted"] == tr["settled_adopted"] == tr["packets_sent"]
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
            assert not bool(deliv["sent_mask"][:, k].any().item())
            for u_i in range(2):
                assert deliv["statuses"][u_i][k]["valve_pos"] == "hold"
                assert deliv["reasons"][u_i][k]["valve_pos"] == "write_window_closed"
        # After a closed tick `k-1 not in open_ticks`, ZERO `sent` and ZERO `ack` events may be emitted at `k`!
        if k > 0 and (k - 1) not in open_ticks:
            for u_i in range(2):
                assert deliv["sent_events_per_tick"][u_i][k] == {}
                assert deliv["ack_events_per_tick"][u_i][k] == {}

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=10.0, label="period4")

    env_rl = HflashPretrainArena.from_batch(
        net.cfg, batch, steps=16, plan_steps=16, seed=558201, history="cold_start", guard_mode="adaptive", quiet=True
    )
    ep = rl_roll(net, env_rl, steps=16, groups=1, seed=19, sigma=0.05)
    assert int(ep["ok"].sum().item()) == 8


# ---------------------------------------------------------------------------
# 6. Round 2: In-Flight Delay (`delay_ticks=3`) & Auth Revoke/Re-Grant
# ---------------------------------------------------------------------------
def test_round2_autonomous_3entry_inflight_delay3(tmp_path: Path) -> None:
    """In-flight delay (`delay_ticks=3`, `zero_delta_policy='no_send'`, `write_offset=20, write_scale=10`,
    thawed `freeze_pack`, `steps=16`): Delivery sends ONLY `move["proposed"]` via `command_mode="absolute"`,
    emits `sent`/`ack` strictly from real transport receipts (zero fake ack during in-flight ticks k=1..3),
    and matches Training/Bench `< 1e-5`."""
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

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=10.0, label="delay3")
    assert tr["authorized_ticks"] == 32
    assert tr["write_window_ticks"] == 32
    assert tr["packets_sent"] == deliv["packets_sent"] > 0
    assert tr["settled_adopted"] == deliv["settled_adopted"] > 0
    assert tr["settled_clipped"] == 0
    assert tr["settled_adopted"] + tr["in_flight_final"] == tr["packets_sent"]

    # On ticks k=0..3, NO packet has settled before step(k=3) completes -> ZERO fake ack events on k=0..3!
    for u_i in range(2):
        for k in range(4):
            assert deliv["ack_events_per_tick"][u_i][k] == {}, f"Unexpected early/fake ack at k={k}"
        # Real accepted ack arrives at k=4 after k=0's packet settled at step(k=3)!
        if bool(deliv["sent_mask"][u_i, 0].item()):
            assert deliv["ack_events_per_tick"][u_i][4].get("valve_pos") == ["accepted"]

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
    eff_sp_eng = 20.0 + rep.effective_sp[:, 3:, 0] * 10.0
    exp_sp_eng = (23.0 + 0.25 * batch.c["slew"][:, 0].to(torch.float32) * 10.0)[:, None].expand_as(eff_sp_eng)
    assert torch.allclose(eff_sp_eng, exp_sp_eng, atol=1e-4)
    assert float((eff_sp_eng - eff_sp_eng[:, :1]).abs().max().item()) == 0.0


def test_round2_autonomous_3entry_auth_revoke_and_regrant_recovery(tmp_path: Path) -> None:
    """Mid-episode remote auth revoke (`k=4`) -> stale in-flight `auth_epoch` invalidation
    (`SETTLE_REJECTED_EPOCH`) -> re-grant (`k=10`) clean autonomous recovery across all 3 entrypoints:
    Delivery sends ONLY `move["proposed"]` via `command_mode="absolute"` and emits ZERO fake `sent`
    on revoked ticks and real `"rejected"` `ack` strictly on stale epoch rejections."""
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

    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=10.0, label="auth_revoke_regrant")

    assert tr["settled_rejected_epoch"] == deliv["settled_rejected_epoch"] >= 2
    assert tr["packets_sent"] == deliv["packets_sent"]
    assert tr["settled_adopted"] == deliv["settled_adopted"] > 0
    assert tr["authorized_ticks"] == 2 * (4 + 6) == 20
    assert tr["write_window_ticks"] == 20

    # Revoked window k=4..9: all 3 entrypoints emit strictly 0.0, Delivery never sends, ZERO `sent` events on k=5..10!
    for k in range(4, 10):
        assert float(tr["actions"][:, k].abs().max().item()) == 0.0
        assert float(pub_n["actions"][:, k].abs().max().item()) == 0.0
        assert float(deliv["actions"][:, k].abs().max().item()) == 0.0
        assert not bool(deliv["sent_mask"][:, k].any().item())
        for u_i in range(2):
            assert deliv["statuses"][u_i][k]["valve_pos"] == "unavailable"
            assert deliv["reasons"][u_i][k]["valve_pos"] == "write_not_allowed"
    for k in range(5, 11):
        for u_i in range(2):
            assert deliv["sent_events_per_tick"][u_i][k] == {}, f"Fake sent emitted at k={k} after revoked tick"

    # Real `"rejected"` ack events were emitted on stale in-flight settlement ticks (k=5, 6)!
    total_rej_acks = sum(
        deliv["ack_events_per_tick"][u_i][k].get("valve_pos", []).count("rejected")
        for u_i in range(2)
        for k in range(16)
    )
    assert total_rej_acks == deliv["settled_rejected_epoch"] >= 2

    # Re-granted window k=10..15: autonomous actions resume and effective_sp updates again!
    assert float(tr["actions"][:, 10:].abs().max().item()) > 1e-3
    assert float((tr["eff_sp"][:, 15] - tr["eff_sp"][:, 9]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# 7. Round 2: Engineering-Unit-Only Change Invariance (`norm` vs `m3/h` vs `t/h` vs `kg/h`)
# ---------------------------------------------------------------------------
def test_round2_engineering_unit_invariance_proposed_absolute() -> None:
    """Changing ONLY write-point engineering units `(write_scale, write_offset, write_unit)` across:
      - `(1.0, 0.0, "norm", initial_sp=0.30)`
      - `(10.0, 20.0, "m3/h", initial_sp=23.0)`
      - `(60.0, 0.0, "t/h", initial_sp=18.0)`
      - `(60000.0, 0.0, "kg/h", initial_sp=18000.0)`
    MUST produce:
      1. Identical normalized network action ratios `mu` & `actions` (`< 1e-6`),
      2. Exact affine-scaled `proposed`: `(proposed - offset) / scale == proposed_norm` (`< 1e-6`),
      3. Identical physical plant trajectories `u`, `xv`, `yt`, `eff_sp` (`< 1e-5`) across all 3 entrypoints!"""
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558777, head_std=0.25)
    configs = (
        ("norm_1_0", 1.0, 0.0, 0.30, "norm"),
        ("m3h_10_20", 10.0, 20.0, 23.0, "m3/h"),
        ("th_60_0", 60.0, 0.0, 18.0, "t/h"),
        ("kgh_60000_0", 60000.0, 0.0, 18000.0, "kg/h"),
    )

    ref_tr = ref_deliv = None
    for label, scale, offset, init_sp, unit in configs:
        b = _build_single_loop_wired_batch(
            2,
            seed=558777,
            wired=True,
            write_unit=unit,
            write_scale=scale,
            write_offset=offset,
            initial_sp=init_sp,
        )
        tr = _run_training_autonomous(b, net, steps=12)
        pub_n = _run_public_bench_autonomous(b, net, steps=12, units="normalized")
        pub_p = _run_public_bench_autonomous(b, net, steps=12, units="physical")
        deliv = _run_delivery_v1_autonomous(b, net, steps=12, name=label)

        _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=scale, label=label)
        # Check normalized physical trajectories & adopted_cmd in normalized coords to strict `< 1e-5`!
        for f in ("actions", "u", "xv", "yt", "eff_sp"):
            assert float((tr[f] - deliv[f]).abs().max().item()) < 1e-5, f"{label}: {f}"
            assert float((tr[f] - pub_p[f]).abs().max().item()) < 1e-5, f"{label}: {f}"
        adopted_norm_tr = (tr["adopted_cmd"] - offset) / scale
        adopted_norm_dv = (deliv["adopted_cmd"] - offset) / scale
        assert float((adopted_norm_tr - adopted_norm_dv).abs().max().item()) < 1e-6, label

        if ref_tr is None:
            ref_tr = tr
            ref_deliv = deliv
        else:
            assert ref_deliv is not None
            # 1. Identical network raw `mu` and normalized action ratios across all 4 engineering units!
            assert float((deliv["mu"] - ref_deliv["mu"]).abs().max().item()) < 1e-5, label
            assert float((deliv["actions"] - ref_deliv["actions"]).abs().max().item()) < 1e-5, label
            assert float((tr["actions"] - ref_tr["actions"]).abs().max().item()) < 1e-5, label
            # 2. Exact affine-scaled `proposed`: `(proposed - offset) / scale == proposed_norm`!
            valid_prop = torch.isfinite(deliv["proposed"]) & torch.isfinite(ref_deliv["proposed"])
            assert bool(valid_prop.any().item())
            prop_as_norm = (deliv["proposed"][valid_prop] - offset) / scale
            assert float((prop_as_norm - ref_deliv["proposed"][valid_prop]).abs().max().item()) < 1e-5, label
            # 3. Identical physical plant trajectories `u, xv, yt, eff_sp`!
            for f in ("u", "xv", "yt", "eff_sp"):
                assert float((deliv[f] - ref_deliv[f]).abs().max().item()) < 1e-5, f"{label}: {f}"
                assert float((tr[f] - ref_tr[f]).abs().max().item()) < 1e-5, f"{label}: {f}"


# ---------------------------------------------------------------------------
# 8. Round 2: Explicit Incomplete Write-Point Config Rejection (NEVER Guess SP!)
# ---------------------------------------------------------------------------
def test_round2_incomplete_write_point_config_rejected_explicitly() -> None:
    """Incomplete or ambiguous write-point definitions MUST raise explicit `ValueError` naming
    the missing/invalid field(s) — NEVER silently guessing SP from lower-layer drive."""
    # 1. Unwired batch (`wiring_spec is None`)
    b_unw = _build_single_loop_wired_batch(1, seed=558901, wired=False)
    st_unw = hflash_reset(b_unw, calm=True)
    obs_unw = hflash_observe(b_unw, st_unw, 0, units="physical")
    with pytest.raises(ValueError, match="wiring_spec"):
        build_v1_point_table_from_wiring("unw", b_unw, obs_unw, episode=0)

    # 2. Missing `write_unit` (empty string)
    b_no_unit = _build_single_loop_wired_batch(1, seed=558902, wired=True, write_unit="")
    st_nu = hflash_reset(b_no_unit, calm=True)
    obs_nu = hflash_observe(b_no_unit, st_nu, 0, units="physical")
    with pytest.raises(ValueError, match="write_unit"):
        build_v1_point_table_from_wiring("no_unit", b_no_unit, obs_nu, episode=0)

    # 3. `role == "unknown"` (rejected by default without explicit opt-in!)
    b_unk = compile_wiring_recipe(
        b_unw,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="valve_0",
                write_tag="V0.UNK",
                write_unit="%",
                role="unknown",
            )
        ],
    )
    st_unk = hflash_reset(b_unk, calm=True)
    obs_unk = hflash_observe(b_unk, st_unk, 0, units="physical")
    with pytest.raises(ValueError, match="role"):
        build_v1_point_table_from_wiring("unk_role", b_unk, obs_unk, episode=0)

    # 4. Invalid descriptor overrides: `write_scale`, `write_lo`/`write_hi`, `write_slew`, `write_tag`
    b_ok = _build_single_loop_wired_batch(1, seed=558903, wired=True, write_unit="t/h")
    st_ok = hflash_reset(b_ok, calm=True)
    obs_ok = hflash_observe(b_ok, st_ok, 0, units="physical")

    for bad_ov, expected_field in (
        ({"write_scale": 0.0}, "write_scale"),
        ({"write_lo": 30.0, "write_hi": 20.0}, "write_lo<write_hi"),
        ({"write_lo": float("nan")}, "write_lo"),
        ({"write_hi": float("inf")}, "write_hi"),
        ({"write_slew": 0.0}, "write_slew"),
        ({"write_tag": ""}, "write_tag"),
        ({"write_unit": "   "}, "write_unit"),
    ):
        with pytest.raises(ValueError, match=expected_field):
            build_v1_point_table_from_wiring(
                "bad_ov", b_ok, obs_ok, episode=0, descriptor_overrides={"valve_pos": bad_ov}
            )

    # 5. Missing wired `obs` keys rejected explicitly!
    obs_missing = dict(obs_ok)
    obs_missing.pop("mv_write_point_slew_nom")
    with pytest.raises(ValueError, match="mv_write_point_slew_nom"):
        build_v1_point_table_from_wiring("bad_obs", b_ok, obs_missing, episode=0)

    # 6. Complete valid config succeeds and keeps `drive_limits` strictly separate from write-point `limits`/`max_step`!
    pt_ok = build_v1_point_table_from_wiring("valid_ok", b_ok, obs_ok, episode=0)
    mv_ok = pt_ok["mv"]["valve_pos"]
    assert mv_ok["kind"] == "pid_sp"
    assert mv_ok["unit"] == "t/h"
    assert mv_ok["range"] == pytest.approx([20.0, 30.0])
    assert mv_ok["max_step"] == pytest.approx(float(b_ok.c["slew"][0, 0].item()) * 10.0)
    assert mv_ok["drive_limits"]["lo"] == pytest.approx(0.05)
    assert mv_ok["drive_limits"]["hi"] == pytest.approx(0.95)
    assert mv_ok["drive_limits"]["max_delta"] == pytest.approx(float(b_ok.c["slew"][0, 0].item()))


# ---------------------------------------------------------------------------
# 9. Unified `ordered_pipelined` Verified In-Flight Base: delay=1, No-Fake-Receipt & Replay Parity
# ---------------------------------------------------------------------------
def test_ordered_pipelined_delay1_3entry_parity_no_fake_receipt_and_replay_parity(tmp_path: Path) -> None:
    """Verify:
      1. `delay_ticks=1` (`ordered_pipelined`, `no_send`) has exact Train == Public(norm/phys) == Delivery parity (< 1e-5).
      2. `ControlV1Session` NEVER treats an unconfirmed prior network proposal as a verified in-flight base
         when no real DCS `.sent` receipt arrives (stays anchored on `applied` in both `advisory` and `shadow`).
      3. Bulk historical `ingest()` + single `suggest(t_k)` replay matches stepwise live `suggest()` bit-for-bit
         for `ordered_pipelined` (`delay=1`) `req_eff` (`last_request`), `base`, `delta`, and `proposed`.
      4. Explicit `zero_delta_policy="resend_effective"` keeps `base == applied` even when a packet is pending.
    """
    net = _make_active_policy(window=16, refresh=8, deadband=0.02, seed=558202, head_std=0.22)
    batch_raw = _build_single_loop_wired_batch(
        2,
        seed=558202,
        wired=True,
        period_ticks=1,
        delay_ticks=1,
        write_offset=20.0,
        write_scale=10.0,
        initial_sp=23.0,
    )
    batch = _freeze_and_thaw(
        batch_raw,
        tmp_path,
        "delay1",
        plant_registry={"wired_3entry_loop_558": _make_single_loop_plant},
    )

    tr = _run_training_autonomous(batch, net, steps=16)
    pub_n = _run_public_bench_autonomous(batch, net, steps=16, units="normalized")
    pub_p = _run_public_bench_autonomous(batch, net, steps=16, units="physical")
    deliv = _run_delivery_v1_autonomous(batch, net, steps=16, name="delay1")
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=10.0, label="delay1")
    assert tr["packets_sent"] == deliv["packets_sent"] > 0
    assert tr["settled_clipped"] == 0

    # 2. No fake receipt: if NO real `.sent` arrives at k=1, Delivery MUST stay anchored on `applied` (23.0)!
    st0 = hflash_reset(batch, calm=True)
    obs0 = hflash_observe(batch, st0, 0, units="physical", unpaired=False)
    pt = build_v1_point_table_from_wiring("no_fake_rcpt", batch, obs0, episode=0, units="physical")
    dt_s = float(obs0["dt"][0].item())
    t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=dt_s)
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    for dmode in ("advisory", "shadow"):
        sess_nf = ControlV1Session(
            pt,
            policy=net,
            decision_mode=dmode,
            allow_independent_mv=True,
            obs_contract=contract,
            use_archive=False,
        )
        evs0 = build_v1_events_from_wiring(batch, obs0, st0, 0, t0, dt_s=dt_s, prev_step_transport=None)
        sess_nf.ingest(evs0)
        dec0 = sess_nf.suggest(t0)
        assert dec0["moves"]["valve_pos"]["status"] == "suggest"
        assert dec0["moves"]["valve_pos"]["base"] == pytest.approx(23.0, abs=1e-9)
        assert abs(float(dec0["moves"]["valve_pos"]["proposed"]) - 23.0) > 1e-3

        # Tick 1 with NO `.sent` event (site never executed the prior suggestion!): base MUST remain 23.0!
        evs1 = build_v1_events_from_wiring(batch, obs0, st0, 0, t1, dt_s=dt_s, prev_step_transport=None)
        sess_nf.ingest(evs1)
        dec1 = sess_nf.suggest(t1)
        assert dec1["moves"]["valve_pos"]["base"] == pytest.approx(23.0, abs=1e-9)
        assert dec1["request_states"]["valve_pos"]["pending_count"] == 0

    # 3. Bulk-ingest replay vs stepwise live parity for `ordered_pipelined` `delay=1` with real `.sent`/`.ack`
    live_sess = deliv["sessions"][0]
    all_evs: list[dict[str, Any]] = []
    for sig, rec in live_sess._events:
        ev_d: dict[str, Any] = {
            "signal": sig,
            "value": rec.value,
            "sampled_at": format_iso8601(rec.sampled_at),
            "available_at": format_iso8601(rec.available_at),
            "quality": rec.quality,
            "sequence": rec.sequence,
        }
        if rec.request_id is not None:
            ev_d["request_id"] = rec.request_id
        all_evs.append(ev_d)

    t_last = t0 + timedelta(seconds=15 * dt_s)
    replay_sess = ControlV1Session(
        deliv["point_tables"][0],
        policy=net,
        decision_mode="shadow",
        allow_independent_mv=True,
        obs_contract=contract,
        use_archive=False,
    )
    replay_sess.ingest(all_evs)
    dec_live_last = live_sess.suggest(t_last)
    dec_replay_last = replay_sess.suggest(t_last)
    assert dec_replay_last["moves"]["valve_pos"]["base"] == pytest.approx(
        dec_live_last["moves"]["valve_pos"]["base"], abs=1e-9
    )
    assert dec_replay_last["moves"]["valve_pos"]["proposed"] == pytest.approx(
        dec_live_last["moves"]["valve_pos"]["proposed"], abs=1e-9
    )
    assert dec_replay_last["moves"]["valve_pos"]["delta"] == pytest.approx(
        dec_live_last["moves"]["valve_pos"]["delta"], abs=1e-9
    )
    assert torch.allclose(
        torch.tensor(replay_sess._history_rows, dtype=torch.float32),
        torch.tensor(live_sess._history_rows, dtype=torch.float32),
        atol=1e-6,
    )

    # 4. Explicit `zero_delta_policy="resend_effective"` stays anchored on `applied`, NOT `last_pending_target`
    import copy

    pt_re = copy.deepcopy(pt)
    pt_re["mv"]["valve_pos"]["zero_delta_policy"] = "resend_effective"
    sess_re = ControlV1Session(
        pt_re,
        policy=net,
        decision_mode="advisory",
        allow_independent_mv=True,
        obs_contract=contract,
        use_archive=False,
    )
    evs0 = build_v1_events_from_wiring(batch, obs0, st0, 0, t0, dt_s=dt_s, prev_step_transport=None)
    sess_re.ingest(evs0)
    sess_re.suggest(t0)
    evs1_with_sent = build_v1_events_from_wiring(batch, obs0, st0, 0, t1, dt_s=dt_s, prev_step_transport=None) + [
        {
            "signal": "valve_pos.sent",
            "value": 23.5,
            "sampled_at": format_iso8601(t0),
            "available_at": format_iso8601(t1),
            "quality": "good",
            "request_id": "1",
        }
    ]
    sess_re.ingest(evs1_with_sent)
    dec1_re = sess_re.suggest(t1)
    assert dec1_re["request_states"]["valve_pos"]["pending_count"] == 1
    assert dec1_re["moves"]["valve_pos"]["base"] == pytest.approx(23.0, abs=1e-9)


def test_round2_m6_m7deep_delivery_v1_obs_mv_pos_applied_base_parity() -> None:
    """Regression: `_M6ControlV1Bridge` (serving `M6Policy` & `M7DeepPolicy`) MUST feed effective/applied
    `st['applied_base']` into observation `mv_pos` (matching Hflash `observe()['mv_write_point_pos']` and
    bulk-ingest history replay), while keeping `st['base']` (`last_pending_target`) strictly for
    next-delta conversion & absolute `proposed` issuance."""
    from aio.m6.controller import AIOM6ControlV1Session
    from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy

    torch.manual_seed(558901)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=16,
        temp_window=8,
        obs_version="clean_v2",
        action_space="box_v2",
        skip_cv_tail=True,
    )
    pol = M7DeepPolicy(cfg).eval()
    g = torch.Generator().manual_seed(558918)
    with torch.no_grad():
        pol.mu_head[3].weight.normal_(0.0, 0.25, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.10, generator=g)
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)

    steps = 12
    import aio.m6.controller as _m6_ctrl_mod

    orig_extract = _m6_ctrl_mod.extract_m6_step_features
    for delay_ticks in (1, 3):
        batch = _build_single_loop_wired_batch(
            1,
            seed=558901 + delay_ticks,
            wired=True,
            period_ticks=1,
            delay_ticks=delay_ticks,
            write_offset=20.0,
            write_scale=10.0,
            initial_sp=23.0,
        )

        # 1) Stepwise live Delivery `AIOM6ControlV1Session` rollout (sending ONLY `move["proposed"]`)
        st_d = hflash_reset(batch, calm=True)
        obs0_d = hflash_observe(batch, st_d, 0, units="physical")
        pt = build_v1_point_table_from_wiring(f"m7deep_d{delay_ticks}", batch, obs0_d, episode=0, units="physical")
        sess = AIOM6ControlV1Session(
            pt, policy=pol, device="cpu", decision_mode="shadow", allow_independent_mv=True, compact_ms=False
        )
        seen_live_mv_pos: list[float] = []

        def _spy_live(obs_d: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            seen_live_mv_pos.append(float(obs_d["mv_pos"][0, 0].item()))
            return orig_extract(obs_d, *args, **kwargs)

        dt_s = float(obs0_d["dt"][0].item())
        t0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
        prev_transport: Optional[StepTransportReceipt] = None
        hflash_wp_pos: list[float] = []
        deliv_bases: list[float] = []
        deliv_deltas: list[float] = []
        deliv_proposed: list[float] = []
        all_evs: list[dict[str, Any]] = []
        _m6_ctrl_mod.extract_m6_step_features = _spy_live
        try:
            for k in range(steps):
                obs_d = hflash_observe(batch, st_d, k, units="physical")
                hflash_wp_pos.append(float(obs_d["mv_write_point_pos"][0, 0].item()))
                t_k = t0 + timedelta(seconds=k * dt_s)
                evs = build_v1_events_from_wiring(batch, obs_d, st_d, 0, t_k, dt_s=dt_s, prev_step_transport=prev_transport)
                all_evs.extend(evs)
                sess.ingest(evs)
                dec = sess.suggest(t_k)
                mv_out = dec["moves"]["valve_pos"]
                deliv_bases.append(float(mv_out["base"]))
                deliv_deltas.append(float(mv_out["delta"]))
                prop_eng = float(mv_out["proposed"])
                deliv_proposed.append(prop_eng)
                send_mask = torch.tensor([[mv_out["status"] == "suggest"]], dtype=torch.bool)
                cmd_t = torch.tensor([[prop_eng]], dtype=batch.dtype)
                st_d, _ = hflash_step(
                    batch,
                    st_d,
                    cmd_t,
                    k,
                    guard_mode="adaptive",
                    calm=True,
                    unpermute=True,
                    command_mode="absolute",
                    command_mask=send_mask,
                )
                prev_transport = extract_step_transport_receipt(batch, st_d, episode=0)
        finally:
            _m6_ctrl_mod.extract_m6_step_features = orig_extract

        # 2) Verify tick-by-tick `mv_pos` observed by M7DeepPolicy matches Hflash effective SP exactly!
        assert len(seen_live_mv_pos) == steps
        max_mv_pos_diff = max(abs(a - b) for a, b in zip(seen_live_mv_pos, hflash_wp_pos))
        assert max_mv_pos_diff < 1e-6, f"delay={delay_ticks}: live mv_pos vs Hflash effective SP diff={max_mv_pos_diff:.3e}"
        # For delay=3, tick 2 still has effective SP == 23.0 while `base` (last_pending_target) has already moved!
        if delay_ticks == 3:
            assert hflash_wp_pos[2] == pytest.approx(23.0, abs=1e-6)
            assert seen_live_mv_pos[2] == pytest.approx(23.0, abs=1e-6)
            assert abs(deliv_bases[2] - 23.0) > 1e-3
            assert deliv_bases[2] == pytest.approx(deliv_proposed[1], abs=1e-6)
            assert deliv_proposed[2] == pytest.approx(deliv_bases[2] + deliv_deltas[2], abs=1e-6)

        # 3) Bulk-ingest history replay MUST match stepwise live identically (0/12 tick divergences!)
        replay_sess = AIOM6ControlV1Session(
            pt, policy=pol, device="cpu", decision_mode="shadow", allow_independent_mv=True, compact_ms=False
        )
        seen_replay_mv_pos: list[float] = []

        def _spy_replay(obs_d: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            seen_replay_mv_pos.append(float(obs_d["mv_pos"][0, 0].item()))
            return orig_extract(obs_d, *args, **kwargs)

        replay_sess.ingest(all_evs)
        _m6_ctrl_mod.extract_m6_step_features = _spy_replay
        try:
            ts_grid = [t0 + timedelta(seconds=k * dt_s) for k in range(steps)]
            dec_replay_last = replay_sess.suggest(ts_grid[-1], decision_timestamps=ts_grid)
        finally:
            _m6_ctrl_mod.extract_m6_step_features = orig_extract

        assert len(seen_replay_mv_pos) == steps
        max_replay_pos_diff = max(abs(a - b) for a, b in zip(seen_replay_mv_pos, seen_live_mv_pos))
        assert max_replay_pos_diff < 1e-6, f"delay={delay_ticks}: replay vs live mv_pos diff={max_replay_pos_diff:.3e}"
        rep_mv = dec_replay_last["moves"]["valve_pos"]
        assert float(rep_mv["base"]) == pytest.approx(deliv_bases[-1], abs=1e-9)
        assert float(rep_mv["delta"]) == pytest.approx(deliv_deltas[-1], abs=1e-9)
        assert float(rep_mv["proposed"]) == pytest.approx(deliv_proposed[-1], abs=1e-9)
