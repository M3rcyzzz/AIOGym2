"""Combined Request-State & Decision-Clock Acceptance Suite for Issue #558 (PR #570, 2026-12-21T23:59:10Z).

Verifies that ONE canonical arrived-event request-state & decision-clock record derives BOTH:
  - View 1 (`mv_confirmed` — network history input, col 7)
  - View 2 (`mv_issue_eligible` — execution-layer dispatch gate)
identically across Training (`HflashPretrainArena`), Public Bench (`PublicRunner` + unmodified
`AIOM4PublicController`), and Delivery (`ControlV1Session` projected via `aio.m4.wiring_v1_bridge`,
sending ONLY `move["proposed"]` via `command_mode="absolute"` and `command_mask`!).

Tests covered:
  1. Exact `#558 (23:59:10Z)` 2x2 `(period, delay)` matrix `{(1,0), (4,0), (1,3), (4,3)}` on
     2-unit x 13-port mixed `header` (`dt=15s`, `32` steps): 0 `ack_stale`, 0 channels with
     `xv` diff > `1e-5`, exact 3-entry parity & lossless `freeze_pack`/`thaw_pack` round-trip.
  2. 2x2 Cross-Ablation proving BOTH View 1 and View 2 are necessary:
       - Neither unified -> `(4, 3)` triggers `ack_stale > 0` and spills over `> 1e-5` to other loops.
       - Unify dispatch gate ONLY -> closed-window channel STILL leaks `confirmed=0` into MV history
         and spills over `> 1e-5` to other loops via Channel Transformer.
       - Unify history input ONLY -> genuinely timed-out request (`delay_ticks > ack_timeout_ticks`)
         STILL slips through dispatch gate (`status == "suggest"`).
       - Unify BOTH -> 0 spillover on `(4, 3)` (`< 1e-5`) AND genuine timeout strictly blocked
         across all 3 entrypoints!
  3. Combined-Regime Stress Matrix (zero AIO plant-name branches):
       - Swapped SP vs direct (`pi_on_outflow=True` vs `False`) on 13-port `header` with `(4, 3)`
       - Changed sampling period (`pace_range=(2.0, 2.0)` -> `dt=30s` vs `dt=15s`) with `(4, 3)`
       - Genuine late arrival / timeout (`delay_ticks=4, ack_timeout_ticks=2` -> `SETTLE_EXPIRED` &
         `reason="request_timeout"` across all 3 entrypoints)
       - `in_flight_policy="single_in_flight"` (blocks concurrent send while busy with `confirmed=1`,
         resumes cleanly on settlement, exact 3-entry parity `< 1e-5` and `rl_roll` `ep["ok"]` match)
       - `in_flight_policy="unconfirmed"` (`confirmed=0` AND execution blocked identically across all 3)
       - Mid-episode remote auth revoke (`k=10`) + stale in-flight epoch rejection + re-grant (`k=18`)
         combined with `(period=4, delay=3)`
       - `WiringSimState` dense tensor operations (`clone`, `select_units`, `where`, `concat`,
         `state_dict`/`load_state_dict`) + purity/isolation static guards (zero `.nonzero()` in `hflash/wiring.py`).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pytest
import torch

from aio.m4.control_v1 import ControlV1Session
from aio.m4.core import DirectPolicy, M4Config, decode as m4_decode, fast_inputs
from aio.m4.hflash_arena import HflashPretrainArena
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import build_obs_contract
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
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    SETTLE_ADOPTED,
    SETTLE_EXPIRED,
    SETTLE_REJECTED_EPOCH,
    ChannelWiringSpec,
    WiringSimState,
    compile_wiring_recipe,
    concat_wiring_states,
    set_remote_auth,
)
from hflash.wiring_acceptance import (
    HEADER6_DEFAULT_KP,
    HEADER6_DEFAULT_TI,
    HEADER6_MV_NAMES,
    HEADER6_PV_NAMES,
)


# ---------------------------------------------------------------------------
# Deterministic Policy, Header6 Builder, and 3-Entrypoint Autonomous Drivers
# ---------------------------------------------------------------------------
def _make_active_policy(
    *,
    window: int = 16,
    refresh: int = 8,
    deadband: float = 0.02,
    seed: int = 5702026,
    head_std: float = 0.25,
) -> DirectPolicy:
    torch.manual_seed(seed)
    cfg = M4Config(
        size="tiny",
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


def _build_header6_base(
    n_units: int = 2,
    *,
    seed: int = 7570,
    pace_range: tuple[float, float] = (1.0, 1.0),
) -> ProcessBatch:
    header_plant = build_compositional_plant("header", 6, "ring")
    return build_mech(
        n_units,
        plants=[header_plant],
        seed=seed,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=pace_range,
        fast_train=False,
    )


def _compile_header6_wiring(
    b_raw: ProcessBatch,
    *,
    pi_on_outflow: bool = True,
    channel_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> ProcessBatch:
    """Compile 13-port 6-zone ring `header` wiring via physical port names (`mv_name`/`inner_pv_name`)
    with per-channel transport overrides (`period_ticks`, `delay_ticks`, `in_flight_policy`,
    `ack_timeout_ticks`, `initial_remote_auth`, etc.)."""
    specs: list[ChannelWiringSpec] = []
    for pos, mv_nm in enumerate(HEADER6_MV_NAMES):
        pv_nm = HEADER6_PV_NAMES[pos]
        is_pi = (pos >= 7) if pi_on_outflow else (pos < 7)
        if is_pi:
            if pv_nm == "P_hdr":
                w_unit, w_off, w_sc = "bar", 0.8, 6.7
            elif pv_nm.startswith("L_tk_"):
                w_unit, w_off, w_sc = "%", 8.0, 84.0
            else:
                w_unit, w_off, w_sc = "m3/h", 0.2, 4.3
        else:
            w_unit, w_off, w_sc = "%", 0.0, 100.0

        kw: dict[str, Any] = dict(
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
            kp=float(HEADER6_DEFAULT_KP[pos]) if is_pi else 0.0,
            ti=float(HEADER6_DEFAULT_TI[pos]) if is_pi else 1e9,
            readback_source="sp_readback" if is_pi else "actuator_pos",
            fallback_on_remote_loss="inner_auto" if is_pi else "field_local_manual",
            initial_remote_auth=True,
        )
        if channel_overrides and mv_nm in channel_overrides:
            kw.update(channel_overrides[mv_nm])
        specs.append(ChannelWiringSpec(**kw))
    return compile_wiring_recipe(b_raw, specs)


def _freeze_and_thaw(batch: ProcessBatch, tmp_path: Path, name: str) -> ProcessBatch:
    pack_path = tmp_path / f"{name}.npz"
    entry = freeze_pack(batch, pack_path, suite_name=f"pr570-{name}")
    thawed, _ = thaw_pack(pack_path, expected_sha256=entry["sha256"])
    return thawed[0]


def _resolve_auth_schedule_by_name(
    batch: ProcessBatch,
    auth_schedule_by_name: Optional[Mapping[int, Sequence[tuple[str, bool]]]],
) -> Optional[dict[int, list[tuple[int, int, bool]]]]:
    """Map `{tick: [(mv_name, flag), ...]}` -> `{tick: [(unit_idx, canonical_mv_idx, flag), ...]}`."""
    if not auth_schedule_by_name:
        return None
    out: dict[int, list[tuple[int, int, bool]]] = {}
    for tick, items in auth_schedule_by_name.items():
        resolved: list[tuple[int, int, bool]] = []
        for u_i in range(batch.n):
            sp = batch.public_spec(episode=u_i, units="physical")
            for mv_nm, flag in items:
                pub_j = sp.mv_names.index(mv_nm)
                canon_j = int(sp.mv_perm[pub_j]) if sp.mv_perm is not None else pub_j
                resolved.append((u_i, canon_j, bool(flag)))
        out[int(tick)] = resolved
    return out


@torch.no_grad()
def _run_training(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    auth_schedule_by_name: Optional[Mapping[int, Sequence[tuple[str, bool]]]] = None,
) -> dict[str, Any]:
    auth_sched = _resolve_auth_schedule_by_name(batch, auth_schedule_by_name)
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
    rows = torch.zeros((b, steps, c + m, 10), dtype=torch.float32)
    mob_t = torch.zeros((b, steps, m), dtype=torch.float32)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])
    pkts_sent = 0
    set_adp = 0
    set_exp = 0
    set_ep = 0

    for k in range(steps):
        if auth_sched and k in auth_sched:
            for u_i, canon_j, flag in auth_sched[k]:
                env.set_remote_auth(canon_j, flag, unit_idx=u_i)
        if k == 0:
            hist = env.snap[:, None, :, :].expand(b, net.cfg.window + 1, c + m, 10).clone()
        else:
            hist = torch.cat((hist[:, 1:], env.snap[:, None]), dim=1)
        rows[:, k] = env.snap
        mob_t[:, k] = env.mob

        if ctx is None or (k % net.cfg.refresh == 0):
            ctx = net.context(hist, env.dt, env.prior, None)
        fast = fast_inputs(hist[:, -net.cfg.fast - 1 :], env.spec, c, spec_dim=int(net.cfg.spec_dim))
        mu = net.act(ctx, fast[:, None])[:, 0]
        a = m4_decode(mu, net.cfg.deadband).clamp(-1.0, 1.0) * (env.mob > 0.5).to(torch.float32)

        env.step(a)
        actions[:, k] = env.last_sent_action
        u_t[:, k] = env.last_adopted_u
        xv_t[:, k] = env.last_achieved_xv
        yt_t[:, k] = env.last_inner_pv
        eff_sp_t[:, k] = env.last_effective_sp
        assert env._state.wiring_state is not None
        adopted_cmd_t[:, k] = _perm_mv_pub(batch, env._state.wiring_state.adopted_cmd) * mvm_pub
        pkts_sent += int(env.last_packet_sent.sum().item())
        set_adp += int((env.last_settled_status == SETTLE_ADOPTED).sum().item())
        set_exp += int((env.last_settled_status == SETTLE_EXPIRED).sum().item())
        set_ep += int((env.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())

    return dict(
        actions=actions,
        rows=rows,
        mob=mob_t,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        adopted_cmd=adopted_cmd_t,
        packets_sent=pkts_sent,
        settled_adopted=set_adp,
        settled_expired=set_exp,
        settled_rejected_epoch=set_ep,
    )


@torch.no_grad()
def _run_public_bench(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    units: str = "normalized",
    auth_schedule_by_name: Optional[Mapping[int, Sequence[tuple[str, bool]]]] = None,
    verify_runner: bool = True,
) -> dict[str, Any]:
    auth_sched = _resolve_auth_schedule_by_name(batch, auth_schedule_by_name)
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    ctl = AIOM4PublicController(
        net,
        device="cpu",
        obs_contract=contract,
        use_archive_after_warmup=False,
        require_wired_contract=True,
    )
    assert ctl.PRIVILEGED is False

    st = hflash_reset(batch, calm=True)
    ctl.reset(batch.public_spec(units=units, unpaired=False))  # type: ignore[arg-type]

    b, c, m = batch.n, batch.ncv, batch.nmv
    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    rows = torch.zeros((b, steps, c + m, 10), dtype=torch.float32)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])

    for k in range(steps):
        if auth_sched and k in auth_sched:
            for u_i, canon_j, flag in auth_sched[k]:
                st = set_remote_auth(st, canon_j, flag, unit_idx=u_i)
        obs = hflash_observe(batch, st, k, units=units, unpaired=False)  # type: ignore[arg-type]
        a = ctl.act(obs)
        assert ctl._last_encoded is not None
        rows[:, k] = ctl._last_encoded["row"]
        actions[:, k] = a

        st, _ = hflash_step(batch, st, a, k, guard_mode="adaptive", calm=True, unpermute=True, command_mode="delta")
        u_t[:, k] = _perm_mv_pub(batch, st.u)
        xv_t[:, k] = _perm_mv_pub(batch, st.xv)
        yt_t[:, k] = _perm_cv_pub(batch, st.yt)
        assert st.wiring_state is not None
        eff_sp_t[:, k] = _perm_mv_pub(batch, st.wiring_state.effective_sp) * mvm_pub
        adopted_cmd_t[:, k] = _perm_mv_pub(batch, st.wiring_state.adopted_cmd) * mvm_pub

    if verify_runner and auth_sched is None:
        ctl_r = AIOM4PublicController(
            net,
            device="cpu",
            obs_contract=contract,
            use_archive_after_warmup=False,
            require_wired_contract=True,
        )
        res = PublicRunner(units=units, calm=True).run(batch, ctl_r, steps=steps)  # type: ignore[arg-type]
        assert res.final_state is not None
        assert torch.equal(res.final_state.u, st.u)
        assert torch.equal(res.final_state.xv, st.xv)
        assert torch.equal(res.final_state.yt, st.yt)

    return dict(
        actions=actions,
        rows=rows,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        adopted_cmd=adopted_cmd_t,
        final_state=st,
    )


@torch.no_grad()
def _run_delivery_v1(
    batch: ProcessBatch,
    net: DirectPolicy,
    *,
    steps: int,
    name: str = "pr570",
    auth_schedule_by_name: Optional[Mapping[int, Sequence[tuple[str, bool]]]] = None,
    unify_history: bool = True,
    unify_dispatch: bool = True,
) -> dict[str, Any]:
    """Run Delivery (`ControlV1Session`) sending ONLY `move["proposed"]` via `command_mode="absolute"`."""
    auth_sched = _resolve_auth_schedule_by_name(batch, auth_schedule_by_name)
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    st = hflash_reset(batch, calm=True)
    obs0 = hflash_observe(batch, st, 0, units="physical", unpaired=False)

    b, c, m = batch.n, batch.ncv, batch.nmv
    specs_u = [batch.public_spec(episode=u_i, units="physical", unpaired=False) for u_i in range(b)]
    sessions: list[ControlV1Session] = []
    point_tables: list[dict[str, Any]] = []
    dt_by_u: list[float] = []
    for u_i in range(b):
        pt = build_v1_point_table_from_wiring(f"pr570_{name}", batch, obs0, episode=u_i, units="physical")
        point_tables.append(pt)
        sess = ControlV1Session(
            pt,
            policy=net,
            decision_mode="advisory",
            allow_independent_mv=True,
            obs_contract=contract,
            use_archive=False,
            request_state_unify_history=unify_history,
            request_state_unify_dispatch=unify_dispatch,
        )
        sessions.append(sess)
        dt_by_u.append(float(obs0["dt"][u_i].item()))

    t0 = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)
    prev_transport: list[Optional[dict[str, StepTransportReceipt]]] = [None for _ in range(b)]

    actions = torch.zeros((b, steps, m), dtype=torch.float32)
    sent_mask_t = torch.zeros((b, steps, m), dtype=torch.bool)
    u_t = torch.zeros((b, steps, m), dtype=torch.float32)
    xv_t = torch.zeros((b, steps, m), dtype=torch.float32)
    yt_t = torch.zeros((b, steps, c), dtype=torch.float32)
    eff_sp_t = torch.zeros((b, steps, m), dtype=torch.float32)
    adopted_cmd_t = torch.zeros((b, steps, m), dtype=torch.float32)
    statuses: list[list[dict[str, str]]] = [[{} for _ in range(steps)] for _ in range(b)]
    reasons: list[list[dict[str, Optional[str]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    req_states: list[list[dict[str, dict[str, Any]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    sent_events_per_tick: list[list[dict[str, int]]] = [[{} for _ in range(steps)] for _ in range(b)]
    ack_events_per_tick: list[list[dict[str, list[str]]]] = [[{} for _ in range(steps)] for _ in range(b)]
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])

    ack_stale_count = 0
    pkts_sent = 0
    set_adp = 0
    set_exp = 0
    set_ep = 0

    for k in range(steps):
        if auth_sched and k in auth_sched:
            for u_i, canon_j, flag in auth_sched[k]:
                st = set_remote_auth(st, canon_j, flag, unit_idx=u_i)
        obs_p = hflash_observe(batch, st, k, units="physical", unpaired=False)

        proposed_step = torch.zeros((b, m), dtype=torch.float64)
        send_mask_step = torch.zeros((b, m), dtype=torch.bool)

        for u_i in range(b):
            tk = t0 + timedelta(seconds=k * dt_by_u[u_i])
            evs = build_v1_events_from_wiring(
                batch,
                obs_p,
                st,
                u_i,
                tk,
                dt_s=dt_by_u[u_i],
                prev_step_transport=prev_transport[u_i],
            )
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

            for j, mname in enumerate(specs_u[u_i].mv_names):
                if float(obs_p["mv_mask"][u_i, j].item()) <= 0.5:
                    continue
                mv_d = dec["moves"][mname]
                statuses[u_i][k][mname] = str(mv_d["status"])
                reasons[u_i][k][mname] = mv_d.get("reason")
                req_states[u_i][k][mname] = dict(dec["request_states"][mname])
                if mv_d.get("reason") == "ack_stale":
                    ack_stale_count += 1
                wp_slew_j = max(1e-12, float(obs_p["mv_write_point_slew_nom"][u_i, j].item()))
                if mv_d["status"] == "suggest" and mv_d["proposed"] is not None:
                    proposed_step[u_i, j] = float(mv_d["proposed"])
                    send_mask_step[u_i, j] = True
                    actions[u_i, k, j] = max(-1.0, min(1.0, float(mv_d["delta"]) / wp_slew_j))
                else:
                    actions[u_i, k, j] = 0.0

        sent_mask_t[:, k] = send_mask_step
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
            prev_transport[u_i] = extract_step_transport_receipt(batch, st, episode=u_i)

        assert st.wiring_state is not None
        pkts_sent += int(st.wiring_state.last_packet_sent.sum().item())
        set_adp += int((st.wiring_state.last_settled_status == SETTLE_ADOPTED).sum().item())
        set_exp += int((st.wiring_state.last_settled_status == SETTLE_EXPIRED).sum().item())
        set_ep += int((st.wiring_state.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())

        u_t[:, k] = _perm_mv_pub(batch, st.u)
        xv_t[:, k] = _perm_mv_pub(batch, st.xv)
        yt_t[:, k] = _perm_cv_pub(batch, st.yt)
        eff_sp_t[:, k] = _perm_mv_pub(batch, st.wiring_state.effective_sp) * mvm_pub
        adopted_cmd_t[:, k] = _perm_mv_pub(batch, st.wiring_state.adopted_cmd) * mvm_pub

    return dict(
        actions=actions,
        sent_mask=sent_mask_t,
        u=u_t,
        xv=xv_t,
        yt=yt_t,
        eff_sp=eff_sp_t,
        adopted_cmd=adopted_cmd_t,
        statuses=statuses,
        reasons=reasons,
        req_states=req_states,
        sent_events_per_tick=sent_events_per_tick,
        ack_events_per_tick=ack_events_per_tick,
        ack_stale_count=ack_stale_count,
        packets_sent=pkts_sent,
        settled_adopted=set_adp,
        settled_expired=set_exp,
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
    adopted_scale: float = 100.0,
    label: str = "",
) -> None:
    for field in ("actions", "u", "xv", "yt", "eff_sp", "adopted_cmd"):
        tol = atol * max(1.0, float(adopted_scale)) if field == "adopted_cmd" else atol
        d_tn = float((tr[field] - pub_n[field]).abs().max().item())
        d_tp = float((tr[field] - pub_p[field]).abs().max().item())
        d_td = float((tr[field] - deliv[field]).abs().max().item())
        assert d_tn < tol, f"{label}: Train vs Public(norm) {field} max_diff={d_tn:.3e} >= {tol}"
        assert d_tp < tol, f"{label}: Train vs Public(phys) {field} max_diff={d_tp:.3e} >= {tol}"
        assert d_td < tol, f"{label}: Train vs Delivery(proposed-abs) {field} max_diff={d_td:.3e} >= {tol}"
    assert deliv["packets_sent"] == tr["packets_sent"], (
        f"{label}: packets_sent mismatch deliv={deliv['packets_sent']} != tr={tr['packets_sent']}"
    )
    assert deliv["settled_adopted"] == tr["settled_adopted"], (
        f"{label}: settled_adopted mismatch deliv={deliv['settled_adopted']} != tr={tr['settled_adopted']}"
    )
    assert deliv["settled_expired"] == tr["settled_expired"], (
        f"{label}: settled_expired mismatch deliv={deliv['settled_expired']} != tr={tr['settled_expired']}"
    )
    assert deliv["settled_rejected_epoch"] == tr["settled_rejected_epoch"], (
        f"{label}: settled_rejected_epoch mismatch deliv={deliv['settled_rejected_epoch']} != tr={tr['settled_rejected_epoch']}"
    )


def _count_channels_with_xv_diff(
    ref_xv: torch.Tensor,
    cand_xv: torch.Tensor,
    batch: ProcessBatch,
    *,
    thresh: float = 1e-5,
    exclude_mv: Optional[str] = None,
) -> tuple[int, float]:
    """Count `(unit, mv)` channels with `max_t |xv_ref - xv_cand| > thresh` (optionally excluding `exclude_mv`)."""
    n_bad = 0
    max_d = 0.0
    for u_i in range(batch.n):
        sp = batch.public_spec(episode=u_i, units="physical")
        for j, mname in enumerate(sp.mv_names):
            if exclude_mv is not None and mname == exclude_mv:
                continue
            d = float((ref_xv[u_i, :, j] - cand_xv[u_i, :, j]).abs().max().item())
            max_d = max(max_d, d)
            if d > thresh:
                n_bad += 1
    return n_bad, max_d


# ---------------------------------------------------------------------------
# Test 1: Exact #558 (23:59:10Z) 2x2 (period, delay) Matrix on 13-Port Header
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "period_ticks,delay_ticks",
    [(1, 0), (4, 0), (1, 3), (4, 3)],
    ids=["p1_d0", "p4_d0", "p1_d3", "p4_d3"],
)
def test_1_header6_2x2_period_delay_matrix_zero_ack_stale_and_exact_3entry_parity(
    tmp_path: Path,
    period_ticks: int,
    delay_ticks: int,
) -> None:
    """Exact `#558 (2026-12-21T23:59:10Z)` 2x2 `(period, delay)` matrix on 2-unit x 13-port mixed
    `header` (`dt=15s`, `32` steps) on `u_in_2`:
      - 0 `ack_stale` events
      - 0 channels with `xv` diff > `1e-5`
      - Exact 3-entry parity (Training, Public Bench norm/phys + PublicRunner, Delivery proposed-absolute)
      - Lossless `freeze_pack` / `thaw_pack` round-trip."""
    net = _make_active_policy(seed=570101)
    b_raw = _build_header6_base(2, seed=7571, pace_range=(1.0, 1.0))
    assert torch.allclose(b_raw.c["dt"], torch.full((2,), 15.0, dtype=b_raw.c["dt"].dtype)), (
        f"Expected dt=15s on header6 pace=1.0, got {b_raw.c['dt'].tolist()}"
    )

    b_wired = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": period_ticks, "delay_ticks": delay_ticks}},
    )
    b_thawed = _freeze_and_thaw(b_wired, tmp_path, f"hdr_p{period_ticks}_d{delay_ticks}")

    tr = _run_training(b_thawed, net, steps=32)
    pub_n = _run_public_bench(b_thawed, net, steps=32, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_thawed, net, steps=32, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_thawed, net, steps=32, name=f"p{period_ticks}_d{delay_ticks}")

    assert deliv["ack_stale_count"] == 0, f"(p={period_ticks}, d={delay_ticks}): unexpected ack_stale={deliv['ack_stale_count']}"
    n_bad_xv, max_xv = _count_channels_with_xv_diff(tr["xv"], deliv["xv"], b_thawed, thresh=1e-5)
    assert n_bad_xv == 0, f"(p={period_ticks}, d={delay_ticks}): {n_bad_xv} channels exceeded xv diff 1e-5 (max={max_xv:.3e})"
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label=f"p{period_ticks}_d{delay_ticks}")

    # Specifically verify on (4, 3) that `last_settled_age_s > 30s` genuinely occurred while a newer
    # request was legitimately in flight, yet `confirmed` remained True with ZERO false `ack_stale`!
    if (period_ticks, delay_ticks) == (4, 3):
        saw_aged_settled_with_inflight = False
        for u_i in range(2):
            mv_cfg = deliv["point_tables"][u_i]["mv"]["u_in_2"]
            assert mv_cfg["ack_timeout_s"] == pytest.approx(4.0 * 15.0)
            assert deliv["point_tables"][u_i]["max_age_s"] == pytest.approx(30.0)
            for k in range(32):
                rs_k = deliv["req_states"][u_i][k]["u_in_2"]
                if (
                    rs_k["last_settled_age_s"] is not None
                    and rs_k["last_settled_age_s"] > 30.0
                    and rs_k["pending_count"] >= 1
                ):
                    saw_aged_settled_with_inflight = True
                    assert rs_k["pending_timed_out"] is False
                    assert rs_k["confirmed"] is True
                    assert deliv["reasons"][u_i][k]["u_in_2"] != "ack_stale"
        assert saw_aged_settled_with_inflight, "Expected (4,3) to exercise settled_age > 30s while in-flight!"


# ---------------------------------------------------------------------------
# Test 2: 2x2 Cross-Ablation Proving BOTH View 1 & View 2 Are Necessary
# ---------------------------------------------------------------------------
def test_2_cross_ablation_2x2_proves_both_history_and_dispatch_views_necessary() -> None:
    """2x2 cross-ablation on the exact real `ControlV1Session` across `(4, 3)` AND genuine timeout
    (`delay_ticks=4, ack_timeout_ticks=2`):
      1. Neither unified (False, False)         -> `(4, 3)` hits `ack_stale > 0` & spills over `> 1e-5` to OTHER loops!
      2. Unify dispatch gate ONLY (False, True) -> `(4, 3)` STILL leaks `confirmed=0` via MV history into OTHER loops (`> 1e-5`)!
      3. Unify history input ONLY (True, False) -> genuine timeout (`delay=4 > ack_timeout=2`) STILL slips through dispatch gate!
      4. Unify BOTH (True, True)                -> 0 spillover on `(4, 3)` (`< 1e-5`) AND genuine timeout strictly blocked!"""
    net = _make_active_policy(seed=570202)
    b_raw = _build_header6_base(2, seed=7572, pace_range=(1.0, 1.0))

    # ---- Scenario A: (period=4, delay=3) on u_in_2 (exact #558 23:59:10Z spillover reproducer) ----
    b_43 = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": 4, "delay_ticks": 3}},
    )
    tr_43 = _run_training(b_43, net, steps=32)

    d_neither_43 = _run_delivery_v1(b_43, net, steps=32, name="ab_ff", unify_history=False, unify_dispatch=False)
    d_disp_only_43 = _run_delivery_v1(b_43, net, steps=32, name="ab_ft", unify_history=False, unify_dispatch=True)
    d_hist_only_43 = _run_delivery_v1(b_43, net, steps=32, name="ab_tf", unify_history=True, unify_dispatch=False)
    d_both_43 = _run_delivery_v1(b_43, net, steps=32, name="ab_tt", unify_history=True, unify_dispatch=True)

    # Cell (False, False): hits ack_stale (14 events across 2 units x 7 cycles) and spills over to other loops!
    assert d_neither_43["ack_stale_count"] > 0, "Expected neither-unified arm to reproduce ack_stale on (4,3)"
    other_bad_ff, other_max_ff = _count_channels_with_xv_diff(
        tr_43["xv"], d_neither_43["xv"], b_43, thresh=1e-5, exclude_mv="u_in_2"
    )
    assert other_bad_ff >= 1 and other_max_ff > 1e-5, (
        f"Expected neither-unified arm to spill over > 1e-5 to peer loops, got {other_bad_ff} channels (max={other_max_ff:.3e})"
    )

    # Cell (False, True) — Unify dispatch gate ONLY:
    # Even with zero dispatch `ack_stale`, closed-window `confirmed=0` STILL leaks into MV history col 7
    # and spills over via the Channel Transformer into OTHER loops (`> 1e-5`)!
    assert d_disp_only_43["ack_stale_count"] == 0
    leaked_hist_zero = sum(
        1
        for u_i in range(2)
        for k in range(32)
        if d_disp_only_43["req_states"][u_i][k]["u_in_2"]["confirmed"] is False
    )
    assert leaked_hist_zero >= 10, f"Expected closed-window confirmed=0 history leaks, got {leaked_hist_zero}"
    other_bad_ft, other_max_ft = _count_channels_with_xv_diff(
        tr_43["xv"], d_disp_only_43["xv"], b_43, thresh=1e-5, exclude_mv="u_in_2"
    )
    assert other_bad_ft >= 1 and other_max_ft > 1e-5, (
        f"Expected dispatch-only unification to STILL spill over > 1e-5 via MV history, "
        f"got {other_bad_ft} channels (max={other_max_ft:.3e})"
    )

    # Cell (True, True) — Unify BOTH: 0 ack_stale and 0 spillover everywhere (< 1e-5)!
    assert d_both_43["ack_stale_count"] == 0
    all_bad_tt, all_max_tt = _count_channels_with_xv_diff(tr_43["xv"], d_both_43["xv"], b_43, thresh=1e-5)
    assert all_bad_tt == 0 and all_max_tt < 1e-5, (
        f"Expected unified BOTH arm to have 0 spillover on (4,3), got {all_bad_tt} channels (max={all_max_tt:.3e})"
    )
    # Cell (True, False) — Unify history ONLY: history confirmed stays True on (4,3), YET legacy dispatch
    # gate STILL fires false `ack_stale` on slow-write/quiet channels AND fails Scenario B below!
    assert all(
        d_hist_only_43["req_states"][u_i][k]["u_in_2"]["confirmed"] is True
        for u_i in range(2)
        for k in range(32)
    )
    assert d_hist_only_43["ack_stale_count"] > 0

    # ---- Scenario B: Genuine late arrival / timeout (`delay_ticks=4, ack_timeout_ticks=2` on u_in_2) ----
    b_to = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": 1, "delay_ticks": 4, "ack_timeout_ticks": 2}},
    )
    tr_to = _run_training(b_to, net, steps=12)
    pub_to = _run_public_bench(b_to, net, steps=12, units="physical", verify_runner=True)
    d_hist_only_to = _run_delivery_v1(b_to, net, steps=12, name="ab_to_tf", unify_history=True, unify_dispatch=False)
    d_both_to = _run_delivery_v1(b_to, net, steps=12, name="ab_to_tt", unify_history=True, unify_dispatch=True)

    # Cell (True, False) — Unify history input ONLY:
    # At k=3 and k=4 (pending req #1 aged 3,4 > ack_timeout=2, BEFORE late arrival settles!),
    # Training & Bench block `u_in_2`, YET history-only Delivery STILL slips through dispatch gate!
    slipped_through = sum(
        1
        for u_i in range(2)
        for k in (3, 4)
        if d_hist_only_to["statuses"][u_i][k]["u_in_2"] == "suggest"
    )
    assert slipped_through >= 2, (
        f"Expected history-only arm to let genuinely timed-out request slip through dispatch gate, got {slipped_through}"
    )
    assert d_hist_only_to["packets_sent"] > tr_to["packets_sent"]

    # Cell (True, True) — Unify BOTH: strictly blocks k=3,4 (and post-expiry k>=5) identically to Training & Bench!
    for u_i in range(2):
        for k in range(3, 12):
            assert d_both_to["statuses"][u_i][k]["u_in_2"] == "unavailable", f"u={u_i}, k={k}"
            assert d_both_to["reasons"][u_i][k]["u_in_2"] == "request_timeout", f"u={u_i}, k={k}"
            assert d_both_to["req_states"][u_i][k]["u_in_2"]["confirmed"] is False
    _assert_3entry_parity(tr_to, pub_to, pub_to, d_both_to, atol=1e-5, adopted_scale=100.0, label="ab_to_both")


# ---------------------------------------------------------------------------
# Test 3: Combined-Regime Stress Matrix (Zero AIO Plant-Name Branches)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pi_on_outflow", [True, False], ids=["pi_outflow_direct_u_in_2", "pi_inflow_sp_u_in_2"])
def test_3a_swapped_sp_vs_direct_with_period4_delay3_on_header6(pi_on_outflow: bool) -> None:
    """Swapped SP vs direct (`u_in_2` as `direct_actuator` vs `outer_pi_sp`) with `(period=4, delay=3)`."""
    net = _make_active_policy(seed=570301)
    b_raw = _build_header6_base(2, seed=7573, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=pi_on_outflow,
        channel_overrides={"u_in_2": {"period_ticks": 4, "delay_ticks": 3}},
    )
    tr = _run_training(b_w, net, steps=32)
    pub_n = _run_public_bench(b_w, net, steps=32, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_w, net, steps=32, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_w, net, steps=32, name=f"swap_{int(pi_on_outflow)}")

    expected_kind = "direct" if pi_on_outflow else "pid_sp"
    assert deliv["point_tables"][0]["mv"]["u_in_2"]["kind"] == expected_kind
    assert deliv["ack_stale_count"] == 0
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label=f"swap_{expected_kind}")


@pytest.mark.parametrize(
    "pace,expected_dt",
    [(1.0, 15.0), (2.0, 30.0)],
    ids=["dt15s", "dt30s"],
)
def test_3b_changed_sampling_period_dt_with_period4_delay3(pace: float, expected_dt: float) -> None:
    """Changed sampling period (`pace=1.0 -> dt=15s` vs `pace=2.0 -> dt=30s`) with `(period=4, delay=3)`:
    `ack_timeout_s` scales strictly as `(delay_ticks + 1) * dt_s`, 0 `ack_stale`, exact 3-entry parity."""
    net = _make_active_policy(seed=570302)
    b_raw = _build_header6_base(2, seed=7574, pace_range=(pace, pace))
    assert torch.allclose(b_raw.c["dt"], torch.full((2,), expected_dt, dtype=b_raw.c["dt"].dtype))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": 4, "delay_ticks": 3}},
    )
    tr = _run_training(b_w, net, steps=24)
    pub_n = _run_public_bench(b_w, net, steps=24, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_w, net, steps=24, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_w, net, steps=24, name=f"dt{int(expected_dt)}")

    assert deliv["point_tables"][0]["period_s"] == pytest.approx(expected_dt)
    assert deliv["point_tables"][0]["mv"]["u_in_2"]["ack_timeout_s"] == pytest.approx(4.0 * expected_dt)
    assert deliv["ack_stale_count"] == 0
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label=f"dt{int(expected_dt)}")


def test_3c_genuine_late_arrival_timeout_blocked_identically_all_3_entries(tmp_path: Path) -> None:
    """Genuine late arrival / timeout (`delay_ticks=4, ack_timeout_ticks=2` on `u_in_2`, `period=4`):
      - Active pending timeout triggers at `k=3, 4` (`obs["mv_pending_timed_out"] == 1`, `mv_confirmed == 0`,
        `mv_issue_eligible == 0`) BEFORE late arrival settles!
      - At `step(k=4)` the late packet settles as `SETTLE_EXPIRED` (NOT adopted!).
      - Delivery reports `status="unavailable"`, `reason="request_timeout"` on `k >= 3` while peer
        loops keep running, and Training == Bench == Delivery `< 1e-5` across all 13 channels!"""
    net = _make_active_policy(seed=570303)
    b_raw = _build_header6_base(2, seed=7575, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": 4, "delay_ticks": 4, "ack_timeout_ticks": 2}},
    )
    b_th = _freeze_and_thaw(b_w, tmp_path, "genuine_timeout")

    tr = _run_training(b_th, net, steps=16)
    pub_n = _run_public_bench(b_th, net, steps=16, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_th, net, steps=16, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_th, net, steps=16, name="timeout")

    assert deliv["ack_stale_count"] == 0
    assert tr["settled_expired"] == deliv["settled_expired"] == 2
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label="genuine_timeout")

    for u_i in range(2):
        sp = b_th.public_spec(episode=u_i, units="physical")
        j_u2 = sp.mv_names.index("u_in_2")
        # Req #1 sent at k=0 only; k=4 open window was blocked by pending_timed_out; k=8,12 blocked post-expiry!
        assert bool(deliv["sent_mask"][u_i, 0, j_u2].item()) is True
        assert not bool(deliv["sent_mask"][u_i, 1:, j_u2].any().item())
        assert float(tr["actions"][u_i, 1:, j_u2].abs().max().item()) == 0.0
        for k in range(3, 16):
            assert deliv["statuses"][u_i][k]["u_in_2"] == "unavailable"
            assert deliv["reasons"][u_i][k]["u_in_2"] == "request_timeout"
            assert deliv["req_states"][u_i][k]["u_in_2"]["pending_timed_out"] is True
            assert deliv["req_states"][u_i][k]["u_in_2"]["confirmed"] is False
        # Late arrival settled as "expired" at step(k=4) -> ack("expired") arrives at k=5!
        assert deliv["ack_events_per_tick"][u_i][5].get("u_in_2") == ["expired"]
        # Peer channels stayed completely healthy and active!
        assert deliv["statuses"][u_i][4]["u_hdr"] in ("suggest", "hold")
        assert deliv["req_states"][u_i][4]["u_hdr"]["confirmed"] is True


def test_3d_single_in_flight_policy_blocks_concurrent_and_resumes_cleanly(tmp_path: Path) -> None:
    """`in_flight_policy="single_in_flight"` (`period_ticks=1, delay_ticks=3` on `u_in_2`):
      - While req is in flight (`k=1,2,3`), `confirmed` stays `1.0`, dispatch blocks (`in_flight_busy`,
        `mv_issue_eligible=0`), ZERO concurrent send occurs!
      - Immediately upon settlement (`k=4`), channel cleanly resumes issuing!
      - Exact 3-entry parity `< 1e-5` and `rl_roll` `ep["ok"]` respects `single_in_flight` gate!"""
    net = _make_active_policy(seed=570304)
    b_raw = _build_header6_base(2, seed=7576, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={
            "u_in_2": {"period_ticks": 1, "delay_ticks": 3, "in_flight_policy": "single_in_flight"}
        },
    )
    b_th = _freeze_and_thaw(b_w, tmp_path, "single_in_flight")

    tr = _run_training(b_th, net, steps=16)
    pub_n = _run_public_bench(b_th, net, steps=16, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_th, net, steps=16, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_th, net, steps=16, name="single_in_flight")

    assert deliv["ack_stale_count"] == 0
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label="single_in_flight")

    for u_i in range(2):
        sp = b_th.public_spec(episode=u_i, units="physical")
        j_u2 = sp.mv_names.index("u_in_2")
        # Pending count on u_in_2 NEVER exceeds 1!
        for k in range(16):
            rs_k = deliv["req_states"][u_i][k]["u_in_2"]
            assert rs_k["pending_count"] <= 1, f"u={u_i}, k={k}: concurrent send violated single_in_flight!"
            assert rs_k["confirmed"] is True, f"u={u_i}, k={k}: single_in_flight must keep history confirmed=True!"
            if rs_k["pending_count"] == 1:
                assert deliv["statuses"][u_i][k]["u_in_2"] == "hold"
                assert deliv["reasons"][u_i][k]["u_in_2"] == "in_flight_busy"
                assert float(tr["actions"][u_i, k, j_u2].abs().item()) == 0.0
                assert float(tr["mob"][u_i, k, j_u2].item()) == 0.0
        # Verify it actually sent multiple sequential waves (e.g. k=0, k=4, k=8, ...)
        sent_ticks = [k for k in range(16) if bool(deliv["sent_mask"][u_i, k, j_u2].item())]
        assert len(sent_ticks) >= 2, f"Expected sequential waves after settlement, got sent_ticks={sent_ticks}"
        for a_t, b_t in zip(sent_ticks, sent_ticks[1:]):
            assert b_t - a_t >= 4, f"Consecutive sends {a_t}, {b_t} overlapped delay_ticks=3!"

    # Also verify RL rollout (`ep["ok"]`) matches `single_in_flight` issue-eligibility mask!
    env_rl = HflashPretrainArena.from_batch(
        net.cfg, b_th, steps=16, plan_steps=16, seed=7576, history="cold_start", guard_mode="adaptive", quiet=True
    )
    ep = rl_roll(net, env_rl, steps=16, groups=1, seed=11, sigma=0.0)
    for u_i in range(2):
        j_u2 = b_th.public_spec(episode=u_i, units="physical").mv_names.index("u_in_2")
        assert torch.equal(ep["ok"][u_i, :, j_u2] > 0.5, tr["mob"][u_i, :, j_u2] > 0.5)


def test_3e_unconfirmed_policy_blocks_and_marks_unconfirmed_all_3_entries(tmp_path: Path) -> None:
    """`in_flight_policy="unconfirmed"` on `u_in_2`: `confirmed=0` AND execution blocked identically
    across Training, Public Bench, and Delivery, while peer channels continue normally."""
    net = _make_active_policy(seed=570305)
    b_raw = _build_header6_base(2, seed=7577, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"in_flight_policy": "unconfirmed"}},
    )
    b_th = _freeze_and_thaw(b_w, tmp_path, "unconfirmed")

    tr = _run_training(b_th, net, steps=16)
    pub_n = _run_public_bench(b_th, net, steps=16, units="normalized", verify_runner=True)
    pub_p = _run_public_bench(b_th, net, steps=16, units="physical", verify_runner=True)
    deliv = _run_delivery_v1(b_th, net, steps=16, name="unconfirmed")

    assert deliv["ack_stale_count"] == 0
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label="unconfirmed")

    for u_i in range(2):
        sp = b_th.public_spec(episode=u_i, units="physical")
        j_u2 = sp.mv_names.index("u_in_2")
        assert float(tr["actions"][u_i, :, j_u2].abs().max().item()) == 0.0
        assert float(tr["mob"][u_i, :, j_u2].max().item()) == 0.0
        assert not bool(deliv["sent_mask"][u_i, :, j_u2].any().item())
        for k in range(16):
            assert float(tr["rows"][u_i, k, b_th.ncv + j_u2, 7].item()) == 0.0
            assert deliv["statuses"][u_i][k]["u_in_2"] == "unavailable"
            assert deliv["reasons"][u_i][k]["u_in_2"] == "unconfirmed_channel"
            assert deliv["req_states"][u_i][k]["u_in_2"]["confirmed"] is False
            assert "u_in_2" not in deliv["sent_events_per_tick"][u_i][k]
            assert "u_in_2" not in deliv["ack_events_per_tick"][u_i][k]
    # Peer loops remain active and moving
    assert tr["packets_sent"] > 0


def test_3f_auth_revoke_stale_epoch_regrant_combined_with_period4_delay3(tmp_path: Path) -> None:
    """Mid-episode remote auth revoke (`k=10`) + stale in-flight epoch rejection (`k=11`) + re-grant (`k=18`)
    combined with `(period=4, delay=3)` on `u_in_2` across 32 steps: exact 3-entry parity `< 1e-5`,
    0 `ack_stale`, zero fake `sent` while revoked, and clean autonomous recovery on `k=20`!"""
    net = _make_active_policy(seed=570306)
    b_raw = _build_header6_base(2, seed=7578, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={"u_in_2": {"period_ticks": 4, "delay_ticks": 3}},
    )
    b_th = _freeze_and_thaw(b_w, tmp_path, "revoke_p4_d3")

    auth_sched = {
        10: [("u_in_2", False)],  # Revoke while req from k=8 (deliver=11) is in flight!
        18: [("u_in_2", True)],   # Re-grant before next open window at k=20!
    }
    tr = _run_training(b_th, net, steps=32, auth_schedule_by_name=auth_sched)
    pub_n = _run_public_bench(b_th, net, steps=32, units="normalized", auth_schedule_by_name=auth_sched, verify_runner=False)
    pub_p = _run_public_bench(b_th, net, steps=32, units="physical", auth_schedule_by_name=auth_sched, verify_runner=False)
    deliv = _run_delivery_v1(b_th, net, steps=32, name="revoke_p4_d3", auth_schedule_by_name=auth_sched)

    assert deliv["ack_stale_count"] == 0
    assert tr["settled_rejected_epoch"] == deliv["settled_rejected_epoch"] == 2
    _assert_3entry_parity(tr, pub_n, pub_p, deliv, atol=1e-5, adopted_scale=100.0, label="revoke_p4_d3")

    for u_i in range(2):
        j_u2 = b_th.public_spec(episode=u_i, units="physical").mv_names.index("u_in_2")
        # Revoked window k=10..17: unavailable, zero action, zero fake sent!
        for k in range(10, 18):
            assert float(tr["actions"][u_i, k, j_u2].abs().item()) == 0.0
            assert deliv["statuses"][u_i][k]["u_in_2"] == "unavailable"
            assert deliv["reasons"][u_i][k]["u_in_2"] == "write_not_allowed"
            assert deliv["req_states"][u_i][k]["u_in_2"]["confirmed"] is False
            if k >= 11:
                assert "u_in_2" not in deliv["sent_events_per_tick"][u_i][k]
        # Stale in-flight packet from k=8 settled as rejected at step(k=11) -> ack("rejected") arrives at k=12!
        assert deliv["ack_events_per_tick"][u_i][12].get("u_in_2") == ["rejected"]
        # Re-granted at k=18: confirmed immediately restores True, closed windows k=18,19 hold, open k=20 resumes!
        assert deliv["req_states"][u_i][18]["u_in_2"]["confirmed"] is True
        assert deliv["statuses"][u_i][18]["u_in_2"] == "hold"
        assert deliv["reasons"][u_i][18]["u_in_2"] == "write_window_closed"
        assert bool(deliv["sent_mask"][u_i, 20:, j_u2].any().item()) is True


def test_3g_wiring_sim_state_dense_ops_and_purity_isolation_guards() -> None:
    """Verify dense `WiringSimState` request-state tensor ops (`clone`, `select_units`, `where`,
    `concat`, `state_dict`/`load_state_dict`), zero `.nonzero()` in `hflash/wiring.py`, pure Hflash,
    and strict deployment controller isolation."""
    b_raw = _build_header6_base(2, seed=7579, pace_range=(1.0, 1.0))
    b_w = _compile_header6_wiring(
        b_raw,
        pi_on_outflow=True,
        channel_overrides={
            "u_in_2": {"period_ticks": 1, "delay_ticks": 4, "ack_timeout_ticks": 2, "in_flight_policy": "single_in_flight"}
        },
    )
    st = hflash_reset(b_w, calm=True)
    # Step 3 ticks with small delta on all channels so pending_count / pending_timed_out populate
    cmd = torch.full((2, b_w.nmv), 0.15, dtype=b_w.dtype)
    for k in range(3):
        st, _ = hflash_step(b_w, st, cmd, k, calm=True, unpermute=True)
    assert st.wiring_state is not None
    ws = st.wiring_state

    # Verify clone, select_units, state_dict/load_state_dict, where, concat preserve all request-state fields
    ws_c = ws.clone()
    assert torch.equal(ws_c.last_settled_tick, ws.last_settled_tick)
    assert torch.equal(ws_c.last_settled_timed_out, ws.last_settled_timed_out)
    assert torch.equal(ws_c.pending_count, ws.pending_count)
    assert torch.equal(ws_c.pending_oldest_send_tick, ws.pending_oldest_send_tick)
    assert torch.equal(ws_c.pending_timed_out, ws.pending_timed_out)

    ws_rt = WiringSimState.load_state_dict(ws.state_dict())
    assert torch.equal(ws_rt.pending_count, ws.pending_count)
    assert torch.equal(ws_rt.pending_oldest_send_tick, ws.pending_oldest_send_tick)
    assert torch.equal(ws_rt.pending_timed_out, ws.pending_timed_out)
    assert torch.equal(ws_rt.last_settled_tick, ws.last_settled_tick)

    ws_u0 = ws.select_units([0])
    ws_u1 = ws.select_units([1])
    ws_cat = concat_wiring_states([ws_u0, ws_u1])
    assert torch.equal(ws_cat.pending_count, ws.pending_count)
    assert torch.equal(ws_cat.pending_timed_out, ws.pending_timed_out)

    st0 = hflash_reset(b_w, calm=True)
    assert st0.wiring_state is not None
    ws_w = WiringSimState.where(torch.tensor([True, False]), ws, st0.wiring_state)
    assert torch.equal(ws_w.pending_count[0], ws.pending_count[0])
    assert torch.equal(ws_w.pending_count[1], st0.wiring_state.pending_count[1])

    # Static purity & isolation guards (AST check so docstrings mentioning "zero .nonzero()" don't false-positive)
    import ast
    import aio.m4.control_v1 as cv1_mod
    import aio.m4.hflash_controller as hc_mod
    import hflash.wiring as hf_wiring_mod

    wf_src = Path(hf_wiring_mod.__file__).read_text(encoding="utf-8")
    wf_tree = ast.parse(wf_src)
    nz_lines = [
        node.lineno
        for node in ast.walk(wf_tree)
        if isinstance(node, ast.Attribute) and node.attr == "nonzero"
    ]
    assert not nz_lines, f"hflash/wiring.py must stay 100% dense (zero .nonzero() calls), found at lines {nz_lines}"
    assert "import aio" not in wf_src and "from aio" not in wf_src, "hflash/wiring.py must never import aio"

    for mod in (hc_mod, cv1_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "hflash.wiring" not in src, f"{mod.__name__} must never import hflash.wiring"
        assert "wiring_spec" not in src, f"{mod.__name__} must never inspect wiring_spec"
        assert "wiring_state" not in src, f"{mod.__name__} must never inspect wiring_state"
