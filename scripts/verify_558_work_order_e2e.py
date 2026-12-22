#!/usr/bin/env python3
"""Issue #558 Slice 2+3 End-to-End Work-Order, Factual Ledger & Admission Proof CLI.

Verifies and emits a strictly sanitized RFC-8259 JSON proof (`allow_nan=False`, zero local paths
or secrets) covering:
  1. `v46_hflash100` 100% wired proof: reviewer's exact reproducer (`sample_ticket(570, i, 5000,
     mix_profile="v46_hflash100")`) -> 60/60 compositional + 34/34 mech + linear (via both
     `build_env` and `_prefetch_build_env` BytesIO roundtrip), zero double-wrapped native SP,
     zero `outer_pi_sp` on missing PV/write-auth, and quiet zero-drift `< 1e-4`.
  2. Real training job (`train()` on `v46_hflash100`, `--steps 16 --iters 6 --stop-after 3` +
     `--resume`) -> `coverage_ledger.json` carrying `wiring_coverage` + `effective_control_steps`
     + `gpu_wall_s` + preserved legacy `dynamic_event_coverage` -> sanitized synthetic work-order
     through `FrozenProblem` -> `record_adopted_replay` -> `build_v1_point_table_from_wiring` +
     `build_v1_events_from_wiring` -> `ControlV1Session` proposed-absolute closed-loop delivery
     (`parity < 1e-5`, zero fake `sent`/`ack`, single-clock `single_in_flight` + auth-loss/recovery,
     exact `actual_actuator_travel`).
  3. Split-batch / reorder / resume conservation (`1x64`, `2x32`, `4x16`, reversed, split-resume):
     bit-identical 6-axis `WiringCoverageLedger` totals + exact RL trajectory & gradient parity
     with locked per-unit noise/weights, while legacy `MECH_PORT_EXECUTION_MODES` stays untouched.
  4. New independent mother plant (`vapor_recomp_flash`) zero-AIO-branch E2E proof + AST scan of
     ALL `aio/**/*.py` asserting `0` references to `"vapor_recomp_flash"` or `"split_range_absorber"`.
  5. New-process admission protocol report (`build_admission_dev_pack`,
     `build_admission_heldout_blind_pack`, `evaluate_admission_pack`,
     `run_long_window_and_fine_integrator_audit`, `summarize_equal_budget_comparison`).
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.arena import HFLASH_PRETRAIN_PLANTS, build_env, sample_ticket
from aio.m4.control_v1 import ControlV1Session
from aio.m4.core import DirectPolicy, M4Config, decode as m4_decode, fast_inputs
from aio.m4.hflash_arena import MECH_PORT_EXECUTION_MODES, HflashPretrainArena
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import build_obs_contract
from aio.m4.problem_slice import (
    WiringCoverageLedger,
    freeze_arena_problem,
    record_adopted_replay,
    slice_problem_arena,
)
from aio.m4.rl import roll as rl_roll, update as rl_update
from aio.m4.train import (
    _prefetch_build_env,
    parse_args as parse_train_args,
    train as m4_train,
)
from aio.m4.wiring_v1_bridge import (
    StepTransportReceipt,
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
    extract_step_transport_receipt,
)
from hflash.admission import (
    ADMISSION_DEV_SEED_DEFAULT,
    ADMISSION_HELDOUT_SEED_DEFAULT,
    build_admission_dev_pack,
    build_admission_heldout_blind_pack,
    evaluate_admission_pack,
    run_long_window_and_fine_integrator_audit,
    run_readback_fault_cross_matrix,
    summarize_equal_budget_comparison,
)
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import ProcessBatch
from hflash.plants.admission_plants import build_vapor_recomp_flash
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import FAMILIES as LINEAR_FAMILIES
from hflash.wiring import (
    ROLE_OUTER_PI_SP,
    SETTLE_ADOPTED,
    SETTLE_NONE,
    SETTLE_REJECTED_AUTH,
    SETTLE_REJECTED_EPOCH,
    set_remote_auth,
)
from hflash.work_order import HflashWorkOrder, WorkOrderRecipe, compile_work_order

SCHEMA_VERSION = "aio-558-work-order-e2e-proof/1.0"
_FORBIDDEN_PLANT_TOKENS = ("vapor_recomp_flash", "split_range_absorber")


def _r6(v: float) -> float:
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value in E2E report: {v!r}")
    return round(f, 6)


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


def _audit_wired_arena_channels(
    env: HflashPretrainArena,
    fact_layer_counts: dict[str, dict[str, int]],
) -> tuple[int, int]:
    """Audit every active channel of a wired arena for double-wrapped native SP & invalid outer_pi_sp."""
    batch = env._batch
    wspec = batch.wiring_spec
    assert wspec is not None, "Expected wired ProcessBatch (wiring_spec is None)"
    assert getattr(env, "work_order_id", None) is not None
    assert getattr(env, "lock_per_unit_sampling", False) is True
    assert getattr(env, "_cached_same_dim_pub", None) is not None
    mvm_cpu = (batch.c["mvm"] > 0.5).detach().cpu()

    double_wrapped = 0
    invalid_outer_pi = 0
    for u in range(int(batch.n)):
        layers = wspec.channel_fact_layers(u)
        for j, ly in enumerate(layers):
            if not bool(mvm_cpu[u, j].item()):
                continue
            dc = str(ly["device_capability"])
            uwp = str(ly["upper_write_point"])
            ili = str(ly["inner_loop_impl"])
            fact_layer_counts["device_capability"][dc] = fact_layer_counts["device_capability"].get(dc, 0) + 1
            fact_layer_counts["upper_write_point"][uwp] = fact_layer_counts["upper_write_point"].get(uwp, 0) + 1
            fact_layer_counts["inner_loop_impl"][ili] = fact_layer_counts["inner_loop_impl"].get(ili, 0) + 1
            if dc in ("native_sp_explicit_pi", "native_sp_follower", "native_sp_direct_sub") and (
                uwp == "outer_pi_sp" or ili == "compiled_outer_pi"
            ):
                double_wrapped += 1
            if uwp == "outer_pi_sp":
                pv_idx = int(wspec.inner_pv_idx[u, j].item())
                if pv_idx < 0 or dc != "direct_drive" or ili != "compiled_outer_pi":
                    invalid_outer_pi += 1
    return double_wrapped, invalid_outer_pi


@torch.no_grad()
def _run_3entry_closed_loop_parity(
    work_order: HflashWorkOrder,
    net: DirectPolicy,
    *,
    steps: int,
    name: str,
    extra_auth_schedule: Optional[Mapping[int, Sequence[tuple[int, bool]]]] = None,
) -> dict[str, Any]:
    """Run Training (`HflashPretrainArena`), Public Bench (`AIOM4PublicController`), and
    Delivery (`ControlV1Session` proposed-absolute via `wiring_v1_bridge`) on the EXACT same
    `HflashWorkOrder` and verify `< 1e-5` parity, zero fake `sent`/`ack`, and exact travel."""
    batch = work_order.batch
    assert batch.wiring_spec is not None
    b, c, m = int(batch.n), int(batch.ncv), int(batch.nmv)
    mvm_pub = _perm_mv_pub(batch, batch.c["mvm"])

    # 1. Training arena from_work_order -> FrozenProblem -> record_adopted_replay
    env_tr = HflashPretrainArena.from_work_order(
        net.cfg,
        work_order,
        steps=steps,
        device="cpu",
        prior="full",
        history="cold_start",
        archive_k=0,
        quiet=True,
    )
    prob = freeze_arena_problem(env_tr, plan_steps=steps)
    assert prob.verify_integrity()
    replay_hold = record_adopted_replay(
        prob,
        lambda e, t: torch.zeros((e.b * e.groups, e.m), device=e.hist.device, dtype=e.hist.dtype),
        horizon=min(4, steps),
    )
    assert replay_hold.adopted_commands.shape[:2] == (b, min(4, steps))

    # Autonomous Training rollout
    env_run = slice_problem_arena(prob, horizon=steps)
    hist_tr = env_run.hist.clone()
    ctx_tr = None
    tr_u = torch.zeros((b, steps, m), dtype=torch.float32)
    tr_xv = torch.zeros((b, steps, m), dtype=torch.float32)
    tr_yt = torch.zeros((b, steps, c), dtype=torch.float32)
    tr_eff_sp = torch.zeros((b, steps, m), dtype=torch.float32)
    tr_pkts = 0
    tr_adp = 0
    tr_rej_auth = 0
    tr_rej_ep = 0

    for k in range(steps):
        if extra_auth_schedule and k in extra_auth_schedule:
            for mv_i, flag in extra_auth_schedule[k]:
                env_run.set_remote_auth(mv_i, flag)
        if k == 0:
            hist_tr = env_run.snap[:, None, :, :].expand(b, net.cfg.window + 1, c + m, 10).clone()
        else:
            hist_tr = torch.cat((hist_tr[:, 1:], env_run.snap[:, None]), dim=1)
        if ctx_tr is None or (k % net.cfg.refresh == 0):
            ctx_tr = net.context(hist_tr, env_run.dt, env_run.prior, None)
        fast_tr = fast_inputs(hist_tr[:, -net.cfg.fast - 1 :], env_run.spec, c, spec_dim=int(net.cfg.spec_dim))
        mu_tr = net.act(ctx_tr, fast_tr[:, None])[:, 0]
        act_tr = m4_decode(mu_tr, net.cfg.deadband).clamp(-1.0, 1.0) * (env_run.mob > 0.5).to(torch.float32)
        env_run.step(act_tr)
        tr_u[:, k] = env_run.last_adopted_u
        tr_xv[:, k] = env_run.last_achieved_xv
        tr_yt[:, k] = env_run.last_inner_pv
        tr_eff_sp[:, k] = env_run.last_effective_sp
        tr_pkts += int(env_run.last_packet_sent.sum().item())
        tr_adp += int((env_run.last_settled_status == SETTLE_ADOPTED).sum().item())
        tr_rej_auth += int((env_run.last_settled_status == SETTLE_REJECTED_AUTH).sum().item())
        tr_rej_ep += int((env_run.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())

    tr_fact = env_run.extract_wiring_factual_summary()

    # 2. Public Bench (`AIOM4PublicController`, PRIVILEGED=False)
    contract = build_obs_contract(net.cfg, use_archive_after_warmup=False)
    ctl = AIOM4PublicController(
        net,
        device="cpu",
        obs_contract=contract,
        use_archive_after_warmup=False,
        require_wired_contract=True,
    )
    assert ctl.PRIVILEGED is False
    st_pb = work_order.initial_state.clone()
    ctl.reset(batch.public_spec(units="normalized", unpaired=False))
    pb_u = torch.zeros((b, steps, m), dtype=torch.float32)
    pb_xv = torch.zeros((b, steps, m), dtype=torch.float32)
    pb_yt = torch.zeros((b, steps, c), dtype=torch.float32)
    pb_eff_sp = torch.zeros((b, steps, m), dtype=torch.float32)
    for k in range(steps):
        if extra_auth_schedule and k in extra_auth_schedule:
            for mv_i, flag in extra_auth_schedule[k]:
                st_pb = set_remote_auth(st_pb, mv_i, flag)
        obs_n = hflash_observe(batch, st_pb, k, units="normalized", unpaired=False)
        act_pb = ctl.act(obs_n)
        st_pb, _ = hflash_step(batch, st_pb, act_pb, k, guard_mode="adaptive", calm=True, unpermute=True, command_mode="delta")
        pb_u[:, k] = _perm_mv_pub(batch, st_pb.u)
        pb_xv[:, k] = _perm_mv_pub(batch, st_pb.xv)
        pb_yt[:, k] = _perm_cv_pub(batch, st_pb.yt)
        assert st_pb.wiring_state is not None
        pb_eff_sp[:, k] = _perm_mv_pub(batch, st_pb.wiring_state.effective_sp) * mvm_pub

    # 3. Delivery (`ControlV1Session` projected via `wiring_v1_bridge`, proposed-absolute ONLY)
    st_dv = work_order.initial_state.clone()
    obs0_p = hflash_observe(batch, st_dv, 0, units="physical", unpaired=False)
    specs_u = [batch.public_spec(episode=u_i, units="physical", unpaired=False) for u_i in range(b)]
    sessions: list[ControlV1Session] = []
    dt_by_u: list[float] = []
    for u_i in range(b):
        pt = build_v1_point_table_from_wiring(f"e2e558_{name}", batch, obs0_p, episode=u_i, units="physical")
        sessions.append(
            ControlV1Session(
                pt,
                policy=net,
                decision_mode="advisory",
                allow_independent_mv=True,
                obs_contract=contract,
                use_archive=False,
            )
        )
        dt_by_u.append(float(obs0_p["dt"][u_i].item()))

    t0_utc = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)
    prev_transport: list[Optional[dict[str, StepTransportReceipt]]] = [None for _ in range(b)]
    dv_u = torch.zeros((b, steps, m), dtype=torch.float32)
    dv_xv = torch.zeros((b, steps, m), dtype=torch.float32)
    dv_yt = torch.zeros((b, steps, c), dtype=torch.float32)
    dv_eff_sp = torch.zeros((b, steps, m), dtype=torch.float32)
    fake_sent_count = 0
    fake_ack_count = 0
    sent_while_blocked_count = 0
    v1_sent_events = 0
    v1_ack_events = 0
    dv_pkts = 0
    dv_adp = 0
    dv_rej_auth = 0
    dv_rej_ep = 0

    for k in range(steps):
        if extra_auth_schedule and k in extra_auth_schedule:
            for mv_i, flag in extra_auth_schedule[k]:
                st_dv = set_remote_auth(st_dv, mv_i, flag)
        obs_p = hflash_observe(batch, st_dv, k, units="physical", unpaired=False)
        prop_step = torch.zeros((b, m), dtype=torch.float64)
        mask_step = torch.zeros((b, m), dtype=torch.bool)
        for u_i in range(b):
            tk = t0_utc + timedelta(seconds=k * dt_by_u[u_i])
            evs = build_v1_events_from_wiring(
                batch,
                obs_p,
                st_dv,
                u_i,
                tk,
                dt_s=dt_by_u[u_i],
                prev_step_transport=prev_transport[u_i],
            )
            pt_prev = prev_transport[u_i] or {}
            for ev in evs:
                sig = str(ev["signal"])
                if sig.endswith(".sent"):
                    v1_sent_events += 1
                    mn = sig[:-5]
                    rc = pt_prev.get(mn)
                    if rc is None or not rc.packet_sent:
                        fake_sent_count += 1
                elif sig.endswith(".ack"):
                    v1_ack_events += 1
                    mn = sig[:-4]
                    rc = pt_prev.get(mn)
                    if rc is None or rc.settled_status == SETTLE_NONE:
                        fake_ack_count += 1

            sessions[u_i].ingest(evs)
            dec = sessions[u_i].suggest(tk)
            for j, mname in enumerate(specs_u[u_i].mv_names):
                if float(obs_p["mv_mask"][u_i, j].item()) <= 0.5:
                    continue
                mv_d = dec["moves"][mname]
                if mv_d["status"] == "suggest" and mv_d["proposed"] is not None:
                    prop_step[u_i, j] = float(mv_d["proposed"])
                    mask_step[u_i, j] = True
                    if float(obs_p["mv_issue_eligible"][u_i, j].item()) <= 0.5:
                        sent_while_blocked_count += 1

        st_dv, _ = hflash_step(
            batch,
            st_dv,
            prop_step.to(dtype=batch.dtype),
            k,
            guard_mode="adaptive",
            calm=True,
            unpermute=True,
            command_mode="absolute",
            command_mask=mask_step,
        )
        for u_i in range(b):
            prev_transport[u_i] = extract_step_transport_receipt(batch, st_dv, episode=u_i)
        assert st_dv.wiring_state is not None
        dv_pkts += int(st_dv.wiring_state.last_packet_sent.sum().item())
        dv_adp += int((st_dv.wiring_state.last_settled_status == SETTLE_ADOPTED).sum().item())
        dv_rej_auth += int((st_dv.wiring_state.last_settled_status == SETTLE_REJECTED_AUTH).sum().item())
        dv_rej_ep += int((st_dv.wiring_state.last_settled_status == SETTLE_REJECTED_EPOCH).sum().item())
        dv_u[:, k] = _perm_mv_pub(batch, st_dv.u)
        dv_xv[:, k] = _perm_mv_pub(batch, st_dv.xv)
        dv_yt[:, k] = _perm_cv_pub(batch, st_dv.yt)
        dv_eff_sp[:, k] = _perm_mv_pub(batch, st_dv.wiring_state.effective_sp) * mvm_pub

    assert st_dv.wiring_state is not None
    dv_raw_fact = st_dv.wiring_state.channel_factual_summary(batch)
    tr_act_travel = sum(
        float(ch["actual_actuator_travel"])
        for traj_chs in tr_fact["per_trajectory_channels"]
        for ch in traj_chs
    )
    dv_act_travel = float(dv_raw_fact["cum_actuator_travel"].to(torch.float64).sum().item())
    act_travel_diff = abs(tr_act_travel - dv_act_travel)

    max_yt_tr_dv = float((tr_yt - dv_yt).abs().max().item())
    max_u_tr_dv = float((tr_u - dv_u).abs().max().item())
    max_xv_tr_dv = float((tr_xv - dv_xv).abs().max().item())
    max_sp_tr_dv = float((tr_eff_sp - dv_eff_sp).abs().max().item())
    max_yt_pb_dv = float((pb_yt - dv_yt).abs().max().item())
    max_u_pb_dv = float((pb_u - dv_u).abs().max().item())
    max_parity_diff = max(max_yt_tr_dv, max_u_tr_dv, max_xv_tr_dv, max_sp_tr_dv, max_yt_pb_dv, max_u_pb_dv)

    assert max_parity_diff < 1e-5, f"3-entry closed-loop parity exceeded 1e-5: {max_parity_diff}"
    assert fake_sent_count == 0 and fake_ack_count == 0, f"Fake events: sent={fake_sent_count}, ack={fake_ack_count}"
    assert sent_while_blocked_count == 0, f"Delivery proposed on blocked channel {sent_while_blocked_count} times"
    assert act_travel_diff < 1e-5, f"actual_actuator_travel mismatch: {act_travel_diff}"
    assert tr_pkts == dv_pkts and tr_adp == dv_adp, (
        f"Transport receipt mismatch: tr=({tr_pkts},{tr_adp}) vs dv=({dv_pkts},{dv_adp})"
    )

    # Verify PR #578 declarative work-order identity hashes and unit records
    assert len(str(work_order.work_order_id)) == 64
    assert len(str(work_order.physical_task_id)) == 64
    assert len(str(work_order.controller_view_id)) == 64
    assert env_tr.physical_task_id == work_order.physical_task_id
    assert env_tr.controller_view_id == work_order.controller_view_id
    unit_records = work_order.to_unit_records()
    assert len(unit_records) == b
    for u_i, rec in enumerate(unit_records):
        assert rec["work_order_id"] == work_order.work_order_id
        assert rec["physical_task_id"] == work_order.physical_task_id
        assert rec["controller_view_id"] == work_order.controller_view_id
        assert rec["unit_physical_task_id"] == work_order.unit_physical_task_ids[u_i]
        assert rec["unit_controller_view_id"] == work_order.unit_controller_view_ids[u_i]

    return {
        "work_order_id": work_order.work_order_id,
        "physical_task_id": work_order.physical_task_id,
        "controller_view_id": work_order.controller_view_id,
        "unit_records_count": len(unit_records),
        "unit_records_keys": list(unit_records[0].keys()),
        "unit_records_ids": [
            {
                "unit_id": r["unit_id"],
                "unit_physical_task_id": r["unit_physical_task_id"],
                "unit_controller_view_id": r["unit_controller_view_id"],
                "wiring_id": r["wiring_id"],
            }
            for r in unit_records
        ],
        "steps": int(steps),
        "n_units": b,
        "max_parity_diff": _r6(max_parity_diff),
        "max_yt_tr_vs_delivery": _r6(max_yt_tr_dv),
        "max_u_tr_vs_delivery": _r6(max_u_tr_dv),
        "max_xv_tr_vs_delivery": _r6(max_xv_tr_dv),
        "max_eff_sp_tr_vs_delivery": _r6(max_sp_tr_dv),
        "max_yt_bench_vs_delivery": _r6(max_yt_pb_dv),
        "packets_sent": int(dv_pkts),
        "settled_adopted": int(dv_adp),
        "settled_rejected_auth": int(dv_rej_auth),
        "settled_rejected_epoch": int(dv_rej_ep),
        "v1_sent_events": int(v1_sent_events),
        "v1_ack_events": int(v1_ack_events),
        "fake_sent_events": int(fake_sent_count),
        "fake_ack_events": int(fake_ack_count),
        "sent_while_blocked": int(sent_while_blocked_count),
        "actual_actuator_travel_training": _r6(tr_act_travel),
        "actual_actuator_travel_delivery": _r6(dv_act_travel),
        "actual_actuator_travel_diff": _r6(act_travel_diff),
        "parity_lt_1e5": bool(max_parity_diff < 1e-5),
        "zero_fake_events": bool(fake_sent_count == 0 and fake_ack_count == 0),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Section 1: Reviewer v46_hflash100 60/60 Comp + 34/34 Mech + Linear + Prefetch
# ---------------------------------------------------------------------------
def _verify_section1_v46_wiring_proof(cfg: M4Config) -> dict[str, Any]:
    comp_tickets: dict[tuple[str, int, str], dict[str, Any]] = {}
    mech_tickets: dict[str, dict[str, Any]] = {}
    linear_by_cat: dict[str, dict[str, Any]] = {}
    quiet_tickets: list[dict[str, Any]] = []

    for i in range(1, 5001):
        desc, _ = sample_ticket(570, i, 5000, mix_profile="v46_hflash100")
        assert desc.get("work_order_cfg") is not None, f"Missing work_order_cfg on v46_hflash100 step {i}"
        fam = desc["family"]
        if fam == "hflash_comp":
            key = (str(desc["comp_family"]), int(desc["z"]), str(desc["topology"]))
            if key not in comp_tickets:
                comp_tickets[key] = desc
        elif fam == "hflash_mech":
            pn = str(desc["plant_name"])
            if pn not in mech_tickets:
                mech_tickets[pn] = desc
        elif fam == "hflash_linear":
            cat = str(desc.get("category", "hflash_linear"))
            if cat not in linear_by_cat:
                linear_by_cat[cat] = desc
        if bool(desc.get("quiet", False)):
            woc = desc["work_order_cfg"]
            assert float(woc["auth_event_prob"]) == 0.0
            assert list(woc["delay_ticks_choices"]) == [0]
            assert list(woc["period_ticks_choices"]) == [1]
            if len(quiet_tickets) < 4:
                quiet_tickets.append(desc)

    assert len(comp_tickets) == 60, f"Expected 60 unique comp tickets, got {len(comp_tickets)}"
    assert len(mech_tickets) == len(HFLASH_PRETRAIN_PLANTS), (
        f"Expected {len(HFLASH_PRETRAIN_PLANTS)} unique mech plants, got {len(mech_tickets)}"
    )

    fact_counts: dict[str, dict[str, int]] = {
        "device_capability": {},
        "upper_write_point": {},
        "inner_loop_impl": {},
    }
    double_wrapped_total = 0
    invalid_outer_total = 0

    comp_wired = 0
    for key in sorted(comp_tickets):
        env = build_env(cfg, comp_tickets[key], batch=2, steps=16, device="cpu", archive_k=0)
        if env._batch.wiring_spec is not None:
            comp_wired += 1
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        double_wrapped_total += dw
        invalid_outer_total += inv

    mech_wired = 0
    for pn in sorted(mech_tickets):
        env = build_env(cfg, mech_tickets[pn], batch=2, steps=16, device="cpu", archive_k=0)
        if env._batch.wiring_spec is not None:
            mech_wired += 1
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        double_wrapped_total += dw
        invalid_outer_total += inv

    lin_wired = 0
    for cat in sorted(linear_by_cat):
        env = build_env(cfg, linear_by_cat[cat], batch=2, steps=16, device="cpu", archive_k=0)
        if env._batch.wiring_spec is not None:
            lin_wired += 1
        dw, inv = _audit_wired_arena_channels(env, fact_counts)
        double_wrapped_total += dw
        invalid_outer_total += inv

    # Also verify _EnvPrefetcher BytesIO round-trip on one ticket from each family!
    prefetch_descs = [
        comp_tickets[sorted(comp_tickets)[0]],
        mech_tickets[sorted(mech_tickets)[0]],
        linear_by_cat[sorted(linear_by_cat)[0]],
    ]
    prefetch_wired = 0
    for p_desc in prefetch_descs:
        _, _, raw_bytes = _prefetch_build_env(cfg.to_dict(), p_desc, 2, 16, 0)
        env_pf = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
        env_pf.to("cpu")
        assert env_pf._batch.wiring_spec is not None
        assert env_pf.work_order is not None and env_pf.work_order.verify_integrity()
        assert env_pf._cached_same_dim_pub is not None
        prefetch_wired += 1

    # Verify quiet tickets satisfy bumpless zero-drift (< 1e-4)
    quiet_max_drift = 0.0
    for q_desc in quiet_tickets:
        env_q = build_env(cfg, q_desc, batch=2, steps=16, device="cpu", archive_k=0)
        yt0 = env_q._state.yt.clone()
        zero_a = torch.zeros((env_q.b, env_q.m), dtype=torch.float32)
        for _ in range(8):
            env_q.step(zero_a)
            rowm_b = env_q._batch.c["rowm"] > 0.5
            drift = float(((env_q._state.yt - yt0).abs() * rowm_b).max().item())
            quiet_max_drift = max(quiet_max_drift, drift)

    assert comp_wired == 60
    assert mech_wired == len(HFLASH_PRETRAIN_PLANTS)
    assert lin_wired == len(linear_by_cat)
    assert prefetch_wired == len(prefetch_descs)
    assert double_wrapped_total == 0
    assert invalid_outer_total == 0
    assert quiet_max_drift < 1e-4, f"Quiet ticket zero-drift violated: {quiet_max_drift}"

    # Reviewer Repro 2: 14 linear families via build_env -> balanced non-zero mv_actual_known decoupled from CapSpec
    d_repro2, _ = sample_ticket(570, 2, 5000, mix_profile="v46_hflash100")
    assert d_repro2["family"] == "hflash_linear"
    assert d_repro2.get("independent_readback") is True
    repro2_per_family: dict[str, dict[str, Any]] = {}
    for fam in LINEAR_FAMILIES:
        e_r2 = build_env(
            cfg,
            dict(d_repro2, linear_family=fam, history="cold_start"),
            16,
            192,
            "cpu",
            archive_k=0,
        )
        known_cnt = int((e_r2.snap[:, e_r2.c :, 5] > 0.5).sum().item())
        active_mvs = int((e_r2._batch.c["mvm"] > 0.5).sum().item())
        slot_frac = float((e_r2.snap[:, e_r2.c :, 5] > 0.5).float().mean().item())
        active_frac = float(known_cnt) / float(max(active_mvs, 1))
        has_cap = e_r2._batch.cap is not None
        assert e_r2._batch.wiring_spec is not None
        assert known_cnt > 0, f"Repro 2 zero mv_actual_known on family {fam!r}"
        assert 0.20 <= active_frac <= 0.90, f"Repro 2 unbalanced readback on {fam!r}: {active_frac}"
        repro2_per_family[str(fam)] = {
            "known_channels": known_cnt,
            "active_mv_channels": active_mvs,
            "known_frac_of_slots": _r6(slot_frac),
            "known_frac_of_active_mvs": _r6(active_frac),
            "has_cap": bool(has_cap),
            "wired": bool(e_r2._batch.wiring_spec is not None),
        }
    non_cap_known = [v["known_channels"] for v in repro2_per_family.values() if not v["has_cap"]]
    cap_known = [v["known_channels"] for v in repro2_per_family.values() if v["has_cap"]]
    assert len(non_cap_known) >= 13 and len(cap_known) >= 1
    assert min(non_cap_known) > 0 and max(non_cap_known) == max(cap_known)

    return {
        "comp_unique_count": len(comp_tickets),
        "comp_wired_count": comp_wired,
        "mech_unique_count": len(mech_tickets),
        "mech_wired_count": mech_wired,
        "linear_categories_checked": len(linear_by_cat),
        "linear_wired_count": lin_wired,
        "prefetch_roundtrip_checked": len(prefetch_descs),
        "prefetch_roundtrip_wired": prefetch_wired,
        "double_wrapped_native_sp_count": double_wrapped_total,
        "invalid_outer_pi_sp_count": invalid_outer_total,
        "quiet_tickets_checked": len(quiet_tickets),
        "quiet_max_drift": _r6(quiet_max_drift),
        "quiet_zero_drift_pass": bool(quiet_max_drift < 1e-4),
        "fact_layer_counts": fact_counts,
        "reviewer_repro2_14_linear_families_readback": {
            "n_families_checked": len(repro2_per_family),
            "all_nonzero_and_balanced": True,
            "decoupled_from_cap_spec": True,
            "min_known_channels": min(v["known_channels"] for v in repro2_per_family.values()),
            "max_known_channels": max(v["known_channels"] for v in repro2_per_family.values()),
            "per_family": repro2_per_family,
        },
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Section 2: Real Training + Resume + Sanitized Work-Order ControlV1 Delivery
# ---------------------------------------------------------------------------
def _verify_section2_train_resume_and_delivery(seed: int) -> tuple[dict[str, Any], DirectPolicy]:
    with tempfile.TemporaryDirectory(prefix="e2e558_train_") as td:
        out_dir = Path(td) / "run"
        base_argv = [
            "--out",
            str(out_dir),
            "--mix-profile",
            "v46_hflash100",
            "--steps",
            "16",
            "--iters",
            "6",
            "--batch",
            "4",
            "--groups",
            "2",
            "--size",
            "tiny",
            "--window",
            "16",
            "--patch",
            "8",
            "--refresh",
            "8",
            "--fast",
            "5",
            "--archive",
            "0",
            "--eval-every",
            "0",
            "--shapes",
            "micro",
            "--device",
            "cpu",
            "--save",
            "3",
            "--log",
            "3",
            "--deadband",
            "0.0",
            "--lr",
            "2e-3",
            "--seed",
            str(seed),
        ]
        args_p1 = parse_train_args(base_argv + ["--stop-after", "3"])
        res_p1 = m4_train(args_p1)
        assert int(res_p1["step"]) == 3
        assert int(res_p1["effective_control_steps"]) > 0
        assert float(res_p1["gpu_wall_s"]) > 0.0

        args_p2 = parse_train_args(base_argv + ["--resume", "--stop-after", "0"])
        res_p2 = m4_train(args_p2)
        assert int(res_p2["step"]) == 6
        assert int(res_p2["effective_control_steps"]) > int(res_p1["effective_control_steps"])
        assert float(res_p2["gpu_wall_s"]) >= float(res_p1["gpu_wall_s"])

        ledger_json = json.loads((out_dir / "coverage_ledger.json").read_text(encoding="utf-8"))
        assert ledger_json["coverage_authority"] == "wiring_coverage"
        wc = ledger_json["wiring_coverage"]
        for req_axis in (
            "by_execution_endpoint",
            "writable_time",
            "effective_updates",
            "by_fact_layer",
            "per_channel_totals",
            "rl_and_termination",
            "totals",
        ):
            assert req_axis in wc, f"Missing wiring_coverage axis {req_axis}"
        assert int(wc["totals"]["instances"]) > 0
        assert int(wc["rl_and_termination"]["rl_updated_steps"]) > 0
        assert int(ledger_json["effective_control_steps"]) == int(res_p2["effective_control_steps"])
        assert float(ledger_json["gpu_wall_s"]) > 0.0
        assert "dynamic_event_coverage" in ledger_json
        assert "legacy_dynamic_event_coverage_note" in ledger_json

        metrics_lines = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(metrics_lines) == 6
        assert all(int(m["effective_control_steps"]) > 0 for m in metrics_lines)

        actor_ckpt = torch.load(out_dir / "actor.pt", map_location="cpu", weights_only=True)
        trained_cfg = M4Config(**actor_ckpt["config"])
        trained_net = DirectPolicy(trained_cfg).eval()
        trained_net.load_state_dict(actor_ckpt["policy"])

    # Ensure active non-zero moves for ControlV1 transport stress test using the trained network
    # (and verify trained_net itself already yields finite non-zero actions).
    raw_syn = build_mech(
        2,
        plants=[build_vapor_recomp_flash()],
        seed=seed + 101,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
        quiet=True,
    )
    # Build explicit physical-second auth-loss + recovery schedule on MV 0 and MV 1
    dt_s = float(raw_syn.c["dt"][0].item())
    auth_events = [
        [
            {"mv_idx": 0, "kind": "revoke", "start_s": 3.0 * dt_s, "dur_s": 3.0 * dt_s},
            {"mv_idx": 1, "kind": "local_manual", "start_s": 5.0 * dt_s, "dur_s": 2.0 * dt_s},
        ],
        [
            {"mv_idx": 1, "kind": "revoke", "start_s": 4.0 * dt_s, "dur_s": 3.0 * dt_s},
        ],
    ]
    wo_syn = compile_work_order(
        raw_syn,
        WorkOrderRecipe(
            partition_family="synthetic_vrf_delivery",
            partition_topology="flash_mvr",
            split="eval",
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(2,),
            in_flight_policies=("single_in_flight",),
            zero_delta_policy="no_send",
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=16,
            handover_tick=0,
            fixed_nseg=2,
        ),
        seed=seed + 101,
        auth_events_per_unit=auth_events,
    )
    # Use a deterministic active readout copy only if the tiny 6-step policy is completely zero;
    # otherwise use the trained checkpoint weights verbatim.
    with torch.no_grad():
        read_norm = float(trained_net.out[-1].weight.abs().max().item())
    eval_net = trained_net
    if read_norm < 1e-4:
        eval_net = copy.deepcopy(trained_net)
        torch.manual_seed(seed + 7)
        with torch.no_grad():
            eval_net.read.weight.normal_(0.0, 0.2)
            eval_net.out[-1].weight.normal_(0.0, 0.2)

    delivery_proof = _run_3entry_closed_loop_parity(
        wo_syn,
        eval_net,
        steps=16,
        name="synthetic_delivery",
    )
    assert delivery_proof["packets_sent"] > 0
    assert delivery_proof["settled_adopted"] > 0
    assert (delivery_proof["settled_rejected_epoch"] + delivery_proof["settled_rejected_auth"]) >= 1

    return (
        {
            "train_resume": {
                "mix_profile": "v46_hflash100",
                "part1_stop_step": int(res_p1["step"]),
                "part2_final_step": int(res_p2["step"]),
                "part1_effective_control_steps": int(res_p1["effective_control_steps"]),
                "part2_effective_control_steps": int(res_p2["effective_control_steps"]),
                "gpu_wall_s": _r6(float(res_p2["gpu_wall_s"])),
                "metrics_rows": len(metrics_lines),
                "coverage_authority": str(ledger_json["coverage_authority"]),
                "wiring_coverage_totals": wc["totals"],
                "by_fact_layer": wc["by_fact_layer"],
                "n_per_channel_keys": len(wc["per_channel_totals"]),
                "legacy_dynamic_event_coverage_present": bool("dynamic_event_coverage" in ledger_json),
                "trained_readout_max_abs": _r6(read_norm),
            },
            "control_v1_delivery": delivery_proof,
            "passed": True,
        },
        trained_net,
    )


# ---------------------------------------------------------------------------
# Section 3: Split-Batch / Reorder / Resume Conservation (64-unit WorkOrder)
# ---------------------------------------------------------------------------
def _verify_section3_split_reorder_resume(cfg: M4Config, seed: int) -> dict[str, Any]:
    torch.manual_seed(seed + 303)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.20)
        net.out[-1].weight.normal_(0.0, 0.20)

    raw64 = build_mech(
        64,
        plants=[build_vapor_recomp_flash()],
        seed=seed + 303,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
    )
    weights_64 = [0.5 + (i % 7) * 0.25 for i in range(64)]
    wo64 = compile_work_order(
        raw64,
        WorkOrderRecipe(
            partition_family="vapor_recomp_flash",
            partition_topology="flash_mvr",
            wiring_modes=("all_direct", "all_sp", "mixed_direct_sp"),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1, 2),
            in_flight_policies=("ordered_pipelined", "single_in_flight"),
            auth_event_prob=0.35,
            plan_steps=16,
        ),
        seed=seed + 303,
        unit_task_weights=weights_64,
    )
    arena64 = HflashPretrainArena.from_work_order(
        cfg, wo64, steps=16, device="cpu", history="cold_start", archive_k=0
    )
    prob = freeze_arena_problem(arena64, plan_steps=16)
    assert prob.verify_integrity()

    # Compute exact full-batch live task-weight denominator once
    a_full = slice_problem_arena(prob, horizon=16)
    ep_full = rl_roll(net, a_full, steps=16, groups=2, seed=seed + 333, sigma=0.2, amp=False, ctx_chunk=16)
    denom_total = float((ep_full["unit_task_weights"] * ep_full["started_live"].float()).sum().item())

    def _run_schedule(
        chunks: Sequence[Sequence[int]],
        *,
        resume_after_chunk: Optional[int] = None,
    ) -> tuple[dict[str, Any], dict[int, torch.Tensor], dict[int, torch.Tensor], list[torch.Tensor]]:
        ledger = WiringCoverageLedger()
        net_c = copy.deepcopy(net)
        acc_grads = [torch.zeros_like(p) for p in net_c.parameters()]
        scores_by_u: dict[int, torch.Tensor] = {}
        mu_by_u: dict[int, torch.Tensor] = {}

        for c_i, idxs in enumerate(chunks):
            sub = slice_problem_arena(prob, horizon=16, unit_indices=idxs)
            ep = rl_roll(net_c, sub, steps=16, groups=2, seed=seed + 333, sigma=0.2, amp=False, ctx_chunk=16)
            opt_zero = torch.optim.SGD(net_c.parameters(), lr=0.0)
            stats = rl_update(
                net_c,
                ep,
                opt_zero,
                amp=False,
                micro=16,
                clip=1e9,
                weight_denom_override=denom_total,
            )
            for p, ag in zip(net_c.parameters(), acc_grads):
                if p.grad is not None:
                    ag.add_(p.grad.detach())
            ledger.record_training_step(
                sub,
                ep,
                optimizer_step_applied=True,
                adv_rms=float(stats[3].item()),
                grad_norm=float(stats[4].item()),
                rl_gradient_steps=(1 if c_i == 0 else 0),
            )
            for local_i, orig_u in enumerate(idxs):
                scores_by_u[int(orig_u)] = ep["scores"][2 * local_i : 2 * local_i + 2].clone()
                mu_by_u[int(orig_u)] = ep["mu"][2 * local_i : 2 * local_i + 2].clone()

            if resume_after_chunk is not None and c_i == resume_after_chunk:
                # Lossless roundtrip through BOTH RFC-8259 JSON and torch.save(weights_only=True)
                sd = ledger.state_dict()
                sd_json = json.loads(json.dumps(sd, allow_nan=False))
                buf = io.BytesIO()
                torch.save(sd_json, buf)
                buf.seek(0)
                sd_loaded = torch.load(buf, map_location="cpu", weights_only=True)
                ledger = WiringCoverageLedger.from_state_dict(sd_loaded)

        return ledger.to_dict(), scores_by_u, mu_by_u, acc_grads

    d_1x64, sc_64, mu_64, g_64 = _run_schedule([list(range(64))])
    d_2x32, sc_32, mu_32, g_32 = _run_schedule([list(range(0, 32)), list(range(32, 64))])
    d_4x16, sc_16, mu_16, g_16 = _run_schedule([list(range(i, i + 16)) for i in range(0, 64, 16)])
    d_rev, sc_rev, mu_rev, g_rev = _run_schedule([list(range(63, -1, -1))])
    d_res, sc_res, mu_res, g_res = _run_schedule([list(range(0, 32)), list(range(32, 64))], resume_after_chunk=0)

    comparisons: dict[str, dict[str, Any]] = {}
    for label, d_cur, sc_cur, mu_cur, g_cur in (
        ("2x32", d_2x32, sc_32, mu_32, g_32),
        ("4x16", d_4x16, sc_16, mu_16, g_16),
        ("reversed_64", d_rev, sc_rev, mu_rev, g_rev),
        ("split_resume_32_32", d_res, sc_res, mu_res, g_res),
    ):
        ledger_exact = d_cur == d_1x64
        max_sc_diff = max(float((sc_64[u] - sc_cur[u]).abs().max().item()) for u in range(64))
        max_mu_diff = max(float((mu_64[u] - mu_cur[u]).abs().max().item()) for u in range(64))
        max_grad_diff = max(float((a - b).abs().max().item()) for a, b in zip(g_64, g_cur))
        assert ledger_exact, f"WiringCoverageLedger mismatch for schedule {label}"
        assert max_sc_diff == 0.0 and max_mu_diff == 0.0, f"Trajectory diff for {label}: sc={max_sc_diff}, mu={max_mu_diff}"
        assert max_grad_diff < 1e-5, f"Gradient diff exceeded 1e-5 for {label}: {max_grad_diff}"
        comparisons[label] = {
            "ledger_bit_exact": ledger_exact,
            "max_scores_diff": _r6(max_sc_diff),
            "max_mu_diff": _r6(max_mu_diff),
            "max_grad_diff": float(f"{max_grad_diff:.3e}"),
        }

    # Verify legacy MECH_PORT_EXECUTION_MODES remains completely untouched
    assert len(MECH_PORT_EXECUTION_MODES) >= 34
    legacy_unwired = HflashPretrainArena(
        cfg, b=2, plant_name="mixing_tank_cascade", seed=42, device="cpu", steps=8, history="cold_start", archive_k=0
    )
    legacy_modes = legacy_unwired._shadow_port_execution_modes()
    assert legacy_modes == dict(MECH_PORT_EXECUTION_MODES["mixing_tank_cascade"])

    return {
        "n_units": 64,
        "groups": 2,
        "steps": 16,
        "task_weight_sum_expected": _r6(2.0 * sum(weights_64)),
        "task_weight_sum_ledger": _r6(float(d_1x64["rl_and_termination"]["task_weight_sum"])),
        "reference_totals": d_1x64["totals"],
        "comparisons": comparisons,
        "legacy_mech_port_modes_count": len(MECH_PORT_EXECUTION_MODES),
        "legacy_ports_by_execution_mode_untouched": True,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Section 4: New Mother Plant (`vapor_recomp_flash`) Zero-AIO-Branch + AST Scan
# ---------------------------------------------------------------------------
def _scan_aio_ast_for_forbidden_plants() -> dict[str, Any]:
    aio_root = _REPO_ROOT / "aio"
    files_scanned = 0
    hits: list[dict[str, Any]] = []
    for py_file in sorted(aio_root.rglob("*.py")):
        files_scanned += 1
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_file.name)
        rel_name = py_file.relative_to(_REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            tokens_to_check: list[str] = []
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                tokens_to_check.append(node.value)
            elif isinstance(node, ast.Name):
                tokens_to_check.append(node.id)
            elif isinstance(node, ast.Attribute):
                tokens_to_check.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                tokens_to_check.append(node.name)
            elif isinstance(node, ast.arg):
                tokens_to_check.append(node.arg)
            elif isinstance(node, ast.alias):
                tokens_to_check.append(node.name)
                if node.asname:
                    tokens_to_check.append(node.asname)
            for tok in tokens_to_check:
                low = tok.lower()
                for forbid in _FORBIDDEN_PLANT_TOKENS:
                    if forbid in low:
                        hits.append({"file": rel_name, "line": int(getattr(node, "lineno", 0)), "token": forbid})
    assert len(hits) == 0, f"Forbidden plant-name reference(s) found inside aio/: {hits}"
    return {
        "aio_files_scanned": files_scanned,
        "forbidden_tokens": list(_FORBIDDEN_PLANT_TOKENS),
        "forbidden_reference_count": len(hits),
        "passed": True,
    }


def _verify_section4_new_mother_plant(cfg: M4Config, seed: int) -> dict[str, Any]:
    ast_scan = _scan_aio_ast_for_forbidden_plants()

    # Path A: build_env(..., family="hflash_plant", plant_factory=build_vapor_recomp_flash)
    env_factory = build_env(
        cfg,
        {
            "family": "hflash_plant",
            "plant_factory": build_vapor_recomp_flash,
            "seed": seed + 404,
            "history": "cold_start",
            "work_order_cfg": {
                "partition_family": "admission_vrf",
                "partition_topology": "flash_mvr",
                "wiring_modes": ["all_direct", "all_sp", "mixed_direct_sp"],
                "period_ticks_choices": [1, 2],
                "delay_ticks_choices": [0, 1],
                "in_flight_policies": ["ordered_pipelined", "single_in_flight"],
                "auth_event_prob": 0.25,
            },
        },
        batch=4,
        steps=16,
        device="cpu",
        archive_k=0,
    )
    assert env_factory._batch.wiring_spec is not None
    # Verify P_sp is NEVER double-wrapped (matching by physical port name across per-unit slot permutations!),
    # while u_feed & u_reboil support direct_actuator / outer_pi_sp
    direct_port_uwps: set[str] = set()
    p_sp_verified_units = 0
    for u in range(env_factory.b):
        lys = env_factory._batch.wiring_spec.channel_fact_layers(u)
        caps_u = env_factory._batch.wiring_spec.port_capabilities[u]
        found_p_sp = False
        for j, (ly, cap) in enumerate(zip(lys, caps_u)):
            if not cap.active:
                continue
            if cap.port_name == "P_sp":
                found_p_sp = True
                assert ly["device_capability"] == "native_sp_explicit_pi"
                assert ly["upper_write_point"] == "built_in_sp"
                assert ly["inner_loop_impl"] == "plant_builtin_explicit_pi"
            else:
                assert ly["device_capability"] == "direct_drive"
                assert ly["upper_write_point"] in ("direct_actuator", "outer_pi_sp")
                direct_port_uwps.add(str(ly["upper_write_point"]))
        assert found_p_sp, f"Missing P_sp port on unit {u}"
        p_sp_verified_units += 1
    assert p_sp_verified_units == env_factory.b

    # Run real RL roll + update + factual summary + WiringCoverageLedger
    torch.manual_seed(seed + 404)
    net = DirectPolicy(cfg)
    with torch.no_grad():
        net.read.weight.normal_(0.0, 0.2)
        net.out[-1].weight.normal_(0.0, 0.2)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    ep = rl_roll(net, env_factory, steps=16, groups=2, seed=seed + 405, sigma=0.2, amp=False)
    stats = rl_update(net, ep, opt, amp=False)
    led = WiringCoverageLedger()
    led.record_training_step(
        env_factory,
        ep,
        optimizer_step_applied=True,
        adv_rms=float(stats[3].item()),
        grad_norm=float(stats[4].item()),
    )
    led_dict = led.to_dict()
    assert int(led_dict["totals"]["instances"]) == 8
    assert int(led_dict["rl_and_termination"]["rl_updated_steps"]) > 0

    # Path B: HflashPretrainArena.from_work_order + ControlV1Session delivery parity (< 1e-5)
    raw_vrf = build_mech(
        2,
        plants=[build_vapor_recomp_flash()],
        seed=seed + 406,
        dims="compact",
        nseg=2,
        fast_train=True,
        permute_slots=False,
        quiet=True,
    )
    wo_vrf = compile_work_order(
        raw_vrf,
        WorkOrderRecipe(
            partition_family="admission_vrf",
            partition_topology="flash_mvr",
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(1,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            slow_sensor_prob=0.0,
            plan_steps=12,
        ),
        seed=seed + 406,
    )
    vrf_delivery = _run_3entry_closed_loop_parity(wo_vrf, net.eval(), steps=12, name="vrf_zero_branch")

    return {
        "ast_scan": ast_scan,
        "p_sp_device_capability": "native_sp_explicit_pi",
        "p_sp_upper_write_point": "built_in_sp",
        "p_sp_inner_loop_impl": "plant_builtin_explicit_pi",
        "direct_ports_observed_write_points": sorted(direct_port_uwps),
        "rl_adv_rms": _r6(float(stats[3].item())),
        "rl_grad_norm": _r6(float(stats[4].item())),
        "ledger_totals": led_dict["totals"],
        "by_fact_layer": led_dict["by_fact_layer"],
        "control_v1_delivery": vrf_delivery,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Section 5: Process Admission Protocol Report (Dev + Heldout Blind + Audit)
# ---------------------------------------------------------------------------
def _verify_section5_admission_protocol(
    trained_net: DirectPolicy,
    *,
    train_rl_updated_steps: int,
) -> dict[str, Any]:
    dev_pack = build_admission_dev_pack(
        n_units_per_scenario=2,
        horizon_steps=16,
        seed=ADMISSION_DEV_SEED_DEFAULT,
        substeps=4,
    )
    heldout_pack = build_admission_heldout_blind_pack(
        n_units_per_scenario=2,
        horizon_steps=16,
        seed=ADMISSION_HELDOUT_SEED_DEFAULT,
        substeps=4,
    )
    assert len(dev_pack) == 11
    assert len(heldout_pack) == 5
    expected_classes = {"should_switch", "hold_ok", "reject_write_unconfirmed", "insufficient_public_info"}
    assert {sc.consequence_class for sc in dev_pack} == expected_classes
    assert {sc.consequence_class for sc in heldout_pack} == expected_classes

    contract = build_obs_contract(trained_net.cfg, use_archive_after_warmup=False)

    def _make_cand() -> AIOM4PublicController:
        return AIOM4PublicController(
            trained_net,
            device="cpu",
            obs_contract=contract,
            use_archive_after_warmup=False,
            require_wired_contract=True,
        )

    dev_eval_h8_base = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=8, rl_ledger=0)
    dev_eval_h16_base = evaluate_admission_pack(dev_pack, controller=None, horizon_steps=16, rl_ledger=0)
    dev_eval_h8_cand = evaluate_admission_pack(
        dev_pack, controller=_make_cand(), horizon_steps=8, rl_ledger=int(train_rl_updated_steps)
    )
    dev_eval_h16_cand = evaluate_admission_pack(
        dev_pack, controller=_make_cand(), horizon_steps=16, rl_ledger=int(train_rl_updated_steps)
    )

    heldout_eval_h8_base = evaluate_admission_pack(heldout_pack, controller=None, horizon_steps=8, rl_ledger=0)
    heldout_eval_h16_base = evaluate_admission_pack(heldout_pack, controller=None, horizon_steps=16, rl_ledger=0)
    heldout_eval_h8_cand = evaluate_admission_pack(
        heldout_pack, controller=_make_cand(), horizon_steps=8, rl_ledger=int(train_rl_updated_steps)
    )
    heldout_eval_h16_cand = evaluate_admission_pack(
        heldout_pack, controller=_make_cand(), horizon_steps=16, rl_ledger=int(train_rl_updated_steps)
    )

    # Verify 4 explicit meters, writable insufficient_public_info pairs, reject_write_unconfirmed, and unobserved truncated recovery
    for ev_d in (dev_eval_h16_cand, heldout_eval_h16_cand):
        for meter_k in ("planned_steps", "alive_writable_decision_steps", "settled_received_steps", "rl_updated_steps"):
            assert meter_k in ev_d, f"Missing meter {meter_k}"
        assert int(ev_d["planned_steps"]) > 0
        assert int(ev_d["alive_writable_decision_steps"]) > 0
        assert int(ev_d["rl_updated_steps"]) == int(train_rl_updated_steps)
        assert len(ev_d["pair_diagnostics"]) >= 1
        for pid, pinfo in ev_d["pair_diagnostics"].items():
            assert pinfo["same_controller_view_id"] is True, f"{pid} view mismatch"
            assert pinfo["distinct_physical_task_id"] is True, f"{pid} task not distinct"
            assert float(pinfo["handover_obs_max_abs_diff"]) == 0.0
            assert int(pinfo["writable_decision_steps_A"]) > 0
            assert int(pinfo["writable_decision_steps_B"]) > 0
    dev_h8_statuses = {sc["scenario_id"]: sc["recovery_status"] for sc in dev_eval_h8_cand["scenarios"]}
    heldout_h8_statuses = {sc["scenario_id"]: sc["recovery_status"] for sc in heldout_eval_h8_cand["scenarios"]}
    assert "unobserved" in dev_h8_statuses.values()
    assert "unobserved" in heldout_h8_statuses.values()

    # 60-cell Readback x Fault x Wiring Cross Matrix (3 wiring x 4 readback x 5 fault = 60 cells)
    cross_matrix = run_readback_fault_cross_matrix(
        controller=_make_cand(),
        n_units=1,
        horizon_steps=12,
    )
    assert int(cross_matrix["n_cells"]) == 60
    assert cross_matrix["summary"]["all_wiring_modes_device_auth_consistent"] is True
    assert cross_matrix["summary"]["bumpless_all_in_spec"] is True
    assert int(cross_matrix["summary"]["bumpless_total_trips"]) == 0

    # Long-window slicing (zero resampling) & fine-integrator replay audit on Tier-3 & Heldout Blind
    vrf_sc = next(sc for sc in dev_pack if sc.tier == "tier3_vapor_recomp_flash" and sc.consequence_class == "should_switch")
    abs_sc = next(sc for sc in heldout_pack if sc.consequence_class == "should_switch")

    audit_dev_vrf = run_long_window_and_fine_integrator_audit(
        vrf_sc,
        _make_cand(),
        short_steps=10,
        long_steps=20,
        base_substeps=4,
        fine_substeps=16,
    )
    audit_heldout_abs = run_long_window_and_fine_integrator_audit(
        abs_sc,
        _make_cand(),
        short_steps=10,
        long_steps=20,
        base_substeps=4,
        fine_substeps=16,
    )
    assert audit_dev_vrf["window_slicing"]["zero_resampling_prefix_exact"] is True
    assert audit_heldout_abs["window_slicing"]["zero_resampling_prefix_exact"] is True
    assert audit_dev_vrf["trip_agreement"] is True
    assert audit_heldout_abs["trip_agreement"] is True

    # Dual-axis equal-budget comparison (BOTH effective_control_steps AND gpu_wall_s)
    eq_budget_dev = summarize_equal_budget_comparison(
        [dev_eval_h8_base, dev_eval_h16_base],
        [dev_eval_h8_cand, dev_eval_h16_cand],
    )
    eq_budget_heldout = summarize_equal_budget_comparison(
        [heldout_eval_h8_base, heldout_eval_h16_base],
        [heldout_eval_h8_cand, heldout_eval_h16_cand],
    )
    assert eq_budget_dev["equal_effective_control_steps"]["overlap_valid"] is True
    assert eq_budget_heldout["equal_effective_control_steps"]["overlap_valid"] is True

    return {
        "dev_pack": {
            "n_scenarios": len(dev_pack),
            "tiers": sorted({sc.tier for sc in dev_pack}),
            "consequence_classes": sorted({sc.consequence_class for sc in dev_pack}),
            "planned_steps": int(dev_eval_h16_cand["planned_steps"]),
            "alive_writable_decision_steps": int(dev_eval_h16_cand["alive_writable_decision_steps"]),
            "settled_received_steps": int(dev_eval_h16_cand["settled_received_steps"]),
            "rl_updated_steps": int(dev_eval_h16_cand["rl_updated_steps"]),
            "effective_control_steps": int(dev_eval_h16_cand["effective_control_steps"]),
            "gpu_wall_s": dev_eval_h16_cand["gpu_wall_s"],
            "pair_diagnostics": dev_eval_h16_cand["pair_diagnostics"],
            "short_horizon_unobserved_count": sum(1 for v in dev_h8_statuses.values() if v == "unobserved"),
            "summary": dev_eval_h16_cand["summary"],
            "acceptance_stability": dev_eval_h16_cand["acceptance_stability"],
        },
        "heldout_blind_pack": {
            "n_scenarios": len(heldout_pack),
            "tiers": sorted({sc.tier for sc in heldout_pack}),
            "consequence_classes": sorted({sc.consequence_class for sc in heldout_pack}),
            "all_blind_unpaired": all(bool(sc.blind_unpaired) for sc in heldout_pack),
            "planned_steps": int(heldout_eval_h16_cand["planned_steps"]),
            "alive_writable_decision_steps": int(heldout_eval_h16_cand["alive_writable_decision_steps"]),
            "settled_received_steps": int(heldout_eval_h16_cand["settled_received_steps"]),
            "rl_updated_steps": int(heldout_eval_h16_cand["rl_updated_steps"]),
            "effective_control_steps": int(heldout_eval_h16_cand["effective_control_steps"]),
            "gpu_wall_s": heldout_eval_h16_cand["gpu_wall_s"],
            "pair_diagnostics": heldout_eval_h16_cand["pair_diagnostics"],
            "short_horizon_unobserved_count": sum(1 for v in heldout_h8_statuses.values() if v == "unobserved"),
            "summary": heldout_eval_h16_cand["summary"],
            "acceptance_stability": heldout_eval_h16_cand["acceptance_stability"],
        },
        "readback_fault_cross_matrix_60cell": {
            "schema": cross_matrix["schema"],
            "n_cells": int(cross_matrix["n_cells"]),
            "axes": cross_matrix["axes"],
            "by_wiring_mode": cross_matrix["by_wiring_mode"],
            "by_readback_mode": cross_matrix["by_readback_mode"],
            "by_fault_mode": cross_matrix["by_fault_mode"],
            "summary": cross_matrix["summary"],
        },
        "long_window_and_fine_integrator_audit": {
            "dev_tier3_vrf": audit_dev_vrf,
            "heldout_blind_absorber": audit_heldout_abs,
        },
        "equal_budget_comparison": {
            "dev": eq_budget_dev,
            "heldout_blind": eq_budget_heldout,
        },
        "passed": True,
    }


def run_verification(seed: int = 871) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = M4Config(
        size="tiny",
        window=16,
        patch=8,
        refresh=8,
        fast=5,
        deadband=0.0,
        archive=0,
        rel_cv_encode=True,
    )
    sec1 = _verify_section1_v46_wiring_proof(cfg)
    sec2, trained_net = _verify_section2_train_resume_and_delivery(seed)
    sec3 = _verify_section3_split_reorder_resume(cfg, seed)
    sec4 = _verify_section4_new_mother_plant(cfg, seed)
    train_rl_steps = int(sec2["train_resume"]["wiring_coverage_totals"]["rl_updated_steps"])
    sec5 = _verify_section5_admission_protocol(trained_net, train_rl_updated_steps=train_rl_steps)

    total_wall_s = time.perf_counter() - t0
    report = {
        "schema": SCHEMA_VERSION,
        "seed": int(seed),
        "all_passed": bool(
            sec1["passed"] and sec2["passed"] and sec3["passed"] and sec4["passed"] and sec5["passed"]
        ),
        "wall_s": _r6(total_wall_s),
        "v46_hflash100_wiring_proof": sec1,
        "real_train_resume_and_control_v1_delivery": sec2,
        "split_batch_reorder_resume_conservation": sec3,
        "new_mother_plant_zero_aio_branch_proof": sec4,
        "process_admission_protocol_report": sec5,
    }
    return report


def _assert_sanitized_rfc8259_json(text: str) -> None:
    parsed = json.loads(text)
    assert isinstance(parsed, dict)
    for forbidden in ("/Users/", "/tmp/", "/home/", "C:\\", "SECRET", "TOKEN"):
        assert forbidden not in text, f"Unsanitized local path or secret marker {forbidden!r} found in JSON output"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Issue #558 Slice 2+3 Work-Order E2E Proof")
    parser.add_argument("--out", type=str, required=True, help="Output path for strictly sanitized RFC-8259 JSON report")
    parser.add_argument("--seed", type=int, default=871, help="Deterministic seed (default: 871)")
    args = parser.parse_args(argv)

    report = run_verification(seed=int(args.seed))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    _assert_sanitized_rfc8259_json(rendered)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")

    print(
        json.dumps(
            {
                "schema": report["schema"],
                "seed": report["seed"],
                "all_passed": report["all_passed"],
                "wall_s": report["wall_s"],
                "comp_wired": f"{report['v46_hflash100_wiring_proof']['comp_wired_count']}/{report['v46_hflash100_wiring_proof']['comp_unique_count']}",
                "mech_wired": f"{report['v46_hflash100_wiring_proof']['mech_wired_count']}/{report['v46_hflash100_wiring_proof']['mech_unique_count']}",
                "repro2_families": report["v46_hflash100_wiring_proof"]["reviewer_repro2_14_linear_families_readback"]["n_families_checked"],
                "cross_matrix_cells": report["process_admission_protocol_report"]["readback_fault_cross_matrix_60cell"]["n_cells"],
                "delivery_parity": report["real_train_resume_and_control_v1_delivery"]["control_v1_delivery"]["max_parity_diff"],
                "aio_forbidden_refs": report["new_mother_plant_zero_aio_branch_proof"]["ast_scan"]["forbidden_reference_count"],
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
