"""End-to-end verification tests for `aio.m4.wiring_v1_bridge` & #558 single-source physical units/timestamps.

Covers all 3 verified defects reported in `M3rcyzzz/AIOGym2#558` (`#issuecomment-7936730239`)
and all 4 wiring modes (`direct_actuator`, `native_sp`, `outer_pi_sp`, `mixed_1`):
  1. Admission cross-matrix physical coordinate parity (`P_sp` `2 + 4*u bar`, exact `+0.25 bar`
     step parity between `mv_pos`, `mv_write_point_pos`, and `aio.control/v1` point table).
  2. Single-source engineering-unit propagation (`mixing_tank_cascade` `Q_coil` in `kW`, flows in
     `m3/h`, no fabricated `"%"` or false `actual_source="valve_position"` on non-position MVs;
     `READBACK_MODE_NONE` mapped strictly to `actual_source="none_unobserved"`).
  3. True physical observation-age timestamp propagation (`mv_actual_age` and `cv_age` in physical
     seconds without double `dt_s` scaling) so stale readbacks automatically yield
     `actual_status="stale", gap_defined=False` in `ControlV1Session` and match `AIOM4PublicController`
     + `HflashPretrainArena` readback gating.
  4. Unified physical-unit closed-loop tests across all 4 wiring modes (`direct`, `native_sp`,
     `outer_pi_sp`, `mixed`): +/-1 step, physical upper/lower limit clamp, auth loss/handover,
     and stale -> fresh recovery + delayed readback age propagation.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import torch

from aio.m4 import m5_trainer as m5_tr
from aio.m4.control_v1 import ControlV1Session, format_iso8601, parse_iso8601
from aio.m4.core import DirectPolicy, M4Config
from aio.m4.hflash_arena import HflashPretrainArena
from aio.m4.hflash_controller import AIOM4PublicController
from aio.m4.obs_contract import build_obs_contract, default_max_age_s
from aio.m4.wiring_v1_bridge import (
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
    extract_step_transport_receipt,
)
from hflash.admission import _build_cross_matrix_base_work_order
from hflash.core.step import observe as hflash_observe
from hflash.core.step import step as hflash_step
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    SETTLE_REJECTED_AUTH,
    AuthScheduleSpec,
    ReadbackSpec,
)
from hflash.work_order import clone_paired_work_order


def _tiny_cfg(*, archive: int = 0, deadband: float = 0.0) -> M4Config:
    return M4Config(
        size="tiny",
        window=16,
        patch=8,
        refresh=8,
        fast=5,
        deadband=deadband,
        archive=archive,
        rel_cv_encode=True,
    )


def _tiny_policy(cfg: M4Config, seed: int = 55801) -> DirectPolicy:
    g = torch.Generator().manual_seed(seed)
    net = DirectPolicy(cfg).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.12)
    return net


# ---------------------------------------------------------------------------
# 1. Reproducer 1: Admission Cross-Matrix `P_sp` Coordinate & +0.25 bar Step
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wiring_mode", ["native_sp", "mixed_1", "mixed_2"])
def test_reproducer1_admission_p_sp_physical_bar_parity(wiring_mode: str) -> None:
    """Exact regression test for Reproducer 1 (`#issuecomment-7936730239`)."""
    wo, _, _ = _build_cross_matrix_base_work_order(
        wiring_mode, n_units=1, horizon_steps=12, seed=558, substeps=4
    )
    b = wo.batch
    spec = b.public_spec(episode=0, units="physical")
    j_p = spec.mv_names.index("P_sp")

    st = wo.initial_state.clone()
    obs0 = hflash_observe(b, st, 0, units="physical")
    pt = build_v1_point_table_from_wiring(f"repro1_{wiring_mode}", b, obs0, episode=0, units="physical")

    assert pt["mv"]["P_sp"]["unit"] == "bar"
    assert pt["mv"]["P_sp"]["range"] == pytest.approx(
        [float(obs0["mv_lo"][0, j_p].item()), float(obs0["mv_hi"][0, j_p].item())], abs=1e-5
    )
    assert pt["mv"]["P_sp"]["range"] == pytest.approx([2.2, 5.8], abs=1e-4)
    assert pt["mv"]["P_sp"]["max_step"] == pytest.approx(0.25, abs=1e-5)

    p0_mv = float(obs0["mv_pos"][0, j_p].item())
    p0_wp = float(obs0["mv_write_point_pos"][0, j_p].item())
    assert p0_wp == pytest.approx(p0_mv, abs=1e-5)

    act_up = torch.zeros((1, b.nmv), dtype=b.dtype)
    act_up[0, j_p] = 1.0
    st1, _ = hflash_step(b, st, act_up, 0, calm=True)
    obs1 = hflash_observe(b, st1, 1, units="physical")
    p1_mv = float(obs1["mv_pos"][0, j_p].item())
    p1_wp = float(obs1["mv_write_point_pos"][0, j_p].item())
    assert p1_wp == pytest.approx(p1_mv, abs=1e-5)
    assert (p1_mv - p0_mv) == pytest.approx(0.25, abs=1e-5)
    assert (p1_wp - p0_wp) == pytest.approx(0.25, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. Reproducer 2: Ticket 92 `Q_coil` Unit (`kW`) & Stale `F_cold_sp.actual`
# ---------------------------------------------------------------------------
def test_reproducer2_ticket92_q_coil_unit_and_stale_readback_timestamp(monkeypatch: Any) -> None:
    """Exact regression test for Reproducer 2 (`#issuecomment-7936730239`)."""
    monkeypatch.setattr(m5_tr, "_mix_hash", m5_tr._mix_hash_legacy_8b)
    c = m5_tr.M5TrainConfig()
    x = m5_tr.sample_v50_ticket(92, c)
    b, s, _ = m5_tr.build_hflash_batch_for_ticket(x, steps=c.steps)
    spec = b.public_spec(episode=0, units="physical", unpaired=False)
    j_fc = spec.mv_names.index("F_cold_sp")

    pt: dict[str, Any] = {}
    o: dict[str, torch.Tensor] = {}
    for k in range(10):
        o = m5_tr.hflash_observe(b, s, k, units="physical")
        if k == 0:
            pt = build_v1_point_table_from_wiring("demo", b, o, episode=0, units="physical")
        if k == 9:
            break
        a = torch.zeros_like(o["mv_pos"])
        if k == 0:
            a[0, j_fc] = o["mv_issue_eligible"][0, j_fc]
        s, _ = m5_tr.hflash_step(b, s, a, k)

    # Defect #2: Q_coil is declared in kW (~175-1525 kW), NEVER "%" and NEVER "valve_position"!
    assert pt["mv"]["Q_coil"]["unit"] == "kW"
    assert pt["mv"]["Q_coil"]["actual_source"] != "valve_position"
    assert 100.0 <= pt["mv"]["Q_coil"]["range"][0] < pt["mv"]["Q_coil"]["range"][1] <= 2000.0
    assert pt["mv"]["F_cold_sp"]["unit"] == "m3/h"
    assert pt["mv"]["F_hot_sp"]["unit"] == "m3/h"
    assert pt["mv"]["F_out_sp"]["unit"] == "m3/h"

    # READBACK_MODE_NONE channels MUST be marked none_unobserved with no fabricated actual tag
    rb_spec = b.wiring_spec.readback_spec
    assert rb_spec is not None
    for j, mname in enumerate(spec.mv_names):
        if float(o["mv_mask"][0, j].item()) <= 0.5:
            continue
        canon_j = int(spec.mv_perm[j]) if spec.mv_perm is not None else j
        if int(rb_spec.mode[0, canon_j].item()) == 1:  # READBACK_MODE_NONE
            assert pt["mv"][mname]["actual_source"] == "none_unobserved"
            assert "actual" not in pt["mv"][mname]

    # Defect #3: F_cold_sp.actual has true observation age ~100.034s > max_age_s (30s)
    age_fc = float(o["mv_actual_age"][0, j_fc].item())
    assert age_fc > pt["max_age_s"]
    assert age_fc == pytest.approx(100.0336, abs=0.05)

    dt_s = float(o["dt"][0].item())
    t_now = datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(seconds=9 * dt_s)
    ts = format_iso8601(t_now)
    evs = build_v1_events_from_wiring(b, o, s, episode=0, ts=ts, dt_s=dt_s, units="physical")
    ev_fc = next(ev for ev in evs if ev["signal"] == "F_cold_sp.actual")
    dt_samp = (parse_iso8601(ev_fc["available_at"]) - parse_iso8601(ev_fc["sampled_at"])).total_seconds()
    assert ev_fc["available_at"] == ts
    assert dt_samp == pytest.approx(age_fc, abs=1e-4)

    # ControlV1Session MUST classify F_cold_sp.actual as stale (gap_defined=False) automatically!
    sess = ControlV1Session(pt, policy=lambda *args: [0.0] * len(pt["mv"]))
    sess.ingest(evs)
    fb_fc = sess.suggest(ts)["port_feedback"]["F_cold_sp"]
    assert fb_fc["actual_status"] == "stale"
    assert fb_fc["gap_defined"] is False


# ---------------------------------------------------------------------------
# 3. `cv_age` Physical-Second vs Normalized-Tick Propagation Parity
# ---------------------------------------------------------------------------
def test_cv_age_and_mv_actual_age_no_double_dt_scaling() -> None:
    """Verify `units='physical'` ages are NOT double-multiplied by `dt_s` and match `units='normalized'`."""
    wo, _, _ = _build_cross_matrix_base_work_order(
        "native_sp", n_units=1, horizon_steps=8, seed=558, substeps=4
    )
    b = wo.batch
    st = wo.initial_state.clone()
    obs_p = dict(hflash_observe(b, st, 0, units="physical"))
    obs_n = dict(hflash_observe(b, st, 0, units="normalized"))
    dt_s = float(obs_p["dt"][0].item())
    assert dt_s > 1.5  # non-trivial dt so double multiplication is unmistakable

    # Inject known 2-tick CV age and 3-tick MV actual age in both physical (seconds) & normalized (ticks)
    obs_p["cv_age"] = torch.full_like(obs_p["cv_age"], 2.0 * dt_s)
    obs_n["cv_age"] = torch.full_like(obs_n["cv_age"], 2.0)
    obs_p["mv_actual_age"] = torch.full_like(obs_p["mv_actual_age"], 3.0 * dt_s)
    obs_n["mv_actual_age"] = torch.full_like(obs_n["mv_actual_age"], 3.0)

    t_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ts = format_iso8601(t_now)
    evs_p = build_v1_events_from_wiring(b, obs_p, st, 0, ts, dt_s=dt_s, units="physical")
    evs_n = build_v1_events_from_wiring(b, obs_n, st, 0, ts, dt_s=dt_s, units="normalized")

    expected_cv_samp = format_iso8601(t_now - timedelta(seconds=2.0 * dt_s))
    expected_mv_samp = format_iso8601(t_now - timedelta(seconds=3.0 * dt_s))

    pv_ev_p = next(x for x in evs_p if x["signal"].endswith(".pv"))
    pv_ev_n = next(x for x in evs_n if x["signal"].endswith(".pv"))
    assert pv_ev_p["sampled_at"] == expected_cv_samp
    assert pv_ev_n["sampled_at"] == expected_cv_samp

    act_ev_p = next(x for x in evs_p if x["signal"].endswith(".actual"))
    act_ev_n = next(x for x in evs_n if x["signal"].endswith(".actual"))
    assert act_ev_p["sampled_at"] == expected_mv_samp
    assert act_ev_n["sampled_at"] == expected_mv_samp


# ---------------------------------------------------------------------------
# 4. All 4 Wiring Modes (`direct`, `native_sp`, `outer_pi_sp`, `mixed`)
#    +/-1 Step, Limit Clamp, Auth Loss/Handover, Stale->Fresh & Delayed Recovery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode_label,cross_mode,expected_v1_kind",
    [
        ("direct", "direct_actuator", "direct"),
        ("native_sp", "native_sp", "pid_sp"),
        ("outer_pi_sp", "outer_pi_sp", "pid_sp"),
        ("mixed", "mixed_1", "pid_sp"),
    ],
)
def test_four_wiring_modes_step_clamp_auth_handover_and_stale_recovery(
    mode_label: str,
    cross_mode: str,
    expected_v1_kind: str,
) -> None:
    """Unified physical-unit behavioral test across direct / native_sp / outer_pi_sp / mixed."""
    wo_base, _, _ = _build_cross_matrix_base_work_order(
        cross_mode, n_units=1, horizon_steps=20, seed=558, substeps=4
    )
    b0 = wo_base.batch
    spec = b0.public_spec(episode=0, units="physical")
    target_mv = "P_sp" if "P_sp" in spec.mv_names else spec.mv_names[0]
    j_t = spec.mv_names.index(target_mv)
    dt_s = float(b0.c["dt"][0].item())
    max_age_s = default_max_age_s(dt_s)

    # ---- (a) +/-1 step response & physical coordinate alignment ----
    st = wo_base.initial_state.clone()
    obs0 = hflash_observe(b0, st, 0, units="physical")
    pt = build_v1_point_table_from_wiring(f"mode_{mode_label}", b0, obs0, episode=0, units="physical")
    assert pt["mv"][target_mv]["kind"] == expected_v1_kind
    assert pt["mv"][target_mv]["unit"] not in ("", "eu")
    if target_mv == "P_sp":
        assert pt["mv"][target_mv]["unit"] == "bar"
    elif cross_mode == "outer_pi_sp":
        # Inner-PV physical unit on outer_pi_sp
        desc_t = next(
            d
            for d in b0.wiring_spec.public_write_point_descriptors(b0, episode=0, units="physical", k=0)
            if d.mv_name == target_mv
        )
        assert desc_t.inner_pv_idx is not None
        assert pt["mv"][target_mv]["unit"] == spec.cv_units[desc_t.inner_pv_idx]
    else:
        assert pt["mv"][target_mv]["unit"] == spec.mv_units[j_t]

    wp_lo = float(pt["mv"][target_mv]["limits"]["low"])
    wp_hi = float(pt["mv"][target_mv]["limits"]["high"])
    wp_slew = float(pt["mv"][target_mv]["max_step"])
    assert wp_hi > wp_lo and wp_slew > 0.0

    pos0 = float(obs0["mv_write_point_pos"][0, j_t].item())
    a_up = torch.zeros((1, b0.nmv), dtype=b0.dtype)
    a_up[0, j_t] = 1.0
    st1, _ = hflash_step(b0, st, a_up, 0, calm=True)
    obs1 = hflash_observe(b0, st1, 1, units="physical")
    pos1 = float(obs1["mv_write_point_pos"][0, j_t].item())
    expected_pos1 = min(wp_hi, pos0 + wp_slew)
    assert pos1 == pytest.approx(expected_pos1, rel=1e-4, abs=1e-4)

    a_dn = torch.zeros((1, b0.nmv), dtype=b0.dtype)
    a_dn[0, j_t] = -1.0
    st2, _ = hflash_step(b0, st1, a_dn, 1, calm=True)
    obs2 = hflash_observe(b0, st2, 2, units="physical")
    pos2 = float(obs2["mv_write_point_pos"][0, j_t].item())
    expected_pos2 = max(wp_lo, pos1 - wp_slew)
    assert pos2 == pytest.approx(expected_pos2, rel=1e-4, abs=1e-4)

    # ---- (b) Physical upper & lower limit clamp (both simulator & ControlV1Session) ----
    n_clamp_steps = int((wp_hi - wp_lo) / max(wp_slew, 1e-6)) + 5
    st_hi = wo_base.initial_state.clone()
    for k in range(n_clamp_steps):
        st_hi, _ = hflash_step(b0, st_hi, a_up, k, calm=True)
    obs_hi = hflash_observe(b0, st_hi, n_clamp_steps, units="physical")
    if cross_mode == "outer_pi_sp":
        # outer_pi_sp clamps mv_write_point_pos strictly to [sp_lo, sp_hi] == [wp_lo, wp_hi]
        assert float(obs_hi["mv_write_point_pos"][0, j_t].item()) == pytest.approx(wp_hi, rel=1e-4, abs=1e-4)
    else:
        # direct / native_sp / mixed clamps physical actuator mv_pos strictly to [mv_lo, mv_hi] == [wp_lo, wp_hi]
        assert float(obs_hi["mv_pos"][0, j_t].item()) == pytest.approx(wp_hi, rel=1e-4, abs=1e-4)

    st_lo = st_hi.clone()
    for k in range(n_clamp_steps):
        st_lo, _ = hflash_step(b0, st_lo, a_dn, n_clamp_steps + k, calm=True)
    obs_lo = hflash_observe(b0, st_lo, 2 * n_clamp_steps, units="physical")
    if cross_mode == "outer_pi_sp":
        assert float(obs_lo["mv_write_point_pos"][0, j_t].item()) == pytest.approx(wp_lo, rel=1e-4, abs=1e-4)
    else:
        assert float(obs_lo["mv_pos"][0, j_t].item()) == pytest.approx(wp_lo, rel=1e-4, abs=1e-4)

    # ControlV1Session strictly clamps proposed moves at [wp_lo, wp_hi] in physical units
    t_clamp = datetime(2026, 6, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts_c = format_iso8601(t_clamp)
    mv_order = list(pt["mv"].keys())
    idx_v1 = mv_order.index(target_mv)
    for push_dir, bound_val in ((1.0, wp_hi), (-1.0, wp_lo)):
        act_vec = [0.0] * len(mv_order)
        act_vec[idx_v1] = push_dir
        sess_c = ControlV1Session(pt, policy=lambda *args, v=act_vec: list(v), decision_mode="advisory")
        obs_edge = dict(obs0)
        wp_edge = obs0["mv_write_point_pos"].clone()
        wp_edge[0, j_t] = bound_val
        obs_edge["mv_write_point_pos"] = wp_edge
        evs_c = build_v1_events_from_wiring(b0, obs_edge, st, 0, ts_c, dt_s=dt_s, units="physical")
        sess_c.ingest(evs_c)
        mv_c = sess_c.suggest(ts_c)["moves"][target_mv]
        assert mv_c["proposed"] == pytest.approx(bound_val, rel=1e-4, abs=1e-4)

    # ---- (c) Auth loss (revoke + local_manual) -> blocked -> re-grant handover ----
    active = torch.zeros((1, 2, b0.nmv), dtype=torch.bool, device=b0.device)
    active[0, 0, j_t] = True
    active[0, 1, j_t] = True
    auth_sched = AuthScheduleSpec(
        active=active,
        kind=torch.tensor([[AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL]], dtype=torch.long, device=b0.device),
        k0=torch.tensor([[2, 6]], dtype=torch.long, device=b0.device),
        dur=torch.tensor([[2, 2]], dtype=torch.long, device=b0.device),
    )
    wo_auth = clone_paired_work_order(wo_base, auth_schedule=auth_sched, calm_reset=True)
    b_auth = wo_auth.batch
    st_a = wo_auth.initial_state.clone()
    cfg = _tiny_cfg()
    contract = build_obs_contract(cfg, use_archive_after_warmup=False)
    obs_a0 = hflash_observe(b_auth, st_a, 0, units="physical")
    pt_a = build_v1_point_table_from_wiring(f"auth_{mode_label}", b_auth, obs_a0, episode=0, units="physical")
    sess_a = ControlV1Session(
        pt_a,
        policy=_tiny_policy(cfg),
        decision_mode="advisory",
        obs_contract=contract,
        use_archive=False,
    )
    t_base = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    prev_rcpt = None
    seen_blocked_ticks: list[int] = []
    seen_regranted = False
    for k in range(10):
        obs_k = hflash_observe(b_auth, st_a, k, units="physical")
        ts_k = format_iso8601(t_base + timedelta(seconds=k * dt_s))
        evs_k = build_v1_events_from_wiring(
            b_auth, obs_k, st_a, 0, ts_k, dt_s=dt_s, prev_step_transport=prev_rcpt, units="physical"
        )
        sess_a.ingest(evs_k)
        out_k = sess_a.suggest(ts_k)
        mv_out = out_k["moves"][target_mv]
        if k in (2, 3, 6, 7):
            assert float(obs_k["mv_write_auth"][0, j_t].item()) == 0.0
            assert mv_out["status"] == "unavailable"
            assert mv_out["base"] == pytest.approx(float(obs_k["mv_write_point_pos"][0, j_t].item()), abs=1e-4)
            seen_blocked_ticks.append(k)
        else:
            assert float(obs_k["mv_write_auth"][0, j_t].item()) == 1.0
            assert mv_out["status"] in ("suggest", "hold")
            assert mv_out["unit"] == pt_a["mv"][target_mv]["unit"]
            if k >= 8:
                seen_regranted = True
        # Step plant: on first tick of each auth loss (k=2,6) push unauthorized +0.5 -> rejected by auth & adopted_cmd held;
        # on second tick (k=3,7) respect mv_issue_eligible (0.0) -> no packet sent & adopted_cmd held!
        adopted_before = float(obs_k["mv_write_point_pos"][0, j_t].item())
        a_push = torch.zeros((1, b_auth.nmv), dtype=b_auth.dtype)
        a_push[0, j_t] = 0.0 if k in (3, 7) else 0.5
        st_a, _ = hflash_step(b_auth, st_a, a_push, k, calm=True)
        prev_rcpt = extract_step_transport_receipt(b_auth, st_a, episode=0)
        if k in (2, 6):
            assert prev_rcpt[target_mv].settled_status == SETTLE_REJECTED_AUTH
            assert prev_rcpt[target_mv].adopted_cmd == pytest.approx(adopted_before, abs=1e-4)
        elif k in (3, 7):
            assert prev_rcpt[target_mv].packet_sent is False
            assert prev_rcpt[target_mv].adopted_cmd == pytest.approx(adopted_before, abs=1e-4)
    assert seen_blocked_ticks == [2, 3, 6, 7]
    assert seen_regranted is True

    # ---- (d) Stale -> fresh recovery + delayed readback age propagation (and 3-entry read_ok parity) ----
    # Pick stale_period_ticks so age strictly exceeds max_age_s before refreshing back to age=0!
    ticks_to_stale = int(max_age_s / max(dt_s, 1e-6)) + 2
    stale_period = ticks_to_stale + 1
    modes_row = ["normal"] * b0.nmv
    modes_row[j_t] = "stale"
    # Pick a second active MV (if available) to verify delayed readback simultaneously
    other_active = [j for j in range(b0.nmv) if j != j_t and float(b0.c["mvm"][0, j].item()) > 0.5]
    j_del = other_active[0] if other_active else None
    if j_del is not None:
        modes_row[j_del] = "delayed"
    rb_spec = ReadbackSpec.from_modes(
        [modes_row],
        delay_ticks=2,
        stale_period_ticks=stale_period,
        device=b0.device,
    )
    wo_rb = clone_paired_work_order(wo_base, readback_spec=rb_spec, calm_reset=True)
    b_rb = wo_rb.batch
    st_r = wo_rb.initial_state.clone()
    obs_r0 = hflash_observe(b_rb, st_r, 0, units="physical")
    pt_r = build_v1_point_table_from_wiring(f"rb_{mode_label}", b_rb, obs_r0, episode=0, units="physical")
    net_r = _tiny_policy(cfg, seed=55890)
    sess_r = ControlV1Session(
        pt_r,
        policy=net_r,
        decision_mode="advisory",
        obs_contract=contract,
        use_archive=False,
    )
    ctl_r = AIOM4PublicController(
        net_r,
        device="cpu",
        obs_contract=contract,
        use_archive_after_warmup=False,
        require_wired_contract=True,
    )
    ctl_r.reset(b_rb.public_spec(episode=0, units="physical", unpaired=False))
    arena_r = HflashPretrainArena.from_work_order(
        cfg, wo_rb, steps=stale_period + 3, device="cpu", history="cold_start", archive_k=0
    )

    same_dim_t = float(obs_r0["mv_ach_same_dim"][0, j_t].item()) > 0.5
    saw_fresh_before_stale = False
    saw_stale = False
    saw_recovered_fresh = False
    saw_delayed_age = False
    prev_rcpt_r = None

    for k in range(stale_period + 2):
        obs_rp = hflash_observe(b_rb, st_r, k, units="physical")
        ts_k = format_iso8601(t_base + timedelta(seconds=k * dt_s))
        evs_k = build_v1_events_from_wiring(
            b_rb, obs_rp, st_r, 0, ts_k, dt_s=dt_s, prev_step_transport=prev_rcpt_r, units="physical"
        )
        sess_r.ingest(evs_k)
        out_k = sess_r.suggest(ts_k)
        fb_t = out_k["port_feedback"][target_mv]
        rb_age_s = float(obs_rp["mv_actual_age"][0, j_t].item())

        # Check AIOM4PublicController & HflashPretrainArena encode identical read_ok gating!
        c_dim = arena_r.c
        ctl_row, _, _, _, _ = ctl_r._encode_obs_step(obs_rp, is_cold_start=torch.tensor([k == 0]))
        ctl_read_ok = float(ctl_row[0, c_dim + j_t, 5].item())
        a_ctl = ctl_r.act(obs_rp)
        arena_read_ok = float(arena_r.snap[0, c_dim + j_t, 5].item())

        if same_dim_t:
            if rb_age_s <= max_age_s + 1e-9:
                assert fb_t["actual_status"] == "ok", f"k={k}, age={rb_age_s}, max={max_age_s}"
                assert fb_t["gap_defined"] is True
                assert ctl_read_ok == pytest.approx(1.0)
                assert arena_read_ok == pytest.approx(1.0)
                if not saw_stale:
                    saw_fresh_before_stale = True
                else:
                    saw_recovered_fresh = True
            else:
                assert fb_t["actual_status"] == "stale", f"k={k}, age={rb_age_s}, max={max_age_s}"
                assert fb_t["gap_defined"] is False
                assert ctl_read_ok == pytest.approx(0.0)
                assert arena_read_ok == pytest.approx(0.0)
                saw_stale = True
        else:
            # Cross-dimensional outer_pi_sp channel: sp_readback carries real age timestamp without fabricating actual gap
            assert fb_t["gap_defined"] is False
            sp_ev = next((x for x in evs_k if x["signal"] == f"{target_mv}.sp_readback"), None)
            assert sp_ev is not None
            ev_age = (parse_iso8601(sp_ev["available_at"]) - parse_iso8601(sp_ev["sampled_at"])).total_seconds()
            assert ev_age == pytest.approx(rb_age_s, abs=1e-4)
            if rb_age_s <= max_age_s + 1e-9:
                assert fb_t["sp_readback_status"] == "ok"
                if not saw_stale:
                    saw_fresh_before_stale = True
                else:
                    saw_recovered_fresh = True
            else:
                assert fb_t["sp_readback_status"] == "stale"
                saw_stale = True

        # Verify delayed readback carries exact non-zero age timestamp once k >= 2
        if j_del is not None and k >= 2:
            m_del = spec.mv_names[j_del]
            del_age_s = float(obs_rp["mv_actual_age"][0, j_del].item())
            assert del_age_s == pytest.approx(2.0 * dt_s, abs=1e-4)
            del_ev = next(
                (x for x in evs_k if x["signal"] in (f"{m_del}.actual", f"{m_del}.sp_readback")),
                None,
            )
            if del_ev is not None:
                del_ev_age = (
                    parse_iso8601(del_ev["available_at"]) - parse_iso8601(del_ev["sampled_at"])
                ).total_seconds()
                assert del_ev_age == pytest.approx(del_age_s, abs=1e-4)
                saw_delayed_age = True

        # Step simulator and arena together with identical action
        act_step = a_ctl.detach().to(dtype=b_rb.dtype)
        st_r, _ = hflash_step(b_rb, st_r, act_step, k, calm=True)
        prev_rcpt_r = extract_step_transport_receipt(b_rb, st_r, episode=0)
        if k < stale_period + 1:
            arena_r.step(act_step.to(torch.float32))

    assert saw_fresh_before_stale is True
    assert saw_stale is True
    assert saw_recovered_fresh is True
    if j_del is not None:
        assert saw_delayed_age is True
