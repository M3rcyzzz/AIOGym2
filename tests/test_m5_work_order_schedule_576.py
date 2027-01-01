"""Comprehensive Verification Suite for Issue #576 P0 Schedule, Denominators & Wired DEV-720.

Covers all 5 #576 P0 engineering deliverables:
  1. Handover-anchored `five_regime` fault scheduling in `build_hflash_batch_for_ticket`:
     `future == 0`, high overlap & `>=64` post-fault recovery, while preserving fault-free &
     prehistory-only controls across all 14 linear families and explicit `wo_meta` schedule facts.
  2. `dev-wired-normal-12x5` compiled `HflashWorkOrder` wiring across all 4 roles
     (`direct`, `built_in_sp`, `outer_pi_sp`, physically feasible `mixed`), zero seed overlap
     with train/eval/frozen packs, factual `wiring_summary` & `fault_recovery_summary`
     (response-time-scaled `min(horizon // 3, max(64, ceil(3 * median_tau / dt)))`), and
     100% seed/physics preservation of the existing 6 DEV suites at `steps=720`.
  3. Explicit event separation in `RolloutBuffer` (`event_trip`, `event_fail`, `auth_revoked`,
     `started_live`) + signature-filtered forwarding of `event_trip`, `event_fail`, `auth_revoked`,
     `return_segment_steps`, and `trip_mode` in `ppo_update_m5`.
  4. Explicit prior-known vs aux-supervisable vs comparable-edge denominator logging
     (`prior_known_rate`, `aux_supervisable_rate`, `aux_comparable_edges`, `aux_prior_conflict_rate`
     returning `NaN` / JSON `null` when `comparable_edges == 0`, NEVER claiming `0.0` conflict).
  5. `--return-segment-steps`, `--trip-mode`, `--full-eval-every`, and `--final-full-eval` CLI
     parsing + end-to-end tiny smoke run producing `eval_full_720_step{N}.json` and deploy-only
     `best_full720.pt`.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

from aio.m4.arena import M4_DEV_SEED_BASE, M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.core_v5 import M5Config, M5Policy, M5TrainWrapper
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SEED_BASE,
    DEV_DIAG_SUITES,
    _compute_unit_recovery_window_ticks,
    build_dev_diag_batch,
    dumps_strict_json,
    evaluate_suite_720,
    format_summary_table,
    run_dev_720_diagnostic,
    verify_dev_diag_disjointness,
)
from aio.m4.eval_envs import DEV_CASES, EVAL_CASES, classify_seed_band
from aio.m4.m5_controller import AIOM5PublicController, build_prior_v2_from_public_obs
from aio.m4.m5_trainer import (
    M5_LINEAR_FAMILIES,
    M5Ticket,
    M5TrainConfig,
    _build_training_prior,
    _clean_metric_json,
    build_hflash_batch_for_ticket,
    compute_prior_aux_diagnostics,
    extract_static_sysid_targets,
    ppo_update_m5,
    rollout_m5_batch,
    sample_v50_ticket,
    train_m5,
)
from aio.m4.obs_v2 import OBS_CONTRACT_V2_VERSION
from aio.m4.rl_v5 import compute_separated_rloo_gae_advantages
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.runner import PublicRunner
from hflash.bench.suites import SUITES as HFLASH_BENCH_SUITES
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step as hflash_step
from hflash.core.types import FaultSpec, view_fields
from hflash.plants import prior as PR
from hflash.wiring import (
    AUTH_EV_REVOKE,
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_OUTER_PI_SP,
    AuthScheduleSpec,
    ChannelWiringSpec,
    compile_wiring_recipe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _strict_json_loads(raw: str) -> Any:
    def _forbid(tok: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON token encountered: {tok!r}")

    return json.loads(raw, parse_constant=_forbid)


# ==============================================================================
# 1. Handover-Anchored Five-Regime Fault Scheduling & Work-Order Metadata
# ==============================================================================
def test_handover_anchored_five_regime_multi_fault_schedule_and_wo_meta() -> None:
    # A. Every single one of the 14 canonical linear families builds cleanly with `five_regime`
    for idx, fam in enumerate(M5_LINEAR_FAMILIES):
        tk = M5Ticket(
            step_idx=idx,
            domain="hflash_linear",
            domain_draw_idx=idx,
            family=fam,
            shape="12x5",
            dims=(12, 5, 2, 2),
            comp_z=None,
            comp_topology=None,
            prior_mode="full",
            prehistory_steps=64,
            prehistory_mode="pi",
            quiet=False,
            use_work_order=True,
            batch_size=4,
            env_seed=10_050_000 + idx,
            wo_seed=20_050_000 + idx,
            action_seed=30_050_000 + idx,
        )
        batch, _st, wm = build_hflash_batch_for_ticket(tk, steps=256, device="cpu")
        assert wm["wired"] is True
        assert wm["handover_tick"] == 64
        assert wm["control_horizon"] == 256
        assert wm["event_phase_mode"] == "five_regime"
        assert "fault_units_active" in wm and "fault_units_post64" in wm
        assert "wiring_role_counts" in wm and sum(wm["wiring_role_counts"].values()) == batch.n * batch.nmv
        assert batch.meta.get("event_schedule", {}).get("phase_mode") == "five_regime"

    # B. Stratified multi_fault_stress audit across real v50 tickets (cold & warm prehistory):
    #    future == 0, high overlap & post64 recovery, while retaining fault-free & prehistory-only controls!
    cfg = M5TrainConfig(seed=5001, steps=256, max_prehistory=128, batch=64, max_batch_24=32, max_batch_48=16)
    tot_u = overlap = post64 = future = pre_only = no_flt = straddle = mid_ep = 0
    checked_tickets = 0
    for step_idx in range(600):
        tk = sample_v50_ticket(step_idx, cfg)
        if tk.domain != "hflash_linear" or tk.family != "multi_fault_stress":
            continue
        # Use unwired for speed on bulk scan (verify wired parity on first 2 tickets!)
        tk_run = tk if checked_tickets < 2 else M5Ticket(**{**tk.__dict__, "use_work_order": False})
        b, _st, wm = build_hflash_batch_for_ticket(tk_run, steps=256, device="cpu")
        checked_tickets += 1
        assert wm["event_phase_mode"] == "five_regime"
        assert wm["handover_tick"] == tk.prehistory_steps
        assert wm["control_horizon"] == 256
        assert wm["fault_units_future"] == 0, f"Ticket {step_idx} had future faults: {wm}"

        w, h = tk.prehistory_steps, 256
        tot_u += b.n
        act = b.faults.active
        k0 = b.faults.k0
        end = k0 + b.faults.dur
        has_any = act.any(dim=1)
        ov_slot = act & (k0 < w + h) & (end > w)
        ov_u = ov_slot.any(dim=1)
        fut_u = has_any & ((~act) | (k0 >= w + h)).all(dim=1)
        pre_u = has_any & ((~act) | (end <= w)).all(dim=1)
        max_end = torch.where(ov_slot, end, torch.full_like(end, -1)).amax(dim=1)
        p64_u = ov_u & (max_end <= w + h - 64)

        assert wm["fault_units_active"] == int(ov_u.sum())
        assert wm["fault_units_post64"] == int(p64_u.sum())
        assert wm["fault_units_pre_only"] == int(pre_u.sum())
        assert wm["fault_units_none"] == int((~has_any).sum())

        overlap += int(ov_u.sum())
        post64 += int(p64_u.sum())
        future += int(fut_u.sum())
        pre_only += int(pre_u.sum())
        no_flt += int((~has_any).sum())
        straddle += int((ov_slot & (k0 < w)).any(dim=1).sum())
        mid_ep += int((ov_slot & (k0 >= w)).any(dim=1).sum())

    assert checked_tickets >= 15 and tot_u >= 500
    assert future == 0, f"Expected ZERO future-invisible fault units under five_regime, got {future}/{tot_u}"
    assert overlap / float(tot_u) >= 0.78, f"Expected >=78% overlapping fault units, got {overlap}/{tot_u}"
    assert post64 / float(tot_u) >= 0.35, f"Expected >=35% post-64 recovery units, got {post64}/{tot_u}"
    assert no_flt >= 20, f"Expected fault-free control units retained, got {no_flt}/{tot_u}"
    assert pre_only >= 15, f"Expected prehistory-only control units retained, got {pre_only}/{tot_u}"
    assert straddle >= 50 and mid_ep >= 200


# ==============================================================================
# 2. dev-wired-normal-12x5, Factual Wiring/Fault Summaries & Existing 6 Suites
# ==============================================================================
def test_dev_wired_normal_12x5_all_4_roles_zero_overlap_and_existing_6_suites_unchanged() -> None:
    # A. Official 7-suite registry & strict zero-leakage disjointness
    assert len(DEFAULT_SUITE_ORDER) == 7
    assert "dev-wired-normal-12x5" in DEFAULT_SUITE_ORDER
    assert "dev-wired-normal-12x5" in DEV_DIAG_SUITES
    assert DEV_DIAG_SUITES["dev-wired-normal-12x5"].n_units == 16
    assert DEV_DIAG_SUITES["dev-wired-normal-12x5"].wired is True

    audit = verify_dev_diag_disjointness()
    assert audit["disjoint_from_frozen_h5_suites"] is True
    assert audit["disjoint_from_frozen_eval_mech_20"] is True
    assert audit["disjoint_from_m4_eval_band"] is True
    assert audit["disjoint_from_m4_train_band"] is True

    wn_seeds = DEV_DIAG_SUITES["dev-wired-normal-12x5"].sub_seeds()
    assert len(wn_seeds) == 4
    frozen_h5_seeds = {int(s.seed) for s in HFLASH_BENCH_SUITES.values()}
    eval_case_seeds = {int(c.seed) for c in EVAL_CASES}
    dev_case_seeds = {int(c.seed) for c in DEV_CASES}
    for s in wn_seeds:
        assert s >= DEV_DIAG_SEED_BASE
        assert M4_DEV_SEED_BASE <= s < M4_EVAL_SEED_BASE
        assert classify_seed_band(s) == "dev"
        assert not (M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX)
        assert not (DEV_VAL_SEED_RANGE[0] <= s <= DEV_VAL_SEED_RANGE[1])
        assert s not in frozen_h5_seeds and s not in eval_case_seeds and s not in dev_case_seeds
        for lo, hi in EVAL_SEED_RANGES:
            assert not (lo <= s <= hi)

    # B. dev-wired-normal-12x5 compiles via compile_work_order covering ALL 4 roles at n=4, 8, 16 (normal non-fault!)
    for n_scale, exp_n, exp_each in ((0.25, 4, 1), (0.5, 8, 2), (1.0, 16, 4)):
        b_wn = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=n_scale, steps=720, device="cpu")
        assert b_wn.n == exp_n
        assert b_wn.faults is None
        assert b_wn.wiring_spec is not None
        assert b_wn.meta.get("work_order_compiled") is True
        res_wn = evaluate_suite_720("dev-wired-normal-12x5", Hold, steps=24, n_scale=n_scale, device="cpu")
        ws = res_wn["wiring_summary"]
        assert ws["compiled_wiring_units"] == exp_n
        assert ws["unwired_units"] == 0
        assert ws["work_order_compiled"] is True
        assert ws["case_counts"]["direct"] == exp_each
        assert ws["case_counts"]["built_in_sp"] == exp_each
        assert ws["case_counts"]["outer_pi_sp"] == exp_each
        assert ws["case_counts"]["mixed"] == exp_each
        assert ws["case_counts"]["unknown"] == 0
        assert res_wn["fault_recovery_summary"]["fault_scheduled_units"] == 0
        assert res_wn["fault_recovery_summary"]["post_fault_recovery_rate_pct"] is None
        _ = _strict_json_loads(dumps_strict_json(res_wn, indent=0))

    # C. AIOM5PublicController physical vs normalized invariance (< 1e-5) on dev-wired-normal-12x5!
    torch.manual_seed(5769)
    pol = M5Policy(M5Config(size="tiny", refresh=4, window=16, patch=4)).eval()
    ctl_phys = AIOM5PublicController(pol, device="cpu", units="physical")
    ctl_norm = AIOM5PublicController(pol, device="cpu", units="normalized")
    r_p = evaluate_suite_720("dev-wired-normal-12x5", ctl_phys, steps=32, n_scale=0.25, device="cpu", units="physical", calm=True)
    r_n = evaluate_suite_720("dev-wired-normal-12x5", ctl_norm, steps=32, n_scale=0.25, device="cpu", units="normalized", calm=True)
    assert r_p["full_horizon_mean_loss"] == pytest.approx(r_n["full_horizon_mean_loss"], rel=1e-4, abs=1e-4)

    # D. fault_recovery_summary distinguishes 384-step screening (0/4 post-fault recovery) vs 720-step full (8/8)!
    r_f384 = evaluate_suite_720("dev-fault-12x5", Hold, steps=384, n_scale=0.5, device="cpu")
    r_f720 = evaluate_suite_720("dev-fault-12x5", Hold, steps=720, n_scale=1.0, device="cpu")
    fr384 = r_f384["fault_recovery_summary"]
    fr720 = r_f720["fault_recovery_summary"]
    assert fr384["fault_active_units"] == 3 and fr384["fault_future_units"] == 1
    assert fr384["post_fault_recovery_units"] == 0 and fr384["post_fault_recovery_rate_pct"] is None
    assert fr720["fault_active_units"] == 8 and fr720["fault_observable_units"] == 8
    assert fr720["fault_future_units"] == 0 and fr720["post_fault_recovery_units"] == 8
    assert fr720["recovery_window_cap_ticks"] == 240
    assert fr720["post_fault_mean_loss"] is not None

    # E. Response-time-scaled recovery window: max(64, ceil(3 * median_tau / dt)) capped at horizon // 3
    b_slow = PR.build(2, seed=DEV_DIAG_SEED_BASE + 9991, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False)
    b_slow.c["dt"][:] = 10.0
    b_slow.c["mvm"][:] = 1.0
    b_slow.c["prc"][:, :2] = 1.0
    b_slow.c["rowm"][:, :2] = 1.0
    P_s = view_fields(b_slow.P.reshape(-1, b_slow.P.shape[-1]), b_slow.lay)
    P_s["K"][:, :, :] = 1.0
    # Unit 0: tau_ticks = 40 -> 3*tau/dt = 120 -> inside [64, 240] -> exactly 120
    # Unit 1: tau_ticks = 120 -> 3*tau/dt = 360 -> capped cleanly at 720 // 3 = 240
    P_s["p1r"][0::2] = -1.0 / 40.0
    P_s["p1r"][1::2] = -1.0 / 120.0
    # Assign per-unit p1r directly on batch.P reshaped (nseg, B, ...)
    P_3d = view_fields(b_slow.P.reshape(-1, b_slow.P.shape[-1]), b_slow.lay)
    # Reshaping P to (B, nseg, ...) to set per-unit poles cleanly:
    p1r_full = b_slow.P[:, :, b_slow.lay["p1r"][0] : b_slow.lay["p1r"][1]]
    p1r_full[0].fill_(-1.0 / 40.0)
    p1r_full[1].fill_(-1.0 / 120.0)
    wins_720, _taus = _compute_unit_recovery_window_ticks(b_slow, horizon=720, k_start=0)
    assert wins_720 == [120, 240]
    wins_180, _ = _compute_unit_recovery_window_ticks(b_slow, horizon=180, k_start=0)
    assert wins_180 == [60, 60]  # capped at 180 // 3 = 60

    # F. Existing 6 suites preserve exact seed registry and bit-exact 720-step physics vs PublicRunner
    expected_6_seeds = {
        "dev-linear-12x5": DEV_DIAG_SEED_BASE + 101,
        "dev-linear-24x10": DEV_DIAG_SEED_BASE + 201,
        "dev-linear-48x20": DEV_DIAG_SEED_BASE + 301,
        "dev-fault-12x5": DEV_DIAG_SEED_BASE + 401,
        "dev-mech-train6": DEV_DIAG_SEED_BASE + 501,
        "dev-blind-12x5": DEV_DIAG_SEED_BASE + 601,
    }
    for sname, exp_sd in expected_6_seeds.items():
        assert DEV_DIAG_SUITES[sname].seed == exp_sd
    b_lin720 = build_dev_diag_batch("dev-linear-12x5", n_units=4, steps=720, device="cpu")
    r_lin720 = evaluate_suite_720("dev-linear-12x5", Hold, steps=720, n_units=4, device="cpu")
    pub_lin = PublicRunner().run([b_lin720], Hold(), steps=720)
    for u_i in range(4):
        assert r_lin720["units"][u_i]["windows"]["0-720"]["scored_loss"] == pytest.approx(
            float(pub_lin.unit_losses[u_i].item()), rel=1e-6, abs=1e-6
        )
    # Full report across all 7 suites formats cleanly and passes strict RFC-8259 JSON
    rep7 = run_dev_720_diagnostic(Hold, suites=DEFAULT_SUITE_ORDER, steps=24, n_scale=0.25, device="cpu")
    assert set(rep7["suites"].keys()) == set(DEFAULT_SUITE_ORDER)
    assert rep7["wiring_summary"]["compiled_wiring_units"] == 6  # 4 in dev-wired-normal + 2 in dev-fault
    tbl = format_summary_table(rep7)
    assert "dev-wired-normal-12x5" in tbl and "cases(dir=1,bi=1,pi=1,mix=1)" in tbl


# ==============================================================================
# 3. RolloutBuffer Explicit Event Separation & Signature-Filtered Forwarding
# ==============================================================================
def test_rollout_buffer_explicit_event_separation_trip_fail_auth_revoked_started_live(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(5763)
    t_cfg = M5TrainConfig(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        steps=16,
        groups=2,
        batch=3,
        micro_batch=6,
        time_chunk=16,
        max_prehistory=0,
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=False,
        return_segment_steps=8,
        trip_mode="absorbing_lex",
        ppo_epochs=1,
        device="cpu",
    )
    wrapper = M5TrainWrapper(t_cfg.to_m5_config(), priv_dim=16, use_critic=True).eval()

    # Build a 3-unit wired batch where:
    #   unit 0: already tripped BEFORE handover (`started_live == 0`)
    #   unit 1: trips on tick 0 via tight `trip_hi` (`event_trip == 1`, `event_fail == 0`)
    #   unit 2: stays live, all active MVs have write auth revoked on ticks [4, 9) (`auth_revoked == 1`)
    b_raw = PR.build(3, seed=10_077_001, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False, quiet=True)
    b_raw.c["mvm"][:] = 1.0
    b_raw.c["rowm"][:, :2] = 1.0
    b_raw.c["prc"][:, :2] = 1.0
    b_raw.c["trk"][:, :2] = 1.0
    specs = [
        [
            ChannelWiringSpec(
                mv_idx=j,
                physical_device_id=f"evtest.u{u}.mv{j}",
                write_tag=f"evtest.u{u}.mv{j}",
                write_unit="%",
                role="direct_actuator",
                readback_source="actuator_pos",
            )
            for j in range(2)
        ]
        for u in range(3)
    ]
    auth_act = torch.zeros((3, 1, 2), dtype=torch.bool)
    auth_act[2, 0, :] = True  # revoke ALL active MVs on unit 2 during ticks 4..8
    auth_sched = AuthScheduleSpec(
        active=auth_act,
        kind=torch.full((3, 1), AUTH_EV_REVOKE, dtype=torch.long),
        k0=torch.tensor([[0], [0], [4]], dtype=torch.long),
        dur=torch.tensor([[0], [0], [5]], dtype=torch.long),
    )
    batch = compile_wiring_recipe(b_raw, specs, auth_schedule=auth_sched)
    # Trigger deterministic trip on unit 1 (tight trip_hi below initial yt) while unit 2 stays safe
    trip_lo = torch.full((3, 4), float("-inf"))
    trip_hi = torch.full((3, 4), float("inf"))
    st0 = reset(batch, calm=True)
    trip_hi[1, 0] = float(st0.yt[1, 0].item()) - 1.0
    batch.c["trip_lo"] = trip_lo
    batch.c["trip_hi"] = trip_hi
    # Mark unit 0 already tripped BEFORE handover!
    st0.tripped[0] = True

    tk = M5Ticket(
        step_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(4, 2, 0, 0),
        comp_z=None,
        comp_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=False,
        batch_size=3,
        env_seed=10_077_001,
        wo_seed=20_077_001,
        action_seed=30_077_001,
    )
    buf = rollout_m5_batch(wrapper, batch, st0, tk, t_cfg, device=torch.device("cpu"), use_bf16=False)

    # Reshape (NG=6, T=16) -> (B=3, G=2, T=16)
    g, T = 2, 16
    sl = buf.started_live.view(3, g)
    alive = buf.alive.view(3, g, T)
    ev = buf.events.view(3, g, T)
    ev_trip = buf.event_trip.view(3, g, T)
    ev_fail = buf.event_fail.view(3, g, T)
    auth_rev = buf.auth_revoked.view(3, g, T)

    # Unit 0: dead BEFORE handover -> started_live=0, zero live ticks, zero events, zero auth_revoked
    assert float(sl[0].max()) == 0.0
    assert float(alive[0].max()) == 0.0
    assert float(ev[0].max()) == 0.0
    assert float(ev_trip[0].max()) == 0.0
    assert float(ev_fail[0].max()) == 0.0
    assert float(auth_rev[0].max()) == 0.0

    # Unit 1: started_live=1, tripped on tick 0 -> event_trip[:, 0]==1, event_fail==0, alive[:, 1:]==0
    assert float(sl[1].min()) == 1.0
    assert float(ev_trip[1, :, 0].min()) == 1.0
    assert float(ev_trip[1, :, 1:].max()) == 0.0
    assert float(ev_fail[1].max()) == 0.0
    assert float((ev[1] - ev_trip[1]).abs().max()) == 0.0
    assert float(alive[1, :, 0].min()) == 1.0
    assert float(alive[1, :, 1:].max()) == 0.0
    assert bool(buf.ever_tripped.view(3, g)[1].all()) and not bool(buf.ever_failed.view(3, g)[1].any())

    # Unit 2: started_live=1, stays alive all 16 ticks, auth_revoked == 1 strictly on ticks 4..8!
    assert float(sl[2].min()) == 1.0
    assert float(alive[2].min()) == 1.0
    assert float(ev[2].max()) == 0.0
    assert float(ev_trip[2].max()) == 0.0
    assert float(ev_fail[2].max()) == 0.0
    assert float(auth_rev[2, :, :4].max()) == 0.0
    assert float(auth_rev[2, :, 4:9].min()) == 1.0
    assert float(auth_rev[2, :, 9:].max()) == 0.0

    # Test fail vs trip disjointness (first_fail takes precedence if both fail_k & trip_k fire on same tick!)
    import aio.m4.m5_trainer as mt

    orig_step = mt.hflash_step

    def _inject_fail_on_tick2(batch_i, st_i, act_i, k_i, **kw):
        st_n, out_n = orig_step(batch_i, st_i, act_i, k_i, **kw)
        if int(k_i) == 2:
            # Force BOTH fail and trip on unit 2 forks at tick 2 -> must classify strictly as event_fail!
            out_n.fail[4:6] = True
            out_n.trip[4:6] = True
            st_n.fail[4:6] = True
        return st_n, out_n

    monkeypatch.setattr(mt, "hflash_step", _inject_fail_on_tick2)
    buf_fail = rollout_m5_batch(wrapper, batch, st0.clone(), tk, t_cfg, device=torch.device("cpu"), use_bf16=False)
    monkeypatch.setattr(mt, "hflash_step", orig_step)

    ef2 = buf_fail.event_fail.view(3, g, T)[2]
    et2 = buf_fail.event_trip.view(3, g, T)[2]
    ev2 = buf_fail.events.view(3, g, T)[2]
    ar2 = buf_fail.auth_revoked.view(3, g, T)[2]
    assert float(ef2[:, 2].min()) == 1.0 and float(ef2.sum()) == float(g)
    assert float(et2.max()) == 0.0
    assert float((ev2 - (ef2 + et2)).abs().max()) == 0.0
    # After failing at tick 2, unit 2 is no longer alive at tick 4..8 -> auth_revoked MUST stay 0!
    assert float(ar2.max()) == 0.0

    # Verify signature-filtered forwarding in ppo_update_m5 passes ALL 5 kwargs when supported!
    captured: dict[str, Any] = {}

    def _spy_adv(
        raw_op,
        events,
        active_mask,
        *,
        event_trip=None,
        event_fail=None,
        auth_revoked=None,
        return_segment_steps=0,
        trip_mode="absorbing_lex",
        **kwargs,
    ):
        captured["event_trip"] = event_trip
        captured["event_fail"] = event_fail
        captured["auth_revoked"] = auth_revoked
        captured["return_segment_steps"] = return_segment_steps
        captured["trip_mode"] = trip_mode
        return compute_separated_rloo_gae_advantages(raw_op, events, active_mask, **kwargs)

    ema = M5Policy(t_cfg.to_m5_config())
    ema.load_state_dict(wrapper.policy.state_dict(), strict=True)
    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-4)
    monkeypatch.setattr(mt, "compute_separated_rloo_gae_advantages", _spy_adv)
    wrapper.train()
    _upd = ppo_update_m5(wrapper, ema, opt, buf, t_cfg, device=torch.device("cpu"), use_bf16=False)
    assert captured["event_trip"] is buf.event_trip
    assert captured["event_fail"] is buf.event_fail
    assert captured["auth_revoked"] is buf.auth_revoked
    assert captured["return_segment_steps"] == 8
    assert captured["trip_mode"] == "absorbing_lex"


# ==============================================================================
# 4. Prior-Known vs Aux-Supervisable vs Comparable Denominators (Ticket 430 + Edge Cases)
# ==============================================================================
def test_prior_known_aux_supervisable_comparable_and_conflict_denominators(monkeypatch: pytest.MonkeyPatch) -> None:
    import aio.m4.m5_trainer as m5_tr

    monkeypatch.setattr(m5_tr, "_mix_hash", m5_tr._mix_hash_legacy_8b)
    # A. Exact Reviewer Ticket 430: outer_pi_sp has 0 comparable -> NaN (N/A), direct_actuator has 97 -> 0.0!
    cfg = M5TrainConfig(seed=5001, steps=256, max_prehistory=128)
    t430 = sample_v50_ticket(430, cfg)
    b430, st430, _wo430 = build_hflash_batch_for_ticket(t430, steps=256, device="cpu")
    obs430 = observe(b430, st430, 0, units="normalized", unpaired=False)
    pr430 = _build_training_prior(obs430, prior_mode=t430.prior_mode, seed=t430.env_seed, device=torch.device("cpu"))
    sys430 = extract_static_sysid_targets(b430, st430, k_handover=0, device=torch.device("cpu"))
    diag = compute_prior_aux_diagnostics(pr430, sys430)

    r_dir = diag["by_role"]["direct_actuator"]
    r_bi = diag["by_role"]["built_in_sp"]
    r_opi = diag["by_role"]["outer_pi_sp"]

    assert r_dir["links"] == 53
    assert r_dir["known"] == 53
    assert r_dir["labels"] == 182
    assert r_dir["comparable"] == 53
    assert r_dir["conflicts"] == 0
    assert r_dir["prior_known_rate"] == pytest.approx(1.0)
    assert r_dir["aux_supervisable_rate"] == pytest.approx(1.0)
    assert r_dir["aux_prior_conflict_rate"] == pytest.approx(0.0)

    assert r_bi["links"] == 76
    assert r_bi["known"] == 76
    assert r_bi["labels"] == 334
    assert r_bi["comparable"] == 76
    assert r_bi["conflicts"] == 0
    assert r_bi["prior_known_rate"] == pytest.approx(1.0)
    assert r_bi["aux_supervisable_rate"] == pytest.approx(1.0)
    assert r_bi["aux_prior_conflict_rate"] == pytest.approx(0.0)

    assert r_opi["links"] == 78
    assert r_opi["known"] == 0
    assert r_opi["labels"] == 5
    assert r_opi["comparable"] == 0
    assert r_opi["conflicts"] == 0
    assert r_opi["prior_known_rate"] == pytest.approx(0.0)
    assert r_opi["aux_supervisable_rate"] == pytest.approx(5.0 / 383.0)
    assert math.isnan(r_opi["aux_prior_conflict_rate"]), "0 comparable edges MUST yield NaN (N/A), NEVER 0.0!"
    assert _clean_metric_json(r_opi)["aux_prior_conflict_rate"] is None

    assert r_dir["links"] + r_bi["links"] + r_opi["links"] == 207
    assert diag["aux_comparable_edges"] == 129
    assert diag["aux_prior_conflict_rate"] == pytest.approx(0.0)
    assert diag["prior_known_rate"] == pytest.approx(129.0 / 207.0)
    assert diag["aux_supervisable_rate"] == pytest.approx(685.0 / 1063.0)

    # B. Synthetic cases: 0 comparable -> NaN/None; 4 comparable with 1 conflict -> exact 0.25!
    prior_zero = torch.zeros((1, 2, 2, 3))
    prior_zero[..., 0] = 1.0  # 4 active edges, 0 known signs
    sys_syn = {
        "edge_mask_lin": torch.ones((1, 2, 2)),
        "link_mask": torch.eye(2).unsqueeze(0),
        "mv_role_id": torch.tensor([[ROLE_DIRECT_ACTUATOR, ROLE_BUILT_IN_SP]], dtype=torch.long),
        "coupled_mask": torch.ones((1, 2, 2)),
        "sign_k": torch.tensor([[[1.0, -1.0], [1.0, 1.0]]]),
    }
    d_zero = compute_prior_aux_diagnostics(prior_zero, sys_syn)
    assert d_zero["aux_comparable_edges"] == 0
    assert math.isnan(d_zero["aux_prior_conflict_rate"])
    assert _clean_metric_json(d_zero)["aux_prior_conflict_rate"] is None
    assert d_zero["prior_known_rate"] == pytest.approx(0.0)
    assert d_zero["aux_supervisable_rate"] == pytest.approx(1.0)

    prior_conf = torch.zeros((1, 2, 2, 3))
    prior_conf[..., 0] = 1.0
    prior_conf[..., 1] = torch.tensor([[[1.0, 1.0], [1.0, 1.0]]])  # flips (0,1) vs sign_k=-1 -> 1/4 conflict!
    prior_conf[..., 2] = 1.0
    d_conf = compute_prior_aux_diagnostics(prior_conf, sys_syn)
    assert d_conf["aux_comparable_edges"] == 4
    assert d_conf["aux_prior_conflict_edges"] == 1
    assert d_conf["aux_prior_conflict_rate"] == pytest.approx(0.25)

    # C. Blind rollout (`prior_mode="none"`) through ppo_update_m5 -> aux_comparable_edges == 0 & NaN conflict rate!
    t_blind = M5TrainConfig(
        size="tiny", refresh=4, window=16, patch=4, steps=16, groups=2, batch=2,
        micro_batch=4, time_chunk=16, max_prehistory=0, use_critic=True, use_aux_sysid=True,
        use_work_order=True, ppo_epochs=1, device="cpu",
    )
    tk_b = M5Ticket(
        step_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2", shape="12x5",
        dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, prior_mode="none", prehistory_steps=0,
        prehistory_mode="cold_start", quiet=False, use_work_order=True, batch_size=2,
        env_seed=10_088_001, wo_seed=20_088_001, action_seed=30_088_001,
    )
    b_b, st_b, _ = build_hflash_batch_for_ticket(tk_b, steps=16, device="cpu")
    w = M5TrainWrapper(t_blind.to_m5_config(), priv_dim=16, use_critic=True).eval()
    buf_b = rollout_m5_batch(w, b_b, st_b, tk_b, t_blind, device=torch.device("cpu"), use_bf16=False)
    ema = M5Policy(t_blind.to_m5_config())
    ema.load_state_dict(w.policy.state_dict(), strict=True)
    opt = torch.optim.AdamW(w.parameters(), lr=1e-4)
    w.train()
    upd_b = ppo_update_m5(w, ema, opt, buf_b, t_blind, device=torch.device("cpu"), use_bf16=False)
    assert int(upd_b["aux_comparable_edges"]) == 0
    assert math.isnan(upd_b["aux_prior_conflict_rate"])
    assert upd_b["prior_known_rate"] == pytest.approx(0.0)


# ==============================================================================
# 5. M5TrainConfig Defaults (`return_segment_steps`, `trip_mode`, `full_eval_every`) & Smoke Run
# ==============================================================================
def test_cli_return_segment_steps_full_eval_every_and_e2e_smoke(tmp_path: Path) -> None:
    def_cfg = M5TrainConfig()
    assert def_cfg.return_segment_steps == 0
    assert def_cfg.trip_mode == "absorbing_lex"
    assert def_cfg.full_eval_every == 0
    assert def_cfg.final_full_eval is None
    assert "dev-wired-normal-12x5" in def_cfg.eval_suites
    assert len(def_cfg.eval_suites) == 7

    out_dir = tmp_path / "m5_576_smoke"

    # End-to-end tiny smoke run exercising screening (`best.pt`), scheduled full eval (`eval_full_720_step2.json`
    # + `best_full720.pt`), and strict RFC-8259 denominator telemetry in `metrics.jsonl`!
    smoke_cfg = M5TrainConfig(
        out_dir=str(out_dir),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        steps=16,
        groups=2,
        batch=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        micro_batch=4,
        micro_batch_48=4,
        time_chunk=8,
        time_chunk_48=8,
        max_prehistory=4,
        return_segment_steps=8,
        trip_mode="absorbing_lex",
        use_critic=True,
        use_aux_sysid=True,
        use_work_order=True,
        ppo_epochs=1,
        iters=2,
        seed=5001,
        device="cpu",
        bf16=False,
        env_workers=0,
        log_every=1,
        save_every=2,
        eval_every=2,
        eval_steps=12,
        eval_n_scale=0.25,
        full_eval_every=2,
        full_eval_steps=16,
        full_eval_n_scale=0.25,
        final_full_eval=True,
        eval_suites=("dev-wired-normal-12x5", "dev-fault-12x5"),
    )
    res = train_m5(smoke_cfg)
    assert res["completed_step"] == 2
    assert res["best_step"] == 2
    assert res["best_full720_step"] == 2
    assert res["best_full720_score"] is not None
    assert res["last_dev_eval"]["eval_mode"] == "screen"
    assert res["last_dev_eval"]["dev_screen_score"] is not None
    assert res["last_full720_eval"]["eval_mode"] == "full_720"
    assert res["last_full720_eval"]["dev_full720_score"] is not None

    full_json_path = out_dir / "eval_full_720_step2.json"
    best_full_ckpt = out_dir / "best_full720.pt"
    assert full_json_path.is_file()
    assert (out_dir / "best_full720_eval.json").is_file()
    assert best_full_ckpt.is_file()

    # Strict RFC-8259 JSON check on full eval artifact
    full_doc = _strict_json_loads(full_json_path.read_text(encoding="utf-8"))
    assert full_doc["step"] == 2
    assert full_doc["dev_eval"]["eval_mode"] == "full_720"
    assert set(full_doc["report"]["suites"].keys()) == {"dev-wired-normal-12x5", "dev-fault-12x5"}
    assert full_doc["report"]["suites"]["dev-wired-normal-12x5"]["wiring_summary"]["case_counts"] == {
        "direct": 1,
        "built_in_sp": 1,
        "outer_pi_sp": 1,
        "mixed": 1,
        "unknown": 0,
    }

    # Verify deploy-only best_full720.pt has ZERO aux/critic keys and loads cleanly in AIOM5PublicController!
    ck_full = torch.load(best_full_ckpt, map_location="cpu", weights_only=True)
    assert ck_full["obs_contract"] == OBS_CONTRACT_V2_VERSION
    for k in ck_full["state_dict"].keys():
        kl = k.lower()
        assert "aux_heads" not in kl and "critic" not in kl and "privileged" not in kl and "sysid" not in kl
    ctl_full = AIOM5PublicController.from_checkpoint(best_full_ckpt, device="cpu", units="physical")
    assert ctl_full.PRIVILEGED is False

    # Verify metrics.jsonl strict JSON + explicit denominator & schedule fields
    rows = [_strict_json_loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    for row in rows:
        for req_k in (
            "prior_known_rate",
            "aux_supervisable_rate",
            "aux_comparable_edges",
            "aux_prior_conflict_rate",
            "handover_tick",
            "event_phase_mode",
            "fault_units_active",
            "fault_units_post64",
        ):
            assert req_k in row, f"Missing {req_k!r} in metrics.jsonl row"
        if int(row["aux_comparable_edges"]) == 0:
            assert row["aux_prior_conflict_rate"] is None


def test_linear_wired_training_builtin_sp_coverage_and_hflash_parity() -> None:
    """Linear wired training generates ~20–40% built_in_sp ports (pure + 3-way mixed) with exact Hflash parity."""
    tcfg = M5TrainConfig(
        batch=16,
        max_batch_24=16,
        max_batch_48=8,
        steps=64,
        max_prehistory=16,
        use_work_order=True,
        seed=5009,
    )
    role_counts: Counter[int] = Counter()
    unit_cats: Counter[str] = Counter()
    shapes_seen: set[str] = set()
    lin_batches_checked = 0

    for step_i in range(60):
        tk = sample_v50_ticket(step_i, tcfg)
        if tk.domain != "hflash_linear":
            continue
        batch, st0, wo_meta = build_hflash_batch_for_ticket(tk, steps=64, device="cpu")
        assert batch.wiring_spec is not None
        assert wo_meta["wired"] is True
        shapes_seen.add(tk.shape)

        mvm = batch.c["mvm"] > 0.5
        rid = batch.wiring_spec.role_id
        for u in range(batch.n):
            u_roles: set[int] = set()
            for m in range(batch.nmv):
                if bool(mvm[u, m].item()):
                    r = int(rid[u, m].item())
                    role_counts[r] += 1
                    u_roles.add(r)
            if u_roles == {ROLE_BUILT_IN_SP}:
                unit_cats["pure_built_in_sp"] += 1
            elif {ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR, ROLE_OUTER_PI_SP}.issubset(u_roles):
                unit_cats["3way_mixed"] += 1
            elif ROLE_BUILT_IN_SP in u_roles:
                unit_cats["2way_built_in_sp"] += 1
            else:
                unit_cats["no_built_in_sp"] += 1

        if lin_batches_checked < 3:
            batch_rep, _st_rep, _wm_rep = build_hflash_batch_for_ticket(tk, steps=64, device="cpu")
            assert batch_rep.wiring_spec is not None
            assert torch.equal(batch.wiring_spec.role_id, batch_rep.wiring_spec.role_id)
            assert torch.equal(batch.wiring_spec.kp, batch_rep.wiring_spec.kp)

            obs0 = observe(batch, st0, 0, units="normalized", unpaired=False)
            pr0 = _build_training_prior(obs0, prior_mode="full", seed=tk.env_seed, device=torch.device("cpu"))
            sys0 = extract_static_sysid_targets(batch, st0, k_handover=0, device=torch.device("cpu"))
            diag0 = compute_prior_aux_diagnostics(pr0, sys0)
            assert diag0["aux_prior_conflict_edges"] == 0
            if diag0["by_role"]["built_in_sp"]["links"] > 0:
                if tk.family != "strong_nonlinear":
                    assert diag0["by_role"]["built_in_sp"]["prior_known_rate"] == pytest.approx(1.0)
                assert diag0["by_role"]["built_in_sp"]["conflicts"] == 0

            st_run = st0.clone()
            for t_i in range(6):
                act = torch.full((batch.n, batch.nmv), 0.1 if (t_i % 2 == 0) else -0.05)
                st_run, out_i = hflash_step(batch, st_run, act, t_i, guard_mode="adaptive_fast", calm=False, unpermute=True)
                assert torch.isfinite(out_i.loss).all()
                assert torch.isfinite(st_run.y).all()

        lin_batches_checked += 1
        if lin_batches_checked >= 12:
            break

    total_active_ports = sum(role_counts.values())
    assert total_active_ports > 500
    assert shapes_seen == {"12x5", "24x10", "48x20"}
    bi_frac = role_counts[ROLE_BUILT_IN_SP] / float(total_active_ports)
    dir_frac = role_counts[ROLE_DIRECT_ACTUATOR] / float(total_active_ports)
    opi_frac = role_counts[ROLE_OUTER_PI_SP] / float(total_active_ports)
    assert 0.20 <= bi_frac <= 0.40, f"Expected built_in_sp active port fraction in [0.20, 0.40], got {bi_frac:.3f}"
    assert dir_frac >= 0.25 and opi_frac >= 0.25
    assert unit_cats["pure_built_in_sp"] >= 10
    assert unit_cats["3way_mixed"] >= 2, f"Expected 3-way mixed units (built_in_sp+direct+outer_pi), got {unit_cats}"
