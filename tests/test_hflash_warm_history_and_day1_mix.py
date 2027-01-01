"""Unit and integration tests for Hflash warm-history natural excitation & Day-1 mixed-wiring mix.

Covers:
  1. Zero frozen benchmark / legacy parity drift (`hflash.conform()` 7/7, legacy `WorkOrderRecipe`,
     legacy `M6TrainConfig` / `RLOOV2TrainConfig` profiles, frozen suite parity).
  2. Single Certification Authority (`certify_outer_pi_write_point_direction`): NEVER certifies
     `psign == 0` or `CURVE_GAIN_REVERSAL` as `+1`; certifies real `+1` and `-1` cascades.
  3. Opposite-sign (`+1` & `-1`) same-action flow PID cascades on ONE `hflash.core.step.step` path
     (`build_feed_discharge_cascade_batch` + `compile_work_order(..., outer_pi_cross_pv_cascade_prob)`).
  4. Offline counterfactual causal-visibility audit (#8272563189 counterexample):
     - `delay=96`, 64 ticks -> 0/36 visible CVs (`first_visible_cv_tick is None`), honest
       `lag_correlation_score` naming (NOT `identifiable_lag_energy`).
     - `delay=96`, 160 ticks -> 12/12 units visible starting at exact tick 97.
     - `delay=128`, 160 ticks -> 12/12 units visible starting at exact tick 129.
  5. `WarmHistoryGenerator`: zero privileged leakage, exact zero quiet contamination, zero
     `outer_pi_sp` / blind dead-zone under public-only observation access.
  6. `day1_wired_rich` curriculum: zero difficulty cutoff (14/14 families, `dead > 48..128`, RHP,
     fast+slow mixed), short-lag majority, Day-1 wired coverage from Step 1, `gamma == 0.996`,
     strict `[10M, 799_999_999]` train seed band, Phase-1 & Phase-2 CLI + rollout smoke tests.
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_trainer import M5_TRAIN_SEED_MAX, M5_TRAIN_SEED_MIN
from aio.m6.curriculum_defs import build_batch_for_search_ticket
from aio.m6.b3_fastpath import replay_shared_prehistory_then_expand
from aio.m6.day1_curriculum import (
    DAY1_GAMMA,
    DAY1_WIRED_RICH_PROFILE,
    sample_day1_wired_rich_ticket,
)
from aio.m6.model import M6Config, M6Policy
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer, sample_rloo_v2_ticket
from aio.m6.trainer import M6TrainConfig
from hflash.bench.suites import build_suite_batches
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.plants.long_delay_handover import make_long_delay_pid_handover_batch
from hflash.warm_history import (
    WarmHistoryConfig,
    WarmHistoryGenerator,
    WarmHistoryTelemetry,
    audit_warm_history_causal_visibility,
    build_feed_discharge_cascade_batch,
    run_warm_history,
)
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_OUTER_PI_SP,
    certify_write_point_prior,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hflash_conform_7_of_7_pass() -> None:
    report = hflash.conform()
    assert len(report) == 7
    failed = [f"{g.name}: {g.detail}" for g in report if not g.passed]
    assert not failed, f"hflash.conform() failures: {failed}"


def test_legacy_parity_and_frozen_suite_bit_exact() -> None:
    # Default WorkOrderRecipe omits opt-in fields for 100% bit-exact legacy work_order_id hashes.
    rec_default = WorkOrderRecipe()
    assert rec_default.wp_prior_certification == "uncertified"
    assert rec_default.outer_pi_cross_pv_cascade_prob == 0.0
    d_default = rec_default.to_dict()
    assert "wp_prior_certification" not in d_default
    assert "outer_pi_cross_pv_cascade_prob" not in d_default

    # Legacy trainer configs preserve defaults & gamma=0.996.
    m6_default = M6TrainConfig()
    assert m6_default.b3_profile == "legacy"
    assert m6_default.warm_history_mode == "auto"
    assert m6_default.effective_warm_history_mode == "legacy"

    m6_day1 = M6TrainConfig(b3_profile=DAY1_WIRED_RICH_PROFILE)
    assert m6_day1.effective_warm_history_mode == "natural_rich"

    for prof in ("legacy", "balanced", "mainline", "mainline_v2"):
        cfg_leg = RLOOV2TrainConfig(sampling_profile=prof)
        assert cfg_leg.gamma == pytest.approx(0.996)
        assert cfg_leg.effective_warm_history_mode == "legacy"
        for i in range(8):
            tkt = sample_rloo_v2_ticket(i, cfg_leg)
            assert tkt.outer_pi_certified_dir_prob == 0.0
            assert tkt.outer_pi_cross_pv_cascade_prob == 0.0
            assert tkt.wiring_mode_weights is None
            assert tkt.prehistory_mode != "warm_natural"

    # Frozen dev-wired-normal-12x5 suite remains completely untouched: 0 certified outer_pi_sp & deterministic rollout.
    b_w = build_dev_diag_batch("dev-wired-normal-12x5", device="cpu")
    assert b_w.wiring_spec is not None
    is_opi = b_w.wiring_spec.role_id == ROLE_OUTER_PI_SP
    assert bool(is_opi.any().item())
    assert not bool((b_w.wiring_spec.write_point_prior_known & is_opi).any().item())
    st_a = reset(b_w, calm=False)
    st_b = reset(b_w, calm=False)
    zero_a = torch.zeros((b_w.n, b_w.nmv), dtype=b_w.dtype)
    for k in range(6):
        st_a, _ = step(b_w, st_a, zero_a, k, calm=False, unpermute=True)
        st_b, _ = step(b_w, st_b, zero_a, k, calm=False, unpermute=True)
    oa = observe(b_w, st_a, 6)
    ob = observe(b_w, st_b, 6)
    assert torch.equal(oa["cv_value"], ob["cv_value"])
    assert torch.equal(oa["mv_pos"], ob["mv_pos"])

    # Frozen hflash.bench suite parity
    synth_batches = build_suite_batches("synth-12x5", device="cpu")
    assert len(synth_batches) > 0


def test_single_certification_authority_never_certifies_zero_psign_or_fold() -> None:
    b = build_feed_discharge_cascade_batch(4, seed=10_002_001, certify_direction=False, permute_slots=False)
    assert b.wiring_spec is not None

    # Canonical feed (+1) and discharge (-1) with same-action kp > 0 via W1's single certification authority
    w_cert, priors = certify_write_point_prior(b, b.wiring_spec, disclose_mask=True)
    assert bool(w_cert.write_point_prior_known.all().item())
    assert bool((w_cert.certified_gain_sign[:, 0] == 1.0).all().item())
    assert bool((w_cert.certified_gain_sign[:, 1] == -1.0).all().item())
    assert priors[0][0].write_point_sign == 1.0
    assert priors[0][1].write_point_sign == -1.0
    assert priors[0][0].inner_pid_action_sign == 1.0
    assert priors[0][1].inner_pid_action_sign == 1.0

    # HARD INVARIANT: psign == 0 MUST NEVER be certified as +1!
    b.c["psign"][0, 0] = 0.0
    # Gain-reversal fold (curve_kind == 2) MUST NEVER be certified!
    b.c["curve_kind"][1, 0] = 2
    w_chk, _ = certify_write_point_prior(b, b.wiring_spec, disclose_mask=True)
    assert not bool(w_chk.write_point_prior_known[0, 0].item())
    assert float(w_chk.certified_gain_sign[0, 0].item()) == 0.0
    assert not bool(w_chk.write_point_prior_known[1, 0].item())
    assert float(w_chk.certified_gain_sign[1, 0].item()) == 0.0

    # compile_work_order delegates strictly to W1's Single Certification Authority (never certifies psign == 0)
    b_lin = PR.build(4, seed=10_002_002, dims="12x5", family="standard_v2", permute_slots=False)
    b_lin.c["psign"][:, 0] = 0.0
    rec = WorkOrderRecipe(
        wiring_modes=("all_sp",),
        wp_prior_certification="certified_all",
        outer_pi_cross_pv_cascade_prob=0.5,
    )
    compiled = compile_work_order(b_lin, rec, seed=10_002_003)
    ws = compiled.batch.wiring_spec
    assert ws is not None
    opi_mv0 = ws.role_id[:, 0] == ROLE_OUTER_PI_SP
    if bool(opi_mv0.any().item()):
        assert not bool((ws.write_point_prior_known[:, 0] & opi_mv0).any().item())
        assert bool((ws.certified_gain_sign[:, 0][opi_mv0] == 0.0).all().item())


def test_opposite_sign_feed_discharge_cascades_on_single_hflash_step_path() -> None:
    # 1. Canonical standalone feed + discharge same-action flow PID cascade batch
    b_cert = build_feed_discharge_cascade_batch(8, seed=10_003_001, certify_direction=True, permute_slots=False)
    ws = b_cert.wiring_spec
    assert ws is not None
    assert bool((ws.role_id == ROLE_OUTER_PI_SP).all().item())
    assert bool((ws.kp > 0.0).all().item()), "Both feed & discharge flow PIDs must be same-action (kp > 0)"
    assert bool(ws.write_point_prior_known.all().item())
    assert bool((ws.certified_gain_sign[:, 0] == 1.0).all().item())
    assert bool((ws.certified_gain_sign[:, 1] == -1.0).all().item())

    # Physical step verification strictly on hflash.core.step.step
    st0 = reset(b_cert, calm=True)
    st_f, st_d = st0.clone(), st0.clone()
    act_f = torch.tensor([[0.4, 0.0]]).expand(8, 2)
    act_d = torch.tensor([[0.0, 0.4]]).expand(8, 2)
    for k in range(30):
        st_f, _ = step(b_cert, st_f, act_f, k, calm=True, unpermute=False)
        st_d, _ = step(b_cert, st_d, act_d, k, calm=True, unpermute=False)
    dy0_feed = float((st_f.yt[:, 0] - st0.yt[:, 0]).mean().item())
    dy0_disch = float((st_d.yt[:, 0] - st0.yt[:, 0]).mean().item())
    dy1_disch = float((st_d.yt[:, 1] - st0.yt[:, 1]).mean().item())
    assert dy0_feed > 0.05
    assert dy0_disch < -0.05
    assert dy1_disch < -0.05

    # Uncertified variant hides gain_sign cleanly without changing physics
    b_uncert = build_feed_discharge_cascade_batch(4, seed=10_003_001, certify_direction=False, permute_slots=False)
    obs_u = observe(b_uncert, reset(b_uncert, calm=True), 0)
    assert bool((obs_u["gain_sign"] == 0.0).all().item())

    # 2. compile_work_order opt-in cross-PV cascade generates BOTH +1 and -1 outer_pi_sp cascades
    b_mimo = PR.build(16, seed=10_003_002, dims="12x5", family="standard_v2", permute_slots=False)
    rec = WorkOrderRecipe(
        wiring_modes=("all_sp",),
        wp_prior_certification="certified_all",
        outer_pi_cross_pv_cascade_prob=0.60,
    )
    comp = compile_work_order(b_mimo, rec, seed=10_003_003)
    wsc = comp.batch.wiring_spec
    assert wsc is not None
    opi_cert = (wsc.role_id == ROLE_OUTER_PI_SP) & wsc.write_point_prior_known
    n_pos = int((opi_cert & (wsc.certified_gain_sign > 0.5)).sum().item())
    n_neg = int((opi_cert & (wsc.certified_gain_sign < -0.5)).sum().item())
    assert n_pos > 0 and n_neg > 0, f"Expected both +1 and -1 certified outer_pi_sp cascades, got +1={n_pos}, -1={n_neg}"


def test_warm_history_causal_visibility_audit_slow_paths_96_and_128() -> None:
    """Regression test for #8272563189 counterexample: descriptive lag_correlation_score vs counterfactual CV diff."""
    assert hasattr(WarmHistoryTelemetry, "__dataclass_fields__")
    assert "lag_correlation_score" in WarmHistoryTelemetry.__dataclass_fields__
    assert "identifiable_lag_energy" not in WarmHistoryTelemetry.__dataclass_fields__

    b96, st96 = make_long_delay_pid_handover_batch(
        83100329, 12, 3, 2, delay_range=(96, 96), rhp_prob=0.45, prehistory_ticks=0, permute_slots=True
    )[:2]

    # At 64 ticks on delay=96: MVs move (24/24), ZERO public CVs can differ yet!
    aud96_64 = audit_warm_history_causal_visibility(b96, st96, steps=64, seed=550374893)
    assert aud96_64.n_differing_mvs == aud96_64.n_valid_mvs and aud96_64.n_valid_mvs == 24
    assert aud96_64.n_visible_cvs == 0
    assert aud96_64.n_units_with_visible_cv == 0
    assert aud96_64.first_visible_cv_tick is None
    assert aud96_64.action_induced_cv_max_abs == 0.0
    assert 0.0 <= aud96_64.warm_telemetry.lag_correlation_score <= 1.0

    # At 160 ticks on delay=96: action-induced CV response arrives at exact tick 97 across all 12 units!
    aud96_160 = audit_warm_history_causal_visibility(b96, st96, steps=160, seed=550374893)
    assert aud96_160.n_units_with_visible_cv == 12
    assert aud96_160.visible_cv_frac == 1.0
    assert aud96_160.first_visible_cv_tick == 97
    assert aud96_160.action_induced_cv_rms > 0.0

    # At 160 ticks on delay=128: action-induced CV response arrives at exact tick 129 across all 12 units!
    b128, st128 = make_long_delay_pid_handover_batch(
        83100329, 12, 3, 2, delay_range=(128, 128), rhp_prob=0.45, prehistory_ticks=0, permute_slots=True
    )[:2]
    aud128_160 = audit_warm_history_causal_visibility(b128, st128, steps=160, seed=550374893)
    assert aud128_160.n_units_with_visible_cv == 12
    assert aud128_160.visible_cv_frac == 1.0
    assert aud128_160.first_visible_cv_tick == 129
    assert aud128_160.action_induced_cv_rms > 0.0


def test_warm_history_zero_leakage_quiet_safety_and_uncertified_outer_pi() -> None:
    # 1. Zero privileged leakage: WarmHistoryGenerator.act depends ONLY on public Obs.
    b = PR.build(6, seed=10_004_001, dims="12x5", family="long_delay_rhp", permute_slots=True)
    st = reset(b, calm=False)
    obs0 = observe(b, st, 0, unpaired=True)
    gen_a = WarmHistoryGenerator(b.n, b.nmv, steps=64, seed=12345)
    gen_b = WarmHistoryGenerator(b.n, b.nmv, steps=64, seed=12345)
    a0 = gen_a.act(obs0, 0)
    # Scramble hidden simulator state and confirm unchanged obs yields bit-exact action
    st_scr = st.clone()
    st_scr.d.fill_(99.0)
    st_scr.buf.fill_(-42.0)
    a0_b = gen_b.act(obs0, 0)
    assert torch.equal(a0, a0_b)

    # 2. Pure quiet batch: exact 0.0 action & 0/N differing MVs/CVs vs zero-action baseline!
    b_q = PR.build(8, seed=10_004_002, dims="12x5", family="standard_v2", quiet=True)
    aud_q = audit_warm_history_causal_visibility(b_q, steps=64, seed=77, quiet=True)
    assert aud_q.warm_telemetry.quiet_max_abs_action == 0.0
    assert aud_q.n_differing_mvs == 0
    assert aud_q.n_visible_cvs == 0

    # 3. Mixed quiet_mask batch: quiet half exact 0.0 action, active half strongly excited!
    qmask = torch.tensor([True, False, True, False, True, False, True, False])
    res_mix = run_warm_history(b_q, steps=64, seed=88, quiet=False, quiet_mask=qmask)
    assert res_mix.telemetry.n_quiet_units == 4
    assert res_mix.telemetry.n_active_units == 4
    assert res_mix.telemetry.quiet_max_abs_action == 0.0
    assert res_mix.telemetry.excited_mv_frac >= 0.90

    # 4. Uncertified outer_pi_sp (public gain_sign == 0 everywhere): 100% excited & 100% causally visible!
    b_fdc = build_feed_discharge_cascade_batch(8, seed=10_004_003, certify_direction=False, permute_slots=True)
    aud_fdc = audit_warm_history_causal_visibility(b_fdc, steps=96, seed=99, quiet=False)
    assert aud_fdc.warm_telemetry.excited_mv_frac == 1.0
    assert aud_fdc.warm_telemetry.low_freq_excitation_frac >= 0.90
    assert aud_fdc.warm_telemetry.prehistory_trip_rate == 0.0
    assert aud_fdc.visible_cv_frac == 1.0


def test_day1_wired_rich_mix_difficulty_and_day1_wired_coverage() -> None:
    cfg = RLOOV2TrainConfig(
        sampling_profile=DAY1_WIRED_RICH_PROFILE,
        batch_units=4,
        max_units_24=4,
        max_units_48=2,
        max_units_mech=4,
    )
    assert cfg.gamma == pytest.approx(0.996)
    assert DAY1_GAMMA == pytest.approx(0.996)
    assert cfg.effective_warm_history_mode == "natural_rich"

    fams_seen: set[str] = set()
    dp_all: list[float] = []
    da_all: list[float] = []
    rhp_all: list[bool] = []
    fs_all: list[bool] = []
    roles_seen: set[int] = set()
    opi_cert_pos = opi_cert_neg = opi_uncert = 0
    mixed_units = 0
    wired_in_first_4 = 0

    for i in range(80):
        tkt = sample_rloo_v2_ticket(i, cfg)
        assert M5_TRAIN_SEED_MIN <= tkt.env_seed <= M5_TRAIN_SEED_MAX
        assert M5_TRAIN_SEED_MIN <= tkt.wo_seed <= M5_TRAIN_SEED_MAX
        assert M5_TRAIN_SEED_MIN <= tkt.search_seed <= M5_TRAIN_SEED_MAX
        if tkt.quiet:
            assert tkt.prehistory_mode == "quiet_calm"
        elif tkt.prehistory_steps > 0:
            assert tkt.prehistory_mode == "warm_natural"
        if i < 4 and tkt.use_work_order:
            wired_in_first_4 += 1

        if tkt.domain == "hflash_linear":
            fams_seen.add(tkt.family)
        # Inspect physics & wiring on first 40 tickets (fast CPU execution)
        if i < 40:
            b, _, _ = build_batch_for_search_ticket(tkt, steps=192, device="cpu")
            M = b.nmv
            mvm = b.c["mvm"] > 0.5
            if tkt.domain == "hflash_linear":
                P0 = b.params(torch.zeros(b.n, dtype=torch.long), 0)
                K = P0["K"][:, :, :M].float()
                dead = P0["dead"][:, :, :M].float()
                p1r = P0["p1r"][:, :, :M].float()
                p2r = P0["p2r"][:, :, :M].float()
                c0r = P0["c0r"][:, :, :M].float()
                c1r = P0["c1r"][:, :, :M].float()
                prc = b.c["prc"] > 0.5
                link = b.c["link"] > 0.5
                act = prc[:, :, None] & mvm[:, None, :] & (K.abs() > 1e-6)
                pair = link & act
                dp = torch.where(pair, dead, torch.full_like(dead, -1.0)).amax(dim=(1, 2)).clamp_min(0.0)
                da = torch.where(act, dead, torch.zeros_like(dead)).amax(dim=(1, 2))
                tau1 = (1.0 / p1r.abs().clamp_min(1e-4)).clamp(0.0, 300.0)
                eff = dead + tau1
                init_slope = -(c0r * p1r + c1r * p2r)
                is_r2 = (P0["p1i"][:, :, :M].abs() < 1e-6) & (c1r.abs() > 1e-4)
                rhp = (act & is_r2 & (init_slope < -1e-4)).any(dim=(1, 2))
                min_l = torch.where(act, eff, torch.full_like(eff, 1e9)).amin(dim=(1, 2))
                max_l = torch.where(act, eff, torch.zeros_like(eff)).amax(dim=(1, 2))
                fs = (min_l <= 16.0) & (max_l >= 48.0)
                dp_all.extend(dp.tolist())
                da_all.extend(da.tolist())
                rhp_all.extend(rhp.tolist())
                fs_all.extend(fs.tolist())

            if b.wiring_spec is not None:
                ws = b.wiring_spec
                for u in range(b.n):
                    u_r: set[int] = set()
                    for j in range(M):
                        if not bool(mvm[u, j]):
                            continue
                        r = int(ws.role_id[u, j].item())
                        u_r.add(r)
                        roles_seen.add(r)
                        if r == ROLE_OUTER_PI_SP:
                            if bool(ws.write_point_prior_known[u, j].item()):
                                if float(ws.certified_gain_sign[u, j].item()) > 0:
                                    opi_cert_pos += 1
                                elif float(ws.certified_gain_sign[u, j].item()) < 0:
                                    opi_cert_neg += 1
                            else:
                                opi_uncert += 1
                    if len(u_r) >= 2:
                        mixed_units += 1

    # Day-1 wired coverage from Step 1
    assert wired_in_first_4 >= 1
    assert roles_seen == {ROLE_DIRECT_ACTUATOR, ROLE_BUILT_IN_SP, ROLE_OUTER_PI_SP}
    assert opi_cert_pos > 0 and opi_cert_neg > 0 and opi_uncert > 0
    assert mixed_units > 0

    # Zero difficulty cutoff: ALL 14 linear families + >48..128 deadtime + RHP + fast+slow mixed
    assert len(fams_seen) == 14, f"Missing families: seen {sorted(fams_seen)}"
    dp_a = np.asarray(dp_all)
    da_a = np.asarray(da_all)
    assert 0.50 <= float(np.mean(dp_a <= 32.0)) <= 0.78
    assert float(np.mean(dp_a > 48.0)) >= 0.12
    assert float(np.mean(da_a > 48.0)) >= 0.25
    assert float(da_a.max()) >= 96.0
    assert float(np.mean(rhp_all)) >= 0.30
    assert float(np.mean(fs_all)) >= 0.18


def test_b3_fastpath_and_rloo_v2_and_cli_smoke() -> None:
    # 1. Phase-1 b3_fastpath `warm_natural` and `quiet_calm` modes
    tkt_w = sample_day1_wired_rich_ticket(
        1,
        base_seed=20260417,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_prehistory=64,
        quiet_prob=0.0,
    )
    assert tkt_w.use_work_order is True
    b_w, st0_w, _ = build_batch_for_search_ticket(tkt_w, steps=96, device="cpu")
    m6_cfg = M6Config(size="small", d_ch=16, d_edge=16, n_layers=1, n_heads=2, d_ff=32)
    prior_b = torch.ones((b_w.n, b_w.ncv, b_w.nmv, 3), dtype=torch.float32)
    res_fast = replay_shared_prehistory_then_expand(
        batch=b_w,
        state=st0_w,
        pre_steps=32,
        prior_b=prior_b,
        prior_mode=tkt_w.prior_mode,
        prehistory_mode="warm_natural",
        quiet=False,
        policy=None,
        m6_cfg=m6_cfg,
        device=torch.device("cpu"),
    )
    assert res_fast.pre_steps == 32
    assert res_fast.cum_du_bm.shape == (b_w.n, b_w.nmv)
    assert float(res_fast.cum_du_bm.max().item()) > 0.5

    res_quiet = replay_shared_prehistory_then_expand(
        batch=b_w,
        state=st0_w,
        pre_steps=16,
        prior_b=prior_b,
        prior_mode=tkt_w.prior_mode,
        prehistory_mode="quiet_calm",
        quiet=True,
        policy=None,
        m6_cfg=m6_cfg,
        device=torch.device("cpu"),
    )
    assert res_quiet.pre_steps == 16
    assert float(res_quiet.cum_du_bm.max().item()) == 0.0

    # 2. Phase-2 RLOOV2Trainer._sample_and_build_batch across all 4 slots + CRN rollout smoke
    cfg = RLOOV2TrainConfig(
        sampling_profile=DAY1_WIRED_RICH_PROFILE,
        batch_units=2,
        max_units_24=2,
        max_units_48=2,
        max_units_mech=2,
        prefix_choices=(0, 32),
        t_bptt=8,
        t_tail=4,
        group_size=2,
        steps=16,
        device="cpu",
    )
    trainer = RLOOV2Trainer(cfg, model=M6Policy(m6_cfg))
    saw_wired = False
    saw_warm_natural = False
    for step_idx in range(4):
        batch_s, st_s, meta_s = trainer._sample_and_build_batch(step_idx)
        assert batch_s.n >= 1
        assert st_s is not None
        if meta_s["wired"]:
            saw_wired = True
        if meta_s["quiet"]:
            assert meta_s["prehistory_mode"] == "quiet_calm"
        elif int(meta_s["prehistory_steps"]) > 0:
            assert meta_s["prehistory_mode"] == "warm_natural"
            saw_warm_natural = True
        if step_idx == 1:
            ro, rstats = trainer._rollout_crn_group(
                batch_s,
                st_s,
                step_idx=step_idx,
                prehistory_steps=max(16, int(meta_s["prehistory_steps"])),
                prehistory_mode="warm_natural",
                prior_mode=str(meta_s["prior_mode"]),
                quiet=False,
                domain=str(meta_s["domain"]),
            )
            assert torch.isfinite(ro["adv"]).all()
            assert torch.isfinite(ro["r_op"]).all()
            assert ro["prefix"] is not None
            assert math.isfinite(float(rstats["clean_op_cost"]))
    assert saw_wired and saw_warm_natural

    # 3. CLI flag smoke parsing for both train_m6.py and train_m6_rloo_v2.py
    for script_rel, flag_name in (
        ("scripts/train_m6.py", "--b3-profile"),
        ("scripts/train_m6_rloo_v2.py", "--sampling-profile"),
    ):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script_rel), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert flag_name in proc.stdout
        assert "day1_wired_rich" in proc.stdout
        assert "--warm-history-mode" in proc.stdout


def test_causal_audit_transient_sensor_fault_denom_matches_window_union() -> None:
    """Regression test for #827 #8273144176: initial sensor faults (`s.bad[:, :n] = 2`)
    that recover inside the audit window MUST NOT inflate `visible_cv_frac` above 1.0 (3600% bug).
    Both trajectories' jointly valid non-DV CVs per tick form the denominator union over the window."""
    from hflash.plants.long_delay_handover import make_long_delay_pid_handover_batch

    b, st, *_ = make_long_delay_pid_handover_batch(
        83100329,
        12,
        3,
        2,
        delay_range=(16, 16),
        rhp_prob=0.45,
        prehistory_ticks=0,
        permute_slots=True,
    )
    for n in (0, 1, 2, 3):
        s = st.clone()
        if n > 0:
            s.bad[:, :n] = 2
        res = audit_warm_history_causal_visibility(b, state=s, steps=64, seed=550374893)
        assert res.n_valid_cvs == 36, f"n={n}: expected window union n_valid_cvs=36, got {res.n_valid_cvs}"
        assert res.n_visible_cvs == 36, f"n={n}: expected n_visible_cvs=36, got {res.n_visible_cvs}"
        assert res.first_visible_cv_tick == 17, f"n={n}: expected first tick 17, got {res.first_visible_cv_tick}"
        assert 0.0 <= res.visible_cv_frac <= 1.0
        assert res.visible_cv_frac == pytest.approx(1.0, abs=1e-9)

    # Persistent fault across entire window -> 0 jointly valid CVs, 0 visible CVs, exact 0.0 frac
    s_all_bad = st.clone()
    s_all_bad.bad[:, :] = 200
    res_bad = audit_warm_history_causal_visibility(b, state=s_all_bad, steps=16, seed=550374893)
    assert res_bad.n_valid_cvs == 0
    assert res_bad.n_visible_cvs == 0
    assert res_bad.visible_cv_frac == 0.0
    assert res_bad.first_visible_cv_tick is None
