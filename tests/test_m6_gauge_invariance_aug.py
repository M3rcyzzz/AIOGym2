"""Unit & integration tests for `#591 #104` Representation-Invariance Gauge Augmentation & Paired Diagnostics.

Verifies:
  1. Exact affine engineering-unit invariance (`°C <-> K` / `a=1.8, b=273.15` + MV affine shift)
     of `encode_public_obs_m2`, `extract_m6_step_features`, and multi-step `AIOM6PublicController`.
  2. Transform A (`cv_band' = k_band * cv_band`): physical `cv_tol`/bounds/targets remain exact and
     normalized vs physical encodings stay identical.
  3. Transform B (`mv_slew_nom' = k_slew * mv_slew_nom`): exact `du_phys` physical equivalence,
     `mv_achieved`/`mv_du_cmd`/`mv_prev_slew_nom` consistency, wired & unwired `AIOM6PublicController`
     parity, zero fake slip when within physical rate cap, and honest positive `act_slip` when
     over-commanding past true physical rate limits or under real `FAULT_SLEW_DEGRADE`.
  4. `M6Trainer` & CLI (`scripts/train_m6.py`): 100% bit-exact backward compatibility when
     `gauge_invariance_aug=False` (default), plus finite end-to-end Phase 1 (DAgger + Aux) and
     Phase 2 (RLOO + AAC) updates when `gauge_invariance_aug=True`.
  5. Smoke & invariant verification of `scripts/eval_invariance_adaptation.py` on `Hold` and a
     tiny `M6Policy` (plus privileged controller rejection).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_net import encode_public_obs_m2
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.curriculum_defs import SearchTicket
from aio.m6 import AIOM6PublicController, M6Config, M6Policy, extract_m6_step_features
from aio.m6.gauge_aug import (
    DEFAULT_CV_BAND_SCALE_RANGE,
    DEFAULT_GAUGE_AUG_PROB,
    DEFAULT_MV_SLEW_SCALE_RANGE,
    apply_affine_unit_transform,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    make_constant_gauge,
    resolve_student_prev_act_gauge,
    sample_gauge_aug,
    scale_sr_targets_for_gauge,
    sim_action_to_gauge,
)
from aio.m6.trainer import M6TrainConfig, M6Trainer
from hflash.control.baselines import Hold
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import FAULT_SLEW_DEGRADE, FaultSpec
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.eval_invariance_adaptation import (
    INV_ADAPT_SCHEMA,
    evaluate_invariance_adaptation,
    format_invariance_adaptation_report,
    main as eval_inv_adapt_main,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _tiny_m6_policy(seed: int = 701) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=16, temp_window=16)
    return M6Policy(cfg).eval()


def _fast_ticket(iter_idx: int, *, batch_size: int = 2, prehistory_steps: int = 4) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="12x5",
        dims=(6, 3, 1, 1),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=int(prehistory_steps),
        prehistory_mode="pi",
        quiet=False,
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=51_000_000 + int(iter_idx) * 13,
        wo_seed=52_000_000 + int(iter_idx) * 17,
        search_seed=53_000_000 + int(iter_idx) * 19,
    )


# ==============================================================================
# 1. Exact Affine Engineering-Unit Invariance (`°C <-> K`, `MPa <-> bar`, `a=1.8, b=273.15`)
# ==============================================================================
def test_encode_public_obs_m2_and_controller_exact_affine_unit_invariance() -> None:
    batch = PR.build(2, seed=9101, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0, permute_slots=True)
    batch.c["rb_mode"] = torch.zeros((2, 3), dtype=torch.long)
    batch.c["rb_delay"] = torch.ones((2, 3), dtype=torch.long)
    st = hflash_reset(batch, calm=True)
    a0 = torch.tensor([[0.4, -0.3, 0.25], [-0.5, 0.35, -0.2]], dtype=torch.float32)
    for k_s in range(6):
        st, _ = hflash_step(batch, st, a0, k_s, calm=True, unpermute=True)
    obs_phys = hflash_observe(batch, st, 6, units="physical", unpaired=False)
    # Force one masked/unknown CV slot to ensure unknown masking stays exact under affine shift.
    obs_phys = dict(obs_phys)
    obs_phys["cv_known"] = obs_phys["cv_known"].clone()
    obs_phys["cv_value"] = obs_phys["cv_value"].clone()
    obs_phys["cv_prev"] = obs_phys["cv_prev"].clone()
    obs_phys["cv_known"][0, 0] = 0.0
    obs_phys["cv_value"][0, 0] = 0.0
    obs_phys["cv_prev"][0, 0] = 0.0

    # A) FP64 exactness under (°C -> °F/K-like a=1.8, b=273.15) + MV affine (10.0, 20.0)
    obs_aff_64 = {k: (v.to(torch.float64) if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in obs_phys.items()}
    obs_aff_tr = apply_affine_unit_transform(obs_aff_64, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    cv0, mv0, p0, cm0, mm0, s0 = encode_public_obs_m2(obs_aff_64, a0.double(), dtype=torch.float64, units="physical", mv_dim=16)
    cv1, mv1, p1, cm1, mm1, s1 = encode_public_obs_m2(obs_aff_tr, a0.double(), dtype=torch.float64, units="physical", mv_dim=16)
    assert float((cv1 - cv0).abs().max().item()) < 1e-11
    assert float((mv1 - mv0).abs().max().item()) < 1e-11
    assert torch.equal(p0, p1) and torch.equal(cm0, cm1) and torch.equal(mm0, mm1) and torch.equal(s0, s1)

    # B) FP32 pure scale invariance (`MPa <-> bar`, `a=10.0, b=0.0`) < 1e-5
    obs_bar = apply_affine_unit_transform(obs_phys, cv_scale=10.0, cv_offset=0.0, mv_scale=4.0, mv_offset=0.0)
    cv0_32, mv0_32, *_ = encode_public_obs_m2(obs_phys, a0, dtype=torch.float32, units="physical", mv_dim=16)
    cv1_32, mv1_32, *_ = encode_public_obs_m2(obs_bar, a0, dtype=torch.float32, units="physical", mv_dim=16)
    assert float((cv1_32 - cv0_32).abs().max().item()) < 1e-5
    assert float((mv1_32 - mv0_32).abs().max().item()) < 1e-5

    # C) `extract_m6_step_features` (FP64 physical path) & multi-step `AIOM6PublicController` parity
    pol = _tiny_m6_policy(702)
    ctl_a = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_b = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_a.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_b.reset(batch.public_spec(units="physical", unpaired=False))

    st_a = hflash_reset(batch, calm=True)
    st_b = st_a.clone()
    for k in range(8):
        oa = hflash_observe(batch, st_a, k, units="physical", unpaired=False)
        ob = apply_affine_unit_transform(
            {kk: (vv.to(torch.float64) if isinstance(vv, torch.Tensor) and vv.is_floating_point() else vv)
             for kk, vv in hflash_observe(batch, st_b, k, units="physical", unpaired=False).items()},
            cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0,
        )
        act_a = ctl_a.act(oa)
        act_b = ctl_b.act(ob).to(act_a.dtype)
        assert float((act_b - act_a).abs().max().item()) < 1e-5, f"Affine mismatch at tick {k}"
        st_a, _ = hflash_step(batch, st_a, act_a, k, calm=True, unpermute=True)
        st_b, _ = hflash_step(batch, st_b, act_b, k, calm=True, unpermute=True)


# ==============================================================================
# 2. Transform A — CV Display-Span Scaling (`cv_band' = k_band * cv_band`)
# ==============================================================================
def test_transform_a_cv_band_scaling_preserves_physical_tol_and_matches_across_units() -> None:
    batch = PR.build(2, seed=9102, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0)
    st = hflash_reset(batch, calm=True)
    st, _ = hflash_step(batch, st, torch.full((2, 3), 0.3), 0, calm=True, unpermute=True)
    obs_norm = hflash_observe(batch, st, 1, units="normalized", unpaired=False)
    obs_phys = hflash_observe(batch, st, 1, units="physical", unpaired=False)

    gauge = make_constant_gauge(2, 6, 3, k_band=3.5, k_slew=1.0)
    obs_norm_a = apply_gauge_to_obs(obs_norm, gauge)
    obs_phys_a = apply_gauge_to_obs(obs_phys, gauge)

    # Physical cv_tol, cv_lo, cv_hi, cv_target, cv_value are completely untouched!
    for k in ("cv_value", "cv_prev", "cv_target", "cv_prev_target", "cv_lo", "cv_hi", "cv_tol"):
        assert torch.equal(obs_phys_a[k], obs_phys[k])
    assert torch.allclose(obs_phys_a["cv_band"], obs_phys["cv_band"] * 3.5, atol=1e-6)

    cv_base, mv_base, *_ = encode_public_obs_m2(obs_phys, dtype=torch.float64, units="physical", mv_dim=16)
    cv_aug_p, mv_aug_p, *_ = encode_public_obs_m2(obs_phys_a, dtype=torch.float64, units="physical", mv_dim=16)
    cv_aug_n, mv_aug_n, *_ = encode_public_obs_m2(obs_norm_a, dtype=torch.float64, units="normalized", mv_dim=16)

    # Tolerance-referenced CV features (2..7) and MV features are 100% invariant to display-span scaling!
    assert float((cv_aug_p[..., 2:8] - cv_base[..., 2:8]).abs().max().item()) < 1e-12
    assert float((mv_aug_p - mv_base).abs().max().item()) < 1e-12
    # Band-referenced CV features (err_sc, lo_rel, hi_rel, log_stiff) change identically in normalized & physical!
    assert float((cv_aug_p - cv_aug_n).abs().max().item()) < 1e-5
    assert float((cv_aug_p[..., 11] - cv_base[..., 11]).abs().max().item()) > 0.5  # log(stiff) shifted by log(3.5)


# ==============================================================================
# 3. Transform B — `mv_slew_nom` Gauge Scaling: Exact Physical Equivalence & Honest Slip
# ==============================================================================
@pytest.mark.parametrize("k_slew", [5.0, 0.25])
@pytest.mark.parametrize("wired", [False, True])
def test_transform_b_slew_nom_gauge_physical_equivalence_and_controller_parity(k_slew: float, wired: bool) -> None:
    batch = PR.build(2, seed=9103, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0, permute_slots=True)
    # Ensure ample open-box headroom so k_slew=5x fits inside [mv_lo, mv_hi].
    t0 = batch.task(torch.zeros(2, dtype=torch.long))
    batch.c["slew"] = torch.minimum(batch.c["slew"], (t0["uhi"] - t0["ulo"]) / 6.0)
    batch.c["rb_mode"] = torch.zeros((2, 3), dtype=torch.long)
    batch.c["rb_delay"] = torch.ones((2, 3), dtype=torch.long)

    if wired:
        wo = compile_work_order(
            batch,
            WorkOrderRecipe(wiring_modes=("all_direct",), period_ticks_choices=(1,), delay_ticks_choices=(0,), auth_event_prob=0.0, plan_steps=32),
            seed=99103,
            calm_reset=True,
        )
        batch = wo.batch
        st_ref = wo.initial_state.clone()
    else:
        st_ref = hflash_reset(batch, calm=True)
    st_aug = st_ref.clone()

    gauge = make_constant_gauge(2, 6, 3, k_band=1.0, k_slew=k_slew)
    # Choose physical moves strictly feasible under BOTH k_slew=5.0 and k_slew=0.25 (|a_sim| <= 0.20).
    a_sim_seq = [
        torch.tensor([[0.15, -0.12, 0.10], [-0.14, 0.16, -0.08]], dtype=torch.float32),
        torch.tensor([[0.10, 0.14, -0.12], [0.12, -0.10, 0.15]], dtype=torch.float32),
        torch.tensor([[-0.08, 0.09, 0.11], [-0.10, -0.12, 0.07]], dtype=torch.float32),
    ]

    prev_sim = torch.zeros((2, 3), dtype=torch.float32)
    for k, a_sim in enumerate(a_sim_seq):
        obs_r = hflash_observe(batch, st_ref, k, units="physical", unpaired=False)
        obs_a = apply_gauge_to_obs(hflash_observe(batch, st_aug, k, units="physical", unpaired=False), gauge)

        # Real physical valve positions, limits, and achieved readback are IDENTICAL!
        for fld in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_achieved"):
            assert torch.allclose(obs_a[fld], obs_r[fld], atol=1e-6)
        assert torch.allclose(obs_a["mv_slew_nom"], obs_r["mv_slew_nom"] * k_slew, atol=1e-6)
        if wired:
            assert torch.allclose(obs_a["mv_write_point_slew_nom"], obs_r["mv_write_point_slew_nom"] * k_slew, atol=1e-6)

        # Exact round-trip action translation & compute_public_write_auth_and_clip consistency!
        a_gauge = sim_action_to_gauge(a_sim, gauge)
        _, clip_g = compute_public_write_auth_and_clip(obs_a, a_gauge, device=torch.device("cpu"), unbatched=False, use_fp64=True)
        assert torch.allclose(clip_g, a_gauge, atol=1e-5), "compute_public_write_auth_and_clip MUST NOT double-scale gauge actions!"
        a_sim_back = gauge_action_to_sim(clip_g, gauge)
        assert torch.allclose(a_sim_back, a_sim, atol=1e-5)

        # Verify zero fake act_slip and exact u_ach_gap_slew scaling on tick k >= 1!
        if k > 0:
            prev_g = sim_action_to_gauge(prev_sim, gauge)
            _, mv_f_a, _, _, _, s_sgn = encode_public_obs_m2(obs_a, prev_g, dtype=torch.float64, units="physical", mv_dim=16)
            _, mv_f_r, _, _, _, _ = encode_public_obs_m2(obs_r, prev_sim, dtype=torch.float64, units="physical", mv_dim=16)
            # Zero fake slip!
            assert float(mv_f_a[..., 9].abs().max().item()) < 1e-5
            assert float(mv_f_r[..., 9].abs().max().item()) < 1e-5
            # Realized du_slew_can scaled by exact 1/k_slew!
            assert torch.allclose(mv_f_a[..., 8] * k_slew, mv_f_r[..., 8], atol=1e-5)
            # Box-normalized du_can and u_ach_gap remain 100% physically identical!
            assert torch.allclose(mv_f_a[..., 0], mv_f_r[..., 0], atol=1e-5)
            assert torch.allclose(mv_f_a[..., 1], mv_f_r[..., 1], atol=1e-5)
            assert torch.allclose(mv_f_a[..., 12], mv_f_r[..., 12], atol=1e-5)

        st_ref, _ = hflash_step(batch, st_ref, a_sim, k, calm=True, unpermute=True)
        st_aug, _ = hflash_step(batch, st_aug, a_sim_back, k, calm=True, unpermute=True)
        assert torch.allclose(st_aug.u, st_ref.u, atol=1e-5)
        assert torch.allclose(st_aug.xv, st_ref.xv, atol=1e-5)
        assert torch.allclose(st_aug.y, st_ref.y, atol=1e-5)
        prev_sim = a_sim


def test_transform_b_honest_act_slip_on_rate_cap_overcommand_and_mv_du_cmd() -> None:
    batch = PR.build(2, seed=9104, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0)
    batch.mv_perm = None
    batch.row_perm = None
    batch.c["slew"][:] = 0.05
    batch.c["rb_mode"] = torch.zeros((2, 3), dtype=torch.long)
    batch.c["rb_delay"] = torch.ones((2, 3), dtype=torch.long)
    # Unit 0: normal physical valve; Unit 1: real 3x slower valve (FAULT_SLEW_DEGRADE = 1/3)
    batch.faults = FaultSpec(
        active=torch.tensor([[False], [True]], dtype=torch.bool),
        kind=torch.tensor([[0], [FAULT_SLEW_DEGRADE]], dtype=torch.long),
        row_mask=torch.zeros((2, 1, 6), dtype=torch.bool),
        mv_mask=torch.ones((2, 1, 3), dtype=torch.bool),
        k0=torch.zeros((2, 1), dtype=torch.long),
        dur=torch.full((2, 1), 20, dtype=torch.long),
        param=torch.tensor([[1.0], [1.0 / 3.0]], dtype=torch.float32),
        flagged=torch.zeros((2, 1), dtype=torch.bool),
    )
    st = hflash_reset(batch, calm=True)
    gauge_5x = make_constant_gauge(2, 6, 3, k_band=1.0, k_slew=5.0)

    # Controller under 5x miscalibrated ruler commands:
    #   MV 0: a_gauge = +0.10 (feasible: 0.10 * 5 = +0.50 <= 1.0 -> Unit 0 moves 0.50*slew, Unit 1 moves (0.50/3)*slew!)
    #   MV 1: a_gauge = +0.60 (over-command past real physical rate cap: clip(0.60 * 5, -1, 1) = +1.0 -> Unit 0 caps at 1.0*slew!)
    a_gauge = torch.tensor([[0.10, 0.60, 0.0], [0.10, 0.60, 0.0]], dtype=torch.float32)
    a_sim = gauge_action_to_sim(a_gauge, gauge_5x)
    assert torch.allclose(a_sim[:, 0], torch.tensor([0.50, 0.50]))
    assert torch.allclose(a_sim[:, 1], torch.tensor([1.00, 1.00]))

    prev_act_g = resolve_student_prev_act_gauge(
        a_sim, a_gauge, torch.tensor([True, True]), torch.tensor([True, True]), gauge_5x
    )
    assert torch.allclose(prev_act_g, a_gauge)

    st, _ = hflash_step(batch, st, a_sim, 0, calm=True, unpermute=True)
    obs1_raw = hflash_observe(batch, st, 1, units="physical", unpaired=False)
    # Also attach explicit mv_prev_slew_nom and mv_du_cmd to verify gauge scaling on optional keys.
    obs1_raw_opt = dict(obs1_raw)
    obs1_raw_opt["mv_prev_slew_nom"] = obs1_raw["mv_slew_nom"].clone()
    obs1_raw_opt["mv_du_cmd"] = (obs1_raw["mv_pos"] - obs1_raw["mv_prev_pos"]) / obs1_raw["mv_slew_nom"].clamp_min(1e-9)
    obs1_aug = apply_gauge_to_obs(obs1_raw_opt, gauge_5x)

    _, mv_f, _, _, _, s_sgn = encode_public_obs_m2(obs1_aug, prev_act_g, dtype=torch.float64, units="physical", mv_dim=16)
    slip = mv_f[..., 9] * s_sgn
    # Unit 0, MV 0: feasible move -> ZERO slip!
    assert abs(float(slip[0, 0].item())) < 1e-5
    # Unit 0, MV 1: over-commanded 0.60, physically capped at 1.0*slew = 0.20 in 5x ruler -> honest slip = +0.40!
    assert abs(float(slip[0, 1].item()) - 0.40) < 1e-5
    # Unit 1, MV 0: real 3x slower valve delivered (0.10 / 3) -> honest slip = 0.10 * (2/3) = +0.0667!
    assert abs(float(slip[1, 0].item()) - (0.10 * 2.0 / 3.0)) < 1e-5

    # Step-response aux scaling preserves exact product `keff' * a_fut' == keff * a_fut` when unclipped.
    keff = torch.tensor([[[2.0, -3.0, 1.5]]], dtype=torch.float32)
    sprof = torch.ones((1, 1, 3, 4), dtype=torch.float32) * 2.0
    g1 = make_constant_gauge(1, 1, 3, k_band=1.0, k_slew=4.0)
    keff_g, sprof_g = scale_sr_targets_for_gauge(keff, sprof, g1)
    a_plan = torch.full((1, 3, 5), 0.4, dtype=torch.float32)
    a_plan_g = sim_action_to_gauge(a_plan, g1)
    assert torch.allclose(keff_g * a_plan_g[:, None, :, 0], keff * a_plan[:, None, :, 0], atol=1e-5)
    assert torch.allclose(sprof_g, sprof * 4.0, atol=1e-5)


# ==============================================================================
# 4. Trainer Integration: Bit-Exact Backward Compatibility & Opt-In Gauge Aug
# ==============================================================================
def test_m6_trainer_cli_defaults_and_bit_exact_backward_compat(tmp_path: Path) -> None:
    assert DEFAULT_CV_BAND_SCALE_RANGE == (0.4, 5.0)
    assert DEFAULT_MV_SLEW_SCALE_RANGE == (0.20, 6.0)
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args(["--out", str(tmp_path / "def")]))
    assert cfg_def.gauge_invariance_aug is False
    assert math.isclose(cfg_def.gauge_aug_prob, DEFAULT_GAUGE_AUG_PROB, rel_tol=1e-9)

    cfg_on = build_m6_train_config_from_args(
        ap.parse_args(["--out", str(tmp_path / "on"), "--gauge-invariance-aug", "--gauge-aug-prob", "0.5"])
    )
    assert cfg_on.gauge_invariance_aug is True
    assert math.isclose(cfg_on.gauge_aug_prob, 0.5, rel_tol=1e-9)

    # Bit-exact repeatability when gauge_invariance_aug=False (and zero effect from gauge_aug_prob when False)
    def _mk_cfg(out_sub: str, prob: float) -> M6TrainConfig:
        return M6TrainConfig(
            size="small", out_dir=str(tmp_path / out_sub), seed=6123, device="cpu", bf16=False,
            stage="phase1", phase1_iters=1, phase2_iters=0, phase1_batch_size=2,
            episode_steps=12, max_prehistory=4, updates_per_iter=1, update_micro_batch=2,
            oracle_horizon=24, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
            gauge_invariance_aug=False, gauge_aug_prob=prob,
        )

    tr_a = M6Trainer(_mk_cfg("a", 0.35), ticket_sampler=lambda i, _tc: _fast_ticket(i))
    tr_b = M6Trainer(_mk_cfg("b", 0.0), ticket_sampler=lambda i, _tc: _fast_ticket(i))
    traj_a, _ = tr_a.phase1_collect(1, p_student=0.5)
    traj_b, _ = tr_b.phase1_collect(1, p_student=0.5)
    for k in ("cv_feat", "mv_feat", "oracle_a_can", "action_mask"):
        assert torch.equal(traj_a[k], traj_b[k]), f"Bit-exact mismatch on {k} when gauge_invariance_aug=False"


def test_m6_trainer_gauge_aug_phase1_and_phase2_rloo_aac(tmp_path: Path) -> None:
    # Phase 1 with gauge_invariance_aug=True, prob=1.0, DAgger p_student=0.5, and Aux heads
    cfg_p1 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p1_aug"), seed=6124, device="cpu", bf16=False,
        stage="all", phase1_iters=1, phase2_iters=1, phase1_batch_size=2,
        episode_steps=12, max_prehistory=4, updates_per_iter=1, update_micro_batch=2,
        oracle_horizon=24, aux_coef=0.20,
        phase2_groups=2, phase2_batch_units=2, phase2_horizon=8, phase2_prefix_choices=(4,),
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        gauge_invariance_aug=True, gauge_aug_prob=1.0,
    )
    cfg_p1_off = M6TrainConfig(**{**cfg_p1.to_dict(), "out_dir": str(tmp_path / "p1_off"), "gauge_invariance_aug": False})

    tr_on = M6Trainer(
        cfg_p1,
        ticket_sampler=lambda i, _tc: _fast_ticket(i),
        phase2_ticket_sampler=lambda i, _c: _fast_ticket(i, prehistory_steps=4),
    )
    tr_off = M6Trainer(
        cfg_p1_off,
        ticket_sampler=lambda i, _tc: _fast_ticket(i),
        phase2_ticket_sampler=lambda i, _c: _fast_ticket(i, prehistory_steps=4),
    )

    # Pure oracle rollout (p_student=0.0) so physical state trajectory is identical, verifying exact target rescaling!
    traj_on, _ = tr_on.phase1_collect(1, p_student=0.0)
    traj_off, _ = tr_off.phase1_collect(1, p_student=0.0)
    g_expected = sample_gauge_aug(2, 6, 3, prob=1.0, seed=((6124 * 1000003) ^ (1 * 31337) ^ 0x47415547), device="cpu")
    assert g_expected is not None and bool(g_expected.active_u.all().item())
    assert torch.allclose(traj_on["oracle_a_can"], sim_action_to_gauge(traj_off["oracle_a_can"], g_expected), atol=1e-5)
    assert torch.allclose(
        traj_on["aux_targets"]["a_fut"].float(),
        sim_action_to_gauge(traj_off["aux_targets"]["a_fut"].float(), g_expected),
        atol=1e-2,  # half precision storage
    )
    assert not torch.allclose(traj_on["cv_feat"], traj_off["cv_feat"])
    assert not torch.allclose(traj_on["mv_feat"], traj_off["mv_feat"])

    # DAgger student rollout (p_student=0.5) + Phase 1 update
    traj_dag, _ = tr_on.phase1_collect(2, p_student=0.5)
    tr_on.recent_ring.append(traj_dag)
    upd1 = tr_on.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd1["loss_total"]) and upd1["grad_norm"] > 0.0

    # Phase 2 RLOO with gauge_invariance_aug=True
    tr_on.enter_phase2()
    r_p2, cs_p2 = tr_on.phase2_collect(0)
    assert math.isfinite(cs_p2["op_cost"])
    u_p2 = tr_on.phase2_update(r_p2, lr_now=2e-5)
    assert math.isfinite(u_p2["loss_total"])

    # Phase 2 AAC with gauge_invariance_aug=True
    cfg_aac = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_aac"), seed=6125, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_algo="aac",
        phase2_batch_units=2, phase2_horizon=8, phase2_prefix_choices=(4,),
        phase2_critic_d=64, phase2_critic_layers=1, phase2_critic_warmup=0,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        gauge_invariance_aug=True, gauge_aug_prob=1.0,
    )
    tr_aac = M6Trainer(cfg_aac, phase2_ticket_sampler=lambda i, _c: _fast_ticket(i, prehistory_steps=4))
    r_aac, cs_aac = tr_aac.phase2_collect_aac(0)
    assert math.isfinite(cs_aac["op_cost"])
    u_aac = tr_aac.phase2_update_aac(r_aac, lr_now=2e-5, p2_idx=0)
    assert math.isfinite(u_aac["loss_total"])


# ==============================================================================
# 5. Smoke & Invariant Test for `scripts/eval_invariance_adaptation.py`
# ==============================================================================
def test_eval_invariance_adaptation_smoke_hold_and_tiny_m6(tmp_path: Path) -> None:
    # A) Hold baseline scores exactly 0.0/100 everywhere with zero drift and zero adaptation delta
    rep_h = evaluate_invariance_adaptation(Hold(), steps=32, n_units=1, pre_steps=20, device="cpu")
    assert rep_h["schema"] == INV_ADAPT_SCHEMA
    assert rep_h["pure_dev_only"] is True and rep_h["frozen_eval_touched"] is False
    for vname, vr in rep_h["probe_a_invariance"]["variants"].items():
        assert vr["bench_score"] == pytest.approx(0.0, abs=1e-4), f"Hold Probe A {vname} != 0"
        assert vr["du_phys_rel_diff_pct"] == pytest.approx(0.0, abs=1e-6)
    for pname, pr in rep_h["probe_b_adaptation"].items():
        assert pr["bench_score"] == pytest.approx(0.0, abs=1e-4), f"Hold Probe B {pname} != 0"
        assert pr["oracle_loss"] < pr["hold_loss"], f"{pname}: oracle_loss >= hold_loss ({pr['oracle_loss']} vs {pr['hold_loss']})"
        assert pr["adaptation_du_phys_mean"] == pytest.approx(0.0, abs=1e-9)
        assert pr["handover_u_diff_max"] < 1e-4, f"{pname}: handover u mismatch {pr['handover_u_diff_max']}"
        assert pr["history_signal_delta"] > 1e-4, f"{pname}: history signal delta not visible!"
        assert pr["oracle_adaptation_du_phys_mean"] > 1e-5, f"{pname}: oracle did not adapt!"

    # B) Tiny M6Policy smoke test: unit_affine MUST be exact invariant (< 0.05% du diff & < 0.05 score drift!)
    pol = _tiny_m6_policy(705)
    rep_m6 = evaluate_invariance_adaptation(pol, steps=32, n_units=1, pre_steps=20, device="cpu")
    # Strict JSON serializability (zero NaN/Inf)
    encoded = json.dumps(rep_m6, allow_nan=False)
    assert INV_ADAPT_SCHEMA in encoded
    assert "Probe A" in format_invariance_adaptation_report(rep_m6)

    aff = rep_m6["probe_a_invariance"]["variants"]["unit_affine"]
    assert aff["du_phys_rel_diff_pct"] < 0.05, f"M6Policy broke affine unit invariance: {aff}"
    assert aff["abs_score_drift"] < 0.05, f"M6Policy affine score drift too large: {aff}"
    assert math.isfinite(rep_m6["probe_a_invariance"]["variants"]["slew_nom_5x"]["bench_score"])
    assert math.isfinite(rep_m6["probe_b_adaptation"]["real_slower_valve"]["bench_score"])
    assert math.isfinite(rep_m6["probe_b_adaptation"]["real_inner_lag"]["bench_score"])

    # C) CLI `--ckpt` & `--json-out` round-trip with saved deploy-only M6Policy checkpoint
    ckpt_p = tmp_path / "tiny_actor.pt"
    out_p = tmp_path / "inv_adapt.json"
    pol.save_deploy_checkpoint(ckpt_p, checkpoint_step=1)
    rc = eval_inv_adapt_main(["--ckpt", str(ckpt_p), "--steps", "24", "--n-units", "1", "--pre-steps", "16", "--json-out", str(out_p), "--quiet"])
    assert rc == 0 and out_p.is_file()
    cli_rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert cli_rep["schema"] == INV_ADAPT_SCHEMA and cli_rep["controller"]["type"] == "m6"
    assert cli_rep["probe_a_invariance"]["variants"]["unit_affine"]["du_phys_rel_diff_pct"] < 0.05

    # D) Privileged controllers MUST be rejected
    class _FakePriv:
        PRIVILEGED = True

    with pytest.raises(PermissionError):
        evaluate_invariance_adaptation(_FakePriv(), steps=16, n_units=1, pre_steps=12, device="cpu")
