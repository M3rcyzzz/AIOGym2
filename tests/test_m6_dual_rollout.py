"""Comprehensive CPU tests for Outcome-Verified Closed-Loop Dual-Rollout Winner-Guided Training (AIO M.6.2).

Verifies:
  1. Default-OFF bit-exact parity (`phase1_dual_rollout=False` across 2 Phase-1 steps -> bit-exact
     `traj`, `loss_pi`, `grad_norm`, weights, zero `dual_*` keys, untouched batch size & Hold check).
  2. Exact CRN identity (`0::2` vs `1::2` with identical actions on `hflash_linear`, `wired`,
     `unpaired` -> `max(|J_stu - J_tea|) == 0.0` and identical trips).
  3. 4-regime outcome & safety-dominance math (`compute_dual_outcomes_and_weights`): scale invariance
     (`1x` vs `100x`), strict safety dominance, zero bad-teacher weight when Student Wins, zero BC
     when Both Trip, continuous monotonicity `w_min..w_max`, `B_dual <= B_out <= 2*B_dual <= B`.
  4. Exact `box_v2` + `clean_v2` + `gauge_invariance_aug` (and `slew_v1` + gauge) target coordinate
     alignment for BOTH Student-Win self-anchor (`a_can == ora` -> `l_pi ~ 0`) AND Teacher-Win DAgger
     (exact `OmniPlan.forward_seq` target parity & `wcl_bm` masking on `stu_dagger` rows).
  5. End-to-end `M6Trainer` smoke tests covering `omniplan`, `omni_wcl` (`whole_unit=True/False`),
     `oracle` (paired & unpaired `t_fork > 0`), `priv_teacher` (with & without RMA), `box_v2` +
     `clean_v2` + `selective_graph` + `softmax_sink` + `gauge_aug`, `base_denom` quiet-weight
     invariance, regret-weighted `recent_ring`, combined `dual_rollout + paired_recovery`, and CLI.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m2_net import AIOM2Controller
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.dual_rollout import (
    DualRolloutSelection,
    compute_dual_outcomes_and_weights,
    pack_dual_trajectory,
)
from aio.m6.gauge_aug import make_constant_gauge
from aio.m6.privileged import M6PrivConfig, M6PrivTeacher
import aio.m6.trainer as m6_tr
from aio.m6.trainer import BLIND_START, M6TrainConfig, M6Trainer, _step_cost
from hflash.core.step import observe as hflash_observe, step as hflash_step
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_omni_wcl_outer_pi import _build_mixed_wired_4u, _tiny_omni, _wired_ticket
from tests.test_wired_linear import _make_smooth_linear_wired_batch


def _linear_ticket(
    iter_idx: int = 0,
    *,
    batch_size: int = 4,
    prehistory_steps: int = 4,
    prior_mode: str = "full",
    quiet: bool = False,
    wired: bool = False,
    family: str = "standard_v2",
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family=str(family),
        shape="12x5",
        dims=(6, 3, 1, 1),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode="prbs" if prior_mode == "none" else "pi",
        quiet=bool(quiet),
        use_work_order=bool(wired),
        batch_size=int(batch_size),
        env_seed=950_100 + int(iter_idx) * 17,
        wo_seed=950_200 + int(iter_idx) * 17,
        search_seed=950_300 + int(iter_idx) * 17,
    )


def _build_linear_err_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    b, st, meta = build_batch_for_search_ticket(tkt, steps=steps, device=device)
    st = st.clone()
    st.yt[:, 0] = st.yt[:, 0] - 2.0
    st.y[:, 0] = st.yt[:, 0]
    st.yt[:, 1] = st.yt[:, 1] + 1.8
    st.y[:, 1] = st.yt[:, 1]
    return b, st, meta


def _build_wired_n_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    """Build `tkt.batch_size` mixed wired units (MV 0,1 = outer_pi_sp, MV 2 = direct) respecting `tkt.batch_size`."""
    wb4, st4, meta = _build_mixed_wired_4u(tkt, steps=steps, device=device)
    n_req = max(1, int(tkt.batch_size))
    idx = torch.arange(n_req, dtype=torch.long) % wb4.n
    return wb4.select_units(idx), st4.select_units(idx), meta


def _base_cfg(out_dir: Path, **overrides: Any) -> M6TrainConfig:
    kw: dict[str, Any] = dict(
        size="small",
        out_dir=str(out_dir),
        seed=7401,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="oracle",
        aux_coef=0.20,
        exec_noise_std=0.05,
        exec_noise_prob=0.35,
        phase1_iters=2,
        phase1_batch_size=4,
        episode_steps=8,
        max_prehistory=40,
        updates_per_iter=2,
        update_micro_batch=4,
        oracle_horizon=24,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    kw.update(overrides)
    return M6TrainConfig(**kw)


def _tiny_priv_teacher(obs_version: str = "m2_legacy", seed: int = 8401) -> M6PrivTeacher:
    torch.manual_seed(seed)
    mf = 20 if obs_version == "clean_v2" else 16
    pcfg = M6PrivConfig(d_ch=32, d_edge=16, n_layers=1, n_heads=2, d_z=16, d_z_edge=8, mf_dim=mf)
    return M6PrivTeacher(pcfg).eval()


# ==============================================================================
# 1. Config Validation, CLI Flags & Default-OFF Bit-Exact Parity
# ==============================================================================
def test_cli_and_config_validation(tmp_path: Path) -> None:
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.phase1_dual_rollout is False
    assert cfg_def.phase1_dual_w_min == pytest.approx(0.15)
    assert cfg_def.phase1_dual_w_max == pytest.approx(3.0)
    assert cfg_def.phase1_dual_self_anchor == pytest.approx(0.15)
    assert cfg_def.phase1_dual_dagger_mult == pytest.approx(0.50)

    cfg_on = build_m6_train_config_from_args(
        ap.parse_args([
            "--phase1-dual-rollout",
            "--phase1-dual-w-min", "0.20",
            "--phase1-dual-w-max", "2.50",
            "--phase1-dual-self-anchor", "0.10",
            "--phase1-dual-dagger-mult", "0.40",
        ])
    )
    assert cfg_on.phase1_dual_rollout is True
    assert cfg_on.phase1_dual_w_min == pytest.approx(0.20)
    assert cfg_on.phase1_dual_w_max == pytest.approx(2.50)
    assert cfg_on.phase1_dual_self_anchor == pytest.approx(0.10)
    assert cfg_on.phase1_dual_dagger_mult == pytest.approx(0.40)

    cfg_off = build_m6_train_config_from_args(ap.parse_args(["--no-phase1-dual-rollout"]))
    assert cfg_off.phase1_dual_rollout is False

    for bad_kw in (
        dict(phase1_dual_w_min=-0.1),
        dict(phase1_dual_w_max=0.10, phase1_dual_w_min=0.20),
        dict(phase1_dual_self_anchor=-0.01),
        dict(phase1_dual_dagger_mult=float("nan")),
        dict(phase1_dual_w_max=float("inf")),
    ):
        with pytest.raises(ValueError):
            _base_cfg(tmp_path / "bad", **bad_kw)


@pytest.mark.parametrize("teacher", ["oracle", "omniplan"])
def test_default_off_bit_exact_parity_two_phase1_steps(tmp_path: Path, teacher: str) -> None:
    """`phase1_dual_rollout=False` stays 100% bit-exact across 2 Phase-1 collect+update steps."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # Eliminate multi-thread CPU OpenMP 1-ULP backward reduction jitter
    try:
        omni = _tiny_omni(8111) if teacher == "omniplan" else None
        t_kw: dict[str, Any] = (
            dict(phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>")
            if teacher == "omniplan"
            else dict(phase1_teacher="oracle")
        )
        sampler = lambda i, _c: _linear_ticket(i, batch_size=4, prehistory_steps=4)  # noqa: E731

        tr_base = M6Trainer(
            _base_cfg(tmp_path / f"base_{teacher}", **t_kw),
            ticket_sampler=sampler, batch_builder=_build_linear_err_batch, phase1_teacher_policy=omni,
        )
        tr_off = M6Trainer(
            _base_cfg(tmp_path / f"off_{teacher}", phase1_dual_rollout=False, **t_kw),
            ticket_sampler=sampler, batch_builder=_build_linear_err_batch, phase1_teacher_policy=omni,
        )

        for step in (1, 2):
            p_stu = 0.0 if step == 1 else 0.5
            traj_a, cs_a = tr_base.phase1_collect(step, p_student=p_stu)
            traj_b, cs_b = tr_off.phase1_collect(step, p_student=p_stu)
            assert traj_b["cv_feat"].shape[0] == 4, "Default OFF must not halve batch size"
            assert "unit_w" not in traj_b and "regret_score" not in traj_b and "plan_mask" not in traj_b
            assert not any(k.startswith("dual_") for k in cs_b)
            assert math.isfinite(cs_b["tbh"]), "Default OFF must keep st_handoff Hold check"
            for k in ("cv_feat", "mv_feat", "oracle_a_can", "action_mask", "alive_ctrl", "dir_known"):
                assert torch.equal(traj_a[k], traj_b[k]), f"Bit-exact mismatch on {k} at step {step}"
            for k in traj_a["aux_targets"]:
                assert torch.equal(traj_a["aux_targets"][k], traj_b["aux_targets"][k])

            tr_base.recent_ring.append(traj_a)
            tr_off.recent_ring.append(traj_b)
            us_a = tr_base.phase1_update(1e-4)
            us_b = tr_off.phase1_update(1e-4)
            assert us_a["loss_pi"] == us_b["loss_pi"]
            assert us_a["loss_total"] == us_b["loss_total"]
            assert us_a["grad_norm"] == us_b["grad_norm"]

        for (na, pa), (nb, pb) in zip(tr_base.policy.named_parameters(), tr_off.policy.named_parameters()):
            assert na == nb and torch.equal(pa, pb), f"Weight drift on {na}"
        for (na, pa), (nb, pb) in zip(tr_base.ema_policy.named_parameters(), tr_off.ema_policy.named_parameters()):
            assert na == nb and torch.equal(pa, pb), f"EMA drift on {na}"
    finally:
        torch.set_num_threads(prev_threads)


# ==============================================================================
# 2. Exact CRN Identity (0::2 vs 1::2 with Identical Actions)
# ==============================================================================
@pytest.mark.parametrize("kind", ["hflash_linear", "wired", "unpaired"])
def test_exact_crn_identity_student_vs_teacher_branches(kind: str) -> None:
    """Identical actions on forked `0::2` and `1::2` yield `max(|J_stu - J_tea|) == 0.0` & identical trips."""
    dev = torch.device("cpu")
    unpaired = kind == "unpaired"
    if kind == "wired":
        batch, state = _make_smooth_linear_wired_batch(seed=9601, dtype=torch.float32, permute_slots=True)
    else:
        tkt = _linear_ticket(0, batch_size=3, prehistory_steps=4, prior_mode=("none" if unpaired else "full"))
        batch, state, _ = _build_linear_err_batch(tkt, steps=16, device=dev)

    b_dual, m_dim = int(batch.n), int(batch.nmv)
    gen = torch.Generator(device="cpu").manual_seed(12345)

    # Shared prehistory
    for k in range(4):
        obs_p = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
        a_p = (0.3 * torch.randn((b_dual, m_dim), generator=gen)).clamp(-1.0, 1.0)
        _, clip_p = compute_public_write_auth_and_clip(obs_p, a_p, device=dev, unbatched=False, use_fp64=True)
        state, _ = hflash_step(batch, state, clip_p.to(batch.dtype), k, guard_mode="adaptive_fast", calm=False, unpermute=True)

    # Exact CRN fork B_dual -> 2 * B_dual
    rep_idx = torch.arange(b_dual, dtype=torch.long).repeat_interleave(2)
    batch_2, state_2 = batch.select_units(rep_idx), state.select_units(rep_idx)

    c_stu_l, c_tea_l = [], []
    trip_s = (state_2.fail | state_2.tripped).bool()[0::2]
    trip_t = (state_2.fail | state_2.tripped).bool()[1::2]
    for t_i in range(12):
        k_sim = 4 + t_i
        obs_2 = hflash_observe(batch_2, state_2, k_sim, units="normalized", unpaired=unpaired)
        for ok, ov in obs_2.items():
            if isinstance(ov, torch.Tensor) and ov.ndim >= 1 and ov.shape[0] == 2 * b_dual:
                assert torch.equal(ov[0::2], ov[1::2]), f"Obs divergence on {ok} at step {t_i}"
        alive_pre = (~(state_2.fail | state_2.tripped)).bool()
        a_half = (0.4 * torch.randn((b_dual, m_dim), generator=gen)).clamp(-1.0, 1.0)
        a_2 = a_half.repeat_interleave(2, dim=0)
        _, clip_2 = compute_public_write_auth_and_clip(obs_2, a_2, device=dev, unbatched=False, use_fp64=True)
        state_2, out_2 = hflash_step(batch_2, state_2, (clip_2 * alive_pre[:, None].float()).to(batch_2.dtype), k_sim, guard_mode="adaptive_fast", calm=False, unpermute=True)
        ct_2, evt_2 = _step_cost(out_2, dev, extra_dead=~alive_pre)
        c_stu_l.append(ct_2[0::2])
        c_tea_l.append(ct_2[1::2])
        trip_s = trip_s | (~alive_pre[0::2]) | evt_2[0::2]
        trip_t = trip_t | (~alive_pre[1::2]) | evt_2[1::2]

    costs_stu, costs_tea = torch.stack(c_stu_l, dim=1), torch.stack(c_tea_l, dim=1)
    assert float((costs_stu.mean(dim=1) - costs_tea.mean(dim=1)).abs().max().item()) == 0.0
    assert torch.equal(trip_s, trip_t)
    sel = compute_dual_outcomes_and_weights(costs_stu, costs_tea, trip_s, trip_t, use_omni=True)
    assert float(sel.delta_rel.abs().max().item()) == 0.0
    if not bool(trip_s.any().item()):
        assert sel.telemetry["dual_tie_rate"] == pytest.approx(1.0)
        assert torch.allclose(sel.unit_w, torch.full_like(sel.unit_w, 0.15))


def test_end_to_end_crn_identity_through_m6trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When teacher and student execute identical zero actions inside `M6Trainer(phase1_dual_rollout=True)`,
    CRN fork guarantees `dual_op_stu == dual_op_tea`, `dual_tie_rate == 1.0`, `dual_mean_regret == 0.0`."""
    omni = _tiny_omni(8299)
    monkeypatch.setattr(AIOM2Controller, "act", lambda self_ctl, obs: torch.zeros_like(obs["mv_mask"], dtype=torch.float32))
    cfg = _base_cfg(
        tmp_path / "crn_e2e",
        phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        phase1_dual_rollout=True, phase1_batch_size=4, episode_steps=8, aux_coef=0.0,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    with torch.no_grad():
        tr.policy.mu_head[3].weight.zero_()
        if tr.policy.mu_head[3].bias is not None:
            tr.policy.mu_head[3].bias.zero_()
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["dual_op_stu"] == pytest.approx(cs["dual_op_tea"], abs=0.0)
    assert cs["dual_trip_stu"] == cs["dual_trip_tea"]
    assert cs["dual_mean_regret"] == pytest.approx(0.0, abs=0.0)
    assert cs["dual_tie_rate"] == pytest.approx(1.0)
    assert torch.allclose(traj["unit_w"], torch.full_like(traj["unit_w"], 0.15))


# ==============================================================================
# 3. 4-Regime Outcome Verification, Scale Invariance & Safety Dominance Math
# ==============================================================================
def test_compute_dual_outcomes_four_regimes_safety_and_scale_invariance() -> None:
    # 6 units covering ALL regimes:
    #   u=0: Teacher wins big (J_stu=10, J_tea=2 -> delta_rel=+0.8 > 0.05) -> T[0] + S[0] DAgger (when use_omni)
    #   u=1: Teacher wins tiny (J_stu=10.2, J_tea=10.0 -> delta_rel=+0.0196 <= 0.05) -> T[1] ONLY
    #   u=2: Student wins safe (J_stu=3, J_tea=9 -> delta_rel=-0.667) -> S[2] ONLY (T[2] DROPPED!)
    #   u=3: Exact safe tie (J_stu=4, J_tea=4 -> delta_rel=0.0) -> T[3] ONLY at w_min
    #   u=4: Both tripped -> S[4] ONLY at w=0.0, is_both_trip=True
    #   u=5: Safety dominance (tea_safe, stu_tripped, even with tiny J_stu) -> delta_rel=+1.0, w_T=w_max
    #   u=6: Safety dominance (stu_safe, tea_tripped, even with tiny J_tea) -> delta_rel=-1.0, S[6] ONLY
    costs_stu = torch.tensor([
        [10.0, 10.0],
        [10.2, 10.2],
        [3.0, 3.0],
        [4.0, 4.0],
        [500.0, 500.0],
        [1.0, 1.0],
        [99.0, 99.0],
    ], dtype=torch.float32)
    costs_tea = torch.tensor([
        [2.0, 2.0],
        [10.0, 10.0],
        [9.0, 9.0],
        [4.0, 4.0],
        [500.0, 500.0],
        [50.0, 50.0],
        [1.0, 1.0],
    ], dtype=torch.float32)
    trip_stu = torch.tensor([False, False, False, False, True, True, False])
    trip_tea = torch.tensor([False, False, False, False, True, False, True])

    sel_omni = compute_dual_outcomes_and_weights(
        costs_stu, costs_tea, trip_stu, trip_tea,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05, eps_j=0.05, use_omni=True,
    )
    assert isinstance(sel_omni, DualRolloutSelection)
    # Expected rows: u=0 -> (0=S_dag, 1=T); u=1 -> (3=T); u=2 -> (4=S_win); u=3 -> (7=T_tie);
    #                u=4 -> (8=S_both_trip); u=5 -> (10=S_dag, 11=T_max); u=6 -> (12=S_win)
    assert sel_omni.keep_rows.tolist() == [0, 1, 3, 4, 7, 8, 10, 11, 12]
    assert 5 not in sel_omni.keep_rows.tolist(), "Losing teacher T[2] MUST be dropped!"
    assert 13 not in sel_omni.keep_rows.tolist(), "Tripped teacher T[6] MUST be dropped!"
    assert 9 not in sel_omni.keep_rows.tolist(), "Both-trip teacher T[4] MUST be dropped!"
    assert sel_omni.is_stu_dagger.tolist() == [True, False, False, False, False, False, True, False, False]
    assert sel_omni.is_stu_win.tolist() == [False, False, False, True, False, False, False, False, True]
    assert sel_omni.is_both_trip.tolist() == [False, False, False, False, False, True, False, False, False]

    # Exact weight checks
    w_t0 = 0.15 + (3.0 - 0.15) * 0.8
    w_t1 = 0.15 + (3.0 - 0.15) * (0.2 / 10.2)
    exp_w = [0.50 * w_t0, w_t0, w_t1, 0.15, 0.15, 0.0, 0.50 * 3.0, 3.0, 0.15]
    assert torch.allclose(sel_omni.unit_w, torch.tensor(exp_w), atol=1e-6)
    assert sel_omni.delta_rel[5].item() == pytest.approx(1.0)
    assert sel_omni.delta_rel[6].item() == pytest.approx(-1.0)

    # Non-omni (`use_omni=False`) -> ZERO DAgger rows
    sel_ora = compute_dual_outcomes_and_weights(
        costs_stu, costs_tea, trip_stu, trip_tea,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05, eps_j=0.05, use_omni=False,
    )
    assert not bool(sel_ora.is_stu_dagger.any().item())
    assert sel_ora.keep_rows.tolist() == [1, 3, 4, 7, 8, 11, 12]

    # Scale invariance: 1x vs 100x on safe costs (well above eps_j)
    sel_100x = compute_dual_outcomes_and_weights(
        costs_stu * 100.0, costs_tea * 100.0, trip_stu, trip_tea,
        w_min=0.15, w_max=3.0, self_anchor=0.15, dagger_mult=0.50, dagger_delta_min=0.05, eps_j=0.05, use_omni=True,
    )
    assert torch.equal(sel_omni.keep_rows, sel_100x.keep_rows)
    assert torch.allclose(sel_omni.delta_rel, sel_100x.delta_rel, atol=1e-6)
    assert torch.allclose(sel_omni.unit_w, sel_100x.unit_w, atol=1e-6)

    # Monotonicity sweep on Teacher-Win delta_rel in [0, 1]
    j_t = torch.ones((10, 4))
    j_s = torch.linspace(1.0, 20.0, 10)[:, None].expand(10, 4)
    sel_mono = compute_dual_outcomes_and_weights(
        j_s, j_t, torch.zeros(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool), use_omni=False,
    )
    assert (sel_mono.unit_w[1:] > sel_mono.unit_w[:-1]).all()
    assert sel_mono.unit_w[0].item() == pytest.approx(0.15)
    assert sel_mono.unit_w[-1].item() <= 3.0

    # Fuzz invariant: B_dual <= B_out <= 2 * B_dual across 100 random batches
    g = torch.Generator().manual_seed(77)
    for b_d in (1, 2, 5, 16):
        cs = torch.rand((b_d, 8), generator=g) * 20.0
        ct = torch.rand((b_d, 8), generator=g) * 20.0
        ts = torch.rand(b_d, generator=g) < 0.25
        tt = torch.rand(b_d, generator=g) < 0.25
        s = compute_dual_outcomes_and_weights(cs, ct, ts, tt, use_omni=True)
        assert b_d <= int(s.keep_rows.numel()) <= 2 * b_d
        assert s.telemetry["dual_b_out"] == int(s.keep_rows.numel())
        assert torch.isfinite(s.unit_w).all() and (s.unit_w >= 0.0).all()

    # Empty post-fork horizon (H=0) works cleanly
    s0 = compute_dual_outcomes_and_weights(
        torch.zeros((3, 0)), torch.zeros((3, 0)),
        torch.tensor([False, True, False]), torch.tensor([False, True, False]),
    )
    assert s0.keep_rows.tolist() == [1, 2, 5]
    assert s0.unit_w.tolist() == pytest.approx([0.15, 0.0, 0.15])


# ==============================================================================
# 4. Exact Coordinate Alignment: box_v2 + clean_v2 + gauge_aug (Student-Win & DAgger)
# ==============================================================================
@pytest.mark.parametrize(
    "obs_v,act_s,gauge_mode",
    [
        ("clean_v2", "box_v2", "random"),
        ("m2_legacy", "slew_v1", "const"),
        ("m2_legacy", "slew_v1", "off"),
    ],
)
def test_student_win_self_anchor_exact_target_coordinate_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, obs_v: str, act_s: str, gauge_mode: str
) -> None:
    """On Student-Win rows under `box_v2 + clean_v2 + gauge_aug` (arbitrary `k_slew in [0.2, 6.0]`)
    and `slew_v1` (with/without gauge), detached realized student target equals
    `policy.forward_seq()['a_can']` -> `l_pi ~ 0`!
    """
    # Use a terrible teacher that pushes wrong way / high cost so Student ALWAYS wins on all units!
    omni = _tiny_omni(8201)

    def _bad_teacher_act(self_ctl: AIOM2Controller, obs: Any) -> torch.Tensor:
        mm = obs["mv_mask"]
        return torch.ones_like(mm, dtype=torch.float32) * 0.99

    monkeypatch.setattr(AIOM2Controller, "act", _bad_teacher_act)

    # Ensure outcomes force Student-Win on EVERY unit cleanly
    orig_fn = m6_tr.compute_dual_outcomes_and_weights

    def _force_stu_win(cs: torch.Tensor, ct: torch.Tensor, ts: torch.Tensor, tt: torch.Tensor, **kw: Any) -> DualRolloutSelection:
        return orig_fn(
            torch.ones_like(cs), torch.full_like(ct, 10.0),
            torch.zeros_like(ts), torch.zeros_like(tt), **kw,
        )

    monkeypatch.setattr(m6_tr, "compute_dual_outcomes_and_weights", _force_stu_win)
    if gauge_mode == "const":
        monkeypatch.setattr(
            m6_tr,
            "sample_gauge_aug",
            lambda b, c, m, **kw: make_constant_gauge(b, c, m, k_band=2.2, k_slew=1.5, device=kw.get("device", "cpu")),
        )

    gauge_on = gauge_mode != "off"
    cfg = _base_cfg(
        tmp_path / f"align_{obs_v}_{act_s}_{gauge_mode}",
        obs_version=obs_v, action_space=act_s,
        gauge_invariance_aug=gauge_on, gauge_aug_prob=(1.0 if gauge_on else 0.0),
        phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        phase1_dual_rollout=True, phase1_dual_self_anchor=0.25, phase1_dual_dagger_mult=0.50,
        phase1_batch_size=4, episode_steps=6, aux_coef=0.20,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    # Keep student moves small & unclipped inside valve box so realized == commanded
    with torch.no_grad():
        tr.policy.mu_head[3].weight.mul_(0.05)
        if tr.policy.mu_head[3].bias is not None:
            tr.policy.mu_head[3].bias.zero_()

    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["dual_stu_win_rate"] == pytest.approx(1.0)
    assert cs["dual_b_out"] == 2  # B_dual = 4 // 2 = 2, only S[u] kept!
    assert torch.allclose(traj["unit_w"], torch.full((2,), 0.25))

    pre = int(traj["pre_steps"])
    seq_in = tuple(traj[k] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
    tr.policy.eval()
    with torch.no_grad():
        out = tr.policy.forward_seq(*seq_in)
    a_can = out["a_can"][:, pre:].float()
    ora = traj["oracle_a_can"].float()
    am = traj["action_mask"]
    assert bool(am.any().item()), "Expected active supervised ports on self-anchored Student-Win rows"
    max_err = float((a_can - ora).abs()[am].max().item())
    assert max_err < 1e-4, f"Target coordinate mismatch ({obs_v}/{act_s}/{gauge_mode}): max_err={max_err}"
    l_pi = float((F.smooth_l1_loss(a_can, ora, beta=0.03, reduction="none") * am.float()).sum().item() / am.float().sum().clamp_min(1.0).item())
    assert l_pi < 1e-7, f"Self-anchored l_pi should be ~0, got {l_pi}"

    # Verify self_anchor == 0.0 masks action_mask=False (pure aux-only!)
    tr.cfg.phase1_dual_self_anchor = 0.0
    traj_zero, _ = tr.phase1_collect(1, p_student=0.0)
    assert not bool(traj_zero["action_mask"].any().item()), "self_anchor=0 must zero action_mask on stu_win rows"
    assert torch.allclose(traj_zero["unit_w"], torch.zeros_like(traj_zero["unit_w"]))
    assert torch.isfinite(traj_zero["aux_targets"]["keff"].float()).all()


def test_teacher_win_dagger_box_v2_gauge_and_wcl_bm_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Teacher-Win DAgger rows under `omni_wcl_outer_pi=True` + `box_v2` + `clean_v2` + `gauge_aug`:
    - BOTH `S[u]` (`stu_dagger`) and `T[u]` (`tea_win`) rows are emitted (`B_out == 2 * B_dual`),
    - `wcl_bm` (`outer_pi_sp`) ports are masked `False` on `stu_dagger` rows while direct MV 2 is `True`,
    - Direct MV 2 targets on `stu_dagger` rows are finite `box_v2` `y`-space values in `[-1, 1]`,
    - WCL-Oracle is queried ONLY on `B_dual` units for Branch T (not `2 * B_dual`)!
    """
    orig_fn = m6_tr.compute_dual_outcomes_and_weights

    def _force_tea_win(cs: torch.Tensor, ct: torch.Tensor, ts: torch.Tensor, tt: torch.Tensor, **kw: Any) -> DualRolloutSelection:
        return orig_fn(
            torch.full_like(cs, 10.0), torch.full_like(ct, 2.0),
            torch.zeros_like(ts), torch.zeros_like(tt), **kw,
        )

    monkeypatch.setattr(m6_tr, "compute_dual_outcomes_and_weights", _force_tea_win)

    orig_ora = m6_tr.AdaptiveCausalOracleM2
    query_batch_sizes: list[int] = []

    class _SpyOracle(orig_ora):
        def query(self, batch: Any, *args: Any, **kwargs: Any) -> Any:
            query_batch_sizes.append(int(batch.n))
            return super().query(batch, *args, **kwargs)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyOracle)

    omni = _tiny_omni(8202)
    cfg = _base_cfg(
        tmp_path / "dag_wcl_box",
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink", selective_graph=True,
        gauge_invariance_aug=True, gauge_aug_prob=1.0,
        phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        omni_wcl_outer_pi=True, omni_wcl_whole_unit=False,
        phase1_dual_rollout=True, phase1_dual_w_min=0.15, phase1_dual_w_max=3.0, phase1_dual_dagger_mult=0.50,
        phase1_batch_size=4, episode_steps=6, aux_coef=0.20,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, batch_size=c.batch_size),
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)

    # B_dual = 4 // 2 = 2 -> all units Teacher Win with delta_rel=0.8 > 0.05 -> B_out = 4 (0=S_dag, 1=T, 2=S_dag, 3=T)
    assert cs["dual_b_out"] == 4
    assert cs["dual_tea_win_rate"] == pytest.approx(1.0)
    assert all(n == 2 for n in query_batch_sizes) and len(query_batch_sizes) == 6, (
        f"Expected WCL-Oracle queried ONLY on B_dual=2 Branch T units, got {query_batch_sizes}"
    )

    # Check wcl_bm masking on stu_dagger rows (0::2): MV 0,1 = outer_pi_sp MUST be False, direct MV 2 MUST be True!
    outer_pi = traj["outer_pi_bm"]
    assert bool(outer_pi[:, 0].all().item()) and bool(outer_pi[:, 1].all().item()) and not bool(outer_pi[:, 2].any().item())
    dag_am = traj["action_mask"][0::2]
    assert not bool(dag_am[:, :, 0].any().item()), "wcl_bm port 0 MUST be masked False on stu_dagger rows!"
    assert not bool(dag_am[:, :, 1].any().item()), "wcl_bm port 1 MUST be masked False on stu_dagger rows!"
    assert bool(dag_am[:, :, 2].any().item()), "Direct port 2 MUST stay active on stu_dagger rows!"
    # Teacher rows (1::2) keep outer_pi_sp supervision!
    tea_am = traj["action_mask"][1::2]
    assert bool(tea_am[:, :, 0].any().item()), "Teacher row must keep WCL outer_pi_sp supervision!"
    # Targets in valid box_v2 y-space [-1, 1] and weights match dagger_mult * w_T on 0::2
    assert torch.isfinite(traj["oracle_a_can"]).all()
    assert float(traj["oracle_a_can"].abs().max().item()) <= 1.0 + 1e-6
    assert torch.allclose(traj["unit_w"][0::2], 0.50 * traj["unit_w"][1::2], atol=1e-6)
    # Compare direct MV 2 DAgger targets against an identical non-dual p_student=1.0 OmniPlan collect (exact box_v2 coordinate match!)
    tr_ref_dag = M6Trainer(
        _base_cfg(
            tmp_path / "dag_wcl_box_ref",
            obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink", selective_graph=True,
            gauge_invariance_aug=True, gauge_aug_prob=1.0,
            phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
            omni_wcl_outer_pi=True, omni_wcl_whole_unit=False,
            phase1_dual_rollout=False, phase1_batch_size=2, episode_steps=6, aux_coef=0.20,
        ),
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, batch_size=2),
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    traj_ref_dag, _ = tr_ref_dag.phase1_collect(1, p_student=1.0)
    assert torch.allclose(traj["oracle_a_can"][0::2, :, 2], traj_ref_dag["oracle_a_can"][:, :, 2], atol=1e-5), (
        "Teacher-Win DAgger box_v2 target on direct MV 2 must match reference OmniPlan.forward_seq target!"
    )

    # Verify update step succeeds with selective_graph + softmax_sink + aux + unit_w
    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["loss_pi"]) and math.isfinite(us["grad_norm"])
    assert us["sel_bce"] is not None and math.isfinite(us["sel_bce"])


# ==============================================================================
# 5. End-to-End M6Trainer Smoke Tests Across All Teachers & Features
# ==============================================================================
def test_end_to_end_omni_wcl_whole_unit_dual_rollout(tmp_path: Path) -> None:
    """`omni_wcl_whole_unit=True` on all-wired batch runs cleanly with zero OmniPlan calls."""
    omni = _tiny_omni(8203)
    cfg = _base_cfg(
        tmp_path / "whole_unit",
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink", selective_graph=True,
        phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        omni_wcl_outer_pi=True, omni_wcl_whole_unit=True,
        phase1_dual_rollout=True, phase1_batch_size=4, episode_steps=6, aux_coef=0.20,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, batch_size=c.batch_size),
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert 2 <= cs["dual_b_out"] <= 4
    assert torch.isfinite(traj["oracle_a_can"]).all()
    assert "aux_trusted_mask" in traj and torch.isfinite(traj["aux_targets"]["keff"].float()).all()
    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])


@pytest.mark.parametrize("prior_mode,pre_steps,ep_steps", [("full", 4, 8), ("none", 36, 10), ("none", 2, 6)])
def test_end_to_end_oracle_dual_rollout_paired_and_unpaired(
    tmp_path: Path, prior_mode: str, pre_steps: int, ep_steps: int
) -> None:
    """`oracle` teacher works across paired (`t_fork=0`), unpaired (`t_fork=4`), and short blind (`t_fork >= t_ctrl`)."""
    cfg = _base_cfg(
        tmp_path / f"ora_{prior_mode}_{pre_steps}",
        phase1_teacher="oracle", phase1_dual_rollout=True,
        obs_version="clean_v2", action_space="box_v2", gauge_invariance_aug=True, gauge_aug_prob=1.0,
        phase1_batch_size=4, episode_steps=ep_steps, aux_coef=0.20,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=pre_steps, prior_mode=prior_mode),
        batch_builder=_build_linear_err_batch,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert 2 <= cs["dual_b_out"] <= 2  # oracle never emits DAgger rows -> B_out == B_dual == 2
    assert "plan_mask" in traj
    if prior_mode == "none" and pre_steps < BLIND_START:
        t_fork = min(BLIND_START - pre_steps, ep_steps)
        assert not bool(traj["action_mask"][:, :t_fork, :].any().item()), "Pre-BLIND_START ticks must be masked False"
    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])


@pytest.mark.parametrize("rma_coef", [0.0, 0.1])
def test_end_to_end_priv_teacher_dual_rollout(tmp_path: Path, rma_coef: float) -> None:
    """`priv_teacher` works cleanly in dual rollout with and without RMA latent alignment."""
    pt = _tiny_priv_teacher(obs_version="clean_v2", seed=8402)
    cfg = _base_cfg(
        tmp_path / f"priv_{rma_coef}",
        obs_version="clean_v2", action_space="box_v2",
        phase1_teacher="priv_teacher", phase1_teacher_ckpt="<mem>", rma_align_coef=rma_coef,
        phase1_dual_rollout=True, phase1_batch_size=4, episode_steps=6, aux_coef=0.15,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=pt,
    )
    traj, cs = tr.phase1_collect(1, p_student=0.0)
    assert cs["dual_b_out"] == 2
    if rma_coef > 0.0:
        assert traj["rma_targets"]["z_cv"].shape[0] == 2
    tr.recent_ring.append(traj)
    us = tr.phase1_update(1e-4)
    assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])


def test_base_denom_quiet_weight_invariance_and_unit_w_scaling(tmp_path: Path) -> None:
    """On a pure-quiet batch (`ora == 0`), `phase1_quiet_weight=1.0` vs `5.0` yields IDENTICAL `loss_pi` & `grad_norm`,
    while scaling `unit_w` by `4x` scales `loss_pi` by `4x`!
    """
    tr_base = M6Trainer(
        _base_cfg(tmp_path / "qw_1", phase1_dual_rollout=True, phase1_quiet_weight=1.0, aux_coef=0.0, updates_per_iter=1),
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2),
        batch_builder=_build_linear_err_batch,
    )
    traj, _ = tr_base.phase1_collect(1, p_student=0.0)
    # Construct pure-quiet trajectory (ora == 0 everywhere, uniform unit_w)
    traj_q = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in traj.items()}
    traj_q["oracle_a_can"] = torch.zeros_like(traj["oracle_a_can"])
    traj_q["action_mask"] = torch.ones_like(traj["action_mask"], dtype=torch.bool)
    traj_q["dir_known"] = torch.ones_like(traj["dir_known"], dtype=torch.bool)
    traj_q["unit_w"] = torch.full((traj["cv_feat"].shape[0],), 0.5, dtype=torch.float32)
    traj_q["aux_targets"] = {}

    def _eval_update(qw: float, uw_val: float) -> tuple[float, float]:
        tr = M6Trainer(
            _base_cfg(tmp_path / f"qw_{qw}_{uw_val}", phase1_dual_rollout=True, phase1_quiet_weight=qw, aux_coef=0.0, updates_per_iter=1),
            ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2),
            batch_builder=_build_linear_err_batch,
        )
        tr.policy.load_state_dict(tr_base.policy.state_dict())
        tq = dict(traj_q)
        tq["unit_w"] = torch.full_like(traj_q["unit_w"], float(uw_val))
        tr.recent_ring.append(tq)
        us = tr.phase1_update(1e-4)
        return float(us["loss_pi"]), float(us["grad_norm"])

    l1, g1 = _eval_update(1.0, 0.5)
    l5, g5 = _eval_update(5.0, 0.5)
    assert l1 > 0.0
    assert l1 == pytest.approx(l5, rel=1e-6, abs=1e-7), f"quiet_weight inflated pure-quiet loss_pi: {l1} vs {l5}"
    assert g1 == pytest.approx(g5, rel=1e-5, abs=1e-6), f"quiet_weight inflated pure-quiet grad_norm: {g1} vs {g5}"

    l_hi, _ = _eval_update(1.0, 2.0)
    assert l_hi == pytest.approx(4.0 * l1, rel=1e-5, abs=1e-6), f"unit_w scaling broken: {l_hi} vs 4*{l1}"


def test_regret_weighted_recent_ring_sampling(tmp_path: Path) -> None:
    """`u_i == 0` always selects `recent_ring[-1]`, and `u_i >= 1` samples proportionally to `regret_score`."""
    tr = M6Trainer(
        _base_cfg(tmp_path / "ring_w", phase1_dual_rollout=True, phase1_dual_w_min=0.15, updates_per_iter=120, aux_coef=0.0),
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2),
        batch_builder=_build_linear_err_batch,
    )
    traj_base, _ = tr.phase1_collect(1, p_student=0.0)
    # Two zero-work trajectories distinguishable by regret_score & marker
    t_lo = {**traj_base, "action_mask": torch.zeros_like(traj_base["action_mask"]), "aux_targets": {}, "regret_score": 0.15, "_tag": "lo"}
    t_hi = {**traj_base, "action_mask": torch.zeros_like(traj_base["action_mask"]), "aux_targets": {}, "regret_score": 3.00, "_tag": "hi"}
    t_last = {**traj_base, "action_mask": torch.zeros_like(traj_base["action_mask"]), "aux_targets": {}, "regret_score": 0.15, "_tag": "last"}
    tr.recent_ring.extend([t_lo, t_hi, t_last])

    picked: list[str] = []
    orig_choices = tr._rng.choices

    def _spy_choices(pop: Any, weights: Any = None, k: int = 1) -> Any:
        res = orig_choices(pop, weights=weights, k=k)
        picked.append(res[0]["_tag"])
        return res

    tr._rng.choices = _spy_choices  # type: ignore[method-assign]
    tr.phase1_update(1e-4)
    assert len(picked) == 119, "u_i == 0 must use recent_ring[-1] without calling choices; u_i=1..119 use choices"
    n_hi = sum(1 for x in picked if x == "hi")
    n_lo = sum(1 for x in picked if x == "lo")
    assert n_hi > 5 * max(1, n_lo), f"Expected high-regret traj sampled much more often: hi={n_hi}, lo={n_lo}"


def test_combined_dual_rollout_and_paired_recovery_end_to_end(tmp_path: Path) -> None:
    """`phase1_dual_rollout=True` + `paired_recovery_prob=1.0` run cleanly end-to-end via `train()` and log metrics."""
    omni = _tiny_omni(8205)
    out_dir = tmp_path / "dual_plus_pair"
    cfg = _base_cfg(
        out_dir,
        obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink", selective_graph=True,
        gauge_invariance_aug=True, gauge_aug_prob=0.5,
        phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
        omni_wcl_outer_pi=True, omni_wcl_whole_unit=False,
        phase1_dual_rollout=True, phase1_iters=2, phase1_batch_size=4,
        episode_steps=20, updates_per_iter=2, update_micro_batch=4, aux_coef=0.20,
        paired_recovery_prob=1.0, paired_recovery_horizon=10, paired_recovery_max_units=2, paired_recovery_id_ticks=2,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, batch_size=c.batch_size),
        batch_builder=_build_wired_n_batch,
        phase1_teacher_policy=omni,
    )
    # Give policy nonzero gain so perturbations create observable divergence for paired recovery
    with torch.no_grad():
        tr.policy.mu_head[3].weight.mul_(4.0)

    summary = tr.train()
    assert summary["completed_step"] == 2
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    expected_dual_keys = (
        "dual_op_stu", "dual_op_tea", "dual_tea_win_rate", "dual_stu_win_rate", "dual_tie_rate",
        "dual_mean_regret", "dual_mean_unit_w", "dual_trip_stu", "dual_trip_tea", "dual_b_out",
    )
    for r in rows:
        for dk in expected_dual_keys:
            assert dk in r and r[dk] is not None and math.isfinite(float(r[dk])), f"Missing/non-finite {dk}"
        assert math.isfinite(float(r["loss_total"])) and math.isfinite(float(r["grad_norm"]))
        assert r["dual_b_out"] <= 4
    assert len(tr.pair_ring) >= 1, "Expected paired recovery trajectory appended to pair_ring alongside dual rollout"
    assert any(r.get("loss_pair_diff") is not None for r in rows), "Expected paired recovery diff loss logged"


def test_pack_dual_trajectory_direct_mixed_prefork_postfork() -> None:
    """`pack_dual_trajectory` cleanly handles mixed pre-fork `(B_dual, ...)` and post-fork `(2*B_dual, ...)` buffers."""
    b_dual, pre, t_ctrl, c_dim, m_dim = 2, 2, 3, 4, 3
    keep_rows = torch.tensor([0, 1, 3], dtype=torch.long)  # u=0 keeps S&T, u=1 keeps T only
    unit_w = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)

    def _mk_seq(shape_tail: tuple[int, ...]) -> list[torch.Tensor]:
        frames = [torch.full((b_dual, *shape_tail), float(k)) for k in range(pre)]
        frames += [torch.arange(2 * b_dual, dtype=torch.float32).reshape(2 * b_dual, *((1,) * len(shape_tail))).expand(2 * b_dual, *shape_tail) + 10.0 * t for t in range(t_ctrl)]
        return frames

    seq_buf = {
        "cv_feat": _mk_seq((c_dim, 8)),
        "mv_feat": _mk_seq((m_dim, 16)),
        "pair_prior": _mk_seq((c_dim, m_dim, 3)),
        "cv_mask": _mk_seq((c_dim,)),
        "mv_mask": _mk_seq((m_dim,)),
        "s_sign": _mk_seq((m_dim,)),
        "dual_mv": _mk_seq((m_dim,)),
    }
    traj = pack_dual_trajectory(
        keep_rows=keep_rows,
        unit_w=unit_w,
        b_dual=b_dual,
        pre_steps=pre,
        seq_buf=seq_buf,
        oracle_a_can=torch.zeros((2 * b_dual, t_ctrl, m_dim)),
        action_mask=torch.ones((2 * b_dual, t_ctrl, m_dim), dtype=torch.bool),
        alive_ctrl=torch.ones((2 * b_dual, t_ctrl), dtype=torch.bool),
        has_linear=torch.ones(2 * b_dual),
        dir_known=torch.ones((2 * b_dual, m_dim), dtype=torch.bool),
        outer_pi_bm=torch.zeros((2 * b_dual, m_dim), dtype=torch.bool),
        aux_targets={"keff": torch.ones((2 * b_dual, t_ctrl, c_dim, m_dim))},
        aux_trusted_mask=torch.ones((2 * b_dual, t_ctrl, m_dim), dtype=torch.bool),
        rma_targets={"z_cv": torch.ones((2 * b_dual, t_ctrl, c_dim, 8))},
    )
    assert traj["cv_feat"].shape == (3, pre + t_ctrl, c_dim, 8)
    assert traj["oracle_a_can"].shape == (3, t_ctrl, m_dim)
    assert traj["unit_w"].shape == (3,)
    assert traj["regret_score"] == pytest.approx(float(unit_w.mean().item()))
    assert traj["aux_targets"]["keff"].dtype == torch.float16
    assert traj["rma_targets"]["z_cv"].dtype == torch.float16
    # Verify exact row mapping on post-fork frame t=0: row 0 -> 0.0, row 1 -> 1.0, row 2 -> 3.0
    assert traj["cv_feat"][0, pre, 0, 0].item() == pytest.approx(0.0)
    assert traj["cv_feat"][1, pre, 0, 0].item() == pytest.approx(1.0)
    assert traj["cv_feat"][2, pre, 0, 0].item() == pytest.approx(3.0)
