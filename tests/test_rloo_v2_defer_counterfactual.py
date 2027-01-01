"""Unit & integration tests for Counterfactual Defer-vs-Move Supervision Selector (`CRN-RLOO v2`, #591 #8264263777).

Covers:
  1. Pure helpers (`compute_defer_counterfactual_weights`, `compute_defer_restraint_loss`):
     - Defer beats move operationally -> exact bounded weight & SmoothL1 gradient pulling `y_cur -> 0` ONLY on `[0, W)`.
     - Move beats defer -> exact `0.0` weight & exact `0.0` gradient.
     - Student already near `0` (`R_move == R_defer` or within margin) -> exact `0.0` weight (zero passivity lock-in).
     - Move trips while defer survives -> exact weight `1.0` (`trip_saves=True`), invariant to dead-tick cost magnitude.
     - Defer trips / both trip -> exact `0.0` weight.
     - Scale invariance across batch size `B` and `M`, plus input validation.
  2. Real HFlash wired `outer_pi_sp` counterfactual test:
     - Verifies that during `[0, W)` of `det_defer`, supervisory write delta is exact `0.0` (zero new writes),
       already in-flight writes settle, AND inner PI continues adjusting physical valves (`mv_pos` / `state.u` evolves!),
       then the exact same deterministic student resumes from tick `W` with its actual observed feedback.
     - Verifies zero-output student gives `R_move == R_defer` bit-for-bit -> `weights == 0.0`.
  3. Multi-domain & fastpath coverage (`hflash_linear` unwired & wired, `hflash_mech`, `hflash_comp`,
     `hflash_handover_cont`, `hflash_dual_control`, plus `shape_bucketing` / `cuda_graph_rollout`).
  4. End-to-end `RLOOV2Trainer` smoke test (CPU, `grad_accum_batches=2`, `defer_cf_weight=0.25`,
     `defer_cf_window=16`, `t_bptt=32`, `t_tail=16`):
     - CLI flag parsing & default-OFF (`defer_cf_weight=0.0`) bit-exact backward compatibility.
     - Finite gradients, microbatch invariance, pure-neural `actor.pt`, rich telemetry in `metrics.jsonl`.
     - Exact PPO ratio parity (`ratio == 1.0` on epoch 0 step 0) proving ZERO PPO contamination from `det_move`/`det_defer`.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m4.m5_trainer import M5_COMP_COMBOS
from aio.m6.curriculum_defs import (
    _HAS_MOTHER_GRAPH,
    TRAIN_MOTHER_TOPOLOGIES,
    SearchTicket,
    build_batch_for_search_ticket,
)
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Config, M6Policy
from aio.m6.rloo_v2 import (
    DeferCounterfactualOutput,
    ar1_sequence_gaussian_log_prob,
    compute_defer_counterfactual_weights,
    compute_defer_restraint_loss,
)
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    build_dual_control_blind_batch,
    _build_continuous_handover_batch,
)
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.wiring import ROLE_OUTER_PI_SP
from scripts.train_m6_rloo_v2 import build_arg_parser, build_config_from_args
from tests.test_wired_linear import _make_smooth_linear_wired_batch


def _tiny_policy(seed: int = 909) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_defer_cf_test",
            d_ch=32,
            d_edge=16,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
        )
    )


def _discounted_return_ref(costs: list[float], gamma: float) -> float:
    run = 0.0
    for c in reversed(costs):
        run = (-float(c)) + gamma * run
    return run


# ==============================================================================
# 1. Pure Helpers: `compute_defer_counterfactual_weights` & `compute_defer_restraint_loss`
# ==============================================================================
def test_compute_defer_counterfactual_weights_all_regimes() -> None:
    """Verify all counterfactual win/loss/tie/trip regimes and dead-tick cost invariance."""
    U, T = 7, 20
    gamma = 0.99
    margin = 0.02
    scale = 5.0

    cost_move = torch.zeros((U, T), dtype=torch.float32)
    cost_defer = torch.zeros((U, T), dtype=torch.float32)
    alive_move = torch.ones((U, T), dtype=torch.bool)
    alive_defer = torch.ones((U, T), dtype=torch.bool)
    trip_move = torch.zeros((U, T), dtype=torch.bool)
    trip_defer = torch.zeros((U, T), dtype=torch.bool)

    # Unit 0: Defer clearly beats move operationally -> smooth interior weight in (0, 1)
    cost_move[0] = 0.35
    cost_defer[0] = 0.20

    # Unit 1: Move clearly beats defer operationally -> exact 0.0 weight, move_wins=True
    cost_move[1] = 0.15
    cost_defer[1] = 0.55

    # Unit 2: Student already near 0 (`R_move == R_defer`) -> exact 0.0 weight (zero passivity lock-in!)
    cost_move[2] = 0.30
    cost_defer[2] = 0.30

    # Unit 3: Defer barely better than move (below `margin * max(1, |R_defer|)`) -> exact 0.0 weight
    cost_move[3] = 0.5005
    cost_defer[3] = 0.5000

    # Unit 4: Move trips at t=8 while defer survives -> exact weight 1.0 (trip_saves=True)
    cost_move[4] = 0.10
    cost_move[4, 8:] = 500.0
    trip_move[4, 8] = True
    alive_move[4, 9:] = False
    cost_defer[4] = 0.40

    # Unit 5: Defer trips at t=6 while move survives -> exact weight 0.0 (move_wins=True)
    cost_move[5] = 0.35
    cost_defer[5] = 0.10
    cost_defer[5, 6:] = 500.0
    trip_defer[5, 6] = True
    alive_defer[5, 7:] = False

    # Unit 6: Both trip -> exact weight 0.0
    cost_move[6] = 0.20
    cost_move[6, 10:] = 500.0
    trip_move[6, 10] = True
    alive_move[6, 11:] = False
    cost_defer[6] = 0.20
    cost_defer[6, 12:] = 500.0
    trip_defer[6, 12] = True
    alive_defer[6, 13:] = False

    out = compute_defer_counterfactual_weights(
        cost_move, alive_move, trip_move,
        cost_defer, alive_defer, trip_defer,
        gamma=gamma, defer_margin=margin, defer_scale=scale,
    )
    assert isinstance(out, DeferCounterfactualOutput)
    assert out.weights.shape == (U,)

    # Unit 0: exact analytical smooth weight verification
    r_m0 = _discounted_return_ref([0.35] * T, gamma)
    r_d0 = _discounted_return_ref([0.20] * T, gamma)
    exp_w0 = max(0.0, min(1.0, (r_d0 - r_m0) / (scale + 0.2 * abs(r_d0))))
    assert float(out.r_move[0].item()) == pytest.approx(r_m0, rel=1e-5)
    assert float(out.r_defer[0].item()) == pytest.approx(r_d0, rel=1e-5)
    assert float(out.weights[0].item()) == pytest.approx(exp_w0, rel=1e-5)
    assert 0.0 < float(out.weights[0].item()) < 1.0
    assert bool(out.defer_wins[0].item()) is True
    assert bool(out.move_wins[0].item()) is False
    assert bool(out.trip_saves[0].item()) is False

    # Unit 1: move wins -> exact 0.0 weight
    assert float(out.weights[1].item()) == 0.0
    assert bool(out.defer_wins[1].item()) is False
    assert bool(out.move_wins[1].item()) is True

    # Unit 2 (exact tie) and Unit 3 (within margin): exact 0.0 weight, zero collapse lock-in
    assert float(out.weights[2].item()) == 0.0
    assert bool(out.defer_wins[2].item()) is False and bool(out.move_wins[2].item()) is False
    assert float(out.weights[3].item()) == 0.0
    assert bool(out.defer_wins[3].item()) is False and bool(out.move_wins[3].item()) is False

    # Unit 4: move trips while defer survives -> exact 1.0 weight
    assert float(out.weights[4].item()) == 1.0
    assert bool(out.surv_move[4].item()) is False and bool(out.surv_defer[4].item()) is True
    assert bool(out.trip_saves[4].item()) is True and bool(out.defer_wins[4].item()) is True

    # Unit 5 (defer trips) & Unit 6 (both trip): exact 0.0 weight
    assert float(out.weights[5].item()) == 0.0 and bool(out.move_wins[5].item()) is True
    assert float(out.weights[6].item()) == 0.0 and bool(out.defer_wins[6].item()) is False

    # Telemetry exactness
    assert out.telemetry["defer_win_frac"] == pytest.approx(2.0 / U, abs=1e-6)
    assert out.telemetry["defer_move_win_frac"] == pytest.approx(2.0 / U, abs=1e-6)
    assert out.telemetry["defer_trip_save_frac"] == pytest.approx(1.0 / U, abs=1e-6)
    assert out.telemetry["defer_mean_weight"] == pytest.approx(float(out.weights.mean().item()), abs=1e-6)
    assert math.isfinite(out.telemetry["defer_mean_net_gain"])

    # Invariance to arbitrary dead/tripped tick costs (`500` vs `50000` / `NaN`)
    cm_big = cost_move.clone()
    cm_big[4, 8:] = 50_000.0
    cm_big[6, 10:] = float("nan")
    cd_big = cost_defer.clone()
    cd_big[5, 6:] = 50_000.0
    out_big = compute_defer_counterfactual_weights(
        cm_big, alive_move, trip_move,
        cd_big, alive_defer, trip_defer,
        gamma=gamma, defer_margin=margin, defer_scale=scale,
    )
    assert torch.equal(out.weights, out_big.weights)
    assert torch.equal(out.r_move, out_big.r_move)
    assert torch.equal(out.r_defer, out_big.r_defer)

    # Empty batch / validation guards
    out_empty = compute_defer_counterfactual_weights(
        torch.empty((0, 5)), torch.empty((0, 5), dtype=torch.bool), torch.empty((0, 5), dtype=torch.bool),
        torch.empty((0, 5)), torch.empty((0, 5), dtype=torch.bool), torch.empty((0, 5), dtype=torch.bool),
    )
    assert out_empty.weights.shape == (0,)
    assert out_empty.telemetry["defer_win_frac"] == 0.0

    with pytest.raises(ValueError, match="defer_scale"):
        compute_defer_counterfactual_weights(
            cost_move, alive_move, trip_move, cost_defer, alive_defer, trip_defer, defer_scale=0.0
        )


def test_compute_defer_restraint_loss_window_masking_zero_grad_and_scale_invariance() -> None:
    """Verify SmoothL1 restraint pulls `y_cur -> 0` ONLY on `[0, W)`, zero grad when w==0, and B/M scale invariance."""
    B, T, M = 4, 12, 5
    W = 5
    beta = 0.05
    torch.manual_seed(42)

    y_init = torch.tensor(
        [
            [[0.30, -0.25, 0.02, 0.40, -0.10]] * T,   # Unit 0: w = 0.8 (defer wins)
            [[0.30, -0.25, 0.02, 0.40, -0.10]] * T,   # Unit 1: w = 0.0 (move wins)
            [[-0.50, 0.50, -0.01, 0.20, 0.00]] * T,   # Unit 2: w = 1.0 (trip save)
            [[0.00, 0.00, 0.00, 0.00, 0.00]] * T,     # Unit 3: w = 0.0 (already 0)
        ],
        dtype=torch.float32,
    )
    mv_mask = torch.ones((B, T, M), dtype=torch.bool)
    mv_mask[:, :, 4] = False  # MV 4 inactive -> must get exact 0.0 gradient!
    alive_pre = torch.ones((B, T), dtype=torch.bool)
    alive_pre[2, 3:] = False  # Unit 2 dead at t >= 3 -> must get exact 0.0 gradient on t >= 3!
    weights = torch.tensor([0.8, 0.0, 1.0, 0.0], dtype=torch.float32)

    y_cur = y_init.clone().requires_grad_(True)
    loss = compute_defer_restraint_loss(y_cur, mv_mask, alive_pre, weights, W, beta=beta)
    loss.backward()
    assert y_cur.grad is not None

    # 1. Exact manual loss verification
    valid_w = mv_mask[:, :W, :] & alive_pre[:, :W, None]
    raw_w = F.smooth_l1_loss(y_init[:, :W, :], torch.zeros_like(y_init[:, :W, :]), beta=beta, reduction="none")
    expected_loss = float((raw_w * valid_w.float() * weights[:, None, None]).sum().item() / valid_w.float().sum().item())
    assert float(loss.item()) == pytest.approx(expected_loss, rel=1e-6, abs=1e-7)

    # 2. Exact zero gradient outside [0, W), on w==0 units, on inactive MVs, and on dead ticks
    assert float(y_cur.grad[:, W:, :].abs().max().item()) == 0.0
    assert float(y_cur.grad[1].abs().max().item()) == 0.0
    assert float(y_cur.grad[3].abs().max().item()) == 0.0
    assert float(y_cur.grad[:, :, 4].abs().max().item()) == 0.0
    assert float(y_cur.grad[2, 3:, :].abs().max().item()) == 0.0

    # 3. Positive gradient direction pulling y_cur -> 0 on active weighted [0, W) elements
    g0 = y_cur.grad[0, :W, :4]
    assert bool(((g0 * y_init[0, :W, :4]) > 0.0).all().item())
    g2 = y_cur.grad[2, :3, :4]
    assert bool(((g2 * y_init[2, :3, :4]) > 0.0).all().item())

    # 4. All-zero weights -> exact 0.0 loss AND exact 0.0 gradient everywhere
    y_zero_w = y_init.clone().requires_grad_(True)
    l_zero = compute_defer_restraint_loss(y_zero_w, mv_mask, alive_pre, torch.zeros(B), W, beta=beta)
    l_zero.backward()
    assert float(l_zero.item()) == 0.0
    assert y_zero_w.grad is not None and float(y_zero_w.grad.abs().max().item()) == 0.0

    # 5. Exact scale invariance when duplicating batch B -> 2*B or MV dim M -> 2*M
    l_2b = compute_defer_restraint_loss(
        y_init.repeat(2, 1, 1), mv_mask.repeat(2, 1, 1), alive_pre.repeat(2, 1), weights.repeat(2), W, beta=beta
    )
    l_2m = compute_defer_restraint_loss(
        y_init.repeat(1, 1, 2), mv_mask.repeat(1, 1, 2), alive_pre, weights, W, beta=beta
    )
    assert float(l_2b.item()) == pytest.approx(float(loss.item()), rel=1e-6)
    assert float(l_2m.item()) == pytest.approx(float(loss.item()), rel=1e-6)

    # 6. Window clamping when defer_window_ticks > T
    l_clamp = compute_defer_restraint_loss(y_init, mv_mask, alive_pre, weights, T + 50, beta=beta)
    l_exact_t = compute_defer_restraint_loss(y_init, mv_mask, alive_pre, weights, T, beta=beta)
    assert float(l_clamp.item()) == pytest.approx(float(l_exact_t.item()), rel=1e-6)


# ==============================================================================
# 2. Real HFlash Wired `outer_pi_sp` Test: Inner PI Evolves While Supervisory Delta == 0
# ==============================================================================
def test_real_hflash_wired_outer_pi_sp_defer_runs_inner_pi_then_resumes_student(tmp_path: Path) -> None:
    """Prove on real wired HFlash that during [0, W) of det_defer:
      - supervisory write delta is exact 0.0 (zero supervisory SP packets issued),
      - inner PI continues moving physical valve (`mv_pos` / `state.u` changes on `outer_pi_sp` channels!),
      - from tick W onward, the exact same deterministic student resumes using its actual realized feedback!
      - and when the student itself outputs 0 everywhere, `R_move == R_defer` -> `weights == 0.0`!
    """
    train_seed = RLOO_V2_TRAIN_SEED_MIN + 77_123
    wb, st = _make_smooth_linear_wired_batch(
        seed=train_seed,
        dtype=torch.float32,
        permute_slots=False,
        delay_outer=(1, 2),
        delay_direct=1,
    )
    # Apply an initial CV disturbance on inner PVs (CV 0, CV 1) so the inner PI controllers on
    # `outer_pi_sp` ports (MV 0, MV 1) actively move physical valves even with zero supervisory writes!
    st = st.clone()
    st.yt[:, 0] = st.yt[:, 0] + 0.35
    st.y[:, 0] = st.yt[:, 0]
    st.yt[:, 1] = st.yt[:, 1] - 0.35
    st.y[:, 1] = st.yt[:, 1]

    assert wb.wiring_spec is not None
    outer_mask = wb.wiring_spec.role_id == ROLE_OUTER_PI_SP
    assert bool(outer_mask[:, 0].all().item()) and bool(outer_mask[:, 1].all().item())
    assert not bool(outer_mask[:, 2].any().item())

    # Build a deterministic policy with non-zero output bias so `det_move` actively moves supervisory SPs
    pol = _tiny_policy(seed=515)
    with torch.no_grad():
        for name, p in pol.named_parameters():
            if "act_mu" in name or "mu_head" in name or name.endswith(".bias"):
                p.add_(0.25)

    W = 8
    t_bptt = 16
    t_tail = 8
    t_total = t_bptt + t_tail
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "wired_cf"),
        steps=1,
        seed=6301,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=t_bptt,
        t_tail=t_tail,
        defer_cf_weight=0.25,
        defer_cf_window=W,
        defer_cf_margin=0.02,
        defer_cf_scale=5.0,
        use_handover_curriculum=False,
        eval_mode="none",
        resume=None,
    )
    trainer = RLOOV2Trainer(cfg, model=copy.deepcopy(pol))

    # Trace the exact step-by-step wired physics executed by `det_move` vs `det_defer` in `_rollout_defer_counterfactual`
    u_base = int(wb.n)
    obs0_raw = hflash_observe(wb, st, 0, units="normalized", unpaired=False)

    # Also spy on `hflash_step` calls inside `_rollout_defer_counterfactual` to verify exact executed actions & states!
    recorded_exec_defer_pre: list[torch.Tensor] = []
    recorded_exec_move_pre: list[torch.Tensor] = []
    recorded_exec_defer_post: list[torch.Tensor] = []
    recorded_mv_pos_defer_pre: list[torch.Tensor] = []
    recorded_sp_defer_pre: list[torch.Tensor] = []
    recorded_sp_defer_post: list[torch.Tensor] = []

    import aio.m6.rloo_v2_trainer as tr_mod

    orig_hflash_step = tr_mod.hflash_step
    call_idx = 0

    def _spy_step(b_in: Any, s_in: Any, act_in: torch.Tensor, k_in: int, **kw: Any) -> Any:
        nonlocal call_idx
        s_next, step_out = orig_hflash_step(b_in, s_in, act_in, k_in, **kw)
        if call_idx < W:
            recorded_exec_move_pre.append(act_in[:u_base].detach().clone())
            recorded_exec_defer_pre.append(act_in[u_base:].detach().clone())
            recorded_mv_pos_defer_pre.append(s_next.u[u_base:].detach().clone())
            assert s_next.wiring_state is not None
            recorded_sp_defer_pre.append(s_next.wiring_state.effective_sp[u_base:].detach().clone())
        else:
            recorded_exec_defer_post.append(act_in[u_base:].detach().clone())
            assert s_next.wiring_state is not None
            recorded_sp_defer_post.append(s_next.wiring_state.effective_sp[u_base:].detach().clone())
        call_idx += 1
        return s_next, step_out

    tr_mod.hflash_step = _spy_step
    try:
        cf_out, cf_ticks, defer_traj = trainer._rollout_defer_counterfactual(
            wb,
            st,
            k0=0,
            t_total=t_total,
            defer_window=W,
            pol_st=None,
            obs_tr=None,
            disc_mask=None,
            prior_b=torch.ones((u_base, wb.ncv, wb.nmv), dtype=torch.float32),
            eff_prior_mode="full",
            obs0_raw=obs0_raw,
            unpaired_obs=False,
            quiet=False,
            batch_compact_ms=True,
            c_buck=wb.ncv,
            m_buck=wb.nmv,
        )
    finally:
        tr_mod.hflash_step = orig_hflash_step

    assert cf_ticks == 2 * u_base * t_total
    assert call_idx == t_total
    assert cf_out.weights.shape == (u_base,)
    assert torch.isfinite(cf_out.weights).all()
    assert torch.isfinite(cf_out.r_move).all() and torch.isfinite(cf_out.r_defer).all()
    assert defer_traj is not None
    assert tuple(defer_traj["obs_features"]["cv_feat"].shape[:3]) == (u_base, W, wb.ncv)
    assert tuple(defer_traj["obs_features"]["mv_feat"].shape[:3]) == (u_base, W, wb.nmv)
    assert tuple(defer_traj["act_mask"].shape) == (u_base, W, wb.nmv)
    assert tuple(defer_traj["alive_pre"].shape) == (u_base, W)

    # 1. During [0, W): det_defer issued EXACT 0.0 supervisory delta while det_move issued non-zero writes!
    exec_def_pre = torch.stack(recorded_exec_defer_pre, dim=1)   # (U, W, M)
    exec_mov_pre = torch.stack(recorded_exec_move_pre, dim=1)    # (U, W, M)
    assert float(exec_def_pre.abs().max().item()) == 0.0, "det_defer must send exact 0.0 supervisory delta on [0, W)!"
    assert float(exec_mov_pre.abs().max().item()) > 1e-3, "det_move should send non-zero supervisory moves on [0, W)!"

    # 2. During [0, W): effective_sp on outer_pi_sp channels (MV 0, MV 1) stayed completely untouched (zero writes!)
    assert st.wiring_state is not None
    sp0_outer = st.wiring_state.effective_sp[:, :2]
    sp_def_pre = torch.stack(recorded_sp_defer_pre, dim=1)[:, :, :2]  # (U, W, 2)
    assert float((sp_def_pre - sp0_outer[:, None, :]).abs().max().item()) < 1e-6

    # 3. YET physical valve position `state.u` (`mv_pos`) on outer_pi_sp MV 0 & MV 1 EVOLVED under auto inner PI!
    u0_outer = st.u[:, :2]
    u_def_pre = torch.stack(recorded_mv_pos_defer_pre, dim=1)[:, :, :2]  # (U, W, 2)
    valve_motion_outer_pi = float((u_def_pre - u0_outer[:, None, :]).abs().max().item())
    assert valve_motion_outer_pi > 1e-3, (
        f"Inner PI must keep driving physical valves during det_defer [0, W), got max delta={valve_motion_outer_pi}"
    )
    # Meanwhile, direct actuator MV 2 with zero supervisory delta held steady!
    u0_direct = st.u[:, 2]
    u_def_direct = torch.stack(recorded_mv_pos_defer_pre, dim=1)[:, :, 2]
    assert float((u_def_direct - u0_direct[:, None]).abs().max().item()) < 1e-6

    # 4. At ticks [W, t_total): the exact same deterministic student RESUMED non-zero supervisory commands on det_defer!
    exec_def_post = torch.stack(recorded_exec_defer_post, dim=1)  # (U, T-W, M)
    assert float(exec_def_post.abs().max().item()) > 1e-3, "Student must resume active control on det_defer at t >= W!"
    sp_def_post = torch.stack(recorded_sp_defer_post, dim=1)[:, :, :2]
    assert float((sp_def_post - sp0_outer[:, None, :]).abs().max().item()) > 1e-4

    # 5. Pre-existing in-flight write settles cleanly during det_defer [0, W) even with zero new supervisory delta!
    #    Enqueue one non-zero write at k=0 (delay_outer=(1, 2) -> settles at k=1 for MV 0 and k=2 for MV 1),
    #    then run `_rollout_defer_counterfactual` starting from k0=1 and verify MV 0 & MV 1 effective_sp
    #    adopt the in-flight packet during det_defer while zero new writes are issued!
    st_inflight, _ = hflash_step(
        wb, st, torch.full((u_base, wb.nmv), 0.5, dtype=torch.float32), 0,
        guard_mode="adaptive_fast", calm=False, unpermute=True,
    )
    assert st_inflight.wiring_state is not None
    assert int(st_inflight.wiring_state.pending_count[:, :2].sum().item()) > 0
    sp_at_k1 = st_inflight.wiring_state.effective_sp[:, :2].clone()
    inflight_sp_after_defer: list[torch.Tensor] = []
    inflight_exec_defer: list[torch.Tensor] = []
    c_inf = 0

    def _spy_inflight(b_in: Any, s_in: Any, act_in: torch.Tensor, k_in: int, **kw: Any) -> Any:
        nonlocal c_inf
        s_next, step_out = orig_hflash_step(b_in, s_in, act_in, k_in, **kw)
        if c_inf < W:
            inflight_exec_defer.append(act_in[u_base:].detach().clone())
            assert s_next.wiring_state is not None
            inflight_sp_after_defer.append(s_next.wiring_state.effective_sp[u_base:, :2].detach().clone())
        c_inf += 1
        return s_next, step_out

    tr_mod.hflash_step = _spy_inflight
    try:
        trainer._rollout_defer_counterfactual(
            wb,
            st_inflight,
            k0=1,
            t_total=t_total,
            defer_window=W,
            pol_st=None,
            obs_tr=None,
            disc_mask=None,
            prior_b=torch.ones((u_base, wb.ncv, wb.nmv), dtype=torch.float32),
            eff_prior_mode="full",
            obs0_raw=obs0_raw,
            unpaired_obs=False,
            quiet=False,
            batch_compact_ms=True,
            c_buck=wb.ncv,
            m_buck=wb.nmv,
        )
    finally:
        tr_mod.hflash_step = orig_hflash_step

    assert float(torch.stack(inflight_exec_defer, dim=1).abs().max().item()) == 0.0
    sp_inf_seq = torch.stack(inflight_sp_after_defer, dim=1)  # (U, W, 2)
    # In-flight packets from k=0 arrive and update effective_sp during [0, W)...
    assert float((sp_inf_seq[:, -1, :] - sp_at_k1).abs().max().item()) > 1e-4
    # ...and after both delays (1 & 2 ticks) settle by tick index 2, effective_sp holds completely flat through W-1!
    assert float((sp_inf_seq[:, 2:, :] - sp_inf_seq[:, 2:3, :]).abs().max().item()) < 1e-6

    # 6. Zero-output student check: if student outputs exact 0 everywhere, det_move == det_defer bit-for-bit -> weight == 0!
    pol_zero = _tiny_policy(seed=516)
    with torch.no_grad():
        for name, p in pol_zero.named_parameters():
            if "act_mu" in name or "mu_head" in name or "head" in name:
                p.zero_()
    # Force exact zero a_can via zeroing all linear weights/biases of policy action mean head
    with torch.no_grad():
        for mod_name, mod in pol_zero.named_modules():
            if isinstance(mod, torch.nn.Linear) and mod.out_features == 1:
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.zero_()
    tr_zero = RLOOV2Trainer(cfg, model=pol_zero)
    cf_zero, _, _ = tr_zero._rollout_defer_counterfactual(
        wb,
        st,
        k0=0,
        t_total=t_total,
        defer_window=W,
        pol_st=None,
        obs_tr=None,
        disc_mask=None,
        prior_b=torch.ones((u_base, wb.ncv, wb.nmv), dtype=torch.float32),
        eff_prior_mode="full",
        obs0_raw=obs0_raw,
        unpaired_obs=False,
        quiet=False,
        batch_compact_ms=True,
        c_buck=wb.ncv,
        m_buck=wb.nmv,
    )
    assert torch.allclose(cf_zero.r_move, cf_zero.r_defer, atol=1e-6)
    assert float(cf_zero.weights.abs().max().item()) == 0.0
    assert cf_zero.telemetry["defer_win_frac"] == 0.0


# ==============================================================================
# 3. Multi-Domain & Fast-Path Compatibility
# ==============================================================================
@pytest.mark.parametrize("fastpath", [False, True])
def test_defer_counterfactual_across_domains_and_fastpath(tmp_path: Path, fastpath: bool) -> None:
    """Verify counterfactual rollout works across linear (unwired/wired), mech, comp, handover_cont & dual_control."""
    pol = _tiny_policy(seed=616)
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / f"md_{int(fastpath)}"),
        steps=1,
        seed=6310,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        max_units_24=2,
        max_units_48=2,
        max_units_mech=2,
        group_size=2,
        t_bptt=12,
        t_tail=6,
        prefix_choices=(4,),
        defer_cf_weight=0.25,
        defer_cf_window=6,
        shape_bucketing=fastpath,
        cuda_graph_rollout=fastpath,
        use_handover_curriculum=True,
        use_mother_graph=False,
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=copy.deepcopy(pol))

    t_tot = cfg.t_bptt + cfg.t_tail + 4
    seed0 = RLOO_V2_TRAIN_SEED_MIN + 88_000
    cf, cz, ct = M5_COMP_COMBOS[0]
    tickets = [
        SearchTicket(
            1, "hflash_linear", 0, "standard_v2", "6x3", (6, 3, 1, 1),
            None, None, None, "full", 4, "policy", False, False, 2, seed0, seed0 + 1, seed0 + 2,
        ),
        SearchTicket(
            2, "hflash_linear", 1, "standard_v2", "6x3", (6, 3, 1, 1),
            None, None, None, "full", 4, "policy", False, True, 2, seed0 + 10, seed0 + 11, seed0 + 12,
        ),
        SearchTicket(
            3, "hflash_mech", 2, "qtank", "mech", None,
            None, None, None, "full", 2, "policy", False, False, 2, seed0 + 20, seed0 + 21, seed0 + 22,
        ),
        SearchTicket(
            4, "hflash_comp", 3, f"{cf}:{cz}z:{ct}", f"comp_{cz}z", None,
            int(cz), str(ct), None, "full", 2, "policy", False, False, 2, seed0 + 30, seed0 + 31, seed0 + 32,
        ),
    ]
    if _HAS_MOTHER_GRAPH and len(TRAIN_MOTHER_TOPOLOGIES) > 0:
        topo = str(TRAIN_MOTHER_TOPOLOGIES[0])
        tickets.append(
            SearchTicket(
                5, "hflash_mother", 4, f"mother:{topo}", "mother", None,
                None, None, topo, "full", 2, "policy", False, False, 2, seed0 + 40, seed0 + 41, seed0 + 42,
            )
        )
    for idx, tkt in enumerate(tickets):
        tkt_b = SearchTicket(**{**tkt.__dict__, "prehistory_steps": 0})
        batch, state, _ = build_batch_for_search_ticket(tkt_b, steps=t_tot, device="cpu")
        ro, stats = tr._rollout_crn_group(
            batch, state, step_idx=idx, prehistory_steps=tkt.prehistory_steps,
            prior_mode=tkt.prior_mode, quiet=tkt.quiet, domain=tkt.domain,
            family=tkt.family, env_seed=tkt.env_seed, wired=tkt.use_work_order,
        )
        assert ro["defer_unit_weight"] is not None
        assert tuple(ro["defer_unit_weight"].shape) == (int(batch.n),)
        assert ro["defer_cf_window"] == 6
        assert torch.isfinite(ro["defer_unit_weight"]).all()
        assert 0.0 <= float(stats["defer_win_frac"]) <= 1.0
        assert 0.0 <= float(stats["defer_move_win_frac"]) <= 1.0
        assert 0.0 <= float(stats["defer_trip_save_frac"]) <= 1.0

    # Also check continuous handover & dual-control blind batches
    b_cont, s_cont, m_cont = _build_continuous_handover_batch(0, cfg, device=torch.device("cpu"))
    ro_cont, st_cont = tr._rollout_crn_group(
        b_cont, s_cont, step_idx=10, prehistory_steps=int(m_cont["prehistory_steps"]),
        prior_mode=str(m_cont["prior_mode"]), quiet=bool(m_cont["quiet"]),
        domain=str(m_cont["domain"]), family=str(m_cont["family"]),
        env_seed=int(m_cont["env_seed"]), wired=bool(m_cont["wired"]),
    )
    assert ro_cont["defer_unit_weight"] is not None
    assert tuple(ro_cont["defer_unit_weight"].shape) == (int(b_cont.n),)
    assert math.isfinite(st_cont["defer_mean_net_gain"])

    b_dc, s_dc, m_dc = build_dual_control_blind_batch(0, cfg, device="cpu", mode="cold_blind")
    ro_dc, st_dc = tr._rollout_crn_group(
        b_dc, s_dc, step_idx=11, prehistory_steps=int(m_dc["prehistory_steps"]),
        prehistory_mode=str(m_dc["prehistory_mode"]),  # type: ignore[arg-type]
        prior_mode=str(m_dc["prior_mode"]), quiet=bool(m_dc["quiet"]),
        unit_quiet_mask=m_dc.get("unit_quiet_mask"), domain=str(m_dc["domain"]),
        family=str(m_dc["family"]), env_seed=int(m_dc["env_seed"]), wired=bool(m_dc["wired"]),
    )
    assert ro_dc["defer_unit_weight"] is not None
    assert tuple(ro_dc["defer_unit_weight"].shape) == (int(b_dc.n),)
    assert math.isfinite(st_dc["defer_mean_net_gain"])


# ==============================================================================
# 4. End-to-End `RLOOV2Trainer` Smoke Test, PPO Ratio Parity & Default-OFF Parity
# ==============================================================================
def test_rloo_v2_trainer_defer_cf_smoke_ppo_ratio_parity_and_telemetry(tmp_path: Path) -> None:
    """End-to-end CPU smoke test (`grad_accum_batches=2`, `defer_cf_weight=0.25`, `defer_cf_window=16`,
    `t_bptt=32`, `t_tail=16`) verifying:
      - CLI parsing & validation,
      - Default-OFF (`defer_cf_weight=0.0`) bit-exact rollout/update parity,
      - Exact PPO ratio == 1.0 on epoch 0 step 0 (proving ZERO PPO contamination!),
      - Exact microbatch invariance of `defer_loss`,
      - Finite gradients, clean `metrics.jsonl` telemetry, and pure-neural `actor.pt` reload.
    """
    # 1. CLI defaults & explicit parsing
    ap = build_arg_parser()
    cfg_def = build_config_from_args(ap.parse_args([]))
    assert cfg_def.defer_cf_weight == 0.0
    assert cfg_def.defer_cf_window == 1
    assert cfg_def.defer_cf_margin == pytest.approx(0.02)
    assert cfg_def.defer_cf_scale == pytest.approx(5.0)

    out_dir = tmp_path / "smoke_defer_cf"
    args = ap.parse_args(
        [
            "--out-dir", str(out_dir),
            "--steps", "2",
            "--seed", "6320",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--batch-units", "2",
            "--max-units-24", "2",
            "--max-units-48", "2",
            "--max-units-mech", "2",
            "--group-size", "2",
            "--t-bptt", "32",
            "--t-tail", "16",
            "--prefix-choices", "0,4",
            "--ppo-epochs", "2",
            "--target-kl", "0.0",
            "--microbatch-units", "1",
            "--grad-accum-batches", "2",
            "--anchor-weight", "0.25",
            "--anchor-space", "y_tanh",
            "--defer-cf-weight", "0.25",
            "--defer-cf-window", "16",
            "--defer-cf-margin", "0.02",
            "--defer-cf-scale", "5.0",
            "--no-use-handover-curriculum",
            "--no-use-mother-graph",
            "--lr", "1e-3",
            "--lr-warmup-steps", "1",
            "--eval-mode", "none",
            "--save-every", "2",
            "--resume", "",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.defer_cf_weight == pytest.approx(0.25)
    assert cfg.defer_cf_window == 16
    assert cfg.defer_cf_margin == pytest.approx(0.02)
    assert cfg.defer_cf_scale == pytest.approx(5.0)
    assert cfg.grad_accum_batches == 2
    assert cfg.t_bptt == 32 and cfg.t_tail == 16

    def _small_linear_sampler(step_idx: int, c: RLOOV2TrainConfig) -> SearchTicket:
        wired = (int(step_idx) % 2) == 1
        s_base = RLOO_V2_TRAIN_SEED_MIN + 50_000 + 101 * int(step_idx)
        return SearchTicket(
            iter_idx=3_000_000 + int(step_idx),
            domain="hflash_linear",
            domain_draw_idx=int(step_idx),
            family="standard_v2",
            shape="6x3",
            dims=(6, 3, 1, 1),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=4 if wired else 0,
            prehistory_mode="policy",
            quiet=False,
            use_work_order=wired,
            batch_size=int(c.batch_units),
            env_seed=s_base,
            wo_seed=s_base + 17,
            search_seed=s_base + 31,
        )

    pol = _tiny_policy(seed=717)

    # 2. Verify exact PPO ratio == 1.0 parity on epoch 0 step 0 AND stochastic rollout bit-exact invariance
    #    between defer_cf_weight=0.0 (OFF) and defer_cf_weight=0.25 (ON)!
    cfg_off = copy.deepcopy(cfg)
    cfg_off.out_dir = str(tmp_path / "smoke_off")
    cfg_off.defer_cf_weight = 0.0
    cfg_off.ppo_epochs = 1

    cfg_ep1 = copy.deepcopy(cfg)
    cfg_ep1.out_dir = str(tmp_path / "smoke_ep1")
    cfg_ep1.ppo_epochs = 1

    tr_off = RLOOV2Trainer(cfg_off, model=copy.deepcopy(pol), ticket_sampler=_small_linear_sampler)
    tr_ep1 = RLOOV2Trainer(cfg_ep1, model=copy.deepcopy(pol), ticket_sampler=_small_linear_sampler)

    b0, s0, m0 = tr_ep1._sample_and_build_batch(0)
    ro_off, st_off = tr_off._rollout_crn_group(
        b0, s0, step_idx=0, prehistory_steps=int(m0["prehistory_steps"]),
        prior_mode=str(m0["prior_mode"]), quiet=bool(m0["quiet"]),
        domain=str(m0["domain"]), family=str(m0["family"]),
        env_seed=int(m0["env_seed"]), wired=bool(m0["wired"]),
    )
    ro_on, st_on = tr_ep1._rollout_crn_group(
        b0, s0, step_idx=0, prehistory_steps=int(m0["prehistory_steps"]),
        prior_mode=str(m0["prior_mode"]), quiet=bool(m0["quiet"]),
        domain=str(m0["domain"]), family=str(m0["family"]),
        env_seed=int(m0["env_seed"]), wired=bool(m0["wired"]),
    )
    assert ro_off["defer_unit_weight"] is None
    assert ro_on["defer_unit_weight"] is not None
    # Stochastic CRN-RLOO rollout is 100% bit-for-bit UNCONTAMINATED by det_move / det_defer!
    for k_chk in ("u_raw", "y_taken", "mu_old", "logp_old", "adv", "explore_mask", "act_mask"):
        assert torch.equal(ro_off[k_chk], ro_on[k_chk]), f"Stochastic rollout tensor {k_chk!r} was perturbed!"

    # Directly verify exact PPO ratio == 1.0 on epoch 0 before step 0!
    with torch.no_grad():
        hin = tuple(ro_on["obs_features"][k] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
        out_seq = tr_ep1.model.forward_seq(*hin, state=None, grad_ckpt=False, compact_ms=bool(ro_on["compact_ms"]))
        mu_seq = out_seq["mu_phys"].float()
        sig_seq = tr_ep1._resolve_std(out_seq["log_std_phys"])
        lp_mv = ar1_sequence_gaussian_log_prob(
            ro_on["u_raw"], mu_seq, sig_seq, rho=float(cfg_ep1.ar1_rho),
            is_reset=ro_on["ar1_is_reset"], mask=ro_on["mv_explore_mask"], reduce_mv=False,
        )
        exp_f = ro_on["explore_mask"].float()
        lp_new = (lp_mv * exp_f).sum(dim=-1) / exp_f.sum(dim=-1).clamp_min(1.0)
        valid_vs = ro_on["alive_pre"] & ro_on["explore_mask"].any(dim=-1)
        ratio = torch.exp((lp_new - ro_on["logp_old"]).clamp(-10.0, 10.0))
        max_ratio_err = float((ratio[valid_vs] - 1.0).abs().max().item())
        assert max_ratio_err < 1e-5, f"Expected exact PPO ratio == 1.0 at ep0 step0, got max |ratio-1|={max_ratio_err}"

    # Verify step_update at epoch 0 step 0 gives approx_kl ~ 0, clip_frac == 0, AND microbatch invariance!
    ro_weighted = dict(ro_on)
    ro_weighted["defer_unit_weight"] = torch.tensor([0.75, 0.25], dtype=torch.float32)

    cfg_mb1 = copy.deepcopy(cfg_ep1)
    cfg_mb1.microbatch_units = 1  # mb = 2
    cfg_mb4 = copy.deepcopy(cfg_ep1)
    cfg_mb4.microbatch_units = 4  # mb = 4 (full batch)
    tr_mb1 = RLOOV2Trainer(cfg_mb1, model=copy.deepcopy(pol), ticket_sampler=_small_linear_sampler)
    tr_mb4 = RLOOV2Trainer(cfg_mb4, model=copy.deepcopy(pol), ticket_sampler=_small_linear_sampler)
    u_mb1 = tr_mb1.step_update(ro_weighted, lr_now=1e-3)
    u_mb4 = tr_mb4.step_update(ro_weighted, lr_now=1e-3)
    assert u_mb1["approx_kl"] < 1e-8 and u_mb1["clip_frac"] == 0.0
    assert u_mb1["defer_loss"] > 0.0
    assert u_mb1["defer_loss"] == pytest.approx(u_mb4["defer_loss"], rel=1e-5, abs=1e-7)
    assert u_mb1["loss_total"] == pytest.approx(u_mb4["loss_total"], rel=1e-5, abs=1e-7)
    assert u_mb1["grad_norm"] == pytest.approx(u_mb4["grad_norm"], rel=1e-4, abs=1e-6)

    # 3. Full 2-step `RLOOV2Trainer.train()` run with `grad_accum_batches=2`
    tr = RLOOV2Trainer(cfg, model=copy.deepcopy(pol), ticket_sampler=_small_linear_sampler)
    summary = tr.train()
    assert summary["completed_step"] == 2

    rows = [
        json.loads(ln)
        for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 2

    for idx, row in enumerate(rows, start=1):
        assert row["step"] == idx
        assert row["grad_accum_batches"] == 2
        for k in (
            "loss_total", "ppo_loss", "anchor_loss", "grad_norm", "approx_kl",
            "defer_win_frac", "defer_move_win_frac", "defer_trip_save_frac",
            "defer_mean_net_gain", "defer_mean_weight", "defer_loss",
        ):
            assert k in row, f"Missing telemetry key {k!r} in metrics.jsonl row {idx}"
            assert math.isfinite(float(row[k])), f"Step {idx}: non-finite {k}={row[k]}"
        assert 0.0 <= float(row["defer_win_frac"]) <= 1.0
        assert 0.0 <= float(row["defer_move_win_frac"]) <= 1.0
        assert 0.0 <= float(row["defer_trip_save_frac"]) <= 1.0
        assert float(row["defer_loss"]) >= 0.0
        assert float(row["grad_norm"]) > 0.0
        assert float(row["adv_alive_max_abs_group_mean"]) < 1e-5

    # Config persisted cleanly with all 4 defer flags
    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["train_cfg"]["defer_cf_weight"] == pytest.approx(0.25)
    assert cfg_doc["train_cfg"]["defer_cf_window"] == 16
    assert cfg_doc["train_cfg"]["defer_cf_margin"] == pytest.approx(0.02)
    assert cfg_doc["train_cfg"]["defer_cf_scale"] == pytest.approx(5.0)

    # All model parameters strictly finite and pure-neural `actor.pt` reloads cleanly
    for name, p in tr.model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter: {name}"
    assert tr.actor_ckpt_path.is_file()
    raw_actor = torch.load(tr.actor_ckpt_path, map_location="cpu", weights_only=True)
    assert set(raw_actor.keys()) >= {"config", "state_dict"}
    ctl = AIOM6PublicController.from_checkpoint(tr.actor_ckpt_path, device="cpu", units="normalized")
    obs0 = hflash_observe(b0, s0, 0, units="normalized", unpaired=False)
    ctl.reset()
    act = ctl.act(obs0)
    assert act.shape == (int(b0.n), int(b0.nmv)) and torch.isfinite(act).all()

    # Validation guards on invalid config values
    with pytest.raises(ValueError, match="defer_cf_weight"):
        RLOOV2TrainConfig(defer_cf_weight=-0.1)
    with pytest.raises(ValueError, match="defer_cf_window"):
        RLOOV2TrainConfig(defer_cf_window=0)
    with pytest.raises(ValueError, match="defer_cf_margin"):
        RLOOV2TrainConfig(defer_cf_margin=-0.01)
    with pytest.raises(ValueError, match="defer_cf_scale"):
        RLOOV2TrainConfig(defer_cf_scale=0.0)


# ==============================================================================
# 5. `#591 #8265476016` Off-State Label Bug Regression Tests (Exact 2-Step
#    Counterexample + End-to-End `RLOOV2Trainer` W=1 & W>1 Gradient Isolation)
# ==============================================================================
def test_defer_counterfactual_two_step_counterexample_exact_zero_offstate_grad() -> None:
    """Exact 2-step level-system counterexample from `#591 #8265476016`:
      - Dynamics: `x_{t+1} = x_t + u_t`, initial common state `x_0 = 0`.
      - Linear policy: `u(x) = b - k * x` with `b = 0.2`, `k = 1.5`.
      - `det_move`: `x_0 = 0 -> u_0 = 0.2 -> x_1 = 0.2 -> u_1 = -0.1 -> x_2 = 0.1` (`[0.2, 0.1]`).
      - `det_defer`: holds `u = 0` over `[0, W)` (`[0, 0]` for `W >= 2`, or `[0, 0.2]` for `W = 1`),
        strictly beating `det_move` -> `defer_wins = True`, `weight > 0`.
      - Stochastic sibling `g` takes noisy exploration action `u_{g,0} = +0.4` -> reaches divergent
        state `x_{g,1} = +0.4`, where policy outputs valid corrective recovery `u_{g,1} = -0.4`.

    Verifies:
      - `W = 1`: gradient on `t = 1` of the stochastic sibling (`x_{g,1} = +0.4`) is IDENTICALLY `0.0`
        (and `dL/dk == 0.0`), while `t = 0` (`x_0 = 0`) receives clean positive restraint gradient
        pulling `u(0) = +0.2 -> 0`.
      - `W = 4` (`W > 1`): evaluating restraint strictly on `det_defer`'s own `[0, W)` states
        (`x_defer = [0, 0, 0, 0]`) produces IDENTICALLY `0.0` gradient on EVERY divergent stochastic
        state `s_{g, t}` (`t >= 1`, including `x_{g,1} = +0.4`) and `dL/dk == 0.0`, while `dL/db > 0`.
    """
    gamma = 0.996
    beta = 0.05

    def _rollout_level_costs(b_val: float, k_val: float, horizon: int, defer_w: int) -> tuple[list[float], list[float]]:
        x = 0.0
        xs: list[float] = []
        costs: list[float] = []
        for t in range(horizon):
            u = 0.0 if t < defer_w else (b_val - k_val * x)
            x_next = x + u
            xs.append(x_next)
            costs.append(x_next * x_next + u * u)
            x = x_next
        return xs, costs

    # Verify det_move = [0.2, 0.1] and det_defer strictly beats det_move for BOTH W=1 and W=4!
    xs_move_2, c_move_2 = _rollout_level_costs(0.2, 1.5, horizon=2, defer_w=0)
    xs_def_w1, c_def_w1 = _rollout_level_costs(0.2, 1.5, horizon=2, defer_w=1)
    assert xs_move_2 == pytest.approx([0.2, 0.1], abs=1e-7)
    assert xs_def_w1 == pytest.approx([0.0, 0.2], abs=1e-7)
    cf_w1 = compute_defer_counterfactual_weights(
        torch.tensor([c_move_2], dtype=torch.float32),
        torch.ones((1, 2), dtype=torch.bool),
        torch.zeros((1, 2), dtype=torch.bool),
        torch.tensor([c_def_w1], dtype=torch.float32),
        torch.ones((1, 2), dtype=torch.bool),
        torch.zeros((1, 2), dtype=torch.bool),
        gamma=gamma,
        defer_margin=0.02,
        defer_scale=5.0,
    )
    assert bool(cf_w1.defer_wins[0].item()) is True
    assert float(cf_w1.weights[0].item()) > 0.0

    xs_move_4, c_move_4 = _rollout_level_costs(0.2, 1.5, horizon=4, defer_w=0)
    xs_def_w4, c_def_w4 = _rollout_level_costs(0.2, 1.5, horizon=4, defer_w=4)
    assert xs_move_4[:2] == pytest.approx([0.2, 0.1], abs=1e-7)
    assert xs_def_w4 == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-7)
    cf_w4 = compute_defer_counterfactual_weights(
        torch.tensor([c_move_4], dtype=torch.float32),
        torch.ones((1, 4), dtype=torch.bool),
        torch.zeros((1, 4), dtype=torch.bool),
        torch.tensor([c_def_w4], dtype=torch.float32),
        torch.ones((1, 4), dtype=torch.bool),
        torch.zeros((1, 4), dtype=torch.bool),
        gamma=gamma,
        defer_margin=0.02,
        defer_scale=5.0,
    )
    assert bool(cf_w4.defer_wins[0].item()) is True
    assert float(cf_w4.weights[0].item()) > 0.0

    # Stochastic sibling trajectory: x_{g,0} = 0 -> noisy u_{g,0} = +0.4 -> x_{g,1} = +0.4 (needs u_{g,1} = -0.4!)
    x_stoch = torch.tensor([[0.0, 0.4, 0.0, 0.0]], dtype=torch.float32)  # (1, 4)
    x_defer = torch.zeros((1, 4), dtype=torch.float32)                    # det_defer's OWN [0, 4) states!
    mv_m4 = torch.ones((1, 4, 1), dtype=torch.bool)
    al4 = torch.ones((1, 4), dtype=torch.bool)

    # Confirm the OLD #819 bug would have punished recovery u_{g,1} = -0.4 and degraded feedback gain k!
    b_old = torch.tensor(0.2, requires_grad=True)
    k_old = torch.tensor(1.5, requires_grad=True)
    u_stoch_old = (b_old - k_old * x_stoch).unsqueeze(-1)
    assert float(u_stoch_old[0, 1, 0].item()) == pytest.approx(-0.4, abs=1e-6)
    u_stoch_old.retain_grad()
    loss_buggy = compute_defer_restraint_loss(u_stoch_old, mv_m4, al4, cf_w4.weights, 4, beta=beta)
    loss_buggy.backward()
    assert u_stoch_old.grad is not None and float(u_stoch_old.grad[0, 1, 0].item()) < 0.0
    assert k_old.grad is not None and float(k_old.grad.item()) > 0.0  # Buggy: pushes k DOWN, punishing recovery!

    # FIXED Case 1 (`W = 1`): exact common decision state s_0 ONLY -> ZERO grad on t=1 (x_{g,1}=+0.4) & dL/dk == 0!
    b_w1 = torch.tensor(0.2, requires_grad=True)
    k_w1 = torch.tensor(1.5, requires_grad=True)
    u_stoch_w1 = (b_w1 - k_w1 * x_stoch).unsqueeze(-1)
    u_stoch_w1.retain_grad()
    loss_w1 = compute_defer_restraint_loss(u_stoch_w1, mv_m4, al4, cf_w1.weights, 1, beta=beta)
    loss_w1.backward()
    assert u_stoch_w1.grad is not None
    assert float(u_stoch_w1.grad[0, 0, 0].item()) > 0.0, "t=0 (common s_0=0) must get positive restraint grad"
    assert float(u_stoch_w1.grad[0, 1:, 0].abs().max().item()) == 0.0, (
        "W=1 must produce identically 0.0 gradient on divergent stochastic state x_{g,1}=+0.4!"
    )
    assert b_w1.grad is not None and float(b_w1.grad.item()) > 0.0
    assert k_w1.grad is not None and float(k_w1.grad.item()) == 0.0

    # FIXED Case 2 (`W = 4 > 1`): evaluated strictly on det_defer's OWN [0, 4) states (`x = 0`) ->
    # ZERO grad on ANY divergent stochastic state `s_{g, t}` (`t >= 1`), `dL/dk == 0.0`, `dL/db > 0`!
    b_w4 = torch.tensor(0.2, requires_grad=True)
    k_w4 = torch.tensor(1.5, requires_grad=True)
    u_stoch_w4 = (b_w4 - k_w4 * x_stoch).unsqueeze(-1)
    u_stoch_w4.retain_grad()
    u_defer_w4 = (b_w4 - k_w4 * x_defer).unsqueeze(-1)
    loss_w4 = compute_defer_restraint_loss(u_defer_w4, mv_m4, al4, cf_w4.weights, 4, beta=beta)
    # Include a zero-weight dependency on u_stoch_w4 only to verify autograd yields exact 0.0 on stochastic states.
    (loss_w4 + 0.0 * u_stoch_w4.sum()).backward()
    assert u_stoch_w4.grad is not None
    assert float(u_stoch_w4.grad[0, 1:, 0].abs().max().item()) == 0.0, (
        "W>1 must NEVER propagate restraint gradient to divergent stochastic states s_{g,t} (t>=1)!"
    )
    assert b_w4.grad is not None and float(b_w4.grad.item()) > 0.0
    assert k_w4.grad is not None and float(k_w4.grad.item()) == 0.0


@pytest.mark.parametrize("shape_bucketing", [False, True])
def test_trainer_defer_restraint_zero_offstate_gradient_w1_and_w_gt1(
    tmp_path: Path, shape_bucketing: bool
) -> None:
    """End-to-end `RLOOV2Trainer` proof that neither `W = 1` nor `W = 4` leaks ANY gradient onto
    divergent stochastic rollout states `s_{g, t}` (`t >= 1`), including with `k0 > 0` prefix state:
      - Verifies `obs_features[:, 0]` is bit-exact identical across all `G` siblings AND identical
        to `det_defer`'s `t = 0` observation.
      - `W = 1`: zero extra `defer_obs_features` buffer, exact 0.0 sensitivity to arbitrary
        perturbations of stochastic `obs_features[:, 1:]`, exact parity with `det_defer[:, :1]`,
        and exact microbatch invariance.
      - `W = 4`: restraint evaluates strictly on `det_defer`'s own `[0, 4)` trajectory for active
        (`defer_unit_weight > 0`) units only (reusing `st_k0[active_u * G]`), giving exact 0.0
        sensitivity to ANY stochastic `obs_features[:, 1:]` perturbation, exact 0.0 sensitivity to
        inactive (`w == 0`) units, zero extra forward pass when `defer_unit_weight == 0`, exact
        microbatch invariance, and strict `ValueError` if `defer_obs_features` is missing.
    """
    pol = _tiny_policy(seed=8265)
    seed0 = RLOO_V2_TRAIN_SEED_MIN + 91_234
    tkt = SearchTicket(
        99, "hflash_linear", 0, "standard_v2", "6x3", (6, 3, 1, 1),
        None, None, None, "full", 4, "policy", False, False, 2, seed0, seed0 + 1, seed0 + 2,
    )
    tkt_b = SearchTicket(**{**tkt.__dict__, "prehistory_steps": 0})
    batch, state, _ = build_batch_for_search_ticket(tkt_b, steps=24, device="cpu")

    def _make_trainer(tag: str, defer_win: int, mb_units: int = 1) -> RLOOV2Trainer:
        c = RLOOV2TrainConfig(
            out_dir=str(tmp_path / f"{tag}_{int(shape_bucketing)}"),
            steps=1,
            seed=6401,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=3,
            t_bptt=10,
            t_tail=6,
            prefix_choices=(4,),
            ppo_epochs=1,
            target_kl=0.0,
            microbatch_units=mb_units,
            anchor_weight=0.0,
            defer_cf_weight=1.0,
            defer_cf_window=defer_win,
            shape_bucketing=shape_bucketing,
            cuda_graph_rollout=shape_bucketing,
            use_handover_curriculum=False,
            use_mother_graph=False,
            eval_mode="none",
            resume=None,
            lr=1e-3,
        )
        return RLOOV2Trainer(c, model=copy.deepcopy(pol))

    def _capture_step_grads(tr: RLOOV2Trainer, ro: dict[str, Any]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        captured: dict[str, torch.Tensor] = {}
        orig_step = tr.optimizer.step

        def _spy_opt_step(*args: Any, **kwargs: Any) -> Any:
            for name, p in tr.model.named_parameters():
                if p.grad is not None:
                    captured[name] = p.grad.detach().clone()
            return orig_step(*args, **kwargs)

        tr.optimizer.step = _spy_opt_step  # type: ignore[method-assign]
        try:
            res = tr.step_update(ro, lr_now=1e-3)
        finally:
            tr.optimizer.step = orig_step  # type: ignore[method-assign]
        return res, captured

    def _clone_ro(ro: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in ro.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.clone()
            elif isinstance(v, dict):
                out[k] = {sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            else:
                out[k] = v
        return out

    # Roll out both W=1 (default) and W=4 from the exact same post-prefix state (k0=4)
    tr_w1 = _make_trainer("w1_ro", defer_win=1)
    tr_w4 = _make_trainer("w4_ro", defer_win=4)
    ro_w1, _ = tr_w1._rollout_crn_group(
        batch, state, step_idx=0, prehistory_steps=4, prior_mode="full", quiet=False,
        domain="hflash_linear", family="standard_v2", env_seed=seed0, wired=False,
    )
    ro_w4, _ = tr_w4._rollout_crn_group(
        batch, state, step_idx=0, prehistory_steps=4, prior_mode="full", quiet=False,
        domain="hflash_linear", family="standard_v2", env_seed=seed0, wired=False,
    )

    U, G = int(ro_w1["B_u"]), int(ro_w1["G"])
    assert U == 2 and G == 3
    assert ro_w1["defer_cf_window"] == 1
    assert ro_w1["defer_obs_features"] is None
    assert ro_w1["defer_act_mask"] is None
    assert ro_w1["defer_alive_pre"] is None

    assert ro_w4["defer_cf_window"] == 4
    assert ro_w4["defer_obs_features"] is not None
    assert ro_w4["defer_act_mask"] is not None and tuple(ro_w4["defer_act_mask"].shape) == (U, 4, batch.nmv)
    assert ro_w4["defer_alive_pre"] is not None and tuple(ro_w4["defer_alive_pre"].shape) == (U, 4)

    # 1. Verify bit-exact identical common state s_0 at t=0 across ALL G siblings AND det_defer!
    for feat_k, feat_t in ro_w1["obs_features"].items():
        for u in range(U):
            ref_s0 = feat_t[u * G, 0]
            for g in range(1, G):
                assert torch.equal(feat_t[u * G + g, 0], ref_s0), (
                    f"Sibling g={g} of unit u={u} differed on common state s_0 ({feat_k})!"
                )
            assert torch.equal(ro_w4["defer_obs_features"][feat_k][u, 0], ref_s0), (
                f"det_defer t=0 differed from common state s_0 on ({feat_k})!"
            )

    # Zero out PPO adv so defer_restraint_loss is the SOLE source of gradients in step_update!
    # ---- CASE A: W = 1 ----
    ro_w1_base = _clone_ro(ro_w1)
    ro_w1_base["adv"] = torch.zeros_like(ro_w1_base["adv"])
    ro_w1_base["defer_unit_weight"] = torch.tensor([0.8, 0.0], dtype=torch.float32)

    ro_w1_pert = _clone_ro(ro_w1_base)
    # Inject massive divergent recovery states on ALL stochastic ticks t >= 1 (like x_{g,1} = +0.4)
    ro_w1_pert["obs_features"]["cv_feat"][:, 1:] += 3.5
    ro_w1_pert["obs_features"]["mv_feat"][:, 1:] -= 2.0

    u_w1_base, g_w1_base = _capture_step_grads(_make_trainer("w1_base", 1, mb_units=1), ro_w1_base)
    u_w1_pert, g_w1_pert = _capture_step_grads(_make_trainer("w1_pert", 1, mb_units=1), ro_w1_pert)
    u_w1_mb4, g_w1_mb4 = _capture_step_grads(_make_trainer("w1_mb4", 1, mb_units=4), ro_w1_base)

    assert u_w1_base["defer_loss"] > 0.0 and len(g_w1_base) > 0
    assert u_w1_pert["defer_loss"] == pytest.approx(u_w1_base["defer_loss"], rel=0.0, abs=1e-7)
    assert u_w1_pert["grad_norm"] == pytest.approx(u_w1_base["grad_norm"], rel=0.0, abs=1e-7)
    assert set(g_w1_base.keys()) == set(g_w1_pert.keys())
    for pn in g_w1_base:
        max_diff = float((g_w1_base[pn] - g_w1_pert[pn]).abs().max().item())
        assert max_diff == 0.0, f"W=1 leaked off-state t>=1 gradient into {pn}: max_diff={max_diff}"
    # Microbatch invariance for W=1
    assert u_w1_mb4["defer_loss"] == pytest.approx(u_w1_base["defer_loss"], rel=1e-5, abs=1e-7)
    assert u_w1_mb4["grad_norm"] == pytest.approx(u_w1_base["grad_norm"], rel=1e-4, abs=1e-6)

    # Also prove W=1 inline s_0 loss matches evaluating det_defer[:, :1] directly!
    tr_ref = _make_trainer("w1_ref", 1, mb_units=4)
    st_k0_ref = tr_ref._build_prefix_state(
        tr_ref.model, ro_w4["prefix"], U, G, 4, 10, 6, compact_ms=bool(ro_w4["compact_ms"]), use_batch_buckets=True
    )
    assert st_k0_ref is not None
    st_u_ref = M6Policy.select_state(st_k0_ref, torch.arange(0, U * G, G, dtype=torch.long))
    din_1 = tuple(ro_w4["defer_obs_features"][k][:, :1] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
    out_ref_1 = tr_ref._forward_seq_bucketed(
        tr_ref.model, *din_1, state=st_u_ref, grad_ckpt=False, compact_ms=bool(ro_w4["compact_ms"]), use_batch_buckets=True
    )
    l_ref_1 = compute_defer_restraint_loss(
        out_ref_1["a_can"].float(),
        ro_w4["defer_act_mask"][:, :1],
        ro_w4["defer_alive_pre"][:, :1],
        torch.tensor([0.8, 0.0], dtype=torch.float32),
        1,
        beta=0.05,
    )
    assert float(l_ref_1.item()) == pytest.approx(u_w1_base["defer_loss"], rel=1e-5, abs=1e-7)

    # ---- CASE B: W = 4 (W > 1) ----
    ro_w4_base = _clone_ro(ro_w4)
    ro_w4_base["adv"] = torch.zeros_like(ro_w4_base["adv"])
    ro_w4_base["defer_unit_weight"] = torch.tensor([0.8, 0.0], dtype=torch.float32)

    ro_w4_pert_stoch = _clone_ro(ro_w4_base)
    # Perturb ALL divergent stochastic states t >= 1 heavily -> MUST change defer_loss & grads by exact 0.0!
    ro_w4_pert_stoch["obs_features"]["cv_feat"][:, 1:] += 3.5
    ro_w4_pert_stoch["obs_features"]["mv_feat"][:, 1:] -= 2.0

    ro_w4_pert_inactive_def = _clone_ro(ro_w4_base)
    # Perturb det_defer of INACTIVE unit 1 (w=0.0) -> MUST change defer_loss & grads by exact 0.0!
    ro_w4_pert_inactive_def["defer_obs_features"]["cv_feat"][1, 1:] += 3.5

    ro_w4_pert_active_def = _clone_ro(ro_w4_base)
    # Perturb det_defer of ACTIVE unit 0 (w=0.8) -> MUST change defer_loss & grads!
    ro_w4_pert_active_def["defer_obs_features"]["cv_feat"][0, 1:] += 3.5

    u_w4_base, g_w4_base = _capture_step_grads(_make_trainer("w4_base", 4, mb_units=1), ro_w4_base)
    u_w4_pert_stoch, g_w4_pert_stoch = _capture_step_grads(_make_trainer("w4_p_st", 4, mb_units=1), ro_w4_pert_stoch)
    u_w4_pert_inact, g_w4_pert_inact = _capture_step_grads(_make_trainer("w4_p_in", 4, mb_units=1), ro_w4_pert_inactive_def)
    u_w4_pert_act, g_w4_pert_act = _capture_step_grads(_make_trainer("w4_p_ac", 4, mb_units=1), ro_w4_pert_active_def)

    assert u_w4_base["defer_loss"] > 0.0 and len(g_w4_base) > 0
    assert u_w4_pert_stoch["defer_loss"] == pytest.approx(u_w4_base["defer_loss"], rel=0.0, abs=1e-7)
    assert u_w4_pert_inact["defer_loss"] == pytest.approx(u_w4_base["defer_loss"], rel=0.0, abs=1e-7)
    assert set(g_w4_base.keys()) == set(g_w4_pert_stoch.keys()) == set(g_w4_pert_inact.keys())
    for pn in g_w4_base:
        assert float((g_w4_base[pn] - g_w4_pert_stoch[pn]).abs().max().item()) == 0.0, (
            f"W=4 leaked divergent stochastic t>=1 gradient into {pn}!"
        )
        assert float((g_w4_base[pn] - g_w4_pert_inact[pn]).abs().max().item()) == 0.0, (
            f"W=4 leaked inactive unit (w=0) gradient into {pn}!"
        )

    # Confirm active unit's det_defer [1, W) states ARE genuinely supervised!
    max_active_grad_delta = max(
        float((g_w4_base[pn] - g_w4_pert_act[pn]).abs().max().item()) for pn in g_w4_base
    )
    assert max_active_grad_delta > 1e-5, "Expected active unit's det_defer [1, W) states to drive restraint gradients!"

    # Microbatch invariance for W=4 with both partial ([0.8, 0.0]) and full ([0.8, 0.3]) active units
    for w_vec, tag in (([0.8, 0.0], "part"), ([0.8, 0.3], "full")):
        ro_mb = _clone_ro(ro_w4_base)
        ro_mb["defer_unit_weight"] = torch.tensor(w_vec, dtype=torch.float32)
        u_m1, _ = _capture_step_grads(_make_trainer(f"w4_{tag}_m1", 4, mb_units=1), ro_mb)
        u_m4, _ = _capture_step_grads(_make_trainer(f"w4_{tag}_m4", 4, mb_units=4), ro_mb)
        assert u_m1["defer_loss"] == pytest.approx(u_m4["defer_loss"], rel=1e-5, abs=1e-7)
        assert u_m1["grad_norm"] == pytest.approx(u_m4["grad_norm"], rel=1e-4, abs=1e-6)

    # Zero-weight fast skip: when defer_unit_weight == [0, 0], W=4 runs ZERO extra det_defer forward pass!
    ro_w4_zero = _clone_ro(ro_w4_base)
    ro_w4_zero["defer_unit_weight"] = torch.zeros((U,), dtype=torch.float32)
    tr_z = _make_trainer("w4_zero", 4, mb_units=4)
    tr_a = _make_trainer("w4_act", 4, mb_units=4)

    def _count_model_seq_calls(tr_obj: RLOOV2Trainer, ro_in: dict[str, Any]) -> tuple[dict[str, Any], int]:
        n_calls = 0
        orig_fwd = tr_obj._forward_seq_bucketed

        def _spy_fwd(mod: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal n_calls
            if mod is tr_obj.model and kwargs.get("unpad_state", False) is False:
                n_calls += 1
            return orig_fwd(mod, *args, **kwargs)

        tr_obj._forward_seq_bucketed = _spy_fwd  # type: ignore[method-assign]
        try:
            res = tr_obj.step_update(ro_in, lr_now=1e-3)
        finally:
            tr_obj._forward_seq_bucketed = orig_fwd  # type: ignore[method-assign]
        return res, n_calls

    u_z, calls_z = _count_model_seq_calls(tr_z, ro_w4_zero)
    u_a, calls_a = _count_model_seq_calls(tr_a, ro_w4_base)
    assert u_z["defer_loss"] == 0.0
    assert calls_a == calls_z + 1, f"Expected exactly 1 extra tiny det_defer forward pass only when w>0, got {calls_a} vs {calls_z}"

    # Strict guard: W > 1 with positive defer_unit_weight and missing defer_obs_features MUST raise ValueError!
    ro_bad = _clone_ro(ro_w4_base)
    ro_bad["defer_obs_features"] = None
    with pytest.raises(ValueError, match="defer_obs_features"):
        _make_trainer("w4_bad", 4, mb_units=4).step_update(ro_bad, lr_now=1e-3)
