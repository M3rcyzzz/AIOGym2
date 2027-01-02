"""CPU regression tests for W28 Phase 2 CRN-RLOO failure-mode & V2 parity fixes."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import warnings

import pytest
import torch

from aio.m6.day1_curriculum import (
    DAY1_INNER_PI_MISTUNE_PROB,
    DAY1_OUTER_PI_CERT_PROB,
    DAY1_OUTER_PI_CROSS_PV_PROB,
    DAY1_WIRED_RICH_PROFILE,
    DAY1_WIRING_MODE_WEIGHTS,
    sample_day1_wired_rich_ticket,
)
from aio.m6.rloo_v2_trainer import (
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    _build_continuous_handover_batch,
    save_rloo_v2_deploy_checkpoint,
)
import aio.m6.rloo_v2_trainer as rloo_v2_tr
import aio.m6.trainer as m6_tr
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _compute_anchor_returns_and_advantages,
    sample_phase2_ticket,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from hflash.core.types import L_FAIL
from tests.test_m6_trainer import _build_wiring_modes_batch, _fast_linear_ticket


def test_day1_comp_slot_inner_pi_mistune_parity() -> None:
    """Wired non-quiet `hflash_comp` tickets in `day1_wired_rich` must propagate `inner_pi_mistune_prob`."""
    tkts = [
        sample_day1_wired_rich_ticket(
            i,
            base_seed=7301,
            batch_size=8,
            max_batch_24=4,
            max_batch_48=2,
            max_batch_mech=4,
            use_work_order=True,
            use_mother_graph=True,
            include_siso=True,
            quiet_prob=0.14,
        )
        for i in range(200)
    ]
    comp_wired_active = [t for t in tkts if t.domain == "hflash_comp" and t.use_work_order and not t.quiet]
    comp_quiet_or_unw = [t for t in tkts if t.domain == "hflash_comp" and (t.quiet or not t.use_work_order)]
    assert len(comp_wired_active) > 0, "Expected wired non-quiet hflash_comp tickets in 200 draws"
    assert all(
        math.isclose(t.inner_pi_mistune_prob, DAY1_INNER_PI_MISTUNE_PROB, rel_tol=1e-9)
        for t in comp_wired_active
    )
    assert all(t.inner_pi_mistune_prob == 0.0 for t in comp_quiet_or_unw)


def test_rloo_v2_continuous_handover_day1_wired_rich_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Continuous-scale wired handover batches in `RLOOV2Trainer` propagate Day-1 wiring params under `day1_wired_rich`."""
    captured: list[Any] = []
    orig_build_recipe = rloo_v2_tr._build_work_order_recipe

    def _spy_recipe(ticket: Any, *, steps: int) -> Any:
        captured.append(ticket)
        return orig_build_recipe(ticket, steps=steps)

    monkeypatch.setattr(rloo_v2_tr, "_build_work_order_recipe", _spy_recipe)

    cfg_day1 = RLOOV2TrainConfig(
        sampling_profile=DAY1_WIRED_RICH_PROFILE,
        batch_units=2,
        max_units_24=2,
        max_units_48=1,
        t_bptt=4,
        t_tail=0,
        prefix_choices=(0,),
        handover_max_loops=6,
        seed=7301,
        use_work_order=True,
    )
    # Find a deterministic step where continuous handover picks wired=True and quiet=False
    found_active = False
    for idx in range(40):
        captured.clear()
        _, _, meta = _build_continuous_handover_batch(idx, cfg_day1, device=torch.device("cpu"))
        if meta["wired"] and not meta["quiet"]:
            assert len(captured) == 1
            t = captured[0]
            assert math.isclose(t.outer_pi_certified_dir_prob, DAY1_OUTER_PI_CERT_PROB, rel_tol=1e-9)
            assert t.wiring_mode_weights == DAY1_WIRING_MODE_WEIGHTS
            assert math.isclose(t.outer_pi_cross_pv_cascade_prob, DAY1_OUTER_PI_CROSS_PV_PROB, rel_tol=1e-9)
            assert math.isclose(t.inner_pi_mistune_prob, DAY1_INNER_PI_MISTUNE_PROB, rel_tol=1e-9)
            found_active = True
            # Legacy profile must remain 0.0 / None on the exact same draw
            cfg_leg = RLOOV2TrainConfig(
                sampling_profile="legacy",
                batch_units=2,
                max_units_24=2,
                max_units_48=1,
                t_bptt=4,
                t_tail=0,
                prefix_choices=(0,),
                handover_max_loops=6,
                seed=7301,
                use_work_order=True,
            )
            captured.clear()
            _build_continuous_handover_batch(idx, cfg_leg, device=torch.device("cpu"))
            assert len(captured) == 1
            tl = captured[0]
            assert tl.outer_pi_certified_dir_prob == 0.0
            assert tl.wiring_mode_weights is None
            assert tl.outer_pi_cross_pv_cascade_prob == 0.0
            assert tl.inner_pi_mistune_prob == 0.0
            break
    assert found_active, "Expected at least one wired active continuous handover draw in 40 steps"


def test_rloo_v2_anchor_loss_respects_custom_box_v2_coeffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`RLOOV2Trainer` forwards `m6_cfg.box_v2_linear/cubic` to `delta_box` anchor loss helpers."""
    seen_eval: list[tuple[float, float]] = []
    seen_upd: list[tuple[float, float]] = []
    orig_eval = rloo_v2_tr.compute_delta_box_anchor_loss
    orig_upd = rloo_v2_tr.compute_delta_box_anchor_loss_with_breakdown

    def _spy_eval(*args: Any, **kwargs: Any) -> Any:
        seen_eval.append((float(kwargs["box_v2_linear"]), float(kwargs["box_v2_cubic"])))
        return orig_eval(*args, **kwargs)

    def _spy_upd(*args: Any, **kwargs: Any) -> Any:
        seen_upd.append((float(kwargs["box_v2_linear"]), float(kwargs["box_v2_cubic"])))
        return orig_upd(*args, **kwargs)

    monkeypatch.setattr(rloo_v2_tr, "compute_delta_box_anchor_loss", _spy_eval)
    monkeypatch.setattr(rloo_v2_tr, "compute_delta_box_anchor_loss_with_breakdown", _spy_upd)

    pol = M7DeepPolicy(
        M7DeepConfig(
            d_ch=32,
            d_edge=16,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            obs_version="clean_v3",
            action_space="box_v2",
            max_lag=32,
            temp_window=16,
            use_latent_readout=True,
            n_readout_iters=1,
            box_v2_linear=0.11,
            box_v2_cubic=0.39,
        )
    )
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "custom_box"),
        steps=1,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=0,
        prefix_choices=(0,),
        ppo_epochs=1,
        anchor_space="delta_box",
        anchor_weight=0.25,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        eval_every=0,
        eval_mode="none",
        full_eval_steps=(),
        save_every=0,
        resume=None,
    )
    tr = RLOOV2Trainer(
        cfg,
        model=pol,
        ticket_sampler=lambda i, _c: _fast_linear_ticket(10 + i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    batch, state, meta = tr._sample_and_build_batch(0)
    rollout, _ = tr._rollout_crn_group(batch, state, step_idx=0, prehistory_steps=0, prior_mode="full")
    _ = tr.evaluate_anchor_loss(rollout)
    _ = tr.step_update(rollout)
    assert seen_eval and all(math.isclose(a, 0.11) and math.isclose(b, 0.39) for a, b in seen_eval)
    assert seen_upd and all(math.isclose(a, 0.11) and math.isclose(b, 0.39) for a, b in seen_upd)


def test_sample_phase2_ticket_day1_wired_rich_parity_and_legacy_untouched() -> None:
    """`sample_phase2_ticket` preserves full Day-1 curriculum/wiring parity under `b3_profile='day1_wired_rich'`."""
    cfg_d1 = M6TrainConfig(
        seed=7301,
        b3_profile=DAY1_WIRED_RICH_PROFILE,
        warm_history_mode="auto",
        phase2_batch_units=12,
        phase2_max_units_48=2,
        phase2_max_units_mech=6,
        phase2_prefix_choices=(0, 32, 64, 128),
        use_work_order=True,
        use_mother_graph=True,
        include_siso=True,
    )
    tkts = [sample_phase2_ticket(i, cfg_d1) for i in range(160)]
    # 1. Full-prior majority restored (legacy was only 15% full / 45% none!)
    full_frac = sum(1 for t in tkts if t.prior_mode == "full") / len(tkts)
    none_frac = sum(1 for t in tkts if t.prior_mode == "none") / len(tkts)
    assert full_frac >= 0.55, f"Expected full-prior majority >=55%, got {full_frac:.3f}"
    assert none_frac <= 0.25, f"Expected blind prior <=25%, got {none_frac:.3f}"
    # 2. Wired parity: certified outer_pi, cross-PV cascade, inner-PI mistuning, wiring weights all active
    wired_active = [t for t in tkts if t.use_work_order and not t.quiet]
    assert len(wired_active) >= 60
    assert all(math.isclose(t.outer_pi_certified_dir_prob, DAY1_OUTER_PI_CERT_PROB) for t in wired_active)
    assert all(math.isclose(t.outer_pi_cross_pv_cascade_prob, DAY1_OUTER_PI_CROSS_PV_PROB) for t in wired_active)
    assert all(math.isclose(t.inner_pi_mistune_prob, DAY1_INNER_PI_MISTUNE_PROB) for t in wired_active)
    assert all(t.wiring_mode_weights == DAY1_WIRING_MODE_WEIGHTS for t in wired_active)
    # 3. Excludes safety_trip_unstable and uses natural_rich warm history
    assert not any(t.family == "safety_trip_unstable" for t in tkts)
    assert any(t.prehistory_mode == "warm_natural" for t in tkts)
    assert all(t.prehistory_mode == "quiet_calm" for t in tkts if t.quiet)

    # Legacy b3_profile="legacy" keeps exact legacy deck (45% blind, 15% full)
    cfg_leg = M6TrainConfig(seed=7301, b3_profile="legacy")
    leg_tkts = [sample_phase2_ticket(i, cfg_leg) for i in range(100)]
    leg_none = sum(1 for t in leg_tkts if t.prior_mode == "none") / len(leg_tkts)
    assert math.isclose(leg_none, 0.45, abs_tol=0.02)
    assert all(t.outer_pi_cross_pv_cascade_prob == 0.0 and t.inner_pi_mistune_prob == 0.0 for t in leg_tkts)


def test_compute_anchor_returns_dead_peer_and_dead_anchor_safety() -> None:
    """Dead exploring forks must NOT poison `rms` for surviving forks, and dead anchor ticks must zero out `adv`."""
    # B_u=2, G=4, H=10
    # Unit 0: anchor g=0 alive (cost=2), g=1 trips at t=2 (dead t>=3), g=2 alive (cost=1), g=3 alive (cost=4)
    # Unit 1: anchor g=0 trips at t=2 (dead t>=3), g=1..3 alive (costs=1,2,3)
    H = 10
    costs_a = torch.zeros((8, H), dtype=torch.float32)
    costs_a[0] = 2.0
    costs_a[1, :2] = 2.0
    costs_a[1, 2:] = float(L_FAIL)
    costs_a[2] = 1.0
    costs_a[3] = 4.0
    costs_a[4, :2] = 2.0
    costs_a[4, 2:] = float(L_FAIL)
    costs_a[5] = 1.0
    costs_a[6] = 2.0
    costs_a[7] = 3.0

    alive = torch.ones((8, H), dtype=torch.bool)
    alive[1, 3:] = False  # unit 0, explorer g=1 dead after t=2
    alive[4, 3:] = False  # unit 1, anchor g=0 dead after t=2

    costs_b = costs_a.clone()
    costs_b[1, 3:] = 50_000.0  # extreme dead-corpse cost on dead ticks t>=3

    _, adv_a = _compute_anchor_returns_and_advantages(costs_a, alive, G=4, gamma=0.99)
    _, adv_b = _compute_anchor_returns_and_advantages(costs_b, alive, G=4, gamma=0.99)
    aa = adv_a.reshape(2, 4, H)
    ab = adv_b.reshape(2, 4, H)

    # At t >= 3 on Unit 0: dead explorer g=1 has 0.0 adv AND shifting its dead cost 100x causes EXACT 0.0 shift on survivors!
    assert torch.all(aa[0, 1, 3:] == 0.0)
    assert float((aa[0, 2:, 3:] - ab[0, 2:, 3:]).abs().max().item()) == 0.0
    assert bool((aa[0, 2, 3:] > 0.5).all().item())
    assert bool((aa[0, 3, 3:] < -0.5).all().item())

    # At t >= 3 on Unit 1: anchor g=0 is dead -> NO spurious +1.0 advantages on exploring forks!
    assert torch.all(aa[1, :, 3:] == 0.0)
    # At t <= 2 on Unit 1: anchor is still alive when it trips -> surviving forks beat tripping anchor (>0)
    assert bool((aa[1, 1:, :3] > 0.5).all().item())


def test_phase2_rloo_outer_pi_x_quiet_kl_mult_no_collision_and_quiet_episode_flag(
    tmp_path: Path,
) -> None:
    """Active `outer_pi_sp` ports with `|mu0|<0.02` must NOT get `outer_pi_kl_mult * quiet_kl_mult` collision."""
    def _builder_mixed(t: Any, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        return _build_wiring_modes_batch(("mixed_direct_sp",) * 4, seed=t.env_seed, wo_seed=t.wo_seed, steps=steps)

    def _mk(name: str, *, opi_m: float, q_m: float) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / name), seed=6701, device="cpu", bf16=False, grad_ckpt=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=4,
            phase2_horizon=6, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
            phase2_kl_coef=0.5, phase2_ent_coef=0.0,
            phase2_outer_pi_kl_mult=opi_m, phase2_quiet_kl_mult=q_m,
            update_micro_batch=8, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        tr = M6Trainer(
            cfg,
            phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(50 + idx, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4),
            batch_builder=_builder_mixed,
        )
        with torch.no_grad():
            tr.anchor_policy.mu_head[3].weight.zero_()  # type: ignore[union-attr]
            tr.anchor_policy.mu_head[3].bias.zero_()    # type: ignore[union-attr]
            tr.policy.log_std_head.bias.add_(0.25)
        return tr

    tr_base = _mk("base", opi_m=1.0, q_m=1.0)
    ro, _ = tr_base.phase2_collect(0)
    assert ro["quiet"] is False
    opi_bm = ro["outer_pi_bm"]
    assert bool(opi_bm.any().item()) and bool((~opi_bm).any().item())

    # Active episode: outer_pi_kl_mult=0.0, quiet_kl_mult=3.0 -> outer_pi gets 0.0 (NOT 0.0*3 or 3.0), other gets 3.0
    tr_zero_opi = _mk("zero_opi_q3", opi_m=0.0, q_m=3.0)
    tr_zero_opi_q1 = _mk("zero_opi_q1", opi_m=0.0, q_m=1.0)
    u_z3 = tr_zero_opi.phase2_update(ro, lr_now=0.0)
    u_z1 = tr_zero_opi_q1.phase2_update(ro, lr_now=0.0)
    assert u_z3["kl_ema"] == pytest.approx(3.0 * u_z1["kl_ema"], rel=1e-4)

    # Compare (opi=2.0, q=3.0) vs (opi=2.0, q=1.0) + (opi=0.0, q=3.0) - (opi=0.0, q=1.0):
    # Without collision, delta(q: 1->3) affects ONLY non-outer_pi ports, identical to opi=0!
    tr_2_3 = _mk("opi2_q3", opi_m=2.0, q_m=3.0)
    tr_2_1 = _mk("opi2_q1", opi_m=2.0, q_m=1.0)
    u_23 = tr_2_3.phase2_update(ro, lr_now=0.0)
    u_21 = tr_2_1.phase2_update(ro, lr_now=0.0)
    assert (u_23["kl_ema"] - u_21["kl_ema"]) == pytest.approx(u_z3["kl_ema"] - u_z1["kl_ema"], rel=1e-4)

    # Quiet episode (`quiet=True`): ALL ports (including outer_pi) get quiet_kl_mult=3.0!
    ro_quiet = {**ro, "quiet": True}
    u_q_all = tr_2_3.phase2_update(ro_quiet, lr_now=0.0)
    u_b_all = tr_base.phase2_update(ro_quiet, lr_now=0.0)
    assert u_q_all["kl_ema"] == pytest.approx(3.0 * u_b_all["kl_ema"], rel=1e-4)


def test_phase2_aux_coef_warns_in_rloo_mode_not_silent_noop(tmp_path: Path) -> None:
    """Passing `phase2_aux_coef > 0` with `phase2_algo='rloo'` must emit a clear warning on Phase 2 entry."""
    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "warn_aux"), seed=6702, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_algo="rloo", phase2_aux_coef=0.15, phase2_iters=1,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = M6Trainer(cfg)
    assert tr.aux_heads is None
    assert any("phase2_aux_coef" in str(w.message) for w in rec), f"Expected UserWarning, got {[str(w.message) for w in rec]}"


def test_phase2_collect_warm_natural_and_quiet_calm_prehistory_e2e(tmp_path: Path) -> None:
    """`phase2_collect` executes `WarmHistoryGenerator` on `warm_natural` and zero-hold on `quiet_calm`."""
    t_warm = _fast_linear_ticket(71, prior_mode="full", prehistory_steps=6, batch_size=2)
    t_warm = m6_tr.SearchTicket(**{**m6_tr.asdict(t_warm), "prehistory_mode": "warm_natural", "quiet": False})
    t_calm = _fast_linear_ticket(72, prior_mode="full", prehistory_steps=6, batch_size=2)
    t_calm = m6_tr.SearchTicket(**{**m6_tr.asdict(t_calm), "prehistory_mode": "quiet_calm", "quiet": True})

    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_warm_calm"), seed=6703, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_iters=2, phase2_groups=2, phase2_batch_units=2,
        phase2_horizon=6, phase2_ppo_epochs=1, phase2_prefix_choices=(6,),
        phase2_quiet_kl_mult=3.0, update_micro_batch=4,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tkts = [t_warm, t_calm]
    tr = M6Trainer(cfg, phase2_ticket_sampler=lambda i, _c: tkts[i % 2])
    ro_w, cs_w = tr.phase2_collect(0)
    us_w = tr.phase2_update(ro_w, lr_now=1e-5)
    assert ro_w["quiet"] is False and ro_w["prefix"] is not None and ro_w["prefix"]["cv_feat"].shape[1] == 6
    assert math.isfinite(us_w["loss_total"]) and math.isfinite(cs_w["op_cost"])

    ro_c, cs_c = tr.phase2_collect(1)
    us_c = tr.phase2_update(ro_c, lr_now=1e-5)
    assert ro_c["quiet"] is True and ro_c["prefix"] is not None and ro_c["prefix"]["cv_feat"].shape[1] == 6
    assert math.isfinite(us_c["loss_total"]) and math.isfinite(cs_c["op_cost"])


def test_m7_deep_rloo_v2_day1_wired_rich_4slot_grad_accum_cpu_e2e(tmp_path: Path) -> None:
    """End-to-end CPU smoke of the recommended Phase 2 V2 recipe (`RLOOV2Trainer` + `M7DeepPolicy` + `day1_wired_rich` + `grad_accum=4`)."""
    tiny_m7 = M7DeepPolicy(
        M7DeepConfig(
            d_ch=32, d_edge=16, n_layers=1, n_heads=2, d_ff=64,
            obs_version="clean_v3", action_space="box_v2",
            max_lag=32, temp_window=16, use_latent_readout=True, n_readout_iters=1,
        )
    )
    init_ckpt = tmp_path / "best_full720.pt"
    save_rloo_v2_deploy_checkpoint(tiny_m7, init_ckpt, checkpoint_step=500)

    cfg = RLOOV2TrainConfig(
        init_from=str(init_ckpt),
        arch="auto",
        out_dir=str(tmp_path / "p2_v2_m7"),
        steps=1,
        seed=7302,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        max_units_24=1,
        max_units_48=1,
        max_units_mech=1,
        group_size=2,
        t_bptt=4,
        t_tail=4,
        gamma=0.996,
        ar1_rho=0.88,
        sigma_min=0.08,
        sigma_max=0.16,
        sigma_init=0.12,
        max_explore_mvs=4,
        ppo_epochs=1,
        target_kl=0.015,
        grad_accum_batches=4,
        anchor_space="y_tanh",
        anchor_weight=0.25,
        anchor_quiet_mult=3.0,
        anchor_outer_pi_mult=2.0,
        op_std_floor=0.5,
        quiet_op_std_floor=0.05,
        surv_weight=4.0,
        surv_std_floor=0.15,
        sampling_profile=DAY1_WIRED_RICH_PROFILE,
        warm_history_mode="natural_rich",
        exclude_unstable_trip=True,
        mainline_quiet_prob=0.16,
        handover_continuous_prob=0.0,
        event_timing_aug_prob=0.35,
        prefix_choices=(0, 4),
        eval_every=0,
        eval_mode="none",
        full_eval_steps=(),
        save_every=1,
        resume=None,
    )
    tr = RLOOV2Trainer(cfg)
    assert tr.is_m7_deep is True
    # Use tiny linear shapes across all 4 slots so CPU test runs in seconds while exercising full 4-slot grad_accum
    tr.ticket_sampler = lambda idx, c: _fast_linear_ticket(
        100 + idx, prior_mode=("full" if idx % 4 != 3 else "none"), use_work_order=(idx % 4 == 1), prehistory_steps=4, batch_size=2
    )
    summary = tr.train()
    assert summary["completed_step"] == 1
    lm = summary["last_metrics"]
    assert lm["grad_accum_batches"] == 4
    assert lm["anchor_space"] == "y_tanh"
    assert lm["arch"] == "m7_deep"
    assert math.isfinite(lm["loss_total"]) and math.isfinite(lm["anchor_loss"])
