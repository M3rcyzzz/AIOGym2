"""Comprehensive end-to-end verification suite for AIO M.6 two-phase trainer & CLI.

Covers:
  1. `--m6-flagship` CLI parsing, preset defaults, and explicit flag overrides (`scripts/train_m6.py`).
  2. `build_m6_optimizer` 4-group `MuonAdamW` & `build_phase2_optimizer` exact μP readout width scaling.
  3. Smooth DAgger schedule (`phase1_student_prob`) and exact RLOO advantage math (`_compute_rloo_returns_and_advantages`).
  4. Strict Phase 1 Art. 3 blind masking, `ROLE_OUTER_PI_SP` masking, and quiet-ticket Hold filter.
  5. Phase 2 CRN fork cloning: bit-exact identical observations, policy outputs & costs under identical actions.
  6. Full end-to-end CPU training: Phase 1 (2 steps) -> `--resume AUTO` -> Phase 2 (step 3) -> `--resume AUTO`
     -> Phase 2 (step 4) with tiny `size="small"`, `B=4`, `episode_steps=24`, `phase2_horizon=16`, `G=2`:
       - Finite losses & non-zero gradients in BOTH Phase 1 and Phase 2;
       - Phase 1 -> Phase 2 handoff drops Oracle & `M6AuxPhysicsHeads` cleanly;
       - Deploy-only `actor.pt` / `best_actor.pt` / `best_full720.pt` pass `load_m6_controller` + zero-leakage audit;
       - `config.json`, `metrics.jsonl`, `eval_history.jsonl`, `eval_full_720_step*.json`, `best_full720_eval.json`
         parse cleanly through `monitoring.train_status` (`trainer == "m6"`, exact capped `[-100, 120]` score,
         canonical `AIO M.6.<params> · seed <N>` label).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.m5_trainer import M5Ticket, build_hflash_batch_for_ticket
from aio.m6.curriculum_defs import SearchDistillConfig, SearchTicket, build_batch_for_search_ticket
from aio.m6.curriculum_defs import compute_outer_pi_sp_mask
from aio.m6 import (
    AIOM6PublicController,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    extract_m6_step_features,
    load_m6_controller,
)
from aio.m6.trainer import (
    BLIND_START,
    BLIND_WEIGHT,
    M6TrainConfig,
    M6Trainer,
    _clip_m6_grads,
    _compute_anchor_returns_and_advantages,
    _compute_rloo_returns_and_advantages,
    _expand_obs_tracker,
    build_m6_optimizer,
    build_phase2_optimizer,
    phase1_lr_at,
    phase1_student_prob,
    phase2_ema_tau,
    phase2_teacher_weight,
    resolve_micro_batch,
    resolve_phase2_fork_shift,
    resolve_phase2_tail_horizon,
    sample_phase2_ticket,
    should_use_grad_ckpt,
)
from aio.train import MuonAdamW
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
from monitoring import train_status as ts
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _fast_linear_ticket(
    iter_idx: int,
    *,
    prior_mode: str = "full",
    quiet: bool = False,
    use_work_order: bool = False,
    prehistory_steps: int = 4,
    batch_size: int = 4,
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode=("prbs" if prior_mode == "none" else "pi"),
        quiet=bool(quiet),
        use_work_order=bool(use_work_order),
        batch_size=int(batch_size),
        env_seed=20_000_000 + int(iter_idx) * 17,
        wo_seed=30_000_000 + int(iter_idx) * 19,
        search_seed=40_000_000 + int(iter_idx) * 23,
    )


# ==============================================================================
# 1. CLI `--m6-flagship` Preset & Explicit Flag Overrides
# ==============================================================================
def test_m6_cli_flagship_preset_and_explicit_overrides() -> None:
    ap = build_arg_parser()

    # Pure flagship preset (`~250M` Constitution §3.7 baseline)
    cfg = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--out", "runs/m6_flagship250m_s6001"]))
    cfg_default = M6TrainConfig()
    assert cfg.size == "flagship"
    assert cfg.stage == "all"
    assert cfg.phase1_iters == 500 and cfg_default.phase1_iters == 500
    assert cfg.phase2_iters == 160 and cfg_default.phase2_iters == 160
    assert cfg.planned_total_steps == 660 and cfg_default.planned_total_steps == 660
    assert math.isclose(cfg.phase1_lr, 1.5e-4, rel_tol=1e-9)
    assert math.isclose(cfg.muon_lr_mult, 2.0, rel_tol=1e-9)
    assert math.isclose(cfg.routing_lr_mult, 3.0, rel_tol=1e-9)
    assert math.isclose(cfg.aux_coef, 0.20, rel_tol=1e-9)
    assert cfg.recent_ring_size == 12 and cfg_default.recent_ring_size == 12
    assert cfg.lr_warmup_steps == 10
    assert math.isclose(cfg.phase2_lr, 2e-5, rel_tol=1e-9)
    assert cfg.phase1_batch_size == 64
    assert cfg.update_micro_batch == 16 and cfg.update_micro_batch_24 == 8 and cfg.update_micro_batch_48 == 4
    assert cfg.grad_ckpt is True and cfg.grad_ckpt_min_nodes == 48
    assert resolve_micro_batch(12, cfg) == 16
    assert resolve_micro_batch(24, cfg) == 8
    assert resolve_micro_batch(48, cfg) == 4
    assert should_use_grad_ckpt(12, 5, cfg) is True
    assert should_use_grad_ckpt(24, 10, cfg) is True
    assert should_use_grad_ckpt(48, 20, cfg) is True
    cfg_auto_gc = M6TrainConfig(grad_ckpt=None)
    assert should_use_grad_ckpt(12, 5, cfg_auto_gc) is False
    assert should_use_grad_ckpt(24, 10, cfg_auto_gc) is False
    assert should_use_grad_ckpt(48, 20, cfg_auto_gc) is True
    assert math.isclose(phase1_lr_at(1, 500, 1.5e-4, 10), 1.5e-5, rel_tol=1e-9)
    assert math.isclose(phase1_lr_at(10, 500, 1.5e-4, 10), 1.5e-4, rel_tol=1e-9)
    assert math.isclose(phase1_lr_at(500, 500, 1.5e-4, 10), 1.5e-4 * 0.15, rel_tol=1e-9)
    assert math.isclose(phase2_ema_tau(0.015, 6), 1.0 - (1.0 - 0.015) ** 6, rel_tol=1e-12)
    assert math.isclose(phase2_ema_tau(0.015, 1), 0.015, rel_tol=1e-12)
    assert cfg.eval_every == 25
    assert cfg.full_eval_steps == (50, 120, 200, 350, 500, 580, 660)
    assert cfg_default.full_eval_steps == (50, 120, 200, 350, 500, 580, 660)
    assert cfg.phase2_prefix_choices == (0, 32, 64, 128) and cfg_default.phase2_prefix_choices == (0, 32, 64, 128)
    assert math.isclose(cfg.phase2_outer_pi_kl_mult, 1.0, rel_tol=1e-9) and math.isclose(cfg_default.phase2_outer_pi_kl_mult, 1.0, rel_tol=1e-9)
    assert math.isclose(cfg.phase2_teacher_anneal_from, 0.7, rel_tol=1e-9) and math.isclose(cfg_default.phase2_teacher_anneal_from, 0.7, rel_tol=1e-9)
    assert math.isclose(cfg.phase2_teacher_anneal_to, 0.0, rel_tol=1e-9) and math.isclose(cfg_default.phase2_teacher_anneal_to, 0.0, rel_tol=1e-9)
    assert 0 in cfg.phase2_prefix_choices
    p2_blind_zero = [
        t for t in (sample_phase2_ticket(i, cfg) for i in range(cfg.phase2_iters))
        if t.prior_mode == "none" and t.prehistory_steps == 0
    ]
    assert len(p2_blind_zero) > 0, "Default Phase 2 schedule MUST include cold-start (k0=0) blind rollouts"
    assert cfg.bf16 is True
    assert cfg.env_workers == 4
    assert cfg.resume == "AUTO"

    # Explicit overrides beat flagship preset
    cfg_ov = build_m6_train_config_from_args(
        ap.parse_args([
            "--m6-flagship",
            "--stage", "phase1",
            "--size", "xl",
            "--seed", "6009",
            "--device", "cpu",
            "--no-bf16",
            "--compile",
            "--no-grad-ckpt",
            "--phase1-iters", "50",
            "--phase1-lr", "2.5e-4",
            "--muon-lr-mult", "3.5",
            "--routing-lr-mult", "4.0",
            "--aux-coef", "0.25",
            "--phase2-iters", "40",
            "--phase2-lr", "3e-5",
            "--phase2-outer-pi-kl-mult", "0.1",
            "--phase2-teacher-anneal-from", "0.65",
            "--phase2-teacher-anneal-to", "0.22",
            "--phase1-batch-size", "32",
            "--updates-per-iter", "3",
            "--update-micro-batch", "8",
            "--eval-every", "10",
            "--full-eval-steps", "25,50",
            "--env-workers", "0",
            "--resume", "",
        ])
    )
    assert cfg_ov.size == "xl"
    assert cfg_ov.stage == "phase1"
    assert cfg_ov.seed == 6009
    assert cfg_ov.device == "cpu"
    assert cfg_ov.bf16 is False
    assert cfg_ov.compile_model is True
    assert cfg_ov.grad_ckpt is False and should_use_grad_ckpt(48, 20, cfg_ov) is False
    assert cfg_ov.phase1_iters == 50
    assert math.isclose(cfg_ov.phase1_lr, 2.5e-4, rel_tol=1e-9)
    assert math.isclose(cfg_ov.muon_lr_mult, 3.5, rel_tol=1e-9)
    assert math.isclose(cfg_ov.routing_lr_mult, 4.0, rel_tol=1e-9)
    assert math.isclose(cfg_ov.aux_coef, 0.25, rel_tol=1e-9)
    assert cfg_ov.phase2_iters == 40
    assert math.isclose(cfg_ov.phase2_lr, 3e-5, rel_tol=1e-9)
    assert math.isclose(cfg_ov.phase2_outer_pi_kl_mult, 0.1, rel_tol=1e-9)
    assert math.isclose(cfg_ov.phase2_teacher_anneal_from, 0.65, rel_tol=1e-9)
    assert math.isclose(cfg_ov.phase2_teacher_anneal_to, 0.22, rel_tol=1e-9)
    assert cfg_ov.planned_total_steps == 50
    assert cfg_ov.phase1_batch_size == 32
    assert cfg_ov.updates_per_iter == 3
    assert cfg_ov.update_micro_batch == 8
    assert cfg_ov.eval_every == 10
    assert cfg_ov.full_eval_steps == (25, 50)
    assert cfg_ov.env_workers == 0
    assert cfg_ov.resume == ""


# ==============================================================================
# 2. `build_m6_optimizer` Muon/Routing/μP Readout Partitioning & Separate Clip Pool
# ==============================================================================
@pytest.mark.parametrize("size_name", ["small", "flagship"])
def test_build_m6_optimizer_four_disjoint_groups_and_up_readout_scaling(size_name: str) -> None:
    cfg = M6Config(size=size_name)
    with torch.device("meta" if size_name == "flagship" else "cpu"):
        pol = M6Policy(cfg)
        aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge)

    base_lr = 1.5e-4
    muon_mult = 2.0
    route_mult = 3.0
    exp_ls_mult = min(1.0, 256.0 / float(cfg.d_ch))

    opt = build_m6_optimizer(pol, aux, lr=base_lr, muon_lr_mult=muon_mult, routing_lr_mult=route_mult, weight_decay=1e-2)
    assert isinstance(opt, MuonAdamW)

    # Disjointness & 100% coverage of trainable parameters across all groups
    id_sets = [{id(p) for p in g["params"]} for g in opt.param_groups]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert id_sets[i].isdisjoint(id_sets[j])

    all_trainable = {id(p) for p in list(pol.parameters()) + list(aux.parameters()) if p.requires_grad}
    assert set().union(*id_sets) == all_trainable

    group_by_pid = {id(p): g for g in opt.param_groups for p in g["params"]}
    aux_ids = {id(p) for p in aux.parameters()}
    muon_ids = {id(p) for g in opt.param_groups if g.get("kind") == "muon" for p in g["params"]}
    readout_ids = {id(p) for g in opt.param_groups if g.get("is_readout") for p in g["params"]}
    assert muon_ids.isdisjoint(aux_ids)
    assert readout_ids.isdisjoint(aux_ids)

    # Verify GRU + gru_out + mu_head.0.weight are in Muon; gru.bias_* in adam_no_wd;
    # routing matrices/scalars get boosted LR; ONLY mu_head.3.* & log_std_head.* are in readout!
    for name, p in pol.named_parameters():
        g = group_by_pid[id(p)]
        if name in ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru_out.weight", "mu_head.0.weight"):
            assert g["kind"] == "muon" and g["lr_mult"] == pytest.approx(muon_mult), f"{name} expected trunk muon"
        elif name.startswith("gru.bias_"):
            assert g["kind"] == "adamw" and g["weight_decay"] == 0.0 and not g.get("is_readout")
        elif name.startswith("mu_head.3."):
            assert g["kind"] == "adamw" and g.get("is_readout") is True
            assert g["lr_mult"] == pytest.approx(0.5) and g["weight_decay"] == 0.0
        elif name.startswith("log_std_head."):
            assert g["kind"] == "adamw" and g.get("is_readout") is True
            assert g["lr_mult"] == pytest.approx(exp_ls_mult) and g["weight_decay"] == 0.0
        elif name.startswith(("edge_pipe.k_cur.", "edge_pipe.k_dif.", "edge_pipe.decay_logits", "edge_pipe.cv_gate.")) or ".prior_bias_" in name:
            exp_rm = route_mult * exp_ls_mult if (p.ndim >= 2 and p.shape[-1] == cfg.d_ch) else route_mult
            assert g["kind"] == "adamw" and g["lr_mult"] == pytest.approx(exp_rm), f"{name} expected routing adamw"
        elif name.startswith(("edge_pipe.edge_proj.", "edge_pipe.axial_", "edge_pipe.pipe_edge_kern.", "edge_pipe.pipe_out.")) or ".edge_to_bias_" in name:
            if p.ndim == 2 and min(p.shape) >= 16:
                assert g["kind"] == "muon" and g["lr_mult"] == pytest.approx(muon_mult * 1.5), f"{name} expected routing muon"
            elif p.ndim >= 2:
                assert g["kind"] == "adamw" and g["lr_mult"] == pytest.approx(route_mult)
            else:
                assert g["kind"] == "adamw" and g["lr_mult"] == pytest.approx(1.0) and g["weight_decay"] == 0.0
        elif name.startswith(("cv_proj", "mv_proj", "role_cv", "role_mv")):
            assert g["kind"] == "adamw" and not g.get("is_readout")
        if g["kind"] == "muon":
            assert p.ndim == 2 and min(p.shape) >= 16
        assert g["lr"] == pytest.approx(base_lr * g["lr_mult"])

    for p in aux.parameters():
        g = group_by_pid[id(p)]
        assert g["kind"] == "adamw" and not g.get("is_readout")
        assert g["weight_decay"] == pytest.approx(1e-2 if p.ndim >= 2 else 0.0)

    # Separate readout grad-clip pool test on real CPU tensors: huge readout grad MUST NOT clip trunk AdamW!
    if size_name == "small":
        for p in list(pol.parameters()) + list(aux.parameters()):
            p.grad = None
        pol.cv_proj.weight.grad = torch.full_like(pol.cv_proj.weight, 0.001)
        pol.edge_pipe.decay_logits.grad = torch.full_like(pol.edge_pipe.decay_logits, 0.01)
        pol.mu_head[3].weight.grad = torch.full_like(pol.mu_head[3].weight, 1.0)  # norm = 16.0 >> clip=1.0!
        cv_norm_before = float(pol.cv_proj.weight.grad.norm().item())
        dec_norm_before = float(pol.edge_pipe.decay_logits.grad.norm().item())
        assert cv_norm_before < 0.2 and dec_norm_before < 0.2
        gn = _clip_m6_grads(opt, clip=1.0)
        assert gn > 10.0
        assert float(pol.cv_proj.weight.grad.norm().item()) == pytest.approx(cv_norm_before, rel=1e-6)
        assert float(pol.edge_pipe.decay_logits.grad.norm().item()) == pytest.approx(dec_norm_before, rel=1e-6)
        assert float(pol.mu_head[3].weight.grad.norm().item()) == pytest.approx(1.0, rel=1e-5)

    # Phase 2 AdamW optimizer MUST keep exact μP readout width scaling and 100% coverage
    p2_lr = 2e-5
    opt_p2 = build_phase2_optimizer(pol, lr=p2_lr, weight_decay=1e-2)
    assert len(opt_p2.param_groups) == 4
    p2_sets = [{id(p) for p in g["params"]} for g in opt_p2.param_groups]
    for i in range(len(p2_sets)):
        for j in range(i + 1, len(p2_sets)):
            assert p2_sets[i].isdisjoint(p2_sets[j])
    assert set().union(*p2_sets) == {id(p) for p in pol.parameters() if p.requires_grad}
    p2_by_pid = {id(p): g for g in opt_p2.param_groups for p in g["params"]}
    for name, p in pol.named_parameters():
        g = p2_by_pid[id(p)]
        if name.startswith("mu_head.3."):
            assert g.get("is_readout") is True and g["lr_mult"] == pytest.approx(0.5) and g["weight_decay"] == 0.0
        elif name.startswith("log_std_head."):
            assert g.get("is_readout") is True and g["lr_mult"] == pytest.approx(exp_ls_mult) and g["weight_decay"] == 0.0
        assert g["lr"] == pytest.approx(p2_lr * g["lr_mult"])


# ==============================================================================
# 3. Smooth DAgger Schedule, RLOO Math & Phase 1 Art. 3 / Outer-PI Mask Gates
# ==============================================================================
def test_smooth_dagger_schedule_and_rloo_math() -> None:
    for s in range(1, 11):
        assert phase1_student_prob(s) == 0.0
    assert math.isclose(phase1_student_prob(11), 0.60 * 1.0 / 70.0, rel_tol=1e-9)
    assert phase1_student_prob(12) == 0.0  # every 4th step forces fresh pure Oracle
    assert math.isclose(phase1_student_prob(45), 0.60 * 35.0 / 70.0, rel_tol=1e-9)
    assert math.isclose(phase1_student_prob(79), 0.60 * 69.0 / 70.0, rel_tol=1e-9)
    assert phase1_student_prob(80) == 0.0  # 80 % 4 == 0
    assert math.isclose(phase1_student_prob(81), 0.60, rel_tol=1e-9)
    assert math.isclose(phase1_student_prob(199), 0.60, rel_tol=1e-9)
    assert phase1_student_prob(200) == 0.0

    # RLOO advantages: exact LOO baseline, zero-spread zeroing, dead masking, [-5, 5] clipping
    # Unit 0: 2 forks with different costs; Unit 1: 2 identical forks (zero spread -> adv == 0)
    costs = torch.tensor([
        [1.0, 1.0, 1.0],
        [4.0, 4.0, 4.0],
        [2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0],
    ], dtype=torch.float32)
    alive = torch.tensor([
        [True, True, False],
        [True, True, True],
        [True, True, True],
        [True, True, True],
    ], dtype=torch.bool)
    R, adv = _compute_rloo_returns_and_advantages(costs, alive, G=2, gamma=0.99)
    # Fork 0 has lower cost -> higher return -> strictly positive advantage on alive ticks!
    assert float(adv[0, 0].item()) > 0.0 and float(adv[1, 0].item()) < 0.0
    assert math.isclose(float(adv[0, 0].item()), -float(adv[1, 0].item()), rel_tol=1e-5)
    assert float(adv[0, 2].item()) == 0.0  # dead tick masked out!
    assert float(adv[2:4].abs().max().item()) == 0.0  # zero spread masked out!
    assert float(adv.abs().max().item()) <= 5.0 + 1e-6


def test_phase1_art3_blind_and_outer_pi_sp_mask_gates(tmp_path: Path) -> None:
    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_masks"), seed=6011, device="cpu", bf16=False,
        phase1_iters=2, phase2_iters=0, stage="phase1", phase1_batch_size=2,
        episode_steps=16, max_prehistory=0, updates_per_iter=1, update_micro_batch=2,
        oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )

    # A1. Blind ticket (`prior_mode == "none"`) with k_sim < 40 everywhere: 100% masked False, aux still trains!
    assert BLIND_START == 40 and math.isclose(BLIND_WEIGHT, 0.5, rel_tol=1e-12)
    trainer_blind = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=0, batch_size=2),
    )
    traj_b, met_b = trainer_blind.phase1_collect(1, p_student=0.0)
    assert not bool(traj_b["dir_known"].any().item())
    assert not bool(traj_b["action_mask"].any().item()), "Blind ticket MUST mask out 100% of actions for k_sim < 40"
    assert math.isnan(met_b["tbh"]), "Blind ticket with t_handoff >= t_ctrl MUST report nan tbh"
    trainer_blind.recent_ring.append(traj_b)
    upd_b = trainer_blind.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd_b["loss_total"]) and upd_b["loss_aux"] > 0.0 and upd_b["loss_pi"] == 0.0
    assert math.isfinite(upd_b["mu_abs_max"]) and upd_b["mu_abs_max"] >= 0.0
    assert upd_b["grad_norm"] > 0.0 and math.isfinite(upd_b["grad_norm"])

    # A2. Blind ticket crossing `BLIND_START = 40` (`pre=32, episode_steps=16` -> `k_sim=32..47`):
    #     `k_sim < 40` (t_i < 8) MUST be strictly False; `k_sim >= 40` (t_i >= 8) supervises with `BLIND_WEIGHT = 0.5`!
    trainer_b40 = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=32, batch_size=2),
    )
    traj_b40, _ = trainer_b40.phase1_collect(1, p_student=0.0)
    assert not bool(traj_b40["dir_known"].any().item())
    assert not bool(traj_b40["action_mask"][:, :8].any().item()), "k_sim < 40 MUST stay strictly masked False"
    assert bool(traj_b40["action_mask"][:, 8:].any().item()), "k_sim >= 40 MUST unlock blind supervision"
    trainer_b40.recent_ring.clear()
    trainer_b40.recent_ring.append(traj_b40)
    upd_blind_w = trainer_b40.phase1_update(lr_now=0.0)
    traj_b40_known = {**traj_b40, "dir_known": torch.ones_like(traj_b40["dir_known"])}
    trainer_b40.recent_ring.clear()
    trainer_b40.recent_ring.append(traj_b40_known)
    upd_known_w = trainer_b40.phase1_update(lr_now=0.0)
    assert upd_blind_w["loss_pi"] > 0.0 and upd_known_w["loss_pi"] > 0.0
    assert upd_blind_w["loss_pi"] == pytest.approx(BLIND_WEIGHT * upd_known_w["loss_pi"], rel=1e-5)
    assert upd_blind_w["pi_over_z"] == pytest.approx(upd_known_w["pi_over_z"], rel=1e-5)
    trainer_b40.recent_ring.clear()
    trainer_b40.recent_ring.append(traj_b40)
    upd_b40 = trainer_b40.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd_b40["loss_total"]) and upd_b40["loss_pi"] > 0.0 and upd_b40["grad_norm"] > 0.0

    # A3. Mixed-prior ticket (`pre=32, episode_steps=16`): unknown MVs masked False for `k_sim < 40` and unlocked at `k_sim >= 40`
    trainer_mix = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx + 5, prior_mode="mixed", prehistory_steps=32, batch_size=4),
    )
    traj_m, _ = trainer_mix.phase1_collect(1, p_student=0.0)
    dk_m = traj_m["dir_known"]
    if bool((~dk_m).any().item()):
        unk_pre40 = (~dk_m)[:, None, :].expand_as(traj_m["action_mask"][:, :8])
        assert not bool(traj_m["action_mask"][:, :8][unk_pre40].any().item())
        unk_post40 = (~dk_m)[:, None, :].expand_as(traj_m["action_mask"][:, 8:])
        assert bool(traj_m["action_mask"][:, 8:][unk_post40].any().item())

    # B. Wired ticket with `ROLE_OUTER_PI_SP` ports: ALL `outer_pi_sp` ports masked out of `action_mask`!
    def _build_outer_pi_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        base = PR.build(2, seed=tkt.env_seed, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
        wo = compile_work_order(
            base,
            WorkOrderRecipe(
                wiring_modes=("all_sp",),
                period_ticks_choices=(1,),
                delay_ticks_choices=(0,),
                in_flight_policies=("ordered_pipelined",),
                auth_event_prob=0.0,
                plan_steps=steps,
            ),
            seed=tkt.wo_seed,
        )
        return wo.batch, wo.initial_state, {"wired": True}

    tkt_w = _fast_linear_ticket(2, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=2)
    b_w, _, _ = _build_outer_pi_batch(tkt_w, steps=16, device="cpu")
    opi_mask = compute_outer_pi_sp_mask(b_w, device="cpu")
    assert bool(opi_mask.any().item()), "Test setup expects at least one outer_pi_sp port"

    trainer_w = M6Trainer(
        cfg,
        ticket_sampler=lambda _idx, _tc: tkt_w,
        batch_builder=_build_outer_pi_batch,
    )
    traj_w, _ = trainer_w.phase1_collect(1, p_student=0.0)
    assert torch.equal(traj_w["outer_pi_bm"], opi_mask)
    assert not bool(traj_w["action_mask"][opi_mask[:, None, :].expand_as(traj_w["action_mask"])].any().item())

    # Verify outer_pi_sp MVs contribute ZERO gradient and ZERO units to l_sgn / unpub_sgn_acc in phase1_update!
    # First on `all_sp`: ALL active MVs are outer_pi_sp -> mm_aux == 0 everywhere -> l_sgn == 0, unpub_sgn_acc is nan, grad == 0!
    from aio.m6.model import compute_aux_physics_loss
    pre_w = int(traj_w["pre_steps"])
    seq_in = tuple(traj_w[k] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
    out_w = trainer_w.policy.forward_seq(*seq_in, state=None, return_features=True)
    e_cm_all = out_w["e_cm_phys"][:, pre_w:].detach().clone().requires_grad_(True)
    ap_w = trainer_w.aux_heads(out_w["h_cv"][:, pre_w:], out_w["h_mv_phys"][:, pre_w:], e_cm_all)
    aux_t_w = {k: v.float() for k, v in traj_w["aux_targets"].items()}
    mm_aux_w = traj_w["mv_mask"][:, pre_w:] * (~traj_w["outer_pi_bm"][:, None, :]).float()
    assert float(mm_aux_w.abs().max().item()) == 0.0, "all_sp active MVs are all outer_pi_sp"
    l_aux_w, ad_w = compute_aux_physics_loss(
        ap_w, aux_t_w,
        {"alive": traj_w["alive_ctrl"], "cv_mask": traj_w["cv_mask"][:, pre_w:], "mv_mask": mm_aux_w,
         "t_rel": torch.arange(pre_w, pre_w + int(out_w["a_can"][:, pre_w:].shape[1]), dtype=torch.long),
         "is_unpub": torch.ones_like(aux_t_w["keff"], dtype=torch.bool),
         "has_linear": traj_w["has_linear"], "plan_mask": traj_w["action_mask"]},
        plan_coef=0.8,
    )
    l_aux_w.backward()
    assert ad_w["l_sgn"] == 0.0 and math.isnan(ad_w["unpub_sgn_acc"])
    assert e_cm_all.grad is not None and float(e_cm_all.grad.abs().max().item()) == 0.0
    trainer_w.recent_ring.clear()
    trainer_w.recent_ring.append(traj_w)
    assert trainer_w.phase1_update(lr_now=0.0)["aux_sign_acc"] is None

    # Second on `mixed_direct_sp` (4 units): active direct MVs get >0 grad while active outer_pi_sp MVs get strictly 0 grad & 0 units!
    def _build_mixed_sp_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        base = PR.build(4, seed=tkt.env_seed, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
        wo = compile_work_order(
            base,
            WorkOrderRecipe(
                wiring_modes=("mixed_direct_sp",),
                period_ticks_choices=(1,),
                delay_ticks_choices=(0,),
                in_flight_policies=("ordered_pipelined",),
                auth_event_prob=0.0,
                plan_steps=steps,
            ),
            seed=tkt.wo_seed,
        )
        return wo.batch, wo.initial_state, {"wired": True}

    tkt_mw = _fast_linear_ticket(3, prior_mode="none", use_work_order=True, prehistory_steps=0, batch_size=4)
    tr_mw = M6Trainer(cfg, ticket_sampler=lambda _idx, _tc: tkt_mw, batch_builder=_build_mixed_sp_batch)
    traj_mw, _ = tr_mw.phase1_collect(1, p_student=0.0)
    opi_mw = traj_mw["outer_pi_bm"]
    mm_mw = traj_mw["mv_mask"] > 0.5
    active_opi = opi_mw[:, None, :] & mm_mw
    active_dir = (~opi_mw[:, None, :]) & mm_mw
    assert bool(active_opi.any().item()) and bool(active_dir.any().item())
    seq_mw = tuple(traj_mw[k] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
    out_mw = tr_mw.policy.forward_seq(*seq_mw, state=None, return_features=True)
    e_mw = out_mw["e_cm_phys"].detach().clone().requires_grad_(True)
    ap_mw = tr_mw.aux_heads(out_mw["h_cv"], out_mw["h_mv_phys"], e_mw)
    aux_t_mw = {k: v.float() for k, v in traj_mw["aux_targets"].items()}
    mm_aux_mw = traj_mw["mv_mask"] * (~opi_mw[:, None, :]).float()
    l_aux_mw, ad_base = compute_aux_physics_loss(
        ap_mw, aux_t_mw,
        {"alive": traj_mw["alive_ctrl"], "cv_mask": traj_mw["cv_mask"], "mv_mask": mm_aux_mw,
         "t_rel": torch.arange(int(out_mw["a_can"].shape[1]), dtype=torch.long),
         "is_unpub": torch.ones_like(aux_t_mw["keff"], dtype=torch.bool),
         "has_linear": traj_mw["has_linear"], "plan_mask": traj_mw["action_mask"]},
        plan_coef=0.8,
    )
    l_aux_mw.backward()
    assert e_mw.grad is not None
    opi_exp = opi_mw[:, None, None, :, None].expand_as(e_mw.grad)
    assert float(e_mw.grad[opi_exp].abs().max().item()) == 0.0, "outer_pi_sp MVs MUST receive ZERO aux grad"
    assert float(e_mw.grad[~opi_exp].abs().max().item()) > 0.0, "direct MVs MUST receive non-zero aux grad"

    # Flipping keff on outer_pi_sp MVs MUST leave l_sgn & unpub_sgn_acc invariant, and opi-only unpub MUST count 0 units!
    _, ad_opi_only = compute_aux_physics_loss(
        ap_mw, aux_t_mw,
        {"alive": traj_mw["alive_ctrl"], "cv_mask": traj_mw["cv_mask"], "mv_mask": mm_aux_mw,
         "t_rel": torch.arange(int(out_mw["a_can"].shape[1]), dtype=torch.long),
         "is_unpub": opi_mw[:, None, None, :].expand_as(aux_t_mw["keff"]),
         "has_linear": traj_mw["has_linear"], "plan_mask": traj_mw["action_mask"]},
        plan_coef=0.8,
    )
    assert math.isnan(ad_opi_only["unpub_sgn_acc"]), "outer_pi_sp MVs MUST contribute ZERO units to unpub_sgn_acc"
    aux_t_flip = {**aux_t_mw, "keff": torch.where(opi_mw[:, None, None, :].expand_as(aux_t_mw["keff"]), -aux_t_mw["keff"], aux_t_mw["keff"])}
    _, ad_flipped = compute_aux_physics_loss(
        ap_mw, aux_t_flip,
        {"alive": traj_mw["alive_ctrl"], "cv_mask": traj_mw["cv_mask"], "mv_mask": mm_aux_mw,
         "t_rel": torch.arange(int(out_mw["a_can"].shape[1]), dtype=torch.long),
         "is_unpub": torch.ones_like(aux_t_mw["keff"], dtype=torch.bool),
         "has_linear": traj_mw["has_linear"], "plan_mask": traj_mw["action_mask"]},
        plan_coef=0.8,
    )
    assert ad_flipped["l_sgn"] == pytest.approx(ad_base["l_sgn"], abs=1e-7)
    assert ad_flipped["unpub_sgn_acc"] == pytest.approx(ad_base["unpub_sgn_acc"], abs=1e-7)

    # C. Blind k < BLIND_START excitation preserved under p_student=1.0 even with a zero-output symmetric policy!
    cfg_exc = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_blind_exc"), seed=6019, device="cpu", bf16=False,
        phase1_iters=1, phase2_iters=0, stage="phase1", phase1_batch_size=8,
        episode_steps=16, max_prehistory=0, updates_per_iter=1, update_micro_batch=8,
        oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_exc = M6Trainer(
        cfg_exc,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=0, batch_size=8),
    )
    with torch.no_grad():
        tr_exc.policy.mu_head[3].weight.zero_()
        tr_exc.policy.mu_head[3].bias.zero_()
    import aio.m6.trainer as m6_tr_mod
    exec_actions: list[torch.Tensor] = []
    orig_hstep = m6_tr_mod.hflash_step

    def _rec_step(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        exec_actions.append(a.detach().clone())
        return orig_hstep(b, st, a, k, **kw)

    m6_tr_mod.hflash_step = _rec_step
    try:
        tr_exc.phase1_collect(1, p_student=1.0)
    finally:
        m6_tr_mod.hflash_step = orig_hstep
    act_stack = torch.stack(exec_actions, dim=1)  # (B=8, T=16, M=5)
    per_unit_std = act_stack.std(dim=(1, 2))
    assert bool((per_unit_std > 0.05).all().item()), (
        f"Every blind unit MUST keep strong PRBS/probe excitation for k < 40 under p_student=1.0; got stds={per_unit_std.tolist()}"
    )


# ==============================================================================
# 4. Phase 2 Cloned-Fork-Tree CRN Bit-Exact Invariance
# ==============================================================================
def test_phase2_crn_fork_cloning_bit_exact_identical_under_identical_actions() -> None:
    torch.manual_seed(6021)
    pol = M6Policy(M6Config(size="small")).eval()
    tkt = _fast_linear_ticket(5, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=3)
    batch, state, _ = build_batch_for_search_ticket(tkt, steps=24, device="cpu")
    B_u, G, k0, H = batch.n, 2, 4, 16

    obs_tr = None
    pol_st = None
    with torch.no_grad():
        for k in range(k0):
            obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=False)
            feats = extract_m6_step_features(obs_k, obs_tr, units="normalized")
            obs_tr = feats[7]
            out_p = pol.step(*feats[:7], pol_st)
            pol_st = out_p["state"]
            act_k = out_p["a_pub"].clamp(-1.0, 1.0)
            obs_tr = obs_tr.with_prev_act(act_k)
            state, _ = hflash_step(batch, state, act_k.to(batch.dtype), k, guard_mode="adaptive_fast", unpermute=True)

        rep_idx = torch.arange(B_u, dtype=torch.long).repeat_interleave(G)
        batch_g = batch.select_units(rep_idx)
        state_g = state.select_units(rep_idx)
        pol_st_g = M6Policy.clone_expand_state(pol_st, G)
        obs_tr_g = _expand_obs_tracker(obs_tr, G)

        for t_i in range(H):
            k_abs = k0 + t_i
            obs_t = hflash_observe(batch_g, state_g, k_abs, units="normalized", unpaired=False)
            feats = extract_m6_step_features(obs_t, obs_tr_g, units="normalized")
            obs_tr_g = feats[7]
            out_g = pol.step(*feats[:7], pol_st_g)
            pol_st_g = out_g["state"]
            # Feed strictly IDENTICAL actions to all G forks of each unit to verify CRN bit-exact physics!
            act_u0 = out_g["a_pub"].clamp(-1.0, 1.0).reshape(B_u, G, -1)[:, :1, :]
            act_g = act_u0.expand(B_u, G, -1).reshape(B_u * G, -1).contiguous()
            obs_tr_g = obs_tr_g.with_prev_act(act_g)
            state_g, step_out = hflash_step(
                batch_g, state_g, act_g.to(batch.dtype), k_abs, guard_mode="adaptive_fast", unpermute=True
            )
            # Every fork pair (2*u, 2*u+1) MUST have bit-exact identical observations & costs, and <1e-5 policy match!
            for u in range(B_u):
                f0, f1 = u * G, u * G + 1
                assert float((obs_t["cv_value"][f0] - obs_t["cv_value"][f1]).abs().max().item()) == 0.0
                assert float((step_out.loss[f0] - step_out.loss[f1]).abs().max().item()) == 0.0
                assert float((out_g["mu_phys"][f0] - out_g["mu_phys"][f1]).abs().max().item()) < 1e-5


# ==============================================================================
# 5. End-to-End Phase 1 (2 steps) + Phase 2 (2 steps) + `--resume AUTO` + train_status
# ==============================================================================
def test_m6_end_to_end_two_phase_resume_deploy_and_train_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "m6_small_s6001"

    def _p1_sampler(idx: int, _tc: SearchDistillConfig) -> SearchTicket:
        return _fast_linear_ticket(idx, prior_mode="full", quiet=(idx == 1), prehistory_steps=4, batch_size=4)

    def _p2_sampler(p2_idx: int, _cfg: M6TrainConfig) -> SearchTicket:
        return _fast_linear_ticket(
            100 + p2_idx,
            prior_mode=("none" if p2_idx == 0 else "mixed"),
            use_work_order=(p2_idx == 1),
            prehistory_steps=(0 if p2_idx == 0 else 4),
            batch_size=4,
        )

    def _make_cfg(*, stop_after: int | None, resume: str = "AUTO") -> M6TrainConfig:
        return M6TrainConfig(
            size="small",
            out_dir=str(run_dir),
            seed=6001,
            device="cpu",
            bf16=False,
            stage="all",
            phase1_iters=2,
            phase2_iters=2,
            phase1_batch_size=4,
            episode_steps=24,
            max_prehistory=4,
            updates_per_iter=2,
            update_micro_batch=4,
            recent_ring_size=4,
            oracle_horizon=32,
            phase2_groups=2,
            phase2_batch_units=4,
            phase2_horizon=16,
            phase2_ppo_epochs=2,
            phase2_prefix_choices=(0, 4),
            eval_every=2,
            eval_steps=16,
            eval_n_scale=0.25,
            eval_suites=("dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"),
            full_eval_steps=(4,),
            full_eval_horizon=16,
            full_eval_n_scale=0.25,
            save_every=1,
            env_workers=0,
            resume=resume,
            stop_after=stop_after,
        )

    # Run A: Phase 1 steps 1..2 (stops cleanly at step 2 with screen eval + checkpoint)
    t1 = M6Trainer(_make_cfg(stop_after=2), ticket_sampler=_p1_sampler, phase2_ticket_sampler=_p2_sampler)
    assert t1.phase == "phase1" and t1.aux_heads is not None and t1.anchor_policy is None
    res1 = t1.train()
    assert res1["completed_step"] == 2
    assert res1["phase"] == "phase1"
    assert math.isfinite(res1["last_metrics"]["loss_total"])
    assert res1["last_metrics"]["grad_norm"] > 0.0
    assert (run_dir / "last.pt").is_file()
    assert (run_dir / "actor.pt").is_file()

    # Run B: `--resume AUTO` transitions Phase 1 -> Phase 2 and completes step 3
    t2 = M6Trainer(_make_cfg(stop_after=3, resume="AUTO"), ticket_sampler=_p1_sampler, phase2_ticket_sampler=_p2_sampler)
    res2 = t2.train()
    assert res2["completed_step"] == 3
    assert res2["phase"] == "phase2"
    assert t2.aux_heads is None, "Phase 2 MUST drop M6AuxPhysicsHeads completely!"
    assert t2.anchor_policy is not None, "Phase 2 MUST freeze Phase 1 EMA anchor_policy!"
    assert len(t2.recent_ring) == 0
    assert math.isfinite(res2["last_metrics"]["loss_total"])
    assert math.isfinite(res2["last_metrics"]["kl_ema"])
    assert res2["last_metrics"]["grad_norm"] > 0.0

    # Run C: `--resume AUTO` mid-Phase-2 finishes step 4 + full eval + deploy checkpoints
    t3 = M6Trainer(_make_cfg(stop_after=None, resume="AUTO"), ticket_sampler=_p1_sampler, phase2_ticket_sampler=_p2_sampler)
    res3 = t3.train()
    assert res3["completed_step"] == 4
    assert res3["phase"] == "phase2"
    assert t3.aux_heads is None and t3.anchor_policy is not None
    assert math.isfinite(res3["last_metrics"]["loss_total"])
    # Phase 2 updates MUST keep the exact μP readout lr_mult relative to base LR
    p2_ls_mult = min(1.0, 256.0 / float(t3.m6_cfg.d_ch))
    assert t3.optimizer.param_groups[2]["lr"] == pytest.approx(res3["last_metrics"]["lr"] * 0.5)
    assert t3.optimizer.param_groups[3]["lr"] == pytest.approx(res3["last_metrics"]["lr"] * p2_ls_mult)
    captured_out = capsys.readouterr().out
    assert "mu=" in captured_out and "ticks=" in captured_out

    # Verify deploy-only checkpoints pass `load_m6_controller`, `build_controller`, and zero-leakage audit!
    for ck_name in ("actor.pt", "best_actor.pt", "best_full720.pt"):
        ck_path = run_dir / ck_name
        assert ck_path.is_file(), f"Missing deploy checkpoint {ck_name}"
        ctl, meta = load_m6_controller(ck_path, device="cpu")
        assert isinstance(ctl, AIOM6PublicController)
        assert ctl.PRIVILEGED is False and meta["privileged"] is False
        assert _contains_forbidden_ref(ctl) is None
        ctl2, _ = build_controller("aio.m6.controller:load_m6_controller", arg=str(ck_path), device="cpu")
        assert _contains_forbidden_ref(ctl2) is None

    # Verify written JSON / JSONL artifacts are strict RFC-8259 JSON with expected structure
    cfg_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["trainer"] == "m6_train"
    assert cfg_doc["model_name"] == "AIO M.6.7M"
    assert cfg_doc["planned_total_steps"] == 4
    assert cfg_doc["seed"] == 6001

    metric_rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in metric_rows] == [1, 2, 3, 4]
    assert [r["phase"] for r in metric_rows] == ["phase1", "phase1", "phase2", "phase2"]
    assert [r["cum_sim_ticks"] for r in metric_rows] == [96, 192, 320, 448]
    for r_p1 in metric_rows[:2]:
        assert math.isfinite(r_p1["loss_pi"]) and r_p1["loss_pi"] > 0.0
        assert math.isfinite(r_p1["loss_aux"]) and r_p1["loss_aux"] > 0.0
        assert math.isfinite(r_p1["mu_abs_max"]) and r_p1["mu_abs_max"] >= 0.0
    for r_p2 in metric_rows[2:]:
        assert r_p2["loss_pi"] is None and r_p2["loss_aux"] is None
        assert math.isfinite(r_p2["mu_abs_max"]) and r_p2["mu_abs_max"] >= 0.0
    assert metric_rows[1]["step_timers"]["t_eval_s"] > 0.0
    assert metric_rows[3]["step_timers"]["t_eval_s"] > 0.0

    eval_rows = [json.loads(line) for line in (run_dir / "eval_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(r["step"], r["mode"]) for r in eval_rows] == [(2, "screen"), (4, "full_720")]
    assert isinstance(eval_rows[1]["unit_scored_losses"], dict)
    assert (run_dir / "eval_full_720_step4.json").is_file()
    assert (run_dir / "best_full720_eval.json").is_file()

    # Verify `monitoring.train_status` parses our real M6Trainer run dir + exact capped [-100, 120] scoring!
    refs = ts._load_dev_bench_refs()
    assert refs is not None and "full_720" in refs["modes"]
    sref = refs["modes"]["full_720"]["suites"]["dev-linear-12x5"]
    hold_l, orc_l, tau_f = sref["hold_losses"], sref["oracle_losses"], float(sref["tau_floor"])
    # Craft per-unit losses with a massive super-oracle outlier on unit 0 to prove exact +120.0 capping!
    u_losses = []
    capped_vals = []
    for idx, (h, o) in enumerate(zip(hold_l, orc_l)):
        gap = max(float(h) - float(o), tau_f)
        val = (float(o) - 5.0 * gap) if idx == 0 else (0.5 * (float(h) + float(o)))
        u_losses.append(val)
        raw_s = 100.0 * (float(h) - val) / gap
        shaped = raw_s if raw_s >= 0.0 else -100.0 * math.tanh(-raw_s / 100.0)
        capped_vals.append(max(-100.0, min(120.0, shaped)))
    expected_capped = round(sum(capped_vals) / float(len(capped_vals)), 2)

    # Mirror the exact real M6Trainer run artifacts into a local job dir and attach the capped full_720 report
    local_root = tmp_path / "colab_runs"
    job_dir = local_root / "m6_small_s6001"
    job_run = job_dir / "run"
    job_run.mkdir(parents=True)
    for fn in ("config.json", "metrics.jsonl"):
        (job_run / fn).write_text((run_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
    now = 1_798_300_000.0
    os.utime(job_run / "metrics.jsonl", (now - 10.0, now - 10.0))
    full_rep_720 = {
        "config": {"steps": 720, "n_scale": 1.0},
        "suites": {
            "dev-linear-12x5": {
                "full_window_label": "full_720",
                "units": [{"windows": {"full_720": {"slot": "full", "scored_loss": v}}} for v in u_losses],
            }
        },
    }
    (job_run / "eval_history.jsonl").write_text(
        json.dumps({"step": 2, "mode": "screen", "eval_mode": "screen", "bench_score": 15.0, "safe_pct": 100.0}) + "\n"
        + json.dumps({"step": 4, "mode": "full_720", "eval_mode": "full_720", "bench_score": 999.0, "safe_pct": 100.0}) + "\n",
        encoding="utf-8",
    )
    (job_run / "eval_full_720_step4.json").write_text(
        json.dumps({"step": 4, "dev_eval": {"eval_mode": "full_720", "steps": 720, "n_scale": 1.0, "bench_score": 999.0, "safe_pct": 100.0}, "report": full_rep_720}),
        encoding="utf-8",
    )
    (job_dir / "job.json").write_text(
        json.dumps({
            "name": "m6_small_s6001",
            "cmd": ["python3", "scripts/train_m6.py", "--out", "{run}", "--size", "small", "--seed", "6001"],
            "starts": [{"time": now - 120.0}],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(ts, "ROOT", local_root)
    collected = ts.collect(now=now)
    assert len(collected["runs"]) == 1
    item = collected["runs"][0]
    assert item["trainer"] == "m6"
    assert item["label"] == "AIO M.6.7M · Phase 2 Black-Box RL · seed 6001"
    assert item["label_zh"] == "AIO M.6.7M · 二阶段纯黑盒强化学习 · 种子 6001"
    assert item["total"] == 4 and item["rows"] == 4
    assert item["bench_score"] == expected_capped
    assert item["bench_score_mode"] == "full_720"
    json.dumps(item, allow_nan=False)


# ==============================================================================
# 6. Phase 2 EMA Timescale & Mech/Comp Constitutional Drift/Fault Injection
# ==============================================================================
def test_phase2_update_scales_ema_tau_by_updates_per_iter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import aio.m6.trainer as m6_tr

    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_p2_ema"), seed=6031, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, ema_tau=0.05, updates_per_iter=6,
        phase2_groups=2, phase2_batch_units=2, phase2_horizon=8, phase2_ppo_epochs=1,
        phase2_prefix_choices=(0,), eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    trainer = M6Trainer(
        cfg,
        phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=0, batch_size=2),
    )
    rollout, _ = trainer.phase2_collect(0)
    ema_before = [p.detach().clone() for p in trainer.ema_policy.parameters()]
    trainer.phase2_update(rollout, lr_now=1e-3)
    tau_expected = phase2_ema_tau(cfg.ema_tau, cfg.updates_per_iter)
    assert math.isclose(tau_expected, 1.0 - (1.0 - 0.05) ** 6, rel_tol=1e-12)
    max_err = 0.0
    any_moved = False
    for eb, ea, pa in zip(ema_before, trainer.ema_policy.parameters(), trainer.policy.parameters()):
        if float((pa.detach() - eb).abs().max().item()) > 1e-7:
            any_moved = True
        expected = torch.lerp(eb, pa.detach(), tau_expected)
        max_err = max(max_err, float((ea.detach() - expected).abs().max().item()))
    assert any_moved, "Phase 2 policy step MUST move parameters so EMA lerp is verified"
    assert max_err < 1e-6, f"Phase 2 EMA MUST use scaled tau_p2={tau_expected}, max_err={max_err}"

    # Verify Phase 1 still uses raw `cfg.ema_tau` per update even when `updates_per_iter > 1`!
    seen_p1_taus: list[float] = []
    orig_upd_ema = m6_tr._update_ema

    def _spy_ema(ema_pol: M6Policy, pol: M6Policy, tau: float) -> None:
        seen_p1_taus.append(float(tau))
        orig_upd_ema(ema_pol, pol, tau)

    monkeypatch.setattr(m6_tr, "_update_ema", _spy_ema)
    cfg_p1 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_p1_ema"), seed=6032, device="cpu", bf16=False,
        stage="phase1", phase1_iters=1, phase2_iters=0, ema_tau=0.05, updates_per_iter=2,
        phase1_batch_size=2, episode_steps=8, max_prehistory=0, update_micro_batch=2, oracle_horizon=16,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_p1 = M6Trainer(
        cfg_p1,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    traj_p1, _ = tr_p1.phase1_collect(1, p_student=0.0)
    tr_p1.recent_ring.append(traj_p1)
    tr_p1.phase1_update(lr_now=1e-3)
    assert len(seen_p1_taus) == 2 and all(math.isclose(t, 0.05, rel_tol=1e-12) for t in seen_p1_taus)


def test_build_hflash_batch_for_ticket_mech_and_comp_drift_and_faults() -> None:
    def _mk(domain: str, family: str, seed: int, *, quiet: bool, comp_z: int | None = None, comp_topology: str | None = None) -> M5Ticket:
        return M5Ticket(
            step_idx=0, domain=domain, domain_draw_idx=0, family=family,
            shape=("mech" if domain == "hflash_mech" else "comp_2z"),
            dims=None, comp_z=comp_z, comp_topology=comp_topology,
            prior_mode="full", prehistory_steps=0, prehistory_mode="pi",
            quiet=quiet, use_work_order=False, batch_size=6,
            env_seed=seed, wo_seed=seed + 1000, action_seed=seed + 2000,
        )

    # Deterministic non-quiet seed (`10_000_111` draws `< 0.55` drift gate) MUST inject faults on mech & comp
    seed_drift = 10_000_111
    b_mech, _, _ = build_hflash_batch_for_ticket(_mk("hflash_mech", "qtank", seed_drift, quiet=False), steps=64, device="cpu")
    assert b_mech.faults is not None and bool(b_mech.faults.active.any().item()), "Non-quiet mech ticket MUST receive drift/faults"

    b_mech_q, _, _ = build_hflash_batch_for_ticket(_mk("hflash_mech", "qtank", seed_drift, quiet=True), steps=64, device="cpu")
    assert b_mech_q.faults is None or not bool(b_mech_q.faults.active.any().item()), "Quiet mech ticket MUST stay fault-free"

    b_comp, _, _ = build_hflash_batch_for_ticket(
        _mk("hflash_comp", "thermal:2z:line", seed_drift, quiet=False, comp_z=2, comp_topology="line"), steps=64, device="cpu"
    )
    assert b_comp.faults is not None and bool(b_comp.faults.active.any().item()), "Non-quiet comp ticket MUST receive drift/faults"

    b_comp_q, _, _ = build_hflash_batch_for_ticket(
        _mk("hflash_comp", "thermal:2z:line", seed_drift, quiet=True, comp_z=2, comp_topology="line"), steps=64, device="cpu"
    )
    assert b_comp_q.faults is None or not bool(b_comp_q.faults.active.any().item()), "Quiet comp ticket MUST stay fault-free"


# ==============================================================================
# 7. Blind Teacher-Driven Hold Gate from `k_handoff = max(pre, BLIND_START)` (#591)
# ==============================================================================
def test_phase1_blind_hold_gate_from_k_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import aio.m6.trainer as m6_tr

    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_blind_hold"), seed=6041, device="cpu", bf16=False,
        stage="phase1", phase1_iters=1, phase2_iters=0, phase1_batch_size=3,
        episode_steps=16, max_prehistory=32, updates_per_iter=1, update_micro_batch=3,
        oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    trainer = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=32, batch_size=3),
    )

    orig_step = m6_tr.hflash_step
    call_n = 0
    st_at_32: Any = None
    st_at_40: Any = None
    hold_calls: list[tuple[int, Any, torch.Tensor]] = []

    def _spy_step(b: Any, state: Any, a: torch.Tensor, k: int, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal call_n, st_at_32, st_at_40
        is_hold = call_n >= (32 + 16)
        call_n += 1
        if not is_hold:
            if k == 32:
                st_at_32 = state.clone()
            elif k == BLIND_START:
                st_at_40 = state.clone()
        else:
            hold_calls.append((int(k), state.clone(), a.clone()))

        nxt, out = orig_step(b, state, a, k, **kwargs)
        # Unit 0: teacher trips at k=43 while Hold survives -> MUST be masked out
        if (not is_hold) and k == 43:
            out.trip[0] = True
            nxt.tripped[0] = True
        # Unit 1: BOTH teacher and Hold trip at k=44 -> MUST be masked out (no forced winner)
        if k == 44:
            out.trip[1] = True
            nxt.tripped[1] = True
        # Unit 2: teacher survives while Hold trips at k=45 -> teacher cleanly wins
        if is_hold and k == 45:
            out.trip[2] = True
            nxt.tripped[2] = True
        return nxt, out

    monkeypatch.setattr(m6_tr, "hflash_step", _spy_step)
    traj, met = trainer.phase1_collect(1, p_student=0.0)

    # Hold MUST start at k_handoff = max(pre=32, BLIND_START=40) = 40 with exact post-PRBS state!
    assert [k for k, _, _ in hold_calls] == list(range(BLIND_START, 32 + 16))
    assert all(float(a.abs().max().item()) == 0.0 for _, _, a in hold_calls)
    assert st_at_32 is not None and st_at_40 is not None
    hold_st0 = hold_calls[0][1]
    assert float((hold_st0.u - st_at_40.u).abs().max().item()) == 0.0
    assert float((hold_st0.yt - st_at_40.yt).abs().max().item()) == 0.0
    assert float((st_at_40.u - st_at_32.u).abs().max().item()) > 0.0, "PRBS excitation on k=32..39 MUST change state"

    am = traj["action_mask"]
    assert not bool(am[0].any().item()), "Teacher-trip / Hold-survive blind unit MUST receive zero positive labels"
    assert not bool(am[1].any().item()), "Both-trip blind unit MUST receive zero positive labels"
    assert not bool(am[2, :8].any().item()), "k_sim < BLIND_START MUST stay masked False"
    assert bool(am[2, 8:].any().item()), "Winning blind unit MUST keep k_sim >= BLIND_START labels"
    assert met["tbh"] == pytest.approx(1.0 / 3.0) and met["tbh"] < 1.0

    # Also verify pre > BLIND_START -> k_handoff = max(48, 40) = 48 (t_handoff = 0)
    hold_ks_hi: list[int] = []
    call_hi = 0

    def _spy_hi(b: Any, state: Any, a: torch.Tensor, k: int, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal call_hi
        if call_hi >= (48 + 8):
            hold_ks_hi.append(int(k))
        call_hi += 1
        return orig_step(b, state, a, k, **kwargs)

    monkeypatch.setattr(m6_tr, "hflash_step", _spy_hi)
    cfg_hi = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_blind_hold_hi"), seed=6043, device="cpu", bf16=False,
        stage="phase1", phase1_iters=1, phase2_iters=0, phase1_batch_size=2,
        episode_steps=8, max_prehistory=48, updates_per_iter=1, update_micro_batch=2,
        oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_hi = M6Trainer(
        cfg_hi,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=48, batch_size=2),
    )
    tr_hi.phase1_collect(1, p_student=0.0)
    assert hold_ks_hi == list(range(48, 56))


def test_phase1_student_only_skips_hold_gate_and_logs_nan_tbh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import aio.m6.trainer as m6_tr

    run_dir = tmp_path / "m6_stu_only"
    cfg = M6TrainConfig(
        size="small", out_dir=str(run_dir), seed=6042, device="cpu", bf16=False,
        stage="phase1", phase1_iters=1, phase2_iters=0, phase1_batch_size=2,
        episode_steps=16, max_prehistory=32, updates_per_iter=1, update_micro_batch=2,
        oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    trainer = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=32, batch_size=2),
    )

    orig_step = m6_tr.hflash_step
    calls = 0

    def _trip_student(b: Any, state: Any, a: torch.Tensor, k: int, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal calls
        calls += 1
        nxt, out = orig_step(b, state, a, k, **kwargs)
        if k == 44:
            out.trip[0] = True
            nxt.tripped[0] = True
        return nxt, out

    monkeypatch.setattr(m6_tr, "hflash_step", _trip_student)
    traj, met = trainer.phase1_collect(1, p_student=1.0)

    # Empty orc_idx: NO Hold rollout runs, tbh is nan, and student DAgger labels before trip stay intact!
    assert calls == 32 + 16, "Hold rollout MUST NOT run when orc_idx is empty"
    assert math.isnan(met["tbh"]), "Empty orc_idx MUST report nan tbh"
    am = traj["action_mask"]
    assert not bool(am[:, :8].any().item())
    assert bool(am[0, 8:12].any().item()), "Student-driven unit MUST keep pre-trip DAgger corrective labels"
    assert not bool(am[0, 13:].any().item()), "Post-trip ticks stay masked by alive_pre"
    assert bool(am[1, 8:].any().item()), "Surviving student-driven unit MUST keep all k_sim >= 40 labels"

    # Full 1-step train() with p_student=1.0: log prints `tbh=n/a` and metrics.jsonl writes `"tbh": null`
    monkeypatch.setattr(m6_tr, "hflash_step", orig_step)
    monkeypatch.setattr(m6_tr, "phase1_student_prob", lambda _s: 1.0)
    trainer.train()
    out = capsys.readouterr().out
    assert "tbh=n/a" in out and "tbh=nan" not in out
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["tbh"] is None
    json.dumps(rows[0], allow_nan=False)


# ==============================================================================
# 8. V3 Fixes: Student `replan_every=1`, 16% Quiet Override, Quiet Weight & Wiring Oracle
# ==============================================================================
def test_m6_v3_replan_quiet_override_quiet_weight_and_wiring_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aio.m6.trainer as m6_tr
    from aio.m4.dev_diag_720 import build_dev_diag_batch
    from aio.m4.m5_controller import compute_public_write_auth_and_clip
    from aio.m2_env import AdaptiveCausalOracleM2
    from hflash.core.step import reset as hflash_reset

    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "m6_v3_checks"), seed=6051, device="cpu", bf16=False,
        stage="phase1", phase1_iters=2, phase2_iters=0, phase1_batch_size=2,
        episode_steps=12, max_prehistory=0, updates_per_iter=1, update_micro_batch=2,
        oracle_replan_every=2, oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0,
        env_workers=0, resume="",
    )

    # A. Default Phase 1 ticket sampler boosts quiet fraction to ~16% on compatible families
    tr_def = M6Trainer(cfg)
    tkts = [tr_def._sample_phase1_ticket(i) for i in range(400)]
    non_quiet_fams = {"multi_fault_stress", "safety_trip_unstable", "grade_transition"}
    compat = [t for t in tkts if t.domain != "hflash_linear" or t.family not in non_quiet_fams]
    incompat = [t for t in tkts if t.domain == "hflash_linear" and t.family in non_quiet_fams]
    assert all(not t.quiet for t in incompat), "Incompatible linear families MUST stay non-quiet"
    q_frac = sum(1 for t in compat if t.quiet) / float(len(compat))
    assert 0.11 <= q_frac <= 0.22, f"Expected ~16% quiet fraction on compatible families, got {q_frac:.3f}"

    # B. `replan_every=1` when `need_stu=True`, `replan_every=cfg.oracle_replan_every` when `need_stu=False`
    seen_replans: list[int] = []
    orig_orc_cls = m6_tr.AdaptiveCausalOracleM2

    def _spy_orc(*args: Any, **kwargs: Any) -> Any:
        seen_replans.append(int(kwargs.get("replan_every", 2)))
        return orig_orc_cls(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _spy_orc)
    tr_rep = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    tr_rep.phase1_collect(1, p_student=0.0)
    tr_rep.phase1_collect(2, p_student=1.0)
    assert seen_replans == [2, 1], f"Expected replan_every=[2, 1] for p_student=[0.0, 1.0], got {seen_replans}"
    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", orig_orc_cls)

    # C. `phase1_update` applies 1.5:1.0 quiet-weighted normalization without pure-quiet LR inflation
    traj_q, _ = tr_rep.phase1_collect(1, p_student=0.0)
    with torch.no_grad():
        tr_rep.policy.mu_head[3].weight.zero_()
        tr_rep.policy.mu_head[3].bias.fill_(0.1)  # constant a_can = tanh(0.1)
    traj_zero_ora = {**traj_q, "oracle_a_can": torch.zeros_like(traj_q["oracle_a_can"]), "dir_known": torch.ones_like(traj_q["dir_known"])}
    tr_rep.recent_ring.clear()
    tr_rep.recent_ring.append(traj_zero_ora)
    upd_q = tr_rep.phase1_update(lr_now=0.0)
    l_q_base = float(torch.nn.functional.smooth_l1_loss(torch.tensor(math.tanh(0.1)), torch.tensor(0.0), beta=0.03).item())
    assert upd_q["loss_pi"] == pytest.approx(l_q_base, rel=1e-4)
    # Mixed 50% quiet / 50% active ticks -> exact 1.5:1.0 weighted average
    ora_mix_c = torch.zeros_like(traj_q["oracle_a_can"])
    ora_mix_c[:, 6:, :] = 0.5
    am_valid_c = traj_q["mv_mask"][:, int(traj_q["pre_steps"]) :] > 0.5
    traj_mix_c = {**traj_q, "oracle_a_can": ora_mix_c, "action_mask": am_valid_c, "dir_known": torch.ones_like(traj_q["dir_known"])}
    tr_rep.recent_ring.clear()
    tr_rep.recent_ring.append(traj_mix_c)
    upd_mix_c = tr_rep.phase1_update(lr_now=0.0)
    l_a_base = float(torch.nn.functional.smooth_l1_loss(torch.tensor(math.tanh(0.1)), torch.tensor(0.5), beta=0.03).item())
    assert upd_mix_c["loss_pi"] == pytest.approx((1.5 * l_q_base + 1.0 * l_a_base) / 2.5, rel=1e-4)

    # D. Wiring-aware `OracleM2` with `mm_oracle = mm * mv_confirmed * (~outer_pi_bm)` beats Hold on `u=13 (built_in_sp)`!
    b_wn = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=192, device="cpu")
    u13 = b_wn.select_units(torch.tensor([13]))
    st0 = hflash_reset(u13, calm=False)
    opi13 = compute_outer_pi_sp_mask(u13, device="cpu")
    sth = st0.clone()
    h_loss = 0.0
    for k in range(192):
        sth, oh = hflash_step(u13, sth, torch.zeros(1, 5), k, guard_mode="fixed", unpermute=True)
        h_loss += float(oh.loss.item())
    orc13 = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True)
    orc13.reset(u13)
    sto = st0.clone()
    o_loss = 0.0
    for k in range(192):
        obs_k = hflash_observe(u13, sto, k, units="normalized")
        mm_k = obs_k["mv_mask"].float()
        ss_k = torch.where(obs_k["gain_sign"].abs() > 0.5, obs_k["gain_sign"].sign(), torch.ones_like(mm_k))
        mc_k = (obs_k["mv_confirmed"] > 0.5).float()
        a_oc, _ = orc13.query(u13, sto, k, ss_k, mm_k * mc_k * (~opi13).float())
        _, a_ex = compute_public_write_auth_and_clip(obs_k, (a_oc * ss_k).clamp(-1, 1).masked_fill(opi13, 0.0), device=torch.device("cpu"), unbatched=False, use_fp64=True)
        sto, oo = hflash_step(u13, sto, a_ex.masked_fill(opi13, 0.0), k, guard_mode="fixed", unpermute=True)
        o_loss += float(oo.loss.item())
    assert o_loss < 0.90 * h_loss, f"Wiring-aware OracleM2 MUST beat Hold cleanly on built_in_sp u=13: {o_loss:.2f} vs Hold {h_loss:.2f}"


# ==============================================================================
# 9. Phase 2 Prep (#591 Comments #43 & #59): Per-Port KL, Fork Diagnostics & Teacher Anneal
# ==============================================================================
def _build_wiring_modes_batch(
    modes: tuple[str, ...], *, seed: int, wo_seed: int, steps: int
) -> tuple[Any, Any, dict[str, Any]]:
    base = PR.build(len(modes), seed=seed, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    # Build per-unit deterministic wiring modes by compiling each mode and concatenating or using single mode
    if len(set(modes)) == 1:
        wo = compile_work_order(
            base,
            WorkOrderRecipe(
                wiring_modes=(modes[0],),
                period_ticks_choices=(1,),
                delay_ticks_choices=(0,),
                in_flight_policies=("ordered_pipelined",),
                auth_event_prob=0.0,
                plan_steps=steps,
            ),
            seed=wo_seed,
        )
        return wo.batch, wo.initial_state, {"wired": True}
    wo = compile_work_order(
        base,
        WorkOrderRecipe(
            wiring_modes=modes,
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.0,
            plan_steps=steps,
        ),
        seed=wo_seed,
    )
    return wo.batch, wo.initial_state, {"wired": True}


def test_phase2_per_port_kl_weighting_and_metrics(tmp_path: Path) -> None:
    """`phase2_outer_pi_kl_mult=0.0` zeroes KL grad strictly on `outer_pi_bm` while preserving direct/`built_in_sp` grad."""
    tkt = _fast_linear_ticket(11, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4)

    def _builder_mixed(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        return _build_wiring_modes_batch(("mixed_direct_sp",) * 4, seed=t.env_seed, wo_seed=t.wo_seed, steps=steps)

    def _make_trainer(sub: str, kl_mult: float) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / sub), seed=6061, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=2, phase2_groups=2, phase2_batch_units=4,
            phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
            phase2_kl_coef=0.5, phase2_ent_coef=0.0, phase2_outer_pi_kl_mult=kl_mult,
            update_micro_batch=8, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt, batch_builder=_builder_mixed)

    tr_base = _make_trainer("kl_base", 1.0)
    tr_zero = _make_trainer("kl_zero", 0.0)
    tr_tenth = _make_trainer("kl_tenth", 0.1)
    # Perturb policy identically away from frozen anchor_policy so KL > 0 on every port
    base_sd = {k: v.detach().clone() for k, v in tr_base.policy.state_dict().items()}
    pert_sd = {k: (v + 0.05 if ("mu_head.3." in k or "log_std_head." in k) else v.clone()) for k, v in base_sd.items()}
    for tr in (tr_base, tr_zero, tr_tenth):
        tr.anchor_policy.load_state_dict(base_sd, strict=True)  # type: ignore[union-attr]
        tr.policy.load_state_dict(pert_sd, strict=True)

    rollout, _ = tr_base.phase2_collect(0)
    opi_bm = rollout["outer_pi_bm"]
    assert opi_bm.shape == (8, 5) and opi_bm.dtype == torch.bool
    am_seq = rollout["act_mask"]
    opi_exp = opi_bm[:, None, :].expand_as(am_seq)
    assert bool((am_seq & opi_exp).any().item()) and bool((am_seq & (~opi_exp)).any().item())
    # Zero PPO advantages so ONLY KL contributes gradients!
    ro_kl_only = {**rollout, "adv": torch.zeros_like(rollout["adv"])}

    def _run_and_capture_grads(tr: M6Trainer) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}
        orig_fwd = tr._forward_seq_fn

        def _wrap_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
            out = orig_fwd(*args, **kwargs)
            out["mu_phys"].retain_grad()
            out["log_std_phys"].retain_grad()
            captured["mu"] = out["mu_phys"]
            captured["ls"] = out["log_std_phys"]
            return out

        tr._forward_seq_fn = _wrap_fwd
        us = tr.phase2_update(ro_kl_only, lr_now=0.0)
        return us, captured["mu"].grad.detach().clone(), captured["ls"].grad.detach().clone()

    us_base, mu_g_base, ls_g_base = _run_and_capture_grads(tr_base)
    us_zero, mu_g_zero, ls_g_zero = _run_and_capture_grads(tr_zero)
    us_tenth, mu_g_tenth, ls_g_tenth = _run_and_capture_grads(tr_tenth)

    # 1. `mult=0.0` strictly zeroes KL gradients on `outer_pi_bm` ports while preserving exact gradients on direct/built_in_sp!
    assert float(mu_g_base[opi_exp].abs().max().item()) > 1e-6
    assert float(ls_g_base[opi_exp].abs().max().item()) > 1e-6
    assert float(mu_g_zero[opi_exp].abs().max().item()) == 0.0
    assert float(ls_g_zero[opi_exp].abs().max().item()) == 0.0
    assert torch.allclose(mu_g_zero[~opi_exp], mu_g_base[~opi_exp], atol=1e-7, rtol=1e-6)
    assert torch.allclose(ls_g_zero[~opi_exp], ls_g_base[~opi_exp], atol=1e-7, rtol=1e-6)

    # 2. `mult=0.1` scales `outer_pi_bm` KL gradients by exactly 0.1x while leaving direct/built_in_sp exact!
    assert torch.allclose(mu_g_tenth[opi_exp], 0.1 * mu_g_base[opi_exp], atol=1e-7, rtol=1e-5)
    assert torch.allclose(mu_g_tenth[~opi_exp], mu_g_base[~opi_exp], atol=1e-7, rtol=1e-6)

    # 3. Separate `kl_outer_pi` and `kl_other` report exact unweighted mean KL regardless of `kl_mult`!
    assert us_base["kl_outer_pi"] is not None and us_base["kl_other"] is not None
    assert us_base["kl_outer_pi"] > 0.0 and us_base["kl_other"] > 0.0
    assert us_zero["kl_outer_pi"] == pytest.approx(us_base["kl_outer_pi"], rel=1e-5)
    assert us_zero["kl_other"] == pytest.approx(us_base["kl_other"], rel=1e-5)
    assert us_zero["kl_ema"] < us_tenth["kl_ema"] < us_base["kl_ema"]
    # Baseline `mult=1.0` matches exact unweighted average of `kl_outer_pi` and `kl_other`
    n_opi = float((am_seq & opi_exp).sum().item())
    n_oth = float((am_seq & (~opi_exp)).sum().item())
    expected_base_kl = (us_base["kl_outer_pi"] * n_opi + us_base["kl_other"] * n_oth) / (n_opi + n_oth)
    assert us_base["kl_ema"] == pytest.approx(expected_base_kl, rel=1e-5)

    # 4. On `all_sp`, `mult=0.1` scales `l_kl` by exact 0.1x (denominator is `am_f.sum()`, not `kl_w.sum()`)!
    def _builder_all_sp(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        return _build_wiring_modes_batch(("all_sp",) * 2, seed=t.env_seed, wo_seed=t.wo_seed, steps=steps)

    tkt_sp = _fast_linear_ticket(12, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=2)
    tr_sp1 = M6Trainer(
        M6TrainConfig(
            size="small", out_dir=str(tmp_path / "kl_sp1"), seed=6062, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
            phase2_horizon=8, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
            phase2_kl_coef=0.5, phase2_ent_coef=0.0, phase2_outer_pi_kl_mult=1.0,
            update_micro_batch=4, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        ),
        phase2_ticket_sampler=lambda _i, _c: tkt_sp, batch_builder=_builder_all_sp,
    )
    tr_sp1.anchor_policy.load_state_dict(base_sd, strict=True)  # type: ignore[union-attr]
    tr_sp1.policy.load_state_dict(pert_sd, strict=True)
    ro_sp, _ = tr_sp1.phase2_collect(0)
    ro_sp_zero_adv = {**ro_sp, "adv": torch.zeros_like(ro_sp["adv"])}
    us_sp1 = tr_sp1.phase2_update(ro_sp_zero_adv, lr_now=0.0)
    tr_sp1.cfg.phase2_outer_pi_kl_mult = 0.1
    us_sp01 = tr_sp1.phase2_update(ro_sp_zero_adv, lr_now=0.0)
    assert us_sp1["kl_other"] is None and us_sp1["kl_outer_pi"] is not None and us_sp1["kl_outer_pi"] > 0.0
    assert us_sp01["kl_ema"] == pytest.approx(0.1 * us_sp1["kl_ema"], rel=1e-5)
    assert us_sp01["kl_outer_pi"] == pytest.approx(us_sp1["kl_outer_pi"], rel=1e-5)


def test_phase2_outer_pi_fork_and_advantage_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scale-sensitive `outer_pi_raw_ret_std`, `non_outer_pi_raw_ret_std`, `outer_pi_action_spread`, and `outer_pi_active_ports`."""
    import aio.m6.trainer as m6_tr

    # A. Batch containing BOTH units with `outer_pi_bm` ports AND units without (G=4 CRN forks)!
    def _builder_both_unit_types(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        for off in range(20):
            base4 = PR.build(4, seed=t.env_seed + off, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
            wo = compile_work_order(
                base4,
                WorkOrderRecipe(
                    wiring_modes=("direct", "all_sp"),
                    period_ticks_choices=(1,),
                    delay_ticks_choices=(0,),
                    in_flight_policies=("ordered_pipelined",),
                    auth_event_prob=0.0,
                    plan_steps=steps,
                ),
                seed=t.wo_seed + off,
            )
            opi = compute_outer_pi_sp_mask(wo.batch, device="cpu")
            has_opi = opi.any(dim=-1)
            if bool(has_opi.any().item()) and bool((~has_opi).any().item()):
                return wo.batch, wo.initial_state, {"wired": True}
        raise AssertionError("Failed to sample mixed direct + all_sp units")

    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_diag"), seed=6071, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=4, phase2_batch_units=4,
        phase2_horizon=12, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tkt = _fast_linear_ticket(21, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4)
    tr = M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt, batch_builder=_builder_both_unit_types)

    orig_step_cost = m6_tr._step_cost
    cap_costs: list[torch.Tensor] = []
    cost_scale = {"val": 1.0}

    def _scaled_step_cost(out_step: Any, dev: torch.device, extra_dead: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        ct, ev = orig_step_cost(out_step, dev, extra_dead=extra_dead)
        ct_s = ct * float(cost_scale["val"])
        cap_costs.append(ct_s.detach().cpu())
        return ct_s, ev

    monkeypatch.setattr(m6_tr, "_step_cost", _scaled_step_cost)
    ro, cs = tr.phase2_collect(0)
    costs_1 = torch.stack(cap_costs, dim=1)  # (B_u*G, H)
    opi_u = ro["outer_pi_bm"][::4]  # (B_u=4, M=5)
    am_u = (ro["act_mask"].reshape(4, 4, 12, 5).sum(dim=1) >= 2).any(dim=1)
    expected_writable_opi = int((opi_u & am_u).sum().item())
    assert expected_writable_opi > 0
    assert cs["outer_pi_active_ports"] == expected_writable_opi
    assert cs["outer_pi_action_spread"] is not None and cs["outer_pi_action_spread"] > 0.0
    assert cs["outer_pi_raw_ret_std"] is not None and cs["non_outer_pi_raw_ret_std"] is not None
    assert "outer_pi_adv_std" not in cs and "non_outer_pi_adv_std" not in cs

    # Exact match against independent PRE-normalization within-group CRN fork return std!
    ret_ref, _ = m6_tr._compute_rloo_returns_and_advantages(costs_1, ro["alive_pre"], 4, float(cfg.phase2_gamma))
    ret_g = ret_ref.reshape(4, 4, 12)
    al_g = ro["alive_pre"].reshape(4, 4, 12)
    has_opi_u = opi_u.any(dim=-1)
    opi_stds, non_stds = [], []
    for u in range(4):
        for t_i in range(12):
            vals = ret_g[u, al_g[u, :, t_i], t_i]
            if vals.numel() >= 2:
                s_ut = float(vals.std(unbiased=False).item())
                (opi_stds if bool(has_opi_u[u].item()) else non_stds).append(s_ut)
    exp_opi_rstd = sum(opi_stds) / float(len(opi_stds))
    exp_non_rstd = sum(non_stds) / float(len(non_stds))
    assert cs["outer_pi_raw_ret_std"] == pytest.approx(exp_opi_rstd, rel=1e-5)
    assert cs["non_outer_pi_raw_ret_std"] == pytest.approx(exp_non_rstd, rel=1e-5)
    assert cs["outer_pi_raw_ret_std"] > 0.0 and cs["non_outer_pi_raw_ret_std"] > 0.0

    # A2. Scale-sensitivity proof (#591 Comment #62): scaling costs 1000x scales raw return std 1000x,
    # whereas post-normalization `adv_std` saturates near (4/3)s/(s+1e-4) and barely changes!
    cap_costs.clear()
    cost_scale["val"] = 1000.0
    _, cs_1000 = tr.phase2_collect(0)
    monkeypatch.setattr(m6_tr, "_step_cost", orig_step_cost)
    assert cs_1000["outer_pi_raw_ret_std"] == pytest.approx(1000.0 * cs["outer_pi_raw_ret_std"], rel=1e-4)
    assert cs_1000["non_outer_pi_raw_ret_std"] == pytest.approx(1000.0 * cs["non_outer_pi_raw_ret_std"], rel=1e-4)
    assert cs_1000["outer_pi_action_spread"] == pytest.approx(cs["outer_pi_action_spread"], rel=1e-6)
    assert cs_1000["adv_std"] < 2.0 * cs["adv_std"]

    # B. Identical actions across forks (zero exploration eps) -> zero active ports, action spread, and raw return stds!
    orig_randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float32)))
    _, cs_zero = tr.phase2_collect(0)
    monkeypatch.setattr(torch, "randn", orig_randn)
    assert cs_zero["outer_pi_active_ports"] == 0
    assert cs_zero["outer_pi_action_spread"] == 0.0
    assert cs_zero["outer_pi_raw_ret_std"] == 0.0
    assert cs_zero["non_outer_pi_raw_ret_std"] == 0.0

    # C. Unwired batch -> `outer_pi_active_ports == 0`, `outer_pi_action_spread is None`, `outer_pi_raw_ret_std is None`!
    tkt_unw = _fast_linear_ticket(22, prior_mode="full", use_work_order=False, prehistory_steps=0, batch_size=2)
    tr_unw = M6Trainer(
        M6TrainConfig(
            size="small", out_dir=str(tmp_path / "p2_diag_unw"), seed=6072, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
            phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        ),
        phase2_ticket_sampler=lambda _i, _c: tkt_unw,
    )
    _, cs_unw = tr_unw.phase2_collect(0)
    assert cs_unw["outer_pi_active_ports"] == 0
    assert cs_unw["outer_pi_action_spread"] is None
    assert cs_unw["outer_pi_raw_ret_std"] is None
    assert cs_unw["non_outer_pi_raw_ret_std"] is not None and cs_unw["non_outer_pi_raw_ret_std"] > 0.0


def test_phase2_teacher_anneal_default_zero_oracle_and_enabled_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default `phase2_teacher_anneal_to=0.0` runs zero Oracle; `0.22` anneals `0.7 -> 0.22` and masks `outer_pi_bm`."""
    import aio.m6.trainer as m6_tr

    # Schedule math check
    assert phase2_teacher_weight(0, 160, 0.7, 0.0) == 0.0
    assert phase2_teacher_weight(159, 160, 0.7, 0.0) == 0.0
    assert phase2_teacher_weight(0, 2, 0.7, 0.22) == pytest.approx(0.7, rel=1e-12)
    assert phase2_teacher_weight(1, 2, 0.7, 0.22) == pytest.approx(0.22, rel=1e-12)
    ws_160 = [phase2_teacher_weight(i, 160, 0.7, 0.22) for i in range(160)]
    assert ws_160[0] == pytest.approx(0.7, rel=1e-12) and ws_160[-1] == pytest.approx(0.22, rel=1e-12)
    assert all(ws_160[i] > ws_160[i + 1] for i in range(len(ws_160) - 1))

    # A. Default `phase2_teacher_anneal_to=0.0` MUST NEVER construct or query `AdaptiveCausalOracleM2`!
    orig_orc_cls = m6_tr.AdaptiveCausalOracleM2

    def _forbid_oracle(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("AdaptiveCausalOracleM2 MUST NOT be constructed when phase2_teacher_anneal_to <= 0")

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _forbid_oracle)
    cfg_free = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_teacher_free"), seed=6081, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
        phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    assert cfg_free.phase2_teacher_anneal_to == 0.0
    tr_free = M6Trainer(
        cfg_free,
        phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(30 + idx, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    ro_free, cs_free = tr_free.phase2_collect(0)
    assert "oracle_a_can" not in ro_free and "bc_mask" not in ro_free
    assert cs_free["teacher_w"] == 0.0
    us_free = tr_free.phase2_update(ro_free, lr_now=2e-5)
    assert us_free["teacher_w"] == 0.0 and us_free["loss_bc"] == 0.0
    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", orig_orc_cls)

    # B. Enabled `phase2_teacher_anneal_to=0.22` masks `outer_pi_bm` strictly OUT of BC loss & gradients!
    def _builder_mixed(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        return _build_wiring_modes_batch(("mixed_direct_sp",) * 4, seed=t.env_seed, wo_seed=t.wo_seed, steps=steps)

    run_bc = tmp_path / "p2_teacher_anneal"
    cfg_bc = M6TrainConfig(
        size="small", out_dir=str(run_bc), seed=6082, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=2, phase2_groups=2, phase2_batch_units=4,
        phase2_horizon=12, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
        phase2_teacher_anneal_from=0.7, phase2_teacher_anneal_to=0.22,
        phase2_outer_pi_kl_mult=0.1, oracle_horizon=32, update_micro_batch=8,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_bc = M6Trainer(
        cfg_bc,
        phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(40 + idx, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4),
        batch_builder=_builder_mixed,
    )
    # Verify BC gradient isolation on `a_can`: ZERO grad on `outer_pi_bm`, >0 grad on direct ports!
    ro_bc, _ = tr_bc.phase2_collect(0)
    opi_exp = ro_bc["outer_pi_bm"][:, None, :].expand_as(ro_bc["bc_mask"])
    assert not bool(ro_bc["bc_mask"][opi_exp].any().item()), "outer_pi_bm MUST be strictly masked False in bc_mask"
    assert bool(ro_bc["bc_mask"][~opi_exp].any().item()), "Direct ports MUST receive BC supervision"
    # Even if bc_mask were forced True on outer_pi_bm with large fake oracle targets, phase2_update STILL masks outer_pi_bm out!
    ro_bc_only = {
        **ro_bc,
        "adv": torch.zeros_like(ro_bc["adv"]),
        "bc_mask": ro_bc["act_mask"].clone(),
        "oracle_a_can": torch.where(opi_exp, torch.full_like(ro_bc["oracle_a_can"], 0.9), ro_bc["oracle_a_can"]),
    }
    captured_a: dict[str, torch.Tensor] = {}
    orig_fwd = tr_bc._forward_seq_fn

    def _cap_a(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_fwd(*args, **kwargs)
        out["a_can"].retain_grad()
        captured_a["a_can"] = out["a_can"]
        return out

    tr_bc._forward_seq_fn = _cap_a
    orig_kl_c, orig_ent_c = tr_bc.cfg.phase2_kl_coef, tr_bc.cfg.phase2_ent_coef
    tr_bc.cfg.phase2_kl_coef, tr_bc.cfg.phase2_ent_coef = 0.0, 0.0
    us_bc_only = tr_bc.phase2_update(ro_bc_only, lr_now=0.0)
    tr_bc.cfg.phase2_kl_coef, tr_bc.cfg.phase2_ent_coef = orig_kl_c, orig_ent_c
    tr_bc._forward_seq_fn = orig_fwd
    assert us_bc_only["loss_bc"] > 0.0 and math.isfinite(us_bc_only["loss_bc"])
    a_grad = captured_a["a_can"].grad.detach()
    assert float(a_grad[opi_exp].abs().max().item()) == 0.0, "outer_pi_bm MUST receive ZERO BC gradient"
    assert float(a_grad[~opi_exp].abs().max().item()) > 1e-6, "Direct ports MUST receive non-zero BC gradient"

    # C. End-to-end 2-step Phase 2 smoke: finite gradients, monotonic `teacher_w` 0.7 -> 0.22, clean metrics.jsonl!
    tr_smoke = M6Trainer(
        cfg_bc,
        phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(50 + idx, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4),
        batch_builder=_builder_mixed,
    )
    res_smoke = tr_smoke.train()
    assert res_smoke["completed_step"] == 2 and res_smoke["phase"] == "phase2"
    rows = [json.loads(line) for line in (run_bc / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["teacher_w"] == pytest.approx(0.7, rel=1e-9)
    assert rows[1]["teacher_w"] == pytest.approx(0.22, rel=1e-9)
    assert rows[0]["teacher_w"] > rows[1]["teacher_w"]
    for row in rows:
        assert math.isfinite(row["loss_total"]) and math.isfinite(row["loss_bc"]) and row["loss_bc"] > 0.0
        assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0
        assert row["kl_outer_pi"] is not None and row["kl_other"] is not None
        assert row["outer_pi_active_ports"] > 0
        assert row["outer_pi_action_spread"] is not None and row["outer_pi_action_spread"] > 0.0
        assert row["outer_pi_raw_ret_std"] is not None and math.isfinite(row["outer_pi_raw_ret_std"])
        assert "outer_pi_adv_std" not in row and "non_outer_pi_adv_std" not in row
        json.dumps(row, allow_nan=False)
    out_txt = capsys.readouterr().out
    assert "bc=" in out_txt and "tw=0.70" in out_txt and "tw=0.22" in out_txt
    assert "opi_p=" in out_txt and "opi_sp=" in out_txt and "opi_rstd=" in out_txt

    # D. Blind ticket with `k_abs < BLIND_START` masks out BC labels before tick 40 and unlocks at >= 40!
    cfg_blind_bc = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_blind_bc"), seed=6083, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
        phase2_horizon=16, phase2_ppo_epochs=1, phase2_prefix_choices=(32,),
        phase2_teacher_anneal_from=0.7, phase2_teacher_anneal_to=0.22, oracle_horizon=32,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_blind_bc = M6Trainer(
        cfg_blind_bc,
        phase2_ticket_sampler=lambda idx, _c: _fast_linear_ticket(60 + idx, prior_mode="none", prehistory_steps=32, batch_size=2),
    )
    ro_bl, _ = tr_blind_bc.phase2_collect(0)
    assert not bool(ro_bl["bc_mask"][:, :8].any().item()), "Blind k_abs < 40 MUST be masked False in Phase 2 BC"
    assert bool(ro_bl["bc_mask"][:, 8:].any().item()), "Blind k_abs >= 40 MUST unlock in Phase 2 BC"


# ==============================================================================
# 10. Memory-Budget Dynamic Micro-Batching & Exact Logical-Batch Grad Invariance (#591 Comment #64)
# ==============================================================================
def test_resolve_micro_batch_tcm_budget_caps_high_mv_mech_and_keeps_12x5_fast() -> None:
    cfg = M6TrainConfig(size="flagship")
    m6_fl = M6Config(size="flagship")
    m6_sm = M6Config(size="small")

    # 1. Exact backwards-compatibility when `n_mv` or `seq_len` is omitted
    assert resolve_micro_batch(12, cfg) == 16
    assert resolve_micro_batch(18, cfg) == 16
    assert resolve_micro_batch(24, cfg) == 8
    assert resolve_micro_batch(48, cfg) == 4
    assert resolve_micro_batch(18, cfg, n_mv=12) == 16
    assert resolve_micro_batch(18, cfg, seq_len=256) == 16

    # 2. Flagship `(T, C, M)` memory-budget caps high-M mech/comp/48x20 while keeping 12x5 fast
    mb_rxnu_256 = resolve_micro_batch(18, cfg, n_mv=12, seq_len=256, m6_cfg=m6_fl)  # plantwide_rxn_utility
    mb_rxnu_288 = resolve_micro_batch(18, cfg, n_mv=12, seq_len=288, m6_cfg=m6_fl)
    mb_dc4z_256 = resolve_micro_batch(17, cfg, n_mv=13, seq_len=256, m6_cfg=m6_fl)  # district_cooling_4z
    mb_dc6z_288 = resolve_micro_batch(23, cfg, n_mv=19, seq_len=288, m6_cfg=m6_fl)  # district_cooling_6z
    mb_dual_288 = resolve_micro_batch(21, cfg, n_mv=16, seq_len=288, m6_cfg=m6_fl)  # plantwide_dual_train
    mb_48_288 = resolve_micro_batch(48, cfg, n_mv=20, seq_len=288, m6_cfg=m6_fl)
    mb_24_288 = resolve_micro_batch(24, cfg, n_mv=10, seq_len=288, m6_cfg=m6_fl)
    mb_12_288 = resolve_micro_batch(12, cfg, n_mv=5, seq_len=288, m6_cfg=m6_fl)
    mb_12_192 = resolve_micro_batch(12, cfg, n_mv=5, seq_len=192, m6_cfg=m6_fl)

    assert 1 <= mb_rxnu_256 <= 4 and 1 <= mb_rxnu_288 <= 4
    assert 1 <= mb_dc4z_256 <= 4 and 1 <= mb_dc6z_288 <= 2 and 1 <= mb_dual_288 <= 4
    assert 1 <= mb_48_288 <= 2
    assert 1 <= mb_24_288 <= 4
    assert mb_12_288 >= 8 and mb_12_288 <= 8
    assert mb_12_192 == 16
    # Defaulting `m6_cfg=None` derives dimensions from `cfg.to_m6_config()` identically
    assert resolve_micro_batch(18, cfg, n_mv=12, seq_len=256) == mb_rxnu_256
    assert resolve_micro_batch(48, cfg, n_mv=20, seq_len=288) == mb_48_288
    assert resolve_micro_batch(12, cfg, n_mv=5, seq_len=288) == mb_12_288

    # 3. Explicit CLI bucket ceilings are ALWAYS respected as hard upper bounds; budget=0 disables dynamic cap
    cfg_cap48 = M6TrainConfig(size="flagship", update_micro_batch_48=1)
    assert resolve_micro_batch(48, cfg_cap48, n_mv=20, seq_len=288, m6_cfg=m6_fl) == 1
    cfg_cap12 = M6TrainConfig(size="flagship", update_micro_batch=4)
    assert resolve_micro_batch(12, cfg_cap12, n_mv=5, seq_len=192, m6_cfg=m6_fl) == 4
    cfg_nobudget = M6TrainConfig(size="flagship", update_mem_budget_units=0.0)
    assert resolve_micro_batch(18, cfg_nobudget, n_mv=12, seq_len=256, m6_cfg=m6_fl) == 16

    # 4. Smaller model (`small`) scales activation cost down and keeps full bucket throughput
    assert resolve_micro_batch(18, cfg, n_mv=12, seq_len=256, m6_cfg=m6_sm) == 16
    assert resolve_micro_batch(48, cfg, n_mv=20, seq_len=288, m6_cfg=m6_sm) == 4


def test_phase1_and_phase2_loss_and_grad_micro_batch_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uneven sparse masks produce identical loss and parameter gradients across `mb in (2, 4, 8)` (< 1e-5)."""
    import aio.m6.trainer as m6_tr

    # --- A. Phase 1: wildly uneven sparse `action_mask` across B=8 units ---
    cfg_p1 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "inv_p1"), seed=6091, device="cpu", bf16=False,
        stage="phase1", phase1_iters=1, phase2_iters=0, phase1_batch_size=8,
        episode_steps=10, max_prehistory=2, updates_per_iter=1, update_micro_batch=8,
        aux_coef=0.20, oracle_horizon=24, eval_every=0, full_eval_steps=(), save_every=0,
        env_workers=0, resume="",
    )
    tr_p1 = M6Trainer(
        cfg_p1,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(70 + idx, prior_mode="full", prehistory_steps=2, batch_size=8),
    )
    with torch.no_grad():
        # Shift mu_head bias so rail penalty (`|mu| > 3`) is also active and tested for micro-batch invariance
        tr_p1.policy.mu_head[3].bias.fill_(3.25)
    traj, _ = tr_p1.phase1_collect(1, p_student=0.0)
    # Build wildly uneven sparse action_mask: unit 0 & 3 have 0 labels, unit 1 has 1, unit 2 has 2, units 4..7 dense!
    am_sparse = torch.zeros_like(traj["action_mask"])
    am_sparse[1, 0, 0] = True
    am_sparse[2, :2, 1] = True
    am_sparse[4:, :, :] = traj["action_mask"][4:, :, :]
    assert int(am_sparse[0].sum().item()) == 0 and int(am_sparse[1].sum().item()) == 1
    assert int(am_sparse[2].sum().item()) == 2 and int(am_sparse[4:].sum().item()) > 50
    dk_mix = torch.tensor(
        [[True, False, True, False, True]] * 4 + [[False, True, False, True, True]] * 4,
        dtype=torch.bool,
    )
    traj_sparse = {**traj, "action_mask": am_sparse, "dir_known": dk_mix}

    base_p1_sd = {k: v.detach().clone() for k, v in tr_p1.policy.state_dict().items()}
    base_aux_sd = {k: v.detach().clone() for k, v in tr_p1.aux_heads.state_dict().items()}  # type: ignore[union-attr]
    orig_clip = m6_tr._clip_m6_grads

    def _run_p1_with_mb(mb: int, aux_coef: float) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        tr_p1.policy.load_state_dict(base_p1_sd, strict=True)
        tr_p1.aux_heads.load_state_dict(base_aux_sd, strict=True)  # type: ignore[union-attr]
        tr_p1.cfg.update_micro_batch = int(mb)
        tr_p1.cfg.aux_coef = float(aux_coef)
        tr_p1.recent_ring.clear()
        tr_p1.recent_ring.append(traj_sparse)
        captured: dict[str, torch.Tensor] = {}

        def _spy_clip(opt: torch.optim.Optimizer, clip: float) -> float:
            for name, p in tr_p1.policy.named_parameters():
                if p.grad is not None:
                    captured[name] = p.grad.detach().clone()
            return orig_clip(opt, clip)

        monkeypatch.setattr(m6_tr, "_clip_m6_grads", _spy_clip)
        try:
            res = tr_p1.phase1_update(lr_now=0.0)
        finally:
            monkeypatch.setattr(m6_tr, "_clip_m6_grads", orig_clip)
        return res, captured

    # (a) aux_coef=0.0: exact invariance for loss_pi, loss_total, pi_over_z, AND ALL policy grads (mu_head + trunk)!
    p1_res = {mb: _run_p1_with_mb(mb, aux_coef=0.0) for mb in (2, 4, 8)}
    ref_m, ref_g = p1_res[8]
    assert ref_m["loss_pi"] > 0.0 and ref_m["loss_total"] > ref_m["loss_pi"]  # rail term active too!
    assert "mu_head.3.weight" in ref_g and "cv_proj.weight" in ref_g
    for mb in (2, 4):
        m_i, g_i = p1_res[mb]
        assert m_i["loss_pi"] == pytest.approx(ref_m["loss_pi"], abs=1e-6, rel=1e-5)
        assert m_i["loss_total"] == pytest.approx(ref_m["loss_total"], abs=1e-6, rel=1e-5)
        assert m_i["pi_over_z"] == pytest.approx(ref_m["pi_over_z"], abs=1e-6, rel=1e-5)
        assert m_i["grad_norm"] == pytest.approx(ref_m["grad_norm"], abs=1e-5, rel=1e-5)
        assert set(g_i.keys()) == set(ref_g.keys())
        max_diff = max(float((g_i[k] - ref_g[k]).abs().max().item()) for k in ref_g)
        assert max_diff < 1e-5, f"Phase 1 (aux=0) mb={mb} vs mb=8 max grad diff={max_diff:.3e}"

    # (b) aux_coef=0.20: loss_pi, pi_over_z, and mu_head grads stay strictly invariant across mb in (2, 4, 8)!
    p1_aux = {mb: _run_p1_with_mb(mb, aux_coef=0.20) for mb in (2, 4, 8)}
    ref_am, ref_ag = p1_aux[8]
    for mb in (2, 4):
        m_i, g_i = p1_aux[mb]
        assert m_i["loss_pi"] == pytest.approx(ref_am["loss_pi"], abs=1e-6, rel=1e-5)
        assert m_i["pi_over_z"] == pytest.approx(ref_am["pi_over_z"], abs=1e-6, rel=1e-5)
        mu_diff = max(
            float((g_i[k] - ref_ag[k]).abs().max().item())
            for k in ref_ag if k.startswith("mu_head.")
        )
        assert mu_diff < 1e-5, f"Phase 1 (aux=0.20) mb={mb} vs mb=8 mu_head grad diff={mu_diff:.3e}"

    # --- B. Phase 2: uneven sparse `act_mask`, `alive_pre`, and `bc_mask` across bg=8 trajectories ---
    def _builder_mixed(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        return _build_wiring_modes_batch(("mixed_direct_sp",) * 4, seed=t.env_seed, wo_seed=t.wo_seed, steps=steps)

    cfg_p2 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "inv_p2"), seed=6092, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=2, phase2_groups=2, phase2_batch_units=4,
        phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(0,),
        phase2_kl_coef=0.05, phase2_ent_coef=0.01, phase2_outer_pi_kl_mult=0.1,
        phase2_teacher_anneal_from=0.7, phase2_teacher_anneal_to=0.22,
        oracle_horizon=24, update_micro_batch=8, eval_every=0, full_eval_steps=(),
        save_every=0, env_workers=0, resume="",
    )
    tkt_p2 = _fast_linear_ticket(80, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=4)
    tr_p2 = M6Trainer(cfg_p2, phase2_ticket_sampler=lambda _i, _c: tkt_p2, batch_builder=_builder_mixed)
    ro_raw, _ = tr_p2.phase2_collect(0)

    # Perturb policy away from frozen anchor so PPO ratio, KL, entropy, and BC are ALL non-zero!
    anc_sd = {k: v.detach().clone() for k, v in tr_p2.anchor_policy.state_dict().items()}  # type: ignore[union-attr]
    p2_pert_sd = {k: (v + 0.04 if ("mu_head.3." in k or "log_std_head." in k) else v.clone()) for k, v in anc_sd.items()}
    # Build uneven sparse masks across bg=8: traj 0 dead/empty, traj 1 single tick, traj 2..3 sparse, traj 4..7 dense
    am2 = torch.zeros_like(ro_raw["act_mask"])
    al2 = torch.zeros_like(ro_raw["alive_pre"])
    bc2 = torch.zeros_like(ro_raw["bc_mask"])
    am2[1, 0, :] = ro_raw["act_mask"][1, 0, :]
    al2[1, 0] = True
    am2[2:4, :3, :] = ro_raw["act_mask"][2:4, :3, :]
    al2[2:4, :3] = True
    bc2[2, :2, :] = ro_raw["bc_mask"][2, :2, :]
    am2[4:, :, :] = ro_raw["act_mask"][4:, :, :]
    al2[4:, :] = ro_raw["alive_pre"][4:, :]
    bc2[4:, :, :] = ro_raw["bc_mask"][4:, :, :]
    assert int(am2[0].sum().item()) == 0 and int(am2[1].sum().item()) > 0
    assert int(bc2[:2].sum().item()) == 0 and int(bc2[4:].sum().item()) > 10
    ro_sparse = {**ro_raw, "act_mask": am2, "alive_pre": al2, "bc_mask": bc2}

    def _run_p2_with_mb(mb: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        tr_p2.anchor_policy.load_state_dict(anc_sd, strict=True)  # type: ignore[union-attr]
        tr_p2.policy.load_state_dict(p2_pert_sd, strict=True)
        tr_p2.cfg.update_micro_batch = int(mb)
        captured: dict[str, torch.Tensor] = {}

        def _spy_clip(opt: torch.optim.Optimizer, clip: float) -> float:
            for name, p in tr_p2.policy.named_parameters():
                if p.grad is not None:
                    captured[name] = p.grad.detach().clone()
            return orig_clip(opt, clip)

        monkeypatch.setattr(m6_tr, "_clip_m6_grads", _spy_clip)
        try:
            res = tr_p2.phase2_update(ro_sparse, lr_now=0.0)
        finally:
            monkeypatch.setattr(m6_tr, "_clip_m6_grads", orig_clip)
        return res, captured

    p2_res = {mb: _run_p2_with_mb(mb) for mb in (2, 4, 8)}
    ref2_m, ref2_g = p2_res[8]
    assert ref2_m["kl_ema"] > 0.0 and ref2_m["loss_bc"] > 0.0 and ref2_m["grad_norm"] > 0.0
    for mb in (2, 4):
        m_i, g_i = p2_res[mb]
        for key in ("loss_total", "loss_ppo", "kl_ema", "kl_outer_pi", "kl_other", "loss_bc", "entropy", "grad_norm"):
            assert m_i[key] == pytest.approx(ref2_m[key], abs=1e-6, rel=1e-5), f"Phase 2 {key} mismatch for mb={mb}"
        assert set(g_i.keys()) == set(ref2_g.keys())
        max_diff = max(float((g_i[k] - ref2_g[k]).abs().max().item()) for k in ref2_g)
        assert max_diff < 1e-5, f"Phase 2 mb={mb} vs mb=8 max grad diff={max_diff:.3e}"


# ==============================================================================
# 11. Long Rollout, Short BPTT (`--phase2-tail-horizon`) & Chunked Prefix State Carry (#591 Comment #67)
# ==============================================================================
def test_phase2_tail_horizon_default_zero_parity_and_tail_return_credit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tail_H=0` matches baseline bit-for-bit; `tail_H>0` keeps short BPTT (`H`) while crediting discounted tail costs."""
    import aio.m6.trainer as m6_tr
    from hflash.core.types import L_FAIL

    # 1. CLI / config defaults, override, and validation
    ap = build_arg_parser()
    assert M6TrainConfig().phase2_tail_horizon == 0
    assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"])).phase2_tail_horizon == 0
    assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-tail-horizon", "192"])).phase2_tail_horizon == 192
    with pytest.raises(ValueError, match="phase2_tail_horizon"):
        M6TrainConfig(phase2_tail_horizon=-1)

    # 2. `tail_H = 0` bit-exact parity against baseline (and exact zero-overhead ticks/logging)
    def _mk_tr(sub: str, *, tail_h: int, h: int = 8, k0: int = 4) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / sub), seed=6101, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
            phase2_horizon=h, phase2_tail_horizon=tail_h, phase2_gamma=0.95, phase2_ppo_epochs=1,
            phase2_prefix_choices=(k0,), eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(
            cfg,
            phase2_ticket_sampler=lambda _i, _c: _fast_linear_ticket(90, prior_mode="full", use_work_order=True, prehistory_steps=k0, batch_size=2),
        )

    tr0 = _mk_tr("tail_zero", tail_h=0)
    orig_step_cost = m6_tr._step_cost
    cap0: list[torch.Tensor] = []

    def _rec_cost0(out_step: Any, dev: torch.device, extra_dead: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        ct, ev = orig_step_cost(out_step, dev, extra_dead=extra_dead)
        cap0.append(ct.detach().cpu())
        return ct, ev

    monkeypatch.setattr(m6_tr, "_step_cost", _rec_cost0)
    ro0_a, cs0_a = tr0.phase2_collect(0)
    costs0 = torch.stack(cap0, dim=1)
    cap0.clear()
    ro0_b, cs0_b = tr0.phase2_collect(0)
    monkeypatch.setattr(m6_tr, "_step_cost", orig_step_cost)

    assert cs0_a["tail_cost"] is None and cs0_a["tail_rank_flip_rate"] is None and cs0_a["sim_ticks"] == 2 * 2 * 8
    _, adv0_ref = _compute_rloo_returns_and_advantages(costs0, ro0_a["alive_pre"], G=2, gamma=0.95)
    assert torch.equal(ro0_a["adv"], adv0_ref)
    for k_eq in ("u_raw", "lp_old", "adv", "act_mask", "alive_pre"):
        assert torch.equal(ro0_a[k_eq], ro0_b[k_eq]), f"tail_H=0 parity mismatch on {k_eq}"
    assert cs0_a["op_cost"] == cs0_b["op_cost"] and cs0_a["sim_ticks"] == cs0_b["sim_ticks"]

    # 3. `tail_H > 0`: short BPTT (`shape[1] == H`), exact discounted tail credit when `0..H-1` costs are identical!
    H, tail_H, k0 = 8, 6, 4
    tr_t = _mk_tr("tail_credit", tail_h=tail_H, h=H, k0=k0)
    tr_t.policy.load_state_dict(tr0.policy.state_dict(), strict=True)
    tr_t.anchor_policy.load_state_dict(tr0.anchor_policy.state_dict(), strict=True)  # type: ignore[union-attr]

    # Inject identical 0..H-1 costs across both forks, then late-tail drift (unit 0 fork 1) & tail trip (unit 1 fork 3)
    call_idx = {"n": 0}
    syn_costs_h: list[torch.Tensor] = []
    syn_costs_t: list[torch.Tensor] = []

    def _synthetic_tail_drift_cost(out_step: Any, dev: torch.device, extra_dead: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        idx = call_idx["n"]
        call_idx["n"] += 1
        bg = int(out_step.loss.shape[0])
        if idx < H:
            ct = torch.ones(bg, device=dev, dtype=torch.float32)
            ev = torch.zeros(bg, device=dev, dtype=torch.bool)
            syn_costs_h.append(ct.detach().cpu())
            return ct, ev
        t_tail = idx - H
        ct = torch.tensor(
            [1.0, 10.0 + 5.0 * float(t_tail), 1.0, float(L_FAIL) if t_tail >= 2 else 1.0],
            device=dev,
            dtype=torch.float32,
        )
        ev = torch.tensor([False, False, False, t_tail >= 2], device=dev, dtype=torch.bool)
        syn_costs_t.append(ct.detach().cpu())
        return ct, ev

    monkeypatch.setattr(m6_tr, "_step_cost", _synthetic_tail_drift_cost)
    ro_t, cs_t = tr_t.phase2_collect(0)
    # Also run identical-0..H-1 costs with tail_H=0 to prove zero signal without tail lookahead
    call_idx["n"] = 0
    tr_t.cfg.phase2_tail_horizon = 0
    ro_notail, _ = tr_t.phase2_collect(0)
    tr_t.cfg.phase2_tail_horizon = tail_H
    monkeypatch.setattr(m6_tr, "_step_cost", orig_step_cost)

    assert call_idx["n"] == H  # second run executed H steps
    assert len(syn_costs_h) == 2 * H and len(syn_costs_t) == tail_H
    # Short BPTT: ALL stored rollout sequence tensors have length strictly H (NOT H + tail_H)!
    for k_seq in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv", "u_raw", "lp_old", "act_mask", "alive_pre", "adv"):
        assert ro_t[k_seq].shape[1] == H, f"rollout[{k_seq!r}] must stay length H={H}, got {ro_t[k_seq].shape}"
    assert cs_t["sim_ticks"] == 4 * (H + tail_H)
    assert cs_t["op_cost"] == pytest.approx(1.0, rel=1e-6)
    costs_h_t = torch.stack(syn_costs_h[:H], dim=1)
    costs_tail_t = torch.stack(syn_costs_t, dim=1)
    assert cs_t["tail_cost"] == pytest.approx(float(costs_tail_t.mean().item()), rel=1e-5)

    # Exact discounted return & LOO advantage parity over [costs_h, costs_tail] sliced to [:, :H]!
    alive_full = torch.cat((ro_t["alive_pre"], torch.ones((4, tail_H), dtype=torch.bool)), dim=1)
    _, adv_full_ref = _compute_rloo_returns_and_advantages(
        torch.cat((costs_h_t, costs_tail_t), dim=1), alive_full, G=2, gamma=0.95
    )
    assert torch.allclose(ro_t["adv"], adv_full_ref[:, :H], atol=1e-6, rtol=1e-6)
    # Without tail lookahead, identical 0..H-1 costs give strictly zero advantages
    assert float(ro_notail["adv"].abs().max().item()) == 0.0
    # With tail lookahead, drifting fork 1 and tail-tripping fork 3 get strictly NEGATIVE advantage on ALL 0..H-1 ticks!
    assert bool((ro_t["adv"][0] > 0.5).all().item()) and bool((ro_t["adv"][1] < -0.5).all().item())
    assert bool((ro_t["adv"][2] > 0.5).all().item()) and bool((ro_t["adv"][3] < -0.5).all().item())
    # True simulator trip (fork 3 only) vs window truncation at H+tail_H (forks 0,1,2 survive -> trip_rate == 1/4)!
    assert cs_t["trip_rate"] == pytest.approx(0.25, rel=1e-6)
    assert cs_t["tail_rank_flip_rate"] == pytest.approx(0.0, abs=1e-9)

    # 3b. `tail_rank_flip_rate`: fork 0 strictly wins on 0..H-1 (0.8 vs 1.0), then drifts/trips in tail -> flips on 100% of units!
    flip_idx = {"n": 0}

    def _synthetic_rank_flip_cost(out_step: Any, dev: torch.device, extra_dead: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        idx = flip_idx["n"]
        flip_idx["n"] += 1
        if idx < H:
            return torch.tensor([0.8, 1.0, 0.8, 1.0], device=dev, dtype=torch.float32), torch.zeros(4, device=dev, dtype=torch.bool)
        t_tail = idx - H
        ct = torch.tensor([25.0, 1.0, float(L_FAIL) if t_tail >= 1 else 1.0, 1.0], device=dev, dtype=torch.float32)
        ev = torch.tensor([False, False, t_tail >= 1, False], device=dev, dtype=torch.bool)
        return ct, ev

    monkeypatch.setattr(m6_tr, "_step_cost", _synthetic_rank_flip_cost)
    ro_flip, cs_flip = tr_t.phase2_collect(0)
    monkeypatch.setattr(m6_tr, "_step_cost", orig_step_cost)
    assert cs_flip["tail_rank_flip_rate"] == pytest.approx(1.0, rel=1e-6)
    assert cs_flip["trip_rate"] == pytest.approx(0.25, rel=1e-6)
    assert bool((ro_flip["adv"][0] < -0.5).all().item()) and bool((ro_flip["adv"][1] > 0.5).all().item())
    assert bool((ro_flip["adv"][2] < -0.5).all().item()) and bool((ro_flip["adv"][3] > 0.5).all().item())

    # 4. Real Hflash tail rollout: verify exact step schedule (0..k0-1, k0..k0+H-1, k0+H..k0+H+tail_H-1) & deterministic tail
    orig_hstep = m6_tr.hflash_step
    seen_ks: list[tuple[int, int]] = []

    def _spy_hstep(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        seen_ks.append((int(k), int(b.n)))
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(m6_tr, "hflash_step", _spy_hstep)
    ro_real, cs_real = tr_t.phase2_collect(0)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)

    expected_ks = [(k, 2) for k in range(k0)] + [(k, 4) for k in range(k0, k0 + H + tail_H)]
    assert seen_ks == expected_ks
    assert cs_real["tail_cost"] is not None and math.isfinite(cs_real["tail_cost"]) and cs_real["tail_cost"] >= 0.0
    assert cs_real["tail_rank_flip_rate"] is not None and 0.0 <= cs_real["tail_rank_flip_rate"] <= 1.0
    assert cs_real["sim_ticks"] == 4 * (H + tail_H)
    us_real = tr_t.phase2_update(ro_real, lr_now=2e-5)
    assert math.isfinite(us_real["loss_total"]) and math.isfinite(us_real["grad_norm"]) and us_real["grad_norm"] > 0.0

    # Zero horizon exploration noise -> tail uses deterministic policy mean (zero spread across identical forks!)
    orig_randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float32)))
    ro_det, cs_det = tr_t.phase2_collect(0)
    monkeypatch.setattr(torch, "randn", orig_randn)
    assert float(ro_det["adv"].abs().max().item()) == 0.0, "Deterministic tail MUST keep identical forks strictly tied"
    assert cs_det["tail_rank_flip_rate"] == pytest.approx(0.0, abs=1e-9)


def test_phase2_long_prefix_chunked_state_carry_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`k0=160 > W=128` + `tail_H=32` runs `phase2_collect` + `phase2_update` end-to-end with exact chunked `_prefix_state` parity."""
    import aio.m6.trainer as m6_tr

    k0, H, tail_H, B_u, G = 160, 24, 32, 4, 2
    run_dir = tmp_path / "p2_long_prefix_tail"
    cfg = M6TrainConfig(
        size="small", out_dir=str(run_dir), seed=6102, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=G, phase2_batch_units=B_u,
        phase2_horizon=H, phase2_tail_horizon=tail_H, phase2_ppo_epochs=2,
        phase2_prefix_choices=(k0,), update_micro_batch=2,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tkt_long = _fast_linear_ticket(95, prior_mode="mixed", use_work_order=True, prehistory_steps=k0, batch_size=B_u)
    tr = M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt_long)
    assert tr.m6_cfg.temp_window == 128 and k0 > tr.m6_cfg.temp_window

    # 1. Collect with long prefix k0=160 > W=128 and tail_H=32 (short BPTT length H=24!)
    ro, cs = tr.phase2_collect(0)
    assert ro["k0"] == k0 and ro["prefix"] is not None
    assert ro["prefix"]["cv_feat"].shape == (B_u, k0, 12, 24)
    assert ro["u_raw"].shape == (B_u * G, H, 5)
    assert ro["cv_feat"].shape == (B_u * G, H, 12, 24)
    assert cs["sim_ticks"] == B_u * G * (H + tail_H)
    assert cs["tail_cost"] is not None and math.isfinite(cs["tail_cost"])

    # 2. Direct single-shot vs chunked (mb=2, t_chunk=H=24) `_prefix_state` exact M6State parity!
    prefix = ro["prefix"]
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    with torch.no_grad():
        st_full = tr.policy.forward_seq(*(prefix[k] for k in seq_keys), state=None)["state"]
        sts_c = []
        for b0 in range(0, B_u, 2):
            st_b = None
            for t0 in range(0, k0, H):
                st_b = tr.policy.forward_seq(*(prefix[k][b0 : b0 + 2, t0 : min(k0, t0 + H)] for k in seq_keys), state=st_b)["state"]
            assert st_b is not None
            sts_c.append(st_b)
        st_chunked = m6_tr._cat_m6_states(sts_c)

    assert (st_chunked.ptr, st_chunked.filled, st_chunked.step_count, st_chunked.t_ptr) == (
        st_full.ptr, st_full.filled, st_full.step_count, st_full.t_ptr
    )
    assert st_chunked.step_count == k0 and st_chunked.filled == 128
    assert torch.equal(st_chunked.has_prev, st_full.has_prev)
    assert st_chunked.t_filled is not None and st_full.t_filled is not None and torch.equal(st_chunked.t_filled, st_full.t_filled)
    for attr in ("gru_h", "prev_h", "edge_ema", "k_ring", "pipe_ring", "t_k_ring", "t_v_ring"):
        v_c, v_f = getattr(st_chunked, attr), getattr(st_full, attr)
        assert v_c is not None and v_f is not None
        diff = float((v_c - v_f).abs().max().item())
        assert diff < 1e-4, f"Chunked vs unchunked M6State.{attr} mismatch: max_diff={diff:.3e}"

    # 3. `phase2_update` parity across mb=2 (chunked prefix) vs mb=8 (full batch prefix), plus finite non-zero grads!
    anc_sd = {k: v.detach().clone() for k, v in tr.anchor_policy.state_dict().items()}  # type: ignore[union-attr]
    pert_sd = {k: (v + 0.03 if ("mu_head.3." in k or "log_std_head." in k) else v.clone()) for k, v in anc_sd.items()}
    orig_clip = m6_tr._clip_m6_grads

    def _upd_with_mb(mb: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        tr.anchor_policy.load_state_dict(anc_sd, strict=True)  # type: ignore[union-attr]
        tr.policy.load_state_dict(pert_sd, strict=True)
        tr.cfg.update_micro_batch = int(mb)
        tr.cfg.phase2_ppo_epochs = 1
        grads: dict[str, torch.Tensor] = {}

        def _spy_clip(opt: torch.optim.Optimizer, clip: float) -> float:
            for nm, p in tr.policy.named_parameters():
                if p.grad is not None:
                    grads[nm] = p.grad.detach().clone()
            return orig_clip(opt, clip)

        monkeypatch.setattr(m6_tr, "_clip_m6_grads", _spy_clip)
        try:
            us = tr.phase2_update(ro, lr_now=0.0)
        finally:
            monkeypatch.setattr(m6_tr, "_clip_m6_grads", orig_clip)
        return us, grads

    us_mb2, g_mb2 = _upd_with_mb(2)
    us_mb8, g_mb8 = _upd_with_mb(8)
    assert math.isfinite(us_mb2["loss_total"]) and math.isfinite(us_mb2["grad_norm"]) and us_mb2["grad_norm"] > 0.0
    for key in ("loss_total", "loss_ppo", "kl_ema", "entropy", "grad_norm"):
        assert us_mb2[key] == pytest.approx(us_mb8[key], abs=1e-5, rel=1e-4), f"{key} mismatch mb=2 vs mb=8"
    max_gdiff = max(float((g_mb2[k] - g_mb8[k]).abs().max().item()) for k in g_mb8)
    assert max_gdiff < 1e-4, f"Long-prefix chunked mb=2 vs mb=8 max grad diff={max_gdiff:.3e}"

    # 4. End-to-end 1-step `train()` with `k0=160, H=24, tail_H=32, mb=2` writes clean JSON + console `tail=`!
    tr.cfg.update_micro_batch = 2
    tr.cfg.phase2_ppo_epochs = 2
    tr.policy.load_state_dict(anc_sd, strict=True)
    tr.ema_policy.load_state_dict(anc_sd, strict=True)
    tr.anchor_policy.load_state_dict(anc_sd, strict=True)  # type: ignore[union-attr]
    res = tr.train()
    assert res["completed_step"] == 1 and res["phase"] == "phase2"
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["tail_cost"] is not None and math.isfinite(rows[0]["tail_cost"])
    assert rows[0]["tail_rank_flip_rate"] is not None and 0.0 <= rows[0]["tail_rank_flip_rate"] <= 1.0
    assert rows[0]["cum_sim_ticks"] == B_u * G * (H + tail_H)
    assert math.isfinite(rows[0]["loss_total"]) and math.isfinite(rows[0]["grad_norm"]) and rows[0]["grad_norm"] > 0.0
    json.dumps(rows[0], allow_nan=False)
    out_txt = capsys.readouterr().out
    assert "tail=" in out_txt and "flip=" in out_txt


def test_phase2_tail_choices_mixed_horizon_and_prefetcher_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--phase2-tail-choices` deterministically mixes tails, matches prefetcher `steps`, and logs `tail_horizon` (#591 Comment #72)."""
    import aio.m6.trainer as m6_tr

    # (c) CLI parsing & config validation
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"]))
    assert cfg_def.phase2_tail_choices is None and cfg_def.phase2_tail_horizon == 0
    cfg_mix = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-tail-choices", "0,192"]))
    assert cfg_mix.phase2_tail_choices == (0, 192) and cfg_mix.to_dict()["phase2_tail_choices"] == [0, 192]
    assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-tail-choices", ""])).phase2_tail_choices is None
    with pytest.raises(ValueError, match="phase2-tail-choices"):
        build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-tail-choices=-1,192"]))
    with pytest.raises(ValueError, match="phase2_tail_choices"):
        M6TrainConfig(phase2_tail_choices=(-1, 8))

    # (a) `resolve_phase2_tail_horizon` default fallback & deterministic (0, 192) mixing
    assert all(resolve_phase2_tail_horizon(i, M6TrainConfig(phase2_tail_horizon=0)) == 0 for i in range(16))
    assert all(resolve_phase2_tail_horizon(i, M6TrainConfig(phase2_tail_horizon=192)) == 192 for i in range(16))
    cfg_192 = M6TrainConfig(seed=6001, phase2_tail_horizon=64, phase2_tail_choices=(0, 192))
    seq_a = [resolve_phase2_tail_horizon(i, cfg_192) for i in range(32)]
    seq_b = [resolve_phase2_tail_horizon(i, cfg_192) for i in range(32)]
    assert seq_a == seq_b and set(seq_a) == {0, 192}

    # (a)+(b) End-to-end `phase2_collect` + `train()` prefetcher `steps` parity + JSONL `tail_horizon`
    k0, H, tail_hi, B_u, G = 4, 8, 8, 2, 2
    cfg_run = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_tail_mix"), seed=6103, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=6, phase2_groups=G, phase2_batch_units=B_u,
        phase2_horizon=H, phase2_tail_horizon=0, phase2_tail_choices=(0, tail_hi), phase2_ppo_epochs=1,
        phase2_prefix_choices=(k0,), eval_every=0, full_eval_steps=(), save_every=0, env_workers=1, env_prefetch=4, resume="",
    )
    tails_6 = [resolve_phase2_tail_horizon(i, cfg_run) for i in range(6)]
    assert set(tails_6) == {0, tail_hi} and set(tails_6[1:]) == {0, tail_hi}

    submitted: dict[int, int] = {}
    fetched: dict[int, int] = {}

    class _SpyPrefetcher:
        def __init__(self, *, workers: int, max_prefetch: int, steps: int) -> None:
            self.steps = int(steps)

        def submit(self, ticket: SearchTicket, *, steps: int | None = None) -> None:
            submitted.setdefault(int(ticket.iter_idx), self.steps if steps is None else int(steps))

        def get(self, ticket: SearchTicket, *, device: Any, steps: int | None = None) -> tuple[Any, Any, dict[str, Any]]:
            eff = self.steps if steps is None else int(steps)
            fetched[int(ticket.iter_idx)] = eff
            return build_batch_for_search_ticket(ticket, steps=eff, device=device)

        def close(self) -> None:
            pass

    monkeypatch.setattr(m6_tr, "SearchBatchPrefetcher", _SpyPrefetcher)
    tr = M6Trainer(
        cfg_run,
        phase2_ticket_sampler=lambda i, _c: _fast_linear_ticket(1_000_000 + i, prior_mode="full", use_work_order=True, prehistory_steps=k0, batch_size=B_u),
    )

    # Direct `phase2_collect` on both 0-tail and 8-tail batches
    idx_0, idx_8 = tails_6.index(0), tails_6.index(tail_hi)
    _, cs0 = tr.phase2_collect(idx_0)
    _, cs8 = tr.phase2_collect(idx_8)
    assert cs0["tail_horizon"] == 0 and cs0["tail_cost"] is None and cs0["tail_rank_flip_rate"] is None
    assert cs0["sim_ticks"] == B_u * G * H
    assert cs8["tail_horizon"] == tail_hi and cs8["tail_cost"] is not None and math.isfinite(cs8["tail_cost"])
    assert cs8["tail_rank_flip_rate"] is not None and 0.0 <= cs8["tail_rank_flip_rate"] <= 1.0
    assert cs8["sim_ticks"] == B_u * G * (H + tail_hi)

    # Full `train()` verifies prefetcher `submit` steps == `phase2_collect` `get` steps == `k0 + H + tail_H` and JSONL rows
    tr.train()
    for p2_i, exp_tail in enumerate(tails_6):
        tid = 1_000_000 + p2_i
        exp_steps = k0 + H + exp_tail
        assert fetched[tid] == exp_steps
        if p2_i > 0:
            assert submitted[tid] == exp_steps == fetched[tid]
    rows = [json.loads(line) for line in (tmp_path / "p2_tail_mix" / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["tail_horizon"] for r in rows] == tails_6
    for r, exp_tail in zip(rows, tails_6):
        if exp_tail == 0:
            assert r["tail_cost"] is None and r["tail_rank_flip_rate"] is None
        else:
            assert r["tail_cost"] is not None and math.isfinite(r["tail_cost"])
            assert r["tail_rank_flip_rate"] is not None and 0.0 <= r["tail_rank_flip_rate"] <= 1.0


def test_phase2_amp_burst_cli_validation_and_statistical_exactness() -> None:
    """CLI parsing, validation bounds, and antithetic unit-variance directional burst statistics (#591 Comment #74)."""
    import aio.m6.trainer as m6_tr

    # 1. CLI parsing & config defaults / bounds
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"]))
    assert cfg_def.phase2_amp_burst_steps == 0 and cfg_def.phase2_amp_burst_corr == 0.0
    cfg_on = build_m6_train_config_from_args(
        ap.parse_args(["--m6-flagship", "--phase2-amp-burst-steps", "8", "--phase2-amp-burst-corr", "0.7"])
    )
    assert cfg_on.phase2_amp_burst_steps == 8 and cfg_on.phase2_amp_burst_corr == pytest.approx(0.7)
    assert cfg_on.to_dict()["phase2_amp_burst_steps"] == 8
    assert cfg_on.to_dict()["phase2_amp_burst_corr"] == pytest.approx(0.7)
    assert M6TrainConfig(phase2_amp_burst_steps=0, phase2_amp_burst_corr=0.95).phase2_amp_burst_corr == pytest.approx(0.95)
    for bad_kw in (
        {"phase2_amp_burst_steps": -1},
        {"phase2_amp_burst_corr": -0.01},
        {"phase2_amp_burst_corr": 0.96},
        {"phase2_amp_burst_corr": float("nan")},
    ):
        with pytest.raises(ValueError, match="phase2_amp_burst"):
            M6TrainConfig(**bad_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phase2_amp_burst_steps"):
        build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-amp-burst-steps", "-2"]))
    with pytest.raises(ValueError, match="phase2_amp_burst_corr"):
        build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-amp-burst-corr", "0.96"]))

    # 2. Statistical exactness of `_sample_phase2_amp_burst` for even G=4 (antithetic pairing) and odd G=3
    gen = torch.Generator(device="cpu").manual_seed(2026074)
    s4 = m6_tr._sample_phase2_amp_burst(8192, 4, gen)
    assert s4.shape == (8192, 4)
    assert float(s4.sum(dim=1).abs().max().item()) < 1e-6, "G=4 burst must be exact zero-sum per unit"
    s4_sorted = s4.sort(dim=1).values
    assert float((s4_sorted + s4_sorted.flip(1)).abs().max().item()) == 0.0, "G=4 must have exact [z, -z] antithetic pairs"
    assert bool(((s4 > 0.0).sum(dim=1) == 2).all().item()) and bool(((s4 < 0.0).sum(dim=1) == 2).all().item())
    assert abs(float(s4.mean().item())) < 0.05
    assert abs(float(s4.var(unbiased=False).item()) - 1.0) < 0.05
    for g_i in range(4):
        assert abs(float(s4[:, g_i].mean().item())) < 0.05
        assert abs(float(s4[:, g_i].var(unbiased=False).item()) - 1.0) < 0.05

    s3 = m6_tr._sample_phase2_amp_burst(8192, 3, gen)
    assert s3.shape == (8192, 3) and float(s3.sum(dim=1).abs().max().item()) < 1e-6
    assert abs(float(s3.mean().item())) < 0.05 and abs(float(s3.var(unbiased=False).item()) - 1.0) < 0.05

    # 3. Coordinate-wise directional blend preserves exact zero-mean & unit-variance, falling back to isotropic at mu~0
    c = 0.7
    b_s = math.sqrt(1.0 - c * c)
    eps_raw = torch.randn((8192 * 4, 3), generator=gen, dtype=torch.float32)
    mu_t = torch.tensor([0.5, -0.4, 5e-4], dtype=torch.float32).expand(8192 * 4, 3)
    dir_t = torch.where(mu_t.abs() > 1e-3, mu_t.sign(), torch.zeros_like(mu_t))
    eps_mix = torch.where(dir_t != 0.0, b_s * eps_raw + c * s4.reshape(-1, 1) * dir_t, eps_raw)
    for m_i in (0, 1, 2):
        assert abs(float(eps_mix[:, m_i].mean().item())) < 0.05
        assert abs(float(eps_mix[:, m_i].var(unbiased=False).item()) - 1.0) < 0.05
    assert torch.equal(eps_mix[:, 2], eps_raw[:, 2]), "|mu| <= 1e-3 must keep pure isotropic Gaussian"


def test_phase2_amp_burst_zero_invariance_and_hflash_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zero-change invariance for steps=0 or corr=0.0, and real Hflash Phase 2 collect+update+train with burst (#591 #74/#76)."""
    import aio.m6.trainer as m6_tr

    B_u, G, k0, H, tail_H = 4, 4, 8, 24, 8
    tkt = _fast_linear_ticket(74_001, prior_mode="mixed", use_work_order=True, prehistory_steps=k0, batch_size=B_u)

    def _mk_trainer(tag: str, *, burst_steps: int, burst_corr: float, tail_h: int = 0, ppo_epochs: int = 2) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / tag), seed=6174, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=G, phase2_batch_units=B_u,
            phase2_horizon=H, phase2_tail_horizon=tail_h, phase2_ppo_epochs=ppo_epochs,
            phase2_amp_burst_steps=burst_steps, phase2_amp_burst_corr=burst_corr,
            phase2_prefix_choices=(k0,), eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt)

    # 1. Exact bit-for-bit invariance when steps=0 or corr=0.0 (both collect & update, no burst keys stored)
    tr_base = _mk_trainer("base", burst_steps=0, burst_corr=0.0)
    sd0 = {k: v.detach().clone() for k, v in tr_base.policy.state_dict().items()}
    ro0, cs0 = tr_base.phase2_collect(0)
    assert cs0["amp_burst_ret_corr"] is None and cs0["amp_burst_restrain_win_rate"] is None
    assert all(k not in ro0 for k in ("burst_z", "burst_dir", "burst_c"))
    us0 = tr_base.phase2_update(ro0, lr_now=2e-5)
    sd_after0 = {k: v.detach().clone() for k, v in tr_base.policy.state_dict().items()}

    for tag, bs, bc in (("steps0_corr07", 0, 0.7), ("steps8_corr0", 8, 0.0)):
        tr_z = _mk_trainer(tag, burst_steps=bs, burst_corr=bc)
        tr_z.policy.load_state_dict(sd0, strict=True)
        tr_z.ema_policy.load_state_dict(sd0, strict=True)
        tr_z.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
        ro_z, cs_z = tr_z.phase2_collect(0)
        assert cs_z["amp_burst_ret_corr"] is None and cs_z["amp_burst_restrain_win_rate"] is None
        assert all(k not in ro_z for k in ("burst_z", "burst_dir", "burst_c"))
        assert cs_z["op_cost"] == cs0["op_cost"]
        for key in ("u_raw", "lp_old", "adv", "act_mask", "alive_pre"):
            assert torch.equal(ro_z[key], ro0[key]), f"Zero-change invariance failed on {tag}:{key}"
        us_z = tr_z.phase2_update(ro_z, lr_now=2e-5)
        for k_m in ("loss_total", "loss_ppo", "kl_ema", "entropy", "grad_norm"):
            assert us_z[k_m] == us0[k_m], f"Update invariance failed on {tag}:{k_m}"
        for k_p, v_p in tr_z.policy.state_dict().items():
            assert torch.equal(v_p, sd_after0[k_p]), f"Weight invariance failed on {tag}:{k_p}"

    # 2. End-to-end real Hflash `phase2_collect` + `phase2_update` + `train()` with burst=(8, 0.7) and tail_H=8
    tr_b = _mk_trainer("burst_e2e", burst_steps=8, burst_corr=0.7, tail_h=tail_H)
    tr_b.policy.load_state_dict(sd0, strict=True)
    tr_b.ema_policy.load_state_dict(sd0, strict=True)
    tr_b.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_b, cs_b = tr_b.phase2_collect(0)
    assert cs_b["amp_burst_ret_corr"] is not None and math.isfinite(cs_b["amp_burst_ret_corr"])
    assert -1.0 <= cs_b["amp_burst_ret_corr"] <= 1.0
    assert cs_b["amp_burst_restrain_win_rate"] is not None and math.isfinite(cs_b["amp_burst_restrain_win_rate"])
    assert 0.0 <= cs_b["amp_burst_restrain_win_rate"] <= 1.0
    assert not torch.equal(ro_b["u_raw"][:, :8], ro0["u_raw"][:, :8]), "Active burst should alter early-segment actions"
    assert ro_b["burst_z"].shape == (B_u * G,) and ro_b["burst_z"].dtype == torch.float32
    assert ro_b["burst_dir"].shape == (B_u * G, 8, ro_b["u_raw"].shape[-1]) and ro_b["burst_dir"].dtype == torch.int8
    assert set(int(v) for v in torch.unique(ro_b["burst_dir"]).tolist()).issubset({-1, 0, 1})
    assert ro_b["burst_c"] == pytest.approx(0.7)

    # Verify exact epoch-0 conditional log-prob parity (`ratio == 1.0`) across both t < 8 and t >= 8!
    tr_chk = _mk_trainer("burst_chk", burst_steps=8, burst_corr=0.7, tail_h=tail_H, ppo_epochs=1)
    tr_chk.policy.load_state_dict(sd0, strict=True)
    tr_chk.ema_policy.load_state_dict(sd0, strict=True)
    tr_chk.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    orig_lp = m6_tr._squashed_gaussian_log_prob
    lp_chunks: list[torch.Tensor] = []

    def _spy_lp(u_r: torch.Tensor, mu: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        out = orig_lp(u_r, mu, sig)
        lp_chunks.append(out.detach().clone())
        return out

    monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", _spy_lp)
    tr_chk.phase2_update(ro_b, lr_now=0.0)
    monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", orig_lp)
    am_b = ro_b["act_mask"].float()
    lp_new_all = (torch.cat(lp_chunks, dim=0) * am_b).sum(dim=-1) / am_b.sum(dim=-1).clamp_min(1.0)
    assert float((lp_new_all - ro_b["lp_old"]).abs().max().item()) < 1e-5

    us_b = tr_b.phase2_update(ro_b, lr_now=2e-5)
    for k_m in ("loss_total", "loss_ppo", "kl_ema", "entropy", "grad_norm"):
        assert math.isfinite(us_b[k_m]), f"Non-finite phase2_update metric {k_m}={us_b[k_m]}"
    assert us_b["grad_norm"] > 0.0

    # Reset and run 1 full `train()` step to verify strict JSONL & console logging
    tr_b.policy.load_state_dict(sd0, strict=True)
    tr_b.ema_policy.load_state_dict(sd0, strict=True)
    tr_b.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    capsys.readouterr()
    res = tr_b.train()
    assert res["completed_step"] == 1 and res["phase"] == "phase2"
    rows = [json.loads(line) for line in (tmp_path / "burst_e2e" / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["amp_burst_ret_corr"] is not None and -1.0 <= rows[0]["amp_burst_ret_corr"] <= 1.0
    assert rows[0]["amp_burst_restrain_win_rate"] is not None and 0.0 <= rows[0]["amp_burst_restrain_win_rate"] <= 1.0
    json.dumps(rows[0], allow_nan=False)
    out_txt = capsys.readouterr().out
    assert "burst_r=" in out_txt and "rwin=" in out_txt


def test_phase2_amp_burst_conditional_logp_eliminates_cross_actuator_sign_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact Comment #76 2-actuator counterexample: conditional burst logp eliminates cross-actuator sign flip (#591 #76)."""
    from types import SimpleNamespace
    import aio.m6.trainer as m6_tr

    class _ConstPolicy(torch.nn.Module):
        def __init__(self, init_means: tuple[float, float] = (0.25, 0.25)) -> None:
            super().__init__()
            self.means = torch.nn.Parameter(torch.tensor(init_means, dtype=torch.float32))

        def forward_seq(self, cv: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            x = self.means[None, None, :].expand(cv.shape[0], cv.shape[1], 2)
            return {"mu_phys": x, "log_std_phys": torch.full_like(x, m6_tr.LOG_STD_INIT_BIAS)}

    B, G, M, seed = 16384, 4, 2, 6001
    bg = B * G
    orig_lp = m6_tr._squashed_gaussian_log_prob
    kl_shifted: dict[float, float] = {}

    for c in (0.0, 0.4, 0.7):
        cfg = M6TrainConfig(
            phase2_std_min=0.05, phase2_std_max=0.15,
            phase2_amp_burst_steps=1, phase2_amp_burst_corr=c,
            phase2_ppo_epochs=1, update_micro_batch=bg, update_mem_budget_units=0,
        )
        policy = _ConstPolicy((0.25, 0.25))
        opt = torch.optim.SGD(policy.parameters(), lr=0.0)
        runner = SimpleNamespace(
            cfg=cfg, device=torch.device("cpu"), ac_type="cpu", use_bf16=False,
            m6_cfg=None, anchor_policy=_ConstPolicy((0.25, 0.25)), ema_policy=_ConstPolicy((0.25, 0.25)),
            policy=policy, optimizer=opt, aux_heads=None, _forward_seq_fn=policy.forward_seq,
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        eps = torch.randn((1, bg, M), generator=gen)[0]
        burst = m6_tr._sample_phase2_amp_burst(B, G, gen).reshape(bg, 1)
        mu = policy.means.detach().expand(bg, M)
        sig = m6_tr._phase2_std(torch.full_like(mu, m6_tr.LOG_STD_INIT_BIAS), cfg.phase2_std_min, cfg.phase2_std_max)
        dir_t = torch.where(mu.abs() > 1e-3, mu.sign(), torch.zeros_like(mu)).to(torch.int8)
        burst_s = math.sqrt(max(0.0, 1.0 - c * c))
        mu_lp, sig_lp = m6_tr._phase2_burst_cond_params(mu, sig, c * burst, dir_t, burst_s) if c > 0.0 else (mu, sig)
        u = (mu_lp + sig_lp * eps).clamp(-6.0, 6.0)
        cost = 2.0 - u[:, 0].tanh() + 0.25 * u[:, 1].tanh()
        alive = torch.ones((bg, 1), dtype=torch.bool)
        _, adv = _compute_rloo_returns_and_advantages(cost[:, None], alive, G, 0.99)
        lp_old = orig_lp(u, mu_lp, sig_lp).mean(-1, keepdim=True)
        roll: dict[str, Any] = {k: torch.zeros((bg, 1, M)) for k in m6_tr._SEQ_KEYS}
        roll.update(
            B_u=B, G=G, k0=0, prefix=None, u_raw=u[:, None], lp_old=lp_old,
            act_mask=alive[:, :, None].expand(bg, 1, M), alive_pre=alive, adv=adv,
        )
        if c > 0.0:
            roll.update(burst_z=burst.reshape(bg), burst_dir=dir_t[:, None, :], burst_c=float(c))

        # Direct conditional autograd reference on identical samples & advantages
        m_ref = policy.means.detach().clone().requires_grad_(True)
        lp_ref = orig_lp(u, m_ref + sig * c * burst, sig * burst_s).mean(-1)
        ref_ascent = torch.autograd.grad(((lp_ref - lp_ref.detach()).exp() * adv[:, 0]).mean(), m_ref)[0].tolist()

        # Spy on epoch-0 lp_new inside M6Trainer.phase2_update to verify exact ratio == 1.0
        lp_seen: list[torch.Tensor] = []

        def _spy_lp(u_r: torch.Tensor, mu_in: torch.Tensor, sig_in: torch.Tensor) -> torch.Tensor:
            out = orig_lp(u_r, mu_in, sig_in)
            lp_seen.append(out.detach().clone())
            return out

        grads: list[torch.Tensor] = []
        h = policy.means.register_hook(lambda grad: grads.append(-grad.detach().clone()))
        monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", _spy_lp)
        try:
            res = M6Trainer.phase2_update(runner, roll, lr_now=0.0)  # type: ignore[arg-type]
        finally:
            monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", orig_lp)
            h.remove()

        lp_new = torch.cat(lp_seen, dim=0).mean(dim=-1)
        assert float((lp_new - lp_old).abs().max().item()) < 1e-6, f"Epoch-0 ratio!=1 for c={c}"
        ascent = torch.stack(grads).sum(dim=0).tolist()
        assert ascent[0] > 0.0 and ascent[1] < 0.0, f"Cross-actuator sign flip at c={c}: ascent={ascent}"
        assert ascent[0] == pytest.approx(ref_ascent[0], rel=1e-4)
        assert ascent[1] == pytest.approx(ref_ascent[1], rel=1e-4)
        assert res["kl_ema"] == pytest.approx(0.0, abs=1e-12), "Anchor KL must stay strictly on unconditional deploy policy"

        # Anchor KL invariance check with shifted anchor: must stay identical across c=0.0, 0.4, 0.7!
        runner.anchor_policy = _ConstPolicy((0.10, -0.15))
        kl_shifted[c] = float(M6Trainer.phase2_update(runner, roll, lr_now=0.0)["kl_ema"])  # type: ignore[arg-type]

    assert kl_shifted[0.4] == pytest.approx(kl_shifted[0.0], rel=1e-6)
    assert kl_shifted[0.7] == pytest.approx(kl_shifted[0.0], rel=1e-6)
    assert kl_shifted[0.0] > 0.0

    # Multi-step mixed burst_dir in {-1, 0, +1} with burst_W=2 < T=4: exact epoch-0 parity & unconditional fallback!
    T, burst_W, b_small = 4, 2, 16
    cfg_m = M6TrainConfig(
        phase2_std_min=0.05, phase2_std_max=0.15, phase2_amp_burst_steps=burst_W,
        phase2_amp_burst_corr=0.7, phase2_ppo_epochs=1, update_micro_batch=8, update_mem_budget_units=0,
    )
    mu_m = torch.tensor([0.25, -0.25, 0.0], dtype=torch.float32)
    sig_m = m6_tr._phase2_std(torch.full_like(mu_m, m6_tr.LOG_STD_INIT_BIAS), cfg_m.phase2_std_min, cfg_m.phase2_std_max)
    bdir_m = torch.tensor([1, -1, 0], dtype=torch.int8)[None, None, :].expand(b_small, burst_W, 3).contiguous()
    bz_m = torch.linspace(-1.5, 1.5, b_small, dtype=torch.float32)
    bs_m = math.sqrt(1.0 - 0.7 * 0.7)
    mu_w, sig_w = m6_tr._phase2_burst_cond_params(
        mu_m[None, None, :].expand(b_small, burst_W, 3),
        sig_m[None, None, :].expand(b_small, burst_W, 3),
        (0.7 * bz_m)[:, None, None], bdir_m, bs_m,
    )
    assert torch.equal(mu_w[:, :, 2], mu_m[2].expand(b_small, burst_W))
    assert torch.equal(sig_w[:, :, 2], sig_m[2].expand(b_small, burst_W))
    assert torch.allclose(mu_w[:, :, 0] - mu_m[0], -(mu_w[:, :, 1] - mu_m[1]), atol=1e-7)

    # Absent `burst_z` in rollout preserves exact unconditional behavior even when cfg has corr=0.7!
    class _Fixed3(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.means = torch.nn.Parameter(mu_m.clone())

        def forward_seq(self, cv: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            x = self.means[None, None, :].expand(cv.shape[0], cv.shape[1], 3)
            return {"mu_phys": x, "log_std_phys": torch.full_like(x, m6_tr.LOG_STD_INIT_BIAS)}

    gen_m = torch.Generator(device="cpu").manual_seed(7601)
    u_m = torch.randn((b_small, T, 3), generator=gen_m) * 0.1 + mu_m
    alive_m = torch.ones((b_small, T), dtype=torch.bool)
    adv_m = torch.randn((b_small, T), generator=gen_m)
    lp_uncond = orig_lp(u_m, mu_m, sig_m).mean(dim=-1)
    roll_uncond: dict[str, Any] = {k: torch.zeros((b_small, T, 3)) for k in m6_tr._SEQ_KEYS}
    roll_uncond.update(
        B_u=b_small // 4, G=4, k0=0, prefix=None, u_raw=u_m, lp_old=lp_uncond,
        act_mask=alive_m[:, :, None].expand(b_small, T, 3), alive_pre=alive_m, adv=adv_m,
    )
    g_u: list[torch.Tensor] = []
    for corr_cfg in (0.0, 0.7):
        pol_u = _Fixed3()
        run_u = SimpleNamespace(
            cfg=M6TrainConfig(
                phase2_std_min=0.05, phase2_std_max=0.15, phase2_amp_burst_steps=burst_W,
                phase2_amp_burst_corr=corr_cfg, phase2_ppo_epochs=1, update_micro_batch=8, update_mem_budget_units=0,
            ),
            device=torch.device("cpu"), ac_type="cpu", use_bf16=False, m6_cfg=None,
            anchor_policy=_Fixed3(), ema_policy=_Fixed3(), policy=pol_u,
            optimizer=torch.optim.SGD(pol_u.parameters(), lr=0.0), aux_heads=None, _forward_seq_fn=pol_u.forward_seq,
        )
        acc: list[torch.Tensor] = []
        pol_u.means.register_hook(lambda grad, _a=acc: _a.append(grad.detach().clone()))
        M6Trainer.phase2_update(run_u, roll_uncond, lr_now=0.0)  # type: ignore[arg-type]
        g_u.append(torch.stack(acc).sum(dim=0))
    assert torch.equal(g_u[0], g_u[1]), "Absent burst_z must preserve bit-for-bit unconditional behavior"


# ==============================================================================
# 10. Phase 1 Public-History OmniPlan Teacher + Readout LR + Zero-Aux Fast Path
# ==============================================================================
def test_phase1_omniplan_config_cli_optimizer_and_ema_ckpt_loading(tmp_path: Path) -> None:
    """Validate M6TrainConfig, CLI parsing, readout_lr_mult in build_m6_optimizer, and policy_ema ckpt loading."""
    from aio.m2_net import AIOM2Net, save_aio_m2_ckpt

    # 1. Defaults preserve exact backwards compatibility
    cfg_def = M6TrainConfig()
    assert cfg_def.phase1_teacher == "oracle"
    assert cfg_def.phase1_teacher_ckpt is None
    assert math.isclose(cfg_def.phase1_readout_lr_mult, 0.5, rel_tol=1e-12)
    assert math.isclose(cfg_def.aux_coef, 0.20, rel_tol=1e-12)

    # 2. Validation rules
    with pytest.raises(ValueError, match="phase1_teacher"):
        M6TrainConfig(phase1_teacher="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phase1_teacher_ckpt"):
        M6TrainConfig(phase1_teacher="omniplan", phase1_teacher_ckpt=None)
    with pytest.raises(ValueError, match="phase1_teacher_ckpt"):
        M6TrainConfig(phase1_teacher="omniplan", phase1_teacher_ckpt="   ")
    # Allowed when Phase 1 is not running
    assert M6TrainConfig(phase1_teacher="omniplan", phase1_teacher_ckpt=None, stage="phase2", phase1_iters=0).stage == "phase2"
    assert M6TrainConfig(phase1_teacher="omniplan", phase1_teacher_ckpt=None, stage="all", phase1_iters=0).phase1_iters == 0
    for bad_mult in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="phase1_readout_lr_mult"):
            M6TrainConfig(phase1_readout_lr_mult=bad_mult)

    # 3. CLI parsing
    ap = build_arg_parser()
    cfg_cli_def = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"]))
    assert cfg_cli_def.phase1_teacher == "oracle" and cfg_cli_def.phase1_teacher_ckpt is None
    assert cfg_cli_def.phase1_readout_lr_mult == pytest.approx(0.5) and cfg_cli_def.aux_coef == pytest.approx(0.20)
    cfg_cli = build_m6_train_config_from_args(
        ap.parse_args([
            "--phase1-teacher", "omniplan",
            "--phase1-teacher-ckpt", "foo.pt",
            "--phase1-readout-lr-mult", "1.5",
            "--aux-coef", "0.0",
        ])
    )
    assert cfg_cli.phase1_teacher == "omniplan"
    assert cfg_cli.phase1_teacher_ckpt == "foo.pt"
    assert cfg_cli.phase1_readout_lr_mult == pytest.approx(1.5)
    assert cfg_cli.aux_coef == pytest.approx(0.0)

    # 4. build_m6_optimizer(..., readout_lr_mult=1.5) sets exact readout_mu LR while keeping log_std μP scaling
    pol = M6Policy(M6Config(size="small"))
    base_lr = 2e-4
    opt = build_m6_optimizer(pol, None, lr=base_lr, readout_lr_mult=1.5)
    by_pid = {id(p): g for g in opt.param_groups for p in g["params"]}
    exp_ls = min(1.0, 256.0 / float(pol.cfg.d_ch))
    for name, p in pol.named_parameters():
        g = by_pid[id(p)]
        if name.startswith("mu_head.3."):
            assert g.get("is_readout") is True and g["lr_mult"] == pytest.approx(1.5)
            assert g["lr"] == pytest.approx(base_lr * 1.5) and g["weight_decay"] == 0.0
        elif name.startswith("log_std_head."):
            assert g.get("is_readout") is True and g["lr_mult"] == pytest.approx(exp_ls)
            assert g["lr"] == pytest.approx(base_lr * exp_ls)

    # 5. Checkpoint loading prefers `policy_ema` over `policy`, freezes params, and sets eval()
    raw_net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32)
    ema_net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32)
    with torch.no_grad():
        for p in raw_net.parameters():
            p.fill_(0.11)
        for p in ema_net.parameters():
            p.fill_(0.22)
    ckpt_p = tmp_path / "tiny_omni.pt"
    save_aio_m2_ckpt(str(ckpt_p), raw_net, policy_ema=ema_net)
    cfg_ck = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "run_ck"), seed=6201, device="cpu", bf16=False,
        stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt=str(ckpt_p),
        phase1_readout_lr_mult=1.5, aux_coef=0.0, phase1_iters=1, phase2_iters=0,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_ck = M6Trainer(cfg_ck)
    assert tr_ck.aux_heads is None
    assert tr_ck.phase1_teacher_net is not None
    assert not tr_ck.phase1_teacher_net.training
    assert all(not p.requires_grad for p in tr_ck.phase1_teacher_net.parameters())
    first_p = next(tr_ck.phase1_teacher_net.parameters())
    assert torch.allclose(first_p, torch.full_like(first_p, 0.22))
    ro_groups = [g for g in tr_ck.optimizer.param_groups if g.get("is_readout")]
    assert any(math.isclose(g["lr_mult"], 1.5, rel_tol=1e-9) for g in ro_groups)


def test_phase1_omniplan_e2e_zero_aux_prev_act_outer_pi_hold_gate_ckpt_and_phase2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end OmniPlan Phase 1 + zero-aux fast path on normal 12x5 and wired blind outer_pi_sp tickets."""
    from aio.m2_net import AIOM2Controller, AIOM2Net
    import aio.m6.trainer as m6_tr

    torch.manual_seed(6202)
    tiny_teacher = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()

    # Forbidden privileged-aux extractors MUST NOT be called when aux_coef == 0.0
    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Privileged aux extraction must be skipped when aux_coef == 0.0")

    monkeypatch.setattr(m6_tr, "extract_privileged_snapshot", _forbid)
    monkeypatch.setattr(m6_tr, "extract_fault_targets_m2", _forbid)

    # A. Normal 12x5 ticket with prehistory + mixed DAgger (`p_student=0.5`): verify `_prev_act` sync, zero-aux, update
    cfg_norm = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "omni_norm"), seed=6203, device="cpu", bf16=False,
        stage="all", phase1_teacher="omniplan", phase1_teacher_ckpt="<in-memory>",
        phase1_readout_lr_mult=1.5, aux_coef=0.0, phase1_iters=2, phase2_iters=1,
        phase1_batch_size=4, episode_steps=12, max_prehistory=4, updates_per_iter=1,
        update_micro_batch=4, phase2_groups=2, phase2_batch_units=2, phase2_horizon=8,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr = M6Trainer(
        cfg_norm,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="full", prehistory_steps=4, batch_size=4),
        phase1_teacher_policy=tiny_teacher,
    )
    assert tr.aux_heads is None
    assert tr.phase1_teacher_net is not None

    seen_prev_acts: list[torch.Tensor | None] = []
    teacher_raw_acts: list[torch.Tensor] = []
    exec_acts: list[torch.Tensor] = []
    orig_act = AIOM2Controller.act
    orig_hstep = m6_tr.hflash_step

    def _spy_act(self_ctl: AIOM2Controller, obs: Any) -> torch.Tensor:
        seen_prev_acts.append(None if self_ctl._prev_act is None else self_ctl._prev_act.detach().clone())
        # Force an extreme proposal (+1.0) on unit 0 so realized exec_t (via clipping/DAgger/prehistory) differs from proposal!
        out = orig_act(self_ctl, obs)
        out = out.clone()
        out[0] = 1.0
        teacher_raw_acts.append(out.detach().clone())
        return out

    def _spy_hstep(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        # Only record rollout steps (B == 4), not Hold gate sub-batch steps
        if int(b.n) == 4 and len(exec_acts) < 16:
            exec_acts.append(a.detach().to(torch.float32).clone())
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(AIOM2Controller, "act", _spy_act)
    monkeypatch.setattr(m6_tr, "hflash_step", _spy_hstep)
    traj_n, met_n = tr.phase1_collect(1, p_student=0.5)
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)

    # Compute the exact deterministic orc_idx for (seed=6203, step_idx=1, B=4, p_student=0.5)
    gen_chk = torch.Generator(device="cpu").manual_seed(((6203 * 1000003) ^ (1 * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
    orc_idx_chk = (~(torch.rand(4, generator=gen_chk) < 0.5)).nonzero().flatten()
    assert 0 < int(orc_idx_chk.numel()) < 4

    assert traj_n["aux_targets"] == {}
    assert bool(traj_n["dir_known"].all().item())
    assert len(seen_prev_acts) == 16 and len(exec_acts) == 16
    assert seen_prev_acts[0] is None
    diff_from_raw = 0
    for k in range(1, 16):
        assert seen_prev_acts[k] is not None
        assert int(seen_prev_acts[k].shape[0]) == int(orc_idx_chk.numel())
        assert torch.allclose(seen_prev_acts[k], exec_acts[k - 1].index_select(0, orc_idx_chk), atol=1e-6), (
            f"teacher_ctl._prev_act at tick {k} must match realized exec[orc_idx] at tick {k - 1}"
        )
        if not torch.allclose(teacher_raw_acts[k - 1], exec_acts[k - 1].index_select(0, orc_idx_chk), atol=1e-4):
            diff_from_raw += 1
    assert diff_from_raw >= 4, "Test must exercise ticks where realized exec differs from unclipped teacher proposal"

    # Verify phase1_update passes return_features=False, skips aux, and produces finite non-zero grad
    ret_feat_flags: list[bool] = []
    orig_fwd = tr._forward_seq_fn

    def _spy_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        ret_feat_flags.append(bool(kwargs.get("return_features", False)))
        return orig_fwd(*args, **kwargs)

    tr._forward_seq_fn = _spy_fwd
    tr.recent_ring.append(traj_n)
    upd_n = tr.phase1_update(lr_now=3e-4)
    tr._forward_seq_fn = orig_fwd
    assert ret_feat_flags and all(f is False for f in ret_feat_flags)
    assert upd_n["loss_aux"] == 0.0 and upd_n["aux_sign_acc"] is None
    assert math.isfinite(upd_n["loss_total"]) and upd_n["loss_pi"] > 0.0 and upd_n["grad_norm"] > 0.0

    # B. Save + load checkpoint round-trip with aux_heads is None
    tr.completed_step = 1
    tr.save_checkpoint(1)
    tr_re = M6Trainer(
        cfg_norm,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="full", prehistory_steps=4, batch_size=4),
        phase1_teacher_policy=tiny_teacher,
    )
    tr_re.load_checkpoint(tr.last_ckpt_path)
    assert tr_re.aux_heads is None and tr_re.completed_step == 1
    for (k1, v1), (k2, v2) in zip(tr.policy.state_dict().items(), tr_re.policy.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    tr_re.recent_ring.append(traj_n)
    upd_re = tr_re.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd_re["loss_total"]) and upd_re["loss_aux"] == 0.0

    # C. Wired `outer_pi_sp` + `prior_mode="none"` blind ticket (k_sim < BLIND_START everywhere):
    #    outer_pi_bm authorized ports MUST NOT be zeroed out in action_mask, and dir_known is all True!
    def _build_all_sp_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        base = PR.build(2, seed=tkt.env_seed, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
        wo = compile_work_order(
            base,
            WorkOrderRecipe(
                wiring_modes=("all_sp",),
                period_ticks_choices=(1,),
                delay_ticks_choices=(0,),
                in_flight_policies=("ordered_pipelined",),
                auth_event_prob=0.0,
                plan_steps=steps,
            ),
            seed=tkt.wo_seed,
        )
        return wo.batch, wo.initial_state, {"wired": True}

    tkt_wb = _fast_linear_ticket(7, prior_mode="none", quiet=True, use_work_order=True, prehistory_steps=4, batch_size=2)
    tr_wb = M6Trainer(
        M6TrainConfig(
            size="small", out_dir=str(tmp_path / "omni_wb"), seed=6205, device="cpu", bf16=False,
            stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt="<in-memory>",
            aux_coef=0.0, phase1_iters=1, phase2_iters=0, phase1_batch_size=2,
            episode_steps=16, max_prehistory=4, updates_per_iter=1, update_micro_batch=2,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        ),
        ticket_sampler=lambda _idx, _tc: tkt_wb,
        batch_builder=_build_all_sp_batch,
        phase1_teacher_policy=tiny_teacher,
    )
    # Small non-zero teacher action stays well within Hold margin (+0.5) while proving non-zero outer_pi_bm labels!
    monkeypatch.setattr(
        AIOM2Controller, "act",
        lambda self_ctl, obs: torch.full_like(orig_act(self_ctl, obs), 0.005),
    )
    traj_wb, met_wb = tr_wb.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)

    opi_wb = traj_wb["outer_pi_bm"]
    opi_exp = opi_wb[:, None, :].expand_as(traj_wb["action_mask"])
    assert bool(opi_wb.any().item()), "Expected all_sp wired batch to have outer_pi_sp ports"
    assert traj_wb["aux_targets"] == {}
    assert bool(traj_wb["dir_known"].all().item())
    assert met_wb["tbh"] == pytest.approx(1.0)
    opi_act_mask = traj_wb["action_mask"][opi_exp]
    assert bool(opi_act_mask.any().item()), "OmniPlan Phase 1 MUST NOT zero authorized outer_pi_bm ports in action_mask"
    assert float(traj_wb["oracle_a_can"][opi_exp & traj_wb["action_mask"]].abs().max().item()) > 1e-4
    tr_wb.recent_ring.append(traj_wb)
    upd_wb = tr_wb.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd_wb["loss_total"]) and upd_wb["loss_aux"] == 0.0 and upd_wb["aux_sign_acc"] is None

    # Verify student rollout (`p_student=1.0`) also does NOT zero authorized outer_pi_bm ports!
    with torch.no_grad():
        tr_wb.policy.mu_head[3].bias.fill_(0.5)
    stu_exec: list[torch.Tensor] = []

    def _rec_stu_step(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        if k >= 4:
            stu_exec.append(a.detach().to(torch.float32).clone())
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(m6_tr, "hflash_step", _rec_stu_step)
    tr_wb.phase1_collect(2, p_student=1.0)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)
    assert stu_exec and float(torch.stack(stu_exec, dim=1)[opi_exp].abs().max().item()) > 1e-3

    # D. Hold + trip quality gate blocks bad/tripped units on real Hflash quiet physics:
    #    Unit 0 slams +1.0 every tick (loses badly to Hold on quiet ticket -> hold_ok=False);
    #    Unit 1 holds 0.0 (matches Hold -> hold_ok=True).
    tr_hg = M6Trainer(
        M6TrainConfig(
            size="small", out_dir=str(tmp_path / "omni_hg"), seed=6209, device="cpu", bf16=False,
            stage="all", phase1_teacher="omniplan", phase1_teacher_ckpt="<in-memory>",
            aux_coef=0.0, phase1_iters=1, phase2_iters=1, phase1_batch_size=2,
            episode_steps=24, max_prehistory=0, updates_per_iter=1, update_micro_batch=2,
            phase2_groups=2, phase2_batch_units=2, phase2_horizon=8,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        ),
        ticket_sampler=lambda _idx, _tc: _fast_linear_ticket(9, prior_mode="full", quiet=True, prehistory_steps=0, batch_size=2),
        phase1_teacher_policy=tiny_teacher,
    )

    def _bad_u0_good_u1(self_ctl: AIOM2Controller, obs: Any) -> torch.Tensor:
        z = torch.zeros_like(orig_act(self_ctl, obs))
        z[0] = 1.0
        return z

    monkeypatch.setattr(AIOM2Controller, "act", _bad_u0_good_u1)
    traj_hg, met_hg = tr_hg.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(AIOM2Controller, "act", orig_act)

    assert not bool(traj_hg["action_mask"][0].any().item()), "Bad/tripped teacher unit 0 MUST be blocked by Hold gate"
    assert bool(traj_hg["action_mask"][1].any().item()), "Safe teacher unit 1 MUST pass Hold gate"
    assert met_hg["tbh"] == pytest.approx(0.5)

    # E. enter_phase2() drops phase1_teacher_net cleanly (100% teacher-free Phase 2 guarantee)
    assert tr_hg.phase1_teacher_net is not None
    tr_hg.enter_phase2()
    assert tr_hg.phase == "phase2"
    assert tr_hg.phase1_teacher_net is None
    assert tr_hg.aux_heads is None
    assert tr_hg.anchor_policy is not None


def test_phase1_omniplan_subset_rollout_matches_step_by_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bit-parity test: OmniPlan subset rollout + single-shot forward_seq relabel matches step-by-step AIOM2Controller (<1e-4)."""
    from aio.m2_net import AIOM2Controller, AIOM2Net
    from aio.m4.m5_controller import compute_public_write_auth_and_clip
    import aio.m6.trainer as m6_tr

    torch.manual_seed(6301)
    tiny_teacher = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()

    def _run_and_verify(
        tag: str,
        *,
        prior_mode: str,
        use_work_order: bool,
        p_student: float,
        batch_size: int = 4,
        pre: int = 8,
        t_ctrl: int = 16,
        teacher_net: Any = tiny_teacher,
    ) -> None:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / tag), seed=6307, device="cpu", bf16=False,
            stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt="<in-memory>",
            aux_coef=0.0, phase1_iters=1, phase2_iters=0, phase1_batch_size=batch_size,
            episode_steps=t_ctrl, max_prehistory=pre, updates_per_iter=1, update_micro_batch=batch_size,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        tkt = _fast_linear_ticket(
            13 if prior_mode == "full" else (17 if prior_mode == "none" else 23),
            prior_mode=prior_mode, use_work_order=use_work_order, prehistory_steps=pre, batch_size=batch_size,
        )
        tr = M6Trainer(cfg, ticket_sampler=lambda _idx, _tc: tkt, phase1_teacher_policy=teacher_net)
        with torch.no_grad():
            tr.policy.mu_head[3].weight.normal_(0.0, 0.25)
            tr.policy.mu_head[3].bias.uniform_(-0.2, 0.2)

        # Compute exact expected student/teacher split
        gen_exp = torch.Generator(device="cpu").manual_seed(((6307 * 1000003) ^ (1 * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
        is_stu_exp = torch.zeros(batch_size, dtype=torch.bool) if p_student <= 0.0 else (torch.rand(batch_size, generator=gen_exp) < p_student)
        n_stu = int(is_stu_exp.sum().item())
        n_orc = batch_size - n_stu

        # Shadow a reference full-batch step-by-step AIOM2Controller on the exact same rollout obs & exec actions
        ref_ctl = AIOM2Controller(teacher_net, device=torch.device("cpu"), amp=False, sync_every=0, strict_finite=False)
        ref_ctl.reset()
        ref_ctl._units = "normalized"
        ref_ora_l: list[torch.Tensor] = []
        ref_auth_l: list[torch.Tensor] = []
        cur_obs_raw: list[Any] = [None]
        cur_obs_masked: list[Any] = [None]
        tick_idx = [0]

        orig_obs = m6_tr.hflash_observe
        orig_mask = m6_tr._mask_obs_by_prior
        orig_step = m6_tr.hflash_step
        orig_pol_step = tr.policy.step
        orig_t_act = AIOM2Controller.act
        orig_t_seq = teacher_net.forward_seq

        pol_batch_sizes: list[int] = []
        teacher_act_batch_sizes: list[int] = []
        teacher_seq_calls: list[int] = []

        def _spy_obs(b: Any, st: Any, k: int, **kw: Any) -> Any:
            o = orig_obs(b, st, k, **kw)
            if int(b.n) == batch_size:
                cur_obs_raw[0] = o
            return o

        def _spy_mask(obs: Any, prior_b: Any, pm: str) -> Any:
            om = orig_mask(obs, prior_b, pm)
            cur_obs_masked[0] = om
            return om

        def _spy_hstep(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
            if int(b.n) == batch_size and tick_idx[0] < pre + t_ctrl:
                t_now = tick_idx[0]
                a_ref_raw = orig_t_act(ref_ctl, cur_obs_masked[0]).to(torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                if t_now >= pre:
                    auth_r, pub_r = compute_public_write_auth_and_clip(
                        cur_obs_raw[0], a_ref_raw, device=torch.device("cpu"), unbatched=False, use_fp64=True
                    )
                    gs_m = cur_obs_masked[0]["gain_sign"]
                    ss_r = torch.where(gs_m < -0.5, -torch.ones_like(gs_m), torch.ones_like(gs_m)).float()
                    mm_r = cur_obs_masked[0]["mv_mask"].float()
                    ref_auth_l.append(auth_r)
                    ref_ora_l.append((pub_r * ss_r * mm_r).clamp(-1.0, 1.0))
                ref_ctl._prev_act = a.detach().to(torch.float32).clone()
                tick_idx[0] += 1
            return orig_step(b, st, a, k, **kw)

        def _spy_pol_step(*args: Any, **kwargs: Any) -> Any:
            pol_batch_sizes.append(int(args[0].shape[0]))
            return orig_pol_step(*args, **kwargs)

        def _spy_t_act(self_ctl: AIOM2Controller, obs: Any) -> torch.Tensor:
            if self_ctl is not ref_ctl:
                teacher_act_batch_sizes.append(int(obs["cv_value"].shape[0]))
            return orig_t_act(self_ctl, obs)

        def _spy_t_seq(*args: Any, **kwargs: Any) -> Any:
            teacher_seq_calls.append(int(args[0].shape[0]))
            return orig_t_seq(*args, **kwargs)

        monkeypatch.setattr(m6_tr, "hflash_observe", _spy_obs)
        monkeypatch.setattr(m6_tr, "_mask_obs_by_prior", _spy_mask)
        monkeypatch.setattr(m6_tr, "hflash_step", _spy_hstep)
        monkeypatch.setattr(tr.policy, "step", _spy_pol_step)
        monkeypatch.setattr(AIOM2Controller, "act", _spy_t_act)
        monkeypatch.setattr(teacher_net, "forward_seq", _spy_t_seq)
        try:
            traj, met = tr.phase1_collect(1, p_student=p_student)
        finally:
            monkeypatch.setattr(m6_tr, "hflash_observe", orig_obs)
            monkeypatch.setattr(m6_tr, "_mask_obs_by_prior", orig_mask)
            monkeypatch.setattr(m6_tr, "hflash_step", orig_step)
            monkeypatch.setattr(tr.policy, "step", orig_pol_step)
            monkeypatch.setattr(AIOM2Controller, "act", orig_t_act)
            monkeypatch.setattr(teacher_net, "forward_seq", orig_t_seq)

        assert tick_idx[0] == pre + t_ctrl
        ref_ora = torch.stack(ref_ora_l, dim=1)
        ref_auth = torch.stack(ref_auth_l, dim=1)
        # Verify subsetting invariants
        if n_stu == 0:
            assert pol_batch_sizes == []
            assert teacher_seq_calls == []
            assert teacher_act_batch_sizes == [batch_size] * (pre + t_ctrl)
        else:
            assert pol_batch_sizes == [n_stu] * (pre + t_ctrl)
            assert sum(teacher_seq_calls) == n_stu
            if n_orc == 0:
                assert teacher_act_batch_sizes == []
                assert math.isnan(met["tbh"])
            else:
                assert teacher_act_batch_sizes == [n_orc] * (pre + t_ctrl)

        # Verify exact FP32 bit parity (< 1e-4) on BOTH teacher and student units!
        max_diff = float((traj["oracle_a_can"] - ref_ora).abs().max().item())
        assert max_diff < 1e-4, f"[{tag}] max |fast - ref| = {max_diff:.3e} >= 1e-4"
        if n_stu == 0:
            assert max_diff == 0.0, f"[{tag}] p_student=0.0 must have exact 0.0 drift"
        # Recompute expected action_mask from ref_auth + alive + mv_mask + hold_ok (same hold_ok on orc_idx)
        # Note: hold_ok only affects orc_idx (and is bit-identical on orc_idx), while stu_idx has hold_ok=True
        stu_mask_ref = ref_auth[is_stu_exp] & (traj["mv_mask"][is_stu_exp, pre:] > 0.5) & traj["alive_ctrl"][is_stu_exp, :, None]
        assert torch.equal(traj["action_mask"][is_stu_exp], stu_mask_ref), f"[{tag}] student action_mask mismatch"
        if n_orc > 0:
            orc_u = ~is_stu_exp
            # On orc_idx, hold_ok may mask whole units False; wherever unit passed hold_ok, mask matches ref_auth exactly
            unit_kept = traj["action_mask"][orc_u].any(dim=(1, 2))
            orc_mask_ref = (ref_auth[orc_u] & (traj["mv_mask"][orc_u, pre:] > 0.5) & traj["alive_ctrl"][orc_u, :, None]) & unit_kept[:, None, None]
            assert torch.equal(traj["action_mask"][orc_u], orc_mask_ref), f"[{tag}] teacher action_mask mismatch"

    # 1. Mixed DAgger (p_student=0.5) on normal 12x5 (full prior), blind+wired (none prior), mixed+wired, T>window, and pre=0
    _run_and_verify("full_p05", prior_mode="full", use_work_order=False, p_student=0.5)
    _run_and_verify("blind_wired_p05", prior_mode="none", use_work_order=True, p_student=0.5)
    _run_and_verify("mixed_wired_p05", prior_mode="mixed", use_work_order=True, p_student=0.5)
    _run_and_verify("pre0_p05", prior_mode="full", use_work_order=True, p_student=0.5, pre=0, t_ctrl=12)
    short_win_teacher = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=16).eval()
    _run_and_verify("gt_window_p05", prior_mode="none", use_work_order=True, p_student=0.5, pre=8, t_ctrl=16, teacher_net=short_win_teacher)
    # 2. All-student (p_student=1.0, orc_idx empty) on both normal and blind+wired
    _run_and_verify("full_p10", prior_mode="full", use_work_order=False, p_student=1.0)
    _run_and_verify("blind_wired_p10", prior_mode="none", use_work_order=True, p_student=1.0)
    # 3. All-teacher (p_student=0.0, stu_idx empty) -> zero drift, zero policy.step / forward_seq calls
    _run_and_verify("full_p00", prior_mode="full", use_work_order=False, p_student=0.0)
    _run_and_verify("blind_wired_p00", prior_mode="none", use_work_order=True, p_student=0.0)

    # 4. Also verify Oracle teacher student-rollout subsetting (runs policy.step ONLY on stu_idx with bit-identical outputs)
    cfg_orc = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "orc_sub"), seed=6311, device="cpu", bf16=False,
        stage="phase1", phase1_teacher="oracle", aux_coef=0.0, phase1_iters=1, phase2_iters=0,
        phase1_batch_size=4, episode_steps=12, max_prehistory=4, updates_per_iter=1,
        update_micro_batch=4, oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tkt_o = _fast_linear_ticket(31, prior_mode="full", use_work_order=False, prehistory_steps=4, batch_size=4)
    tr_o = M6Trainer(cfg_orc, ticket_sampler=lambda _idx, _tc: tkt_o)
    gen_o = torch.Generator(device="cpu").manual_seed(((6311 * 1000003) ^ (1 * 7919) ^ 0x6D61696E) & 0x7FFFFFFF)
    n_stu_o = int((torch.rand(4, generator=gen_o) < 0.5).sum().item())
    assert 0 < n_stu_o < 4
    seen_bs_o: list[int] = []
    orig_os = tr_o.policy.step
    monkeypatch.setattr(tr_o.policy, "step", lambda *a, **kw: (seen_bs_o.append(int(a[0].shape[0])), orig_os(*a, **kw))[1])
    traj_o, _ = tr_o.phase1_collect(1, p_student=0.5)
    seen_bs_o0: list[int] = []
    monkeypatch.setattr(tr_o.policy, "step", lambda *a, **kw: (seen_bs_o0.append(int(a[0].shape[0])), orig_os(*a, **kw))[1])
    tr_o.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(tr_o.policy, "step", orig_os)
    assert seen_bs_o == [n_stu_o] * 16
    assert seen_bs_o0 == []
    assert bool(traj_o["action_mask"].any().item())


# ==============================================================================
# 15. `_mix_hash` Full-UTF8 Regression & Legacy-8B Replay Verification (#591 #83)
# ==============================================================================
def test_mix_hash_full_utf8_no_prefix_collision_and_legacy_replay(tmp_path: Path) -> None:
    from aio.m4.m5_trainer import _deck_pick, _mix_hash, _mix_hash_legacy_8b
    from aio.m6.curriculum_defs import _SEARCH_LINEAR_FAMILY_DECK, sample_search_ticket

    # 1. Zero 8-byte-prefix collisions on `_mix_hash` for all long shared-prefix tag groups
    tag_groups = (
        (
            "m5_search_domain_v1", "m5_search_prior_v1", "m5_search_lin_shape_v1", "m5_search_lin_shape_siso_v1",
            "m5_search_cold_v1", "m5_search_prelen_v1", "m5_search_premode_v1",
            "m5_search_quiet_v1", "m5_search_wired_v1",
            "m5_search_lin_fam_12x5_v2", "m5_search_lin_fam_24x10_v2", "m5_search_lin_fam_48x20_v2",
            "m5_search_lin_fam_1x1_v2", "m5_search_lin_fam_1x1_dv_v2", "m5_search_lin_fam_2x1_v2", "m5_search_lin_fam_2x2_v2",
            "m5_search_lin_fam_v1", "m5_search_mech_v1", "m5_search_mother_v1", "m5_search_comp_v1",
        ),
        ("m5_lin_builtin_sp_mode_v1", "m5_lin_builtin_sp_port_v1"),
        ("disagree_seg_budget", "disagree_qgap_screen"),
    )
    for tags in tag_groups:
        assert len({_mix_hash_legacy_8b(6001, 0, t) for t in tags}) == 1
        for idx in range(64):
            assert len({_mix_hash(6001, idx, t) for t in tags}) == len(tags)

    # Distinct 12x5 / 24x10 / 48x20 linear family decks under `_mix_hash` (identical under legacy_8b)
    decks_full = {
        sh: [_deck_pick(_SEARCH_LINEAR_FAMILY_DECK, i, 6001, f"m5_search_lin_fam_{sh}_v2") for i in range(len(_SEARCH_LINEAR_FAMILY_DECK))]
        for sh in ("12x5", "24x10", "48x20")
    }
    assert decks_full["12x5"] != decks_full["24x10"] and decks_full["12x5"] != decks_full["48x20"] and decks_full["24x10"] != decks_full["48x20"]

    # 2. Exact legacy reproduction (`ticket_hash_mode="legacy_8b"`) vs full cross-coverage (default `"full"`) on seed=6001
    assert M6TrainConfig().ticket_hash_mode == "full" and SearchDistillConfig().ticket_hash_mode == "full"
    with pytest.raises(ValueError, match="ticket_hash_mode"):
        M6TrainConfig(ticket_hash_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ticket_hash_mode"):
        SearchDistillConfig(ticket_hash_mode="bogus")  # type: ignore[arg-type]

    def _counts(mode: str, n: int, *, include_siso: bool = True) -> tuple[int, int, int, int, int]:
        tr = M6Trainer(
            M6TrainConfig(
                size="small", out_dir=str(tmp_path / f"h_{mode}_{n}_{int(include_siso)}"), seed=6001, device="cpu", bf16=False,
                eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
                include_siso=include_siso,
                ticket_hash_mode=mode,  # type: ignore[arg-type]
            )
        )
        tkts = [tr._sample_phase1_ticket(i) for i in range(n)]
        return (
            sum(1 for t in tkts if t.prehistory_steps == 0),
            sum(1 for t in tkts if t.prehistory_steps == 0 and not t.use_work_order),
            sum(1 for t in tkts if t.quiet),
            sum(1 for t in tkts if t.quiet and t.prehistory_steps > 0),
            sum(1 for t in tkts if t.prior_mode == "none" and t.prehistory_steps == 0 and not t.use_work_order),
        )

    assert _counts("legacy_8b", 120, include_siso=False) == (34, 0, 17, 0, 0)
    assert _counts("legacy_8b", 300, include_siso=False) == (94, 0, 50, 0, 0)
    c120 = _counts("full", 120)
    c300 = _counts("full", 300)
    assert all(v > 0 for v in c120), f"Expected all 120-step full cross-counts > 0, got {c120}"
    assert all(v > 0 for v in c300), f"Expected all 300-step full cross-counts > 0, got {c300}"

    # 3. Older checkpoints / configs missing `ticket_hash_mode` cleanly default to `"full"` without crashing
    legacy_scfg = SearchDistillConfig(seed=6001, prioritize_long_cross=True)
    delattr(legacy_scfg, "ticket_hash_mode")
    assert sample_search_ticket(0, legacy_scfg) == sample_search_ticket(0, SearchDistillConfig(seed=6001, prioritize_long_cross=True))

    tr_res = M6Trainer(
        M6TrainConfig(
            size="small", out_dir=str(tmp_path / "legacy_ckpt"), seed=6001, device="cpu", bf16=False,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
    )
    tr_res.save_checkpoint(1)
    ck = torch.load(tr_res.last_ckpt_path, map_location="cpu", weights_only=False)
    ck["train_cfg"].pop("ticket_hash_mode", None)
    torch.save(ck, tr_res.last_ckpt_path)
    tr_res.load_checkpoint(tr_res.last_ckpt_path)
    assert tr_res.completed_step == 1 and tr_res._sample_phase1_ticket(0) == tr_res._sample_phase1_ticket(0)


# ==============================================================================
# 16. Per-Port Normalized PPO Log-Prob & Optional Late-Fork Shift (#591 #89)
# ==============================================================================
def test_phase2_per_port_logprob_scale_invariance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-port normalized PPO log-prob gives exact step-0 ratio=1 and M=5 vs M=20 plant-size invariance."""
    from types import SimpleNamespace
    import aio.m6.trainer as m6_tr

    orig_lp = m6_tr._squashed_gaussian_log_prob

    # 1. Exact step-0 `lp_old == lp_n` (ratio == 1.0) on real wired Hflash Phase 2 collect + update
    B_u, G, k0, H = 2, 2, 8, 12
    tkt = _fast_linear_ticket(89_001, prior_mode="mixed", use_work_order=True, prehistory_steps=k0, batch_size=B_u)
    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "p2_perport"), seed=6189, device="cpu", bf16=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=G, phase2_batch_units=B_u,
        phase2_horizon=H, phase2_ppo_epochs=1, phase2_prefix_choices=(k0,),
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr = M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt)
    ro, _ = tr.phase2_collect(0)

    lp_raw_chunks: list[torch.Tensor] = []

    def _spy_lp(u_r: torch.Tensor, mu: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        out = orig_lp(u_r, mu, sig)
        lp_raw_chunks.append(out.detach().clone())
        return out

    monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", _spy_lp)
    try:
        us0 = tr.phase2_update(ro, lr_now=0.0)
    finally:
        monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", orig_lp)

    am_f = ro["act_mask"].float()
    lp_n = (torch.cat(lp_raw_chunks, dim=0) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
    assert float((lp_n - ro["lp_old"]).abs().max().item()) < 1e-5
    assert float((torch.exp(lp_n - ro["lp_old"]) - 1.0).abs().max().item()) < 1e-5
    assert us0["kl_ema"] == pytest.approx(0.0, abs=1e-6)

    # 2. Exact M=5 vs M=20 duplicated-port invariance of `lp_n - lp_o`, `loss_ppo`, `kl_ema`, and PPO:KL grad ratio
    class _PortPolicy(torch.nn.Module):
        def __init__(self, init_mu: torch.Tensor) -> None:
            super().__init__()
            self.mu = torch.nn.Parameter(init_mu.clone())

        def forward_seq(self, cv: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            x = self.mu[None, None, :].expand(cv.shape[0], cv.shape[1], self.mu.shape[0])
            return {"mu_phys": x, "log_std_phys": torch.full_like(x, m6_tr.LOG_STD_INIT_BIAS)}

    gen = torch.Generator(device="cpu").manual_seed(8905)
    bg, T, M_base = 8, 6, 5
    mu_old_5 = torch.tensor([0.30, -0.25, 0.15, -0.40, 0.20], dtype=torch.float32)
    mu_cur_5 = mu_old_5 + torch.tensor([0.04, -0.03, 0.02, 0.05, -0.04], dtype=torch.float32)
    mu_anc_5 = mu_old_5 - torch.tensor([0.02, 0.03, -0.01, 0.02, 0.03], dtype=torch.float32)
    sig_5 = m6_tr._phase2_std(torch.full((M_base,), m6_tr.LOG_STD_INIT_BIAS), 0.04, 0.15)
    u_5 = (mu_old_5[None, None, :] + sig_5[None, None, :] * torch.randn((bg, T, M_base), generator=gen)).clamp(-6.0, 6.0)
    # Include both partial write-window ticks and a zero-active-port tick!
    am_5 = torch.ones((bg, T, M_base), dtype=torch.bool)
    am_5[:, 1, 2:] = False
    am_5[:, 3, :] = False
    alive_5 = torch.ones((bg, T), dtype=torch.bool)
    adv_5 = torch.randn((bg, T), generator=gen)

    def _eval_rep(k_rep: int) -> dict[str, Any]:
        M = M_base * k_rep
        mu_old = mu_old_5.repeat(k_rep)
        mu_cur = mu_cur_5.repeat(k_rep)
        mu_anc = mu_anc_5.repeat(k_rep)
        sig_old = sig_5.repeat(k_rep)
        u_r = u_5.repeat(1, 1, k_rep)
        am = am_5.repeat(1, 1, k_rep)
        am_fl = am.float()
        lp_o = (orig_lp(u_r, mu_old[None, None, :], sig_old[None, None, :]) * am_fl).sum(dim=-1) / am_fl.sum(dim=-1).clamp_min(1.0)
        assert torch.all(lp_o[:, 3] == 0.0), "Zero-active-port tick must yield lp_old == 0.0"

        def _run_grad(kl_coef: float, adv_scale: float) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
            pol = _PortPolicy(mu_cur)
            anc = _PortPolicy(mu_anc)
            ema = _PortPolicy(mu_cur)
            cfg_r = M6TrainConfig(
                phase2_kl_coef=kl_coef, phase2_ent_coef=0.0, phase2_ppo_epochs=1,
                phase2_std_min=0.04, phase2_std_max=0.15, update_micro_batch=bg, update_mem_budget_units=0,
            )
            runner = SimpleNamespace(
                cfg=cfg_r, device=torch.device("cpu"), ac_type="cpu", use_bf16=False, m6_cfg=None,
                anchor_policy=anc, ema_policy=ema, policy=pol,
                optimizer=torch.optim.SGD(pol.parameters(), lr=0.0), aux_heads=None, _forward_seq_fn=pol.forward_seq,
            )
            roll: dict[str, Any] = {k: torch.zeros((bg, T, M)) for k in m6_tr._SEQ_KEYS}
            roll.update(B_u=bg // 2, G=2, k0=0, prefix=None, u_raw=u_r, lp_old=lp_o, act_mask=am, alive_pre=alive_5, adv=adv_5 * adv_scale)
            lp_cap: list[torch.Tensor] = []
            g_cap: list[torch.Tensor] = []
            h = pol.mu.register_hook(lambda grad: g_cap.append(grad.detach().clone()))
            monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", lambda a, b, c: (lp_cap.append(orig_lp(a, b, c).detach()), orig_lp(a, b, c))[1])
            try:
                res = M6Trainer.phase2_update(runner, roll, lr_now=0.0)  # type: ignore[arg-type]
            finally:
                monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", orig_lp)
                h.remove()
            lp_new = (torch.cat(lp_cap, dim=0) * am_fl).sum(dim=-1) / am_fl.sum(dim=-1).clamp_min(1.0)
            return res, lp_new - lp_o, torch.stack(g_cap).sum(dim=0)

        res_both, dlp, _ = _run_grad(kl_coef=0.02, adv_scale=1.0)
        _, _, g_ppo = _run_grad(kl_coef=0.0, adv_scale=1.0)
        _, _, g_kl = _run_grad(kl_coef=1.0, adv_scale=0.0)
        return {"res": res_both, "dlp": dlp, "g_ppo": g_ppo[:M_base], "g_kl": g_kl[:M_base], "ratio_pk": g_ppo[:M_base] / g_kl[:M_base]}

    r5, r20 = _eval_rep(1), _eval_rep(4)
    assert float(r5["dlp"].abs().max().item()) > 1e-2, "Expected non-trivial policy shift lp_n - lp_o"
    assert torch.allclose(r5["dlp"], r20["dlp"], atol=1e-6, rtol=1e-5)
    assert r5["res"]["loss_ppo"] == pytest.approx(r20["res"]["loss_ppo"], abs=1e-6, rel=1e-5)
    assert r5["res"]["kl_ema"] == pytest.approx(r20["res"]["kl_ema"], abs=1e-6, rel=1e-5)
    assert torch.allclose(r5["ratio_pk"], r20["ratio_pk"], atol=1e-5, rtol=1e-5)


def test_phase2_late_fork_shift_preserves_total_steps_and_external_prehistory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Late-fork shift preserves total length & external PRBS cutoff, warms anchor exact, and shifts ~50% of tail=384 (#591 #89)."""
    import aio.m6.trainer as m6_tr

    # 1. CLI defaults, parsing, validation, and `resolve_phase2_fork_shift` gating
    ap = build_arg_parser()
    assert M6TrainConfig().phase2_late_fork_prob == 0.0
    assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"])).phase2_late_fork_prob == 0.0
    cfg_cli = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--phase2-late-fork-prob", "0.5"]))
    assert cfg_cli.phase2_late_fork_prob == pytest.approx(0.5)
    assert cfg_cli.to_dict()["phase2_late_fork_prob"] == pytest.approx(0.5)
    for bad_p in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="phase2_late_fork_prob"):
            M6TrainConfig(phase2_late_fork_prob=bad_p)

    cfg_p1 = M6TrainConfig(seed=6001, phase2_horizon=192, phase2_late_fork_prob=1.0)
    assert resolve_phase2_fork_shift(0, 0, cfg_p1) == 0
    assert resolve_phase2_fork_shift(0, 192, cfg_p1) == 0
    assert resolve_phase2_fork_shift(0, 383, cfg_p1) == 0
    assert resolve_phase2_fork_shift(0, 384, cfg_p1) == 192
    assert resolve_phase2_fork_shift(0, 384, M6TrainConfig(seed=6001, phase2_horizon=192, phase2_late_fork_prob=0.0)) == 0

    # 2. Nominal seed=6001 240-step schedule: ~50% of tail_H=384 shift by +192, 0% of tail_H=192 shift
    cfg_nom = M6TrainConfig(seed=6001, phase2_horizon=192, phase2_tail_choices=(192, 384), phase2_late_fork_prob=0.5)
    n192 = n192_sh = n384 = n384_sh = 0
    for idx in range(240):
        th = resolve_phase2_tail_horizon(idx, cfg_nom)
        sh = resolve_phase2_fork_shift(idx, th, cfg_nom)
        if th == 192:
            n192 += 1
            n192_sh += int(sh > 0)
        else:
            assert th == 384
            n384 += 1
            assert sh in (0, 192)
            n384_sh += int(sh == 192)
    assert n192 > 0 and n192_sh == 0
    assert n384 > 0 and 0.35 <= (float(n384_sh) / float(n384)) <= 0.65

    # 3. Real Hflash collect + update + train with `phase2_late_fork_prob=1.0`, `tail_H=2*H`, blind PRBS prehistory
    B_u, G, k0, H = 4, 2, 12, 16
    tail_H = 2 * H
    tkt = _fast_linear_ticket(89_100, prior_mode="none", use_work_order=True, prehistory_steps=k0, batch_size=B_u)

    def _mk_tr(tag: str, lfork_p: float, *, k0_use: int = k0, ppo_epochs: int = 1) -> M6Trainer:
        tkt_use = _fast_linear_ticket(89_100, prior_mode="none", use_work_order=True, prehistory_steps=k0_use, batch_size=B_u)
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / tag), seed=6190, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=G, phase2_batch_units=B_u,
            phase2_horizon=H, phase2_tail_horizon=tail_H, phase2_late_fork_prob=lfork_p,
            phase2_ppo_epochs=ppo_epochs, phase2_prefix_choices=(k0_use,), update_micro_batch=2,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt_use)

    tr_base = _mk_tr("lfork_off", 0.0)
    sd0 = {k: v.detach().clone() for k, v in tr_base.policy.state_dict().items()}
    tr_sh = _mk_tr("lfork_on", 1.0)
    tr_sh.policy.load_state_dict(sd0, strict=True)
    tr_sh.ema_policy.load_state_dict(sd0, strict=True)
    tr_sh.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]

    # Spy on batch_builder steps, external PRBS ticks, and hflash_step ticks
    orig_bb = tr_sh.batch_builder
    orig_inc = m6_tr._incumbent_prehistory_action
    orig_hstep = m6_tr.hflash_step
    bb_steps: list[int] = []
    inc_ks: list[int] = []
    step_ks_u: list[int] = []
    step_ks_g: list[int] = []

    def _spy_bb(ticket: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        bb_steps.append(int(steps))
        return orig_bb(ticket, steps=steps, device=device)

    def _spy_inc(*args: Any, **kwargs: Any) -> Any:
        inc_ks.append(int(kwargs["k"]))
        return orig_inc(*args, **kwargs)

    def _spy_hstep(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        if int(b.n) == B_u:
            step_ks_u.append(int(k))
        elif int(b.n) == B_u * G:
            step_ks_g.append(int(k))
        return orig_hstep(b, st, a, k, **kw)

    tr_sh.batch_builder = _spy_bb
    monkeypatch.setattr(m6_tr, "_incumbent_prehistory_action", _spy_inc)
    monkeypatch.setattr(m6_tr, "hflash_step", _spy_hstep)
    try:
        ro_sh, cs_sh = tr_sh.phase2_collect(0)
    finally:
        tr_sh.batch_builder = orig_bb
        monkeypatch.setattr(m6_tr, "_incumbent_prehistory_action", orig_inc)
        monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)

    # Verify total sim length unchanged, external PRBS stopped strictly at k0, prefix len == k0 + H, tail_eff == H
    assert bb_steps == [k0 + H + tail_H]
    assert step_ks_u == list(range(0, k0 + H))
    assert step_ks_g == list(range(k0 + H, k0 + H + tail_H))
    assert inc_ks == list(range(0, k0)), f"External PRBS must stop strictly at k0={k0}, saw {inc_ks}"
    assert cs_sh["fork_shift"] == H
    assert cs_sh["tail_horizon"] == H
    assert cs_sh["sim_ticks"] == B_u * G * (H + H) + B_u * H
    assert cs_sh["tail_cost"] is not None and math.isfinite(cs_sh["tail_cost"])
    assert ro_sh["k0"] == k0 + H and ro_sh["k0"] > H
    assert ro_sh["prefix"] is not None and int(ro_sh["prefix"]["cv_feat"].shape[1]) == k0 + H
    assert int(ro_sh["cv_feat"].shape[1]) == H

    # Verify unshifted collect has fork_shift=0, tail_horizon=tail_H, and identical prefix on 0..k0-1!
    ro_b, cs_b = tr_base.phase2_collect(0)
    assert cs_b["fork_shift"] == 0 and cs_b["tail_horizon"] == tail_H
    assert ro_b["k0"] == k0 and ro_b["prefix"] is not None and int(ro_b["prefix"]["cv_feat"].shape[1]) == k0
    assert torch.allclose(ro_sh["prefix"]["cv_feat"][:, :k0], ro_b["prefix"]["cv_feat"], atol=1e-6)

    # Verify phase2_update on k_fork = k0 + H > H: exact anchor warm-start (kl == 0 before step 1) & finite grads!
    us_zero = tr_sh.phase2_update(ro_sh, lr_now=0.0)
    assert us_zero["kl_ema"] == pytest.approx(0.0, abs=1e-6)
    assert math.isfinite(us_zero["loss_total"]) and math.isfinite(us_zero["grad_norm"]) and us_zero["grad_norm"] > 0.0

    # Verify k0=0 + fork_shift=H edge case stores non-None prefix of length H and warms anchor cleanly (kl == 0)!
    tr_k0z = _mk_tr("lfork_k0z", 1.0, k0_use=0)
    tr_k0z.policy.load_state_dict(sd0, strict=True)
    tr_k0z.ema_policy.load_state_dict(sd0, strict=True)
    tr_k0z.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_k0z, cs_k0z = tr_k0z.phase2_collect(0)
    assert ro_k0z["k0"] == H and ro_k0z["prefix"] is not None and int(ro_k0z["prefix"]["cv_feat"].shape[1]) == H
    assert cs_k0z["fork_shift"] == H and cs_k0z["tail_horizon"] == H
    us_k0z = tr_k0z.phase2_update(ro_k0z, lr_now=0.0)
    assert us_k0z["kl_ema"] == pytest.approx(0.0, abs=1e-6) and us_k0z["grad_norm"] > 0.0

    # Verify full `train()` logs `fork_shift` in metrics.jsonl and `lfork=` in console ONLY when fork_shift > 0
    tr_sh.policy.load_state_dict(sd0, strict=True)
    tr_sh.ema_policy.load_state_dict(sd0, strict=True)
    tr_sh.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    capsys.readouterr()
    tr_sh.train()
    out_sh = capsys.readouterr().out
    assert f" lfork={H}" in out_sh
    row_sh = json.loads((tmp_path / "lfork_on" / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert row_sh["fork_shift"] == H and row_sh["tail_horizon"] == H

    capsys.readouterr()
    tr_base.train()
    out_base = capsys.readouterr().out
    assert "lfork=" not in out_base
    row_base = json.loads((tmp_path / "lfork_off" / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert row_base["fork_shift"] == 0 and row_base["tail_horizon"] == tail_H


# ==============================================================================
# 17. Phase 2 Anchored Short-Window Exploration (`--phase2-anchor-fork`, `--phase2-explore-window`, #591 #91)
# ==============================================================================
def test_phase2_anchor_returns_and_advantages_math() -> None:
    """Anchor advantages strictly enforce `sign(A[g>=1]) == sign(R[g] - R[0])`, `A[0] == 0`, and scale invariance."""
    # G=4, B_u=3, H=3
    # Unit 0: ALL 3 explorers lose to noiseless anchor g=0 (RLOO would wrongly reward least-bad g=1 > 0!).
    # Unit 1: Mixed — g=1 beats g=0, g=2 ties g=0, g=3 loses to g=0 (plus dead tick at t=2 for g=1).
    # Unit 2: All 4 forks identical (zero spread -> adv == 0 everywhere).
    costs = torch.tensor([
        [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [5.0, 5.0, 5.0],
        [4.0, 4.0, 4.0], [1.0, 1.0, 1.0], [4.0, 4.0, 4.0], [7.0, 7.0, 7.0],
        [2.5, 2.5, 2.5], [2.5, 2.5, 2.5], [2.5, 2.5, 2.5], [2.5, 2.5, 2.5],
    ], dtype=torch.float32)
    alive = torch.ones_like(costs, dtype=torch.bool)
    alive[5, 2] = False  # unit 1, g=1, t=2 dead

    R_anc, adv_anc = _compute_anchor_returns_and_advantages(costs, alive, G=4, gamma=0.99)
    R_rloo, adv_rloo = _compute_rloo_returns_and_advantages(costs, alive, G=4, gamma=0.99)
    assert torch.equal(R_anc, R_rloo)

    Rg = R_anc.reshape(3, 4, 3)
    Ag = adv_anc.reshape(3, 4, 3)
    # Anchor fork g=0 MUST always have identically 0.0 advantage
    assert torch.all(Ag[:, 0, :] == 0.0)
    # Unit 0: ALL explorers lose to g=0 -> ALL adv < 0 (contrast: RLOO gives least-bad g=1 positive advantage!)
    assert torch.all(Ag[0, 1:, :] < 0.0)
    assert float(adv_rloo.reshape(3, 4, 3)[0, 1, 0].item()) > 0.0
    # Unit 1: strict sign match `sign(adv[g]) == sign(R[g] - R[0])` on alive ticks; dead tick masked to 0
    assert torch.all(Ag[1, 1, :2] > 0.0) and float(Ag[1, 1, 2].item()) == 0.0
    assert torch.all(Ag[1, 2, :] == 0.0)  # ties anchor -> exact 0
    assert torch.all(Ag[1, 3, :] < 0.0)
    diff1 = Rg[1, 1:, :2] - Rg[1, :1, :2]
    assert torch.equal(torch.sign(Ag[1, 1:, :2]), torch.sign(diff1))
    # Unit 2: zero spread -> all 0.0
    assert torch.all(Ag[2] == 0.0)
    assert float(adv_anc.abs().max().item()) <= 5.0 + 1e-6

    # Scale invariance: multiplying costs by 100x preserves adv to <2e-4 and exact signs
    _, adv_100 = _compute_anchor_returns_and_advantages(costs * 100.0, alive, G=4, gamma=0.99)
    assert torch.equal(torch.sign(adv_100), torch.sign(adv_anc))
    assert torch.allclose(adv_100, adv_anc, atol=2e-4, rtol=1e-4)


def test_phase2_anchor_fork_and_explore_window_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI/validation, default parity, noiseless anchor g=0, localized window, PPO masking, and logging (#591 #91)."""
    import aio.m6.trainer as m6_tr

    # 1. CLI defaults, round-trip parsing, and validation errors
    ap = build_arg_parser()
    cfg_def = M6TrainConfig()
    cfg_fl = build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"]))
    assert cfg_def.phase2_anchor_fork is False and cfg_def.phase2_explore_window == 0
    assert cfg_fl.phase2_anchor_fork is False and cfg_fl.phase2_explore_window == 0

    cfg_on = build_m6_train_config_from_args(
        ap.parse_args(["--m6-flagship", "--phase2-anchor-fork", "--phase2-explore-window", "16"])
    )
    assert cfg_on.phase2_anchor_fork is True and cfg_on.phase2_explore_window == 16
    assert cfg_on.to_dict()["phase2_anchor_fork"] is True and cfg_on.to_dict()["phase2_explore_window"] == 16
    cfg_off = build_m6_train_config_from_args(ap.parse_args(["--no-phase2-anchor-fork", "--phase2-explore-window", "0"]))
    assert cfg_off.phase2_anchor_fork is False and cfg_off.phase2_explore_window == 0

    with pytest.raises(ValueError, match="phase2_explore_window"):
        M6TrainConfig(phase2_explore_window=-1)
    with pytest.raises(ValueError, match="phase2_groups"):
        M6TrainConfig(stage="phase2", phase2_iters=1, phase2_groups=1, phase2_anchor_fork=True)
    with pytest.raises(ValueError, match="phase2_amp_burst"):
        M6TrainConfig(phase2_anchor_fork=True, phase2_amp_burst_steps=8, phase2_amp_burst_corr=0.5)
    with pytest.raises(ValueError, match="phase2_amp_burst"):
        M6TrainConfig(phase2_explore_window=16, phase2_amp_burst_steps=8, phase2_amp_burst_corr=0.5)
    # Inactive amp_burst (`corr == 0.0`) is allowed alongside anchor/window
    assert M6TrainConfig(phase2_anchor_fork=True, phase2_explore_window=16, phase2_amp_burst_steps=8, phase2_amp_burst_corr=0.0).phase2_anchor_fork is True

    B_u, G, k0, H, tail_H, W = 4, 3, 4, 16, 8, 4
    tkt = _fast_linear_ticket(91_001, prior_mode="mixed", use_work_order=True, prehistory_steps=k0, batch_size=B_u)

    def _mk_tr(
        tag: str,
        *,
        anchor_fork: bool = False,
        explore_window: int = 0,
        tail_h: int = tail_H,
        kl_coef: float = 0.02,
        ent_coef: float = 1e-3,
        mb: int = B_u * G,
    ) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / tag), seed=6191, device="cpu", bf16=False,
            stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=G, phase2_batch_units=B_u,
            phase2_horizon=H, phase2_tail_horizon=tail_h,
            phase2_anchor_fork=anchor_fork, phase2_explore_window=explore_window,
            phase2_kl_coef=kl_coef, phase2_ent_coef=ent_coef,
            phase2_ppo_epochs=1, phase2_prefix_choices=(k0,), update_micro_batch=mb,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(cfg, phase2_ticket_sampler=lambda _i, _c: tkt)

    # 2. Default backward compatibility (`anchor_fork=False, explore_window=0`)
    tr_def = _mk_tr("def_off")
    sd0 = {k: v.detach().clone() for k, v in tr_def.policy.state_dict().items()}
    ro_def, cs_def = tr_def.phase2_collect(0)
    assert "stoch_mask" not in ro_def
    assert cs_def["anchor_beat_rate"] is None
    assert cs_def["anchor_any_beat_rate"] is None
    assert cs_def["anchor_op_cost"] is None
    tr_def2 = _mk_tr("def_off_2")
    tr_def2.policy.load_state_dict(sd0, strict=True)
    tr_def2.ema_policy.load_state_dict(sd0, strict=True)
    tr_def2.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_def2, cs_def2 = tr_def2.phase2_collect(0)
    for key in ("u_raw", "lp_old", "adv", "act_mask", "alive_pre"):
        assert torch.equal(ro_def[key], ro_def2[key])
    assert cs_def["op_cost"] == cs_def2["op_cost"] and cs_def["adv_std"] == cs_def2["adv_std"]

    # 3. Exact noiseless anchor g=0 + localized exploration window `[t_start[u], t_start[u] + W)`
    tr_aw = _mk_tr("anc_win", anchor_fork=True, explore_window=W)
    tr_aw.policy.load_state_dict(sd0, strict=True)
    tr_aw.ema_policy.load_state_dict(sd0, strict=True)
    tr_aw.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]

    # Spy on `policy.step` to record exact deterministic `mu_phys` at every horizon tick
    orig_step = tr_aw.policy.step
    mu_hist_bg: list[torch.Tensor] = []

    def _spy_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_step(*args, **kwargs)
        if int(args[0].shape[0]) == B_u * G and len(mu_hist_bg) < H:
            mu_hist_bg.append(out["mu_phys"].detach().float().clone())
        return out

    monkeypatch.setattr(tr_aw.policy, "step", _spy_step)
    try:
        ro_aw, cs_aw = tr_aw.phase2_collect(0)
    finally:
        monkeypatch.setattr(tr_aw.policy, "step", orig_step)

    assert len(mu_hist_bg) == H
    mu_bg = torch.stack(mu_hist_bg, dim=1).reshape(B_u, G, H, -1)
    ur_bg = ro_aw["u_raw"].reshape(B_u, G, H, -1)
    st_bg = ro_aw["stoch_mask"].reshape(B_u, G, H)
    adv_bg = ro_aw["adv"].reshape(B_u, G, H)
    cv_bg = ro_aw["cv_feat"].reshape(B_u, G, H, *ro_aw["cv_feat"].shape[2:])

    # Anchor fork g=0: stoch_mask ALL False, adv ALL 0.0, u_raw == mu_t.clamp(-6, 6) bit-exact!
    assert not bool(st_bg[:, 0, :].any().item())
    assert torch.all(adv_bg[:, 0, :] == 0.0)
    assert torch.equal(ur_bg[:, 0], mu_bg[:, 0].clamp(-6.0, 6.0))

    # Every unit u shares ONE contiguous window `[t0, t0 + W)` across all g >= 1
    w_starts: list[int] = []
    for u in range(B_u):
        for g in range(1, G):
            assert torch.equal(st_bg[u, g], st_bg[u, 1]), "All explorers of unit u must share identical window"
        idx_on = st_bg[u, 1].nonzero().flatten().tolist()
        assert len(idx_on) == W and idx_on == list(range(idx_on[0], idx_on[0] + W))
        t0 = idx_on[0]
        w_starts.append(t0)
        # Pre-window (`t < t0`): ALL G forks execute identical deterministic actions & stay bit-identical states!
        if t0 > 0:
            assert not bool(st_bg[u, :, :t0].any().item())
            assert torch.equal(ur_bg[u, :, :t0], mu_bg[u, :, :t0].clamp(-6.0, 6.0))
            for g in range(1, G):
                assert torch.equal(ur_bg[u, g, :t0], ur_bg[u, 0, :t0])
                assert float((cv_bg[u, g, :t0] - cv_bg[u, 0, :t0]).abs().max().item()) == 0.0
        # In-window (`t0 <= t < t0 + W`): g=0 noiseless deterministic, g>=1 stochastic (noise injected!)
        assert torch.equal(ur_bg[u, 0, t0 : t0 + W], mu_bg[u, 0, t0 : t0 + W].clamp(-6.0, 6.0))
        assert float((ur_bg[u, 1:, t0 : t0 + W] - mu_bg[u, 1:, t0 : t0 + W].clamp(-6.0, 6.0)).abs().max().item()) > 1e-3
        # Post-window (`t >= t0 + W`): ALL G forks deterministic `mu_t.clamp(-6, 6)` on their own diverged states!
        if t0 + W < H:
            assert not bool(st_bg[u, :, t0 + W :].any().item())
            assert torch.equal(ur_bg[u, :, t0 + W :], mu_bg[u, :, t0 + W :].clamp(-6.0, 6.0))
    post_diffs = [
        float((cv_bg[u, 1:, t0 + W :] - cv_bg[u, :1, t0 + W :]).abs().max().item())
        for u, t0 in enumerate(w_starts) if t0 + W < H
    ]
    assert post_diffs and max(post_diffs) > 1e-5, "Explorers must carry diverged states into deterministic post-window"

    # Anchor-only (`anchor_fork=True, explore_window=0`): g=0 deterministic all H ticks, g>=1 stochastic all H ticks
    tr_ao = _mk_tr("anc_only", anchor_fork=True, explore_window=0)
    tr_ao.policy.load_state_dict(sd0, strict=True)
    tr_ao.ema_policy.load_state_dict(sd0, strict=True)
    tr_ao.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_ao, cs_ao = tr_ao.phase2_collect(0)
    st_ao = ro_ao["stoch_mask"].reshape(B_u, G, H)
    assert not bool(st_ao[:, 0, :].any().item()) and bool(st_ao[:, 1:, :].all().item())
    assert torch.all(ro_ao["adv"].reshape(B_u, G, H)[:, 0, :] == 0.0)
    assert cs_ao["anchor_beat_rate"] is not None and 0.0 <= cs_ao["anchor_beat_rate"] <= 1.0

    # `adv_std` reports std over active stochastic exploration ticks ONLY (not diluted by zeros)
    v_adv_exp = ro_aw["adv"][ro_aw["alive_pre"] & ro_aw["stoch_mask"]]
    assert cs_aw["adv_std"] == pytest.approx(float(v_adv_exp.std().item()) if v_adv_exp.numel() > 1 else 0.0, rel=1e-6)
    assert cs_aw["anchor_beat_rate"] is not None and 0.0 <= cs_aw["anchor_beat_rate"] <= 1.0
    assert cs_aw["anchor_any_beat_rate"] is not None and cs_aw["anchor_any_beat_rate"] >= cs_aw["anchor_beat_rate"] - 1e-9
    assert cs_aw["anchor_op_cost"] is not None and math.isfinite(cs_aw["anchor_op_cost"]) and cs_aw["anchor_op_cost"] >= 0.0

    # 4. Pure PPO gradient masking: ZERO PPO grad on `g=0` and outside `[t0, t0+W)` EVEN with huge fake `adv`!
    tr_ppo = _mk_tr("ppo_mask", anchor_fork=True, explore_window=W, kl_coef=0.0, ent_coef=0.0)
    tr_ppo.policy.load_state_dict(sd0, strict=True)
    tr_ppo.ema_policy.load_state_dict(sd0, strict=True)
    tr_ppo.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_fake = {**ro_aw, "adv": torch.where(ro_aw["stoch_mask"], ro_aw["adv"], torch.full_like(ro_aw["adv"], 100.0))}
    cap_grad: dict[str, torch.Tensor] = {}
    orig_fwd = tr_ppo._forward_seq_fn

    def _cap_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_fwd(*args, **kwargs)
        if torch.is_grad_enabled():
            out["mu_phys"].retain_grad()
            out["log_std_phys"].retain_grad()
            cap_grad["mu"], cap_grad["ls"] = out["mu_phys"], out["log_std_phys"]
        return out

    tr_ppo._forward_seq_fn = _cap_fwd
    us_ppo = tr_ppo.phase2_update(ro_fake, lr_now=0.0)
    tr_ppo._forward_seq_fn = orig_fwd
    assert math.isfinite(us_ppo["loss_ppo"]) and us_ppo["grad_norm"] > 0.0
    st_exp = ro_aw["stoch_mask"][:, :, None].expand_as(cap_grad["mu"].grad)
    assert float(cap_grad["mu"].grad[~st_exp].abs().max().item()) == 0.0, "Non-stochastic ticks (g=0 & pre/post window) MUST get ZERO PPO grad"
    assert float(cap_grad["ls"].grad[~st_exp].abs().max().item()) == 0.0
    assert float(cap_grad["mu"].grad[st_exp].abs().max().item()) > 0.0, "Active stochastic window ticks MUST get non-zero PPO grad"

    # 5. Edge case `has_vs=False` (all stochastic ticks dead/unwritable): `l_ppo == 0.0` (no NaN) & `l_kl` still backprops safely!
    pert_sd = {k: (v + 0.05 if "mu_head.3" in k else v.clone()) for k, v in sd0.items()}
    tr_novs = _mk_tr("novs_kl", anchor_fork=True, explore_window=W, kl_coef=0.05, ent_coef=0.0)
    tr_novs.policy.load_state_dict(pert_sd, strict=True)
    tr_novs.ema_policy.load_state_dict(pert_sd, strict=True)
    tr_novs.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_novs = {**ro_aw, "stoch_mask": torch.zeros_like(ro_aw["stoch_mask"])}
    us_novs = tr_novs.phase2_update(ro_novs, lr_now=0.0)
    assert us_novs["loss_ppo"] == 0.0 and us_novs["kl_ema"] > 0.0
    assert math.isfinite(us_novs["loss_total"]) and math.isfinite(us_novs["grad_norm"]) and us_novs["grad_norm"] > 0.0

    # 6. Micro-batch invariance (`mb=1` where pure `g=0` slices have `vs==0` vs `mb=B_u*G`) & epoch-0 `lp_n == lp_o`!
    orig_lp = m6_tr._squashed_gaussian_log_prob
    lp_chunks: list[torch.Tensor] = []

    def _spy_lp(u_r: torch.Tensor, mu: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        out = orig_lp(u_r, mu, sig)
        lp_chunks.append(out.detach().clone())
        return out

    def _run_mb(mb: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        tr_m = _mk_tr(f"mb_{mb}", anchor_fork=True, explore_window=W, mb=mb)
        tr_m.policy.load_state_dict(sd0, strict=True)
        tr_m.ema_policy.load_state_dict(sd0, strict=True)
        tr_m.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
        g_cap: dict[str, torch.Tensor] = {}
        orig_clip = m6_tr._clip_m6_grads

        def _spy_clip(opt: torch.optim.Optimizer, clip: float) -> float:
            for nm, p in tr_m.policy.named_parameters():
                if p.grad is not None:
                    g_cap[nm] = p.grad.detach().clone()
            return orig_clip(opt, clip)

        monkeypatch.setattr(m6_tr, "_clip_m6_grads", _spy_clip)
        if mb == B_u * G:
            monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", _spy_lp)
        try:
            res = tr_m.phase2_update(ro_aw, lr_now=0.0)
        finally:
            monkeypatch.setattr(m6_tr, "_clip_m6_grads", orig_clip)
            monkeypatch.setattr(m6_tr, "_squashed_gaussian_log_prob", orig_lp)
        return res, g_cap

    m_full, g_full = _run_mb(B_u * G)
    m_one, g_one = _run_mb(1)
    am_f = ro_aw["act_mask"].float()
    lp_n_all = (torch.cat(lp_chunks, dim=0) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
    stoch_active = ro_aw["stoch_mask"] & ro_aw["alive_pre"] & ro_aw["act_mask"].any(dim=-1)
    assert bool(stoch_active.any().item())
    assert float((lp_n_all[stoch_active] - ro_aw["lp_old"][stoch_active]).abs().max().item()) < 1e-5
    assert float((torch.exp(lp_n_all[stoch_active] - ro_aw["lp_old"][stoch_active]) - 1.0).abs().max().item()) < 1e-5
    for k_m in ("loss_total", "loss_ppo", "kl_ema", "entropy", "grad_norm"):
        assert m_one[k_m] == pytest.approx(m_full[k_m], abs=1e-6, rel=1e-5)
    assert max(float((g_one[k] - g_full[k]).abs().max().item()) for k in g_full) < 1e-5

    # 7. Window-only (`anchor_fork=False, explore_window=W`): all G forks explore inside window, RLOO used, anchor metrics None
    tr_wo = _mk_tr("win_only", anchor_fork=False, explore_window=W)
    tr_wo.policy.load_state_dict(sd0, strict=True)
    tr_wo.ema_policy.load_state_dict(sd0, strict=True)
    tr_wo.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    ro_wo, cs_wo = tr_wo.phase2_collect(0)
    st_wo = ro_wo["stoch_mask"].reshape(B_u, G, H)
    assert cs_wo["anchor_beat_rate"] is None and cs_wo["anchor_any_beat_rate"] is None and cs_wo["anchor_op_cost"] is None
    for u in range(B_u):
        assert int(st_wo[u, 0].sum().item()) == W
        for g in range(1, G):
            assert torch.equal(st_wo[u, g], st_wo[u, 0])

    # 8. End-to-end 1-step `train()`: strict JSONL (`allow_nan=False`) & `anc_beat=` console log line
    tr_run = _mk_tr("e2e_train_aw", anchor_fork=True, explore_window=W)
    tr_run.policy.load_state_dict(sd0, strict=True)
    tr_run.ema_policy.load_state_dict(sd0, strict=True)
    tr_run.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    capsys.readouterr()
    tr_run.train()
    out_aw = capsys.readouterr().out
    assert " anc_beat=" in out_aw and " anc_any=" in out_aw and " anc_op=" in out_aw
    row_aw = json.loads((tmp_path / "e2e_train_aw" / "metrics.jsonl").read_text(encoding="utf-8").strip())
    json.dumps(row_aw, allow_nan=False)
    for k_a in ("anchor_beat_rate", "anchor_any_beat_rate", "anchor_op_cost"):
        assert row_aw[k_a] is not None and math.isfinite(row_aw[k_a])

    # Disabled run omits `anc_beat=` from console and writes `None` to metrics.jsonl
    tr_def.policy.load_state_dict(sd0, strict=True)
    tr_def.ema_policy.load_state_dict(sd0, strict=True)
    tr_def.anchor_policy.load_state_dict(sd0, strict=True)  # type: ignore[union-attr]
    capsys.readouterr()
    tr_def.train()
    out_def = capsys.readouterr().out
    assert "anc_beat=" not in out_def
    row_def = json.loads((tmp_path / "def_off" / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert row_def["anchor_beat_rate"] is None and row_def["anchor_any_beat_rate"] is None and row_def["anchor_op_cost"] is None


# ==============================================================================
# SISO (1x1 / 1x1_dv / 2x1 / 2x2) Training Coverage & Pure-DEV 1x1 Diagnostic
# ==============================================================================
def test_siso_ticket_coverage_rates_cli_and_m5_legacy_compat() -> None:
    from aio.m6.curriculum_defs import (
        _SEARCH_LINEAR_SHAPE_DIMS,
        _SEARCH_LINEAR_SHAPE_SLOTS_SISO_20,
        sample_search_ticket,
    )
    from scripts.train_m6_priv_teacher import build_arg_parser as build_priv_arg_parser

    # 1. Exact shape dims & slot table invariants
    assert _SEARCH_LINEAR_SHAPE_DIMS["1x1"] == (1, 1, 0, 0)
    assert _SEARCH_LINEAR_SHAPE_DIMS["1x1_dv"] == (1, 1, 1, 0)
    assert _SEARCH_LINEAR_SHAPE_DIMS["2x1"] == (2, 1, 1, 0)
    assert _SEARCH_LINEAR_SHAPE_DIMS["2x2"] == (2, 2, 1, 0)
    assert len(_SEARCH_LINEAR_SHAPE_SLOTS_SISO_20) == 20
    assert SearchDistillConfig().include_siso is False
    assert M6TrainConfig().include_siso is True

    # 2. CLI flags in scripts/train_m6.py and scripts/train_m6_priv_teacher.py
    ap_m6 = build_arg_parser()
    assert build_m6_train_config_from_args(ap_m6.parse_args([])).include_siso is True
    assert build_m6_train_config_from_args(ap_m6.parse_args(["--no-include-siso"])).include_siso is False
    assert build_m6_train_config_from_args(ap_m6.parse_args(["--include-siso"])).include_siso is True
    ap_pt = build_priv_arg_parser()
    assert ap_pt.parse_args([]).include_siso is True
    assert ap_pt.parse_args(["--no-include-siso"]).include_siso is False

    # 3. Phase 1 & Phase 2 rates over 500 tickets: include_siso=True vs False
    n_draws = 500
    siso_1x1 = {"1x1", "1x1_dv"}
    siso_all = {"1x1", "1x1_dv", "2x1", "2x2"}

    cfg_on = M6TrainConfig(seed=6501, include_siso=True, phase1_batch_size=48, phase2_batch_units=16)
    cfg_off = M6TrainConfig(seed=6501, include_siso=False, phase1_batch_size=48, phase2_batch_units=16)
    p1_cfg_on = cfg_on.to_phase1_ticket_config()
    p1_cfg_off = cfg_off.to_phase1_ticket_config()
    assert p1_cfg_on.include_siso is True and p1_cfg_off.include_siso is False

    p1_on = [sample_search_ticket(i, p1_cfg_on) for i in range(n_draws)]
    p1_off = [sample_search_ticket(i, p1_cfg_off) for i in range(n_draws)]
    p1_1x1_rate = sum(1 for t in p1_on if t.domain == "hflash_linear" and t.shape in siso_1x1) / float(n_draws)
    p1_siso_rate = sum(1 for t in p1_on if t.domain == "hflash_linear" and t.shape in siso_all) / float(n_draws)
    assert 0.13 <= p1_1x1_rate <= 0.17, f"Expected ~15% Phase 1 pure 1x1 SISO, got {p1_1x1_rate:.3f}"
    assert 0.22 <= p1_siso_rate <= 0.26, f"Expected ~24% Phase 1 SISO/tiny-MIMO, got {p1_siso_rate:.3f}"
    assert sum(1 for t in p1_off if t.domain == "hflash_linear" and t.shape in siso_all) == 0
    # Full batch_size on SISO/tiny-MIMO and preserved 24x10 / 48x20
    assert all(t.batch_size == 48 for t in p1_on if t.domain == "hflash_linear" and t.shape in siso_all)
    assert any(t.shape == "48x20" for t in p1_on) and any(t.shape == "24x10" for t in p1_on)

    p2_on = [sample_phase2_ticket(i, cfg_on) for i in range(n_draws)]
    p2_off = [sample_phase2_ticket(i, cfg_off) for i in range(n_draws)]
    p2_1x1_rate = sum(1 for t in p2_on if t.domain == "hflash_linear" and t.shape in siso_1x1) / float(n_draws)
    p2_siso_rate = sum(1 for t in p2_on if t.domain == "hflash_linear" and t.shape in siso_all) / float(n_draws)
    assert 0.09 <= p2_1x1_rate <= 0.14, f"Expected ~11.3% Phase 2 pure 1x1 SISO, got {p2_1x1_rate:.3f}"
    assert 0.13 <= p2_siso_rate <= 0.19, f"Expected ~15.8% Phase 2 SISO/tiny-MIMO, got {p2_siso_rate:.3f}"
    assert sum(1 for t in p2_off if t.domain == "hflash_linear" and t.shape in siso_all) == 0
    assert all(t.batch_size == 16 for t in p2_on if t.domain == "hflash_linear" and t.shape in siso_all)
    assert any(t.shape == "48x20" for t in p2_on) and any(t.shape == "24x10" for t in p2_on)


@pytest.mark.parametrize("shape_spec", [("1x1", (1, 1, 0, 0)), ("1x1_dv", (1, 1, 1, 0))])
def test_siso_1x1_e2e_phase1_phase2_rloo_and_aac_wired_blind(
    tmp_path: Path, shape_spec: tuple[str, tuple[int, int, int, int]]
) -> None:
    shape_name, dims = shape_spec

    def _siso_tkt(idx: int, *, prior_mode: str, wired: bool, prehistory: int, batch_size: int = 2) -> SearchTicket:
        return SearchTicket(
            iter_idx=8000 + int(idx),
            domain="hflash_linear",
            domain_draw_idx=int(idx),
            family=("multi_fault_stress" if wired else "standard_v2"),
            shape=shape_name,
            dims=dims,
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode=prior_mode,  # type: ignore[arg-type]
            prehistory_steps=int(prehistory),
            prehistory_mode=("prbs" if prior_mode == "none" else "pi"),
            quiet=False,
            use_work_order=bool(wired),
            batch_size=int(batch_size),
            env_seed=25_000_000 + int(idx) * 31,
            wo_seed=35_000_000 + int(idx) * 37,
            search_seed=45_000_000 + int(idx) * 41,
        )

    # 1. Phase 1 collect + update on full unwired, full wired, and blind (crossing BLIND_START=40)
    cfg_p1 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / f"p1_{shape_name}"), seed=6511, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=3, phase1_batch_size=2, episode_steps=12, max_prehistory=40,
        updates_per_iter=1, update_micro_batch=2, oracle_horizon=24, oracle_replan_every=4,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    p1_cases = [
        ("full", False, 4),
        ("full", True, 4),
        ("none", False, 36),  # k_sim 36..47 crosses BLIND_START=40 -> non-zero action_mask & aux
    ]
    for ci, (pm, wired, pre) in enumerate(p1_cases):
        tr1 = M6Trainer(
            cfg_p1,
            ticket_sampler=lambda i, _c, _pm=pm, _w=wired, _pre=pre, _ci=ci: _siso_tkt(
                _ci * 10 + i, prior_mode=_pm, wired=_w, prehistory=_pre, batch_size=2
            ),
        )
        traj, cs1 = tr1.phase1_collect(1, p_student=0.5)
        assert int(traj["cv_feat"].shape[2]) == dims[0]
        assert int(traj["mv_feat"].shape[2]) == dims[1]
        assert math.isfinite(cs1["op_cost"])
        tr1.recent_ring.append(traj)
        us1 = tr1.phase1_update(lr_now=3e-4)
        assert math.isfinite(us1["loss_total"]) and math.isfinite(us1["loss_pi"]) and math.isfinite(us1["loss_aux"])
        assert math.isfinite(us1["grad_norm"]) and us1["grad_norm"] > 0.0

    # 2. Phase 2 RLOO collect + update (full wired & blind unwired)
    for ci, (pm, wired) in enumerate((("full", True), ("none", False))):
        cfg_rloo = M6TrainConfig(
            size="small", out_dir=str(tmp_path / f"rloo_{shape_name}_{ci}"), seed=6521 + ci, device="cpu", bf16=False,
            grad_ckpt=False, stage="phase2", phase1_iters=0, phase2_algo="rloo", phase2_iters=1, phase2_groups=2,
            phase2_batch_units=2, phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(4,),
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        tr_r = M6Trainer(
            cfg_rloo,
            phase2_ticket_sampler=lambda i, _c, _pm=pm, _w=wired, _ci=ci: _siso_tkt(
                100 + _ci * 10 + i, prior_mode=_pm, wired=_w, prehistory=4, batch_size=2
            ),
        )
        ro_r, cs_r = tr_r.phase2_collect(0)
        assert math.isfinite(cs_r["op_cost"])
        us_r = tr_r.phase2_update(ro_r, lr_now=2e-4)
        assert math.isfinite(us_r["loss_total"]) and math.isfinite(us_r["loss_ppo"])
        assert math.isfinite(us_r["grad_norm"]) and us_r["grad_norm"] > 0.0

    # 3. Phase 2 AAC collect + update (full wired & blind unwired, critic_warmup=0 -> both critic & actor get grads!)
    for ci, (pm, wired) in enumerate((("full", True), ("none", False))):
        cfg_aac = M6TrainConfig(
            size="small", out_dir=str(tmp_path / f"aac_{shape_name}_{ci}"), seed=6531 + ci, device="cpu", bf16=False,
            grad_ckpt=False, stage="phase2", phase1_iters=0, phase2_algo="aac", phase2_iters=1, phase2_groups=1,
            phase2_batch_units=2, phase2_horizon=10, phase2_ppo_epochs=1, phase2_prefix_choices=(4,),
            phase2_critic_warmup=0, phase2_critic_epochs=1, phase2_critic_d=64, phase2_critic_layers=1,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        tr_a = M6Trainer(
            cfg_aac,
            phase2_ticket_sampler=lambda i, _c, _pm=pm, _w=wired, _ci=ci: _siso_tkt(
                200 + _ci * 10 + i, prior_mode=_pm, wired=_w, prehistory=4, batch_size=2
            ),
        )
        ro_a, cs_a = tr_a.phase2_collect_aac(0)
        assert math.isfinite(cs_a["op_cost"])
        us_a = tr_a.phase2_update_aac(ro_a, lr_now=2e-4, p2_idx=0)
        assert us_a["critic_warmup"] is False
        assert math.isfinite(us_a["loss_total"]) and math.isfinite(us_a["value_loss"])
        assert math.isfinite(us_a["critic_grad_norm"]) and us_a["critic_grad_norm"] > 0.0
        assert math.isfinite(us_a["grad_norm"]) and us_a["grad_norm"] > 0.0

    # 4. Route 2 M6PrivTeacher Stage A & Stage B forward/collect on pure 1x1 / 1x1_dv
    from aio.m6.privileged import M6PrivConfig, M6PrivTeacher
    from scripts.train_m6_priv_teacher import (
        _collect_stage_a,
        _collect_stage_b,
        build_arg_parser as build_priv_arg_parser,
    )

    t_args = build_priv_arg_parser().parse_args([
        "--device", "cpu", "--no-bf16", "--bc-episode-steps", "8", "--horizon", "8",
        "--oracle-horizon", "16", "--oracle-replan-every", "4",
    ])
    t_net = M6PrivTeacher(M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4, d_z=32, d_z_edge=16))
    t_a, cs_ta = _collect_stage_a(
        t_net, _siso_tkt(301, prior_mode="full", wired=True, prehistory=4, batch_size=2),
        step_idx=1, p_student=0.5, args=t_args, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None,
    )
    assert math.isfinite(cs_ta["op_cost"]) and int(t_a["cv_feat"].shape[2]) == dims[0]
    t_b, cs_tb = _collect_stage_b(
        t_net, _siso_tkt(302, prior_mode="none", wired=False, prehistory=4, batch_size=2),
        p2_idx=0, args=t_args, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None,
    )
    assert math.isfinite(cs_tb["op_cost"]) and int(t_b["cv_feat"].shape[2]) == dims[0]


def test_eval_siso_dev_smoke_m6_m2_hold_and_priv_reject(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from aio.m2_net import AIOM2Net, save_aio_m2_ckpt
    from aio.m6.model import save_deploy_checkpoint
    from aio.m6.privileged import M6PrivConfig, M6PrivTeacher, save_priv_teacher_checkpoint
    from scripts.eval_siso_dev import SISO_DEV_CATEGORIES, main as siso_main

    # 1. Tiny M6Policy deploy checkpoint CLI smoke (`--steps 32 --n-per-cat 1 --json-out`)
    torch.manual_seed(6551)
    m6_ckpt = tmp_path / "tiny_m6_actor.pt"
    m6_json = tmp_path / "m6_siso.json"
    save_deploy_checkpoint(M6Policy(M6Config(size="small")).eval(), m6_ckpt, checkpoint_step=1)

    rc = siso_main(["--ckpt", str(m6_ckpt), "--steps", "32", "--n-per-cat", "1", "--device", "cpu", "--json-out", str(m6_json)])
    assert rc == 0
    stdout_m6 = capsys.readouterr().out
    assert "Unified 0-100 Ruler" in stdout_m6 and "OVERALL" in stdout_m6
    rep = json.loads(m6_json.read_text(encoding="utf-8"))
    json.dumps(rep, allow_nan=False)
    assert rep["pure_dev_only"] is True and rep["frozen_eval_touched"] is False
    assert rep["suite"] == "dev-siso-1x1"
    assert rep["config"]["seed_range"] == [991000, 991014]
    assert -100.0 <= float(rep["bench_score"]) <= 120.0
    assert 0.0 <= float(rep["safe_pct"]) <= 100.0
    assert set(rep["categories"].keys()) == {c.name for c in SISO_DEV_CATEGORIES}
    for cr in rep["categories"].values():
        assert -100.0 <= float(cr["bench_score"]) <= 120.0
        assert 0.0 <= float(cr["safe_pct"]) <= 100.0

    # 2. Hold baseline scores exact 0.00/100
    hold_json = tmp_path / "hold_siso.json"
    assert siso_main(["--hold", "--steps", "16", "--n-per-cat", "1", "--device", "cpu", "--quiet", "--json-out", str(hold_json)]) == 0
    rep_h = json.loads(hold_json.read_text(encoding="utf-8"))
    assert rep_h["bench_score"] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= float(rep_h["safe_pct"]) <= 100.0

    # 3. Tiny AIO M.2 OmniPlan checkpoint loads and evaluates cleanly via auto-detection
    m2_ckpt = tmp_path / "tiny_m2_omniplan.pt"
    m2_json = tmp_path / "m2_siso.json"
    m2_net = AIOM2Net(d=32, n_heads=2, n_layers=1, n_plan_iters=1, max_lag=16)
    save_aio_m2_ckpt(str(m2_ckpt), m2_net)
    assert siso_main(["--ckpt", str(m2_ckpt), "--steps", "16", "--n-per-cat", "1", "--device", "cpu", "--quiet", "--json-out", str(m2_json)]) == 0
    rep_m2 = json.loads(m2_json.read_text(encoding="utf-8"))
    assert rep_m2["controller"]["type"] == "m2"
    assert -100.0 <= float(rep_m2["bench_score"]) <= 120.0

    # 4. Training-only M6PrivTeacher checkpoint MUST be rejected!
    priv_ckpt = tmp_path / "priv_teacher.pt"
    save_priv_teacher_checkpoint(M6PrivTeacher(M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4)), priv_ckpt, step=1)
    with pytest.raises(ValueError, match="privileged"):
        siso_main(["--ckpt", str(priv_ckpt), "--steps", "16", "--n-per-cat", "1", "--device", "cpu", "--quiet"])


def test_phase1_non_oracle_aux_physics_supervision_zero_qp_solves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`phase1_teacher='omniplan'` & `'priv_teacher'` with `aux_coef=0.25` extract full `[S4,S16,S48,S128]`/`keff`/`is_rhp` with ZERO QP solves."""
    from aio.m2_net import AIOM2Net
    from aio.m6.privileged import M6PrivConfig, M6PrivTeacher
    import aio.m6.trainer as m6_tr

    orig_oracle_cls = m6_tr.AdaptiveCausalOracleM2
    created_oracles: list[Any] = []
    lin_calls = 0

    class _SpyLinearOnlyOracle(orig_oracle_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_oracles.append(self)

        def ensure_linearized(self, *args: Any, **kwargs: Any) -> None:
            nonlocal lin_calls
            lin_calls += 1
            return super().ensure_linearized(*args, **kwargs)

        def query(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Non-oracle aux_oracle MUST NEVER call query() / solve QPs!")

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyLinearOnlyOracle)
    torch.manual_seed(6601)
    tiny_omni = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()
    tiny_priv = M6PrivTeacher(M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4, d_z=32, d_z_edge=16)).eval()

    for teacher_kind, teacher_net in (("omniplan", tiny_omni), ("priv_teacher", tiny_priv)):
        created_oracles.clear()
        lin_calls = 0
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / f"aux_{teacher_kind}"), seed=6602, device="cpu", bf16=False,
            grad_ckpt=False, stage="phase1", phase1_teacher=teacher_kind, phase1_teacher_ckpt="<in-memory>",
            aux_coef=0.25, phase1_iters=1, phase1_batch_size=2, episode_steps=10, max_prehistory=12,
            updates_per_iter=1, update_micro_batch=2, eval_every=0, full_eval_steps=(), save_every=0,
            env_workers=0, resume="",
        )
        tr = M6Trainer(
            cfg,
            ticket_sampler=lambda i, _tc: _fast_linear_ticket(i, prior_mode="none", prehistory_steps=12, batch_size=2),
            phase1_teacher_policy=teacher_net,
        )
        assert tr.aux_heads is not None
        pol_w0 = {k: v.detach().clone() for k, v in tr.policy.state_dict().items()}
        aux_w0 = {k: v.detach().clone() for k, v in tr.aux_heads.state_dict().items()}

        traj, _ = tr.phase1_collect(1, p_student=0.0)
        assert len(created_oracles) == 1 and lin_calls == 10
        assert created_oracles[0]._solver is None and created_oracles[0]._solvers == []
        at = traj["aux_targets"]
        assert "a_fut" not in at
        assert set(at.keys()) == {"keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck"}
        assert torch.isfinite(at["sprof"].float()).all() and at["sprof"].float().abs().max().item() > 0.0
        assert torch.isfinite(at["keff"].float()).all() and at["keff"].float().abs().max().item() > 0.0

        tr.recent_ring.append(traj)
        us = tr.phase1_update(lr_now=3e-4)
        assert math.isfinite(us["loss_aux"]) and us["loss_aux"] > 0.0
        assert sum((tr.policy.state_dict()[k] - v0).abs().sum().item() for k, v0 in pol_w0.items()) > 0.0
        assert sum((tr.aux_heads.state_dict()[k] - v0).abs().sum().item() for k, v0 in aux_w0.items()) > 0.0


def test_phase1_custom_dagger_quiet_weight_and_phase2_quiet_kl_cli_and_math(tmp_path: Path) -> None:
    """Validate custom `phase1_student_prob`, `phase1_quiet_weight`, `phase2_quiet_kl_mult`, `phase2_aux_coef`, and CLI flags."""
    # 1. `phase1_student_prob` custom `p_max` / `ramp` and exact legacy default parity
    assert phase1_student_prob(15) == pytest.approx(0.60 * 5.0 / 70.0, rel=1e-9)
    assert phase1_student_prob(15, p_max=0.0, ramp=70) == 0.0
    assert phase1_student_prob(99, p_max=0.0, ramp=10) == 0.0
    assert phase1_student_prob(10, p_max=0.40, ramp=20) == 0.0
    assert phase1_student_prob(11, p_max=0.40, ramp=20) == pytest.approx(0.40 * 1.0 / 20.0, rel=1e-9)
    assert phase1_student_prob(12, p_max=0.40, ramp=20) == 0.0  # % 4 == 0
    assert phase1_student_prob(25, p_max=0.40, ramp=20) == pytest.approx(0.40 * 15.0 / 20.0, rel=1e-9)
    assert phase1_student_prob(31, p_max=0.40, ramp=20) == pytest.approx(0.40, rel=1e-9)
    assert phase1_student_prob(11, p_max=0.35, ramp=0) == pytest.approx(0.35, rel=1e-9)
    assert phase1_student_prob(12, p_max=0.35, ramp=0) == 0.0

    # 2. CLI defaults & explicit overrides + validation
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.phase1_p_stu_max == pytest.approx(0.60)
    assert cfg_def.phase1_p_stu_ramp == 70
    assert cfg_def.phase1_quiet_weight == pytest.approx(1.5)
    assert cfg_def.phase2_quiet_kl_mult == pytest.approx(1.0)
    assert cfg_def.phase2_aux_coef == pytest.approx(0.0)

    cfg_ov = build_m6_train_config_from_args(
        ap.parse_args([
            "--phase1-p-stu-max", "0.35", "--phase1-p-stu-ramp", "40", "--phase1-quiet-weight", "3.0",
            "--phase2-quiet-kl-mult", "2.5", "--phase2-aux-coef", "0.15",
        ])
    )
    assert cfg_ov.phase1_p_stu_max == pytest.approx(0.35)
    assert cfg_ov.phase1_p_stu_ramp == 40
    assert cfg_ov.phase1_quiet_weight == pytest.approx(3.0)
    assert cfg_ov.phase2_quiet_kl_mult == pytest.approx(2.5)
    assert cfg_ov.phase2_aux_coef == pytest.approx(0.15)

    for bad_kw in (
        {"phase1_p_stu_max": -0.1}, {"phase1_p_stu_max": 1.2}, {"phase1_p_stu_ramp": -1},
        {"phase1_quiet_weight": -0.5}, {"phase2_quiet_kl_mult": -1.0}, {"phase2_aux_coef": -0.1},
    ):
        with pytest.raises(ValueError):
            M6TrainConfig(**bad_kw)  # type: ignore[arg-type]

    # 3. `phase1_quiet_weight` weighted normalization in non-dual `phase1_update`
    cfg_qw = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "qw3"), seed=6611, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=1, phase1_batch_size=2, episode_steps=8, max_prehistory=0,
        updates_per_iter=1, update_micro_batch=2, aux_coef=0.0, oracle_horizon=16,
        phase1_quiet_weight=3.0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_qw = M6Trainer(
        cfg_qw,
        ticket_sampler=lambda i, _tc: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    traj_q, _ = tr_qw.phase1_collect(1, p_student=0.0)
    with torch.no_grad():
        tr_qw.policy.mu_head[3].weight.zero_()
        tr_qw.policy.mu_head[3].bias.fill_(0.1)
    # 3a. Pure-quiet batch: weighted `am_denom` eliminates 3x LR inflation (exact 1.0x loss scale!)
    traj_zero = {**traj_q, "oracle_a_can": torch.zeros_like(traj_q["oracle_a_can"]), "dir_known": torch.ones_like(traj_q["dir_known"])}
    tr_qw.recent_ring.append(traj_zero)
    upd_q = tr_qw.phase1_update(lr_now=0.0)
    l_quiet = float(torch.nn.functional.smooth_l1_loss(torch.tensor(math.tanh(0.1)), torch.tensor(0.0), beta=0.03).item())
    assert upd_q["loss_pi"] == pytest.approx(l_quiet, rel=1e-4)
    # 3b. Mixed 50% quiet / 50% active batch: exact 3:1 weighted average `(3 * l_q + 1 * l_a) / 4`!
    ora_mix = torch.zeros_like(traj_q["oracle_a_can"])
    ora_mix[:, 4:, :] = 0.5
    am_valid = traj_q["mv_mask"][:, int(traj_q["pre_steps"]) :] > 0.5
    traj_mix = {
        **traj_q,
        "oracle_a_can": ora_mix,
        "action_mask": am_valid,
        "dir_known": torch.ones_like(traj_q["dir_known"]),
    }
    tr_qw.recent_ring.clear()
    tr_qw.recent_ring.append(traj_mix)
    upd_mix = tr_qw.phase1_update(lr_now=0.0)
    l_active = float(torch.nn.functional.smooth_l1_loss(torch.tensor(math.tanh(0.1)), torch.tensor(0.5), beta=0.03).item())
    assert upd_mix["loss_pi"] == pytest.approx((3.0 * l_quiet + 1.0 * l_active) / 4.0, rel=1e-4)

    # 4. `phase2_quiet_kl_mult` exact scaling in RLOO `phase2_update`
    tkt_p2 = _fast_linear_ticket(21, prior_mode="full", prehistory_steps=0, batch_size=2)
    cfg_r1 = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "rloo_q1"), seed=6612, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_iters=1, phase2_groups=2, phase2_batch_units=2,
        phase2_horizon=6, phase2_ppo_epochs=1, phase2_prefix_choices=(0,), phase2_kl_coef=0.5,
        phase2_ent_coef=0.0, phase2_quiet_kl_mult=1.0, update_micro_batch=4,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    cfg_r3 = M6TrainConfig(**{**cfg_r1.to_dict(), "out_dir": str(tmp_path / "rloo_q3"), "phase2_quiet_kl_mult": 3.0, "eval_suites": cfg_r1.eval_suites, "full_eval_steps": (), "phase2_prefix_choices": (0,)})
    tr_r1 = M6Trainer(cfg_r1, phase2_ticket_sampler=lambda _i, _c: tkt_p2)
    tr_r3 = M6Trainer(cfg_r3, phase2_ticket_sampler=lambda _i, _c: tkt_p2)
    with torch.no_grad():
        for tr_r in (tr_r1, tr_r3):
            tr_r.anchor_policy.mu_head[3].weight.zero_()  # type: ignore[union-attr]
            tr_r.anchor_policy.mu_head[3].bias.zero_()    # type: ignore[union-attr]
            tr_r.policy.mu_head[3].weight.zero_()
            tr_r.policy.mu_head[3].bias.fill_(0.25)
    ro_r, _ = tr_r1.phase2_collect(0)
    ur1 = tr_r1.phase2_update(ro_r, lr_now=0.0)
    ur3 = tr_r3.phase2_update(ro_r, lr_now=0.0)
    assert ur1["kl_ema"] > 0.0 and ur3["kl_ema"] == pytest.approx(3.0 * ur1["kl_ema"], rel=1e-4)
    # Active anchor ticks (|mu0| >= 0.02) MUST remain 1.0x unweighted!
    with torch.no_grad():
        for tr_r in (tr_r1, tr_r3):
            tr_r.anchor_policy.mu_head[3].bias.fill_(0.5)  # type: ignore[union-attr]
    ur1_act = tr_r1.phase2_update(ro_r, lr_now=0.0)
    ur3_act = tr_r3.phase2_update(ro_r, lr_now=0.0)
    assert ur1_act["kl_ema"] > 0.0 and ur3_act["kl_ema"] == pytest.approx(ur1_act["kl_ema"], rel=1e-4)


@pytest.mark.parametrize("size_name", ["small", "flagship"])
def test_m61_selective_graph_optimizer_routing_cli_and_warmstart(size_name: str, tmp_path: Path) -> None:
    """Validate M.6.1 CLI flags, optimizer routing of all selective params, M.6.0->M.6.1 warm-start, and Phase 1 step."""
    from aio.m6.model import save_deploy_checkpoint

    # 1. Config & CLI flags (`--selective-graph` / `--no-selective-graph`, default False)
    if size_name == "small":
        assert M6TrainConfig().selective_graph is False
        assert M6TrainConfig(size="small").to_m6_config().selective_graph is False
        assert M6TrainConfig(size="small", selective_graph=True).to_m6_config().selective_graph is True

        ap = build_arg_parser()
        assert build_m6_train_config_from_args(ap.parse_args([])).selective_graph is False
        assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship"])).selective_graph is False
        assert build_m6_train_config_from_args(ap.parse_args(["--m6-flagship", "--selective-graph"])).selective_graph is True
        assert build_m6_train_config_from_args(ap.parse_args(["--selective-graph", "--no-selective-graph"])).selective_graph is False

    # 2. build_m6_optimizer routes ALL 8 M.6.1 params per block into routing AdamW groups (NEVER Muon, even on flagship!)
    cfg = M6Config(size=size_name, selective_graph=True)
    with torch.device("meta" if size_name == "flagship" else "cpu"):
        pol = M6Policy(cfg)
        aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge)

    base_lr, muon_mult, route_mult, wd = 1.5e-4, 2.0, 3.0, 1e-2
    opt = build_m6_optimizer(pol, aux, lr=base_lr, muon_lr_mult=muon_mult, routing_lr_mult=route_mult, weight_decay=wd)
    id_sets = [{id(p) for p in g["params"]} for g in opt.param_groups]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert id_sets[i].isdisjoint(id_sets[j])
    assert set().union(*id_sets) == {id(p) for p in list(pol.parameters()) + list(aux.parameters()) if p.requires_grad}

    group_by_pid = {id(p): g for g in opt.param_groups for p in g["params"]}
    sel_tokens = (".sel_c2m.", ".sel_m2c.", ".sel_prior_", ".null_", ".attn_sink_", ".pipe_sel", ".pipe_null")
    sel_count = 0
    for name, p in pol.named_parameters():
        if any(tok in name for tok in sel_tokens):
            sel_count += 1
            g = group_by_pid[id(p)]
            assert g["kind"] == "adamw", f"{name} MUST route to AdamW, got {g['kind']}"
            assert not g.get("is_readout")
            assert g["lr_mult"] == pytest.approx(route_mult), f"{name} expected routing lr_mult={route_mult}, got {g['lr_mult']}"
            assert g["lr"] == pytest.approx(base_lr * route_mult)
            exp_wd = wd if p.ndim >= 2 else 0.0
            assert g["weight_decay"] == pytest.approx(exp_wd), f"{name} expected wd={exp_wd}, got {g['weight_decay']}"
    assert sel_count == 5 + 10 * cfg.n_layers

    # Phase 2 optimizer also covers 100% of M.6.1 params cleanly
    opt_p2 = build_phase2_optimizer(pol, lr=2e-5, weight_decay=wd)
    p2_ids = set().union(*[{id(p) for p in g["params"]} for g in opt_p2.param_groups])
    assert p2_ids == {id(p) for p in pol.parameters() if p.requires_grad}

    # 3. M.6.0 -> M.6.1 warm-start via `init_from` + real Phase 1 step + strict mismatch rejection
    if size_name == "small":
        torch.manual_seed(6701)
        m60_pol = M6Policy(M6Config(size="small", selective_graph=False)).eval()
        m60_ckpt = tmp_path / "m60_actor.pt"
        save_deploy_checkpoint(m60_pol, m60_ckpt, checkpoint_step=10)

        cfg_ws = M6TrainConfig(
            size="small", selective_graph=True, out_dir=str(tmp_path / "m61_warmstart"), seed=6702,
            device="cpu", bf16=False, grad_ckpt=False, stage="phase1", init_from=str(m60_ckpt),
            phase1_iters=1, phase1_batch_size=2, episode_steps=8, max_prehistory=0,
            updates_per_iter=1, update_micro_batch=2, aux_coef=0.0, oracle_horizon=16,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        tr_ws = M6Trainer(
            cfg_ws,
            ticket_sampler=lambda i, _tc: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
        )
        assert tr_ws.m6_cfg.selective_graph is True
        # Backbone weights match M.6.0 exactly; EMA matches policy identically including fresh M.6.1 params!
        for k, v in m60_pol.state_dict().items():
            assert torch.equal(tr_ws.policy.state_dict()[k], v)
        for k, v in tr_ws.policy.state_dict().items():
            assert torch.equal(tr_ws.ema_policy.state_dict()[k], v)

        # Real Phase 1 collect + update updates M.6.1 params cleanly with finite loss & grad norm
        sel_before = {
            k: v.detach().clone()
            for k, v in tr_ws.policy.state_dict().items()
            if any(tok in k for tok in sel_tokens)
        }
        traj, _ = tr_ws.phase1_collect(1, p_student=0.0)
        tr_ws.recent_ring.append(traj)
        upd = tr_ws.phase1_update(lr_now=3e-4)
        assert math.isfinite(upd["loss_pi"]) and math.isfinite(upd["grad_norm"]) and upd["grad_norm"] > 0.0
        assert sum(float((tr_ws.policy.state_dict()[k] - v0).abs().sum().item()) for k, v0 in sel_before.items()) > 0.0

        # Strict rejection: loading an M.6.1 checkpoint into selective_graph=False MUST fail
        m61_ckpt = tmp_path / "m61_actor.pt"
        save_deploy_checkpoint(tr_ws.ema_policy, m61_ckpt, checkpoint_step=1)
        cfg_bad = M6TrainConfig(
            size="small", selective_graph=False, out_dir=str(tmp_path / "m60_bad"), seed=6703,
            device="cpu", bf16=False, stage="phase1", init_from=str(m61_ckpt),
            phase1_iters=1, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        with pytest.raises(RuntimeError):
            M6Trainer(cfg_bad)


def test_phase1_omni_wcl_whole_unit_uncompressed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `omni_wcl_whole_unit` & `omni_wcl_tanh_cap`: default bit-identity and `3b` routing across p_stu=0.0 & 0.70."""
    from tests.test_m6_omni_wcl_outer_pi import _build_hetero_wired_8u, _tiny_omni, _wired_ticket

    # 1. CLI & validation
    ap = build_arg_parser()
    cfg0 = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg0.omni_wcl_outer_pi is False and cfg0.omni_wcl_whole_unit is False and cfg0.omni_wcl_tanh_cap == pytest.approx(0.35)
    cfg3b = build_m6_train_config_from_args(ap.parse_args(["--omni-wcl-whole-unit", "--omni-wcl-tanh-cap", "0.0"]))
    assert cfg3b.omni_wcl_outer_pi is True and cfg3b.omni_wcl_whole_unit is True and cfg3b.omni_wcl_tanh_cap == 0.0
    with pytest.raises(ValueError, match="omni_wcl_tanh_cap"):
        M6TrainConfig(omni_wcl_tanh_cap=-0.1)

    omni = _tiny_omni(8301)
    tkt = _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=8)

    def _mk_cfg(name: str, **kw: Any) -> M6TrainConfig:
        base: dict[str, Any] = dict(
            size="small", out_dir=str(tmp_path / name), seed=7301, device="cpu", bf16=False, grad_ckpt=False,
            stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>",
            aux_coef=0.25, exec_noise_std=0.0, exec_noise_prob=0.0,
            phase1_iters=1, phase1_batch_size=8, episode_steps=8, max_prehistory=40,
            updates_per_iter=1, update_micro_batch=8, oracle_horizon=32,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        base.update(kw)
        return M6TrainConfig(**base)

    # 2. Default (omni_wcl_outer_pi=True, whole_unit=False, tanh_cap=0.35) bit-identical + 3b routing on p_stu=0.0 & 0.70
    for p_stu in (0.0, 0.70):
        tr_def = M6Trainer(
            _mk_cfg(f"def_{p_stu}", omni_wcl_outer_pi=True),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        tr_exp = M6Trainer(
            _mk_cfg(f"exp_{p_stu}", omni_wcl_outer_pi=True, omni_wcl_whole_unit=False, omni_wcl_tanh_cap=0.35),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        tr_pure = M6Trainer(
            _mk_cfg(f"pure_{p_stu}", omni_wcl_outer_pi=False),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        tr_3b = M6Trainer(
            _mk_cfg(f"3b_{p_stu}", omni_wcl_whole_unit=True, omni_wcl_tanh_cap=0.0),
            ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_hetero_wired_8u, phase1_teacher_policy=omni,
        )
        traj_def, _ = tr_def.phase1_collect(1, p_student=p_stu)
        traj_exp, _ = tr_exp.phase1_collect(1, p_student=p_stu)
        traj_pure, _ = tr_pure.phase1_collect(1, p_student=p_stu)
        traj_3b, _ = tr_3b.phase1_collect(1, p_student=p_stu)

        for k in ("oracle_a_can", "action_mask", "dir_known", "aux_trusted_mask"):
            assert torch.equal(traj_def[k], traj_exp[k]), f"Default backward-compat mismatch on {k}"

        # Non-outer_pi_sp units (4..7) untouched on OmniPlan
        assert torch.equal(traj_3b["oracle_a_can"][4:], traj_pure["oracle_a_can"][4:])
        assert torch.equal(traj_3b["action_mask"][4:], traj_pure["action_mask"][4:])

        # Mixed units (0..3): MV 0 (outer_pi_sp) & MV 2 (direct/built_in_sp) uncompressed > 0.35 & routed to WCL,
        # MV 1 (untrusted outer_pi_sp) exact 0.0 Hold, and stu_idx co-located MV 2 NOT overwritten by OmniPlan!
        assert float(traj_def["oracle_a_can"][:4, :, 0].abs().max().item()) <= 0.35 + 1e-6
        assert float(traj_3b["oracle_a_can"][:4, :, 0].abs().max().item()) > 0.50
        assert float(traj_3b["oracle_a_can"][:4, :, 2].abs().max().item()) > 0.50
        assert float(traj_3b["oracle_a_can"][:4, :, 1].abs().max().item()) == 0.0
        assert bool(traj_3b["action_mask"][:4].all().item())
        for u_m in range(4):
            assert not torch.allclose(traj_3b["oracle_a_can"][u_m, :, 2], traj_pure["oracle_a_can"][u_m, :, 2])











