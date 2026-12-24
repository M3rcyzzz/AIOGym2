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

from aio.m5_search.engine import SearchDistillConfig, SearchTicket, build_batch_for_search_ticket
from aio.m5_search.teacher_bank import compute_outer_pi_sp_mask
from aio.m6 import (
    AIOM6PublicController,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    extract_m6_step_features,
    load_m6_controller,
)
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _compute_rloo_returns_and_advantages,
    _expand_obs_tracker,
    build_m6_optimizer,
    build_phase2_optimizer,
    phase1_lr_at,
    phase1_student_prob,
    resolve_micro_batch,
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
    assert cfg.size == "flagship"
    assert cfg.stage == "all"
    assert cfg.phase1_iters == 200
    assert cfg.phase2_iters == 160
    assert cfg.planned_total_steps == 360
    assert math.isclose(cfg.phase1_lr, 1.5e-4, rel_tol=1e-9)
    assert math.isclose(cfg.muon_lr_mult, 1.5, rel_tol=1e-9)
    assert math.isclose(cfg.aux_coef, 0.08, rel_tol=1e-9)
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
    assert math.isclose(phase1_lr_at(1, 200, 1.5e-4, 10), 1.5e-5, rel_tol=1e-9)
    assert math.isclose(phase1_lr_at(10, 200, 1.5e-4, 10), 1.5e-4, rel_tol=1e-9)
    assert math.isclose(phase1_lr_at(200, 200, 1.5e-4, 10), 1.5e-4 * 0.15, rel_tol=1e-9)
    assert cfg.eval_every == 25
    assert cfg.full_eval_steps == (50, 120, 200, 280, 360)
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
            "--aux-coef", "0.25",
            "--phase2-iters", "40",
            "--phase2-lr", "3e-5",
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
    assert math.isclose(cfg_ov.aux_coef, 0.25, rel_tol=1e-9)
    assert cfg_ov.phase2_iters == 40
    assert math.isclose(cfg_ov.phase2_lr, 3e-5, rel_tol=1e-9)
    assert cfg_ov.planned_total_steps == 50
    assert cfg_ov.phase1_batch_size == 32
    assert cfg_ov.updates_per_iter == 3
    assert cfg_ov.update_micro_batch == 8
    assert cfg_ov.eval_every == 10
    assert cfg_ov.full_eval_steps == (25, 50)
    assert cfg_ov.env_workers == 0
    assert cfg_ov.resume == ""


# ==============================================================================
# 2. `build_m6_optimizer` 4-Group MuonAdamW & μP Readout Partitioning
# ==============================================================================
@pytest.mark.parametrize("size_name", ["small", "flagship"])
def test_build_m6_optimizer_four_disjoint_groups_and_up_readout_scaling(size_name: str) -> None:
    cfg = M6Config(size=size_name)
    with torch.device("meta" if size_name == "flagship" else "cpu"):
        pol = M6Policy(cfg)
        aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge)

    base_lr = 1.5e-4
    muon_mult = 1.5
    exp_readout_mult = min(1.0, 256.0 / float(cfg.d_ch))

    opt = build_m6_optimizer(pol, aux, lr=base_lr, muon_lr_mult=muon_mult, weight_decay=1e-2)
    assert isinstance(opt, MuonAdamW)
    assert len(opt.param_groups) == 4

    g_muon, g_adam_wd, g_adam_nowd, g_readout = opt.param_groups
    assert g_muon["kind"] == "muon"
    assert g_muon["lr"] == pytest.approx(base_lr * muon_mult)
    assert g_muon["lr_mult"] == pytest.approx(muon_mult)
    assert g_muon["weight_decay"] == pytest.approx(1e-2)

    assert g_adam_wd["kind"] == "adamw" and g_adam_wd["weight_decay"] == pytest.approx(1e-2)
    assert g_adam_wd["lr_mult"] == pytest.approx(1.0)
    assert g_adam_nowd["kind"] == "adamw" and g_adam_nowd["weight_decay"] == pytest.approx(0.0)
    assert g_adam_nowd["lr_mult"] == pytest.approx(1.0)

    assert g_readout["kind"] == "adamw" and g_readout["weight_decay"] == pytest.approx(0.0)
    assert g_readout["lr_mult"] == pytest.approx(exp_readout_mult)
    assert g_readout["lr"] == pytest.approx(base_lr * exp_readout_mult)
    if size_name == "flagship":
        assert g_readout["lr_mult"] == pytest.approx(256.0 / float(cfg.d_ch))

    # Disjointness & 100% coverage of trainable parameters across all 4 groups
    id_sets = [{id(p) for p in g["params"]} for g in opt.param_groups]
    ids_muon, ids_awd, ids_anowd, ids_readout = id_sets
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert id_sets[i].isdisjoint(id_sets[j])

    all_trainable = {id(p) for p in list(pol.parameters()) + list(aux.parameters()) if p.requires_grad}
    assert (ids_muon | ids_awd | ids_anowd | ids_readout) == all_trainable

    # ZERO aux params, ZERO 1D params, ZERO readout/proj/role/gru params in Muon!
    aux_ids = {id(p) for p in aux.parameters()}
    assert ids_muon.isdisjoint(aux_ids)
    assert ids_readout.isdisjoint(aux_ids)
    for name, p in pol.named_parameters():
        if id(p) in ids_muon:
            assert p.ndim == 2 and min(p.shape) >= 16
            assert not name.startswith(("mu_head", "log_std_head", "cv_proj", "mv_proj", "role", "gru"))
        if name.startswith(("mu_head", "log_std_head")):
            assert id(p) in ids_readout, f"Readout param {name} must be in dedicated μP readout group"
        elif p.ndim < 2:
            assert id(p) in ids_anowd, f"1D param {name} must be in AdamW wd=0 group"
    for p in aux.parameters():
        assert id(p) in (ids_awd if p.ndim >= 2 else ids_anowd)

    # Phase 2 AdamW optimizer MUST apply the same exact μP readout width scaling and 100% coverage
    p2_lr = 2e-5
    opt_p2 = build_phase2_optimizer(pol, lr=p2_lr, weight_decay=1e-2)
    assert len(opt_p2.param_groups) == 3
    p2_wd, p2_nowd, p2_readout = opt_p2.param_groups
    assert p2_readout["weight_decay"] == pytest.approx(0.0)
    assert p2_readout["lr_mult"] == pytest.approx(exp_readout_mult)
    assert p2_readout["lr"] == pytest.approx(p2_lr * exp_readout_mult)
    p2_sets = [{id(p) for p in g["params"]} for g in opt_p2.param_groups]
    assert p2_sets[0].isdisjoint(p2_sets[1]) and p2_sets[0].isdisjoint(p2_sets[2]) and p2_sets[1].isdisjoint(p2_sets[2])
    assert (p2_sets[0] | p2_sets[1] | p2_sets[2]) == {id(p) for p in pol.parameters() if p.requires_grad}
    for name, p in pol.named_parameters():
        if name.startswith(("mu_head", "log_std_head")):
            assert id(p) in p2_sets[2]


# ==============================================================================
# 3. Smooth DAgger Schedule, RLOO Math & Phase 1 Art. 3 / Outer-PI Mask Gates
# ==============================================================================
def test_smooth_dagger_schedule_and_rloo_math() -> None:
    for s in range(1, 11):
        assert phase1_student_prob(s) == 0.0
    assert math.isclose(phase1_student_prob(11), 0.75 * 1.0 / 50.0, rel_tol=1e-9)
    assert phase1_student_prob(12) == 0.0  # every 4th step forces fresh pure Oracle
    assert math.isclose(phase1_student_prob(35), 0.75 * 25.0 / 50.0, rel_tol=1e-9)
    assert math.isclose(phase1_student_prob(61), 0.75, rel_tol=1e-9)
    assert phase1_student_prob(64) == 0.0
    assert math.isclose(phase1_student_prob(199), 0.75, rel_tol=1e-9)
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

    # A. Blind ticket (`prior_mode == "none"`): action_mask ALL False, aux physics still trains cleanly!
    trainer_blind = M6Trainer(
        cfg,
        ticket_sampler=lambda idx, _tc: _fast_linear_ticket(idx, prior_mode="none", prehistory_steps=0, batch_size=2),
    )
    traj_b, stats_b = trainer_blind.phase1_collect(1, p_student=0.0)
    assert not bool(traj_b["action_mask"].any().item()), "Blind ticket MUST mask out 100% of direct Oracle actions"
    trainer_blind.recent_ring.append(traj_b)
    upd_b = trainer_blind.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd_b["loss_total"]) and upd_b["loss_aux"] > 0.0 and upd_b["loss_pi"] == 0.0
    assert math.isfinite(upd_b["mu_abs_max"]) and upd_b["mu_abs_max"] >= 0.0
    assert upd_b["grad_norm"] > 0.0 and math.isfinite(upd_b["grad_norm"])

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
    assert not bool(traj_w["action_mask"][opi_mask[:, None, :].expand_as(traj_w["action_mask"])].any().item())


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
            prehistory_steps=4,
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
            phase2_prefix_choices=(4,),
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
    p2_ro_mult = min(1.0, 256.0 / float(t3.m6_cfg.d_ch))
    assert t3.optimizer.param_groups[2]["lr"] == pytest.approx(res3["last_metrics"]["lr"] * p2_ro_mult)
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
    assert item["label"] == "AIO M.6.7M · seed 6001"
    assert item["label_zh"] == "AIO M.6.7M · 种子 6001"
    assert item["total"] == 4 and item["rows"] == 4
    assert item["bench_score"] == expected_capped
    assert item["bench_score_mode"] == "full_720"
    json.dumps(item, allow_nan=False)
