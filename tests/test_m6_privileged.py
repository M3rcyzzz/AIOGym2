"""Tests for AIO M.6 Training-Only Privileged Routes:
  - Route 1: Asymmetric Actor-Critic PPO/GAE (`M6PrivilegedCritic`, `compute_gae_advantages`, `--phase2-algo aac`)
  - Route 2: RMA Privileged Neural Teacher (`M6PrivTeacher`, `train_m6_priv_teacher.py`, `M6LatentAlignHead`, `--phase1-teacher priv_teacher`)
  - Strict Zero-Leakage Deploy Guarantees (Constitution Article 2)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.controller import AIOM6PublicController
from aio.m6.model import CF_M6, MF_M6, M6Config, M6Policy, load_deploy_checkpoint
from aio.m6.privileged import (
    M6LatentAlignHead,
    M6PrivBackbone,
    M6PrivConfig,
    M6PrivTeacher,
    M6PrivilegedCritic,
    PRIV_TEACHER_ARCH,
    P_CV_DIM,
    P_EDGE_DIM,
    P_MV_DIM,
    compute_gae_advantages,
    compute_rma_latent_align_loss,
    load_priv_teacher_checkpoint,
    save_priv_teacher_checkpoint,
    symexp_safe,
)
from aio.m6.trainer import M6TrainConfig, M6Trainer, build_m6_optimizer
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.dense_apc import symlog
from hflash.core.step import observe as hflash_observe, reset as hflash_reset
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from scripts.train_m6_priv_teacher import (
    _build_stage_a_pi_optimizer,
    _collect_stage_a,
    _collect_stage_b,
    _stage_a_student_prob,
    _stationary_discounted_returns,
    build_arg_parser as build_teacher_arg_parser,
    eval_priv_teacher_dev,
    train_priv_teacher,
)


def _tiny_linear_ticket(idx: int, *, prehistory: int = 4, prior_mode: str = "full", batch_size: int = 3) -> SearchTicket:
    return SearchTicket(
        iter_idx=9000 + int(idx),
        domain="hflash_linear",
        domain_draw_idx=int(idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory),
        prehistory_mode="policy",
        quiet=False,
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=71_000_001 + int(idx),
        wo_seed=71_100_001 + int(idx),
        search_seed=71_200_001 + int(idx),
    )


def _make_random_priv_inputs(B: int, T: int, C: int, M: int, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    cv_mask = torch.ones((B, T, C), dtype=torch.float32)
    mv_mask = torch.ones((B, T, M), dtype=torch.float32)
    if C >= 4:
        cv_mask[:, :, -1] = 0.0
    if M >= 3:
        mv_mask[:, :, -1] = 0.0
    pm = cv_mask[:, :, :, None] * mv_mask[:, :, None, :]
    cv_feat = torch.randn((B, T, C, CF_M6), generator=g) * cv_mask[..., None]
    mv_feat = torch.randn((B, T, M, MF_M6), generator=g) * mv_mask[..., None]
    pair_prior = torch.randn((B, T, C, M, 3), generator=g) * pm[..., None]
    priv_cv = torch.randn((B, T, C, P_CV_DIM), generator=g) * cv_mask[..., None]
    priv_mv = torch.randn((B, T, M, P_MV_DIM), generator=g) * mv_mask[..., None]
    priv_edge = torch.randn((B, T, C, M, P_EDGE_DIM), generator=g) * pm[..., None]
    s_sign = torch.where(torch.randn((B, T, M), generator=g) >= 0.0, 1.0, -1.0) * mv_mask
    return cv_feat, mv_feat, pair_prior, priv_cv, priv_mv, priv_edge, cv_mask, mv_mask, s_sign


# ==============================================================================
# 1. M6PrivBackbone / Critic / Teacher: Seq==Step Parity & Variable Shapes
# ==============================================================================
@pytest.mark.parametrize("shape", [(12, 5), (24, 10), (48, 20)])
def test_priv_backbone_seq_step_parity_and_variable_shapes(shape: tuple[int, int]) -> None:
    C, M = shape
    B, T = 2, 6
    torch.manual_seed(123)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=2, n_heads=4, d_z=32, d_z_edge=16)
    bb = M6PrivBackbone(cfg).eval()
    # Non-zero gru_out weight so recurrent GRU parity is rigorously exercised!
    with torch.no_grad():
        bb.gru_out.weight.normal_(std=0.1)

    cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, _ = _make_random_priv_inputs(B, T, C, M, seed=C * 100 + M)
    with torch.no_grad():
        seq_out = bb.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm)
        st = None
        h_cv_steps, h_mv_steps, z_cv_steps, z_mv_steps, z_e_steps = [], [], [], [], []
        for t in range(T):
            so = bb.step(cv_f[:, t], mv_f[:, t], pp[:, t], p_cv[:, t], p_mv[:, t], p_e[:, t], cm[:, t], mm[:, t], st)
            st = so["state"]
            h_cv_steps.append(so["h_cv"])
            h_mv_steps.append(so["h_mv"])
            z_cv_steps.append(so["z_cv"])
            z_mv_steps.append(so["z_mv"])
            z_e_steps.append(so["z_edge"])

    assert (seq_out["h_cv"] - torch.stack(h_cv_steps, dim=1)).abs().max().item() < 1e-4
    assert (seq_out["h_mv"] - torch.stack(h_mv_steps, dim=1)).abs().max().item() < 1e-4
    assert (seq_out["z_cv"] - torch.stack(z_cv_steps, dim=1)).abs().max().item() < 1e-4
    assert (seq_out["z_mv"] - torch.stack(z_mv_steps, dim=1)).abs().max().item() < 1e-4
    assert (seq_out["z_edge"] - torch.stack(z_e_steps, dim=1)).abs().max().item() < 1e-4
    assert st is not None
    assert (seq_out["state"].gru_h - st.gru_h).abs().max().item() < 1e-4
    # Masked padding nodes must stay strictly zero
    assert seq_out["h_cv"][:, :, -1].abs().max().item() == 0.0
    assert seq_out["h_mv"][:, :, -1].abs().max().item() == 0.0


def test_critic_zero_init_and_teacher_seq_step_parity_and_param_budgets() -> None:
    # Default param budgets (~3M critic, ~10M teacher)
    with torch.device("meta"):
        c_params = sum(p.numel() for p in M6PrivilegedCritic().parameters())
        t_params = sum(p.numel() for p in M6PrivTeacher().parameters())
    assert 2_000_000 <= c_params <= 4_000_000, f"Unexpected critic params: {c_params:,}"
    assert 8_000_000 <= t_params <= 12_500_000, f"Unexpected teacher params: {t_params:,}"

    torch.manual_seed(77)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=2, n_heads=4, d_z=32, d_z_edge=16)
    critic = M6PrivilegedCritic(cfg).eval()
    teacher = M6PrivTeacher(cfg).eval()
    cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss = _make_random_priv_inputs(2, 5, 12, 5, seed=77)
    with torch.no_grad():
        # Zero-init critic output == 0.0 cleanly
        vc0 = critic.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm)["v_sym"]
        assert torch.isfinite(vc0).all() and (vc0.mean() + 3.0).abs().item() < 1.5, f"Expected finite symlog-centered init near -3.0, got {vc0}"

        # Teacher seq == step parity with non-zero weights
        teacher.backbone.gru_out.weight.normal_(std=0.1)
        teacher.value_head.mlp[-1].weight.normal_(std=0.05)
        seq_t = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss)
        st = None
        mu_l, v_l, zc_l = [], [], []
        for t in range(5):
            so = teacher.step(cv_f[:, t], mv_f[:, t], pp[:, t], p_cv[:, t], p_mv[:, t], p_e[:, t], cm[:, t], mm[:, t], ss[:, t], st)
            st = so["state"]
            mu_l.append(so["mu_phys"])
            v_l.append(so["v_sym"])
            zc_l.append(so["z_cv"])
    assert (seq_t["mu_phys"] - torch.stack(mu_l, dim=1)).abs().max().item() < 1e-4
    assert (seq_t["v_sym"] - torch.stack(v_l, dim=1)).abs().max().item() < 1e-4
    assert (seq_t["z_cv"] - torch.stack(zc_l, dim=1)).abs().max().item() < 1e-4


# ==============================================================================
# 2. compute_gae_advantages Exact Math, Scale Invariance & Dead-Tick Masking
# ==============================================================================
def test_compute_gae_advantages_exact_math_terminal_scale_invariance_and_dead_mask() -> None:
    # 2a. symexp_safe exact inverse of symlog & bounded clamping
    vals = torch.tensor([-1e5, -25.0, -1.5, 0.0, 1.5, 25.0, 1e5], dtype=torch.float32)
    assert torch.allclose(symexp_safe(symlog(vals)), vals, rtol=1e-4, atol=1e-4)
    assert symexp_safe(torch.tensor([100.0, -100.0])).abs().max().item() <= 1.25e6

    # 2b. Exact hand-verified recursion with alive_end=True vs alive_end=False
    gamma, lam = 0.9, 0.8
    costs = torch.tensor([[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]], dtype=torch.float32)
    alive_pre = torch.tensor([[True, True, True], [True, True, False]])
    v_real = torch.tensor([[-20.0, -15.0, -10.0], [-20.0, -15.0, -10.0]], dtype=torch.float32)
    v_boot_real = torch.tensor([-8.0, -8.0], dtype=torch.float32)
    alive_end = torch.tensor([True, False])

    ret_sym, adv_norm, ret_real = compute_gae_advantages(
        costs, alive_pre, symlog(v_real), symlog(v_boot_real), alive_end=alive_end, gamma=gamma, gae_lambda=lam
    )
    # Row 0 (alive_end=True):
    d2 = -6.0 + gamma * (-8.0) - (-10.0)
    g2 = d2
    d1 = -4.0 + gamma * (-10.0) - (-15.0)
    g1 = d1 + gamma * lam * g2
    d0 = -2.0 + gamma * (-15.0) - (-20.0)
    g0 = d0 + gamma * lam * g1
    assert torch.allclose(ret_real[0], torch.tensor([g0 - 20.0, g1 - 15.0, g2 - 10.0]), atol=1e-4)
    assert torch.allclose(ret_sym[0], symlog(ret_real[0]), atol=1e-5)
    # Row 1 (alive_end=False -> bootstrap zeroed at t=H-1):
    d2_b = -6.0 + 0.0 - (-10.0)
    assert math.isclose(float(ret_real[1, 2].item()), d2_b - 10.0, abs_tol=1e-4)
    # Dead tick must have EXACT zero advantage!
    assert float(adv_norm[1, 2].item()) == 0.0

    # 2c. Exact initial-state scale invariance under 100x cost+value rescaling (both uniform and per-unit!)
    costs_base = torch.tensor([[1.0, 3.0, 2.0, 5.0], [2.0, 1.0, 4.0, 3.0]], dtype=torch.float32)
    v_base = torch.tensor([[-25.0, -22.0, -18.0, -14.0], [-30.0, -26.0, -21.0, -16.0]], dtype=torch.float32)
    vb_base = torch.tensor([-11.0, -12.0], dtype=torch.float32)
    ap_all = torch.ones((2, 4), dtype=torch.bool)
    ae_all = torch.ones((2,), dtype=torch.bool)

    _, adv_1x, _ = compute_gae_advantages(costs_base, ap_all, symlog(v_base), symlog(vb_base), alive_end=ae_all, gamma=0.95, gae_lambda=0.95)
    # Rescale BOTH units by 100x
    _, adv_100x, _ = compute_gae_advantages(
        costs_base * 100.0, ap_all, symlog(v_base * 100.0), symlog(vb_base * 100.0), alive_end=ae_all, gamma=0.95, gae_lambda=0.95
    )
    assert torch.allclose(adv_1x, adv_100x, atol=1e-4)
    # Heterogeneous 100x rescaling on unit 1 ONLY -> relative advantages remain identical!
    s_het = torch.tensor([[1.0], [100.0]])
    _, adv_het, _ = compute_gae_advantages(
        costs_base * s_het, ap_all, symlog(v_base * s_het), symlog(vb_base * s_het[:, 0]), alive_end=ae_all, gamma=0.95, gae_lambda=0.95
    )
    assert torch.allclose(adv_1x, adv_het, atol=1e-4)


# ==============================================================================
# 3. M6PrivTeacher Checkpoint Save/Load & Strict Deploy Rejection
# ==============================================================================
def test_priv_teacher_checkpoint_roundtrip_and_deploy_rejection(tmp_path: Path) -> None:
    torch.manual_seed(9)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=2, n_heads=4, d_z=32, d_z_edge=16)
    teacher = M6PrivTeacher(cfg).eval()
    ckpt_p = tmp_path / "priv_teacher.pt"
    save_priv_teacher_checkpoint(teacher, ckpt_p, step=12, meta={"stage": "stage_b"})

    loaded, info = load_priv_teacher_checkpoint(ckpt_p, device="cpu")
    assert info["arch"] == PRIV_TEACHER_ARCH
    assert info["step"] == 12
    cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss = _make_random_priv_inputs(2, 4, 12, 5, seed=9)
    with torch.no_grad():
        o1 = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss)
        o2 = loaded.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss)
    assert torch.allclose(o1["a_can"], o2["a_can"], atol=1e-6)
    assert torch.allclose(o1["z_cv"], o2["z_cv"], atol=1e-6)

    # Constitutional Article 2: load_deploy_checkpoint MUST reject M6PrivTeacher checkpoints!
    with pytest.raises(ValueError, match="privileged"):
        load_deploy_checkpoint(ckpt_p, device="cpu")


# ==============================================================================
# 4. Route 1 (`--phase2-algo aac`): Warmup Freeze, Post-Warmup Grads, Resume, Deploy
# ==============================================================================
def test_route1_aac_config_cli_warmup_post_warmup_resume_and_clean_deploy(tmp_path: Path) -> None:
    # 4a. Validation & CLI defaults/overrides
    cfg_def = M6TrainConfig()
    assert cfg_def.phase2_algo == "rloo"
    assert cfg_def.phase1_teacher == "oracle"
    assert cfg_def.rma_align_coef == 0.0

    with pytest.raises(ValueError, match="phase2_anchor_fork"):
        M6TrainConfig(phase2_algo="aac", phase2_anchor_fork=True)
    with pytest.raises(ValueError, match="phase2_algo"):
        M6TrainConfig(phase2_algo="bad")  # type: ignore[arg-type]

    ap = build_arg_parser()
    cfg_cli = build_m6_train_config_from_args(
        ap.parse_args([
            "--stage", "phase2", "--size", "small", "--phase2-algo", "aac",
            "--phase2-gae-lambda", "0.92", "--phase2-critic-lr", "5e-4",
            "--phase2-critic-coef", "0.4", "--phase2-critic-warmup", "5",
            "--phase2-critic-epochs", "2", "--phase2-critic-d", "128",
            "--phase2-critic-layers", "2", "--phase2-groups", "1",
        ])
    )
    assert cfg_cli.phase2_algo == "aac"
    assert cfg_cli.phase2_gae_lambda == pytest.approx(0.92)
    assert cfg_cli.phase2_critic_lr == pytest.approx(5e-4)
    assert cfg_cli.phase2_critic_warmup == 5
    assert cfg_cli.phase2_critic_d == 128 and cfg_cli.phase2_critic_layers == 2

    # 4b. CPU End-to-End: Step 1 (warmup) -> actor bit-identical, critic moves; Step 2 (post-warmup) -> both move!
    out_dir = tmp_path / "aac_run"
    cfg = M6TrainConfig(
        size="small", out_dir=str(out_dir), seed=6301, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_algo="aac", phase2_iters=3, phase2_groups=1,
        phase2_lr=1e-3, phase2_critic_lr=1e-3, phase2_critic_warmup=1, phase2_critic_epochs=2,
        phase2_critic_d=64, phase2_critic_layers=1, phase2_ppo_epochs=1,
        phase2_batch_units=2, phase2_horizon=8, phase2_prefix_choices=(4,),
        eval_every=0, full_eval_steps=(), save_every=1, env_workers=0, resume="AUTO", stop_after=2,
    )
    tkt_fn = lambda i, _c: _tiny_linear_ticket(i, prehistory=4, batch_size=2)
    trainer = M6Trainer(cfg, phase2_ticket_sampler=tkt_fn)
    assert trainer.priv_critic is not None and trainer.critic_optimizer is not None

    actor_w0 = {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}
    ema_w0 = {k: v.detach().clone() for k, v in trainer.ema_policy.state_dict().items()}
    critic_w0 = {k: v.detach().clone() for k, v in trainer.priv_critic.state_dict().items()}

    # Manually test step 0 (warmup: p2_idx=0 < warmup=1)
    roll0, cs0 = trainer.phase2_collect_aac(0)
    us0 = trainer.phase2_update_aac(roll0, 1e-3, p2_idx=0)
    assert us0["critic_warmup"] is True
    assert us0["loss_ppo"] == 0.0 and us0["kl_ema"] == 0.0
    assert math.isfinite(us0["value_loss"]) and math.isfinite(us0["explained_var"])
    # Actor & EMA weights MUST be bit-identical during critic warmup!
    for k, v0 in actor_w0.items():
        assert torch.equal(trainer.policy.state_dict()[k], v0), f"Actor weight {k} changed during critic warmup!"
    for k, v0 in ema_w0.items():
        assert torch.equal(trainer.ema_policy.state_dict()[k], v0), f"EMA weight {k} changed during critic warmup!"
    # Critic weights MUST have updated!
    critic_delta_0 = sum((trainer.priv_critic.state_dict()[k] - v0).abs().sum().item() for k, v0 in critic_w0.items())
    assert critic_delta_0 > 0.0

    # Run full train() loop to step 2 (step 1 warmup + step 2 post-warmup)
    trainer2 = M6Trainer(cfg, phase2_ticket_sampler=tkt_fn)
    a_init = {k: v.detach().clone() for k, v in trainer2.policy.state_dict().items()}
    s2 = trainer2.train()
    assert s2["completed_step"] == 2
    a_after_2 = {k: v.detach().clone() for k, v in trainer2.policy.state_dict().items()}
    actor_delta_2 = sum((a_after_2[k] - a_init[k]).abs().sum().item() for k in a_init)
    assert actor_delta_2 > 0.0, "Post-warmup AAC step did not update actor weights!"

    # Verify strict finite JSON metrics (allow_nan=False) with warmup -> post-warmup rows
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["critic_warmup"] is True and rows[1]["critic_warmup"] is False
    for r in rows:
        assert r["phase2_algo"] == "aac"
        assert math.isfinite(r["value_loss"]) and math.isfinite(r["explained_var"])

    # 4c. --resume AUTO round-trip restores critic + critic_optimizer cleanly and runs step 3!
    cfg_res = M6TrainConfig(**{**cfg.to_dict(), "stop_after": 3, "eval_suites": cfg.eval_suites, "full_eval_steps": (), "phase2_prefix_choices": (4,)})
    trainer_res = M6Trainer(cfg_res, phase2_ticket_sampler=tkt_fn)
    s3 = trainer_res.train()
    assert s3["completed_step"] == 3
    assert trainer_res.priv_critic is not None
    assert len(trainer_res.critic_optimizer.state) > 0  # optimizer state restored & stepped

    # 4d. Zero-leakage deploy check: actor.pt & best_actor.pt load cleanly into AIOM6PublicController!
    for ck_name in ("actor.pt", "best_actor.pt"):
        pol, meta = load_deploy_checkpoint(out_dir / ck_name, device="cpu")
        assert isinstance(pol, M6Policy)
        assert not any("critic" in k.lower() or "privileged" in k.lower() for k in pol.state_dict())
        ctl = AIOM6PublicController(pol, device="cpu", units="normalized")
        b_test, st_test, _ = build_batch_for_search_ticket(_tiny_linear_ticket(99, prehistory=0, batch_size=1), steps=4, device="cpu")
        ctl.reset()
        act = ctl.act(hflash_observe(b_test, st_test, 0, units="normalized"))
        assert act.shape == (1, 5) and torch.isfinite(act).all()
    # last.pt contains privileged_critic_state_dict and MUST be rejected by load_deploy_checkpoint
    with pytest.raises(ValueError):
        load_deploy_checkpoint(out_dir / "last.pt", device="cpu")


# ==============================================================================
# 5. Route 2: train_m6_priv_teacher.py -> Phase 1 RMA + DAgger -> Phase 2 AAC
# ==============================================================================
def test_route2_priv_teacher_script_and_rma_phase1_to_phase2_aac_e2e(tmp_path: Path) -> None:
    # 5a. End-to-end tiny smoke of scripts/train_m6_priv_teacher.py (1 BC iter -> stop-after 1 -> resume AUTO -> 1 PPO iter)
    t_dir = tmp_path / "priv_teacher_run"
    t_ap = build_teacher_arg_parser()
    base_cli = [
        "--out", str(t_dir), "--device", "cpu", "--no-bf16",
        "--d-ch", "64", "--d-edge", "32", "--n-layers", "2", "--n-heads", "4", "--d-z", "32", "--d-z-edge", "16",
        "--bc-iters", "1", "--bc-batch-size", "2", "--bc-episode-steps", "8", "--bc-updates-per-iter", "1",
        "--oracle-horizon", "16", "--oracle-replan-every", "4",
        "--ppo-iters", "1", "--batch-units", "2", "--max-units-48", "1", "--max-units-mech", "2",
        "--horizon", "8", "--ppo-epochs", "1", "--micro-batch", "2",
        "--eval-every", "0", "--save-every", "1", "--env-workers", "0",
    ]
    t_sum1 = train_priv_teacher(t_ap.parse_args(base_cli + ["--stop-after", "1"]))
    assert t_sum1["completed_step"] == 1 and t_sum1["stage"] == "stage_a"
    t_sum = train_priv_teacher(t_ap.parse_args(base_cli + ["--resume", "AUTO"]))
    assert t_sum["completed_step"] == 2 and t_sum["stage"] == "stage_b"
    t_ckpt = Path(t_sum["last_ckpt"])
    assert t_ckpt.is_file()
    t_net, _ = load_priv_teacher_checkpoint(t_ckpt, device="cpu")
    with pytest.raises(ValueError, match="privileged"):
        load_deploy_checkpoint(t_ckpt, device="cpu")

    # Quick smoke of eval_priv_teacher_dev transparency tag
    ev_diag = eval_priv_teacher_dev(t_net, suites=("dev-linear-12x5",), steps=16, n_scale=0.125, device="cpu")
    assert ev_diag["privileged_teacher_diag_only"] is True
    assert ev_diag["deployable_public_score"] is False
    assert ev_diag["safe_pct"] is not None and math.isfinite(ev_diag["safe_pct"])

    # 5b. Route 2 Student Phase 1 (`--phase1-teacher priv_teacher --rma-align-coef 0.25`) -> Phase 2 AAC handoff!
    s_dir = tmp_path / "m6_rma_run"
    ap = build_arg_parser()
    cfg_cli = build_m6_train_config_from_args(
        ap.parse_args([
            "--stage", "all", "--size", "small", "--out", str(s_dir), "--device", "cpu", "--no-bf16", "--no-grad-ckpt",
            "--phase1-teacher", "priv_teacher", "--phase1-teacher-ckpt", str(t_ckpt),
            "--rma-align-coef", "0.25", "--aux-coef", "0.0",
            "--phase1-iters", "2", "--phase1-batch-size", "2", "--episode-steps", "8",
            "--updates-per-iter", "1", "--update-micro-batch", "2",
            "--phase2-algo", "aac", "--phase2-iters", "1", "--phase2-groups", "1",
            "--phase2-batch-units", "2", "--phase2-horizon", "8", "--phase2-prefix-choices", "4",
            "--phase2-critic-warmup", "0", "--phase2-critic-epochs", "1", "--phase2-critic-d", "64", "--phase2-critic-layers", "1",
            "--phase2-ppo-epochs", "1",
            "--eval-every", "0", "--full-eval-steps", "", "--save-every", "1", "--env-workers", "0",
        ])
    )
    assert cfg_cli.phase1_teacher == "priv_teacher" and cfg_cli.rma_align_coef == pytest.approx(0.25)

    p1_tkt = lambda i, _c: _tiny_linear_ticket(i, prehistory=4, batch_size=2)
    p2_tkt = lambda i, _c: _tiny_linear_ticket(100 + i, prehistory=4, batch_size=2)
    trainer = M6Trainer(cfg_cli, ticket_sampler=p1_tkt, phase2_ticket_sampler=p2_tkt)
    assert isinstance(trainer.phase1_teacher_net, M6PrivTeacher)
    assert isinstance(trainer.rma_align_head, M6LatentAlignHead)

    # Verify Phase 1 collect + update produces finite loss_pi & loss_rma and updates BOTH M6Policy and M6LatentAlignHead!
    pol_w0 = {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}
    rma_w0 = {k: v.detach().clone() for k, v in trainer.rma_align_head.state_dict().items()}
    traj, cs = trainer.phase1_collect(1, p_student=0.5)
    assert "rma_targets" in traj and set(traj["rma_targets"].keys()) == {"z_cv", "z_mv", "z_edge"}
    trainer.recent_ring.append(traj)
    us = trainer.phase1_update(lr_now=5e-4)
    assert math.isfinite(us["loss_pi"]) and math.isfinite(us["loss_rma"]) and us["loss_rma"] > 0.0
    pol_delta = sum((trainer.policy.state_dict()[k] - v0).abs().sum().item() for k, v0 in pol_w0.items())
    rma_delta = sum((trainer.rma_align_head.state_dict()[k] - v0).abs().sum().item() for k, v0 in rma_w0.items())
    assert pol_delta > 0.0 and rma_delta > 0.0

    # Run full Phase 1 (2 steps) -> Phase 2 AAC (1 step) via train()
    trainer_full = M6Trainer(cfg_cli, ticket_sampler=p1_tkt, phase2_ticket_sampler=p2_tkt)
    summary = trainer_full.train()
    assert summary["completed_step"] == 3 and summary["phase"] == "phase2"
    # Phase 2 MUST drop M6PrivTeacher, M6LatentAlignHead, and M6AuxPhysicsHeads!
    assert trainer_full.phase1_teacher_net is None
    assert trainer_full.rma_align_head is None
    assert trainer_full.aux_heads is None
    assert trainer_full.priv_critic is not None

    # Verify exported deploy actor.pt is 100% pure-public and runs in AIOM6PublicController
    pol_dep, _ = load_deploy_checkpoint(s_dir / "actor.pt", device="cpu")
    assert isinstance(pol_dep, M6Policy)
    ctl = AIOM6PublicController(pol_dep, device="cpu", units="normalized")
    b_t, st_t, _ = build_batch_for_search_ticket(_tiny_linear_ticket(55, prehistory=0, batch_size=1), steps=4, device="cpu")
    ctl.reset()
    a_out = ctl.act(hflash_observe(b_t, st_t, 0, units="normalized"))
    assert a_out.shape == (1, 5) and torch.isfinite(a_out).all()


def test_route2_priv_teacher_art3_blind_gate_and_aac_explore_window(tmp_path: Path) -> None:
    # Art. 3 blind gate: k_sim < 40 must have zero action label and action_mask == False on prior_mode='none'
    t_cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4, d_z=32, d_z_edge=16)
    teacher = M6PrivTeacher(t_cfg).eval()
    cfg_b = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "blind_rma"), seed=6401, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="priv_teacher", phase1_teacher_ckpt="in_memory", rma_align_coef=0.25, aux_coef=0.0,
        phase1_iters=1, phase1_batch_size=2, episode_steps=12, updates_per_iter=1, update_micro_batch=2,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
    )
    # pre=36, episode_steps=12 -> k_sim in [36..47]: ticks 0..3 (<40) masked & zero; ticks 4..11 (>=40) unmasked
    tr_b = M6Trainer(
        cfg_b,
        ticket_sampler=lambda i, _c: _tiny_linear_ticket(i, prehistory=36, prior_mode="none", batch_size=2),
        phase1_teacher_policy=teacher,
    )
    traj, _ = tr_b.phase1_collect(1, p_student=0.0)
    assert traj["oracle_a_can"][:, :4].abs().max().item() == 0.0
    assert not bool(traj["action_mask"][:, :4].any().item())
    assert bool(traj["action_mask"][:, 4:].any().item())

    # AAC with phase2_explore_window > 0 works cleanly
    cfg_ew = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "aac_ew"), seed=6402, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_algo="aac", phase2_iters=1, phase2_groups=1,
        phase2_batch_units=2, phase2_horizon=8, phase2_explore_window=4, phase2_prefix_choices=(0,),
        phase2_critic_warmup=0, phase2_critic_epochs=1, phase2_critic_d=64, phase2_critic_layers=1,
        phase2_ppo_epochs=1, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
    )
    tr_ew = M6Trainer(cfg_ew, phase2_ticket_sampler=lambda i, _c: _tiny_linear_ticket(i, prehistory=0, batch_size=2))
    roll, _ = tr_ew.phase2_collect_aac(0)
    assert "stoch_mask" in roll and int(roll["stoch_mask"].sum().item()) == 2 * 4
    us = tr_ew.phase2_update_aac(roll, 1e-4, p2_idx=0)
    assert us["critic_warmup"] is False and math.isfinite(us["loss_ppo"]) and math.isfinite(us["value_loss"])


# ==============================================================================
# 6. Route 2 Teacher Fix: detach_value Zero-Leak, MuonAdamW, Replay Ring & EV
# ==============================================================================
def test_priv_teacher_detach_value_zero_backbone_grad_and_schedule() -> None:
    torch.manual_seed(701)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=2, n_heads=4, d_z=32, d_z_edge=16)
    teacher = M6PrivTeacher(cfg).train()
    cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss = _make_random_priv_inputs(2, 5, 12, 5, seed=701)
    v_tgt = torch.randn((2, 5), dtype=torch.float32)
    a_tgt = torch.randn((2, 5, 5), dtype=torch.float32).clamp(-1.0, 1.0)

    # 1. forward_seq(..., detach_value=True): numerically identical outputs, EXACT zero l_val grad to backbone/mu_head
    out_att = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss, detach_value=False)
    out_det = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss, detach_value=True)
    for k in ("a_can", "mu_phys", "v_sym", "z_cv", "z_mv", "z_edge"):
        assert torch.allclose(out_att[k], out_det[k], atol=1e-6)

    teacher.zero_grad(set_to_none=True)
    (0.5 * (out_det["v_sym"] - v_tgt).square().mean()).backward()
    for name, p in teacher.named_parameters():
        if not name.startswith("value_head."):
            assert p.grad is None, f"detach_value=True leaked value gradient into {name}"
    v_grad_sum = sum(float(p.grad.abs().sum().item()) for p in teacher.value_head.parameters() if p.grad is not None)
    assert v_grad_sum > 0.0 and math.isfinite(v_grad_sum)

    # step(..., detach_value=True) has the same zero-leak guarantee
    teacher.zero_grad(set_to_none=True)
    so_det = teacher.step(cv_f[:, 0], mv_f[:, 0], pp[:, 0], p_cv[:, 0], p_mv[:, 0], p_e[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], detach_value=True)
    (0.5 * (so_det["v_sym"] - v_tgt[:, 0]).square().mean()).backward()
    for name, p in teacher.named_parameters():
        if not name.startswith("value_head."):
            assert p.grad is None, f"step(detach_value=True) leaked value gradient into {name}"
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in teacher.value_head.parameters())

    # Contrast: default detach_value=False DOES backprop l_val into backbone
    teacher.zero_grad(set_to_none=True)
    out_def = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss)
    (0.5 * (out_def["v_sym"] - v_tgt).square().mean()).backward()
    bb_grad_def = sum(float(p.grad.abs().sum().item()) for p in teacher.backbone.parameters() if p.grad is not None)
    assert bb_grad_def > 0.0

    # Combined (l_pi + 0.5 * l_val) with detach_value=True gives identical pi_params grads as l_pi alone
    teacher.zero_grad(set_to_none=True)
    o_only = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss, detach_value=True)
    (o_only["a_can"] - a_tgt).square().mean().backward()
    pi_grads_only = {n: p.grad.detach().clone() for n, p in teacher.named_parameters() if not n.startswith("value_head.") and p.grad is not None}

    teacher.zero_grad(set_to_none=True)
    o_both = teacher.forward_seq(cv_f, mv_f, pp, p_cv, p_mv, p_e, cm, mm, ss, detach_value=True)
    ((o_both["a_can"] - a_tgt).square().mean() + 0.5 * (o_both["v_sym"] - v_tgt).square().mean()).backward()
    for n, g_ref in pi_grads_only.items():
        g_both = dict(teacher.named_parameters())[n].grad
        assert g_both is not None and torch.allclose(g_both, g_ref, atol=1e-6), f"Backbone/policy grad altered by value loss on {n}"

    # 2. Stage A MuonAdamW partition covers 100% of pi_params and 0% of value_head
    opt_pi = _build_stage_a_pi_optimizer(teacher, lr=5e-4)
    opt_ids = {id(p) for g in opt_pi.param_groups for p in g["params"]}
    pi_ids = {id(p) for n, p in teacher.named_parameters() if not n.startswith("value_head.")}
    v_ids = {id(p) for p in teacher.value_head.parameters()}
    assert opt_ids == pi_ids and opt_ids.isdisjoint(v_ids)
    muon_groups = [g for g in opt_pi.param_groups if g.get("kind") == "muon"]
    assert len(muon_groups) == 1 and muon_groups[0]["lr"] == pytest.approx(1e-3)
    muon_ids = {id(p) for p in muon_groups[0]["params"]}
    for n, p in teacher.named_parameters():
        if any(tok in n for tok in ("value_head.", "mu_head.3.", "log_std_head.", "cv_proj", "mv_proj", "gru")):
            assert id(p) not in muon_ids, f"{n} must not be assigned to Muon"

    # 3. Stage A early DAgger schedule: 0.0 for step <= 2, step % 4 == 0, or bc_iters <= 1; else 0.15 -> 0.50
    assert _stage_a_student_prob(1, 1) == 0.0
    assert _stage_a_student_prob(1, 80) == 0.0 and _stage_a_student_prob(2, 80) == 0.0
    assert all(_stage_a_student_prob(s, 80) == 0.0 for s in range(4, 81, 4))
    assert _stage_a_student_prob(3, 80) == pytest.approx(0.15, rel=1e-5)
    assert _stage_a_student_prob(3, 80) < _stage_a_student_prob(41, 80) < _stage_a_student_prob(79, 80) <= 0.50
    assert _stage_a_student_prob(79, 80) == pytest.approx(0.15 + 0.35 * 76.0 / 77.0, rel=1e-5)
    assert _stage_a_student_prob(81, 81) == pytest.approx(0.50, rel=1e-5)


def test_priv_teacher_decoupled_stage_a_ring_stage_b_ev_and_resume_parity(tmp_path: Path) -> None:
    t_ap = build_teacher_arg_parser()
    defs = t_ap.parse_args([])
    assert defs.bc_lr == pytest.approx(5e-4)
    assert defs.value_lr == pytest.approx(1e-3)
    assert defs.exec_noise_std == pytest.approx(0.25)
    assert defs.exec_noise_prob == pytest.approx(0.50)
    assert defs.bc_updates_per_iter == 6
    assert defs.bc_ring_size == 8

    # 1. 3-step Stage A (with replay ring) + 1-step Stage B smoke run with stop-after + AUTO resume
    run_dir = tmp_path / "priv_decoupled"
    cli = [
        "--out", str(run_dir), "--seed", "7101", "--device", "cpu", "--no-bf16",
        "--d-ch", "64", "--d-edge", "32", "--n-layers", "2", "--n-heads", "4", "--d-z", "32", "--d-z-edge", "16",
        "--bc-iters", "3", "--bc-batch-size", "2", "--bc-episode-steps", "8",
        "--bc-updates-per-iter", "4", "--bc-ring-size", "4",
        "--oracle-horizon", "16", "--oracle-replan-every", "4",
        "--ppo-iters", "1", "--batch-units", "2", "--max-units-48", "1", "--max-units-mech", "2",
        "--horizon", "8", "--ppo-epochs", "1", "--micro-batch", "2",
        "--eval-every", "0", "--save-every", "1", "--env-workers", "0",
    ]
    s1 = train_priv_teacher(t_ap.parse_args(cli + ["--stop-after", "2"]))
    assert s1["completed_step"] == 2 and s1["stage"] == "stage_a"
    ck2 = torch.load(run_dir / "last_state.pt", map_location="cpu", weights_only=False)
    assert ck2.get("value_optimizer_state_dict") is not None
    assert len(ck2["value_optimizer_state_dict"]["state"]) > 0
    assert len(ck2["optimizer_state_dict"]["state"]) > 0

    s2 = train_priv_teacher(t_ap.parse_args(cli + ["--resume", "AUTO"]))
    assert s2["completed_step"] == 4 and s2["stage"] == "stage_b"
    rows = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 4
    assert [r["stage"] for r in rows] == ["stage_a", "stage_a", "stage_a", "stage_b"]
    for r in rows:
        assert "ev" in r and math.isfinite(float(r["ev"]))
        assert math.isfinite(float(r["value_loss"]))
        assert math.isfinite(float(r["grad_norm"])) and math.isfinite(float(r["grad_norm_v"]))

    # 2. Exact resume parity (uninterrupted 2-step Stage A vs stop-after 1 + resume AUTO with ring_size=1)
    d_full, d_res = tmp_path / "parity_full", tmp_path / "parity_res"
    p_cli = [
        "--seed", "7202", "--device", "cpu", "--no-bf16",
        "--d-ch", "64", "--d-edge", "32", "--n-layers", "1", "--n-heads", "4", "--d-z", "32", "--d-z-edge", "16",
        "--bc-iters", "2", "--bc-batch-size", "2", "--bc-episode-steps", "8",
        "--bc-updates-per-iter", "2", "--bc-ring-size", "1",
        "--oracle-horizon", "16", "--oracle-replan-every", "4",
        "--ppo-iters", "0", "--micro-batch", "2", "--eval-every", "0", "--save-every", "1", "--env-workers", "0",
    ]
    train_priv_teacher(t_ap.parse_args(["--out", str(d_full)] + p_cli))
    train_priv_teacher(t_ap.parse_args(["--out", str(d_res)] + p_cli + ["--stop-after", "1"]))
    train_priv_teacher(t_ap.parse_args(["--out", str(d_res)] + p_cli + ["--resume", "AUTO"]))
    t_full, _ = load_priv_teacher_checkpoint(d_full / "last_priv_teacher.pt", device="cpu")
    t_res, _ = load_priv_teacher_checkpoint(d_res / "last_priv_teacher.pt", device="cpu")
    for (k1, v1), (k2, v2) in zip(t_full.state_dict().items(), t_res.state_dict().items()):
        assert k1 == k2 and torch.allclose(v1, v2, atol=1e-5), f"Resume parity mismatch on {k1}"

    # 3. Backward-compatible resume when legacy checkpoint lacks value_optimizer_state_dict
    d_leg = tmp_path / "legacy_resume"
    train_priv_teacher(t_ap.parse_args(["--out", str(d_leg)] + p_cli + ["--stop-after", "1"]))
    ck_leg = torch.load(d_leg / "last_state.pt", map_location="cpu", weights_only=False)
    ck_leg.pop("value_optimizer_state_dict", None)
    torch.save(ck_leg, d_leg / "last_state.pt")
    s_leg = train_priv_teacher(t_ap.parse_args(["--out", str(d_leg)] + p_cli + ["--resume", "AUTO"]))
    assert s_leg["completed_step"] == 2


def test_priv_teacher_stage_a_exec_noise_and_stationary_returns() -> None:
    # (a) Execution noise perturbs executed Oracle actions (`prev_act` at next tick) while supervising on clean `oracle_a_can`
    torch.manual_seed(7301)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4, d_z=32, d_z_edge=16)
    teacher = M6PrivTeacher(cfg).eval()
    t_ap = build_teacher_arg_parser()
    base = [
        "--seed", "7301", "--device", "cpu", "--no-bf16",
        "--bc-episode-steps", "10", "--oracle-horizon", "16", "--oracle-replan-every", "2",
    ]
    args_noisy = t_ap.parse_args(base + ["--exec-noise-std", "0.25", "--exec-noise-prob", "0.50"])
    args_clean = t_ap.parse_args(base + ["--exec-noise-std", "0.0", "--exec-noise-prob", "0.0"])
    tkt = _tiny_linear_ticket(17, prehistory=4, prior_mode="full", batch_size=4)
    pre = int(tkt.prehistory_steps)

    traj_clean, _ = _collect_stage_a(teacher, tkt, step_idx=1, p_student=0.0, args=args_clean, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None)
    traj_noisy, _ = _collect_stage_a(teacher, tkt, step_idx=1, p_student=0.0, args=args_noisy, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None)

    # At t=0 both rollouts share identical prehistory state -> clean Oracle supervision label must be identical!
    assert torch.allclose(traj_noisy["oracle_a_can"][:, 0], traj_clean["oracle_a_can"][:, 0], atol=1e-6)
    # Executed action at t=0 is stored in mv_feat[:, pre + 1, :, 2] (`pa_can = exec_0 * s_sign[pre+1]`).
    # Clean rollout executes exact Oracle action; noisy rollout perturbs execution away from the clean target!
    pa_clean_pub = traj_clean["mv_feat"][:, pre + 1 :, :, 2] * traj_clean["s_sign"][:, pre + 1 :]
    ora_clean_pub = traj_clean["oracle_a_can"][:, :-1] * traj_clean["s_sign"][:, pre:-1]
    am_clean = traj_clean["act_mask"][:, :-1]
    assert bool(am_clean.any().item())
    assert (pa_clean_pub[am_clean] - ora_clean_pub[am_clean]).abs().max().item() < 1e-5

    pa_noisy_pub = traj_noisy["mv_feat"][:, pre + 1 :, :, 2] * traj_noisy["s_sign"][:, pre + 1 :]
    ora_noisy_pub = traj_noisy["oracle_a_can"][:, :-1] * traj_noisy["s_sign"][:, pre:-1]
    diff_noisy = (pa_noisy_pub - ora_noisy_pub).abs()
    assert diff_noisy.max().item() > 0.05, "Expected execution noise to perturb executed actions relative to clean Oracle targets"
    assert (pa_noisy_pub[:, 0] - pa_clean_pub[:, 0]).abs().max().item() > 0.05

    # Quiet tickets MUST NOT receive execution noise
    tkt_quiet = SearchTicket(**{**tkt.__dict__, "quiet": True})
    tq_clean, _ = _collect_stage_a(teacher, tkt_quiet, step_idx=1, p_student=0.0, args=args_clean, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None)
    tq_noisy, _ = _collect_stage_a(teacher, tkt_quiet, step_idx=1, p_student=0.0, args=args_noisy, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None)
    assert torch.allclose(tq_noisy["mv_feat"], tq_clean["mv_feat"], atol=1e-6)
    assert torch.allclose(tq_noisy["oracle_a_can"], tq_clean["oracle_a_can"], atol=1e-6)

    # (b) Stationary infinite-horizon Stage A return identity: constant cost c -> R[:, t] == -c / (1 - gamma) for EVERY t
    gamma = 0.995
    c_vals = torch.tensor([[2.5], [0.4], [12.0]], dtype=torch.float32)
    costs_const = c_vals.expand(3, 64).clone()
    R_const = _stationary_discounted_returns(costs_const, gamma)
    expected = (-c_vals / (1.0 - gamma)).expand(3, 64)
    assert torch.allclose(R_const, expected, rtol=1e-5, atol=1e-4)
    assert (symlog(R_const) - symlog(R_const[:, :1])).abs().max().item() < 1e-5

    # Exact non-constant check (verifies costs[:, -1] is not double-counted)
    costs_var = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float32)
    R_var = _stationary_discounted_returns(costs_var, 0.9)
    assert torch.allclose(R_var, torch.tensor([[-35.2, -38.0, -40.0]], dtype=torch.float32), atol=1e-5)


def test_priv_teacher_invariant_to_prev_action_shortcut_channels() -> None:
    """M6PrivTeacher must be exactly invariant to mv_feat prev-action channels [1, 2, 8, 9] (no causal confusion)."""
    torch.manual_seed(7)
    t = M6PrivTeacher(M6PrivConfig(d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_z=16, d_z_edge=8)).eval()
    B, T, C, M = 2, 4, 3, 2
    cf = torch.randn(B, T, C, CF_M6)
    mf1 = torch.randn(B, T, M, MF_M6)
    mf2 = mf1.clone()
    mf2[..., [1, 2, 8, 9]] = torch.randn(B, T, M, 4) * 5.0
    pp = torch.zeros(B, T, C, M, 3)
    pc, pm, pe = torch.randn(B, T, C, P_CV_DIM), torch.randn(B, T, M, P_MV_DIM), torch.randn(B, T, C, M, P_EDGE_DIM)
    cm, mm, ss = torch.ones(B, T, C), torch.ones(B, T, M), torch.ones(B, T, M)
    with torch.no_grad():
        o1 = t.forward_seq(cf, mf1, pp, pc, pm, pe, cm, mm, ss)
        o2 = t.forward_seq(cf, mf2, pp, pc, pm, pe, cm, mm, ss)
        s1 = t.step(cf[:, 0], mf1[:, 0], pp[:, 0], pc[:, 0], pm[:, 0], pe[:, 0], cm[:, 0], mm[:, 0], ss[:, 0])
        s2 = t.step(cf[:, 0], mf2[:, 0], pp[:, 0], pc[:, 0], pm[:, 0], pe[:, 0], cm[:, 0], mm[:, 0], ss[:, 0])
    assert torch.allclose(o1["a_can"], o2["a_can"], atol=1e-6)
    assert torch.allclose(s1["a_can"], s2["a_can"], atol=1e-6)
    assert "_mv_causal_mask" not in t.state_dict()


def test_collect_stage_b_no_grad_zero_autograd_graph() -> None:
    """`_collect_stage_b` (and `_collect_stage_a`) must execute under `torch.no_grad()` with zero autograd graph retained."""
    torch.manual_seed(7401)
    cfg = M6PrivConfig(d_ch=64, d_edge=32, n_layers=1, n_heads=4, d_z=32, d_z_edge=16)
    teacher = M6PrivTeacher(cfg)
    assert all(p.requires_grad and p.grad is None for p in teacher.parameters())

    grad_flags: list[bool] = []
    orig_step = teacher.step

    def _spy_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
        grad_flags.append(bool(torch.is_grad_enabled()))
        return orig_step(*args, **kwargs)

    teacher.step = _spy_step  # type: ignore[method-assign]
    t_args = build_teacher_arg_parser().parse_args([
        "--seed", "7401", "--device", "cpu", "--no-bf16",
        "--bc-episode-steps", "8", "--horizon", "10", "--oracle-horizon", "16", "--oracle-replan-every", "4",
    ])
    tkt = _tiny_linear_ticket(41, prehistory=6, prior_mode="full", batch_size=2)

    def _assert_no_graph(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            assert obj.requires_grad is False and obj.grad_fn is None
        elif isinstance(obj, dict):
            for v in obj.values():
                _assert_no_graph(v)

    rollout, cs_b = _collect_stage_b(
        teacher, tkt, p2_idx=0, args=t_args, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None,
    )
    assert math.isfinite(cs_b["op_cost"])
    assert len(grad_flags) == 6 + 10 + 1  # prefix + horizon + bootstrap
    assert all(g is False for g in grad_flags), "_collect_stage_b MUST run under torch.no_grad()"
    _assert_no_graph(rollout)
    assert all(p.grad is None for p in teacher.parameters())

    # Stage A with p_student=1.0 must also execute under torch.no_grad()
    grad_flags.clear()
    traj_a, cs_a = _collect_stage_a(
        teacher, tkt, step_idx=3, p_student=1.0, args=t_args, dev=torch.device("cpu"), ac_type="cpu", use_bf16=False, prefetcher=None,
    )
    assert math.isfinite(cs_a["op_cost"])
    assert len(grad_flags) == 6 + 8
    assert all(g is False for g in grad_flags), "_collect_stage_a MUST run under torch.no_grad()"
    _assert_no_graph(traj_a)
    assert all(p.grad is None for p in teacher.parameters())


def test_phase2_aac_aux_heads_and_quiet_kl_mult_end_to_end_and_clean_deploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 2 AAC with `phase2_aux_coef=0.15` & `phase2_quiet_kl_mult=3.0` runs cleanly, avoids QP solves, and keeps `actor.pt` clean."""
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
            raise AssertionError("Phase 2 AAC aux_oracle MUST NEVER call query() / build DMCSolver!")

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyLinearOnlyOracle)

    tkt_fn = lambda i, _c: _tiny_linear_ticket(500 + i, prehistory=12, prior_mode="none", batch_size=2)
    out_dir = tmp_path / "aac_aux_quiet"
    cfg = M6TrainConfig(
        size="small", out_dir=str(out_dir), seed=6501, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase1_iters=0, phase2_algo="aac", phase2_iters=2, phase2_groups=1,
        phase2_lr=1e-3, phase2_kl_coef=0.2, phase2_quiet_kl_mult=3.0, phase2_aux_coef=0.15,
        phase2_critic_lr=1e-3, phase2_critic_warmup=0, phase2_critic_epochs=1,
        phase2_critic_d=64, phase2_critic_layers=1, phase2_ppo_epochs=1,
        phase2_batch_units=2, phase2_horizon=8, phase2_prefix_choices=(12,),
        update_micro_batch=1, eval_every=0, full_eval_steps=(), save_every=1, env_workers=0,
        resume="AUTO", stop_after=1,
    )
    trainer = M6Trainer(cfg, phase2_ticket_sampler=tkt_fn)
    assert trainer.aux_heads is not None
    opt_pids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in opt_pids for p in trainer.aux_heads.parameters())

    pol_w0 = {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}
    aux_w0 = {k: v.detach().clone() for k, v in trainer.aux_heads.state_dict().items()}

    roll, _ = trainer.phase2_collect_aac(0)
    assert len(created_oracles) == 1 and lin_calls == 8
    assert created_oracles[0]._solver is None and created_oracles[0]._solvers == []
    assert "aux_targets" in roll and "has_linear" in roll and "outer_pi_bm" in roll
    assert "a_fut" not in roll["aux_targets"]
    assert torch.isfinite(roll["aux_targets"]["sprof"].float()).all()
    assert roll["aux_targets"]["sprof"].float().abs().max().item() > 0.0
    assert roll["aux_targets"]["keff"].float().abs().max().item() > 0.0

    us = trainer.phase2_update_aac(roll, 1e-3, p2_idx=0)
    assert us["critic_warmup"] is False
    assert math.isfinite(us["loss_aux"]) and us["loss_aux"] > 0.0
    pol_delta = sum((trainer.policy.state_dict()[k] - v0).abs().sum().item() for k, v0 in pol_w0.items())
    aux_delta = sum((trainer.aux_heads.state_dict()[k] - v0).abs().sum().item() for k, v0 in aux_w0.items())
    assert pol_delta > 0.0 and aux_delta > 0.0

    # Exact quiet KL multiplier scaling on calm anchor ticks (|mu0| < 0.02 -> exactly 3.0x KL)
    cfg_q1 = M6TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "q1"), "phase2_quiet_kl_mult": 1.0, "phase2_aux_coef": 0.0, "eval_suites": cfg.eval_suites, "full_eval_steps": (), "phase2_prefix_choices": (12,)})
    cfg_q3 = M6TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "q3"), "phase2_quiet_kl_mult": 3.0, "phase2_aux_coef": 0.0, "eval_suites": cfg.eval_suites, "full_eval_steps": (), "phase2_prefix_choices": (12,)})
    tr_q1, tr_q3 = M6Trainer(cfg_q1, phase2_ticket_sampler=tkt_fn), M6Trainer(cfg_q3, phase2_ticket_sampler=tkt_fn)
    with torch.no_grad():
        for tr_q in (tr_q1, tr_q3):
            tr_q.anchor_policy.mu_head[3].weight.zero_()  # type: ignore[union-attr]
            tr_q.anchor_policy.mu_head[3].bias.zero_()    # type: ignore[union-attr]  # |mu0| == 0.0 < 0.02 everywhere
            tr_q.policy.log_std_head.bias.add_(0.3)       # non-zero KL vs calm anchor (works on both blind dual & full)
    u_q1 = tr_q1.phase2_update_aac(roll, 0.0, p2_idx=0)
    u_q3 = tr_q3.phase2_update_aac(roll, 0.0, p2_idx=0)
    assert u_q1["kl_ema"] > 0.0
    assert u_q3["kl_ema"] == pytest.approx(3.0 * u_q1["kl_ema"], rel=1e-4)

    # Full train() step 1 -> --resume AUTO step 2 + clean deploy actor.pt verification
    trainer_run = M6Trainer(cfg, phase2_ticket_sampler=tkt_fn)
    s1 = trainer_run.train()
    assert s1["completed_step"] == 1
    ck1 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ck1.get("aux_heads_state_dict") is not None

    cfg_res = M6TrainConfig(**{**cfg.to_dict(), "stop_after": 2, "eval_suites": cfg.eval_suites, "full_eval_steps": (), "phase2_prefix_choices": (12,)})
    trainer_res = M6Trainer(cfg_res, phase2_ticket_sampler=tkt_fn)
    s2 = trainer_res.train()
    assert s2["completed_step"] == 2 and trainer_res.aux_heads is not None
    rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2 and all(r["loss_aux"] is not None and r["loss_aux"] > 0.0 for r in rows)

    for ck_name in ("actor.pt", "best_actor.pt"):
        pol_dep, _ = load_deploy_checkpoint(out_dir / ck_name, device="cpu")
        assert isinstance(pol_dep, M6Policy)
        assert not any(
            frag in k.lower() for k in pol_dep.state_dict() for frag in ("aux", "critic", "privileged", "teacher")
        )
    with pytest.raises(ValueError):
        load_deploy_checkpoint(out_dir / "last.pt", device="cpu")
