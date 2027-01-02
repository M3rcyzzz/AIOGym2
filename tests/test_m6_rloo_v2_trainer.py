"""End-to-end & mathematical verification suite for Pure Black-Box `CRN-RLOO v2` Trainer & CLI."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch._dynamo as dynamo
from torch._dynamo.backends.debugging import aot_eager as _aot_eager_backend
from torch._dynamo.utils import counters as _dynamo_counters
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m6.rloo_v2 import (
    ar1_conditional_gaussian_log_prob,
    ar1_sequence_gaussian_log_prob,
    compute_tail_augmented_rloo_advantages,
    sample_ar1_exploration_step,
)
from aio.m6.handover_curriculum import (
    GENERALIZED_PRIOR_MODES,
    apply_generalized_prior_mask,
    sample_prior_disclosure_mask,
)
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MAX,
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    _make_zero_sync_obs_masker,
    _resolve_microbatch_size,
    assert_train_seed_in_band,
    build_dual_control_blind_batch,
    build_hflash_linear_arena_batch,
    load_m6_policy_from_checkpoint,
    sample_rloo_v2_ticket,
    save_rloo_v2_deploy_checkpoint,
)
from aio.m6.shape_bucket import resolve_shape_bucket
from aio.m7.deep_policy import (
    M7DeepConfig,
    M7DeepPolicy,
    load_m7_deep_checkpoint,
    save_m7_deep_checkpoint,
)
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.core.types import BIG
from monitoring.train_status import _downsample_train_metrics, _parse_m6_label
from scripts.train_m6_rloo_v2 import (
    build_arg_parser,
    build_config_from_args,
    main as rloo_v2_cli_main,
)


def _make_tiny_m6_policy(
    *,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    edge_gate_mode: str = "softmax_sink",
    selective_graph: bool = True,
    seed: int = 123,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="tiny_rloov2_test",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=edge_gate_mode,
        selective_graph=selective_graph,
    )
    return M6Policy(cfg)


def _deterministic_two_step_ticket_sampler(step_idx: int, cfg: RLOOV2TrainConfig) -> SearchTicket:
    """Alternates unwired (step 0) and wired (step 1) 4x3/6x3 linear batches strictly in train seed band."""
    wired = (int(step_idx) % 2) == 1
    env_seed = RLOO_V2_TRAIN_SEED_MIN + 10_000 + 97 * int(step_idx)
    wo_seed = RLOO_V2_TRAIN_SEED_MIN + 20_000 + 131 * int(step_idx)
    act_seed = RLOO_V2_TRAIN_SEED_MIN + 30_000 + 173 * int(step_idx)
    return SearchTicket(
        iter_idx=2_500_000 + int(step_idx),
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
        batch_size=int(cfg.batch_units),
        env_seed=env_seed,
        wo_seed=wo_seed,
        search_seed=act_seed,
    )


class TestRLOOV2TrainerEndToEnd:
    def test_two_step_cpu_unwired_and_wired_updates_and_clean_actor_reload(self, tmp_path: Path) -> None:
        tiny_model = _make_tiny_m6_policy(seed=777)
        init_params = {k: v.detach().clone() for k, v in tiny_model.named_parameters()}

        cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "run_e2e"),
            steps=2,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=4,
            t_bptt=16,
            t_tail=16,
            gamma=0.996,
            ar1_rho=0.88,
            sigma_min=0.08,
            sigma_max=0.16,
            sigma_init=0.12,
            max_explore_mvs=2,
            ppo_clip=0.15,
            ppo_epochs=2,
            microbatch_units=1,
            anchor_weight=0.25,
            anchor_beta=0.05,
            surv_weight=4.0,
            op_std_floor=0.5,
            adv_clip=4.0,
            lr=1e-3,
            lr_warmup_steps=1,
            use_handover_curriculum=True,
            use_compact_ms=True,
            eval_mode="none",
            save_every=1,
            resume=None,
        )
        trainer = RLOOV2Trainer(
            cfg,
            model=tiny_model,
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )

        # Verify pure black-box architecture: zero critic, zero teacher, zero aux heads
        assert not hasattr(trainer, "priv_critic")
        assert not hasattr(trainer, "aux_heads")
        assert not hasattr(trainer, "phase1_teacher_net")

        # Verify anchor_loss is zero (<= FP32 1-ULP^2 ~ 1e-18) at iter-0 step-0 BEFORE first optimizer step (model == anchor)
        tkt0 = _deterministic_two_step_ticket_sampler(0, cfg)
        b0, s0, _ = build_batch_for_search_ticket(tkt0, steps=cfg.t_bptt + cfg.t_tail, device="cpu")
        ro0, _ = trainer._rollout_crn_group(b0, s0, step_idx=0, prehistory_steps=0, prior_mode="full")
        pre_step_anc = trainer.evaluate_anchor_loss(ro0)
        assert math.isfinite(pre_step_anc) and pre_step_anc < 1e-15

        # Step 1: Unwired batch; Step 2: Wired batch
        row1 = trainer.train_step(1)
        row2 = trainer.train_step(2)
        trainer.save_checkpoint(2)

        assert row1["wired"] is False
        assert row2["wired"] is True

        # Pre-step epoch-0 anchor loss is finite & zero to FP32 kernel-dispatch ULP^2 (< 1e-12),
        # and grows strictly positive once model weights move away from frozen anchor!
        assert math.isfinite(row1["anchor_loss_ep0"]) and row1["anchor_loss_ep0"] < 1e-12
        assert row2["anchor_loss_ep0"] > row1["anchor_loss_ep0"]

        for idx, row in ((1, row1), (2, row2)):
            assert abs(row["adv_alive_mean"]) < 1e-4, f"Step {idx} adv_alive_mean={row['adv_alive_mean']}"
            assert row["adv_alive_max_abs_group_mean"] < 1e-4, (
                f"Step {idx} max_abs_group_mean={row['adv_alive_max_abs_group_mean']}"
            )
            assert row["ret_grp_std"] > 0.0, f"Step {idx} ret_grp_std={row['ret_grp_std']}"
            for key in (
                "op_cost", "trip_rate", "alive_frac", "tail_rank_flip_rate",
                "ppo_loss", "clip_frac", "approx_kl", "anchor_loss",
                "grad_norm", "step_s", "ticks_per_s",
            ):
                assert math.isfinite(float(row[key])), f"Step {idx} non-finite {key}={row[key]}"
            assert row["anchor_loss"] >= 0.0
            assert row["grad_norm"] > 0.0
            assert row["ticks_per_s"] > 0.0

        # Parameters genuinely updated with zero NaN/Inf
        total_delta = 0.0
        for name, p in trainer.model.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite parameter after update: {name}"
            total_delta += float((p.detach() - init_params[name]).abs().sum().item())
        assert total_delta > 1e-5, f"Model parameters failed to update (total_delta={total_delta})"

        # Saved actor.pt reloads cleanly into AIOM6PublicController with zero sim/anchor/optimizer objects
        actor_path = trainer.actor_ckpt_path
        assert actor_path.is_file()
        raw_actor = torch.load(actor_path, map_location="cpu", weights_only=True)
        forbidden = ("optimizer", "anchor", "critic", "aux", "oracle", "batch", "sim", "state_obj")
        for top_k in raw_actor:
            assert not any(tok in str(top_k).lower() for tok in forbidden), f"Forbidden key in actor.pt: {top_k}"
        assert set(raw_actor.keys()) >= {"config", "state_dict"}

        ctl = AIOM6PublicController.from_checkpoint(actor_path, device="cpu", units="normalized")
        tkt = _deterministic_two_step_ticket_sampler(0, cfg)
        batch, sim_st, _ = build_batch_for_search_ticket(tkt, steps=8, device="cpu")
        obs0 = hflash_observe(batch, sim_st, 0, units="normalized", unpaired=False)
        ctl.reset()
        act = ctl.act(obs0)
        assert act.shape == (2, 3)
        assert torch.isfinite(act).all()


class TestAR1LiveGradientAndOpStdFloor:
    def test_bug_a_live_e_prev_eliminates_ar1_constant_shift_gradient_bias(self) -> None:
        """Verify live differentiable e_prev matches exact joint AR(1) gradient (no 1/(1-rho)=8.33x bias)."""
        gen = torch.Generator().manual_seed(2026)
        B, T, M = 4, 24, 3
        rho = 0.88
        sigma = torch.full((B, T, M), 0.12, dtype=torch.float32)
        mu_base = torch.randn((B, T, M), generator=gen) * 0.4
        ar1_mask = torch.tensor([[True, True, False]] * B, dtype=torch.bool)

        # Time-varying wired write-auth mask (some ticks turn off one explored MV)
        eval_mask = ar1_mask[:, None, :].expand(B, T, M).clone()
        eval_mask[:, 5, 1] = False
        eval_mask[:, 12, 0] = False

        rst_seq = torch.zeros((B, T), dtype=torch.bool)
        rst_seq[:, 0] = True
        rst_seq[:2, 10] = True

        e_st = None
        u_l, ep_l, lp_old_l = [], [], []
        for t in range(T):
            s = sample_ar1_exploration_step(
                mu_base[:, t, :],
                sigma[:, t, :],
                e_st,
                rho=rho,
                is_reset=rst_seq[:, t],
                explore_mask=ar1_mask,
                generator=gen,
                u_clip=6.0,
            )
            e_st = s.e_next
            u_l.append(s.u_raw)
            ep_l.append(s.e_prev)
            ef = eval_mask[:, t, :].float()
            lp_old_l.append((s.log_prob * ef).sum(dim=-1) / ef.sum(dim=-1).clamp_min(1.0))

        u_raw = torch.stack(u_l, dim=1)
        ep_old = torch.stack(ep_l, dim=1)
        lp_old = torch.stack(lp_old_l, dim=1)

        # 1. Exact ratio == 1.0 parity at mu == mu_base using trainer's exact static-ar1 + wired eval_mask reduction
        lp_mv_same = ar1_sequence_gaussian_log_prob(
            u_raw,
            mu_base,
            sigma,
            rho=rho,
            is_reset=rst_seq,
            mask=ar1_mask,
            reduce_mv=False,
        )
        ef_all = eval_mask.float()
        lp_live_same = (lp_mv_same * ef_all).sum(dim=-1) / ef_all.sum(dim=-1).clamp_min(1.0)
        assert float((lp_live_same - lp_old).abs().max().item()) < 1e-6

        # 2. Exact constant-shift gradient check (unmasked continuous sequence -> closed-form ratio 1/(1-rho)!)
        full_mask = torch.ones((B, T, M), dtype=torch.bool)
        rst_t0 = torch.zeros((B, T), dtype=torch.bool)
        rst_t0[:, 0] = True
        e_st2 = None
        u2_l, ep2_l = [], []
        for t in range(T):
            s = sample_ar1_exploration_step(
                mu_base[:, t, :], sigma[:, t, :], e_st2, rho=rho, is_reset=rst_t0[:, t],
                explore_mask=full_mask[:, t, :], generator=gen, u_clip=None,
            )
            e_st2 = s.e_next
            u2_l.append(s.u_raw)
            ep2_l.append(s.e_prev)
        u2 = torch.stack(u2_l, dim=1)
        ep2 = torch.stack(ep2_l, dim=1)

        # Evaluate d/d(delta) of joint log p(u | mu + delta) via autograd vs numerical central difference
        delta_live = torch.zeros((), dtype=torch.float32, requires_grad=True)
        lp_live = ar1_sequence_gaussian_log_prob(
            u2, mu_base + delta_live, sigma, rho=rho, is_reset=rst_t0,
            mask=full_mask[:, 0, :], reduce_mv=False,
        )
        # Focus on t >= 1 transitions where detached-e_prev bug creates exact 1/(1-rho)=8.33x bias
        lp_live[:, 1:, :].sum().backward()
        grad_live = float(delta_live.grad.item())

        # Exact true finite-difference gradient of joint AR(1) density under shift delta (in FP64 to avoid FP32 FD noise)
        eps_fd = 1e-5
        u2_64, mu_64, sig_64 = u2.double(), mu_base.double(), sigma.double()
        innov_var_64 = (1.0 - rho * rho) * sig_64.square()

        def _true_joint_lp_t1_f64(d_val: float) -> float:
            m_sh = mu_64 + d_val
            e_sh = u2_64 - m_sh
            resid = e_sh[:, 1:, :] - rho * e_sh[:, :-1, :]
            lp_g = -0.5 * (resid.square() / innov_var_64[:, 1:, :])
            return float(lp_g.sum().item())

        grad_true_fd = (_true_joint_lp_t1_f64(+eps_fd) - _true_joint_lp_t1_f64(-eps_fd)) / (2.0 * eps_fd)
        # Closed-form analytical gradient: sum_{t>=1} ((u_t - mu_t) - rho*(u_{t-1} - mu_{t-1})) * (1 - rho) / ((1 - rho^2)*sigma^2)
        e0_64 = u2_64 - mu_64
        resid0_64 = e0_64[:, 1:, :] - rho * e0_64[:, :-1, :]
        grad_exact_analytic = float(((resid0_64 * (1.0 - rho)) / innov_var_64[:, 1:, :]).sum().item())

        # Compare against buggy detached e_prev
        delta_det = torch.zeros((), dtype=torch.float32, requires_grad=True)
        lp_det = ar1_conditional_gaussian_log_prob(
            u2, mu_base + delta_det, sigma, ep2, rho=rho, is_reset=rst_t0, reduce_mv=False
        )
        lp_det[:, 1:, :].sum().backward()
        grad_detached = float(delta_det.grad.item())

        assert abs(grad_live - grad_true_fd) / max(abs(grad_true_fd), 1.0) < 1e-5, (
            f"Live AR(1) grad mismatch: live={grad_live} vs true_fd={grad_true_fd}"
        )
        assert abs(grad_live - grad_exact_analytic) / max(abs(grad_exact_analytic), 1.0) < 1e-5, (
            f"Live AR(1) grad mismatch: live={grad_live} vs analytic={grad_exact_analytic}"
        )
        # Detached gradient is inflated by exact factor 1 / (1 - rho) = 8.333x!
        bias_ratio = grad_detached / grad_live
        assert abs(bias_ratio - (1.0 / (1.0 - rho))) < 1e-3, (
            f"Expected detached/live ratio ~{1.0 / (1.0 - rho):.3f}, got {bias_ratio:.3f}"
        )

    def test_bug_b_op_std_floor_silences_quiet_noise_and_keeps_active_exact(self) -> None:
        gen = torch.Generator().manual_seed(42)
        U, G, T = 2, 8, 32
        # Unit 0: calm quiet plant with tiny exploration noise (std ~ 0.005 << op_std_floor=0.5)
        # Unit 1: active plant with large operational contrast (std ~ 20.0 >> op_std_floor=0.5)
        costs = torch.zeros((U, G, T), dtype=torch.float32)
        costs[0] = 0.0005 * torch.rand((G, T), generator=gen)
        costs[1] = 2.0 * torch.arange(G, dtype=torch.float32)[:, None] + 0.1 * torch.rand((G, T), generator=gen)
        alive = torch.ones((U, G, T), dtype=torch.bool)
        tripped = torch.zeros((U, G, T), dtype=torch.bool)

        raw_out = compute_tail_augmented_rloo_advantages(
            costs, alive, tripped, gamma=0.996, survival_weight=4.0, op_clip=4.0, op_std_floor=0.0, adv_clip=4.0
        )
        floored_out = compute_tail_augmented_rloo_advantages(
            costs, alive, tripped, gamma=0.996, survival_weight=4.0, op_clip=4.0, op_std_floor=0.5, adv_clip=4.0
        )
        adv_floored = floored_out.adv
        adv_op_floored = floored_out.adv_op
        max_abs_mean = floored_out.telemetry["max_abs_alive_mean"]

        # Quiet unit (u=0): raw adv blew up tiny noise to O(1.0), floored adv silences it >20x!
        raw_quiet_max = float(raw_out.adv[0].abs().max().item())
        floored_quiet_max = float(adv_floored[0].abs().max().item())
        assert raw_quiet_max > 0.5
        assert floored_quiet_max < 0.05 * raw_quiet_max, (
            f"op_std_floor failed to attenuate quiet noise: raw={raw_quiet_max}, floored={floored_quiet_max}"
        )

        # Active unit (u=1): sd_v >> 0.5, so floored adv matches raw adv bit-for-bit!
        active_diff = float((adv_floored[1] - raw_out.adv[1]).abs().max().item())
        assert active_diff < 1e-5, f"Active unit shifted by op_std_floor: max_diff={active_diff}"

        # Exact zero-mean invariant preserved across ALL units & ticks!
        assert max_abs_mean < 1e-6
        assert float(adv_op_floored.mean(dim=1).abs().max().item()) < 1e-6


class TestCompactMSParityAndSeedIsolation:
    def test_compact_ms_vs_dual_rollout_and_update_parity(self, tmp_path: Path) -> None:
        base_model = _make_tiny_m6_policy(seed=321)
        cfg_common = dict(
            steps=1, seed=6210, device="cpu", bf16=False, grad_ckpt=False,
            batch_units=2, group_size=4, t_bptt=12, t_tail=8,
            max_explore_mvs=2, ppo_epochs=1, microbatch_units=1,
            use_handover_curriculum=False, eval_mode="none", resume=None,
        )
        tr_compact = RLOOV2Trainer(
            RLOOV2TrainConfig(out_dir=str(tmp_path / "compact"), use_compact_ms=True, **cfg_common),
            model=_make_tiny_m6_policy(seed=321),
        )
        tr_dual = RLOOV2Trainer(
            RLOOV2TrainConfig(out_dir=str(tmp_path / "dual"), use_compact_ms=False, **cfg_common),
            model=_make_tiny_m6_policy(seed=321),
        )
        # Ensure identical starting weights
        tr_dual.model.load_state_dict(base_model.state_dict(), strict=True)
        tr_dual.anchor_model.load_state_dict(base_model.state_dict(), strict=True)
        tr_compact.model.load_state_dict(base_model.state_dict(), strict=True)
        tr_compact.anchor_model.load_state_dict(base_model.state_dict(), strict=True)

        tkt = _deterministic_two_step_ticket_sampler(0, tr_compact.cfg)
        batch_c, st_c, _ = build_batch_for_search_ticket(tkt, steps=20, device="cpu")
        batch_d, st_d, _ = build_batch_for_search_ticket(tkt, steps=20, device="cpu")

        ro_c, st_ro_c = tr_compact._rollout_crn_group(batch_c, st_c, step_idx=0, prehistory_steps=0, prior_mode="full")
        ro_d, st_ro_d = tr_dual._rollout_crn_group(batch_d, st_d, step_idx=0, prehistory_steps=0, prior_mode="full")

        assert ro_c["compact_ms"] is True
        assert ro_d["compact_ms"] is False
        assert float((ro_c["mu_old"] - ro_d["mu_old"]).abs().max().item()) < 1e-5
        assert float((ro_c["logp_old"] - ro_d["logp_old"]).abs().max().item()) < 1e-5
        assert float((ro_c["adv"] - ro_d["adv"]).abs().max().item()) < 1e-5

        assert tr_compact.evaluate_anchor_loss(ro_c) < 1e-15
        assert tr_dual.evaluate_anchor_loss(ro_d) < 1e-15
        up_c = tr_compact.step_update(ro_c, lr_now=1e-4)
        up_d = tr_dual.step_update(ro_d, lr_now=1e-4)
        assert up_c["compact_ms"] is True
        assert up_d["compact_ms"] is False
        assert up_c["anchor_loss_ep0"] < 1e-12
        assert up_d["anchor_loss_ep0"] < 1e-12
        assert abs(up_c["ppo_loss"] - up_d["ppo_loss"]) < 1e-5
        assert abs(up_c["grad_norm"] - up_d["grad_norm"]) < 1e-4

        # On a blind (prior_mode="none") batch, compact_ms automatically disables itself cleanly
        batch_b, st_b, _ = build_batch_for_search_ticket(tkt, steps=20, device="cpu")
        ro_b, _ = tr_compact._rollout_crn_group(batch_b, st_b, step_idx=1, prehistory_steps=0, prior_mode="none")
        assert ro_b["compact_ms"] is False
        up_b = tr_compact.step_update(ro_b, lr_now=1e-4)
        assert up_b["compact_ms"] is False
        assert math.isfinite(up_b["ppo_loss"])

    def test_strict_training_seed_isolation_and_hflash_linear_arena(self) -> None:
        for bad_seed in (-1, 0, 42, 991_014, RLOO_V2_TRAIN_SEED_MIN - 1, RLOO_V2_TRAIN_SEED_MAX + 1, 900_000_000):
            with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
                assert_train_seed_in_band(bad_seed)
            with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
                build_hflash_linear_arena_batch(batch_units=2, dims=(4, 2, 1, 1), seed=bad_seed, steps=16)

        assert assert_train_seed_in_band(RLOO_V2_TRAIN_SEED_MIN) == RLOO_V2_TRAIN_SEED_MIN
        assert assert_train_seed_in_band(RLOO_V2_TRAIN_SEED_MAX) == RLOO_V2_TRAIN_SEED_MAX

        # 50 sampled tickets stay 100% strictly inside [10_000_000, 799_999_999]
        cfg = RLOOV2TrainConfig(seed=6210)
        for i in range(50):
            tkt = sample_rloo_v2_ticket(i, cfg)
            assert RLOO_V2_TRAIN_SEED_MIN <= tkt.env_seed <= RLOO_V2_TRAIN_SEED_MAX
            assert RLOO_V2_TRAIN_SEED_MIN <= tkt.wo_seed <= RLOO_V2_TRAIN_SEED_MAX
            assert RLOO_V2_TRAIN_SEED_MIN <= tkt.search_seed <= RLOO_V2_TRAIN_SEED_MAX

        # Valid in-band HflashLinearArena batch builds cleanly for both unwired & wired
        for wired in (False, True):
            b, s, meta = build_hflash_linear_arena_batch(
                batch_units=2,
                dims=(4, 2, 1, 1),
                seed=RLOO_V2_TRAIN_SEED_MIN + 12345,
                steps=16,
                device="cpu",
                use_work_order=wired,
            )
            assert b.n == 2 and b.ncv == 4 and b.nmv == 2
            assert meta["wired"] is wired
            assert s.yt.shape[0] == 2


class TestRLOOV2CLISmoke:
    def test_cli_two_steps_eval_none_and_train_status_compatibility(self, tmp_path: Path) -> None:
        init_ckpt = tmp_path / "phase1_init_actor.pt"
        out_dir = tmp_path / "cli_run"
        save_deploy_checkpoint(_make_tiny_m6_policy(seed=555), init_ckpt, checkpoint_step=100)

        rc = rloo_v2_cli_main([
            "--init-from", str(init_ckpt),
            "--out-dir", str(out_dir),
            "--steps", "2",
            "--seed", "6210",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--eval-mode", "none",
            "--batch-units", "2",
            "--max-units-24", "1",
            "--max-units-48", "1",
            "--max-units-mech", "1",
            "--group-size", "4",
            "--t-bptt", "12",
            "--t-tail", "12",
            "--microbatch-units", "1",
            "--lr", "1e-4",
            "--anchor-weight", "0.25",
            "--ar1-rho", "0.88",
            "--max-explore-mvs", "2",
            "--prefix-choices", "0,4",
            "--handover-max-loops", "8",
            "--save-every", "1",
            "--resume", "",
        ])
        assert rc == 0

        cfg_path = out_dir / "config.json"
        metrics_path = out_dir / "metrics.jsonl"
        last_path = out_dir / "last.pt"
        actor_path = out_dir / "actor.pt"
        assert cfg_path.is_file()
        assert metrics_path.is_file()
        assert last_path.is_file()
        assert actor_path.is_file()

        cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert cfg_doc["trainer"] == "m6_rloo_v2"
        assert cfg_doc["stage"] == "phase2"
        assert cfg_doc["planned_total_steps"] == 2

        rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 2
        assert [r["step"] for r in rows] == [1, 2]
        assert rows[0]["anchor_loss_ep0"] < 1e-12
        for r in rows:
            assert abs(r["adv_alive_mean"]) < 1e-4
            assert math.isfinite(r["op_cost"]) and math.isfinite(r["ppo_loss"]) and math.isfinite(r["anchor_loss"])

        # Verify seamless compatibility with monitoring/train_status.py live dashboard streaming!
        en_lbl, zh_lbl = _parse_m6_label("s6210_rloo_v2", cmd="python scripts/train_m6_rloo_v2.py", config=cfg_doc, rows=rows)
        assert "Phase 2 Black-Box RL" in en_lbl
        assert "二阶段纯黑盒强化学习" in zh_lbl
        curve_pts = _downsample_train_metrics(rows)
        assert len(curve_pts) == 2
        assert curve_pts[-1]["step"] == 2

        # Clean reload of saved actor.pt into deploy controller
        ctl = AIOM6PublicController.from_checkpoint(actor_path, device="cpu", units="normalized")
        assert ctl.PRIVILEGED is False

    def test_resume_from_last_ckpt_and_zero_teacher_critic_imports(self, tmp_path: Path) -> None:
        # Constitutional static audit: trainer & CLI never import any teacher, oracle, critic, or aux head
        repo_root = Path(__file__).resolve().parent.parent
        forbidden_tokens = (
            "AdaptiveCausalOracleM2",
            "M6PrivilegedCritic",
            "M6PrivTeacher",
            "M6AuxPhysicsHeads",
            "AIOM2Controller",
            "load_aio_m2_policy",
        )
        for rel in ("aio/m6/rloo_v2_trainer.py", "scripts/train_m6_rloo_v2.py"):
            src = (repo_root / rel).read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in src, f"Constitution violation: {rel} references forbidden symbol {tok!r}"

        # Resume round-trip: step 1 -> save last.pt -> resume AUTO -> complete step 2
        out_dir = tmp_path / "resume_run"
        base_kw = dict(
            out_dir=str(out_dir),
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=4,
            t_bptt=10,
            t_tail=10,
            max_explore_mvs=2,
            ppo_epochs=1,
            microbatch_units=1,
            use_handover_curriculum=False,
            eval_mode="none",
            save_every=1,
            resume="AUTO",
        )
        tr1 = RLOOV2Trainer(
            RLOOV2TrainConfig(steps=1, **base_kw),
            model=_make_tiny_m6_policy(obs_version="m2_legacy", action_space="slew_v1", edge_gate_mode="sigmoid_sq", selective_graph=False, seed=888),
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        s1 = tr1.train()
        assert s1["completed_step"] == 1
        assert (out_dir / "last.pt").is_file()

        tr2 = RLOOV2Trainer(
            RLOOV2TrainConfig(steps=2, **base_kw),
            model=_make_tiny_m6_policy(obs_version="m2_legacy", action_space="slew_v1", edge_gate_mode="sigmoid_sq", selective_graph=False, seed=999),
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        s2 = tr2.train()
        assert s2["completed_step"] == 2
        lines = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["step"] for r in lines] == [1, 2]
        ctl = AIOM6PublicController.from_checkpoint(out_dir / "actor.pt", device="cpu", units="normalized")
        assert ctl.cfg.action_space == "slew_v1"


def _make_tiny_m7_deep_policy(*, seed: int = 4242) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="tiny_m7_rloov2_test",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        temp_window=16,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
    )
    return M7DeepPolicy(cfg)


class TestDualControlBlindSlice:
    def test_cold_blind_quiet_then_step_physics_split_seeds_and_zero_exec_noise(self) -> None:
        cfg = RLOOV2TrainConfig(
            seed=6210,
            device="cpu",
            batch_units=4,
            max_units_24=4,
            group_size=4,
            t_bptt=24,
            t_tail=16,
            dual_control_blind_prob=0.15,
            eval_mode="none",
            resume=None,
        )
        # Verify strict [10M, 800M) train-seed isolation & zero exec_noise across 12 cold-blind draws
        seen_siso = False
        for s_i in range(12):
            batch, state, meta = build_dual_control_blind_batch(s_i, cfg, device="cpu", mode="cold_blind")
            assert RLOO_V2_TRAIN_SEED_MIN <= int(meta["env_seed"]) <= RLOO_V2_TRAIN_SEED_MAX
            assert RLOO_V2_TRAIN_SEED_MIN <= int(meta["quiet_env_seed"]) <= RLOO_V2_TRAIN_SEED_MAX
            assert meta["prior_mode"] == "none"
            assert meta["prehistory_steps"] == 0
            assert meta["prehistory_mode"] == "none"
            assert meta["exec_noise_std"] == 0.0
            assert meta["dual_control_mode"] == "cold_blind"
            assert meta["n_active_units"] == 2
            assert meta["n_quiet_units"] == 2
            assert meta["unit_quiet_mask"].tolist() == [False, False, True, True]
            if batch.ncv == 1 and batch.nmv == 1:
                seen_siso = True

            # Flat/zero prehistory at k=0: mv_pos == mv_prev_pos
            obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=True)
            assert float((obs0["mv_pos"] - obs0["mv_prev_pos"]).abs().max().item()) < 1e-6

            # Active half: brief quiet start followed by crisp reachable nonzero setpoint step + non-degenerate headroom
            k_lo, k_hi = meta["k_first_range"]
            kf_act = batch.k_first[:2]
            assert int(kf_act.min().item()) >= k_lo and int(kf_act.max().item()) <= k_hi
            assert float(batch.ramp[:2, 1].abs().max().item()) == 0.0
            un_off = ((batch.start["un"][:2] - 0.5).abs() * batch.c["mvm"][:2]).amax(dim=-1)
            assert float(un_off.min().item()) >= 0.02

            # Pure quiet half: zero setpoint step for entire episode (`seg_k[:, 1:] == BIG`)
            assert int(batch.seg_k[2:, 1:].min().item()) == BIG

        assert seen_siso, "Expected SISO 1x1 cold-blind episodes inside dual-control slice"

        # Physical reward-geometry check on one batch:
        #   - Active half: calm for k < k_first (loss < 1e-4), nonzero step at k == k_first!
        #   - Quiet half: zero loss under Hold across all T ticks, strictly positive loss under active probing!
        batch, state, _ = build_dual_control_blind_batch(0, cfg, device="cpu", mode="cold_blind")
        st_hold = state.clone()
        st_probe = state.clone()
        z_act = torch.zeros((batch.n, batch.nmv), dtype=batch.dtype)
        p_act = torch.full((batch.n, batch.nmv), 0.4, dtype=batch.dtype)
        kf_min = int(batch.k_first[:2].min().item())
        hold_losses, probe_losses = [], []
        step_err_at_kf = []
        for k in range(32):
            ok_h = hflash_observe(batch, st_hold, k, units="normalized", unpaired=True)
            for u_a in range(2):
                if k == int(batch.k_first[u_a].item()):
                    err_u = (
                        (ok_h["cv_value"][u_a] - ok_h["cv_target"][u_a]).abs()
                        / ok_h["cv_tol"][u_a].clamp_min(1e-6)
                        * ok_h["cv_mask"][u_a]
                    )
                    step_err_at_kf.append(float(err_u.max().item()))
            st_hold, os_h = hflash_step(batch, st_hold, z_act, k, calm=False)
            st_probe, os_p = hflash_step(batch, st_probe, p_act, k, calm=False)
            hold_losses.append(os_h.loss)
            probe_losses.append(os_p.loss)
        L_h = torch.stack(hold_losses, dim=1)
        L_p = torch.stack(probe_losses, dim=1)
        assert float(L_h[:2, :kf_min].max().item()) < 1e-4, "Active blind units must start calm before k_first"
        assert len(step_err_at_kf) == 2 and min(step_err_at_kf) >= 1.0, (
            f"Expected nonzero setpoint step at k_first, got {step_err_at_kf}"
        )
        assert float(L_h[2:, :].max().item()) < 1e-4, "Pure quiet blind units must stay in-band under Hold"
        assert float(L_p[2:, :].mean().item()) > float(L_h[2:, :].mean().item()) + 1e-3, (
            "Probing on pure quiet blind units must be strictly reward-negative vs sitting silent"
        )

    def test_cold_blind_rollout_update_compact_fallback_and_quiet_op_std_floor(self, tmp_path: Path) -> None:
        tiny_m6 = _make_tiny_m6_policy(seed=616)
        cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "dc_cold_run"),
            steps=1,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=4,
            max_units_24=4,
            group_size=4,
            t_bptt=16,
            t_tail=16,
            max_explore_mvs=2,
            ppo_epochs=2,
            microbatch_units=2,
            op_std_floor=0.5,
            dual_control_blind_prob=1.0,
            use_compact_ms=True,
            eval_mode="none",
            resume=None,
        )
        trainer = RLOOV2Trainer(cfg, model=tiny_m6)

        batch, state, bmeta = build_dual_control_blind_batch(0, cfg, device="cpu", mode="cold_blind")
        ro, rstats = trainer._rollout_crn_group(
            batch,
            state,
            step_idx=0,
            prehistory_steps=int(bmeta["prehistory_steps"]),
            prehistory_mode=str(bmeta["prehistory_mode"]),  # type: ignore[arg-type]
            prior_mode=str(bmeta["prior_mode"]),
            quiet=bool(bmeta["quiet"]),
            unit_quiet_mask=bmeta["unit_quiet_mask"],
            dual_control_mode=str(bmeta["dual_control_mode"]),
            domain=str(bmeta["domain"]),
            family=str(bmeta["family"]),
            env_seed=int(bmeta["env_seed"]),
            wired=bool(bmeta["wired"]),
        )
        # Automatic dual-mode fallback (`compact_ms=False`) on blind `prior_mode="none"` batch
        assert ro["compact_ms"] is False
        assert rstats["compact_ms"] is False
        assert ro["k0"] == 0 and ro["prefix"] is None
        assert ro["exec_noise_std"] == 0.0 and rstats["exec_noise_std"] == 0.0
        assert rstats["prior_mode"] == "none"
        assert rstats["quiet_unit_frac"] == pytest.approx(0.5)
        assert abs(rstats["adv_alive_mean"]) < 1e-4
        assert rstats["adv_alive_max_abs_group_mean"] < 1e-4

        # Verify quiet_mask marks active units False and quiet units True across all G siblings
        qm = ro["quiet_mask"].reshape(4, 4, 16)
        assert not bool(qm[:2].any().item())
        assert bool(qm[2:].all().item())

        # Verify op_std_floor=0.5 suppresses tiny quiet-blind return noise on the quiet half!
        quiet_costs = ro["cost_t"].reshape(4, 4, 16)[2:]
        quiet_alive = ro["alive_pre"].reshape(4, 4, 16)[2:]
        quiet_trip = ro["tripped"].reshape(4, 4, 16)[2:]
        # Scale quiet exploration perturbations down to realistic calm quiet33 level (cost ~ 1e-3)
        calm_quiet_costs = quiet_costs.clamp_max(1e-3) + 1e-4 * torch.arange(4, dtype=torch.float32)[None, :, None]
        raw_q = compute_tail_augmented_rloo_advantages(
            calm_quiet_costs, quiet_alive, quiet_trip, gamma=cfg.gamma, op_std_floor=0.0, adv_clip=cfg.adv_clip
        )
        flr_q = compute_tail_augmented_rloo_advantages(
            calm_quiet_costs, quiet_alive, quiet_trip, gamma=cfg.gamma, op_std_floor=0.5, adv_clip=cfg.adv_clip
        )
        assert float(flr_q.adv.abs().max().item()) < 0.1 * float(raw_q.adv.abs().max().item())
        assert float(flr_q.telemetry["max_abs_alive_mean"]) < 1e-5

        # End-to-end PPO + anchor update with finite losses and grads
        up = trainer.step_update(ro, lr_now=1e-4)
        assert up["compact_ms"] is False
        for key in ("loss_total", "ppo_loss", "anchor_loss", "clip_frac", "approx_kl", "grad_norm"):
            assert math.isfinite(float(up[key])), f"Non-finite {key}={up[key]}"
        assert up["grad_norm"] > 0.0
        for name, p in trainer.model.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite param {name}"

    def test_handover_pi_multi_loop_partial_prior_dual_control_rollout_and_update(self, tmp_path: Path) -> None:
        tiny_m6 = _make_tiny_m6_policy(seed=707)
        cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "dc_pi_run"),
            steps=1,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            max_units_24=1,
            max_units_48=1,
            group_size=4,
            t_bptt=12,
            t_tail=8,
            max_explore_mvs=2,
            ppo_epochs=1,
            microbatch_units=1,
            prefix_choices=(0, 6),
            handover_max_loops=10,
            use_handover_curriculum=False,  # Ensure partial-prior handover works even if global flag is False!
            dual_control_blind_prob=1.0,
            eval_mode="none",
            resume=None,
        )
        trainer = RLOOV2Trainer(cfg, model=tiny_m6)

        batch, state, bmeta = build_dual_control_blind_batch(3, cfg, device="cpu", mode="handover_pi")
        assert RLOO_V2_TRAIN_SEED_MIN <= int(bmeta["env_seed"]) <= RLOO_V2_TRAIN_SEED_MAX
        assert bmeta["prior_mode"] in ("sign_only", "pair_only", "partial_both", "none")
        assert bmeta["prehistory_mode"] in ("pi", "confounded_pi")
        assert int(bmeta["prehistory_steps"]) == 6
        assert bmeta["exec_noise_std"] == 0.0
        assert "continuous_spec" in bmeta

        ro, rstats = trainer._rollout_crn_group(
            batch,
            state,
            step_idx=3,
            prehistory_steps=int(bmeta["prehistory_steps"]),
            prehistory_mode=str(bmeta["prehistory_mode"]),  # type: ignore[arg-type]
            prior_mode=str(bmeta["prior_mode"]),
            quiet=bool(bmeta["quiet"]),
            dual_control_mode=str(bmeta["dual_control_mode"]),
            domain=str(bmeta["domain"]),
            family=str(bmeta["family"]),
            env_seed=int(bmeta["env_seed"]),
            wired=bool(bmeta["wired"]),
        )
        assert ro["k0"] == 6 and ro["prefix"] is not None
        assert rstats["prior_mode"] == bmeta["prior_mode"]
        assert abs(rstats["adv_alive_mean"]) < 1e-4
        up = trainer.step_update(ro, lr_now=1e-4)
        assert math.isfinite(up["ppo_loss"]) and math.isfinite(up["grad_norm"]) and up["grad_norm"] > 0.0

    def test_off_parity_default_zero_and_cli_validation(self, tmp_path: Path) -> None:
        # Default CLI & config keep dual_control_blind_prob=0.0 and arch="auto" for 100% OFF parity
        default_cfg = build_config_from_args(build_arg_parser().parse_args([]))
        assert default_cfg.dual_control_blind_prob == 0.0
        assert default_cfg.arch == "auto"

        parsed_s6210 = build_config_from_args(
            build_arg_parser().parse_args(["--dual-control-blind-prob", "0.15", "--arch", "m7_deep"])
        )
        assert parsed_s6210.dual_control_blind_prob == pytest.approx(0.15)
        assert parsed_s6210.arch == "m7_deep"

        with pytest.raises(ValueError, match="dual_control_blind_prob"):
            RLOOV2TrainConfig(dual_control_blind_prob=-0.01)
        with pytest.raises(ValueError, match="dual_control_blind_prob"):
            RLOOV2TrainConfig(dual_control_blind_prob=1.05)
        with pytest.raises(ValueError, match="Unsupported arch"):
            RLOOV2TrainConfig(arch="invalid_arch")  # type: ignore[arg-type]

        # OFF parity: when dual_control_blind_prob=0.0, _sample_and_build_batch never enters dual-control path
        cfg_off = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "off_parity"),
            steps=1,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            max_units_24=1,
            max_units_48=1,
            max_units_mech=1,
            group_size=2,
            t_bptt=8,
            t_tail=4,
            handover_max_loops=6,
            dual_control_blind_prob=0.0,
            eval_mode="none",
            resume=None,
        )
        tr_off = RLOOV2Trainer(cfg_off, model=_make_tiny_m6_policy(seed=101))
        for si in range(5):
            _, _, meta = tr_off._sample_and_build_batch(si)
            assert meta["domain"] != "hflash_dual_control"
            assert meta.get("dual_control_mode", "none") == "none"


class TestM7DeepPolicyRLOOV2Training:
    def test_m7_deep_init_from_two_step_cpu_train_reload_and_resume(self, tmp_path: Path) -> None:
        tiny_m7 = _make_tiny_m7_deep_policy(seed=2027)
        init_params = {k: v.detach().clone() for k, v in tiny_m7.named_parameters()}
        init_ckpt = tmp_path / "init_m7_deep.pt"
        save_m7_deep_checkpoint(tiny_m7, init_ckpt, checkpoint_step=50)

        out_dir = tmp_path / "m7_deep_run"
        base_kw = dict(
            out_dir=str(out_dir),
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=4,
            t_bptt=12,
            t_tail=8,
            max_explore_mvs=2,
            ppo_epochs=2,
            microbatch_units=1,
            anchor_weight=0.25,
            lr=1e-3,
            lr_warmup_steps=1,
            use_handover_curriculum=False,
            use_compact_ms=True,
            eval_mode="none",
            save_every=1,
        )

        # Architecture guard: requesting arch="m6" on an M7Deep checkpoint raises clearly
        with pytest.raises(ValueError, match="cfg.arch='m6'"):
            RLOOV2Trainer(RLOOV2TrainConfig(init_from=str(init_ckpt), arch="m6", steps=1, resume=None, **base_kw))

        # Autoload M7DeepPolicy via init_from + arch="auto" and run 2 CPU steps (unwired compact + wired prehistory!)
        tr = RLOOV2Trainer(
            RLOOV2TrainConfig(init_from=str(init_ckpt), arch="auto", steps=2, resume=None, **base_kw),
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        assert isinstance(tr.model, M7DeepPolicy)
        assert tr.is_m7_deep is True
        assert tr.policy_arch == "m7_deep"

        summary = tr.train()
        assert summary["completed_step"] == 2

        # Verify parameters genuinely moved and remained 100% finite
        total_delta = 0.0
        for name, p in tr.model.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite M7Deep param after update: {name}"
            total_delta += float((p.detach() - init_params[name]).abs().sum().item())
        assert total_delta > 1e-5, f"M7DeepPolicy parameters failed to update (total_delta={total_delta})"

        # Inspect saved config.json, actor.pt, best_actor.pt, and last.pt metadata & weights_only purity
        cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg_doc["arch"] == "m7_deep"
        assert isinstance(cfg_doc["m7_deep_cfg"], dict)
        assert "m6_cfg" not in cfg_doc

        actor_path = out_dir / "actor.pt"
        last_path = out_dir / "last.pt"
        assert actor_path.is_file() and last_path.is_file()

        raw_actor = torch.load(actor_path, map_location="cpu", weights_only=True)
        assert raw_actor["arch"] == "m7_deep"
        assert isinstance(raw_actor["m7_deep_cfg"], dict)
        assert isinstance(raw_actor["config"], dict)
        assert "state_dict" in raw_actor
        forbidden = ("optimizer", "anchor", "critic", "aux", "oracle", "privileged", "batch", "sim")
        for top_k in raw_actor:
            assert not any(tok in str(top_k).lower() for tok in forbidden), f"Forbidden key in M7 actor.pt: {top_k}"

        raw_last = torch.load(last_path, map_location="cpu", weights_only=False)
        assert raw_last["arch"] == "m7_deep"
        assert isinstance(raw_last["m7_deep_cfg"], dict)
        assert "m6_cfg" not in raw_last

        # Round-trip reload of actor.pt via BOTH load_m7_deep_checkpoint and load_m6_policy_from_checkpoint
        pol_a, meta_a = load_m7_deep_checkpoint(actor_path, device="cpu")
        pol_b, meta_b = load_m6_policy_from_checkpoint(actor_path, device="cpu")
        pol_l, meta_l = load_m6_policy_from_checkpoint(last_path, device="cpu")
        assert isinstance(pol_a, M7DeepPolicy) and isinstance(pol_b, M7DeepPolicy) and isinstance(pol_l, M7DeepPolicy)
        assert meta_b["arch"] == "m7_deep" and meta_l["arch"] == "m7_deep"

        # Wrap reloaded M7DeepPolicy directly in AIOM6PublicController and verify finite closed-loop action
        ctl = AIOM6PublicController(pol_a, device="cpu", units="normalized")
        tkt = _deterministic_two_step_ticket_sampler(0, tr.cfg)
        batch0, st0, _ = build_batch_for_search_ticket(tkt, steps=8, device="cpu")
        obs0 = hflash_observe(batch0, st0, 0, units="normalized", unpaired=False)
        ctl.reset()
        act0 = ctl.act(obs0)
        assert act0.shape == (2, 3) and torch.isfinite(act0).all()

        # Round-trip resume from last.pt WITHOUT init_from (arch="auto", resume="AUTO") -> step 3!
        tr_res = RLOOV2Trainer(
            RLOOV2TrainConfig(init_from=None, arch="auto", steps=3, resume="AUTO", **base_kw),
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        assert isinstance(tr_res.model, M7DeepPolicy)
        summary_res = tr_res.train()
        assert summary_res["completed_step"] == 3
        rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["step"] for r in rows] == [1, 2, 3]
        assert all(r["arch"] == "m7_deep" for r in rows)
        assert all(abs(r["adv_alive_mean"]) < 1e-4 for r in rows)

        # Verify M6Policy deploy format remains 100% preserved (no m7_deep_cfg leak!)
        m6_deploy = tmp_path / "m6_deploy.pt"
        save_rloo_v2_deploy_checkpoint(_make_tiny_m6_policy(seed=33), m6_deploy, checkpoint_step=1)
        raw_m6 = torch.load(m6_deploy, map_location="cpu", weights_only=True)
        assert "m7_deep_cfg" not in raw_m6
        assert "m7_deep" not in str(raw_m6.get("arch", "")).lower()

        # Architecture guard: requesting arch="m7_deep" on an M6 checkpoint raises clearly
        with pytest.raises(ValueError, match="cfg.arch='m7_deep'"):
            RLOOV2Trainer(RLOOV2TrainConfig(init_from=str(m6_deploy), arch="m7_deep", steps=1, resume=None, **base_kw))

        # Fresh --arch m7_deep initialization (without init_from) and best_full720.pt deploy format parity
        tr_fresh_m7 = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / "fresh_m7_deep"),
                init_from=None,
                arch="m7_deep",
                model_size="small",
                steps=0,
                device="cpu",
                bf16=False,
                eval_mode="none",
                resume=None,
            )
        )
        assert isinstance(tr_fresh_m7.model, M7DeepPolicy) and tr_fresh_m7.policy_arch == "m7_deep"
        best_full_path = tmp_path / "best_full720.pt"
        save_rloo_v2_deploy_checkpoint(
            pol_a, best_full_path, checkpoint_step=2, meta={"eval_mode": "full_720", "algo": "rloo_v2"}
        )
        raw_bf = torch.load(best_full_path, map_location="cpu", weights_only=True)
        assert raw_bf["arch"] == "m7_deep" and isinstance(raw_bf["m7_deep_cfg"], dict)
        pol_bf, meta_bf = load_m6_policy_from_checkpoint(best_full_path, device="cpu")
        assert isinstance(pol_bf, M7DeepPolicy) and meta_bf["arch"] == "m7_deep"

    def test_m7_deep_cli_with_dual_control_blind_slice(self, tmp_path: Path) -> None:
        init_ckpt = tmp_path / "tiny_m7_cli_init.pt"
        out_dir = tmp_path / "m7_cli_dc_run"
        save_m7_deep_checkpoint(_make_tiny_m7_deep_policy(seed=909), init_ckpt, checkpoint_step=10)

        rc = rloo_v2_cli_main([
            "--init-from", str(init_ckpt),
            "--arch", "m7_deep",
            "--out-dir", str(out_dir),
            "--steps", "2",
            "--seed", "6210",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--eval-mode", "none",
            "--batch-units", "2",
            "--max-units-24", "2",
            "--max-units-48", "1",
            "--max-units-mech", "1",
            "--group-size", "4",
            "--t-bptt", "12",
            "--t-tail", "8",
            "--microbatch-units", "1",
            "--lr", "1e-4",
            "--prefix-choices", "0,4",
            "--handover-max-loops", "8",
            "--dual-control-blind-prob", "1.0",
            "--save-every", "1",
            "--resume", "",
        ])
        assert rc == 0

        rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["step"] for r in rows] == [1, 2]
        for r in rows:
            assert r["arch"] == "m7_deep"
            assert r["domain"] == "hflash_dual_control"
            assert r["exec_noise_std"] == 0.0
            assert r["dual_control_mode"] in ("cold_blind", "handover_pi", "handover_confounded_pi")
            assert abs(r["adv_alive_mean"]) < 1e-4
            assert math.isfinite(r["ppo_loss"]) and math.isfinite(r["grad_norm"])

        pol, _ = load_m7_deep_checkpoint(out_dir / "actor.pt", device="cpu")
        assert isinstance(pol, M7DeepPolicy)
        cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        en_lbl, zh_lbl = _parse_m6_label("s6210_m7_rloo_v2", cmd="python scripts/train_m6_rloo_v2.py", config=cfg_doc, rows=rows)
        assert "Phase 2 Black-Box RL" in en_lbl
        assert "二阶段纯黑盒强化学习" in zh_lbl
        assert len(_downsample_train_metrics(rows)) == 2


class _LocalScalarDenseCounter(TorchDispatchMode):
    """Runtime guard counting every `aten._local_scalar_dense` host-device synchronization."""

    def __init__(self) -> None:
        super().__init__()
        self.count: int = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None) -> Any:
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class TestG4RooflineBucketingCUDAGraphCompileAndSafety:
    @pytest.mark.parametrize(
        "label,dims,k0,prior_mode,wired",
        [
            ("fixed_12x5_unwired_k0_0", (12, 5, 1, 1), 0, "full", False),
            ("fixed_12x5_wired_k0_4", (12, 5, 1, 1), 4, "full", True),
            ("continuous_7x5_compact_k0_4", (7, 5, 1, 1), 4, "full", False),
            ("continuous_7x5_dual_blind", (7, 5, 1, 1), 0, "none", False),
        ],
    )
    def test_fp32_parity_bucketed_cudagraph_vs_eager(
        self,
        tmp_path: Path,
        label: str,
        dims: tuple[int, int, int, int],
        k0: int,
        prior_mode: str,
        wired: bool,
    ) -> None:
        """Exact FP32 parity (< 1e-5) across rollout actions, returns, adv, losses, and param grads."""
        base_pol = _make_tiny_m6_policy(seed=6210)
        common_kw = dict(
            steps=1,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=4,
            t_bptt=12,
            t_tail=8,
            max_explore_mvs=3,
            ppo_epochs=2,
            target_kl=0.0,
            microbatch_units=1,
            anchor_weight=0.25,
            lr=1e-4,
            use_handover_curriculum=True,
            use_compact_ms=True,
            eval_mode="none",
            resume=None,
        )
        tr_eager = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / f"{label}_eager"),
                shape_bucketing=False,
                cuda_graph_rollout=False,
                compile_model=False,
                **common_kw,
            ),
            model=copy.deepcopy(base_pol),
        )
        tr_fast = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / f"{label}_fast"),
                shape_bucketing=True,
                cuda_graph_rollout=True,
                compile_model=False,
                **common_kw,
            ),
            model=copy.deepcopy(base_pol),
        )
        assert tr_fast._use_shape_bucketing is True
        assert tr_fast._use_cuda_graph_stepper is True
        assert tr_fast._rollout_stepper is not None

        env_seed = RLOO_V2_TRAIN_SEED_MIN + 77_000 + dims[0] * 31 + k0
        wo_seed = RLOO_V2_TRAIN_SEED_MIN + 88_000 + dims[0] * 17
        b_e, s_e, _ = build_hflash_linear_arena_batch(
            batch_units=2,
            dims=dims,
            seed=env_seed,
            steps=k0 + 20,
            device="cpu",
            prior="full",
            family="standard_v2",
            use_work_order=wired,
            wo_seed=wo_seed,
        )
        b_f, s_f, _ = build_hflash_linear_arena_batch(
            batch_units=2,
            dims=dims,
            seed=env_seed,
            steps=k0 + 20,
            device="cpu",
            prior="full",
            family="standard_v2",
            use_work_order=wired,
            wo_seed=wo_seed,
        )

        ro_e, st_e = tr_eager._rollout_crn_group(
            b_e, s_e, step_idx=3, prehistory_steps=k0, prior_mode=prior_mode, wired=wired
        )
        ro_f, st_f = tr_fast._rollout_crn_group(
            b_f, s_f, step_idx=3, prehistory_steps=k0, prior_mode=prior_mode, wired=wired
        )

        assert ro_e["compact_ms"] == ro_f["compact_ms"]
        assert st_f["shape_bucket"] == "12x5"
        for key in ("y_taken", "u_raw", "mu_old", "logp_old", "cost_t", "r_op", "r_surv", "adv"):
            diff = float((ro_e[key] - ro_f[key]).abs().max().item())
            assert diff < 1e-5, f"{label}: rollout[{key}] max_diff={diff:.3e} >= 1e-5"

        # Pre-step anchor loss parity (both == 0 at identity)
        anc_e = tr_eager.evaluate_anchor_loss(ro_e)
        anc_f = tr_fast.evaluate_anchor_loss(ro_f)
        assert anc_e < 1e-12 and anc_f < 1e-12

        # Capture exact epoch-0 parameter gradients right before optimizer.step()
        grads_e: list[dict[str, torch.Tensor]] = []
        grads_f: list[dict[str, torch.Tensor]] = []
        orig_step_e = tr_eager.optimizer.step
        orig_step_f = tr_fast.optimizer.step

        def _cap_e(*a: Any, **kw: Any) -> Any:
            grads_e.append({
                n: p.grad.detach().clone()
                for n, p in tr_eager.model.named_parameters()
                if p.grad is not None
            })
            return orig_step_e(*a, **kw)

        def _cap_f(*a: Any, **kw: Any) -> Any:
            grads_f.append({
                n: p.grad.detach().clone()
                for n, p in tr_fast.model.named_parameters()
                if p.grad is not None
            })
            return orig_step_f(*a, **kw)

        tr_eager.optimizer.step = _cap_e  # type: ignore[method-assign]
        tr_fast.optimizer.step = _cap_f  # type: ignore[method-assign]

        up_e = tr_eager.step_update(ro_e, lr_now=1e-4)
        up_f = tr_fast.step_update(ro_f, lr_now=1e-4)

        assert abs(up_e["ppo_loss"] - up_f["ppo_loss"]) < 1e-5, (
            f"{label}: ppo_loss diff={abs(up_e['ppo_loss'] - up_f['ppo_loss']):.3e}"
        )
        assert abs(up_e["anchor_loss"] - up_f["anchor_loss"]) < 1e-5, (
            f"{label}: anchor_loss diff={abs(up_e['anchor_loss'] - up_f['anchor_loss']):.3e}"
        )
        assert abs(up_e["approx_kl"] - up_f["approx_kl"]) < 1e-5
        assert len(grads_e) == 2 and len(grads_f) == 2

        max_grad_diff = 0.0
        for ep_idx in range(len(grads_e)):
            assert set(grads_e[ep_idx].keys()) == set(grads_f[ep_idx].keys())
            for pname in grads_e[ep_idx]:
                gd = float((grads_e[ep_idx][pname] - grads_f[ep_idx][pname]).abs().max().item())
                assert torch.isfinite(grads_f[ep_idx][pname]).all(), f"Non-finite grad in {pname}"
                max_grad_diff = max(max_grad_diff, gd)
        assert max_grad_diff < 1e-5, f"{label}: max_grad_diff={max_grad_diff:.3e} >= 1e-5"

        # Verify post-update parameter parity (< 1e-5 on all non-cancelled gradients; in blind dual-slot mode
        # `mu_phys = 0.5*(mu_+ - mu_-)` cancels the shared scalar bias `mu_head.3.bias` identically so AdamW
        # amplifies 1e-8 FP32 zero-grad rounding noise by `1/eps`, while policy outputs stay < 1e-5 exact!)
        max_active_param_diff = 0.0
        for (pname, pe), (_, pf) in zip(tr_eager.model.named_parameters(), tr_fast.model.named_parameters()):
            pd = float((pe.detach() - pf.detach()).abs().max().item())
            if ro_e["compact_ms"] or max(
                float(grads_e[0][pname].abs().max().item()),
                float(grads_f[0][pname].abs().max().item()),
            ) >= 1e-6:
                max_active_param_diff = max(max_active_param_diff, pd)
        assert max_active_param_diff < 1e-5, f"{label}: max_active_param_diff={max_active_param_diff:.3e} >= 1e-5"

        # Also verify post-update policy forward outputs match to < 1e-5 (proving zero functional drift!)
        with torch.no_grad():
            hin_chk = tuple(ro_e["obs_features"][k] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
            oe_post = tr_eager.model.forward_seq(*hin_chk, compact_ms=ro_e["compact_ms"])
            of_post = tr_fast.model.forward_seq(*hin_chk, compact_ms=ro_f["compact_ms"])
            for ok in ("mu_phys", "log_std_phys", "a_can"):
                od = float((oe_post[ok] - of_post[ok]).abs().max().item())
                assert od < 1e-5, f"{label}: post-update {ok} diff={od:.3e} >= 1e-5"

    def test_zero_recompile_across_three_continuous_shapes_same_bucket_aot_eager(self, tmp_path: Path) -> None:
        """Stream 3 distinct continuous shapes hitting bucket (12, 5) with compile_model=True -> 0 repeat recompiles."""
        shapes = [(7, 5), (9, 4), (11, 5)]
        for c, m in shapes:
            assert resolve_shape_bucket(c, m, compact_ms=True) == (12, 5)

        dynamo.reset()
        _dynamo_counters.clear()

        seq_compile_count = 0

        def _counting_aot_eager(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
            nonlocal seq_compile_count
            seq_compile_count += 1
            return _aot_eager_backend(gm, example_inputs)

        backend_name = "_rloo_v2_zero_recompile_counting_aot_eager"
        dynamo.register_backend(_counting_aot_eager, name=backend_name)

        cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "compile_zero_recompile"),
            steps=3,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=2,
            t_bptt=8,
            t_tail=4,
            max_explore_mvs=2,
            ppo_epochs=2,
            target_kl=0.0,
            microbatch_units=1,
            lr=1e-4,
            use_handover_curriculum=False,
            use_compact_ms=True,
            shape_bucketing=True,
            cuda_graph_rollout=True,
            compile_model=True,
            compile_backend=backend_name,
            eval_mode="none",
            resume=None,
        )
        trainer = RLOOV2Trainer(cfg, model=_make_tiny_m6_policy(seed=6211))
        assert trainer._use_compile is True
        assert trainer._use_shape_bucketing is True
        assert trainer._rollout_stepper is not None

        seq_counts: list[int] = []
        frame_counts: list[int] = []
        for idx, (c, m) in enumerate(shapes):
            batch, state, _ = build_hflash_linear_arena_batch(
                batch_units=2,
                dims=(c, m, 1, 1),
                seed=RLOO_V2_TRAIN_SEED_MIN + 50_000 + idx * 101,
                steps=12,
                device="cpu",
                prior="full",
                family="standard_v2",
                use_work_order=False,
            )
            ro, rstats = trainer._rollout_crn_group(
                batch, state, step_idx=idx, prehistory_steps=0, prior_mode="full"
            )
            assert ro["compact_ms"] is True
            assert rstats["shape_bucket"] == "12x5"
            up = trainer.step_update(ro, lr_now=1e-4)
            assert math.isfinite(up["ppo_loss"]) and math.isfinite(up["anchor_loss"])
            seq_counts.append(seq_compile_count)
            frame_counts.append(int(_dynamo_counters["frames"]["ok"]))

        # Shape 1 compiles policy + anchor forward_seq + CUDAGraphM6Stepper; Shapes 2 & 3 trigger ZERO repeat recompiles!
        assert seq_counts[0] > 0, "Expected forward_seq (policy + anchor) to compile on shape 1"
        assert seq_counts[1] == seq_counts[0], (
            f"Repeat forward_seq recompile on shape 2 (9x4 -> 12x5): {seq_counts}"
        )
        assert seq_counts[2] == seq_counts[0], (
            f"Repeat forward_seq recompile on shape 3 (11x5 -> 12x5): {seq_counts}"
        )
        assert frame_counts[0] > 0
        assert frame_counts[1] == frame_counts[0], f"Repeat Dynamo frame compile on shape 2: {frame_counts}"
        assert frame_counts[2] == frame_counts[0], f"Repeat Dynamo frame compile on shape 3: {frame_counts}"
        assert sum(_dynamo_counters["graph_break"].values()) == 0, (
            f"Unexpected graph breaks: {dict(_dynamo_counters['graph_break'])}"
        )
        cinfo = trainer._rollout_stepper.cache_info()
        assert cinfo.size == 1 and cinfo.misses == 1
        assert cinfo.backends[trainer._rollout_stepper.active_bucket_key] == "aot_eager"

        trainer.model.uncompile_modules()
        trainer.anchor_model.uncompile_modules()

    @pytest.mark.parametrize("use_fast", [False, True])
    @pytest.mark.parametrize("prior_mode", ["full", "partial_both"])
    def test_zero_per_tick_local_scalar_dense_syncs_in_rollout_crn_group(
        self,
        tmp_path: Path,
        use_fast: bool,
        prior_mode: str,
    ) -> None:
        """Prove EXACTLY 0 per-tick `aten._local_scalar_dense` syncs inside `_rollout_crn_group` (O(1) vs T!)."""
        pol = _make_tiny_m6_policy(seed=31415)

        def _count_rollout_syncs(k0: int, t_bptt: int, t_tail: int) -> int:
            cfg = RLOOV2TrainConfig(
                out_dir=str(tmp_path / f"sync_{use_fast}_{prior_mode}_{k0}_{t_bptt}_{t_tail}"),
                steps=1,
                seed=6210,
                device="cpu",
                bf16=False,
                grad_ckpt=False,
                batch_units=2,
                group_size=2,
                t_bptt=t_bptt,
                t_tail=t_tail,
                max_explore_mvs=2,
                use_handover_curriculum=True,
                use_compact_ms=True,
                shape_bucketing=use_fast,
                cuda_graph_rollout=use_fast,
                compile_model=False,
                eval_mode="none",
                resume=None,
            )
            tr = RLOOV2Trainer(cfg, model=copy.deepcopy(pol))
            batch, state, _ = build_hflash_linear_arena_batch(
                batch_units=2,
                dims=(7, 5, 1, 1),
                seed=RLOO_V2_TRAIN_SEED_MIN + 41_000,
                steps=k0 + t_bptt + t_tail,
                device="cpu",
                prior="full",
                family="standard_v2",
                use_work_order=False,
            )
            # Warm up any one-time stepper bucket creation before measuring steady-state rollout syncs
            if use_fast:
                tr._rollout_crn_group(batch, state.clone(), step_idx=0, prehistory_steps=k0, prior_mode=prior_mode)
            with _LocalScalarDenseCounter() as counter:
                tr._rollout_crn_group(batch, state.clone(), step_idx=0, prehistory_steps=k0, prior_mode=prior_mode)
            return counter.count

        short_syncs = _count_rollout_syncs(k0=2, t_bptt=4, t_tail=4)
        long_syncs = _count_rollout_syncs(k0=8, t_bptt=16, t_tail=12)
        assert long_syncs == short_syncs, (
            f"Per-tick aten._local_scalar_dense sync leak detected (use_fast={use_fast}, prior={prior_mode}): "
            f"short(k0=2,T=4+4)={short_syncs} vs long(k0=8,T=16+12)={long_syncs}"
        )

    def test_edge_count_microbatching_and_m7_deep_fastpath_fallback(self, tmp_path: Path) -> None:
        """Verify `C * Ms` edge-count microbatching stops wide dual OOM (`n38x38` -> mb=1) & M7Deep fallback."""
        cfg = RLOOV2TrainConfig(batch_units=8, group_size=8, microbatch_units=2, eval_mode="none", resume=None)
        # Canonical compact/dual low-edge shapes remain uncapped at microbatch_units * G = 16
        assert _resolve_microbatch_size(64, 12, 5, compact_ms=True, cfg=cfg) == 16
        assert _resolve_microbatch_size(64, 12, 5, compact_ms=False, cfg=cfg) == 16
        # Medium shapes (`24x10`: 240 / 480 edges) -> <= 8
        assert _resolve_microbatch_size(32, 24, 10, compact_ms=True, cfg=cfg) == 8
        assert _resolve_microbatch_size(32, 24, 10, compact_ms=False, cfg=cfg) == 8
        # Wide compact (`48x20`: 960 edges) -> <= 4; wide dual (`48x20`: 1,920 edges) -> <= 2
        assert _resolve_microbatch_size(16, 48, 20, compact_ms=True, cfg=cfg) == 4
        assert _resolve_microbatch_size(16, 48, 20, compact_ms=False, cfg=cfg) == 2
        # `36x36` compact (1,296 edges) -> <= 2; `36x36` dual (2,592 edges) -> 1
        assert _resolve_microbatch_size(16, 36, 36, compact_ms=True, cfg=cfg) == 2
        assert _resolve_microbatch_size(16, 36, 36, compact_ms=False, cfg=cfg) == 1
        # Exact `guomao` OOM case: `n38x38` dual (`C=38 < 40`, `Ms=76 -> 2,888 edges`) MUST cap to mb=1!
        assert _resolve_microbatch_size(16, 38, 38, compact_ms=False, cfg=cfg) == 1
        assert _resolve_microbatch_size(16, 48, 48, compact_ms=True, cfg=cfg) == 1
        assert _resolve_microbatch_size(16, 48, 48, compact_ms=False, cfg=cfg) == 1

        # M7DeepPolicy activates CUDAGraphM7DeepStepper + M7DeepState bucketing + compiled seq/step cleanly!
        m7_cfg = RLOOV2TrainConfig(
            out_dir=str(tmp_path / "m7_fast_stepper"),
            steps=1,
            seed=6210,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=2,
            t_bptt=8,
            t_tail=4,
            max_explore_mvs=2,
            ppo_epochs=1,
            microbatch_units=1,
            shape_bucketing=True,
            cuda_graph_rollout=True,
            compile_model=True,
            eval_mode="none",
            resume=None,
        )
        tr_m7 = RLOOV2Trainer(
            m7_cfg,
            model=_make_tiny_m7_deep_policy(seed=8080),
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        assert tr_m7._use_fast_rollout is True
        assert tr_m7._use_cuda_graph_stepper is True
        assert tr_m7._use_shape_bucketing is True
        assert tr_m7._rollout_stepper is not None
        assert tr_m7._pre_rollout_stepper is not None
        row = tr_m7.train_step(1)
        assert math.isfinite(row["ppo_loss"]) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0
        tr_m7.model.uncompile_modules()
        tr_m7.anchor_model.uncompile_modules()

        # Non-gapless M6Policy (bicausal edge_pipe_mode) still cleanly falls back to eager stepper/bucketing!
        m6_bicausal = M6Policy(
            M6Config(
                d_ch=32, d_edge=16, n_layers=1, n_heads=2, d_ff=64,
                max_lag=16, temp_window=16, obs_version="clean_v2", action_space="box_v2",
                edge_pipe_mode="bicausal",
            )
        )
        tr_bc = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / "m6_bicausal_fallback"),
                steps=1,
                seed=6210,
                device="cpu",
                bf16=False,
                grad_ckpt=False,
                batch_units=2,
                group_size=2,
                t_bptt=6,
                t_tail=2,
                max_explore_mvs=2,
                ppo_epochs=1,
                microbatch_units=1,
                shape_bucketing=True,
                cuda_graph_rollout=True,
                compile_model=False,
                eval_mode="none",
                resume=None,
            ),
            model=m6_bicausal,
            ticket_sampler=_deterministic_two_step_ticket_sampler,
        )
        assert tr_bc._use_fast_rollout is True
        assert tr_bc._use_cuda_graph_stepper is False
        assert tr_bc._use_shape_bucketing is False
        assert tr_bc._rollout_stepper is None

    def test_target_kl_early_stop_dual_mv_frac_and_cli_flags(self, tmp_path: Path) -> None:
        """Verify PPO `target_kl` early-stop guard, `dual_mv_frac` telemetry, and OFF-parity CLI defaults."""
        # 1. CLI defaults stay 100% OFF-parity for perf flags + target_kl=0.015
        cfg_def = build_config_from_args(build_arg_parser().parse_args([]))
        assert cfg_def.shape_bucketing is False
        assert cfg_def.cuda_graph_rollout is False
        assert cfg_def.compile_model is False
        assert cfg_def.target_kl == pytest.approx(0.015)

        cfg_on = build_config_from_args(
            build_arg_parser().parse_args(
                ["--shape-bucketing", "--cuda-graph-rollout", "--compile", "--target-kl", "0.02"]
            )
        )
        assert cfg_on.shape_bucketing is True
        assert cfg_on.cuda_graph_rollout is True
        assert cfg_on.compile_model is True
        assert cfg_on.target_kl == pytest.approx(0.02)

        cfg_off = build_config_from_args(
            build_arg_parser().parse_args(
                ["--no-shape-bucketing", "--no-cuda-graph-rollout", "--no-compile", "--target-kl", "0.0"]
            )
        )
        assert cfg_off.shape_bucketing is False
        assert cfg_off.cuda_graph_rollout is False
        assert cfg_off.compile_model is False
        assert cfg_off.target_kl == 0.0

        with pytest.raises(ValueError, match="target_kl"):
            RLOOV2TrainConfig(target_kl=-0.01)

        # 2. `dual_mv_frac` telemetry: 0.0 on unwired prior=full (compact_ms=True), 1.0 on blind prior=none (compact_ms=False)
        base_pol = _make_tiny_m6_policy(seed=9191)
        tr_kl = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / "kl_guard"),
                steps=1,
                seed=6210,
                device="cpu",
                bf16=False,
                grad_ckpt=False,
                batch_units=2,
                group_size=4,
                t_bptt=12,
                t_tail=8,
                max_explore_mvs=2,
                ppo_epochs=4,
                target_kl=1e-4,
                microbatch_units=1,
                lr=5e-2,
                use_handover_curriculum=False,
                eval_mode="none",
                resume=None,
            ),
            model=copy.deepcopy(base_pol),
        )
        batch, state, _ = build_hflash_linear_arena_batch(
            batch_units=2,
            dims=(6, 3, 1, 1),
            seed=RLOO_V2_TRAIN_SEED_MIN + 66_000,
            steps=20,
            device="cpu",
            prior="full",
            family="standard_v2",
            use_work_order=False,
        )
        ro_full, st_full = tr_kl._rollout_crn_group(batch, state.clone(), step_idx=0, prehistory_steps=0, prior_mode="full")
        assert st_full["compact_ms"] is True and st_full["dual_mv_frac"] == pytest.approx(0.0)
        ro_blind, st_blind = tr_kl._rollout_crn_group(batch, state.clone(), step_idx=0, prehistory_steps=0, prior_mode="none")
        assert st_blind["compact_ms"] is False and st_blind["dual_mv_frac"] == pytest.approx(1.0)

        # 3. Aggressive lr=5e-2 triggers KL spike on epoch 1 -> cleanly breaks remaining epochs & logs kl_early_stop=1!
        up_es = tr_kl.step_update(ro_full, lr_now=5e-2)
        assert up_es["kl_early_stop"] == 1
        assert up_es["ppo_epochs_ran"] == 1
        assert up_es["approx_kl"] > 1e-4
        for p in tr_kl.model.parameters():
            assert torch.isfinite(p).all()

        # 4. Normal lr=1e-4 with default target_kl=0.015 completes all 2 epochs without early stop
        tr_ok = RLOOV2Trainer(
            RLOOV2TrainConfig(
                out_dir=str(tmp_path / "kl_ok"),
                steps=1,
                seed=6210,
                device="cpu",
                bf16=False,
                grad_ckpt=False,
                batch_units=2,
                group_size=4,
                t_bptt=12,
                t_tail=8,
                max_explore_mvs=2,
                ppo_epochs=2,
                target_kl=0.015,
                microbatch_units=1,
                lr=1e-4,
                use_handover_curriculum=False,
                eval_mode="none",
                resume=None,
            ),
            model=copy.deepcopy(base_pol),
        )
        up_ok = tr_ok.step_update(ro_full, lr_now=1e-4)
        assert up_ok["kl_early_stop"] == 0
        assert up_ok["ppo_epochs_ran"] == 2
        assert up_ok["approx_kl"] <= 0.015

    def test_zero_sync_obs_masker_no_neg_zero_signbit_leak(self) -> None:
        """Issue #782: `_make_zero_sync_obs_masker` emits exact `+0.0` (zero `-0.0` signbit leak) with zero per-tick syncs."""
        import random

        B, C, M = 4, 6, 4
        gs = torch.tensor(
            [[-1.0, 1.0, -1.0, -0.0], [1.0, -1.0, -1.0, 1.0], [-1.0, -1.0, 1.0, -0.0], [-1.0, 1.0, -1.0, 1.0]],
            dtype=torch.float32,
        )
        pairing = torch.zeros((B, C, M), dtype=torch.float32)
        pair_sign = torch.zeros((B, C, M), dtype=torch.float32)
        for j in range(M):
            pairing[:, j, j] = 1.0
            pair_sign[:, j, j] = gs[:, j]
            pair_sign[:, (j + 1) % C, j] = -0.0
        obs_ref = {"pairing": pairing, "gain_sign": gs, "pair_sign": pair_sign}

        class _SyncCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.n = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
                if func is torch.ops.aten._local_scalar_dense.default:
                    self.n += 1
                return func(*args, **(kwargs or {}))

        for mode in GENERALIZED_PRIOR_MODES:
            for sp, pp in ((0.0, 0.5), (0.5, 0.5)):
                disc = sample_prior_disclosure_mask(
                    obs_ref, mode, random.Random(782), sign_prob=sp, pair_prob=pp
                )
                masker = _make_zero_sync_obs_masker(disc, None, mode, obs_ref)
                ref_out = apply_generalized_prior_mask(obs_ref, mode, mask=disc)

                with _SyncCounter() as ctr:
                    got = masker(obs_ref)
                assert ctr.n == 0, f"_make_zero_sync_obs_masker({mode}) leaked {ctr.n} host sync(s)!"
                assert set(got.keys()) == set(ref_out.keys())
                for key in ("gain_sign", "pairing", "pair_sign"):
                    if key not in got:
                        continue
                    assert torch.equal(got[key], ref_out[key])
                    if mode != "full":
                        assert int((torch.signbit(got[key]) & (got[key] == 0)).sum()) == 0, (
                            f"_make_zero_sync_obs_masker({mode}, sp={sp}, pp={pp}) leaked -0.0 on {key}!"
                        )
                if mode != "full":
                    masked_s = ~disc.sign_mask
                    if bool(masked_s.any().item()):
                        assert int(torch.signbit(got["gain_sign"][masked_s]).sum()) == 0
                    if "pair_sign" in got:
                        joint_m = disc.pair_mask & disc.sign_mask.unsqueeze(-2)
                        if bool((~joint_m).any().item()):
                            assert int(torch.signbit(got["pair_sign"][~joint_m]).sum()) == 0


def test_rloo_v2_balanced_sampling_profile_and_seed_guard() -> None:
    cfg_bal = RLOOV2TrainConfig(seed=6211, sampling_profile="balanced", include_siso=True, use_mother_graph=True)
    cfg_leg = RLOOV2TrainConfig(seed=6211, sampling_profile="legacy", include_siso=True, use_mother_graph=True)
    n = 200
    t_bal = [sample_rloo_v2_ticket(s, cfg_bal) for s in range(1, n + 1)]
    t_leg = [sample_rloo_v2_ticket(s, cfg_leg) for s in range(1, n + 1)]
    full_bal = sum(1 for t in t_bal if t.prior_mode == "full")
    full_leg = sum(1 for t in t_leg if t.prior_mode == "full")
    lin_bal = sum(1 for t in t_bal if t.domain == "hflash_linear")
    unw_full_lin_bal = sum(1 for t in t_bal if t.domain == "hflash_linear" and t.prior_mode == "full" and not t.use_work_order)
    none_bal = sum(1 for t in t_bal if t.prior_mode == "none")
    assert full_bal >= 90 and full_bal > full_leg * 2, f"expected >=45% full prior, got {full_bal}/{n} vs legacy {full_leg}/{n}"
    assert lin_bal >= 110, f"expected >=55% linear domain, got {lin_bal}/{n}"
    assert unw_full_lin_bal >= 20, f"expected >=10% unwired full linear, got {unw_full_lin_bal}/{n}"
    assert none_bal >= 30, f"expected >=15% blind none prior, got {none_bal}/{n}"
    for t in t_bal:
        assert 10_000_000 <= t.env_seed <= 799_999_999
        assert 10_000_000 <= t.wo_seed <= 799_999_999
        assert 10_000_000 <= t.search_seed <= 799_999_999




