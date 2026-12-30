"""End-to-end & mathematical verification suite for Pure Black-Box `CRN-RLOO v2` Trainer & CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from aio.m5_search.engine import SearchTicket, build_batch_for_search_ticket
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m6.rloo_v2 import (
    ar1_conditional_gaussian_log_prob,
    ar1_sequence_gaussian_log_prob,
    compute_tail_augmented_rloo_advantages,
    sample_ar1_exploration_step,
)
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MAX,
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    assert_train_seed_in_band,
    build_hflash_linear_arena_batch,
    sample_rloo_v2_ticket,
)
from hflash.core.step import observe as hflash_observe
from monitoring.train_status import _downsample_train_metrics, _parse_m6_label
from scripts.train_m6_rloo_v2 import main as rloo_v2_cli_main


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

