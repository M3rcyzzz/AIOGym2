"""Unit & integration tests for CRN-RLOO v2 `y_tanh` anchor, mainline quiet preservation, and `quiet_op_std_floor`."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from aio.m6.model import BOX_V2_CUBIC, BOX_V2_LINEAR, M6Config, M6Policy
from aio.m6.rloo_v2 import (
    CRNRLOOV2Config,
    compute_alive_only_crn_rloo_advantages,
    compute_delta_box_anchor_loss,
    compute_delta_box_anchor_loss_with_breakdown,
    compute_tail_augmented_rloo_advantages,
)
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MAX,
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    sample_rloo_v2_ticket,
)
from scripts.train_m6_rloo_v2 import build_arg_parser, build_config_from_args


def _tiny_policy(seed: int = 123) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_ytanh_quiet_test",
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


def test_ytanh_anchor_near_zero_gradient_gain_and_breakdown() -> None:
    """Prove >100x near-zero gradient restoration of `anchor_space='y_tanh'` vs `'delta_box'` at y_anc=0, y_cur=0.05."""
    mv_mask = torch.ones((1, 1, 1), dtype=torch.bool)
    alive_pre = torch.ones((1, 1), dtype=torch.bool)

    for beta in (0.02, 0.05):
        y_anc = torch.tensor([[[0.0]]], dtype=torch.float32)

        y_db = torch.tensor([[[0.05]]], dtype=torch.float32, requires_grad=True)
        l_db = compute_delta_box_anchor_loss(
            y_db, y_anc, mv_mask, alive_pre, anchor_beta=beta, anchor_space="delta_box"
        )
        l_db.backward()
        assert y_db.grad is not None
        g_db = float(y_db.grad.abs().item())

        y_yt = torch.tensor([[[0.05]]], dtype=torch.float32, requires_grad=True)
        l_yt = compute_delta_box_anchor_loss(
            y_yt, y_anc, mv_mask, alive_pre, anchor_beta=beta, anchor_space="y_tanh"
        )
        l_yt.backward()
        assert y_yt.grad is not None
        g_yt = float(y_yt.grad.abs().item())

        ratio = g_yt / g_db
        print(
            f"[y_tanh vs delta_box @ y_anc=0.0, y_cur=0.05, beta={beta}] "
            f"grad_y_tanh={g_yt:.6f}, grad_delta_box={g_db:.6f}, ratio={ratio:.2f}x"
        )

        # Analytical exact verification:
        #   d_cur = BOX_V2_LINEAR*0.05 + BOX_V2_CUBIC*0.05^3 = 0.0020575 < beta
        #   d(d_cur)/dy = BOX_V2_LINEAR + 3*BOX_V2_CUBIC*0.05^2 = 0.04345
        #   g_db = (d_cur / beta) * dd_dy; g_yt = min(0.05 / beta, 1.0) = 1.0
        d_cur_exact = BOX_V2_LINEAR * 0.05 + BOX_V2_CUBIC * (0.05**3)
        dd_dy_exact = BOX_V2_LINEAR + 3.0 * BOX_V2_CUBIC * (0.05**2)
        g_db_exact = (d_cur_exact / beta) * dd_dy_exact
        assert g_db == pytest.approx(g_db_exact, rel=1e-5)
        assert g_yt == pytest.approx(1.0, rel=1e-5)
        assert ratio > 100.0, f"Expected >100x gradient ratio at beta={beta}, got {ratio:.2f}x"

    # Asymptotic near-zero limit (y_cur = 0.002 -> ~625x = 1 / 0.04^2)
    y_anc0 = torch.tensor([[[0.0]]], dtype=torch.float32)
    y_db0 = torch.tensor([[[0.002]]], dtype=torch.float32, requires_grad=True)
    compute_delta_box_anchor_loss(
        y_db0, y_anc0, mv_mask, alive_pre, anchor_beta=0.02, anchor_space="delta_box"
    ).backward()
    y_yt0 = torch.tensor([[[0.002]]], dtype=torch.float32, requires_grad=True)
    compute_delta_box_anchor_loss(
        y_yt0, y_anc0, mv_mask, alive_pre, anchor_beta=0.02, anchor_space="y_tanh"
    ).backward()
    assert y_db0.grad is not None and y_yt0.grad is not None
    asym_ratio = float(y_yt0.grad.abs().item()) / float(y_db0.grad.abs().item())
    print(f"[y_tanh vs delta_box @ y_anc=0.0, y_cur=0.002, beta=0.02] asymptotic ratio={asym_ratio:.2f}x")
    assert 615.0 < asym_ratio < 626.0

    # Verify sigma-invariance, quiet_thresh in canonical y space, default parity, and quiet/active breakdown
    y_anc_mix = torch.tensor([[[0.01, 0.04, 0.30, -0.60]]], dtype=torch.float32)  # 2 quiet (<0.05), 2 active (>=0.05)
    y_cur_mix = (y_anc_mix + torch.tensor([[[0.04, -0.03, 0.08, -0.10]]])).requires_grad_(True)
    mm_mix = torch.ones((1, 1, 4), dtype=torch.bool)
    al_mix = torch.ones((1, 1), dtype=torch.bool)

    l_def = compute_delta_box_anchor_loss(y_cur_mix, y_anc_mix, mm_mix, al_mix, anchor_beta=0.05)
    l_exp = compute_delta_box_anchor_loss(
        y_cur_mix, y_anc_mix, mm_mix, al_mix, anchor_beta=0.05, anchor_space="delta_box"
    )
    assert float((l_def - l_exp).abs().item()) == 0.0

    l_yt_mix = compute_delta_box_anchor_loss(
        y_cur_mix, y_anc_mix, mm_mix, al_mix,
        anchor_beta=0.05, anchor_space="y_tanh", quiet_mult=3.0, quiet_thresh=0.05,
    )
    l_yt_bd, bd = compute_delta_box_anchor_loss_with_breakdown(
        y_cur_mix, y_anc_mix, mm_mix, al_mix,
        anchor_beta=0.05, anchor_space="y_tanh", quiet_mult=3.0, quiet_thresh=0.05,
    )
    assert float((l_yt_mix - l_yt_bd).abs().item()) == 0.0
    assert bd["anchor_quiet_frac"] == pytest.approx(0.5, abs=1e-6)
    assert bd["quiet_count"] == pytest.approx(2.0)
    assert bd["active_count"] == pytest.approx(2.0)
    # Exact convex-combination identity: p_q * anchor_loss_quiet + (1 - p_q) * anchor_loss_active == loss
    recon = bd["anchor_quiet_frac"] * bd["anchor_loss_quiet"] + (1.0 - bd["anchor_quiet_frac"]) * bd["anchor_loss_active"]
    assert recon == pytest.approx(float(l_yt_bd.item()), rel=1e-6, abs=1e-7)

    # Identity gives exact 0.0 loss and 0.0 breakdown; invalid anchor_space raises ValueError
    l_id, bd_id = compute_delta_box_anchor_loss_with_breakdown(
        y_anc_mix.clone(), y_anc_mix, mm_mix, al_mix, anchor_space="y_tanh"
    )
    assert float(l_id.item()) == 0.0
    assert bd_id["anchor_loss_quiet"] == 0.0 and bd_id["anchor_loss_active"] == 0.0

    with pytest.raises(ValueError, match="anchor_space"):
        compute_delta_box_anchor_loss(y_anc_mix, y_anc_mix, mm_mix, al_mix, anchor_space="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="anchor_space"):
        CRNRLOOV2Config(anchor_space="invalid")  # type: ignore[arg-type]


def test_mainline_quiet_prob_coverage_and_legacy_bit_exact_parity() -> None:
    """Verify `--mainline-quiet-prob 0.30` hits ~25-35% across Slots 0-3 (incl. Slot 1 wired & 48x20) while None matches legacy."""
    cfg_legacy = RLOOV2TrainConfig(
        seed=6219,
        sampling_profile="mainline",
        mainline_quiet_prob=None,
        grad_accum_batches=4,
        batch_units=6,
        max_units_24=4,
        max_units_48=2,
        max_units_mech=3,
    )
    cfg_q30 = RLOOV2TrainConfig(
        seed=6219,
        sampling_profile="mainline",
        mainline_quiet_prob=0.30,
        grad_accum_batches=4,
        batch_units=6,
        max_units_24=4,
        max_units_48=2,
        max_units_mech=3,
    )

    n_draws = 400
    slot_quiet_legacy = [0, 0, 0, 0]
    slot_quiet_q30 = [0, 0, 0, 0]
    n_48x20_quiet = 0
    n_slot1_wired_quiet = 0
    n_slot1_fault_quiet = 0

    for idx in range(n_draws):
        slot = idx % 4
        t_leg = sample_rloo_v2_ticket(idx, cfg_legacy)
        t_q30 = sample_rloo_v2_ticket(idx, cfg_q30)

        # Every non-quiet field (domain, family, shape, seeds, prior_mode, wired, etc.) stays bit-identical!
        assert t_leg.domain == t_q30.domain
        assert t_leg.family == t_q30.family
        assert t_leg.shape == t_q30.shape
        assert t_leg.prior_mode == t_q30.prior_mode
        assert t_leg.use_work_order == t_q30.use_work_order
        assert t_leg.env_seed == t_q30.env_seed
        assert t_leg.wo_seed == t_q30.wo_seed
        assert t_leg.search_seed == t_q30.search_seed
        assert RLOO_V2_TRAIN_SEED_MIN <= t_q30.env_seed <= RLOO_V2_TRAIN_SEED_MAX

        if t_leg.quiet:
            slot_quiet_legacy[slot] += 1
        if t_q30.quiet:
            slot_quiet_q30[slot] += 1
            assert t_q30.family != "safety_trip_unstable"
            if t_q30.shape == "48x20":
                n_48x20_quiet += 1
            if slot == 1:
                assert t_q30.use_work_order is True
                n_slot1_wired_quiet += 1
                if t_q30.family == "multi_fault_stress":
                    n_slot1_fault_quiet += 1

    # Legacy exact checks: Slot 1 is 0% quiet, overall quiet is ~9-12%
    assert slot_quiet_legacy[1] == 0
    leg_frac = sum(slot_quiet_legacy) / float(n_draws)
    assert 0.05 <= leg_frac <= 0.16, f"Unexpected legacy mainline quiet fraction: {leg_frac:.3f}"

    # Verify bit-exact parity of legacy default vs explicit None across repeated calls
    cfg_default = RLOOV2TrainConfig(
        seed=6219, sampling_profile="mainline", grad_accum_batches=4,
        batch_units=6, max_units_24=4, max_units_48=2, max_units_mech=3,
    )
    assert cfg_default.mainline_quiet_prob is None
    for idx in range(64):
        assert sample_rloo_v2_ticket(idx, cfg_default) == sample_rloo_v2_ticket(idx, cfg_legacy)

    # New mainline_quiet_prob=0.30 checks: ~25-35% overall and present across all 4 slots + wired + 48x20
    q30_frac = sum(slot_quiet_q30) / float(n_draws)
    slot_fracs = [c / float(n_draws // 4) for c in slot_quiet_q30]
    print(
        f"[mainline_quiet_prob=0.30] total={q30_frac:.3f}, per_slot={slot_fracs}, "
        f"slot1_wired_quiet={n_slot1_wired_quiet}, slot1_fault_quiet={n_slot1_fault_quiet}, "
        f"48x20_quiet={n_48x20_quiet}"
    )
    assert 0.25 <= q30_frac <= 0.35, f"Expected overall quiet fraction in [0.25, 0.35], got {q30_frac:.3f}"
    for s_i, sf in enumerate(slot_fracs):
        assert 0.18 <= sf <= 0.42, f"Slot {s_i} quiet fraction out of range: {sf:.3f}"
    assert n_slot1_wired_quiet >= 18
    assert n_slot1_fault_quiet >= 5
    assert n_48x20_quiet >= 8

    with pytest.raises(ValueError, match="mainline_quiet_prob"):
        RLOOV2TrainConfig(mainline_quiet_prob=1.2)
    with pytest.raises(ValueError, match="mainline_quiet_prob"):
        RLOOV2TrainConfig(mainline_quiet_prob=-0.1)


def test_quiet_op_std_floor_preserves_zero_mean_and_boosts_quiet_anti_chatter() -> None:
    """Verify `--quiet-op-std-floor 0.05` preserves exact E[adv|alive]==0 and strengthens quiet units without altering active units."""
    u_dim, g_dim, t_bptt, t_tail = 6, 8, 48, 24
    t_full = t_bptt + t_tail
    g_rank = torch.arange(g_dim, dtype=torch.float32)[None, :, None]  # fork 0 = lowest cost, fork 7 = highest cost

    op_cost = torch.zeros((u_dim, g_dim, t_full), dtype=torch.float32)
    # Unit 0: active high-spread unit (sd_v >> 0.5)
    op_cost[0] = 0.5 + 0.06 * g_rank
    # Unit 1: active moderate-spread unit (sd_v ~ 0.30 < 0.5 — MUST stay bit-identical!)
    op_cost[1] = 0.2 + 0.0020 * g_rank
    # Units 2, 3, 4: quiet units with realistic AR(1) chatter spread (sd_v ~ 0.05..0.30)
    op_cost[2] = 0.001 + 0.0005 * g_rank   # sd_v ~ 0.075
    op_cost[3] = 0.001 + 0.0012 * g_rank   # sd_v ~ 0.18
    op_cost[4] = 0.001 + 0.0020 * g_rank   # sd_v ~ 0.30
    # Unit 5: quiet unit where fork 7 trips at t=20 (mixed survival + operational LOO)
    op_cost[5] = 0.001 + 0.0010 * g_rank

    alive_pre = torch.ones((u_dim, g_dim, t_full), dtype=torch.bool)
    tripped = torch.zeros((u_dim, g_dim, t_full), dtype=torch.bool)
    tripped[5, 7, 20] = True
    op_cost[5, 7, 20:] = 500.0
    alive_pre[5, 7, 21:] = False

    unit_quiet_mask = torch.tensor([False, False, True, True, True, True], dtype=torch.bool)

    out_base = compute_alive_only_crn_rloo_advantages(
        op_cost, alive_pre, tripped, gamma=0.996, survival_weight=4.0, op_std_floor=0.5, adv_clip=4.0
    )
    out_q = compute_alive_only_crn_rloo_advantages(
        op_cost, alive_pre, tripped, gamma=0.996, survival_weight=4.0,
        op_std_floor=0.5, quiet_op_std_floor=0.05, unit_quiet_mask=unit_quiet_mask, adv_clip=4.0,
    )

    # 1. Exact zero-mean E[adv | alive_pre] == 0 across ALL (u, t) with n_alive >= 2
    assert out_q.telemetry["max_abs_alive_mean"] < 1e-6
    for u in range(u_dim):
        for t in range(t_full):
            al = alive_pre[u, :, t]
            if int(al.sum().item()) >= 2:
                assert abs(float(out_q.adv[u, al, t].mean().item())) < 1e-6
                assert abs(float(out_q.adv_op[u, al, t].mean().item())) < 1e-6

    # 2. Active units (units 0 AND 1, even when unit 1 has sd_v < 0.5) are 100% bit-for-bit unchanged!
    assert torch.equal(out_q.adv[:2], out_base.adv[:2])
    assert torch.equal(out_q.adv_op[:2], out_base.adv_op[:2])
    assert torch.equal(out_q.adv_surv, out_base.adv_surv)

    # 3. Quiet units (units 2, 3, 4) gain strong anti-chatter RL signal (silent fork 0 strictly positive, boosted >= 1.5x..5x)
    for u in (2, 3, 4):
        base_mag = float(out_base.adv_op[u, :, 0].abs().max().item())
        q_mag = float(out_q.adv_op[u, :, 0].abs().max().item())
        boost = q_mag / max(base_mag, 1e-12)
        print(f"[quiet_op_std_floor=0.05 unit={u}] adv_op_max: base={base_mag:.4f} -> quiet_floor={q_mag:.4f} ({boost:.2f}x)")
        assert q_mag > base_mag * 1.5, f"Unit {u}: expected >=1.5x boost, got {boost:.2f}x"
        # Lowest-chatter fork 0 must be strictly positive; highest-chatter fork 7 strictly negative
        assert float(out_q.adv[u, 0, 0].item()) > 0.5
        assert float(out_q.adv[u, -1, 0].item()) < -0.5

    # 4. Tail-augmented wrapper parity with full-horizon call
    out_tail = compute_tail_augmented_rloo_advantages(
        op_cost[:, :, :t_bptt], alive_pre[:, :, :t_bptt], tripped[:, :, :t_bptt],
        tail_op_cost=op_cost[:, :, t_bptt:], tail_alive_pre=alive_pre[:, :, t_bptt:], tail_tripped=tripped[:, :, t_bptt:],
        gamma=0.996, survival_weight=4.0, op_std_floor=0.5,
        quiet_op_std_floor=0.05, unit_quiet_mask=unit_quiet_mask, adv_clip=4.0,
    )
    assert torch.allclose(out_tail.adv, out_q.adv[:, :, :t_bptt], atol=1e-6)
    assert out_tail.telemetry["max_abs_alive_mean"] < 1e-6

    # 5. Reject sibling-varying floor/mask (would break exact zero-mean) and negative floor
    with pytest.raises(ValueError, match="sibling-invariant"):
        compute_alive_only_crn_rloo_advantages(
            op_cost, alive_pre, tripped, op_std_floor=torch.ones((u_dim, g_dim, t_full))
        )
    with pytest.raises(ValueError, match="quiet_op_std_floor"):
        compute_alive_only_crn_rloo_advantages(
            op_cost, alive_pre, tripped, op_std_floor=0.5, quiet_op_std_floor=-0.01, unit_quiet_mask=unit_quiet_mask
        )


def test_rloo_v2_trainer_smoke_cpu_grad_accum_4_ytanh_quiet(tmp_path: Path) -> None:
    """End-to-end CPU smoke test with CLI parsing, grad_accum=4, anchor_space='y_tanh', mainline_quiet_prob=0.30, quiet_op_std_floor=0.05."""
    out_dir = tmp_path / "smoke_ytanh_quiet"
    args = build_arg_parser().parse_args(
        [
            "--out-dir", str(out_dir),
            "--steps", "2",
            "--seed", "6221",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--batch-units", "1",
            "--max-units-24", "1",
            "--max-units-48", "1",
            "--max-units-mech", "1",
            "--group-size", "2",
            "--t-bptt", "8",
            "--t-tail", "4",
            "--prefix-choices", "0",
            "--ppo-epochs", "2",
            "--target-kl", "0.0",
            "--grad-accum-batches", "4",
            "--sampling-profile", "mainline",
            "--mainline-quiet-prob", "0.30",
            "--anchor-space", "y_tanh",
            "--anchor-weight", "0.4",
            "--anchor-beta", "0.05",
            "--anchor-quiet-mult", "3.0",
            "--anchor-quiet-thresh", "0.05",
            "--op-std-floor", "0.5",
            "--quiet-op-std-floor", "0.05",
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
    assert cfg.anchor_space == "y_tanh"
    assert cfg.mainline_quiet_prob == pytest.approx(0.30)
    assert cfg.quiet_op_std_floor == pytest.approx(0.05)
    assert cfg.grad_accum_batches == 4
    assert cfg.sampling_profile == "mainline"

    pol = _tiny_policy(seed=303)
    tr = RLOOV2Trainer(cfg, model=copy.deepcopy(pol))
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
        assert row["grad_accum_batches"] == 4
        assert row["anchor_space"] == "y_tanh"
        for k in (
            "loss_total", "ppo_loss", "anchor_loss", "anchor_loss_ep0",
            "anchor_loss_quiet", "anchor_loss_active", "grad_norm", "approx_kl",
        ):
            assert math.isfinite(float(row[k])), f"Step {idx}: non-finite {k}={row[k]}"
        assert float(row["grad_norm"]) > 0.0
        assert float(row["anchor_loss"]) >= 0.0
        assert float(row["anchor_loss_quiet"]) >= 0.0
        assert float(row["anchor_loss_active"]) >= 0.0
        assert float(row["adv_alive_max_abs_group_mean"]) < 1e-5

    # Step 1 starts at identity (model == anchor -> ep0 anchor == 0); Step 2 reflects post-step policy movement
    assert float(rows[0]["anchor_loss_ep0"]) < 1e-12
    assert float(rows[1]["anchor_loss_ep0"]) > 0.0

    # Config persisted cleanly with all three new flags
    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["train_cfg"]["anchor_space"] == "y_tanh"
    assert cfg_doc["train_cfg"]["mainline_quiet_prob"] == pytest.approx(0.30)
    assert cfg_doc["train_cfg"]["quiet_op_std_floor"] == pytest.approx(0.05)

    # All model parameters remain strictly finite after end-to-end updates
    for name, p in tr.model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter after training: {name}"

    # Verify evaluate_anchor_loss respects anchor_space ("y_tanh" > "delta_box" on small policy drift)
    b0, st0, m0 = tr._sample_and_build_batch(0)
    ro_eval, _ = tr._rollout_crn_group(
        b0, st0, step_idx=0, prehistory_steps=0, prior_mode=str(m0["prior_mode"]),
        quiet=True, domain=str(m0["domain"]), family=str(m0["family"]),
        env_seed=int(m0["env_seed"]), wired=bool(m0["wired"]),
    )
    anc_yt = tr.evaluate_anchor_loss(ro_eval)
    tr.cfg.anchor_space = "delta_box"
    anc_db = tr.evaluate_anchor_loss(ro_eval)
    assert math.isfinite(anc_yt) and math.isfinite(anc_db)
    assert anc_yt > anc_db > 0.0, f"Expected y_tanh anchor ({anc_yt}) > delta_box anchor ({anc_db}) > 0"

    # Verify trainer-level quiet_op_std_floor wiring: active rollout (quiet=False) is bit-identical to quiet_op_std_floor=None
    tr.cfg.anchor_space = "y_tanh"
    ro_act_qf, _ = tr._rollout_crn_group(
        b0, st0, step_idx=7, prehistory_steps=0, prior_mode=str(m0["prior_mode"]),
        quiet=False, domain=str(m0["domain"]), family=str(m0["family"]),
        env_seed=int(m0["env_seed"]), wired=bool(m0["wired"]),
    )
    tr.cfg.quiet_op_std_floor = None
    ro_act_none, _ = tr._rollout_crn_group(
        b0, st0, step_idx=7, prehistory_steps=0, prior_mode=str(m0["prior_mode"]),
        quiet=False, domain=str(m0["domain"]), family=str(m0["family"]),
        env_seed=int(m0["env_seed"]), wired=bool(m0["wired"]),
    )
    assert torch.equal(ro_act_qf["adv"], ro_act_none["adv"])


