"""Unit & integration tests for Swarm S11 CRN-RLOO v2 causal stability fixes:
  1. `surv_std_floor`: damps tiny all-tripped survival spread (~15x at sd_surv=0.01, floor=0.15)
     while leaving real mixed-survival contrast (sd_surv~0.50) untouched and preserving exact
     zero-mean `E[adv_surv | alive_pre] == 0`.
  2. `--exclude-unstable-trip`: filters `safety_trip_unstable` out of all linear decks.
  3. `--sampling-profile mainline_v2`: 0/400 `safety_trip_unstable`, ~20-25% `long_delay_rhp`
     across slots (33% Slot 0 across k0=0/32/64/128), >=30% `hflash_mech` in Slot 3 including
     `excstr` and `exothermic_cstr_direct`, respects `mainline_quiet_prob=0.25`, protects
     Slots 0-2 from `dual_control` / `handover_continuous`, and keeps `mainline` bit-exact.
  4. End-to-end CPU `RLOOV2Trainer` smoke test with `sampling_profile="mainline_v2"`,
     `surv_std_floor=0.15`, `anchor_space="y_tanh"`, `ar1_rho=0.80`, `grad_accum_batches=4`.
"""
from __future__ import annotations

from collections import Counter
import copy
import math
from pathlib import Path

import pytest
import torch

from aio.m4.m5_trainer import M5_LINEAR_FAMILIES, M5_TRAIN_MECH_PLANTS
from aio.m6.model import M6Config, M6Policy
from aio.m6.rloo_v2 import (
    CRNRLOOV2Config,
    compute_alive_only_crn_rloo_advantages,
    compute_tail_augmented_rloo_advantages,
)
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MAX,
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    _is_continuous_handover_step,
    _is_dual_control_step,
    sample_rloo_v2_ticket,
)
from scripts.train_m6_rloo_v2 import build_arg_parser, build_config_from_args


def _tiny_policy(seed: int = 311) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_s11_causal_test",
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


def test_surv_std_floor_damps_all_tripped_preserves_zero_mean_and_mixed_contrast() -> None:
    """Verify `surv_std_floor=0.15` damps tiny all-tripped spread (~15x), preserves zero-mean, leaves sd_surv~0.50 untouched."""
    # Config defaults & validation
    assert CRNRLOOV2Config().surv_std_floor == 0.0
    assert CRNRLOOV2Config(surv_std_floor=0.15).surv_std_floor == pytest.approx(0.15)
    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="surv_std_floor"):
            CRNRLOOV2Config(surv_std_floor=bad)

    u_dim, g_dim, t_bptt, t_tail = 3, 8, 60, 40
    t_full = t_bptt + t_tail
    eps = 1e-4

    op_cost = torch.full((u_dim, g_dim, t_full), 0.25, dtype=torch.float32)
    op_cost[2] += 0.05 * torch.arange(g_dim, dtype=torch.float32)[:, None]
    alive_pre = torch.ones((u_dim, g_dim, t_full), dtype=torch.bool)
    tripped = torch.zeros((u_dim, g_dim, t_full), dtype=torch.bool)

    # Unit 0: ALL-tripped closely clustered (4 forks trip at k=30, 4 forks trip at k=34 on T=100 -> sd_surv ≈ 0.01!)
    for g in range(g_dim):
        k_trip = 30 if g < (g_dim // 2) else 34
        tripped[0, g, k_trip:] = True
        alive_pre[0, g, (k_trip + 1) :] = False

    # Unit 1: Genuine MIXED-survival contrast (4 forks survive full horizon r_surv=1.0, 4 forks trip at k=2 -> sd_surv ≈ 0.49!)
    for g in range(g_dim // 2):
        tripped[1, g, 2:] = True
        alive_pre[1, g, 3:] = False

    # Unit 2: All-surviving unit (zero trips -> adv_surv == 0 everywhere, adv_op untouched)

    # Invalid surv_std_floor raises ValueError
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="surv_std_floor"):
            compute_alive_only_crn_rloo_advantages(op_cost, alive_pre, tripped, surv_std_floor=bad)

    # Default parity: omitting surv_std_floor is bit-exact identical to surv_std_floor=0.0
    out_def = compute_alive_only_crn_rloo_advantages(
        op_cost, alive_pre, tripped, gamma=0.996, survival_weight=4.0, survival_clip=4.0, adv_clip=4.0, eps=eps
    )
    out_f0 = compute_alive_only_crn_rloo_advantages(
        op_cost,
        alive_pre,
        tripped,
        gamma=0.996,
        survival_weight=4.0,
        survival_clip=4.0,
        surv_std_floor=0.0,
        adv_clip=4.0,
        eps=eps,
    )
    assert torch.equal(out_def.adv_surv, out_f0.adv_surv)
    assert torch.equal(out_def.adv, out_f0.adv)

    out_f15 = compute_alive_only_crn_rloo_advantages(
        op_cost,
        alive_pre,
        tripped,
        gamma=0.996,
        survival_weight=4.0,
        survival_clip=4.0,
        surv_std_floor=0.15,
        adv_clip=4.0,
        eps=eps,
    )

    # 1. Exact zero-mean E[adv_surv | alive_pre] == 0 and E[adv | alive_pre] == 0 at EVERY (u, t) with n_alive >= 2
    for u in range(u_dim):
        for t in range(t_full):
            al_m = alive_pre[u, :, t]
            if int(al_m.sum().item()) >= 2:
                m_surv = float(out_f15.adv_surv[u, al_m, t].mean().item())
                m_comb = float(out_f15.adv[u, al_m, t].mean().item())
                assert abs(m_surv) < 1e-6, f"Nonzero adv_surv mean at (u={u}, t={t}): {m_surv}"
                assert abs(m_comb) < 1e-6, f"Nonzero adv mean at (u={u}, t={t}): {m_comb}"
    assert out_f15.telemetry["max_abs_alive_mean"] < 1e-6

    # 2. Unit 0 (all-tripped tiny spread sd_surv ≈ 0.01): damped ~15x vs surv_std_floor=0.0!
    sd_u0_t0 = float(out_f0.r_surv[0, :, 0].std(unbiased=False).item())
    assert 0.008 <= sd_u0_t0 <= 0.012, f"Expected unit 0 sd_surv ~ 0.01, got {sd_u0_t0:.5f}"
    expected_damp = (0.15 + eps) / (sd_u0_t0 + eps)
    mag_f0 = float(out_f0.adv_surv[0, :, 0].abs().max().item())
    mag_f15 = float(out_f15.adv_surv[0, :, 0].abs().max().item())
    actual_damp = mag_f0 / mag_f15
    assert actual_damp == pytest.approx(expected_damp, rel=1e-4)
    assert 13.0 <= actual_damp <= 17.0, f"Expected ~15x damping at sd_surv~0.01, got {actual_damp:.2f}x"
    # Combined advantage on all-tripped unit (adv_op == 0) is also damped without saturating to +-4.0!
    assert float(out_f0.adv[0, :, 0].abs().max().item()) == pytest.approx(4.0, abs=1e-5)
    assert float(out_f15.adv[0, :, 0].abs().max().item()) < 0.5

    # 3. Unit 1 (real mixed-survival contrast sd_surv ≈ 0.50): COMPLETELY UNTOUCHED (bit-exact)!
    sd_u1_t0 = float(out_f0.r_surv[1, :, 0].std(unbiased=False).item())
    assert 0.45 <= sd_u1_t0 <= 0.51, f"Expected unit 1 sd_surv ~ 0.50, got {sd_u1_t0:.5f}"
    assert torch.equal(out_f15.adv_surv[1, :, 0], out_f0.adv_surv[1, :, 0])
    assert torch.equal(out_f15.adv[1, :, 0], out_f0.adv[1, :, 0])

    # 4. Unit 2 (all-surviving): adv_surv == 0 and adv_op bit-exact identical
    assert float(out_f15.adv_surv[2].abs().max().item()) == 0.0
    assert torch.equal(out_f15.adv_op[2], out_f0.adv_op[2])
    assert torch.equal(out_f15.adv[2], out_f0.adv[2])

    # 5. Tail-augmented wrapper parity with full-horizon compute_alive_only_crn_rloo_advantages
    tail_out = compute_tail_augmented_rloo_advantages(
        op_cost[..., :t_bptt],
        alive_pre[..., :t_bptt],
        tripped[..., :t_bptt],
        tail_op_cost=op_cost[..., t_bptt:],
        tail_alive_pre=alive_pre[..., t_bptt:],
        tail_tripped=tripped[..., t_bptt:],
        gamma=0.996,
        survival_weight=4.0,
        survival_clip=4.0,
        surv_std_floor=0.15,
        adv_clip=4.0,
        eps=eps,
    )
    assert torch.equal(tail_out.adv_surv, out_f15.adv_surv[..., :t_bptt])
    assert torch.equal(tail_out.adv, out_f15.adv[..., :t_bptt])


def test_exclude_unstable_trip_mainline_v2_decks_and_mainline_bit_exact_parity() -> None:
    """Verify `--exclude-unstable-trip`, `--sampling-profile mainline_v2` coverage, quiet_prob=0.25, and bit-exact `mainline`."""
    n_draws = 400

    # 1. Bit-exact parity for legacy, balanced, and mainline with default exclude_unstable_trip=False
    for prof in ("legacy", "balanced", "mainline"):
        cfg_def = RLOOV2TrainConfig(seed=6220, sampling_profile=prof)  # type: ignore[arg-type]
        cfg_exp = RLOOV2TrainConfig(
            seed=6220,
            sampling_profile=prof,  # type: ignore[arg-type]
            exclude_unstable_trip=False,
            surv_std_floor=0.0,
        )
        assert cfg_def.exclude_unstable_trip is False
        assert cfg_def.surv_std_floor == 0.0
        n_unstable_default = 0
        for idx in range(n_draws):
            t_a = sample_rloo_v2_ticket(idx, cfg_def)
            t_b = sample_rloo_v2_ticket(idx, cfg_exp)
            assert t_a == t_b
            if t_a.family == "safety_trip_unstable":
                n_unstable_default += 1
        assert n_unstable_default > 0, f"Expected default {prof} (exclude_unstable_trip=False) to sample safety_trip_unstable"

        # With exclude_unstable_trip=True: strictly 0/400 safety_trip_unstable!
        cfg_no_u = RLOOV2TrainConfig(
            seed=6220,
            sampling_profile=prof,  # type: ignore[arg-type]
            exclude_unstable_trip=True,
        )
        for idx in range(n_draws):
            tkt = sample_rloo_v2_ticket(idx, cfg_no_u)
            assert tkt.family != "safety_trip_unstable"
            assert RLOO_V2_TRAIN_SEED_MIN <= tkt.env_seed <= RLOO_V2_TRAIN_SEED_MAX

    # Explicit bit-exact spot check that `mainline` Slot 0/1/3 stay unchanged when exclude_unstable_trip=True
    cfg_ml_0 = RLOOV2TrainConfig(seed=6220, sampling_profile="mainline", exclude_unstable_trip=False)
    cfg_ml_1 = RLOOV2TrainConfig(seed=6220, sampling_profile="mainline", exclude_unstable_trip=True)
    for idx in range(120):
        if (idx % 4) != 2:
            assert sample_rloo_v2_ticket(idx, cfg_ml_0) == sample_rloo_v2_ticket(idx, cfg_ml_1)

    # 2. `mainline_v2` comprehensive 400-draw verification (with mainline_quiet_prob=0.25)
    cfg_v2 = RLOOV2TrainConfig(
        seed=6220,
        sampling_profile="mainline_v2",
        mainline_quiet_prob=0.25,
        grad_accum_batches=4,
        use_handover_curriculum=True,
        handover_continuous_prob=0.50,
        dual_control_blind_prob=0.50,
        prefix_choices=(0, 32, 64, 128),
        batch_units=6,
        max_units_24=4,
        max_units_48=2,
        max_units_mech=3,
    )

    s0_fams: Counter[str] = Counter()
    s0_rhp_k0s: set[int] = set()
    s1_fams: Counter[str] = Counter()
    s1_shapes: set[str] = set()
    s2_fams: Counter[str] = Counter()
    s2_shapes: set[str] = set()
    s3_doms: Counter[str] = Counter()
    s3_mech_plants: Counter[str] = Counter()
    slot_quiet = [0, 0, 0, 0]
    n_rhp_total = 0
    n_unstable_total = 0
    n_48x20_quiet = 0
    n_slot1_wired_quiet = 0

    for idx in range(n_draws):
        slot = idx % 4
        # Slots 0, 1, 2 must NEVER be stolen by dual_control or continuous handover!
        if slot in (0, 1, 2):
            assert not _is_dual_control_step(idx, cfg_v2)
            assert not _is_continuous_handover_step(idx, cfg_v2)

        tkt = sample_rloo_v2_ticket(idx, cfg_v2)
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.env_seed <= RLOO_V2_TRAIN_SEED_MAX
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.wo_seed <= RLOO_V2_TRAIN_SEED_MAX
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.search_seed <= RLOO_V2_TRAIN_SEED_MAX

        if tkt.family == "safety_trip_unstable":
            n_unstable_total += 1
        if tkt.family == "long_delay_rhp":
            n_rhp_total += 1
        if tkt.quiet:
            slot_quiet[slot] += 1
            if tkt.shape == "48x20":
                n_48x20_quiet += 1
            if slot == 1:
                n_slot1_wired_quiet += 1

        if slot == 0:
            assert tkt.domain == "hflash_linear"
            assert tkt.prior_mode == "full"
            assert tkt.use_work_order is False
            s0_fams[tkt.family] += 1
            if tkt.family == "long_delay_rhp":
                s0_rhp_k0s.add(tkt.prehistory_steps)
        elif slot == 1:
            assert tkt.domain == "hflash_linear"
            assert tkt.use_work_order is True
            s1_fams[tkt.family] += 1
            s1_shapes.add(tkt.shape)
        elif slot == 2:
            assert tkt.domain == "hflash_linear"
            s2_fams[tkt.family] += 1
            s2_shapes.add(tkt.shape)
        else:
            if tkt.domain == "hflash_linear":
                assert tkt.prior_mode == "none"
                assert tkt.prehistory_mode == "prbs"
                assert tkt.use_work_order is False
                s3_doms["hflash_blind"] += 1
            else:
                s3_doms[tkt.domain] += 1
                if tkt.domain == "hflash_mech":
                    s3_mech_plants[tkt.family] += 1

    # Zero safety_trip_unstable across all 400 draws
    assert n_unstable_total == 0

    # Slot 0: exact core linear set, ~33% long_delay_rhp covering all k0=0/32/64/128
    assert set(s0_fams.keys()) == {
        "standard_v2",
        "boundary_park",
        "long_delay_rhp",
        "step_load_shock",
        "ill_conditioned_rga",
    }
    assert 31 <= s0_fams["long_delay_rhp"] <= 35
    assert s0_rhp_k0s == {0, 32, 64, 128}

    # Slot 1: wired normal + multi_fault_stress + long_delay_rhp, same Slot 1 shapes
    assert s1_shapes == {"12x5", "24x10"}
    assert s1_fams["multi_fault_stress"] >= 20
    assert s1_fams["long_delay_rhp"] >= 20

    # Slot 2: broad multi-scale linear generalist covering all 13 non-unstable families & all 5 shapes
    assert s2_shapes == {"12x5", "24x10", "48x20", "2x2", "1x1"}
    expected_non_unstable = set(M5_LINEAR_FAMILIES) - {"safety_trip_unstable"}
    assert set(s2_fams.keys()) == expected_non_unstable

    # Overall long_delay_rhp across all 400 draws in [20%, 25%]
    rhp_frac = n_rhp_total / float(n_draws)
    assert 0.20 <= rhp_frac <= 0.25, f"Expected ~20-25% long_delay_rhp across slots, got {rhp_frac:.3f} ({n_rhp_total}/400)"

    # Slot 3: >= 30% hflash_mech (exact 40%), plus blind=25%, comp=20%, mother=15%
    assert s3_doms["hflash_mech"] == 40
    assert s3_doms["hflash_blind"] == 25
    assert s3_doms["hflash_comp"] == 20
    assert s3_doms["hflash_mother"] == 15
    assert set(s3_mech_plants.keys()) == set(M5_TRAIN_MECH_PLANTS)
    assert s3_mech_plants["excstr"] == 3
    assert s3_mech_plants["exothermic_cstr_direct"] == 3
    assert s3_mech_plants["qtank"] == 2
    assert s3_mech_plants["bldg"] == 2
    assert s3_mech_plants["hex"] >= 1

    # Slot 3 with dual_control/handover enabled DOES fire on Slot 3 (not disabled globally)
    assert any(_is_dual_control_step(4 * c + 3, cfg_v2) for c in range(40))
    assert any(_is_continuous_handover_step(4 * c + 3, cfg_v2) for c in range(40))

    # Respects mainline_quiet_prob=0.25 across all 4 slots (incl. wired Slot 1 and 48x20)
    total_quiet_frac = sum(slot_quiet) / float(n_draws)
    assert 0.19 <= total_quiet_frac <= 0.31, f"Expected quiet frac near 0.25, got {total_quiet_frac:.3f}"
    for s_i, cnt in enumerate(slot_quiet):
        assert 15 <= cnt <= 36, f"Slot {s_i} quiet count out of range for p=0.25: {cnt}/100"
    assert n_slot1_wired_quiet >= 15
    assert n_48x20_quiet >= 5

    # Also verify mainline_v2 with use_mother_graph=False gives >= 45% hflash_mech in Slot 3 and 0 unstable
    cfg_v2_nomo = RLOOV2TrainConfig(seed=6220, sampling_profile="mainline_v2", use_mother_graph=False)
    nomo_s3 = Counter(sample_rloo_v2_ticket(4 * c + 3, cfg_v2_nomo).domain for c in range(100))
    assert nomo_s3["hflash_mech"] == 50
    assert nomo_s3["hflash_mother"] == 0

    # 3. CLI parsing verification
    args_def = build_arg_parser().parse_args([])
    cfg_cli_def = build_config_from_args(args_def)
    assert cfg_cli_def.surv_std_floor == 0.0
    assert cfg_cli_def.exclude_unstable_trip is False
    assert cfg_cli_def.sampling_profile == "legacy"

    args_v2 = build_arg_parser().parse_args(
        [
            "--sampling-profile", "mainline_v2",
            "--surv-std-floor", "0.15",
            "--exclude-unstable-trip",
            "--mainline-quiet-prob", "0.25",
            "--anchor-space", "y_tanh",
            "--ar1-rho", "0.80",
            "--grad-accum-batches", "4",
        ]
    )
    cfg_cli_v2 = build_config_from_args(args_v2)
    assert cfg_cli_v2.sampling_profile == "mainline_v2"
    assert cfg_cli_v2.surv_std_floor == pytest.approx(0.15)
    assert cfg_cli_v2.exclude_unstable_trip is True
    assert cfg_cli_v2.mainline_quiet_prob == pytest.approx(0.25)
    assert cfg_cli_v2.anchor_space == "y_tanh"
    assert cfg_cli_v2.ar1_rho == pytest.approx(0.80)
    assert cfg_cli_v2.grad_accum_batches == 4

    with pytest.raises(ValueError, match="surv_std_floor"):
        build_config_from_args(build_arg_parser().parse_args(["--surv-std-floor", "-0.1"]))


def test_end_to_end_cpu_trainer_smoke_mainline_v2_s11_fixes(tmp_path: Path) -> None:
    """End-to-end CPU `RLOOV2Trainer` smoke test with mainline_v2, surv_std_floor=0.15, y_tanh, ar1_rho=0.80, grad_accum=4."""
    pol = _tiny_policy(seed=777)
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "s11_mainline_v2_smoke"),
        steps=1,
        seed=6220,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        sampling_profile="mainline_v2",
        exclude_unstable_trip=True,
        mainline_quiet_prob=0.25,
        surv_std_floor=0.15,
        surv_weight=4.0,
        anchor_space="y_tanh",
        anchor_weight=0.25,
        anchor_beta=0.05,
        ar1_rho=0.80,
        grad_accum_batches=4,
        batch_units=2,
        max_units_24=2,
        max_units_48=1,
        max_units_mech=2,
        group_size=2,
        t_bptt=12,
        t_tail=8,
        prefix_choices=(0, 4),
        ppo_epochs=1,
        target_kl=0.0,
        lr=1e-4,
        lr_warmup_steps=1,
        use_handover_curriculum=False,
        use_mother_graph=False,
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=copy.deepcopy(pol))
    row = tr.train_step(1)

    assert row["grad_accum_batches"] == 4
    assert row["domain"] == "multi(4)"
    assert row["anchor_space"] == "y_tanh"
    assert math.isfinite(row["ppo_loss"])
    assert math.isfinite(row["anchor_loss"])
    assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0
    assert abs(float(row["adv_alive_max_abs_group_mean"])) < 1e-5
    assert int(row["cum_sim_ticks"]) > 0
    cfg_d = cfg.to_dict()
    assert cfg_d["sampling_profile"] == "mainline_v2"
    assert cfg_d["surv_std_floor"] == pytest.approx(0.15)
    assert cfg_d["exclude_unstable_trip"] is True
