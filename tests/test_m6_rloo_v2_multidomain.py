"""Unit & mathematical parity tests for Multi-Domain Stratified Grad-Accum CRN-RLOO v2."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.model import M6Config, M6Policy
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


def _tiny_policy(seed: int = 42) -> M6Policy:
    torch.manual_seed(seed)
    return M6Policy(
        M6Config(
            size="tiny_ml_test",
            d_ch=64,
            d_edge=32,
            n_layers=2,
            n_heads=2,
            d_ff=128,
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
        )
    )


def _deterministic_multi_sampler(step_idx: int, cfg: RLOOV2TrainConfig) -> SearchTicket:
    slot = int(step_idx) % 2
    wired = slot == 1
    dims = (6, 3, 1, 1) if slot == 0 else (4, 2, 1, 1)
    sh = "6x3" if slot == 0 else "4x2"
    return SearchTicket(
        iter_idx=2_600_000 + int(step_idx),
        domain="hflash_linear",
        domain_draw_idx=int(step_idx),
        family="standard_v2" if slot == 0 else "boundary_park",
        shape=sh,
        dims=dims,
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="policy",
        quiet=False,
        use_work_order=wired,
        batch_size=int(cfg.batch_units),
        env_seed=RLOO_V2_TRAIN_SEED_MIN + 50_000 + 137 * int(step_idx),
        wo_seed=RLOO_V2_TRAIN_SEED_MIN + 60_000 + 193 * int(step_idx),
        search_seed=RLOO_V2_TRAIN_SEED_MIN + 70_000 + 251 * int(step_idx),
    )


def test_mainline_4slot_stratification_and_slot_protection() -> None:
    cfg = RLOOV2TrainConfig(
        seed=6219,
        sampling_profile="mainline",
        grad_accum_batches=4,
        use_handover_curriculum=True,
        handover_continuous_prob=0.5,
        dual_control_blind_prob=0.5,
        batch_units=6,
        max_units_24=4,
        max_units_48=2,
        max_units_mech=3,
    )

    s0_fams = set()
    s1_fams = set()
    s3_doms = set()
    n_full_total = 0
    for idx in range(160):
        slot = idx % 4
        # Slots 0, 1, 2 must NEVER be stolen by dual_control or continuous handover
        if slot in (0, 1, 2):
            assert not _is_dual_control_step(idx, cfg)
            assert not _is_continuous_handover_step(idx, cfg)
        tkt = sample_rloo_v2_ticket(idx, cfg)
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.env_seed <= RLOO_V2_TRAIN_SEED_MAX
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.wo_seed <= RLOO_V2_TRAIN_SEED_MAX
        assert RLOO_V2_TRAIN_SEED_MIN <= tkt.search_seed <= RLOO_V2_TRAIN_SEED_MAX
        if tkt.prior_mode == "full":
            n_full_total += 1
        if slot == 0:
            assert tkt.domain == "hflash_linear"
            assert tkt.prior_mode == "full"
            assert tkt.use_work_order is False
            s0_fams.add(tkt.family)
        elif slot == 1:
            assert tkt.domain == "hflash_linear"
            assert tkt.use_work_order is True
            s1_fams.add(tkt.family)
        elif slot == 2:
            assert tkt.domain == "hflash_linear"
        else:
            s3_doms.add((tkt.domain, tkt.prior_mode))

    # Full-prior linear coverage must be substantial (>65% of draws, unlike s6211's 25%)
    assert n_full_total >= 110, f"Expected >=110/160 full-prior draws, got {n_full_total}"
    assert {"standard_v2", "boundary_park", "long_delay_rhp", "step_load_shock", "ill_conditioned_rga"} == s0_fams
    assert "multi_fault_stress" in s1_fams
    assert ("hflash_mech", "full") in s3_doms
    assert ("hflash_linear", "none") in s3_doms


def test_grad_accum_multi_rollout_exact_mean_gradient_and_train_step(tmp_path: Path) -> None:
    base_pol = _tiny_policy(seed=101)
    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "ml_accum"),
        steps=2,
        seed=6219,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=4,
        t_bptt=12,
        t_tail=8,
        ppo_epochs=1,
        target_kl=0.0,
        grad_accum_batches=2,
        lr=1e-3,
        lr_warmup_steps=1,
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=copy.deepcopy(base_pol), ticket_sampler=_deterministic_multi_sampler)

    # Build 2 distinct-shape rollouts (6x3 unwired and 4x2 wired)
    ro0, _ = tr._rollout_crn_group(
        *build_batch_for_search_ticket(_deterministic_multi_sampler(0, cfg), steps=20, device="cpu")[:2],
        step_idx=0,
        prior_mode="full",
        wired=False,
    )
    ro1, _ = tr._rollout_crn_group(
        *build_batch_for_search_ticket(_deterministic_multi_sampler(1, cfg), steps=20, device="cpu")[:2],
        step_idx=1,
        prior_mode="full",
        wired=True,
    )

    # Compare 1-epoch multi-rollout gradient against exact arithmetic mean of separate gradients
    tr_a = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "a"), "grad_accum_batches": 1, "grad_clip": 1e6}),
        model=copy.deepcopy(base_pol),
        ticket_sampler=_deterministic_multi_sampler,
    )
    tr_b = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "b"), "grad_accum_batches": 1, "grad_clip": 1e6}),
        model=copy.deepcopy(base_pol),
        ticket_sampler=_deterministic_multi_sampler,
    )
    tr_m = RLOOV2Trainer(
        RLOOV2TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "m"), "grad_accum_batches": 2, "grad_clip": 1e6}),
        model=copy.deepcopy(base_pol),
        ticket_sampler=_deterministic_multi_sampler,
    )

    # Monkeypatch optimizer.step to capture unclipped gradients cleanly
    captured: dict[str, dict[str, torch.Tensor]] = {}
    for tag, trainer_i, ros in (("a", tr_a, [ro0]), ("b", tr_b, [ro1]), ("m", tr_m, [ro0, ro1])):
        def _cap(t=tag, tr_obj=trainer_i):
            captured[t] = {n: p.grad.detach().clone() for n, p in tr_obj.model.named_parameters() if p.grad is not None}
        trainer_i.optimizer.step = _cap  # type: ignore[method-assign]
        trainer_i.step_update_multi(ros, lr_now=1e-3)

    assert set(captured["m"].keys()) == set(captured["a"].keys()) == set(captured["b"].keys())
    max_diff = 0.0
    for k in captured["m"]:
        mean_ab = 0.5 * (captured["a"][k] + captured["b"][k])
        max_diff = max(max_diff, float((captured["m"][k] - mean_ab).abs().max().item()))
    assert max_diff < 1e-5, f"Multi-rollout gradient mismatch vs 0.5*(g_a + g_b): max_diff={max_diff}"

    # Verify full train_step runs cleanly with K=2 distinct shapes & accumulates sim_ticks
    row = tr.train_step(1)
    assert row["grad_accum_batches"] == 2
    assert row["domain"] == "multi(2)"
    assert row["cum_sim_ticks"] == 2 * (2 * 4 * (12 + 8))
    assert math.isfinite(row["ppo_loss"]) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0


def test_event_timing_aug_and_cli_parsing(tmp_path: Path) -> None:
    args = build_arg_parser().parse_args(
        [
            "--out-dir", str(tmp_path / "cli"),
            "--sampling-profile", "mainline",
            "--grad-accum-batches", "4",
            "--event-timing-aug-prob", "0.35",
            "--t-bptt", "128",
            "--t-tail", "64",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.sampling_profile == "mainline"
    assert cfg.grad_accum_batches == 4
    assert cfg.event_timing_aug_prob == pytest.approx(0.35)

    # Verify event timing aug fires inside _sample_and_build_batch and preserves seg_k[:, 0] == 0
    tr_no = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ev0"),
            seed=6219,
            device="cpu",
            bf16=False,
            batch_units=8,
            t_bptt=96,
            t_tail=64,
            sampling_profile="mainline",
            event_timing_aug_prob=0.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=_tiny_policy(seed=7),
    )
    tr_yes = RLOOV2Trainer(
        RLOOV2TrainConfig(
            out_dir=str(tmp_path / "ev1"),
            seed=6219,
            device="cpu",
            bf16=False,
            batch_units=8,
            t_bptt=96,
            t_tail=64,
            sampling_profile="mainline",
            event_timing_aug_prob=1.0,
            use_handover_curriculum=False,
            eval_mode="none",
            resume=None,
        ),
        model=_tiny_policy(seed=7),
    )
    b0, _, m0 = tr_no._sample_and_build_batch(0)
    b1, _, m1 = tr_yes._sample_and_build_batch(0)
    assert m0["domain"] == "hflash_linear" and m1["domain"] == "hflash_linear"
    assert (b1.seg_k[:, 0] == 0).all()
    assert sum(m1["event_timing_aug"].values()) > 0
    assert not torch.equal(b0.seg_k[:, 1:], b1.seg_k[:, 1:])
    assert torch.equal(b0.hold_k - b0.seg_k, b1.hold_k - b1.seg_k)
    assert torch.equal(b0.settled_k - b0.seg_k, b1.settled_k - b1.seg_k)


def test_resolve_microbatch_size_respects_48gb_mig_vram_cap() -> None:
    from aio.m6.rloo_v2_trainer import _resolve_microbatch_size

    cfg = RLOOV2TrainConfig(group_size=8, microbatch_units=1)
    assert _resolve_microbatch_size(8, 48, 20, compact_ms=True, cfg=cfg, t_len=192, gpu_mem_gib=96.0) == 4
    assert _resolve_microbatch_size(8, 48, 20, compact_ms=True, cfg=cfg, t_len=192, gpu_mem_gib=47.6) == 1
    assert _resolve_microbatch_size(24, 24, 10, compact_ms=True, cfg=cfg, t_len=192, gpu_mem_gib=47.6) == 2
    assert _resolve_microbatch_size(48, 12, 5, compact_ms=False, cfg=cfg, t_len=192, gpu_mem_gib=47.6) == 5
