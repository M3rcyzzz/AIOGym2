"""Tests for Best-of-3 Frozen Reference Policy sharing the Branch-1 Teacher Seat (zero 4th branch)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m6.trainer import M6TrainConfig, M6Trainer, SearchTicket, build_batch_for_search_ticket
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _make_small_ref_ckpt(tmp_path: Path, *, obs_version: str = "clean_v2", action_space: str = "box_v2") -> Path:
    cfg = M6Config(size="small", selective_graph=True, obs_version=obs_version, action_space=action_space)
    pol = M6Policy(cfg)
    p = tmp_path / f"ref_{obs_version}_{action_space}.pt"
    save_deploy_checkpoint(pol, p, checkpoint_step=100, meta={"tag": "frozen_ref_test"})
    return p


def test_cli_and_config_validation(tmp_path: Path) -> None:
    ref_p = _make_small_ref_ckpt(tmp_path)
    args = build_arg_parser().parse_args([
        "--stage", "phase1",
        "--size", "small",
        "--phase1-teacher", "oracle",
        "--phase1-best-of-3",
        "--b3-fastpath",
        "--phase1-frozen-ref-ckpt", str(ref_p),
        "--phase1-frozen-ref-prob", "0.5",
        "--out", str(tmp_path / "run_cli"),
    ])
    cfg = build_m6_train_config_from_args(args)
    assert cfg.phase1_frozen_ref_ckpt == str(ref_p)
    assert cfg.phase1_frozen_ref_prob == pytest.approx(0.5)

    with pytest.raises(ValueError, match="phase1_frozen_ref_prob"):
        M6TrainConfig(out_dir=str(tmp_path / "bad_p"), phase1_frozen_ref_prob=1.5, phase1_frozen_ref_ckpt=str(ref_p))

    with pytest.raises(ValueError, match="requires non-empty phase1_frozen_ref_ckpt"):
        M6TrainConfig(out_dir=str(tmp_path / "no_ckpt"), phase1_frozen_ref_prob=0.5)


def test_frozen_ref_contract_mismatch_raises(tmp_path: Path) -> None:
    bad_ref = _make_small_ref_ckpt(tmp_path, obs_version="m2_legacy", action_space="slew_v1")
    cfg = M6TrainConfig(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        out_dir=str(tmp_path / "run_mismatch"),
        device="cpu",
        bf16=False,
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=True,
        phase1_frozen_ref_ckpt=str(bad_ref),
        phase1_frozen_ref_prob=0.5,
    )
    with pytest.raises(ValueError, match="contract mismatch"):
        M6Trainer(cfg)


def test_b3_frozen_ref_blind_supervision_and_immutability(tmp_path: Path) -> None:
    """When Branch 1 rotates to Frozen Ref (prob=1.0), verify:
      - blind units retain dir_known=True (realizable public-obs teacher),
      - b3_branch1_fref == 1,
      - Student-state DAgger relabeling + phase1_update run with finite loss,
      - Frozen Ref weights remain bit-exact after optimizer updates.
    """
    torch.manual_seed(1234)
    ref_p = _make_small_ref_ckpt(tmp_path, obs_version="clean_v2", action_space="box_v2")
    cfg = M6TrainConfig(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        out_dir=str(tmp_path / "run_fref"),
        seed=777,
        device="cpu",
        bf16=False,
        compile_model=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=True,
        phase1_frozen_ref_ckpt=str(ref_p),
        phase1_frozen_ref_prob=1.0,
        phase1_dual_self_anchor=0.30,
        phase1_dual_dagger_mult=0.50,
        aux_coef=0.0,
        phase1_iters=2,
        phase1_batch_size=6,
        episode_steps=20,
        max_prehistory=6,
        updates_per_iter=1,
        update_micro_batch=4,
        compact_ms=True,
        shape_bucketing=False,
        cuda_graph_rollout=False,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
    )

    def _blind_ticket(idx: int, _cfg: object) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(idx),
            domain="hflash_linear",
            domain_draw_idx=int(idx),
            family="standard_v2",
            shape="2x2",
            dims=(2, 2, 2, 1),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="none",
            prehistory_steps=4,
            prehistory_mode="prbs",
            quiet=False,
            use_work_order=False,
            batch_size=6,
            env_seed=101 + int(idx),
            wo_seed=202 + int(idx),
            search_seed=303 + int(idx),
        )

    trainer = M6Trainer(cfg, ticket_sampler=_blind_ticket, batch_builder=build_batch_for_search_ticket)
    assert trainer.phase1_frozen_ref_net is not None
    ref_before = {k: v.detach().clone() for k, v in trainer.phase1_frozen_ref_net.state_dict().items()}

    traj, cs = trainer.phase1_collect(1, 0.5)
    assert cs.get("b3_branch1_fref") == 1
    assert bool(traj["dir_known"].all().item()), "Frozen public-obs ref must preserve full blind supervision (dir_known=True)"
    assert traj["oracle_a_can"].isfinite().all()

    trainer.recent_ring.append(traj)
    us = trainer.phase1_update(1e-4)
    assert torch.isfinite(torch.tensor(us["loss_total"]))

    for k, v0 in ref_before.items():
        assert torch.equal(v0, trainer.phase1_frozen_ref_net.state_dict()[k]), f"Frozen ref param {k} mutated!"

    trainer.enter_phase2()
    assert trainer.phase1_frozen_ref_net is None


def test_b3_frozen_ref_prob_rotation(tmp_path: Path) -> None:
    """With prob=0.5, steps deterministically split between standard Branch 1 and Frozen Ref (zero 4th branch)."""
    torch.manual_seed(99)
    ref_p = _make_small_ref_ckpt(tmp_path, obs_version="clean_v2", action_space="box_v2")
    cfg = M6TrainConfig(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        out_dir=str(tmp_path / "run_rot"),
        seed=42,
        device="cpu",
        bf16=False,
        compile_model=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=True,
        phase1_frozen_ref_ckpt=str(ref_p),
        phase1_frozen_ref_prob=0.5,
        aux_coef=0.0,
        phase1_iters=8,
        phase1_batch_size=6,
        episode_steps=16,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=4,
        compact_ms=True,
        shape_bucketing=False,
        cuda_graph_rollout=False,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
    )

    def _full_ticket(idx: int, _cfg: object) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(idx),
            domain="hflash_linear",
            domain_draw_idx=int(idx),
            family="standard_v2",
            shape="2x2",
            dims=(2, 2, 2, 1),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=4,
            prehistory_mode="policy",
            quiet=False,
            use_work_order=False,
            batch_size=6,
            env_seed=500 + int(idx),
            wo_seed=600 + int(idx),
            search_seed=700 + int(idx),
        )

    trainer = M6Trainer(cfg, ticket_sampler=_full_ticket, batch_builder=build_batch_for_search_ticket)
    flags = []
    for step_idx in range(1, 9):
        _, cs = trainer.phase1_collect(step_idx, 0.5)
        flags.append(int(cs["b3_branch1_fref"]))
    assert 0 in flags and 1 in flags, f"Expected both fref=0 and fref=1 across 8 steps, got {flags}"
