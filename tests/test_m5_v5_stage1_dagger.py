"""Unit tests for M.5 V5 Stage 1 optimizer selection (`adamw` vs `muon`),
parameter partitioning, `lr_mult` scaling, checkpoint resume roundtrip,
bit-exact default backward compatibility, and `scripts/train_m5_v5.py` CLI wiring.

Runs 100% on CPU.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1
from aio.m4.core_v5 import M5AuxSysIDHeads, M5Config, M5Policy
from aio.m5_search.engine import SearchDistillConfig, SearchTicket
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
    build_stage1_optimizer,
)
from aio.m5_search.teacher_bank import CausalTeacherBank, FrozenOmniPlanTeacher
from aio.m5_search.twohot_critic import SymlogTwoHotValueHead
from aio.m5_search.v5_stage3_engine import V5Stage3Engine
from aio.train import MuonAdamW

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cli_module():
    script_path = REPO_ROOT / "scripts" / "train_m5_v5.py"
    spec = importlib.util.spec_from_file_location("train_m5_v5_cli_stage1_opt_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_bank(seed: int = 6101) -> CausalTeacherBank:
    torch.manual_seed(seed)
    net = AIOM2Net(
        d=32,
        n_layers=2,
        n_heads=4,
        d_pair=8,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8),
        lag_bins=((1, 1), (2, 2), (3, 4), (5, 8)),
        max_lag=8,
        slew_coord_version=SLEW_COORD_CAPPED_V1,
    )
    net.eval()
    omni = FrozenOmniPlanTeacher.from_net(net, device="cpu", use_bf16=False)
    return CausalTeacherBank(
        omniplan=omni,
        device="cpu",
        use_bf16=False,
        seed=seed,
        oracle_prob=0.0,
        fault_static_mpc_prob=0.0,
        allow_download=False,
    )


def _fixed_linear_ticket(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="6x3",
        dims=(6, 3, 1, 1),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=0,
        prehistory_mode="cold_start",
        quiet=True,
        use_work_order=False,
        batch_size=2,
        env_seed=10_642_000 + int(iter_idx) * 17,
        wo_seed=20_642_000 + int(iter_idx) * 19,
        search_seed=30_642_000 + int(iter_idx) * 23,
    )


@pytest.mark.parametrize(
    ("clean_readout", "use_intent_memory", "n_refine_steps"),
    [
        (True, False, None),   # V5.1 clean readout
        (False, True, 2),      # Legacy with amp_brake, act_init_head, and .act_proj.
    ],
)
def test_build_stage1_optimizer_muon_partitioning(
    clean_readout: bool,
    use_intent_memory: bool,
    n_refine_steps: int | None,
) -> None:
    """Verify exact disjoint partition across Muon and AdamW groups for policy + critic + aux."""
    torch.manual_seed(6421)
    m5_cfg = M5Config(
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        clean_readout=clean_readout,
        use_intent_memory=use_intent_memory,
        n_refine_steps=n_refine_steps,
    )
    policy = M5Policy(m5_cfg)
    critic = SymlogTwoHotValueHead(policy.d_ch)
    aux = M5AuxSysIDHeads(m5_cfg)

    all_params: list[torch.nn.Parameter] = []
    seen_all: set[int] = set()
    for mod in (policy, critic, aux):
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen_all:
                seen_all.add(id(p))
                all_params.append(p)

    lr = 3e-4
    wd = 0.01
    mult = 3.5
    opt = build_stage1_optimizer(
        policy,
        all_params,
        lr=lr,
        weight_decay=wd,
        kind="muon",
        muon_lr_mult=mult,
    )
    assert isinstance(opt, MuonAdamW)

    # Every trainable parameter accounted for exactly once (zero overlap, zero missed)
    assigned_ids: list[int] = []
    group_by_id: dict[int, dict] = {}
    for pg in opt.param_groups:
        for p in pg["params"]:
            pid = id(p)
            assert pid not in group_by_id, "Duplicate parameter assigned across optimizer groups"
            group_by_id[pid] = pg
            assigned_ids.append(pid)

    assert len(assigned_ids) == len(all_params)
    assert set(assigned_ids) == {id(p) for p in all_params}

    muon_groups = [pg for pg in opt.param_groups if pg["kind"] == "muon"]
    adamw_groups = [pg for pg in opt.param_groups if pg["kind"] == "adamw"]
    assert len(muon_groups) == 1
    assert len(adamw_groups) == 2
    assert muon_groups[0]["lr_mult"] == pytest.approx(mult)
    assert muon_groups[0]["lr"] == pytest.approx(lr * mult)
    assert muon_groups[0]["weight_decay"] == pytest.approx(wd)
    assert muon_groups[0]["momentum"] == pytest.approx(0.95)
    for pg in adamw_groups:
        assert pg["lr_mult"] == pytest.approx(1.0)
        assert pg["lr"] == pytest.approx(lr)

    # Policy parameter routing rules
    keep_prefixes = ("mu_head", "log_std_head", "amp_brake", "act_init_head")
    n_muon_seen = 0
    seen_mu_head = False
    seen_log_std = False
    seen_amp_brake = False
    seen_act_init = False
    seen_act_proj = False
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        pg = group_by_id[id(p)]
        if name.startswith("mu_head"):
            seen_mu_head = True
            assert pg["kind"] == "adamw", f"{name} must stay on AdamW"
            assert pg["weight_decay"] == pytest.approx(0.0), f"{name} must have 0 weight decay"
        elif (
            p.ndim == 2
            and min(p.shape) >= 16
            and not name.startswith(keep_prefixes)
            and ".act_proj." not in name
        ):
            assert pg["kind"] == "muon", f"Hidden 2D weight {name} ({tuple(p.shape)}) must use Muon"
            n_muon_seen += 1
        else:
            if name.startswith("log_std_head"):
                seen_log_std = True
            if name.startswith("amp_brake"):
                seen_amp_brake = True
            if name.startswith("act_init_head"):
                seen_act_init = True
            if ".act_proj." in name:
                seen_act_proj = True
            assert pg["kind"] == "adamw", f"Non-hidden policy param {name} ({tuple(p.shape)}) must use AdamW"
            expected_wd = wd if p.ndim >= 2 else 0.0
            assert pg["weight_decay"] == pytest.approx(expected_wd), f"Unexpected weight_decay for {name}"
    assert n_muon_seen > 0
    assert seen_mu_head and seen_log_std
    if not clean_readout:
        assert seen_amp_brake and seen_act_init and seen_act_proj

    # Critic and aux head params must NEVER enter Muon
    for mod_name, mod in (("critic", critic), ("aux", aux)):
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            pg = group_by_id[id(p)]
            assert pg["kind"] == "adamw", f"{mod_name}.{name} must stay on AdamW"
            expected_wd = wd if p.ndim >= 2 else 0.0
            assert pg["weight_decay"] == pytest.approx(expected_wd)


def test_stage1_config_optimizer_validation() -> None:
    """Verify Stage1DaggerConfig defaults and strict validation for optimizer / muon_lr_mult."""
    cfg_def = Stage1DaggerConfig()
    assert cfg_def.optimizer == "adamw"
    assert cfg_def.muon_lr_mult == pytest.approx(3.5)

    cfg_muon = Stage1DaggerConfig(optimizer="muon", muon_lr_mult=2.5)
    assert cfg_muon.optimizer == "muon"
    assert cfg_muon.muon_lr_mult == pytest.approx(2.5)

    with pytest.raises(ValueError, match="optimizer"):
        Stage1DaggerConfig(optimizer="sgd")  # type: ignore[arg-type]
    for bad_mult in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="muon_lr_mult"):
            Stage1DaggerConfig(optimizer="muon", muon_lr_mult=bad_mult)


def test_stage1_muon_step_lr_mult_and_checkpoint_resume_roundtrip(tmp_path: Path) -> None:
    """Verify Muon training step, `lr_mult` LR scaling in `update_on_trajectory`,
    and bit-exact `save_checkpoint` -> `load_checkpoint` resume parity."""
    cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "muon_run"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=2,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        updates_per_iter=1,
        seq_chunk_len=8,
        lr=3e-4,
        weight_decay=0.01,
        optimizer="muon",
        muon_lr_mult=3.5,
        filter_teacher_vs_hold=False,
        teacher_exec_noise_std=0.0,
        use_aux_sysid=True,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=6422,
    )
    trainer = M5Stage1DaggerTrainer(
        cfg,
        teacher_bank=_make_tiny_bank(seed=6422),
        ticket_sampler=_fixed_linear_ticket,
    )
    assert isinstance(trainer.optimizer, MuonAdamW)

    traj, _info = trainer.collect_trajectory(0, phase="1a")
    assert bool(traj.loss_mask.any().item())

    before_pol = {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}
    lr_step1 = 2.0e-4
    metrics1 = trainer.update_on_trajectory(traj, lr_now=lr_step1)
    assert math.isfinite(metrics1["loss_total"])
    assert math.isfinite(metrics1["grad_norm"]) and metrics1["grad_norm"] > 0.0

    # Verify per-group LR scaling with lr_mult
    for pg in trainer.optimizer.param_groups:
        expected_lr = lr_step1 * (3.5 if pg["kind"] == "muon" else 1.0)
        assert pg["lr"] == pytest.approx(expected_lr)
        assert pg["lr_mult"] == pytest.approx(3.5 if pg["kind"] == "muon" else 1.0)

    # Confirm Muon momentum buffers and AdamW moments were populated and weights moved
    muon_pg = next(pg for pg in trainer.optimizer.param_groups if pg["kind"] == "muon")
    assert any("buf" in trainer.optimizer.state[p] for p in muon_pg["params"])
    adam_pgs = [pg for pg in trainer.optimizer.param_groups if pg["kind"] == "adamw"]
    assert any(
        "exp_avg" in trainer.optimizer.state[p] and trainer.optimizer.state[p]["step"] == 1
        for pg in adam_pgs
        for p in pg["params"]
    )
    max_delta = max(
        float((v - before_pol[k]).abs().max().item())
        for k, v in trainer.policy.state_dict().items()
        if v.is_floating_point()
    )
    assert max_delta > 0.0

    # Save checkpoint, restore into a fresh trainer, and verify bit-exact continuation
    trainer.save_checkpoint(completed_step=1)
    cfg_resume = Stage1DaggerConfig(
        out_dir=str(tmp_path / "muon_run"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=2,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        updates_per_iter=1,
        seq_chunk_len=8,
        lr=3e-4,
        weight_decay=0.01,
        optimizer="muon",
        muon_lr_mult=3.5,
        filter_teacher_vs_hold=False,
        teacher_exec_noise_std=0.0,
        use_aux_sysid=True,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=6422,
    )
    resumed = M5Stage1DaggerTrainer(
        cfg_resume,
        teacher_bank=_make_tiny_bank(seed=6422),
        ticket_sampler=_fixed_linear_ticket,
    )
    resumed.load_checkpoint(trainer.last_ckpt_path)
    assert resumed.start_step == 1
    assert isinstance(resumed.optimizer, MuonAdamW)
    for pg_a, pg_b in zip(trainer.optimizer.param_groups, resumed.optimizer.param_groups):
        assert pg_a["kind"] == pg_b["kind"]
        assert pg_a["lr_mult"] == pytest.approx(pg_b["lr_mult"])
        assert pg_a["weight_decay"] == pytest.approx(pg_b["weight_decay"])

    lr_step2 = 1.5e-4
    m_cont = trainer.update_on_trajectory(traj, lr_now=lr_step2)
    m_res = resumed.update_on_trajectory(traj, lr_now=lr_step2)
    assert m_res["loss_total"] == pytest.approx(m_cont["loss_total"], abs=0.0, rel=0.0)
    assert m_res["grad_norm"] == pytest.approx(m_cont["grad_norm"], abs=0.0, rel=0.0)
    for pg in resumed.optimizer.param_groups:
        expected_lr2 = lr_step2 * (3.5 if pg["kind"] == "muon" else 1.0)
        assert pg["lr"] == pytest.approx(expected_lr2)

    for k, v_cont in trainer.wrapper.state_dict().items():
        v_res = resumed.wrapper.state_dict()[k]
        assert torch.equal(v_cont, v_res), f"Resume drift on wrapper param {k}"


def test_stage1_adamw_default_bit_exact_and_cli_parsing(tmp_path: Path) -> None:
    """Verify default `optimizer='adamw'` is bit-exact against plain `torch.optim.AdamW`,
    CLI flags wire into `Stage1DaggerConfig`, and Stage 3 PPO stays strictly AdamW."""
    cfg_a = Stage1DaggerConfig(
        out_dir=str(tmp_path / "adamw_default"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        updates_per_iter=1,
        seq_chunk_len=8,
        lr=3e-4,
        weight_decay=0.01,
        filter_teacher_vs_hold=False,
        teacher_exec_noise_std=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=0,
        device="cpu",
        seed=6423,
    )
    cfg_ref = Stage1DaggerConfig(
        out_dir=str(tmp_path / "adamw_ref"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=0,
        batch_size=2,
        episode_steps=8,
        max_prehistory=0,
        updates_per_iter=1,
        seq_chunk_len=8,
        lr=3e-4,
        weight_decay=0.01,
        filter_teacher_vs_hold=False,
        teacher_exec_noise_std=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=0,
        device="cpu",
        seed=6423,
    )

    tr_default = M5Stage1DaggerTrainer(
        cfg_a,
        teacher_bank=_make_tiny_bank(seed=6423),
        ticket_sampler=_fixed_linear_ticket,
    )
    tr_ref = M5Stage1DaggerTrainer(
        cfg_ref,
        teacher_bank=_make_tiny_bank(seed=6423),
        ticket_sampler=_fixed_linear_ticket,
    )
    assert type(tr_default.optimizer) is torch.optim.AdamW
    assert len(tr_default.optimizer.param_groups) == 1
    assert tr_default.optimizer.param_groups[0]["betas"] == (0.9, 0.99)
    assert tr_default.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)

    # Replace reference optimizer with legacy direct AdamW construction
    tr_ref.optimizer = torch.optim.AdamW(
        tr_ref._trainable_params(),
        lr=float(cfg_ref.lr),
        weight_decay=float(cfg_ref.weight_decay),
        betas=(0.9, 0.99),
    )

    traj, _ = tr_default.collect_trajectory(0, phase="1a")
    m_def = tr_default.update_on_trajectory(traj, lr_now=2.5e-4)
    m_ref = tr_ref.update_on_trajectory(traj, lr_now=2.5e-4)
    assert m_def["loss_total"] == m_ref["loss_total"]
    assert m_def["grad_norm"] == m_ref["grad_norm"]
    for k, v_def in tr_default.wrapper.state_dict().items():
        assert torch.equal(v_def, tr_ref.wrapper.state_dict()[k]), f"Bit drift on {k}"

    # CLI parsing in scripts/train_m5_v5.py
    cli = _load_cli_module()
    ap = cli.build_arg_parser()

    _, s1_def, s3_def = cli.build_v5_configs_from_args(ap.parse_args([]))
    assert s1_def is not None and s3_def is not None
    assert s1_def.optimizer == "adamw"
    assert s1_def.muon_lr_mult == pytest.approx(3.5)

    _, s1_flag, _ = cli.build_v5_configs_from_args(ap.parse_args(["--v5-flagship"]))
    assert s1_flag is not None
    assert s1_flag.optimizer == "adamw"
    assert s1_flag.muon_lr_mult == pytest.approx(3.5)

    _, s1_muon, s3_muon = cli.build_v5_configs_from_args(
        ap.parse_args(
            [
                "--stage", "all",
                "--out", str(tmp_path / "cli_muon"),
                "--size", "tiny",
                "--device", "cpu",
                "--stage1-optimizer", "muon",
                "--stage1-muon-lr-mult", "3.5",
            ]
        )
    )
    assert s1_muon is not None and s3_muon is not None
    assert s1_muon.optimizer == "muon"
    assert s1_muon.muon_lr_mult == pytest.approx(3.5)

    _, s1_custom, _ = cli.build_v5_configs_from_args(
        ap.parse_args(["--stage", "1", "--stage1-optimizer", "muon", "--stage1-muon-lr-mult", "2.25"])
    )
    assert s1_custom is not None
    assert s1_custom.optimizer == "muon"
    assert s1_custom.muon_lr_mult == pytest.approx(2.25)

    with pytest.raises(SystemExit):
        ap.parse_args(["--stage1-optimizer", "sgd"])

    # Stage 3 PPO engine optimizer stays strictly AdamW untouched
    s3_eng = V5Stage3Engine(s3_muon, teacher_bank=_make_tiny_bank(seed=6424))
    assert type(s3_eng.optimizer) is torch.optim.AdamW
