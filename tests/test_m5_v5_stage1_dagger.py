"""Unit tests for M.5 V5 Stage 1 optimizer selection (`adamw` vs `muon`),
parameter partitioning, `lr_mult` scaling, checkpoint resume roundtrip,
bit-exact default backward compatibility, and `scripts/train_m5_v5.py` CLI wiring.

Runs 100% on CPU.
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1
from aio.m4.core_v5 import M5AuxSysIDHeads, M5Config, M5Policy
from aio.m5_search import stage1_dagger as s1_mod
from aio.m5_search.engine import SearchDistillConfig, SearchTicket, build_batch_for_search_ticket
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


@pytest.mark.parametrize("relabel_chunk_units", [4, 1])
def test_stage1b_omniplan_relabel_uses_zero_warmup_len_beyond_window(
    tmp_path: Path,
    relabel_chunk_units: int,
) -> None:
    """Regression test (Bug #1): Stage 1b OmniPlan `relabel_sequence` MUST always pass
    `warmup_len=0` even when `pre_steps + episode_steps > net.window` (both unchunked and chunked)."""
    bank = _make_tiny_bank(seed=6501)
    win_omni = int(bank.omniplan.net.window)  # 32
    pre_steps = 12
    episode_steps = win_omni - pre_steps + 10  # total 42 > window 32
    assert pre_steps + episode_steps > win_omni

    relabel_calls: list[tuple[int, int]] = []
    orig_relabel = bank.omniplan.relabel_sequence

    def _spy_relabel(*args, **kwargs):
        obs_list = args[0] if len(args) > 0 else kwargs["obs_list"]
        relabel_calls.append((len(obs_list), int(kwargs.get("warmup_len", 0))))
        return orig_relabel(*args, **kwargs)

    bank.omniplan.relabel_sequence = _spy_relabel  # type: ignore[method-assign]

    def _long_pre_ticket(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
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
            prehistory_steps=pre_steps,
            prehistory_mode="prbs",
            quiet=False,
            use_work_order=False,
            batch_size=2,
            env_seed=10_650_000 + int(iter_idx) * 17,
            wo_seed=20_650_000 + int(iter_idx) * 19,
            search_seed=30_650_000 + int(iter_idx) * 23,
        )

    cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / f"s1b_warm0_c{relabel_chunk_units}"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=0,
        stage1b_iters=1,
        batch_size=2,
        episode_steps=episode_steps,
        max_prehistory=pre_steps,
        relabel_chunk_units=relabel_chunk_units,
        use_aux_sysid=False,
        w_val=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=0,
        device="cpu",
        seed=6501,
    )
    trainer = M5Stage1DaggerTrainer(
        cfg,
        teacher_bank=bank,
        ticket_sampler=_long_pre_ticket,
    )
    traj, info = trainer.collect_trajectory(0, phase="1b")
    assert info["teacher_kind"] == "omniplan"
    expected_calls = 1 if relabel_chunk_units >= 2 else 2
    assert len(relabel_calls) == expected_calls
    for seq_len, wlen in relabel_calls:
        assert seq_len == pre_steps + episode_steps
        assert seq_len > win_omni
        assert wlen == 0, f"Stage 1b relabel_sequence must pass warmup_len=0, got {wlen}"
    assert traj.target_actions.shape == (2, episode_steps, 3)
    assert torch.isfinite(traj.target_actions).all()


def test_stage1a_quiet_ticket_no_exec_noise_and_calm_hold_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test (Bug #2):
    - On `quiet=True` tickets, Stage 1a does NOT inject `teacher_exec_noise`, and preserves
      non-tripped calm units matching Hold (`tea_loss <= hold_loss * 1.15 + 0.5`) while
      still rejecting tripped or runaway teacher units.
    - On `quiet=False` tickets, Stage 1a still injects `teacher_exec_noise` and retains the
      strict `tea_loss < hold_loss` filter criterion.
    """
    base_bank = _make_tiny_bank(seed=6502)

    class _PerUnitConstTeacher(FrozenOmniPlanTeacher):
        def __init__(self, net, unit_vals: tuple[float, ...]):
            super().__init__(net, device="cpu")
            self.unit_vals = torch.tensor(unit_vals, dtype=torch.float32)

        @torch.no_grad()
        def step(
            self,
            obs,
            *,
            prev_act=None,
            state=None,
            prior=None,
            prior_mode="full",
            units="normalized",
            use_fp64_clip=None,
            return_raw=False,
        ):
            b_sz, nmv = int(obs["mv_pos"].shape[0]), int(obs["mv_pos"].shape[1])
            auth = torch.as_tensor(obs["mv_mask"], dtype=torch.float32) > 0.5
            a_raw = self.unit_vals[:b_sz, None].expand(b_sz, nmv).clone()
            return a_raw * auth.float(), auth, None

    def _make_ticket(quiet: bool, batch_size: int) -> SearchTicket:
        return SearchTicket(
            iter_idx=0,
            domain="hflash_linear",
            domain_draw_idx=0,
            family="standard_v2",
            shape="6x3",
            dims=(6, 3, 1, 1),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=0,
            prehistory_mode="cold_start",
            quiet=bool(quiet),
            use_work_order=False,
            batch_size=int(batch_size),
            env_seed=10_652_001,
            wo_seed=20_652_001,
            search_seed=30_652_001,
        )

    # Part 1: Real Hflash physics — no exec noise on quiet=True; exact Hold & near-Hold kept, runaway rejected
    tkt_q3 = _make_ticket(quiet=True, batch_size=3)
    batch_3, st_3, wo_3 = build_batch_for_search_ticket(tkt_q3, steps=24, device="cpu")
    tea_3 = _PerUnitConstTeacher(base_bank.omniplan.net, (0.0, 0.002, 1.0))
    bank_3 = CausalTeacherBank(
        omniplan=tea_3,
        device="cpu",
        use_bf16=False,
        seed=6502,
        oracle_prob=0.0,
        fault_static_mpc_prob=0.0,
        allow_download=False,
    )
    cfg_real = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1a_quiet_real"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=0,
        batch_size=3,
        episode_steps=24,
        max_prehistory=0,
        filter_teacher_vs_hold=True,
        teacher_exec_noise_std=0.25,
        teacher_exec_noise_prob=1.0,
        use_aux_sysid=False,
        w_val=0.0,
        eval_every=0,
        full_eval_every=0,
        save_every=0,
        device="cpu",
        seed=6502,
    )
    tr_quiet = M5Stage1DaggerTrainer(
        cfg_real,
        teacher_bank=bank_3,
        ticket_sampler=lambda _idx, _tc: tkt_q3,
        batch_builder=lambda _tkt, steps=24, device="cpu": (batch_3, st_3.clone(), wo_3),
    )
    traj_q, info_q = tr_quiet.collect_trajectory(0, phase="1a")
    assert traj_q.prev_exec_seq is not None
    # Zero teacher_exec_noise on quiet=True: executed actions equal clean targets on every alive step!
    alive_prev = traj_q.alive_pre[:, :-1, None]
    exec_diff_q = (traj_q.prev_exec_seq[:, 1:] - traj_q.target_actions[:, :-1]).abs()
    assert float(exec_diff_q.masked_select(alive_prev).max().item()) == 0.0
    # Unit 0 (exact Hold) & Unit 1 (gentle near-Hold) kept; Unit 2 (runaway +1.0) rejected!
    assert bool(traj_q.loss_mask[0].any().item()) is True
    assert bool(traj_q.loss_mask[1].any().item()) is True
    assert bool(traj_q.loss_mask[2].any().item()) is False
    assert info_q["teacher_beats_hold_frac"] == pytest.approx(2.0 / 3.0)

    # Contrast: identical config with quiet=False MUST inject teacher_exec_noise!
    tkt_a3 = _make_ticket(quiet=False, batch_size=3)
    tr_active = M5Stage1DaggerTrainer(
        cfg_real,
        teacher_bank=bank_3,
        ticket_sampler=lambda _idx, _tc: tkt_a3,
        batch_builder=lambda _tkt, steps=24, device="cpu": (batch_3, st_3.clone(), wo_3),
    )
    traj_a, _info_a = tr_active.collect_trajectory(0, phase="1a")
    assert traj_a.prev_exec_seq is not None
    exec_diff_a = (traj_a.prev_exec_seq[:, 1:] - traj_a.target_actions[:, :-1]).abs()
    assert float(exec_diff_a.max().item()) > 1e-2

    # Part 2: Exact 6-unit decision-boundary verification (`quiet=True` vs `quiet=False`):
    #   u0: tea=0.0,  hold=0.0,  trips=(F, F) -> exact match        -> quiet=T KEEP,   quiet=F REJECT
    #   u1: tea=1.64, hold=1.0,  trips=(F, F) -> <= 1.15*1.0 + 0.5  -> quiet=T KEEP,   quiet=F REJECT
    #   u2: tea=1.66, hold=1.0,  trips=(F, F) -> >  1.15*1.0 + 0.5  -> quiet=T REJECT, quiet=F REJECT
    #   u3: tea=0.1,  hold=1.0,  trips=(T, T) -> tripped teacher    -> quiet=T REJECT, quiet=F REJECT
    #   u4: tea=0.9,  hold=1.0,  trips=(F, F) -> strict tea < hold  -> quiet=T KEEP,   quiet=F KEEP
    #   u5: tea=5.0,  hold=5.0,  trips=(F, T) -> hold trips only    -> quiet=T KEEP,   quiet=F KEEP
    t_ctrl = 4
    tkt_b6 = _make_ticket(quiet=True, batch_size=6)
    batch_6, st_6, wo_6 = build_batch_for_search_ticket(tkt_b6, steps=t_ctrl, device="cpu")
    tea_6 = _PerUnitConstTeacher(base_bank.omniplan.net, (0.0,) * 6)
    bank_6 = CausalTeacherBank(
        omniplan=tea_6,
        device="cpu",
        use_bf16=False,
        seed=6503,
        oracle_prob=0.0,
        fault_static_mpc_prob=0.0,
        allow_download=False,
    )
    orig_hflash_step = s1_mod.hflash_step
    tea_losses = torch.tensor([0.0, 1.64, 1.66, 0.1, 0.9, 5.0], dtype=torch.float32)
    hold_losses = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 5.0], dtype=torch.float32)

    for is_quiet, expected_kept in (
        (True, [True, True, False, False, True, True]),
        (False, [False, False, False, False, True, True]),
    ):
        step_counter = {"n": 0}

        def _controlled_step(b_arg, st_arg, act_arg, k_arg, **kw):
            idx = step_counter["n"]
            step_counter["n"] += 1
            nxt, out = orig_hflash_step(b_arg, st_arg, act_arg, k_arg, **kw)
            is_hold_pass = idx >= t_ctrl
            tick_in_pass = idx - t_ctrl if is_hold_pass else idx
            loss_vec = (hold_losses if is_hold_pass else tea_losses).to(device=out.loss.device, dtype=out.loss.dtype)
            trip_vec = torch.zeros_like(out.trip)
            fail_vec = torch.zeros_like(out.fail)
            if tick_in_pass == t_ctrl - 1:
                if is_hold_pass:
                    trip_vec[3] = True
                    trip_vec[5] = True
                else:
                    trip_vec[3] = True
            return nxt, replace(out, loss=loss_vec, trip=trip_vec, fail=fail_vec)

        monkeypatch.setattr(s1_mod, "hflash_step", _controlled_step)
        cfg_b6 = Stage1DaggerConfig(
            out_dir=str(tmp_path / f"s1a_boundary_q{int(is_quiet)}"),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=1,
            stage1b_iters=0,
            batch_size=6,
            episode_steps=t_ctrl,
            max_prehistory=0,
            filter_teacher_vs_hold=True,
            teacher_exec_noise_std=0.0,
            use_aux_sysid=False,
            w_val=0.0,
            eval_every=0,
            full_eval_every=0,
            save_every=0,
            device="cpu",
            seed=6503,
        )
        tkt_cur = _make_ticket(quiet=is_quiet, batch_size=6)
        tr_b6 = M5Stage1DaggerTrainer(
            cfg_b6,
            teacher_bank=bank_6,
            ticket_sampler=lambda _idx, _tc, t=tkt_cur: t,
            batch_builder=lambda _tkt, steps=t_ctrl, device="cpu": (batch_6, st_6.clone(), wo_6),
        )
        traj_b, info_b = tr_b6.collect_trajectory(0, phase="1a")
        actual_kept = [bool(traj_b.loss_mask[u].any().item()) for u in range(6)]
        assert actual_kept == expected_kept, f"quiet={is_quiet}: expected {expected_kept}, got {actual_kept}"
        assert info_b["teacher_beats_hold_frac"] == pytest.approx(sum(expected_kept) / 6.0)


def test_stage1_interleave_1a_every_schedule_and_replay_refresh(tmp_path: Path) -> None:
    """Verify `interleave_1a_every`:
    - validation rejects negative values and defaults to `0`.
    - `interleave_1a_every=0` follows exact `[1a, 1a, 1b, 1b, 1b, 1b, 1b, 1b]` schedule with `buf_1a`
      frozen at `[0, 1]`.
    - `interleave_1a_every=3` with `stage1a_iters=2, stage1b_iters=6` collects exact
      `[1a, 1a, 1b, 1b, 1a, 1b, 1b, 1a]`, continuously refreshes `buf_1a` with newer `iter_idx`
      trajectories (`[4, 7]`), passes `current_phase='1b'` to `replay.sample` throughout Stage 1b
      (including interleaved 1a steps), and samples both `1a` and `1b` trajectories.
    """
    assert Stage1DaggerConfig().interleave_1a_every == 0
    with pytest.raises(ValueError, match="interleave_1a_every"):
        Stage1DaggerConfig(interleave_1a_every=-1)

    def _run_case(interleave_1a_every: int, tag: str):
        cfg = Stage1DaggerConfig(
            out_dir=str(tmp_path / tag),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=2,
            stage1b_iters=6,
            interleave_1a_every=interleave_1a_every,
            batch_size=2,
            episode_steps=4,
            max_prehistory=0,
            replay_capacity_trajs=4,  # buf_1a.maxlen == 2, buf_1b.maxlen == 2
            updates_per_iter=8,
            replay_mix_1a_frac=0.5,
            filter_teacher_vs_hold=False,
            teacher_exec_noise_std=0.0,
            use_aux_sysid=False,
            w_val=0.0,
            eval_every=0,
            full_eval_every=0,
            save_every=0,
            log_every=0,
            device="cpu",
            seed=6510,
        )
        trainer = M5Stage1DaggerTrainer(
            cfg,
            teacher_bank=_make_tiny_bank(seed=6510),
            ticket_sampler=_fixed_linear_ticket,
        )

        collected: list[tuple[int, str]] = []
        sampled: list[tuple[int, str, str, int]] = []
        cur_iter = {"idx": -1}

        orig_collect = trainer.collect_trajectory
        orig_sample = trainer.replay.sample

        def _spy_collect(iter_idx: int, *, phase: str, **kwargs):
            cur_iter["idx"] = int(iter_idx)
            collected.append((int(iter_idx), phase))
            return orig_collect(iter_idx, phase=phase, **kwargs)

        def _spy_sample(*, current_phase: str, mix_1a_frac: float, rng):
            traj = orig_sample(current_phase=current_phase, mix_1a_frac=mix_1a_frac, rng=rng)
            sampled.append((cur_iter["idx"], current_phase, traj.phase, int(traj.iter_idx)))
            return traj

        def _fast_update(_traj, *, lr_now: float, step_timers=None):
            return {
                "loss_total": 0.0,
                "loss_pi": 0.0,
                "loss_val": 0.0,
                "loss_aux": 0.0,
                "grad_norm": 0.0,
                "loss_zero": 0.0,
                "loss_copy": 0.0,
                "pi_over_zero": 0.0,
                "pi_over_copy": 0.0,
                "sign_agree_big": 0.0,
                "amp_ratio": 0.0,
            }

        trainer.collect_trajectory = _spy_collect  # type: ignore[method-assign]
        trainer.replay.sample = _spy_sample  # type: ignore[method-assign]
        trainer.update_on_trajectory = _fast_update  # type: ignore[method-assign]

        trainer.train()
        metrics_rows = [
            json.loads(line)
            for line in (Path(cfg.out_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return trainer, collected, sampled, metrics_rows

    # Case 1: interleave_1a_every=0 (default, backward-compatible)
    tr0, col0, smp0, rows0 = _run_case(0, "interleave_0")
    exp0 = ["1a", "1a", "1b", "1b", "1b", "1b", "1b", "1b"]
    assert [ph for _, ph in col0] == exp0
    assert [r["phase"] for r in rows0] == exp0
    assert [int(t.iter_idx) for t in tr0.replay.buf_1a] == [0, 1]
    assert [int(t.iter_idx) for t in tr0.replay.buf_1b] == [6, 7]
    assert all(cph == ("1a" if it < 2 else "1b") for it, cph, _, _ in smp0)

    # Case 2: interleave_1a_every=3 -> refreshes buf_1a at iters 4 & 7 while keeping sample_phase='1b'
    tr3, col3, smp3, rows3 = _run_case(3, "interleave_3")
    exp3 = ["1a", "1a", "1b", "1b", "1a", "1b", "1b", "1a"]
    assert [ph for _, ph in col3] == exp3
    assert [r["phase"] for r in rows3] == exp3
    assert [int(t.iter_idx) for t in tr3.replay.buf_1a] == [4, 7]
    assert [int(t.iter_idx) for t in tr3.replay.buf_1b] == [5, 6]
    assert all(cph == ("1a" if it < 2 else "1b") for it, cph, _, _ in smp3)

    # During Stage 1b regime (iter >= 2), replay sampling mixes both 1a (including refreshed trajectories) and 1b
    in_1b_samples = [(tph, tit) for it, _, tph, tit in smp3 if it >= 2]
    assert {tph for tph, _ in in_1b_samples} == {"1a", "1b"}
    assert any(tph == "1a" and tit in (4, 7) for tph, tit in in_1b_samples)
    # Specifically on interleaved 1a steps (iters 4 & 7), sample_phase stays "1b" so buf_1b is still sampled
    interleaved_step_samples = [tph for it, cph, tph, _ in smp3 if it in (4, 7) and cph == "1b"]
    assert "1a" in interleaved_step_samples and "1b" in interleaved_step_samples
