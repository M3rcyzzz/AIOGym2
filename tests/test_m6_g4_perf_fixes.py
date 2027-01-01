"""Unit tests for the 4 Blackwell G4 zero-loss throughput fixes:
  1. `allow_b1=True` wired from `M6Trainer._compile_trainer_modules` / `enter_phase2` so `mb == 1` stays compiled under `dynamic=True`.
  2. `compact_ms` propagated through `_m6_unit_mem_cost`, `should_use_grad_ckpt`, `resolve_micro_batch`, and Phase 1 / Phase 2 / AAC updates.
  3. `--grad-ckpt-auto` / `--grad-ckpt-min-nodes` CLI parsing and end-to-end auto checkpointing with `compact_ms=True`.
  4. Scoped CUDA-only TF32 Tensor Core context manager (`_cuda_tf32_matmul_scope`) wrapping ONLY training
     updates (`phase1_update`, `phase2_update`, `phase2_update_aac`), preserving exact IEEE FP32 for Hflash
     rollouts and in-process DEV evaluations.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import math
from pathlib import Path
from typing import Any, Iterator

import pytest
import torch

import aio.m6.trainer as m6_trainer_mod
from aio.m6.model import CF_M6, MF_M6_V2, M6Config, M6Policy
from aio.m6.privileged import P_CV_DIM, P_EDGE_DIM, P_MV_DIM
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _cuda_tf32_matmul_scope,
    _m6_unit_mem_cost,
    resolve_micro_batch,
    should_use_grad_ckpt,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _make_tiny_m7_trainer(
    tmp_path: Path,
    *,
    stage: str = "phase1",
    phase2_algo: str = "rloo",
    grad_ckpt: bool | None = None,
    shape_bucketing: bool = False,
    compile_model: bool = False,
) -> M6Trainer:
    cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        out_dir=str(tmp_path),
        device="cpu",
        bf16=False,
        compile_model=compile_model,
        shape_bucketing=shape_bucketing,
        grad_ckpt=grad_ckpt,
        grad_ckpt_min_nodes=48,
        compact_ms=True,
        stage=stage,  # type: ignore[arg-type]
        phase2_algo=phase2_algo,  # type: ignore[arg-type]
        phase2_critic_warmup=0,
        phase2_critic_epochs=1,
        phase2_critic_d=32,
        phase2_critic_layers=1,
        phase2_ppo_epochs=1,
        phase2_groups=2,
        updates_per_iter=1,
        aux_coef=0.2,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    return M6Trainer(cfg)


# ==============================================================================
# Bug #2: `_m6_unit_mem_cost`, `should_use_grad_ckpt`, `resolve_micro_batch` + `compact_ms`
# ==============================================================================
def test_m6_unit_mem_cost_and_resolve_micro_batch_respect_compact_ms() -> None:
    cfg_m7 = M6TrainConfig(arch="m7_deep", m7_preset="deep", grad_ckpt=True)
    m7_deep = cfg_m7.to_m7_deep_config()

    # Exact flagship-scaled formula: compact (Ms=M) vs dual (Ms=2*M) on 48x20 @ T=288
    cost_dual = _m6_unit_mem_cost(48, 20, 288, cfg_m7, m6_cfg=m7_deep, compact_ms=False)
    cost_compact = _m6_unit_mem_cost(48, 20, 288, cfg_m7, m6_cfg=m7_deep, compact_ms=True)
    expected_dual = 288.0 * (88.0 * (1152.0 / 1536.0) + 0.08 * (48.0 * 40.0) * (256.0 / 320.0))
    expected_compact = 288.0 * (68.0 * (1152.0 / 1536.0) + 0.08 * (48.0 * 20.0) * (256.0 / 320.0))
    assert math.isclose(cost_dual, expected_dual, rel_tol=1e-9)
    assert math.isclose(cost_compact, expected_compact, rel_tol=1e-9)
    assert cost_compact < 0.62 * cost_dual

    # `single_slot_mv=True` matches `compact_ms=True` identically
    m7_ss = M7DeepConfig.from_preset("deep", single_slot_mv=True)
    assert math.isclose(
        _m6_unit_mem_cost(48, 20, 288, cfg_m7, m6_cfg=m7_ss, compact_ms=False),
        cost_compact,
        rel_tol=1e-9,
    )

    # `resolve_micro_batch` doubles compact 48x20 micro-batch on m7_deep (2 -> 4)
    assert resolve_micro_batch(48, cfg_m7, n_mv=20, seq_len=288, m6_cfg=m7_deep, compact_ms=False) == 2
    assert resolve_micro_batch(48, cfg_m7, n_mv=20, seq_len=288, m6_cfg=m7_deep, compact_ms=True) == 4
    assert resolve_micro_batch(48, cfg_m7, n_mv=20, seq_len=320, m6_cfg=m7_deep, compact_ms=False) == 2
    assert resolve_micro_batch(48, cfg_m7, n_mv=20, seq_len=320, m6_cfg=m7_deep, compact_ms=True) == 4

    # On flagship M6 (d_ch=1536, d_edge=320) at T=320, compact 48x20 is no longer crushed to mb=1
    cfg_fl = M6TrainConfig(size="flagship", grad_ckpt=True)
    m6_fl = M6Config(size="flagship")
    assert resolve_micro_batch(48, cfg_fl, n_mv=20, seq_len=320, m6_cfg=m6_fl, compact_ms=False) == 1
    assert resolve_micro_batch(48, cfg_fl, n_mv=20, seq_len=320, m6_cfg=m6_fl, compact_ms=True) == 2

    # On high-MV 48x40 @ T=320 (m7_deep), compact avoids mb=1 crush while dual stays guarded at mb=1
    assert resolve_micro_batch(48, cfg_m7, n_mv=40, seq_len=320, m6_cfg=m7_deep, compact_ms=False) == 1
    assert resolve_micro_batch(48, cfg_m7, n_mv=40, seq_len=320, m6_cfg=m7_deep, compact_ms=True) == 2

    # Auto grad-ckpt consistency: implicit `use_grad_ckpt=None` matches explicit `should_use_grad_ckpt(..., compact_ms=...)`
    cfg_auto = M6TrainConfig(arch="m7_deep", m7_preset="deep", grad_ckpt=None, grad_ckpt_min_nodes=48)
    for c, m, t in ((12, 5, 192), (12, 5, 288), (24, 10, 288), (24, 20, 288), (48, 20, 288)):
        for cmp_ms in (False, True):
            gc = should_use_grad_ckpt(c, m, cfg_auto, seq_len=t, m6_cfg=m7_deep, compact_ms=cmp_ms)
            mb_exp = resolve_micro_batch(
                c, cfg_auto, n_mv=m, seq_len=t, m6_cfg=m7_deep, use_grad_ckpt=gc, compact_ms=cmp_ms
            )
            mb_imp = resolve_micro_batch(c, cfg_auto, n_mv=m, seq_len=t, m6_cfg=m7_deep, compact_ms=cmp_ms)
            assert mb_imp == mb_exp
    # 12x5 @ T=192 under `--grad-ckpt-auto` gets full mb=16 on compact vs mb=8 on dual
    assert resolve_micro_batch(12, cfg_auto, n_mv=5, seq_len=192, m6_cfg=m7_deep, compact_ms=False) == 8
    assert resolve_micro_batch(12, cfg_auto, n_mv=5, seq_len=192, m6_cfg=m7_deep, compact_ms=True) == 16


def test_should_use_grad_ckpt_auto_respects_compact_ms() -> None:
    cfg_auto = M6TrainConfig(arch="m7_deep", m7_preset="deep", grad_ckpt=None, grad_ckpt_min_nodes=48)
    m7_deep = cfg_auto.to_m7_deep_config()

    # Node threshold check with compact_ms=True: 12x5 -> 17 < 48 (False); 48x20 -> 68 >= 48 (True)
    assert should_use_grad_ckpt(12, 5, cfg_auto, compact_ms=True) is False
    assert should_use_grad_ckpt(12, 5, cfg_auto, seq_len=288, m6_cfg=m7_deep, compact_ms=True) is False
    assert should_use_grad_ckpt(48, 20, cfg_auto, compact_ms=True) is True
    assert should_use_grad_ckpt(48, 20, cfg_auto, seq_len=192, m6_cfg=m7_deep, compact_ms=True) is True

    # 24x20: dual has 24 + 40 = 64 >= 48 (True), compact has 24 + 20 = 44 < 48 & cost 18351 <= 60000 (False)
    assert should_use_grad_ckpt(24, 20, cfg_auto, seq_len=288, m6_cfg=m7_deep, compact_ms=False) is True
    assert should_use_grad_ckpt(24, 20, cfg_auto, seq_len=288, m6_cfg=m7_deep, compact_ms=True) is False

    # Activation memory budget check respects compact_ms when node count is below min_nodes
    cfg_budget = M6TrainConfig(
        arch="m7_deep",
        m7_preset="deep",
        grad_ckpt=None,
        grad_ckpt_min_nodes=120,
        update_mem_budget_units_nogc=45_000.0,
    )
    assert should_use_grad_ckpt(48, 20, cfg_budget, seq_len=288, m6_cfg=m7_deep, compact_ms=False) is True
    assert should_use_grad_ckpt(48, 20, cfg_budget, seq_len=288, m6_cfg=m7_deep, compact_ms=True) is False

    # Explicit grad_ckpt=True / False overrides remain unconditional
    assert should_use_grad_ckpt(12, 5, M6TrainConfig(grad_ckpt=True), compact_ms=True) is True
    assert should_use_grad_ckpt(48, 20, M6TrainConfig(grad_ckpt=False), compact_ms=False) is False


# ==============================================================================
# Bug #1: `allow_b1=True` in `M6Trainer._compile_trainer_modules` & `enter_phase2`
# ==============================================================================
def test_trainer_compile_modules_sets_allow_b1_under_dynamic_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch._dynamo.reset()
    torch.manual_seed(2401)

    # 1. Default direct `M7DeepPolicy.compile_modules(dynamic=True)` API keeps allow_b1=None -> _compile_min_b == 2
    tiny_cfg = M7DeepConfig(
        size="custom", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, max_lag=16, temp_window=8
    )
    pol_direct = M7DeepPolicy(tiny_cfg)
    pol_direct.compile_modules(seq=True, step=True, dynamic=True, backend="aot_eager")
    assert pol_direct._compile_min_b == 2
    assert all(blk._compile_min_b == 2 for blk in pol_direct.blocks)
    pol_direct.uncompile_modules()

    # 2. `M6Trainer._compile_trainer_modules` with `shape_bucketing=False` (`dynamic=True`) sets `_compile_min_b == 1`
    tr_m7 = _make_tiny_m7_trainer(tmp_path / "m7_comp", shape_bucketing=False, compile_model=False)
    tr_m7.policy = M7DeepPolicy(tiny_cfg)
    tr_m7.ema_policy = copy.deepcopy(tr_m7.policy).eval()
    tr_m7.m6_cfg = tiny_cfg
    tr_m7._forward_seq_fn = tr_m7.policy.forward_seq
    tr_m7._compile_trainer_modules(backend="aot_eager")  # dynamic=None -> eff_dynamic=True!

    assert isinstance(tr_m7.policy, M7DeepPolicy)
    assert tr_m7.policy._compile_min_b == 1
    assert bool(tr_m7.policy._compiled_fns)
    for blk in tr_m7.policy.blocks:
        assert blk._compile_min_b == 1
        if blk.temp_attn is not None:
            assert blk.temp_attn._compile_min_b == 1
    assert tr_m7.aux_heads is not None and tr_m7.aux_heads._compile_min_b == 1
    assert not any("_orig_mod" in k for k in tr_m7.policy.state_dict())

    # Verify compiled M7DeepPolicy executes BOTH B=1 and B=2 cleanly with exact eager parity (<1e-5)
    pol_eager = copy.deepcopy(tr_m7.policy).train()
    tr_m7.policy.train()
    for B, T, C, M, gc in ((1, 6, 4, 3, True), (1, 6, 4, 3, False), (2, 6, 4, 3, True)):
        g = torch.Generator(device="cpu").manual_seed(100 + B * 10 + int(gc))
        cv = torch.randn(B, T, C, CF_M6, generator=g)
        mv = torch.randn(B, T, M, MF_M6_V2, generator=g)
        pp = torch.zeros(B, T, C, M, 3)
        cm = torch.ones(B, T, C)
        mm = torch.ones(B, T, M)
        ss = torch.ones(B, T, M)
        dm = torch.zeros(B, T, M, dtype=torch.bool)

        pol_eager.zero_grad(set_to_none=True)
        tr_m7.policy.zero_grad(set_to_none=True)
        oe = pol_eager.forward_seq(cv, mv, pp, cm, mm, ss, dm, grad_ckpt=gc, compact_ms=True)
        oc = tr_m7.policy.forward_seq(cv, mv, pp, cm, mm, ss, dm, grad_ckpt=gc, compact_ms=True)
        assert float((oe["delta_box_pub"] - oc["delta_box_pub"]).abs().max().item()) < 1e-5
        oe["delta_box_pub"].square().mean().backward()
        oc["delta_box_pub"].square().mean().backward()
        for (_, pe), (_, pc) in zip(pol_eager.named_parameters(), tr_m7.policy.named_parameters()):
            if pe.grad is not None:
                assert pc.grad is not None
                assert float((pe.grad - pc.grad).abs().max().item()) < 1e-4

        with torch.no_grad():
            pol_eager.eval()
            tr_m7.policy.eval()
            re = pol_eager.step(cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0], compact_ms=True)
            rc = tr_m7.policy.step(cv[:, 0], mv[:, 0], pp[:, 0], cm[:, 0], mm[:, 0], ss[:, 0], dm[:, 0], compact_ms=True)
            assert float((re["delta_box_pub"] - rc["delta_box_pub"]).abs().max().item()) < 1e-5
            pol_eager.train()
            tr_m7.policy.train()

    # Verify enter_phase2 also wires allow_b1=True onto anchor_policy
    tr_m7.cfg.compile_model = True
    monkeypatch.setattr(tr_m7, "_resolve_compile_backend", lambda backend=None: "aot_eager")
    tr_m7.enter_phase2()
    assert isinstance(tr_m7.anchor_policy, M7DeepPolicy)
    assert tr_m7.anchor_policy._compile_min_b == 1
    assert all(blk._compile_min_b == 1 for blk in tr_m7.anchor_policy.blocks)
    tr_m7.policy.uncompile_modules()
    tr_m7.anchor_policy.uncompile_modules()

    # 3. `M6Policy` path also receives `allow_b1=True` (`_compile_allow_b1 is True`)
    cfg_m6 = M6TrainConfig(
        arch="m6",
        size="small",
        out_dir=str(tmp_path / "m6_comp"),
        device="cpu",
        bf16=False,
        compile_model=False,
        shape_bucketing=False,
        aux_coef=0.2,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    tr_m6 = M6Trainer(cfg_m6)
    tiny_m6_cfg = M6Config(size="custom", d_ch=32, d_edge=16, n_layers=2, n_heads=2, d_ff=64, max_lag=16, temp_window=8)
    tr_m6.policy = M6Policy(tiny_m6_cfg)
    tr_m6.m6_cfg = tiny_m6_cfg
    tr_m6._compile_trainer_modules(backend="aot_eager")
    assert isinstance(tr_m6.policy, M6Policy)
    assert tr_m6.policy._compile_allow_b1 is True
    assert all(blk._compile_min_b == 1 for blk in tr_m6.policy.blocks)
    assert tr_m6.aux_heads is not None and tr_m6.aux_heads._compile_min_b == 1
    tr_m6.policy.uncompile_modules()
    tr_m6.aux_heads.uncompile_modules()


# ==============================================================================
# Bug #3: CLI `--grad-ckpt-auto` parsing & end-to-end auto decision
# ==============================================================================
def test_train_m6_cli_grad_ckpt_auto_sets_none_and_integrates_with_compact_ms() -> None:
    ap = build_arg_parser()
    cfg = build_m6_train_config_from_args(
        ap.parse_args([
            "--arch", "m7_deep",
            "--m7-preset", "deep",
            "--m6-flagship",
            "--grad-ckpt-auto",
            "--grad-ckpt-min-nodes", "48",
            "--update-mem-budget-units", "145000",
            "--update-mem-budget-units-nogc", "60000",
        ])
    )
    assert cfg.grad_ckpt is None
    assert cfg.grad_ckpt_min_nodes == 48
    assert cfg.compact_ms is True
    m7_deep = cfg.to_m7_deep_config()
    assert should_use_grad_ckpt(12, 5, cfg, seq_len=288, m6_cfg=m7_deep, compact_ms=True) is False
    assert should_use_grad_ckpt(48, 20, cfg, seq_len=288, m6_cfg=m7_deep, compact_ms=True) is True
    assert resolve_micro_batch(48, cfg, n_mv=20, seq_len=288, m6_cfg=m7_deep, compact_ms=True) == 4

    # Default (no --grad-ckpt-auto) preserves grad_ckpt=True; conflicting flags raise
    cfg_def = build_m6_train_config_from_args(ap.parse_args(["--arch", "m7_deep"]))
    assert cfg_def.grad_ckpt is True
    with pytest.raises(ValueError, match="Cannot combine --grad-ckpt-auto"):
        build_m6_train_config_from_args(ap.parse_args(["--grad-ckpt-auto", "--grad-ckpt"]))
    with pytest.raises(ValueError, match="Cannot combine --grad-ckpt-auto"):
        build_m6_train_config_from_args(ap.parse_args(["--grad-ckpt-auto", "--no-grad-ckpt"]))


# ==============================================================================
# Bug #4: Scoped CUDA-only TF32 Tensor Cores (strictly inside training updates)
# ==============================================================================
def test_cuda_tf32_matmul_scope_restores_on_exit_and_exception(tmp_path: Path) -> None:
    prev_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    prev_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if has_cuda_matmul else None
    has_cudnn = hasattr(torch.backends, "cudnn")
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32) if has_cudnn else None
    try:
        if prev_prec is not None:
            torch.set_float32_matmul_precision("highest")
        if prev_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        if prev_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = False

        # 1. CPU trainer init and disabled scope MUST NOT mutate global TF32/precision state
        _make_tiny_m7_trainer(tmp_path / "cpu_tf32")
        with _cuda_tf32_matmul_scope(enabled=False):
            if prev_prec is not None:
                assert torch.get_float32_matmul_precision() == "highest"
            if prev_matmul is not None:
                assert torch.backends.cuda.matmul.allow_tf32 is False
            if prev_cudnn is not None:
                assert torch.backends.cudnn.allow_tf32 is False

        # 2. Enabled scope activates TF32 inside block and restores exact prior IEEE FP32 state on normal exit
        with _cuda_tf32_matmul_scope(enabled=True):
            if prev_prec is not None:
                assert torch.get_float32_matmul_precision() == "high"
            if prev_matmul is not None:
                assert torch.backends.cuda.matmul.allow_tf32 is True
            if prev_cudnn is not None:
                assert torch.backends.cudnn.allow_tf32 is True
        if prev_prec is not None:
            assert torch.get_float32_matmul_precision() == "highest"
        if prev_matmul is not None:
            assert torch.backends.cuda.matmul.allow_tf32 is False
        if prev_cudnn is not None:
            assert torch.backends.cudnn.allow_tf32 is False

        # 3. Enabled scope MUST also restore exact prior IEEE FP32 state when an exception is raised
        with pytest.raises(RuntimeError, match="boom"):
            with _cuda_tf32_matmul_scope(enabled=True):
                if prev_prec is not None:
                    assert torch.get_float32_matmul_precision() == "high"
                if prev_matmul is not None:
                    assert torch.backends.cuda.matmul.allow_tf32 is True
                raise RuntimeError("boom")
        if prev_prec is not None:
            assert torch.get_float32_matmul_precision() == "highest"
        if prev_matmul is not None:
            assert torch.backends.cuda.matmul.allow_tf32 is False
        if prev_cudnn is not None:
            assert torch.backends.cudnn.allow_tf32 is False
    finally:
        if prev_prec is not None:
            torch.set_float32_matmul_precision(prev_prec)
        if prev_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        if prev_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn


# ==============================================================================
# End-to-End Call-Site Audit: Phase 1, Phase 2 RLOO, Phase 2 AAC & Checkpoint Resume
# ==============================================================================
def test_trainer_update_call_sites_pass_compact_ms_and_resume_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    B, T, C, M = 2, 6, 4, 3
    seen_gc: list[bool] = []
    seen_mb: list[bool] = []
    seen_tf32_scope: list[bool] = []
    orig_gc = m6_trainer_mod.should_use_grad_ckpt
    orig_mb = m6_trainer_mod.resolve_micro_batch
    orig_scope = m6_trainer_mod._cuda_tf32_matmul_scope

    def _spy_gc(*args: Any, **kwargs: Any) -> bool:
        seen_gc.append(bool(kwargs.get("compact_ms", False)))
        return orig_gc(*args, **kwargs)

    def _spy_mb(*args: Any, **kwargs: Any) -> int:
        seen_mb.append(bool(kwargs.get("compact_ms", False)))
        return orig_mb(*args, **kwargs)

    @contextmanager
    def _spy_scope(*, enabled: bool) -> Iterator[None]:
        seen_tf32_scope.append(bool(enabled))
        with orig_scope(enabled=enabled):
            yield

    monkeypatch.setattr(m6_trainer_mod, "should_use_grad_ckpt", _spy_gc)
    monkeypatch.setattr(m6_trainer_mod, "resolve_micro_batch", _spy_mb)
    monkeypatch.setattr(m6_trainer_mod, "_cuda_tf32_matmul_scope", _spy_scope)

    # 1. Phase 1 update passes compact_ms=True to both helpers + enters TF32 scope + last.pt resume compat
    tr_p1 = _make_tiny_m7_trainer(tmp_path / "p1_resume", stage="phase1", grad_ckpt=True)
    tr_p1.recent_ring.append(
        {
            "cv_feat": torch.randn(B, T, C, CF_M6),
            "mv_feat": torch.randn(B, T, M, MF_M6_V2),
            "pair_prior": torch.zeros(B, T, C, M, 3),
            "cv_mask": torch.ones(B, T, C),
            "mv_mask": torch.ones(B, T, M),
            "s_sign": torch.ones(B, T, M),
            "dual_mv": torch.zeros(B, T, M, dtype=torch.bool),
            "oracle_a_can": torch.zeros(B, T, M),
            "action_mask": torch.ones(B, T, M, dtype=torch.bool),
            "alive_ctrl": torch.ones(B, T, dtype=torch.bool),
            "has_linear": torch.ones(B, dtype=torch.bool),
            "dir_known": torch.ones(B, M, dtype=torch.bool),
            "pre_steps": 0,
            "compact_ms": True,
        }
    )
    tr_p1.phase1_update(lr_now=1e-4)
    assert seen_gc == [True] and seen_mb == [True] and seen_tf32_scope == [False]

    # Save last.pt from grad_ckpt=True trainer and resume cleanly into grad_ckpt=None (--grad-ckpt-auto) trainer
    tr_p1.save_checkpoint(completed_step=40)
    tr_resumed = _make_tiny_m7_trainer(tmp_path / "p1_resume", stage="phase1", grad_ckpt=None)
    tr_resumed.load_checkpoint(tr_p1.last_ckpt_path)
    assert tr_resumed.completed_step == 40
    assert tr_resumed.cfg.grad_ckpt is None
    for k, v in tr_p1.policy.state_dict().items():
        assert torch.equal(v, tr_resumed.policy.state_dict()[k]), f"State mismatch on key {k}"

    # 2. Phase 2 RLOO update passes compact_ms=True to both helpers + enters TF32 scope
    seen_gc.clear()
    seen_mb.clear()
    seen_tf32_scope.clear()
    tr_rloo = _make_tiny_m7_trainer(tmp_path / "p2_rloo", stage="phase2", phase2_algo="rloo", grad_ckpt=None)
    rollout_rloo = {
        "B_u": 1,
        "G": 2,
        "k0": 0,
        "prefix": None,
        "compact_ms": True,
        "cv_feat": torch.randn(B, T, C, CF_M6),
        "mv_feat": torch.randn(B, T, M, MF_M6_V2),
        "pair_prior": torch.zeros(B, T, C, M, 3),
        "cv_mask": torch.ones(B, T, C),
        "mv_mask": torch.ones(B, T, M),
        "s_sign": torch.ones(B, T, M),
        "dual_mv": torch.zeros(B, T, M, dtype=torch.bool),
        "u_raw": torch.zeros(B, T, M),
        "lp_old": torch.zeros(B, T),
        "act_mask": torch.ones(B, T, M, dtype=torch.bool),
        "alive_pre": torch.ones(B, T, dtype=torch.bool),
        "adv": torch.zeros(B, T),
    }
    tr_rloo.phase2_update(rollout_rloo, lr_now=1e-5)
    assert seen_gc == [True] and seen_mb == [True] and seen_tf32_scope == [False]

    # 3. Phase 2 AAC update passes compact_ms=True to both helpers + enters TF32 scope
    seen_gc.clear()
    seen_mb.clear()
    seen_tf32_scope.clear()
    tr_aac = _make_tiny_m7_trainer(tmp_path / "p2_aac", stage="phase2", phase2_algo="aac", grad_ckpt=None)
    rollout_aac = {
        **rollout_rloo,
        "B_u": B,
        "G": 1,
        "priv_cv": torch.zeros(B, T, C, P_CV_DIM),
        "priv_mv": torch.zeros(B, T, M, P_MV_DIM),
        "priv_edge": torch.zeros(B, T, C, M, P_EDGE_DIM),
        "ret_sym_target": torch.zeros(B, T),
    }
    tr_aac.phase2_update_aac(rollout_aac, lr_now=1e-5, p2_idx=0)
    assert seen_gc == [True] and seen_mb == [True] and seen_tf32_scope == [False]
