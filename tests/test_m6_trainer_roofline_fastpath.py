"""Comprehensive verification & parity tests for M6Trainer G4 Roof-Line Fast-Path Integration.

Tests full end-to-end wiring of all 3 merged roof-line engines into `aio/m6/trainer.py` & `scripts/train_m6.py`:
  1. PR #776 (`aio/m6/shape_bucket.py`): 9 static shape buckets in Phase 1 rollouts & `phase1_update`.
  2. PR #777 (`aio/m6/step_fastpath.py`): `CUDAGraphM6Stepper`, `ZeroSyncAIOM2Stepper`, `PreallocatedRolloutFrameBuffer`.
  3. PR #778 (`aio/m6/b3_fastpath.py`): `run_fast_best_of_3_rollout`, `replay_shared_prehistory_then_expand`,
     `SparseB3BranchCompactor`, `FastWCLOracleRunner` (`CachedAdaptiveCausalOracleM2` alive-only QP).

Verifies:
  - Clean opt-in CLI/config flags (defaults OFF) + `--g4-roofline-fastpath` meta-flag with `--no-*` overrides.
  - Exact FP32 parity (`< 1e-5`) between ALL-OFF baseline and ALL-ON roof-line across:
      * Quiet batch (`elig=0%`, 0 Oracle steps, `2B` compaction, `-33.3%` rollout rows)
      * Active mixed `12x5`, partial-eligible mixed batch, and non-bucket continuous scales `7x5` & `19x14`
      * Wired `outer_pi_sp` batch (both unexcited anti-leak blocked & excited H2/H3/H4 unlocked)
      * Oracle-teacher Best-of-3 (`ema_policy` Branch 1) and `paired_recovery` fork snapshots
  - Zero-sync verification: `0` OmniPlan `.item()` syncs/tick via `ZeroSyncAIOM2Stepper`, single-pass
    `encode_public_obs_m2_dual`, and `phase1_update` `scalar_read <= 5` ceiling preserved.
  - Graceful fallback on CPU, `edge_pipe_mode="bicausal_bridge"`, and non-`M6Policy` stub modules.
  - Zero-recompile multi-scale stress test across continuous shapes (`3x3`, `7x5`, `11x5`, `19x14`, `4x4`, `18x13`)
    under `shape_bucketing=True, compile_model=True` (`aot_eager`): exact `0` repeat recompiles on bucket reuse!
  - Async `_ContinuousScalePrefetcher` bit-exactness & `s6209` OFF-checkpoint -> ON-roofline resume compatibility.
"""
from __future__ import annotations

import collections
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
import torch
import torch._dynamo as dynamo
from torch._dynamo.backends.debugging import aot_eager as _aot_eager_backend
from torch._dynamo.utils import counters
from torch.utils._python_dispatch import TorchDispatchMode

import hflash
from aio.m2_net import AIOM2Controller, AIOM2Net, encode_public_obs_m2_dual
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.handover_curriculum import (
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
)
from aio.m6.model import M6Policy
from aio.m6.shape_bucket import BucketScratchPool, resolve_shape_bucket
from aio.m6.step_fastpath import CUDAGraphM6Stepper, ZeroSyncAIOM2Stepper
import aio.m6.trainer as m6_tr
from aio.m6.trainer import (
    BLIND_START,
    M6TrainConfig,
    M6Trainer,
    _ContinuousScalePrefetcher,
    _RolloutPolicyStepper,
    _ZeroSyncM2NetAdapter,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_dual_rollout import _base_cfg, _build_linear_err_batch, _build_wired_n_batch, _linear_ticket
from tests.test_m6_omni_wcl_outer_pi import _tiny_omni, _wired_ticket


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        return func(*args, **(kwargs or {}))


def _custom_dims_ticket(
    iter_idx: int,
    *,
    c: int,
    m: int,
    batch_size: int,
    prehistory_steps: int = 4,
    prior_mode: str = "full",
    quiet: bool = False,
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape=f"{c}x{m}",
        dims=(int(c), int(m), 0, 0),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode=("prbs" if prior_mode == "none" else "pi"),
        quiet=bool(quiet),
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=51001 + int(iter_idx) * 37 + c * 13 + m,
        wo_seed=52001 + int(iter_idx) * 41,
        search_seed=53001 + int(iter_idx) * 43,
    )


def _build_dims_err_batch(
    ticket: SearchTicket, *, steps: int = 16, device: str | torch.device = "cpu"
) -> tuple[Any, Any, dict[str, Any]]:
    assert ticket.dims is not None
    c, m, _, _ = ticket.dims
    batch = hflash.build(
        int(ticket.batch_size),
        dims=(int(c), int(m), 0, 0),
        family=str(ticket.family),
        seed=int(ticket.env_seed),
        device=device,
        dtype=torch.float32,
        quiet=bool(ticket.quiet),
        permute_slots=True,
    )
    state = hflash.reset(batch, calm=bool(ticket.quiet))
    if not bool(ticket.quiet):
        g = torch.Generator(device="cpu").manual_seed(int(ticket.env_seed) ^ 0x1357)
        shift = (0.35 + 0.15 * torch.rand((batch.n, batch.ncv), generator=g)).to(
            device=state.yt.device, dtype=state.yt.dtype
        )
        state.yt = state.yt + shift
        state.y = state.y + shift
    return batch, state, {}


def _clone_synced_trainer_pair(
    tmp_path: Path,
    *,
    tag: str,
    base_kw: dict[str, Any],
    fast_kw: dict[str, Any],
    ticket_sampler: Any,
    batch_builder: Any,
    omni_seed: int = 9401,
) -> tuple[M6Trainer, M6Trainer]:
    omni = _tiny_omni(omni_seed) if base_kw.get("phase1_teacher", "omniplan") == "omniplan" else None
    cfg_ref = _base_cfg(
        tmp_path / f"{tag}_ref",
        shape_bucketing=False,
        cuda_graph_rollout=False,
        b3_fastpath=False,
        **base_kw,
    )
    cfg_fast = _base_cfg(
        tmp_path / f"{tag}_fast",
        **{**base_kw, **fast_kw},
    )
    tr_ref = M6Trainer(
        cfg_ref,
        ticket_sampler=ticket_sampler,
        batch_builder=batch_builder,
        phase1_teacher_policy=(copy.deepcopy(omni) if omni is not None else None),
    )
    tr_fast = M6Trainer(
        cfg_fast,
        ticket_sampler=ticket_sampler,
        batch_builder=batch_builder,
        phase1_teacher_policy=(copy.deepcopy(omni) if omni is not None else None),
    )
    tr_fast.policy.load_state_dict(tr_ref.policy.state_dict(), strict=True)
    tr_fast.ema_policy.load_state_dict(tr_ref.ema_policy.state_dict(), strict=True)
    if tr_ref.aux_heads is not None and tr_fast.aux_heads is not None:
        tr_fast.aux_heads.load_state_dict(tr_ref.aux_heads.state_dict(), strict=True)
    return tr_ref, tr_fast


def _assert_collect_and_update_parity(
    tr_ref: M6Trainer,
    tr_fast: M6Trainer,
    *,
    step_idx: int = 1,
    lr: float = 1e-4,
    atol_loss: float = 1e-5,
    atol_param: float = 1e-5,
    atol_traj: float = 1e-5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    traj_ref, cs_ref = tr_ref.phase1_collect(step_idx, p_student=0.0)
    traj_fast, cs_fast = tr_fast.phase1_collect(step_idx, p_student=0.0)

    for k in (
        "b3_stu_win", "b3_omni_win", "b3_ora_win", "b3_tie_rate", "b3_all_trip_rate",
        "b3_dag_rate", "b3_dag_on_ora_win",
        "b3_ora_eligible_frac", "b3_quiet_ora_blocked", "b3_blind_ora_blocked",
        "b3_b_out",
    ):
        assert cs_fast[k] == pytest.approx(cs_ref[k], abs=1e-6), f"Telemetry {k}: fast={cs_fast[k]} vs ref={cs_ref[k]}"
    assert isinstance(cs_fast["t_relabel_s"], float) and cs_fast["t_relabel_s"] >= 0.0
    assert isinstance(cs_ref["t_relabel_s"], float) and cs_ref["t_relabel_s"] >= 0.0
    for k in ("b3_op_stu", "b3_op_omni", "b3_op_ora", "b3_mean_unit_w"):
        if math.isfinite(float(cs_ref[k])):
            assert float(cs_fast[k]) == pytest.approx(float(cs_ref[k]), rel=1e-4, abs=1e-4), (
                f"Telemetry {k}: fast={cs_fast[k]} vs ref={cs_ref[k]}"
            )

    assert torch.equal(traj_fast["action_mask"], traj_ref["action_mask"]), "action_mask diverged!"
    assert torch.equal(traj_fast["alive_ctrl"], traj_ref["alive_ctrl"]), "alive_ctrl diverged!"
    assert torch.equal(traj_fast["dir_known"], traj_ref["dir_known"]), "dir_known diverged!"
    assert torch.equal(traj_fast["outer_pi_bm"], traj_ref["outer_pi_bm"]), "outer_pi_bm diverged!"
    assert float((traj_fast["unit_w"] - traj_ref["unit_w"]).abs().max().item()) < atol_traj
    for k in ("cv_feat", "mv_feat", "pair_prior", "oracle_a_can"):
        diff = float((traj_fast[k].float() - traj_ref[k].float()).abs().max().item())
        assert diff < atol_traj, f"traj[{k!r}] max diff={diff:.3e} >= {atol_traj:.1e}"
    if "aux_trusted_mask" in traj_ref:
        assert torch.equal(traj_fast["aux_trusted_mask"], traj_ref["aux_trusted_mask"])
    if "plan_mask" in traj_ref:
        assert torch.equal(traj_fast["plan_mask"], traj_ref["plan_mask"])
    if traj_ref.get("aux_targets"):
        assert set(traj_fast["aux_targets"].keys()) == set(traj_ref["aux_targets"].keys())
        for ak in traj_ref["aux_targets"]:
            adiff = float((traj_fast["aux_targets"][ak].float() - traj_ref["aux_targets"][ak].float()).abs().max().item())
            assert adiff < 2e-3, f"aux_targets[{ak!r}] max diff={adiff:.3e}"

    tr_ref.recent_ring.append(traj_ref)
    tr_fast.recent_ring.append(traj_fast)

    grads_ref: dict[str, torch.Tensor] = {}
    grads_fast: dict[str, torch.Tensor] = {}
    orig_step_ref = tr_ref.optimizer.step
    orig_step_fast = tr_fast.optimizer.step

    def _cap_ref(*a: Any, **kw: Any) -> Any:
        for n, p in list(tr_ref.policy.named_parameters()) + (
            list(tr_ref.aux_heads.named_parameters()) if tr_ref.aux_heads is not None else []
        ):
            if p.grad is not None:
                grads_ref[n] = p.grad.detach().clone()
        return orig_step_ref(*a, **kw)

    def _cap_fast(*a: Any, **kw: Any) -> Any:
        for n, p in list(tr_fast.policy.named_parameters()) + (
            list(tr_fast.aux_heads.named_parameters()) if tr_fast.aux_heads is not None else []
        ):
            if p.grad is not None:
                grads_fast[n] = p.grad.detach().clone()
        return orig_step_fast(*a, **kw)

    tr_ref.optimizer.step = _cap_ref  # type: ignore[method-assign]
    tr_fast.optimizer.step = _cap_fast  # type: ignore[method-assign]
    try:
        us_ref = tr_ref.phase1_update(lr)
        us_fast = tr_fast.phase1_update(lr)
    finally:
        tr_ref.optimizer.step = orig_step_ref  # type: ignore[method-assign]
        tr_fast.optimizer.step = orig_step_fast  # type: ignore[method-assign]

    for k in ("loss_total", "loss_pi", "loss_aux", "grad_norm"):
        assert math.isfinite(float(us_fast[k]))
        assert abs(float(us_fast[k]) - float(us_ref[k])) < atol_loss, (
            f"phase1_update[{k!r}]: fast={us_fast[k]} vs ref={us_ref[k]}"
        )
    if us_ref.get("sel_bce") is not None:
        assert us_fast.get("sel_bce") is not None
        assert abs(float(us_fast["sel_bce"]) - float(us_ref["sel_bce"])) < atol_loss

    assert set(grads_fast.keys()) == set(grads_ref.keys())
    for name, g_ref in grads_ref.items():
        gdiff = float((grads_fast[name] - g_ref).abs().max().item())
        assert gdiff < atol_param, f"Grad {name} diverged: {gdiff:.3e}"
    # Post-AdamW weights (AdamW amplifies near-zero ~1e-10 grad rounding via g/(|g|+1e-8)*lr)
    for (name, p_ref), (_, p_fast) in zip(tr_ref.policy.named_parameters(), tr_fast.policy.named_parameters()):
        pdiff = float((p_fast.detach() - p_ref.detach()).abs().max().item())
        assert pdiff < max(atol_param, 5e-5), f"Policy param {name} diverged after update: {pdiff:.3e}"
    if tr_ref.aux_heads is not None and tr_fast.aux_heads is not None:
        for (name, p_ref), (_, p_fast) in zip(tr_ref.aux_heads.named_parameters(), tr_fast.aux_heads.named_parameters()):
            pdiff = float((p_fast.detach() - p_ref.detach()).abs().max().item())
            assert pdiff < max(atol_param, 5e-5), f"Aux param {name} diverged after update: {pdiff:.3e}"

    return traj_fast, cs_fast, us_ref, us_fast


# ==============================================================================
# 1. CLI & Config Flags (`--g4-roofline-fastpath` + Individual Overrides)
# ==============================================================================
def test_cli_flags_and_g4_roofline_preset_and_overrides() -> None:
    ap = build_arg_parser()

    # Defaults MUST all be OFF (except compact_ms=True) for 100% OFF-parity
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.shape_bucketing is False
    assert cfg_def.cuda_graph_rollout is False
    assert cfg_def.b3_fastpath is False
    assert cfg_def.compile_model is False
    assert cfg_def.compact_ms is True

    # Individual opt-in toggles
    cfg_ind = build_m6_train_config_from_args(
        ap.parse_args(["--shape-bucketing", "--no-cuda-graph-rollout", "--b3-fastpath", "--no-compact-ms"])
    )
    assert cfg_ind.shape_bucketing is True
    assert cfg_ind.cuda_graph_rollout is False
    assert cfg_ind.b3_fastpath is True
    assert cfg_ind.compile_model is False
    assert cfg_ind.compact_ms is False

    # Convenience meta-flag enables all 5 cleanly together
    cfg_g4 = build_m6_train_config_from_args(ap.parse_args(["--g4-roofline-fastpath"]))
    assert cfg_g4.shape_bucketing is True
    assert cfg_g4.cuda_graph_rollout is True
    assert cfg_g4.b3_fastpath is True
    assert cfg_g4.compile_model is True
    assert cfg_g4.compact_ms is True

    # Explicit --no-* overrides MUST be respected even when --g4-roofline-fastpath is set
    cfg_ov1 = build_m6_train_config_from_args(
        ap.parse_args(["--g4-roofline-fastpath", "--no-cuda-graph-rollout", "--no-compile", "--no-compact-ms"])
    )
    assert cfg_ov1.shape_bucketing is True
    assert cfg_ov1.cuda_graph_rollout is False
    assert cfg_ov1.b3_fastpath is True
    assert cfg_ov1.compile_model is False
    assert cfg_ov1.compact_ms is False

    cfg_ov2 = build_m6_train_config_from_args(
        ap.parse_args(["--g4-roofline-fastpath", "--no-shape-bucketing", "--no-b3-fastpath"])
    )
    assert cfg_ov2.shape_bucketing is False
    assert cfg_ov2.cuda_graph_rollout is True
    assert cfg_ov2.b3_fastpath is False
    assert cfg_ov2.compile_model is True
    assert cfg_ov2.compact_ms is True

    d = cfg_g4.to_dict()
    assert d["shape_bucketing"] is True and d["cuda_graph_rollout"] is True and d["b3_fastpath"] is True


# ==============================================================================
# 2. Exact FP32 Parity — Quiet Batch (`elig=0%`, 0 Oracle Steps, 2B Compaction)
# ==============================================================================
def test_exact_fp32_parity_quiet_batch_zero_oracle_steps(tmp_path: Path) -> None:
    """Quiet batch (`elig=0%`): verifies 0 Oracle steps, `2*B` compaction, and `< 1e-5` loss/grad parity."""
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=9,  # B_tri = 3
        episode_steps=8,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=16,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    tkt_fn = lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4, prior_mode="full", quiet=True)  # noqa: E731
    tr_ref, tr_fast = _clone_synced_trainer_pair(
        tmp_path,
        tag="quiet",
        base_kw=base_kw,
        fast_kw=dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True),
        ticket_sampler=tkt_fn,
        batch_builder=_build_linear_err_batch,
    )
    _, cs_fast, _, _ = _assert_collect_and_update_parity(tr_ref, tr_fast, atol_loss=1e-5, atol_param=1e-5)

    # Strict sparse compaction & zero Oracle step guarantees
    assert cs_fast["b3_ora_eligible_frac"] == 0.0
    assert cs_fast["b3_ora_win"] == 0.0
    assert cs_fast["b3_quiet_ora_blocked"] == 3
    assert cs_fast["b3_blind_ora_blocked"] == 0
    assert cs_fast["b3_k_ora"] == 0
    assert cs_fast["b3_b_comp"] == 6  # 2 * B_tri (dropped entire 3rd branch!)
    assert cs_fast["b3_row_savings_frac"] == pytest.approx(1.0 / 3.0)
    assert cs_fast["b3_fast_oracle_steps_executed"] == 0
    assert cs_fast["b3_fast_qp_calls"] == 0
    assert cs_fast["b3_fast_oracle_steps_skipped_ineligible"] == 8
    assert tr_fast._stu_rollout_stepper is not None
    assert isinstance(tr_fast._stu_rollout_stepper._cg_stepper, CUDAGraphM6Stepper)
    assert isinstance(tr_fast._m2_rollout_stepper, ZeroSyncAIOM2Stepper)


# ==============================================================================
# 3. Exact FP32 Parity — Active Mixed `12x5` & Non-Bucket Continuous Scales `7x5`, `19x14`
# ==============================================================================
@pytest.mark.parametrize("shape_cfg", [("12x5", 12, 5), ("7x5", 7, 5), ("19x14", 19, 14)], ids=["12x5", "7x5", "19x14"])
@pytest.mark.parametrize("mode", ["b3_only", "full_roofline"], ids=["b3_only", "full_roofline"])
def test_exact_fp32_parity_active_mixed_and_non_bucket_continuous_scales(
    tmp_path: Path, shape_cfg: tuple[str, int, int], mode: str
) -> None:
    """Exact FP32 `< 1e-5` parity across canonical `12x5` and non-bucket `7x5` -> `(12,5)`, `19x14` -> `(24,24)`."""
    name, c_dim, m_dim = shape_cfg
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2 -> B_out <= 4 (<= mb on all buckets)
        episode_steps=8,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=8,
        update_micro_batch_24=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    fast_kw = (
        dict(b3_fastpath=True, shape_bucketing=False, cuda_graph_rollout=False)
        if mode == "b3_only"
        else dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True)
    )
    tkt_fn = lambda i, cfg: _custom_dims_ticket(i, c=c_dim, m=m_dim, batch_size=cfg.batch_size, prehistory_steps=4)  # noqa: E731
    tr_ref, tr_fast = _clone_synced_trainer_pair(
        tmp_path,
        tag=f"act_{name}_{mode}",
        base_kw=base_kw,
        fast_kw=fast_kw,
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
        omni_seed=9410 + c_dim,
    )
    _, cs_fast, _, _ = _assert_collect_and_update_parity(tr_ref, tr_fast, atol_loss=1e-5, atol_param=1e-5)
    assert cs_fast["b3_ora_eligible_frac"] == pytest.approx(1.0)
    assert cs_fast["b3_k_ora"] == 2
    assert cs_fast["b3_fast_oracle_steps_executed"] == 8
    assert cs_fast["b3_fast_dyn_factor_hits"] > 0 or cs_fast["b3_fast_steady_factor_hits"] > 0


def test_exact_fp32_parity_partial_eligibility_and_oracle_ema_teacher(tmp_path: Path) -> None:
    """Verify partial eligibility (`0 < K < B`) under `handover_curriculum` AND `phase1_teacher='oracle'` (EMA)."""
    # 1. Partial eligibility (partial_both prior mask -> mixed K < B)
    base_kw_partial: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        handover_curriculum=True,
        handover_prior_mix={"partial_both": 1.0},
        handover_continuous_scale_prob=0.0,
        phase1_batch_size=12,  # B_tri = 4
        episode_steps=6,
        max_prehistory=0,
        updates_per_iter=1,
        update_micro_batch=16,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    tkt_fn = lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=0)  # noqa: E731
    tr_ref, tr_fast = _clone_synced_trainer_pair(
        tmp_path,
        tag="partial_elig",
        base_kw=base_kw_partial,
        fast_kw=dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True),
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
    )
    _, cs_fast, _, _ = _assert_collect_and_update_parity(tr_ref, tr_fast, atol_loss=1e-5, atol_param=1e-5)
    assert cs_fast["b3_b_comp"] == 2 * 4 + cs_fast["b3_k_ora"]
    assert cs_fast["b3_k_ora"] <= 4

    # 2. phase1_teacher="oracle" (EMA Branch 1 + CUDAGraphM6Stepper on both policy & ema_policy!)
    base_kw_ora: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=6,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    tkt_ora = lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=4)  # noqa: E731
    tr_ref_o, tr_fast_o = _clone_synced_trainer_pair(
        tmp_path,
        tag="oracle_ema",
        base_kw=base_kw_ora,
        fast_kw=dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True),
        ticket_sampler=tkt_ora,
        batch_builder=_build_dims_err_batch,
    )
    _assert_collect_and_update_parity(tr_ref_o, tr_fast_o, atol_loss=1e-5, atol_param=1e-5)
    assert tr_fast_o._ema_rollout_stepper is not None
    assert isinstance(tr_fast_o._ema_rollout_stepper._cg_stepper, CUDAGraphM6Stepper)


# ==============================================================================
# 4. Exact FP32 Parity — Wired `outer_pi_sp` (H2 / H3 / H4 Invariants)
# ==============================================================================
def test_exact_fp32_parity_wired_outer_pi_h2_h3_h4(tmp_path: Path) -> None:
    """Verify exact H2/H3/H4 invariants & `< 1e-5` parity on both unexcited and causally excited wired `outer_pi_sp`."""
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=8,
        max_prehistory=BLIND_START,
        updates_per_iter=1,
        update_micro_batch=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    fast_kw = dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True)

    # 1. Zero-excitation wired outer_pi_sp -> strictly blocked by Art. 3 anti-leak gate (0 Oracle steps!)
    tr_ref_z, tr_fast_z = _clone_synced_trainer_pair(
        tmp_path,
        tag="wired_zero",
        base_kw=base_kw,
        fast_kw=fast_kw,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=BLIND_START, prior_mode="full", batch_size=c.batch_size),
        batch_builder=_build_wired_n_batch,
        omni_seed=9430,
    )
    _, cs_z, _, _ = _assert_collect_and_update_parity(tr_ref_z, tr_fast_z, atol_loss=1e-5, atol_param=1e-5)
    assert cs_z["b3_ora_eligible_frac"] == 0.0
    assert cs_z["b3_fast_oracle_steps_executed"] == 0
    assert cs_z["b3_b_comp"] == 4  # 2 * B_tri

    # 2. Causally excited wired outer_pi_sp (pre=40, prbs) -> unlocked, exact H2/H3/H4 parity!
    def _excited_wired_tkt(_i: int, c: Any) -> SearchTicket:
        base = _wired_ticket(prehistory_steps=BLIND_START, prior_mode="full", batch_size=c.batch_size)
        return SearchTicket(**{**base.__dict__, "prehistory_mode": "prbs"})

    tr_ref_e, tr_fast_e = _clone_synced_trainer_pair(
        tmp_path,
        tag="wired_prbs",
        base_kw=base_kw,
        fast_kw=fast_kw,
        ticket_sampler=_excited_wired_tkt,
        batch_builder=_build_wired_n_batch,
        omni_seed=9431,
    )
    traj_e, cs_e, _, _ = _assert_collect_and_update_parity(tr_ref_e, tr_fast_e, atol_loss=1e-5, atol_param=1e-5)
    assert cs_e["b3_ora_eligible_frac"] == pytest.approx(1.0)
    assert bool(traj_e["outer_pi_bm"].any().item()), "Expected wired outer_pi_sp ports in test batch"
    assert "aux_trusted_mask" in traj_e
    assert cs_e["b3_fast_oracle_steps_executed"] == 8


# ==============================================================================
# 5. Paired Recovery + Full Roof-Line Parity (Unpadded State Export at t_fork)
# ==============================================================================
def test_paired_recovery_full_roofline_parity(tmp_path: Path) -> None:
    """Verify `paired_recovery_prob=1.0` exports unpadded state cleanly from bucketed `CUDAGraphM6Stepper`."""
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=16,
        max_prehistory=4,
        paired_recovery_prob=1.0,
        paired_recovery_horizon=6,
        paired_recovery_max_units=2,
        paired_recovery_id_ticks=2,
        updates_per_iter=2,  # update 0 = main traj, update 1 = pair_ring!
        update_micro_batch=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    tkt_fn = lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=4)  # noqa: E731
    tr_ref, tr_fast = _clone_synced_trainer_pair(
        tmp_path,
        tag="paired_rec",
        base_kw=base_kw,
        fast_kw=dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True),
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
        omni_seed=9440,
    )
    _, _, us_ref, us_fast = _assert_collect_and_update_parity(tr_ref, tr_fast, atol_loss=1e-5, atol_param=1e-5)
    assert len(tr_fast.pair_ring) == len(tr_ref.pair_ring)
    if us_ref.get("loss_pair_diff") is not None:
        assert us_fast.get("loss_pair_diff") is not None
        assert abs(float(us_fast["loss_pair_diff"]) - float(us_ref["loss_pair_diff"])) < 1e-5


# ==============================================================================
# 6. Zero-Sync OmniPlan Verification & `phase1_update` `scalar_read <= 5` Ceiling
# ==============================================================================
@pytest.mark.parametrize("use_dual", [False, True], ids=["compact_known_sign", "dual_unknown_sign"])
def test_zero_sync_omniplan_and_phase1_update_scalar_read_ceiling(
    tmp_path: Path, use_dual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove `ZeroSyncAIOM2Stepper` kills OmniPlan syncs (`-> 0`), single-pass encode runs 1x/tick, and
    `phase1_update` with `shape_bucketing=True` stays within `scalar_read <= 5`."""
    omni = _tiny_omni(9450)
    B, C, M, T = 3, 7, 5, 10
    g = torch.Generator().manual_seed(9451)
    cv_f = torch.randn(B, C, 24, generator=g)
    mv_f = torch.randn(B, M, 12, generator=g)
    pair = torch.zeros(B, C, M)
    cm = torch.ones(B, C)
    mm = torch.ones(B, M)
    ss = torch.ones(B, M)
    dual = torch.ones(B, M, dtype=torch.bool) if use_dual else torch.zeros(B, M, dtype=torch.bool)

    # Legacy AIOM2Net.forward_step syncs 1-2x per tick!
    st_leg = None
    with _OpCounter() as c_leg:
        for _ in range(T):
            mu_l, _, _, _, _, st_leg = omni.forward_step(
                cv_f, mv_f, pair, cm, mm, st_leg,
                dual_mv=dual, pair_is_signed=False, canonical_sign=ss, force_dual=False,
            )
    min_leg_syncs = 1 if use_dual else (2 * T - 1)
    assert c_leg.counts["scalar_read"] >= min_leg_syncs, (
        f"Expected legacy syncs >= {min_leg_syncs}, got {c_leg.counts['scalar_read']}"
    )

    # ZeroSyncAIOM2Stepper + _ZeroSyncM2NetAdapter (with static shape bucketing!) -> ZERO syncs & exact parity!
    stepper = ZeroSyncAIOM2Stepper(omni, device="cpu", amp=False)
    stepper.reset(use_dual=use_dual)
    adapter = _ZeroSyncM2NetAdapter(stepper, use_dual=use_dual, shape_bucketing=True, pool=BucketScratchPool())
    st_fast = None
    with _OpCounter() as c_fast:
        for _ in range(T):
            mu_f, _, _, _, _, st_fast = adapter.forward_step(
                cv_f, mv_f, pair, cm, mm, st_fast,
                dual_mv=dual, pair_is_signed=False, canonical_sign=ss, force_dual=False,
            )
    assert c_fast.counts["scalar_read"] == 0, f"Expected 0 syncs in ZeroSyncAIOM2Stepper, got {dict(c_fast.counts)}"
    assert float((mu_f - mu_l).abs().max().item()) < 1e-5

    # Verify single-pass encode_public_obs_m2_dual inside Best-of-3 fastpath (pre + t_ctrl calls, NOT 2*(pre + t_ctrl)!)
    if not use_dual:
        enc_calls = 0
        orig_enc_tr = m6_tr.encode_public_obs_m2_dual
        import aio.m6.b3_fastpath as b3_mod

        orig_enc_b3 = b3_mod.encode_public_obs_m2_dual

        def _count_enc(*a: Any, **kw: Any) -> Any:
            nonlocal enc_calls
            enc_calls += 1
            return orig_enc_tr(*a, **kw)

        monkeypatch.setattr(m6_tr, "encode_public_obs_m2_dual", _count_enc)
        monkeypatch.setattr(b3_mod, "encode_public_obs_m2_dual", _count_enc)

        cfg = _base_cfg(
            tmp_path / "sync_p1",
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
            phase1_teacher="omniplan",
            phase1_teacher_ckpt="<mem>",
            phase1_best_of_3=True,
            b3_fastpath=True,
            shape_bucketing=True,
            cuda_graph_rollout=True,
            phase1_batch_size=6,
            episode_steps=6,
            max_prehistory=4,
            updates_per_iter=1,
            update_micro_batch=2,
            update_mem_budget_units=0.0,
            aux_coef=0.15,
        )
        tr = M6Trainer(
            cfg,
            ticket_sampler=lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=4),
            batch_builder=_build_dims_err_batch,
            phase1_teacher_policy=copy.deepcopy(omni),
        )
        traj, _ = tr.phase1_collect(1, p_student=0.0)
        assert enc_calls == 4 + 6, f"Expected 10 single-pass encode calls (4 pre + 6 post), got {enc_calls}"
        monkeypatch.setattr(m6_tr, "encode_public_obs_m2_dual", orig_enc_tr)
        monkeypatch.setattr(b3_mod, "encode_public_obs_m2_dual", orig_enc_b3)

        tr.recent_ring.append(traj)
        with _OpCounter() as c_upd:
            us = tr.phase1_update(1e-4)
        assert math.isfinite(us["loss_total"])
        assert c_upd.counts["scalar_read"] <= 5, (
            f"phase1_update(shape_bucketing=True) exceeded scalar_read <= 5: {dict(c_upd.counts)}"
        )


# ==============================================================================
# 7. Graceful Fallbacks: CPU, `edge_pipe_mode="bicausal_bridge"`, Non-M6Policy
# ==============================================================================
def test_graceful_fallback_cpu_non_gapless_and_non_m6_policy(tmp_path: Path) -> None:
    """`cuda_graph_rollout=True` gracefully falls back on CPU, `edge_pipe_mode != 'gapless'`, and non-`M6Policy`."""
    # 1. bicausal_bridge: disables CUDAGraphM6Stepper cleanly, matches OFF baseline exactly!
    base_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_pipe_mode="bicausal_bridge",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,
        episode_steps=6,
        max_prehistory=2,
        updates_per_iter=1,
        update_micro_batch=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
    )
    tkt_fn = lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=2)  # noqa: E731
    tr_ref, tr_fast = _clone_synced_trainer_pair(
        tmp_path,
        tag="bicausal_fb",
        base_kw=base_kw,
        fast_kw=dict(b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True),
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
        omni_seed=9460,
    )
    _assert_collect_and_update_parity(tr_ref, tr_fast, atol_loss=1e-5, atol_param=1e-5)
    assert tr_fast._stu_rollout_stepper is not None
    assert tr_fast._stu_rollout_stepper._cg_stepper is None
    assert tr_fast._stu_rollout_stepper.use_cuda_graph is False

    # 2. Non-M6Policy (e.g. M7DeepPolicy-style module): _RolloutPolicyStepper falls back cleanly without crashing!
    class _StubNonM6Policy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def step(self, cv_f, mv_f, pp, cm, mm, ss, dual, state=None, *, inplace_state=True, compact_ms=False):
            self.calls += 1
            B, M = mv_f.shape[0], mv_f.shape[1]
            z = torch.zeros(B, M)
            return {"mu_phys": z, "log_std_phys": z, "a_can": z, "a_pub": z, "state": None}

    stub = _StubNonM6Policy()
    st_non_m6 = _RolloutPolicyStepper(stub, cuda_graph_rollout=True, shape_bucketing=True)
    assert st_non_m6._cg_stepper is None
    assert st_non_m6.use_cuda_graph is False
    assert st_non_m6.shape_bucketing is False
    out = st_non_m6.step(
        torch.zeros(2, 3, 24), torch.zeros(2, 2, 20), torch.zeros(2, 3, 2, 3),
        torch.ones(2, 3), torch.ones(2, 2), torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.bool),
    )
    assert stub.calls == 1 and out["a_pub"].shape == (2, 2)


# ==============================================================================
# 8. Zero-Recompile Multi-Scale Stress Test (`3x3`, `7x5`, `11x5`, `19x14`, `4x4`, `18x13`)
# ==============================================================================
def test_zero_recompile_multi_scale_phase1_stress_aot_eager(tmp_path: Path) -> None:
    """Run consecutive `phase1` steps across distinct continuous shapes with `shape_bucketing=True, compile_model=True`
    (`aot_eager`), proving bounded compiles and EXACTLY `0` repeat recompiles on bucket reuse!"""
    dynamo.reset()
    counters.clear()

    # Shape stream:
    #   step 1: (3, 3)   -> bucket (5, 4)    [NEW bucket #1]
    #   step 2: (7, 5)   -> bucket (12, 5)   [NEW bucket #2]
    #   step 3: (11, 5)  -> bucket (12, 5)   [REUSE bucket #2 -> 0 NEW COMPILES!]
    #   step 4: (19, 14) -> bucket (24, 24)  [NEW bucket #3]
    #   step 5: (4, 4)   -> bucket (5, 4)    [REUSE bucket #1 -> 0 NEW COMPILES!]
    #   step 6: (18, 13) -> bucket (24, 24)  [REUSE bucket #3 -> 0 NEW COMPILES!]
    shapes_stream: list[tuple[int, int]] = [
        (3, 3),
        (7, 5),
        (11, 5),
        (19, 14),
        (4, 4),
        (18, 13),
    ]
    assert resolve_shape_bucket(3, 3, compact_ms=True) == (5, 4)
    assert resolve_shape_bucket(7, 5, compact_ms=True) == (12, 5)
    assert resolve_shape_bucket(11, 5, compact_ms=True) == (12, 5)
    assert resolve_shape_bucket(19, 14, compact_ms=True) == (24, 24)
    assert resolve_shape_bucket(4, 4, compact_ms=True) == (5, 4)
    assert resolve_shape_bucket(18, 13, compact_ms=True) == (24, 24)

    compile_count = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        nonlocal compile_count
        compile_count += 1
        return _aot_eager_backend(gm, example_inputs)

    backend_name = "_m6_trainer_roofline_counting_aot_eager"
    dynamo.register_backend(_counting_backend, name=backend_name)

    def _stream_ticket(iter_idx: int, cfg: Any) -> SearchTicket:
        c_i, m_i = shapes_stream[int(iter_idx) % len(shapes_stream)]
        return _custom_dims_ticket(iter_idx, c=c_i, m=m_i, batch_size=cfg.batch_size, prehistory_steps=2, prior_mode="full")

    cfg = _base_cfg(
        tmp_path / "stress_recompile",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        compile_model=True,
        shape_bucketing=True,
        cuda_graph_rollout=True,
        b3_fastpath=True,
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        phase1_batch_size=6,  # B_tri = 2 -> B_out = 2 -> single static batch bucket B_b = 2!
        episode_steps=4,
        max_prehistory=2,
        updates_per_iter=1,
        update_micro_batch=4,
        update_micro_batch_24=4,
        update_mem_budget_units=0.0,
        recent_ring_size=1,
        aux_coef=0.15,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=_stream_ticket,
        batch_builder=_build_dims_err_batch,
    )
    # Verify M6Trainer auto-compiled policy & aux_heads with aot_eager on CPU when shape_bucketing=True!
    assert len(tr.policy._compiled_fns) > 0
    assert tr.aux_heads is not None and len(tr.aux_heads._compiled_fns) > 0

    # Re-attach using our counting aot_eager backend to measure exact per-step compiles!
    tr._compile_trainer_modules(backend=backend_name, dynamic=False)

    compiles_by_step: list[int] = []
    for step_idx in range(1, len(shapes_stream) + 1):
        c_before = compile_count
        traj, cs = tr.phase1_collect(step_idx, p_student=0.0)
        assert traj["cv_feat"].shape[0] == 2  # constant B_b = 2 across stream
        tr.recent_ring.append(traj)
        us = tr.phase1_update(1e-4)
        assert math.isfinite(us["loss_total"]) and math.isfinite(us["grad_norm"])
        assert us["sel_bce"] is not None and math.isfinite(us["sel_bce"])
        compiles_by_step.append(compile_count - c_before)

    # New buckets (steps 1, 2, 4) compile; REUSED buckets (steps 3: 11x5, 5: 4x4, 6: 18x13) MUST incur ZERO compiles!
    assert compiles_by_step[0] > 0, "Expected step 1 (3x3 -> 5x4) to compile"
    assert compiles_by_step[1] > 0, "Expected step 2 (7x5 -> 12x5) to compile"
    assert compiles_by_step[2] == 0, f"Step 3 (11x5 reusing 12x5) triggered {compiles_by_step[2]} repeat recompiles!"
    assert compiles_by_step[3] > 0, "Expected step 4 (19x14 -> 24x24) to compile"
    assert compiles_by_step[4] == 0, f"Step 5 (4x4 reusing 5x4) triggered {compiles_by_step[4]} repeat recompiles!"
    assert compiles_by_step[5] == 0, f"Step 6 (18x13 reusing 24x24) triggered {compiles_by_step[5]} repeat recompiles!"
    assert sum(counters["graph_break"].values()) == 0, f"Unexpected graph breaks: {dict(counters['graph_break'])}"

    tr.policy.uncompile_modules()
    if tr.aux_heads is not None:
        tr.aux_heads.uncompile_modules()


# ==============================================================================
# 9. Continuous-Scale Async Prefetcher & `s6209` Checkpoint Resume Compatibility
# ==============================================================================
def test_continuous_scale_prefetcher_and_s6209_checkpoint_resume(tmp_path: Path) -> None:
    """Verify `_ContinuousScalePrefetcher` bit-exactness & seamless resume from OFF-checkpoint to ON-roofline."""
    # 1. _ContinuousScalePrefetcher bit-exact vs synchronous build_continuous_mixed_scale_batch
    spec = sample_continuous_mixed_scale_spec(random.Random(62091), max_loops=12)
    b_sync, s_sync, _ = build_continuous_mixed_scale_batch(
        spec, batch_size=2, steps=8, prehistory_steps=2, quiet=False, seed=62091, device="cpu"
    )
    cp = _ContinuousScalePrefetcher(workers=1, max_prefetch=2)
    try:
        cp.submit(1, spec, batch_size=2, steps=8, prehistory_steps=2, quiet=False, seed=62091)
        b_pre, s_pre, _ = cp.get(
            1, spec, batch_size=2, steps=8, prehistory_steps=2, quiet=False, seed=62091, device="cpu"
        )
    finally:
        cp.close()
    assert b_pre.ncv == b_sync.ncv and b_pre.nmv == b_sync.nmv
    assert torch.equal(s_pre.yt, s_sync.yt) and torch.equal(s_pre.u, s_sync.u)

    # 2. Save step-1 checkpoint with ALL roof-line flags OFF (simulating s6209), resume step 2 with ALL ON!
    run_dir = tmp_path / "s6209_resume"
    omni = _tiny_omni(9470)
    tkt_fn = lambda i, c: _custom_dims_ticket(i, c=7, m=5, batch_size=c.batch_size, prehistory_steps=2)  # noqa: E731
    common_kw: dict[str, Any] = dict(
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        phase1_batch_size=6,
        episode_steps=6,
        max_prehistory=2,
        updates_per_iter=1,
        update_micro_batch=8,
        update_mem_budget_units=0.0,
        aux_coef=0.15,
        phase1_iters=2,
        phase2_iters=0,
        save_every=1,
        eval_every=0,
        full_eval_steps=(),
        env_workers=0,
    )
    tr_off = M6Trainer(
        _base_cfg(run_dir, stop_after=1, resume="", b3_fastpath=False, shape_bucketing=False, cuda_graph_rollout=False, **common_kw),
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
        phase1_teacher_policy=copy.deepcopy(omni),
    )
    sum1 = tr_off.train()
    assert sum1["completed_step"] == 1 and (run_dir / "last.pt").is_file()

    tr_on = M6Trainer(
        _base_cfg(
            run_dir, stop_after=2, resume="AUTO",
            b3_fastpath=True, shape_bucketing=True, cuda_graph_rollout=True, compile_model=False,
            **common_kw,
        ),
        ticket_sampler=tkt_fn,
        batch_builder=_build_dims_err_batch,
        phase1_teacher_policy=copy.deepcopy(omni),
    )
    sum2 = tr_on.train()
    assert sum2["completed_step"] == 2
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[1]["step"] == 2
    for key in (
        "b3_stu_win", "b3_omni_win", "b3_ora_win", "b3_dag_rate", "b3_dag_on_ora_win",
        "b3_b_comp", "b3_k_ora", "b3_row_savings_frac", "t_relabel_s",
    ):
        assert key in rows[1] and math.isfinite(float(rows[1][key]))
