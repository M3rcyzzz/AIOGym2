"""Regression tests for decoupled sel_bce (aux_coef=0) and --phase1-b3-balanced."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.trainer import M6TrainConfig, M6Trainer
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_trainer import _fast_linear_ticket


def _small_cfg(out_dir: Path, **kw: Any) -> M6TrainConfig:
    base: dict[str, Any] = dict(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        out_dir=str(out_dir),
        seed=803,
        device="cpu",
        bf16=False,
        compile_model=False,
        stage="phase1",
        phase1_teacher="oracle",
        phase1_iters=2,
        phase1_batch_size=3,
        episode_steps=6,
        max_prehistory=2,
        updates_per_iter=2,
        update_micro_batch=6,
        aux_coef=0.0,
        sel_bce_coef=0.25,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    base.update(kw)
    return M6TrainConfig(**base)


def test_cli_phase1_b3_balanced_flag(tmp_path: Path) -> None:
    args_on = build_arg_parser().parse_args([
        "--stage", "phase1", "--size", "small", "--phase1-best-of-3", "--phase1-b3-balanced",
        "--out", str(tmp_path / "on"),
    ])
    assert build_m6_train_config_from_args(args_on).phase1_b3_balanced is True
    args_off = build_arg_parser().parse_args([
        "--stage", "phase1", "--size", "small", "--phase1-best-of-3",
        "--out", str(tmp_path / "off"),
    ])
    assert build_m6_train_config_from_args(args_off).phase1_b3_balanced is False


def test_decoupled_sel_bce_active_when_aux_coef_zero(tmp_path: Path) -> None:
    """With aux_coef=0.0 and sel_bce_coef=0.25 on selective_graph=True, sel_bce stays active
    (collects keff + computes non-zero finite sel_bce loss) while loss_aux stays exactly 0.0."""
    tr = M6Trainer(
        _small_cfg(
            tmp_path / "sel_only",
            phase1_best_of_3=True,
            b3_fastpath=True,
            aux_coef=0.0,
            sel_bce_coef=0.25,
            phase1_b3_balanced=True,
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=2, batch_size=3),
    )
    traj, _ = tr.phase1_collect(1, p_student=0.0)
    assert "aux_targets" in traj and "keff" in traj["aux_targets"]
    tr.recent_ring.append(traj)
    us = tr.phase1_update(lr_now=1e-4)
    assert us["sel_bce"] is not None and math.isfinite(float(us["sel_bce"])) and float(us["sel_bce"]) > 0.0
    assert float(us["loss_aux"]) == pytest.approx(0.0, abs=1e-12)


def test_phase1_b3_balanced_normalizes_uniform_unit_w_scale_and_samples_uniformly(tmp_path: Path) -> None:
    """phase1_b3_balanced=True eliminates cross-batch scalar unit_w shrinkage while preserving
    within-batch relative weights, and samples recent_ring uniformly instead of by regret_score."""
    tr_base = M6Trainer(
        _small_cfg(
            tmp_path / "bal_base",
            phase1_best_of_3=True,
            b3_fastpath=True,
            aux_coef=0.0,
            sel_bce_coef=0.0,
            phase1_b3_balanced=True,
            updates_per_iter=1,
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=2, batch_size=3),
    )
    traj0, _ = tr_base.phase1_collect(1, p_student=0.0)
    b_rows = int(traj0["cv_feat"].shape[0])

    def _run_scale(scale: float, *, balanced: bool) -> float:
        tr = M6Trainer(
            _small_cfg(
                tmp_path / f"s_{scale}_{balanced}",
                phase1_best_of_3=True,
                b3_fastpath=True,
                aux_coef=0.0,
                sel_bce_coef=0.0,
                phase1_b3_balanced=balanced,
                updates_per_iter=1,
            ),
            ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=2, batch_size=3),
        )
        tr.policy.load_state_dict(tr_base.policy.state_dict(), strict=True)
        tr.recent_ring.append({
            **traj0,
            "unit_w": torch.full((b_rows,), float(scale), dtype=torch.float32),
            "regret_score": float(scale),
        })
        us = tr.phase1_update(lr_now=1e-4)
        return float(us["loss_pi"])

    # Balanced mode is invariant to uniform batch unit_w scaling (eliminates 6x cross-batch shrinkage!)
    l_lo_bal = _run_scale(0.30, balanced=True)
    l_hi_bal = _run_scale(1.80, balanced=True)
    assert l_lo_bal > 0.0
    assert l_hi_bal == pytest.approx(l_lo_bal, rel=1e-5, abs=1e-6)

    # Legacy mode preserves exact original 6x scaling parity when flag is False
    l_lo_leg = _run_scale(0.30, balanced=False)
    l_hi_leg = _run_scale(1.80, balanced=False)
    assert l_hi_leg == pytest.approx(6.0 * l_lo_leg, rel=1e-4, abs=1e-6)

    # Uniform ring sampling check: low-regret & high-regret trajectories sampled ~equally
    tr_ring = M6Trainer(
        _small_cfg(
            tmp_path / "ring_chk",
            phase1_best_of_3=True,
            b3_fastpath=True,
            aux_coef=0.0,
            sel_bce_coef=0.0,
            phase1_b3_balanced=True,
            updates_per_iter=80,
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=2, batch_size=3),
    )
    t_lo = {**traj0, "action_mask": torch.zeros_like(traj0["action_mask"]), "aux_targets": {}, "regret_score": 0.20, "_tag": "lo"}
    t_hi = {**traj0, "action_mask": torch.zeros_like(traj0["action_mask"]), "aux_targets": {}, "regret_score": 2.00, "_tag": "hi"}
    tr_ring.recent_ring.extend([t_lo, t_hi])
    picked = {"lo": 0, "hi": 0}
    orig_choice = tr_ring._rng.choice

    def _spy_choice(seq):
        out = orig_choice(seq)
        picked[out["_tag"]] += 1
        return out

    def _stub_fwd(*args, **kwargs):
        b, t, _, m = args[2].shape[:4]
        z = torch.zeros((b, t, m), dtype=torch.float32)
        return {"a_can": z, "mu_phys": z}

    tr_ring._rng.choice = _spy_choice  # type: ignore[method-assign]
    tr_ring._forward_seq_fn = _stub_fwd  # type: ignore[method-assign]
    tr_ring.phase1_update(lr_now=1e-4)
    assert picked["lo"] >= 10 and picked["hi"] >= 10
