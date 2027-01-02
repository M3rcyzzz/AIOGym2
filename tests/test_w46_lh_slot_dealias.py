"""W46 Verification Suite (`#8311690583`):
  1. De-aliased super-block permutation schedule for Phase 1 long-horizon T-BPTT steps
     (`_phase1_is_long_horizon_step`), eliminating `step % 4 == 0` vs `day1_wired_rich`
     `(step - 1) % 4` Slot-3 aliasing.
  2. Exact agreement across `M6Trainer`, `SearchBatchPrefetcher`, `_ContinuousScalePrefetcher`,
     and `--resume AUTO` across seeds.
  3. `--compile` + `--grad-share-every > 0` AOTAutograd `donated_buffer` compatibility fix,
     while preserving `donated_buffer=True` roofline speed whenever `grad_share_every == 0`.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch._dynamo as dynamo
import torch._functorch.config as _ft_cfg

from aio.m6.curriculum_defs import SearchBatchPrefetcher, build_batch_for_search_ticket
from aio.m6.day1_curriculum import DAY1_WIRED_RICH_PROFILE
from aio.m6.handover_curriculum import build_continuous_mixed_scale_batch
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _ContinuousScalePrefetcher,
    _phase1_is_long_horizon_step,
)
from tests.test_w44_m7_medium_pure_policy_gradshare import (
    _build_mini_linear_batch,
    _mini_linear_ticket,
)


# ==============================================================================
# 1. Mathematical Invariants of `_phase1_is_long_horizon_step`
# ==============================================================================
def test_w46_long_horizon_schedule_edge_cases() -> None:
    for bad_every in (-4, -1, 0):
        for s in (-1, 0, 1, 2, 4, 16):
            assert _phase1_is_long_horizon_step(s, bad_every, seed=42) is False
    for ev in (1, 2, 3, 4, 5):
        for bad_step in (-5, -1, 0):
            assert _phase1_is_long_horizon_step(bad_step, ev, seed=42) is False
    for s in range(1, 33):
        assert _phase1_is_long_horizon_step(s, 1, seed=42) is True


@pytest.mark.parametrize("every", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", [0, 42, 1337, 20260417])
def test_w46_subblock_frequency_and_superblock_slot_balance(every: int, seed: int) -> None:
    """Verify exact 1/every per sub-block AND exact 1-per-slot per `every^2` super-block across 1..1024."""
    n_steps = 1024
    flags = [_phase1_is_long_horizon_step(s, every, seed) for s in range(1, n_steps + 1)]

    # 1. Every full `every`-step sub-block has EXACTLY ONE long-horizon step.
    n_sub = n_steps // every
    for b in range(n_sub):
        sub_slice = flags[b * every : (b + 1) * every]
        assert sum(sub_slice) == 1, f"every={every} seed={seed} sub_block={b}: got {sum(sub_slice)} != 1"

    # 2. Every full `every^2`-step super-block hits EACH slot `(step - 1) % every` EXACTLY ONCE.
    sb_len = every * every
    n_super = n_steps // sb_len
    for sb in range(n_super):
        s_start = sb * sb_len + 1
        s_end = (sb + 1) * sb_len
        hit_slots = [(s - 1) % every for s in range(s_start, s_end + 1) if flags[s - 1]]
        assert len(hit_slots) == every
        assert sorted(hit_slots) == list(range(every)), (
            f"every={every} seed={seed} super_block={sb}: unbalanced slots {hit_slots}"
        )

    # 3. Exact 1..1000 & 1..1024 invariants for production `every = 4`.
    if every == 4:
        hits_1000 = [s for s in range(1, 1001) if flags[s - 1]]
        assert len(hits_1000) == 250
        c_1000 = Counter((s - 1) % 4 for s in hits_1000)
        assert set(c_1000.keys()) == {0, 1, 2, 3}
        assert all(v in (62, 63) for v in c_1000.values()), f"Unbalanced 1..1000 slots: {dict(c_1000)}"

        hits_1024 = [s for s in range(1, 1025) if flags[s - 1]]
        assert len(hits_1024) == 256
        c_1024 = Counter((s - 1) % 4 for s in hits_1024)
        assert dict(c_1024) == {0: 64, 1: 64, 2: 64, 3: 64}


def test_w46_schedule_determinism_and_seed_diversity() -> None:
    seq_a = [_phase1_is_long_horizon_step(s, 4, 777) for s in range(1, 129)]
    seq_b = [_phase1_is_long_horizon_step(s, 4, 777) for s in range(1, 129)]
    assert seq_a == seq_b

    # Distinct seeds produce distinct permutations (not stuck on fixed offset).
    distinct_patterns = {
        tuple(_phase1_is_long_horizon_step(s, 4, sd) for s in range(1, 65))
        for sd in (1, 2, 3, 4, 5, 42, 999)
    }
    assert len(distinct_patterns) >= 5


# ==============================================================================
# 2. Agreement Across M6Trainer, day1_wired_rich, Prefetchers & --resume AUTO
# ==============================================================================
@pytest.mark.parametrize("seed", [101, 4602])
def test_w46_trainer_day1_slots_and_prefetcher_agreement(tmp_path: Path, seed: int) -> None:
    """Verify `M6Trainer`, `day1_wired_rich` ticket sampling, `_plan_continuous_scale_episode`,
    `SearchBatchPrefetcher`, and `_ContinuousScalePrefetcher` all agree 100% on long-horizon steps."""
    cfg_base = M6TrainConfig(
        arch="m6", size="small", temp_window=16, max_lag=12,
        out_dir=str(tmp_path / f"agree_{seed}"), seed=seed, device="cpu", bf16=False,
        stage="phase1", phase1_iters=64, phase1_teacher="oracle", phase1_best_of_3=True,
        b3_profile=DAY1_WIRED_RICH_PROFILE,
        handover_curriculum=True, handover_continuous_scale_prob=0.5, handover_max_loops=12,
        phase1_batch_size=18, max_batch_24=12, max_batch_48=6, max_batch_mech=12,
        episode_steps=16, max_prehistory=4,
        phase1_long_horizon_every=4, phase1_long_horizon_segments=2, phase1_long_horizon_batch_scale=0.5,
        aux_coef=0.0, sel_bce_coef=0.0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
    )
    tr_lh = M6Trainer(cfg_base)

    cfg_1x = copy.deepcopy(cfg_base)
    cfg_1x.out_dir = str(tmp_path / f"agree_1x_{seed}")
    cfg_1x.phase1_long_horizon_every = 0
    tr_1x = M6Trainer(cfg_1x)

    # Check exact 4-slot coverage over 64 steps (4 super-blocks) and exact batch scaling agreement
    lh_slot_counts: Counter[int] = Counter()
    first_short_step: int | None = None
    first_lh_step: int | None = None
    cont_short_step: int | None = None
    cont_lh_step: int | None = None

    for step in range(1, 65):
        expected_lh = _phase1_is_long_horizon_step(step, 4, seed)
        assert tr_lh._phase1_is_long_horizon_step(step) is expected_lh
        assert tr_lh._phase1_long_horizon_segments_for_step(step) == (2 if expected_lh else 1)
        assert tr_lh._phase1_episode_steps_for_step(step) == (32 if expected_lh else 16)

        tkt_lh = tr_lh._sample_phase1_ticket(step - 1)
        tkt_1x = tr_1x._sample_phase1_ticket(step - 1)
        exp_bsz = (
            max(2, int(round(float(tkt_1x.batch_size) * 0.5)))
            if expected_lh
            else int(tkt_1x.batch_size)
        )
        assert int(tkt_lh.batch_size) == exp_bsz
        assert tkt_lh.domain == tkt_1x.domain and tkt_lh.family == tkt_1x.family

        if expected_lh:
            lh_slot_counts[(step - 1) % 4] += 1
            if first_lh_step is None and tkt_lh.domain == "hflash_linear":
                first_lh_step = step
        else:
            if first_short_step is None and tkt_lh.domain == "hflash_linear":
                first_short_step = step

        plan_lh = tr_lh._plan_continuous_scale_episode(step, tkt_lh, branch_div=3)
        plan_1x = tr_1x._plan_continuous_scale_episode(step, tkt_1x, branch_div=3)
        assert (plan_lh is None) == (plan_1x is None)
        if plan_lh is not None and plan_1x is not None:
            spec_lh, b_lh, pre_lh, q_lh, sd_lh, _ = plan_lh
            spec_1x, b_1x, pre_1x, q_1x, sd_1x, _ = plan_1x
            assert spec_lh == spec_1x and pre_lh == pre_1x and q_lh == q_1x and sd_lh == sd_1x
            assert b_lh == (max(2, int(round(float(b_1x) * 0.5))) if expected_lh else b_1x)
            if expected_lh and cont_lh_step is None:
                cont_lh_step = step
            elif (not expected_lh) and cont_short_step is None:
                cont_short_step = step

    assert dict(lh_slot_counts) == {0: 4, 1: 4, 2: 4, 3: 4}
    assert first_short_step is not None and first_lh_step is not None
    assert cont_short_step is not None and cont_lh_step is not None

    # Verify real SearchBatchPrefetcher lookahead submit == synchronous build on both short & LH steps
    pf = SearchBatchPrefetcher(workers=1, max_prefetch=2, steps=int(cfg_base.episode_steps))
    try:
        for s_check in (first_short_step, first_lh_step):
            tkt_s = tr_lh._sample_phase1_ticket(s_check - 1)
            t_ctrl_s = tr_lh._phase1_episode_steps_for_step(s_check)
            pf.submit(tkt_s, steps=t_ctrl_s)
            b_pre, st_pre, _ = pf.get(tkt_s, device="cpu", steps=t_ctrl_s)
            b_ref, st_ref, _ = build_batch_for_search_ticket(tkt_s, steps=t_ctrl_s, device="cpu")
            assert b_pre.n == b_ref.n == int(tkt_s.batch_size)
            assert b_pre.ncv == b_ref.ncv and b_pre.nmv == b_ref.nmv
            assert torch.equal(st_pre.yt, st_ref.yt) and torch.equal(st_pre.u, st_ref.u)
    finally:
        pf.close()

    # Verify real _ContinuousScalePrefetcher lookahead submit == synchronous build on both short & LH steps
    cpf = _ContinuousScalePrefetcher(workers=1, max_prefetch=2)
    try:
        for s_check in (cont_short_step, cont_lh_step):
            tkt_s = tr_lh._sample_phase1_ticket(s_check - 1)
            t_ctrl_s = tr_lh._phase1_episode_steps_for_step(s_check)
            plan = tr_lh._plan_continuous_scale_episode(s_check, tkt_s, branch_div=3)
            assert plan is not None
            spec_s, b_s, pre_s, q_s, sd_s, _ = plan
            cpf.submit(s_check, spec_s, batch_size=b_s, steps=t_ctrl_s, prehistory_steps=pre_s, quiet=q_s, seed=sd_s)
            b_pre, st_pre, _ = cpf.get(
                s_check, spec_s, batch_size=b_s, steps=t_ctrl_s, prehistory_steps=pre_s, quiet=q_s, seed=sd_s, device="cpu"
            )
            b_ref, st_ref, _ = build_continuous_mixed_scale_batch(
                spec_s, batch_size=b_s, steps=t_ctrl_s, prehistory_steps=pre_s, quiet=q_s, seed=sd_s, device="cpu"
            )
            assert b_pre.n == b_ref.n == b_s
            assert b_pre.ncv == b_ref.ncv and b_pre.nmv == b_ref.nmv
            assert torch.equal(st_pre.yt, st_ref.yt) and torch.equal(st_pre.u, st_ref.u)
    finally:
        cpf.close()


@pytest.mark.parametrize("seed", [4610, 4611])
def test_w46_resume_auto_preserves_exact_long_horizon_schedule(tmp_path: Path, seed: int) -> None:
    """Stopping mid-sub-block and resuming via `--resume AUTO` yields identical long-horizon steps."""
    common_kw: dict[str, Any] = dict(
        arch="m6", size="small", temp_window=16, max_lag=12,
        seed=seed, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=4, phase1_teacher="oracle",
        phase1_best_of_3=False, phase1_batch_size=4,
        episode_steps=8, max_prehistory=2,
        phase1_long_horizon_every=4, phase1_long_horizon_segments=2, phase1_long_horizon_batch_scale=0.5,
        updates_per_iter=1, update_micro_batch=4, update_mem_budget_units=0.0,
        aux_coef=0.0, sel_bce_coef=0.0, grad_share_every=0,
        eval_every=0, full_eval_steps=(), save_every=2, env_workers=0,
        use_work_order=False, use_mother_graph=False,
    )
    sampler = lambda i, c: _mini_linear_ticket(i, batch_size=int(c.batch_size), pre=2)  # noqa: E731

    dir_full = tmp_path / f"full_{seed}"
    tr_full = M6Trainer(M6TrainConfig(out_dir=str(dir_full), resume=None, **common_kw), ticket_sampler=sampler, batch_builder=_build_mini_linear_batch)
    tr_full.train()

    dir_res = tmp_path / f"resumed_{seed}"
    tr_p1 = M6Trainer(M6TrainConfig(out_dir=str(dir_res), stop_after=2, resume=None, **common_kw), ticket_sampler=sampler, batch_builder=_build_mini_linear_batch)
    assert tr_p1.train()["completed_step"] == 2
    assert (dir_res / "last.pt").is_file()

    tr_p2 = M6Trainer(M6TrainConfig(out_dir=str(dir_res), stop_after=4, resume="AUTO", **common_kw), ticket_sampler=sampler, batch_builder=_build_mini_linear_batch)
    assert tr_p2.train()["completed_step"] == 4

    rows_full = [json.loads(ln) for ln in (dir_full / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows_res = [json.loads(ln) for ln in (dir_res / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows_full) == 4 and len(rows_res) == 4

    lh_steps_full = [r["step"] for r in rows_full if int(r.get("p1_segments", 1)) == 2]
    lh_steps_res = [r["step"] for r in rows_res if int(r.get("p1_segments", 1)) == 2]
    lh_steps_ref = [s for s in range(1, 5) if _phase1_is_long_horizon_step(s, 4, seed)]
    assert len(lh_steps_ref) == 1
    assert lh_steps_full == lh_steps_res == lh_steps_ref
    for rf, rr in zip(rows_full, rows_res):
        assert rf.get("p1_segments", 1) == rr.get("p1_segments", 1)
        assert rf.get("p1_t_ctrl") == rr.get("p1_t_ctrl")


# ==============================================================================
# 3. `--grad-share-every > 0` + `--compile` (`donated_buffer`) Compatibility
# ==============================================================================
@pytest.mark.parametrize(
    "arch,extra_cfg,grad_ckpt",
    [
        ("m7_deep", {"m7_preset": "small"}, False),
        ("m7_deep", {"m7_preset": "small"}, True),
        ("m6", {"size": "small"}, False),
    ],
    ids=["m7_deep_nogc", "m7_deep_gc", "m6_nogc"],
)
def test_w46_compile_with_grad_share_avoids_donated_buffer_crash_aot_eager(
    tmp_path: Path,
    arch: str,
    extra_cfg: dict[str, Any],
    grad_ckpt: bool,
) -> None:
    """Reproduce the exact `gcp-g4` sequence (non-grad-share step compiles backward first with
    `retain_graph=False`, then grad-share cadence step reuses the same compiled backward with
    `retain_graph=True`) under `compile_model=True` (`aot_eager`), verifying zero `donated_buffer`
    RuntimeError and exact numerical parity vs eager `compile_model=False`."""
    dynamo.reset()
    prev_donated = bool(_ft_cfg.donated_buffer)
    _ft_cfg.donated_buffer = True
    try:
        common_kw: dict[str, Any] = dict(
            arch=arch,
            **extra_cfg,
            obs_version="clean_v2",
            action_space="box_v2",
            edge_gate_mode="softmax_sink",
            selective_graph=True,
            seed=4620,
            device="cpu",
            bf16=False,
            shape_bucketing=True,
            grad_ckpt=grad_ckpt,
            stage="phase1",
            phase1_teacher="oracle",
            phase1_iters=6,
            phase1_batch_size=2,
            episode_steps=6,
            max_prehistory=2,
            updates_per_iter=1,
            update_micro_batch=2,
            update_mem_budget_units=0.0,
            aux_coef=0.15,
            sel_bce_coef=0.15,
            grad_share_every=3,
            eval_every=0,
            full_eval_steps=(),
            save_every=0,
            env_workers=0,
            resume=None,
            use_work_order=False,
            use_mother_graph=False,
        )
        sampler = lambda i, c: _mini_linear_ticket(i, batch_size=int(c.batch_size), pre=2)  # noqa: E731

        tr_comp = M6Trainer(
            M6TrainConfig(out_dir=str(tmp_path / f"comp_{arch}_{int(grad_ckpt)}"), compile_model=True, **common_kw),
            ticket_sampler=sampler,
            batch_builder=_build_mini_linear_batch,
        )
        try:
            # Disabled ONLY because compile_model=True AND grad_share_every > 0 in phase1
            assert _ft_cfg.donated_buffer is False
            assert len(tr_comp.policy._compiled_fns) > 0

            tr_eager = M6Trainer(
                M6TrainConfig(out_dir=str(tmp_path / f"eager_{arch}_{int(grad_ckpt)}"), compile_model=False, **common_kw),
                ticket_sampler=sampler,
                batch_builder=_build_mini_linear_batch,
            )
            tr_eager.policy.load_state_dict(copy.deepcopy(tr_comp.policy.state_dict()), strict=True)
            tr_eager.ema_policy.load_state_dict(copy.deepcopy(tr_comp.ema_policy.state_dict()), strict=True)
            assert tr_comp.aux_heads is not None and tr_eager.aux_heads is not None
            tr_eager.aux_heads.load_state_dict(copy.deepcopy(tr_comp.aux_heads.state_dict()), strict=True)

            traj, _ = tr_comp.phase1_collect(2, p_student=0.0)
            tr_comp.recent_ring.append(traj)
            tr_eager.recent_ring.append(traj)

            # Step 2 (`do_grad_share=False`): compiles backward graph with `retain_graph=False`.
            us2_c = tr_comp.phase1_update(lr_now=1e-4, step=2)
            us2_e = tr_eager.phase1_update(lr_now=1e-4, step=2)
            assert us2_c["g_pi_share"] is None and us2_e["g_pi_share"] is None
            assert math.isfinite(float(us2_c["loss_total"]))

            # Step 3 (`do_grad_share=True`): reuses compiled backward with `retain_graph=True`!
            # Without W46 fix this raised RuntimeError("This backward function was compiled with non-empty donated buffers...").
            us3_c = tr_comp.phase1_update(lr_now=1e-4, step=3)
            us3_e = tr_eager.phase1_update(lr_now=1e-4, step=3)
            for k in ("g_norm_pi", "g_norm_aux", "g_norm_sel", "g_pi_share"):
                assert us3_c[k] is not None and math.isfinite(float(us3_c[k]))
                assert abs(float(us3_c[k]) - float(us3_e[k])) < 1e-4, (
                    f"{arch} (gc={grad_ckpt}) {k} mismatch: compiled={us3_c[k]} vs eager={us3_e[k]}"
                )
            assert 0.0 <= float(us3_c["g_pi_share"]) <= 1.0
            assert abs(float(us3_c["loss_total"]) - float(us3_e["loss_total"])) < 1e-4
        finally:
            tr_comp.policy.uncompile_modules()
            if tr_comp.aux_heads is not None:
                tr_comp.aux_heads.uncompile_modules()
    finally:
        _ft_cfg.donated_buffer = prev_donated


def test_w46_donated_buffer_preserved_true_when_grad_share_disabled_or_uncompiled(
    tmp_path: Path,
) -> None:
    """Verify `torch._functorch.config.donated_buffer` stays `True` (full roofline speed) when
    `grad_share_every == 0`, when `compile_model == False`, or when starting in `stage == 'phase2'`."""
    dynamo.reset()
    sampler = lambda i, c: _mini_linear_ticket(i, batch_size=int(c.batch_size), pre=2)  # noqa: E731
    prev_donated = bool(_ft_cfg.donated_buffer)
    try:
        # 1. compile_model=True + grad_share_every=0 -> preserves donated_buffer=True!
        for arch, extra in (("m7_deep", {"m7_preset": "small"}), ("m6", {"size": "small"})):
            _ft_cfg.donated_buffer = True
            cfg = M6TrainConfig(
                arch=arch, **extra,
                obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
                selective_graph=True, out_dir=str(tmp_path / f"db_keep_{arch}"), seed=4630,
                device="cpu", bf16=False, compile_model=True, shape_bucketing=True, grad_ckpt=False,
                stage="phase1", phase1_teacher="oracle", phase1_iters=2, phase1_batch_size=2,
                episode_steps=6, max_prehistory=2, updates_per_iter=1, update_micro_batch=2,
                update_mem_budget_units=0.0, aux_coef=0.1, sel_bce_coef=0.1,
                grad_share_every=0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
                use_work_order=False, use_mother_graph=False,
            )
            tr = M6Trainer(cfg, ticket_sampler=sampler, batch_builder=_build_mini_linear_batch)
            try:
                assert len(tr.policy._compiled_fns) > 0
                assert _ft_cfg.donated_buffer is True
                traj, _ = tr.phase1_collect(1, p_student=0.0)
                tr.recent_ring.append(traj)
                us = tr.phase1_update(lr_now=1e-4, step=1)
                assert us["g_pi_share"] is None and math.isfinite(float(us["loss_total"]))
            finally:
                tr.policy.uncompile_modules()
                if tr.aux_heads is not None:
                    tr.aux_heads.uncompile_modules()

        # 2. compile_model=False + grad_share_every=10 -> preserves donated_buffer=True!
        _ft_cfg.donated_buffer = True
        tr_nc = M6Trainer(
            M6TrainConfig(
                arch="m6", size="small", out_dir=str(tmp_path / "db_nocomp"), seed=4631,
                device="cpu", bf16=False, compile_model=False, shape_bucketing=True,
                stage="phase1", phase1_teacher="oracle", phase1_iters=2, phase1_batch_size=2,
                episode_steps=6, max_prehistory=2, grad_share_every=10,
                aux_coef=0.0, sel_bce_coef=0.0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
            ),
            ticket_sampler=sampler,
            batch_builder=_build_mini_linear_batch,
        )
        assert len(tr_nc.policy._compiled_fns) == 0
        assert _ft_cfg.donated_buffer is True

        # 3. stage='phase2' + compile_model=True + grad_share_every=10 -> preserves donated_buffer=True!
        _ft_cfg.donated_buffer = True
        tr_p2 = M6Trainer(
            M6TrainConfig(
                arch="m6", size="small", out_dir=str(tmp_path / "db_p2"), seed=4632,
                device="cpu", bf16=False, compile_model=True, shape_bucketing=True,
                stage="phase2", phase2_iters=1, grad_share_every=10,
                aux_coef=0.0, sel_bce_coef=0.0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0,
            )
        )
        try:
            assert tr_p2.phase == "phase2"
            assert _ft_cfg.donated_buffer is True
        finally:
            tr_p2.policy.uncompile_modules()
            if tr_p2.anchor_policy is not None:
                tr_p2.anchor_policy.uncompile_modules()
    finally:
        _ft_cfg.donated_buffer = prev_donated
