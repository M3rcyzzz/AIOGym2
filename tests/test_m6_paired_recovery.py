"""Comprehensive CPU tests for TaSIL-Inspired Paired Recovery Rollouts (AIO M.6.2 Phase 1).

Verifies all 7 constitutional & mathematical invariants + edge cases strictly on CPU:
  1. Pre-fork bit-exactness (`obs_A[k_fork] == obs_B[k_fork]` and `a_stu_A[k_fork] == a_stu_B[k_fork]`,
     `max_abs == 0.0`) across ALL 4 perturbation modes including bumpless `persistent_sluggish_inner_pi`
     (with and without `NORMAL -> DELAYED` readback switch) and `transient_cmd_delay` (`pending_to` safe).
  2. Bit-exact CRN disturbances (`state_A.d == state_B.d`, `state_A.od == state_B.od`) for all
     `k in [k_fork, k_fork + H_rec)`.
  3. Zero future / unobservable oracle leakage: `act_mask_B[:, 0] == False`,
     `pair_diff_mask[:, :L_pert] == False` in Regime 1, `pair_diff_mask[:, :L_id] == False` in Regime 2,
     and zero-perturbation control (`mode_override="none"`) yields `pair_diff_mask.any() == False`.
  4. Zero main-rollout aliasing: main `traj` is 100% bit-identical (`torch.equal`) for
     `paired_recovery_prob=0.0` vs `1.0`, and `batch_A` is never mutated.
  5. Both nonzero-diff recovery AND zero-diff hold preservation (`pair_diff_mask` keeps BOTH
     `|da_ora| > 0.02` recovery actions AND `|da_ora| <= 0.02` hold-same ports/ticks!).
  6. Permutation (`row_perm` / `mv_perm`, 1D & 2D) + `gauge_invariance_aug=True` + exact
     `forward_seq` vs rollout `step` parity (`< 1e-4` FP32) for both `clean_v2 + box_v2` and `m2_legacy + slew_v1`.
  7. End-to-end `M6Trainer.phase1_collect` + `phase1_update` with even `mb >= 2` (and forced `use_gc`),
     finite non-zero gradients from `l_pair_diff`, diagnostic metrics logged, `pair_ring` routing &
     `enter_phase2()` cleanup, CLI flags, and zero overhead when `paired_recovery_prob == 0.0`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

import pytest
import torch

from aio.m4.m5_trainer import _build_training_prior
from aio.m6.curriculum_defs import SearchTicket
from aio.m6.gauge_aug import sample_gauge_aug
from aio.m6.model import M6Config, M6Policy
from aio.m6.paired_recovery import (
    PairedForkSnapshot,
    build_branch_b_perturbation,
    choose_paired_fork_plan,
    collect_paired_recovery_traj,
    select_obs_tracker,
)
from aio.m6.trainer import M6TrainConfig, M6Trainer, _mask_obs_by_prior
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.plants import prior as PR
from hflash.wiring import (
    READBACK_MODE_DELAYED,
    READBACK_MODE_NORMAL,
    ROLE_OUTER_PI_SP,
    ReadbackSpec,
    init_wiring_state,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_omni_wcl_outer_pi import _build_mixed_wired_4u, _tiny_omni, _wired_ticket
from tests.test_wired_linear import _make_smooth_linear_wired_batch


def _make_small_policy(
    seed: int = 6291,
    *,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    edge_gate_mode: str = "softmax_sink",
    selective_graph: bool = True,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        temp_window=16,
        selective_graph=selective_graph,
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=edge_gate_mode,
    )
    pol = M6Policy(cfg).eval()
    with torch.no_grad():
        pol.mu_head[3].weight.mul_(8.0)
    return pol


def _make_unwired_batch(
    *,
    n: int = 4,
    ncv: int = 6,
    nmv: int = 3,
    nd: int = 2,
    nq: int = 1,
    seed: int = 9401,
    permute_slots: bool = False,
    per_unit_perm: bool = False,
) -> tuple[Any, Any]:
    b = PR.build(
        n, seed=seed, dims=(ncv, nmv, nd, nq), family="standard_v2",
        dtype=torch.float32, permute_slots=False,
    )
    if permute_slots:
        if per_unit_perm:
            rp = torch.stack([torch.roll(torch.arange(ncv, dtype=torch.long), shifts=i + 1) for i in range(n)], dim=0)
            mp = torch.stack([torch.roll(torch.arange(nmv, dtype=torch.long), shifts=i + 1) for i in range(n)], dim=0)
        else:
            rp = torch.roll(torch.arange(ncv, dtype=torch.long), shifts=2)
            mp = torch.roll(torch.arange(nmv, dtype=torch.long), shifts=1)
        b.row_perm = rp
        b.mv_perm = mp
        # Recompute cached inverse perm on ProcessBatch
        if mp.ndim == 1:
            inv = torch.empty_like(mp)
            inv[mp] = torch.arange(nmv, dtype=torch.long)
        else:
            inv = torch.empty_like(mp)
            inv.scatter_(1, mp, torch.arange(nmv, dtype=torch.long)[None, :].expand_as(mp))
        b._mv_perm_inv = inv
    st = hflash_reset(b, calm=False)
    # Give healthy non-zero initial tracking errors so both student & oracle move actively
    st.yt[:, 0] = st.yt[:, 0] - 2.0
    st.y[:, 0] = st.yt[:, 0]
    st.yt[:, 1] = st.yt[:, 1] + 1.8
    st.y[:, 1] = st.yt[:, 1]
    return b, st


def _make_wired_batch_with_readback(
    *,
    seed: int = 9411,
    permute_slots: bool = False,
    explicit_ack_timeout: bool = False,
    delay_outer: tuple[int, int] = (0, 0),
    delay_direct: int = 0,
) -> tuple[Any, Any]:
    wb, st = _make_smooth_linear_wired_batch(
        seed=seed, dtype=torch.float32, permute_slots=permute_slots, delay_outer=delay_outer, delay_direct=delay_direct
    )
    w = wb.wiring_spec.clone()
    w.readback_spec = ReadbackSpec.normal(wb.n, wb.nmv, device=wb.device, ring_depth=8)
    if explicit_ack_timeout:
        w.ack_timeout_ticks = w.delay_ticks.clone() + 2
    wb = wb.with_wiring(w)
    st = st.replace(wiring_state=init_wiring_state(wb, st))
    st = st.clone()
    st.yt[:, 0] = st.yt[:, 0] - 2.5
    st.y[:, 0] = st.yt[:, 0]
    st.yt[:, 1] = st.yt[:, 1] + 2.2
    st.y[:, 1] = st.yt[:, 1]
    st.yt[:, 2] = st.yt[:, 2] - 2.0
    st.y[:, 2] = st.yt[:, 2]
    return wb, st


def _run_prefix_and_snapshot(
    pol: M6Policy,
    batch: Any,
    state: Any,
    *,
    k_fork: int = 6,
    prior_mode: str = "full",
    gauge: Any = None,
    seed: int = 123,
) -> tuple[PairedForkSnapshot, dict[str, torch.Tensor], torch.Tensor]:
    """Run `k_fork` closed-loop ticks with `pol` and return `(snap, main_traj_cpu, prior_b)`."""
    dev = torch.device("cpu")
    B, M = int(batch.n), int(batch.nmv)
    unpaired = prior_mode == "none"
    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
    prior_b = _build_training_prior(obs0, prior_mode=prior_mode, seed=seed, device=dev)
    obs_tr = None
    pol_st = None
    prev_yt = state.yt.clone()
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in seq_keys}
    from aio.m6.model import (
        BOX_V2_MAX_DELTA,
        box_v2_to_slew_action,
        clip_delta_box_to_bounds,
        extract_m6_step_features,
        slew_action_to_box_v2,
    )
    from aio.m4.m5_controller import compute_public_write_auth_and_clip
    from aio.m6.gauge_aug import apply_gauge_to_obs, gauge_action_to_sim, sim_action_to_gauge

    is_box = pol.cfg.action_space == "box_v2"
    need_box_tr = is_box or (pol.cfg.obs_version == "clean_v2")
    for k in range(k_fork):
        obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
        obs_m = _mask_obs_by_prior(obs_k, prior_b, prior_mode)
        obs_stu = apply_gauge_to_obs(obs_m, gauge)
        feats = extract_m6_step_features(
            obs_stu, obs_tr, units="normalized", use_nominal_slew=pol.cfg.use_nominal_slew,
            obs_version=pol.cfg.obs_version, action_space=pol.cfg.action_space, device=dev,
        )
        obs_tr = feats[7]
        for kn, ft in zip(seq_keys, feats[:7]):
            seq_buf[kn].append(ft)
        with torch.no_grad():
            out_s = pol.step(*feats[:7], pol_st, inplace_state=True)
        pol_st = out_s["state"]
        alive = (~(state.fail | state.tripped)).to(torch.bool)
        if is_box:
            db = out_s["delta_box_pub"].float().clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            a_sim = box_v2_to_slew_action(db, obs_k, use_nominal_slew=pol.cfg.use_nominal_slew, device=dev)
            auth_s, a_stu = compute_public_write_auth_and_clip(obs_k, a_sim, device=dev, unbatched=False, use_fp64=True)
            exec_k = a_stu * alive[:, None].float()
            du_req = clip_delta_box_to_bounds(db, obs_k, auth_s & alive[:, None], device=dev, dtype=torch.float32)
            obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_k, gauge), prev_du_req_box=du_req)
        else:
            a_raw = out_s["a_pub"].float().clamp(-1.0, 1.0)
            obs_c = obs_stu if gauge is not None else obs_k
            _, a_g = compute_public_write_auth_and_clip(obs_c, a_raw, device=dev, unbatched=False, use_fp64=True)
            if gauge is not None:
                _, a_stu = compute_public_write_auth_and_clip(obs_k, gauge_action_to_sim(a_g, gauge), device=dev, unbatched=False, use_fp64=True)
            else:
                a_stu = a_g
            exec_k = a_stu * alive[:, None].float()
            pa_g = a_g * alive[:, None].float()
            if need_box_tr:
                du_req = slew_action_to_box_v2(pa_g, obs_c, use_nominal_slew=pol.cfg.use_nominal_slew, device=dev, dtype=torch.float32)
                obs_tr = obs_tr.with_prev_act(pa_g, prev_du_req_box=du_req)
            else:
                obs_tr = obs_tr.with_prev_act(pa_g)
        prev_yt = state.yt.clone()
        state, _ = hflash_step(batch, state, exec_k.to(batch.dtype), k, guard_mode="adaptive_fast", calm=False, unpermute=True)

    pair_idx = torch.arange(B, dtype=torch.long)
    snap = PairedForkSnapshot(
        t_fork=k_fork,
        k_fork=k_fork,
        pair_idx=pair_idx,
        sel_stu_pos=pair_idx.clone(),
        state_fork=state.clone(),
        pol_st_fork=M6Policy.select_state(pol_st, pair_idx) if pol_st is not None else None,
        obs_tr_fork=select_obs_tracker(obs_tr, pair_idx),
        prev_yt_fork=prev_yt.clone(),
    )
    main_traj_cpu = {
        k: (torch.stack(v, dim=1).cpu() if v else torch.empty((B, 0)))
        for k, v in seq_buf.items()
    }
    return snap, main_traj_cpu, prior_b


def _assert_obs_bit_exact(obs_a: dict[str, Any], obs_b: dict[str, Any]) -> None:
    assert set(obs_a.keys()) == set(obs_b.keys()), f"Obs key mismatch: {set(obs_a) ^ set(obs_b)}"
    for k in obs_a:
        va, vb = obs_a[k], obs_b[k]
        if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
            assert torch.equal(va, vb), f"obs[{k!r}] diverged at k_fork! max_abs={(va.float() - vb.float()).abs().max().item()}"
        else:
            assert va == vb, f"obs[{k!r}] mismatch: {va!r} vs {vb!r}"


# ==============================================================================
# 1. Pre-Fork Bit-Exactness + Bumpless Re-Anchoring + Non-Mutation Across All 4 Modes
# ==============================================================================
@pytest.mark.parametrize(
    "kind,mode",
    [
        ("unwired", "transient_slew_stick"),
        ("wired", "transient_slew_stick"),
        ("wired", "transient_cmd_delay"),
        ("wired_explicit_to", "transient_cmd_delay"),
        ("unwired", "persistent_slew_lag"),
        ("wired", "persistent_slew_lag"),
        ("wired", "persistent_sluggish_inner_pi"),
    ],
)
def test_prefork_bit_exact_and_crn_all_four_modes(kind: str, mode: str) -> None:
    pol = _make_small_policy(seed=6291)
    if kind == "unwired":
        batch_A, st0 = _make_unwired_batch(n=2, ncv=6, nmv=3, nd=2, nq=1, seed=9401)
    elif kind == "wired_explicit_to":
        batch_A, st0 = _make_wired_batch_with_readback(seed=9411, explicit_ack_timeout=True)
    else:
        batch_A, st0 = _make_wired_batch_with_readback(seed=9411, explicit_ack_timeout=False)

    aa_orig = batch_A.c["aa"].clone()
    w_kp_orig = batch_A.wiring_spec.kp.clone() if batch_A.wiring_spec is not None else None
    w_dly_orig = batch_A.wiring_spec.delay_ticks.clone() if batch_A.wiring_spec is not None else None
    faults_orig = batch_A.faults.clone() if batch_A.faults is not None else None

    k_fork, H_rec = 6, 18
    snap, main_traj_cpu, prior_b = _run_prefix_and_snapshot(pol, batch_A, st0, k_fork=k_fork)

    # Direct build_branch_b_perturbation checks
    rng = random.Random(42)
    b_pert, b_post, st_B, meta = build_branch_b_perturbation(
        batch_A, snap.state_fork, k_fork, H_rec, rng, mode_override=mode, readback_delay_prob=1.0
    )
    obs_A0 = hflash_observe(batch_A, snap.state_fork, k_fork, units="normalized", unpaired=False)
    obs_B0 = hflash_observe(b_pert, st_B, k_fork, units="normalized", unpaired=False)
    _assert_obs_bit_exact(obs_A0, obs_B0)

    # Ensure batch_A was NEVER mutated
    assert torch.equal(batch_A.c["aa"], aa_orig)
    if w_kp_orig is not None:
        assert torch.equal(batch_A.wiring_spec.kp, w_kp_orig)
        assert torch.equal(batch_A.wiring_spec.delay_ticks, w_dly_orig)
    if faults_orig is None:
        assert batch_A.faults is None

    # Mode-specific structural guarantees
    if mode == "transient_cmd_delay":
        assert b_post is batch_A
        assert (b_pert.wiring_spec.delay_ticks > batch_A.wiring_spec.delay_ticks).any()
        if kind == "wired_explicit_to":
            bumped = b_pert.wiring_spec.delay_ticks > batch_A.wiring_spec.delay_ticks
            d_diff = b_pert.wiring_spec.delay_ticks[bumped] - batch_A.wiring_spec.delay_ticks[bumped]
            to_diff = b_pert.wiring_spec.ack_timeout_ticks[bumped] - batch_A.wiring_spec.ack_timeout_ticks[bumped]
            assert torch.equal(d_diff, to_diff)
    elif mode == "persistent_slew_lag":
        if kind == "unwired":
            changed = (b_pert.c["aa"] - batch_A.c["aa"]).abs() > 1e-6
            assert bool(changed.any().item()), "Unwired Mode 2a must slow batch_B.c['aa']"
            assert bool(((b_pert.c["aa"][changed] >= 0.55 - 1e-6) & (b_pert.c["aa"][changed] <= 0.92 + 1e-6)).all().item())
        else:
            # Wired Mode 2a MUST NOT slow c['aa'] (avoids wired oracle stem_ok=False hold trap!)
            assert torch.equal(b_pert.c["aa"], batch_A.c["aa"])
    elif mode == "persistent_sluggish_inner_pi":
        # Verify exact bumpless integrator re-anchoring: u_pi_B(k_fork) == u_pi_A(k_fork) with zero step jump!
        w_A, w_B = batch_A.wiring_spec, b_pert.wiring_spec
        ws_A, ws_B = snap.state_fork.wiring_state, st_B.wiring_state
        pv_idx = w_A.inner_pv_idx.clamp(0, batch_A.ncv - 1)
        pv_fork = torch.gather(snap.state_fork.yt, 1, pv_idx)
        u_pi_A = ws_A.integrator + w_A.kp * (ws_A.effective_sp - pv_fork)
        u_pi_B = ws_B.integrator + w_B.kp * (ws_B.effective_sp - pv_fork)
        assert float((u_pi_B - u_pi_A).abs().max().item()) < 1e-6
        assert bool((w_B.kp < w_A.kp).any().item()) and bool((w_B.ti > w_A.ti).any().item())
        # Verify NORMAL -> DELAYED readback switch triggered cleanly & kept obs_B[k_fork] == obs_A[k_fork]
        assert bool(meta["readback_delayed"].any().item())
        assert bool((w_B.readback_spec.mode == READBACK_MODE_DELAYED).any().item())
        assert bool((w_B.readback_spec.delay_ticks <= w_B.readback_spec.ring_depth - 1).all().item())

    # Full coupled recovery rollout checks: bit-exact pre-fork obs & action, bit-exact CRN d & od, zero future leakage
    pair_traj, stats = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=batch_A, snap=snap, main_traj_cpu=main_traj_cpu,
        prior_single=prior_b, prior_mode="full", gauge_single=None, H_rec=H_rec, oracle_horizon=32,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.35, omni_wcl_whole_unit=True, id_ticks=4,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(77),
        mask_obs_fn=_mask_obs_by_prior, mode_override=mode, return_debug=True,
    )
    assert stats["obs0_diff_max"] == 0.0, f"obs_B[k_fork] != obs_A[k_fork] for {kind}/{mode}"
    assert stats["act0_diff_max"] == 0.0, f"a_stu_B[k_fork] != a_stu_A[k_fork] for {kind}/{mode}"
    assert stats["d_diff_max"] == 0.0, f"CRN state.d mismatch for {kind}/{mode}"
    assert stats["od_diff_max"] == 0.0, f"CRN state.od mismatch for {kind}/{mode}"

    # Zero future / unobservable oracle leakage checks
    act_mask_B = pair_traj["action_mask"][1::2]
    pdm = pair_traj["pair_diff_mask"]
    assert not bool(act_mask_B[:, 0].any().item()), "act_mask_B[:, 0] MUST ALWAYS be False"
    assert not bool(pdm[:, 0].any().item()), "pair_diff_mask[:, 0] MUST ALWAYS be False"
    p_meta = stats["pert_meta"]
    if mode.startswith("transient_"):
        for u in range(batch_A.n):
            lp = int(p_meta["l_pert"][u].item())
            assert lp >= 1
            assert not bool(pdm[u, :lp].any().item()), f"Regime 1 leaked before L_pert={lp} on unit {u}"
    else:
        assert not bool(pdm[:, :4].any().item()), "Regime 2 leaked before L_id=4"

    # Trajectory shape & schema invariants
    assert pair_traj["pre_steps"] == k_fork
    assert pair_traj["aux_targets"] == {}
    assert pair_traj["cv_feat"].shape == (2 * batch_A.n, k_fork + H_rec, batch_A.ncv, 24)
    assert pair_traj["oracle_a_can"].shape == (2 * batch_A.n, H_rec, batch_A.nmv)
    assert pdm.shape == (batch_A.n, H_rec, batch_A.nmv)
    # Shared prefix bit-exact across A and B
    assert torch.equal(pair_traj["cv_feat"][0::2, :k_fork], pair_traj["cv_feat"][1::2, :k_fork])
    assert torch.equal(pair_traj["mv_feat"][0::2, :k_fork], pair_traj["mv_feat"][1::2, :k_fork])


# ==============================================================================
# 2. Zero-Perturbation Control Yields Zero Observability (`pair_diff_mask == False`)
# ==============================================================================
def test_zero_perturbation_control_yields_zero_pair_diff_mask() -> None:
    pol = _make_small_policy(seed=6292)
    batch_A, st0 = _make_wired_batch_with_readback(seed=9411)
    snap, main_traj_cpu, prior_b = _run_prefix_and_snapshot(pol, batch_A, st0, k_fork=5)
    pair_traj, stats = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=batch_A, snap=snap, main_traj_cpu=main_traj_cpu,
        prior_single=prior_b, prior_mode="full", gauge_single=None, H_rec=14, oracle_horizon=32,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.0, omni_wcl_whole_unit=True, id_ticks=4,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(99),
        mask_obs_fn=_mask_obs_by_prior, mode_override="none", return_debug=True,
    )
    assert not bool(pair_traj["pair_diff_mask"].any().item())
    assert not bool(pair_traj["action_mask"][1::2].any().item())
    assert not bool(stats["branch_obs_ok_B"].any().item())
    # Independent oracles on identical plants produce identical actions (modulo 1-ULP FP32 BLAS rounding)
    ora_A, ora_B = pair_traj["oracle_a_can"][0::2], pair_traj["oracle_a_can"][1::2]
    assert float((ora_B - ora_A).abs().max().item()) < 1e-6


# ==============================================================================
# 3. Zero Main-Rollout Aliasing (`paired_recovery_prob = 0.0` vs `1.0`)
# ==============================================================================
@pytest.mark.parametrize("p_student", [0.0, 0.5])
@pytest.mark.parametrize("teacher", ["oracle", "omniplan"])
def test_zero_main_rollout_aliasing(tmp_path: Path, p_student: float, teacher: str) -> None:
    tkt = _wired_ticket(prehistory_steps=8, prior_mode="full", batch_size=4)
    omni = _tiny_omni(8101) if teacher == "omniplan" else None

    def _mk(sub: str, p_rec: float) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", obs_version="clean_v2", action_space="box_v2",
            edge_gate_mode="softmax_sink", selective_graph=True,
            out_dir=str(tmp_path / sub), seed=7401, device="cpu", bf16=False, grad_ckpt=False,
            stage="phase1", phase1_teacher=teacher,  # type: ignore[arg-type]
            phase1_teacher_ckpt=("<mem>" if teacher == "omniplan" else None),
            omni_wcl_whole_unit=(teacher == "omniplan"), wired_closed_loop_oracle=(teacher == "oracle"),
            aux_coef=0.20, phase1_iters=1, phase1_batch_size=4, episode_steps=16, max_prehistory=8,
            updates_per_iter=2, update_micro_batch=4, oracle_horizon=24,
            gauge_invariance_aug=True, gauge_aug_prob=0.5,
            paired_recovery_prob=p_rec, paired_recovery_horizon=10, paired_recovery_max_units=2,
            paired_recovery_id_ticks=3,
            eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(
            cfg, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired_4u, phase1_teacher_policy=omni
        )

    tr0 = _mk("p0", 0.0)
    tr1 = _mk("p1", 1.0)
    with torch.no_grad():
        tr0.policy.mu_head[3].weight.mul_(10.0)
    tr0.ema_policy.load_state_dict(tr0.policy.state_dict(), strict=True)
    tr1.policy.load_state_dict(tr0.policy.state_dict(), strict=True)
    tr1.ema_policy.load_state_dict(tr0.policy.state_dict(), strict=True)

    traj0, met0 = tr0.phase1_collect(1, p_student=p_student)
    traj1, met1 = tr1.phase1_collect(1, p_student=p_student)
    assert len(tr0.pair_ring) == 0
    assert met1["sim_ticks"] > met0["sim_ticks"]
    for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv",
              "oracle_a_can", "action_mask", "alive_ctrl", "dir_known", "outer_pi_bm"):
        assert torch.equal(traj0[k], traj1[k]), f"Main traj[{k!r}] aliased when paired_recovery_prob=1.0!"
    for ak in traj0["aux_targets"]:
        assert torch.equal(traj0["aux_targets"][ak], traj1["aux_targets"][ak]), f"aux_targets[{ak!r}] aliased!"


# ==============================================================================
# 4. Both Nonzero-Diff Recovery AND Zero-Diff Hold Preservation
# ==============================================================================
def _build_unsaturated_mixed_wired_4u(
    tkt: SearchTicket, *, steps: int, device: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """4-unit wired batch with realistic ~0.8-band (unsaturated) CV errors so A and B produce
    substantial non-zero `da_ora` on the perturbed MV while untrusted Hold MV 1 has exact `da_ora == 0.0`."""
    wb2, st2 = _make_smooth_linear_wired_batch(
        seed=tkt.env_seed, dtype=torch.float32, permute_slots=False, delay_outer=(0, 0), delay_direct=0
    )
    wb2.P[:, :, wb2.lay["fs"][0] + 1] = 0.05  # MV 1 untrusted outer_pi_sp -> exact Hold=0 on both A & B
    st2 = st2.clone()
    st2.yt[:, 0] = st2.target[:, 0] - 0.8 * wb2.c["bandf"][:, 0]
    st2.yt[:, 1] = st2.target[:, 1] + 0.8 * wb2.c["bandf"][:, 1]
    st2.yt[:, 2] = st2.target[:, 2] - 0.8 * wb2.c["bandf"][:, 2]
    st2.y[:] = st2.yt
    idx4 = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    return wb2.select_units(idx4).to(device=device), st2.select_units(idx4).to(device=device), {"wired": True}


def test_preserves_both_nonzero_recovery_and_zero_diff_hold() -> None:
    pol = _make_small_policy(seed=6294)
    # 1. Wired outer_pi_sp (post-BLIND_START k_fork=40): MV 0 = trusted outer_pi_sp,
    #    MV 1 = untrusted outer_pi_sp (exact Hold=0 on BOTH A & B!), MV 2 = direct_actuator.
    tkt = _wired_ticket(prehistory_steps=40, batch_size=2)
    wb4, st4, _ = _build_unsaturated_mixed_wired_4u(tkt, steps=64, device=torch.device("cpu"))
    wb = wb4.select_units([0, 1])
    st = st4.select_units([0, 1])
    snap, main_traj_cpu, prior_b = _run_prefix_and_snapshot(pol, wb, st, k_fork=40)
    pair_traj, stats = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=wb, snap=snap, main_traj_cpu=main_traj_cpu,
        prior_single=prior_b, prior_mode="full", gauge_single=None, H_rec=24, oracle_horizon=32,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.0, omni_wcl_whole_unit=True, id_ticks=4,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(101),
        mask_obs_fn=_mask_obs_by_prior, mode_override="persistent_sluggish_inner_pi", return_debug=True,
    )
    pdm = pair_traj["pair_diff_mask"]
    da_ora = pair_traj["oracle_a_can"][1::2] - pair_traj["oracle_a_can"][0::2]
    n_obs = int(pdm.sum().item())
    n_nonzero = int((pdm & (da_ora.abs() > 0.02)).sum().item())
    n_zero = int((pdm & (da_ora.abs() <= 0.02)).sum().item())
    assert n_obs > 0, "Expected observable recovery ticks in pair_diff_mask"
    assert n_nonzero > 0, f"Expected nonzero recovery diffs (|da_ora| > 0.02), got {n_nonzero}"
    assert n_zero > 0, f"Expected zero-diff hold preservation (|da_ora| <= 0.02), got {n_zero}"
    # Specifically verify untrusted Hold port MV 1 (da_ora == 0) is retained in pair_diff_mask!
    assert bool((pdm[:, :, 1] & (da_ora[:, :, 1].abs() == 0.0)).any().item())

    # 2. Unwired Regime 2a: also retains both nonzero recovery diffs AND hold-same ports/ticks
    b_u, st_u = _make_unwired_batch(n=4, ncv=6, nmv=3, nd=2, nq=1, seed=9401)
    snap_u, mtr_u, pr_u = _run_prefix_and_snapshot(pol, b_u, st_u, k_fork=6)
    pt_u, _ = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=b_u, snap=snap_u, main_traj_cpu=mtr_u,
        prior_single=pr_u, prior_mode="full", gauge_single=None, H_rec=24, oracle_horizon=32,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.0, omni_wcl_whole_unit=False, id_ticks=4,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(101),
        mask_obs_fn=_mask_obs_by_prior, mode_override="persistent_slew_lag", return_debug=True,
    )
    pdm_u = pt_u["pair_diff_mask"]
    da_u = pt_u["oracle_a_can"][1::2] - pt_u["oracle_a_can"][0::2]
    assert int((pdm_u & (da_u.abs() > 0.02)).sum().item()) > 0
    assert int((pdm_u & (da_u.abs() <= 0.02)).sum().item()) > 0


# ==============================================================================
# 5. Permutation (1D & 2D) + Gauge Augmentation + `forward_seq == step` Parity
# ==============================================================================
@pytest.mark.parametrize("obs_v,act_s", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
@pytest.mark.parametrize("per_unit_perm", [False, True])
def test_permutation_gauge_and_forward_seq_step_parity(obs_v: str, act_s: str, per_unit_perm: bool) -> None:
    pol = _make_small_policy(
        seed=6295, obs_version=obs_v, action_space=act_s,
        edge_gate_mode=("softmax_sink" if obs_v == "clean_v2" else "sigmoid_sq"),
        selective_graph=(obs_v == "clean_v2"),
    )
    batch_A, st0 = _make_unwired_batch(
        n=2, ncv=6, nmv=3, nd=2, nq=1, seed=9421, permute_slots=True, per_unit_perm=per_unit_perm
    )
    gauge = sample_gauge_aug(2, 6, 3, prob=1.0, seed=5555, device="cpu")
    k_fork, H_rec = 6, 16
    snap, main_traj_cpu, prior_b = _run_prefix_and_snapshot(pol, batch_A, st0, k_fork=k_fork, gauge=gauge)

    pair_traj, stats = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=batch_A, snap=snap, main_traj_cpu=main_traj_cpu,
        prior_single=prior_b, prior_mode="full", gauge_single=gauge, H_rec=H_rec, oracle_horizon=24,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.0, omni_wcl_whole_unit=False, id_ticks=3,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(303),
        mask_obs_fn=_mask_obs_by_prior, mode_override="persistent_slew_lag", return_debug=True,
    )
    assert stats["obs0_diff_max"] == 0.0
    assert stats["act0_diff_max"] == 0.0
    assert stats["d_diff_max"] == 0.0
    assert stats["od_diff_max"] == 0.0
    # Verify Regime 2 observed the perturbed MV through inverse mv_perm
    assert bool(pair_traj["pair_diff_mask"].any().item()), "Permuted Regime 2 failed to detect divergence on m_pert_pub"

    # Exact forward_seq vs rollout step parity (< 1e-4 FP32)
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    with torch.no_grad():
        out_seq = pol.forward_seq(*(pair_traj[k] for k in seq_keys), state=None)
    a_can_seq = out_seq["a_can"][:, k_fork:].float()
    a_can_step = stats["a_can_pair_step"].float()
    max_parity = float((a_can_seq - a_can_step).abs().max().item())
    assert max_parity < 1e-4, f"forward_seq vs step parity exceeded 1e-4 ({obs_v}/{act_s}): {max_parity:.3e}"


def test_wired_permuted_regime2b_inner_pv_mapping() -> None:
    """Under non-trivial row_perm + mv_perm, Mode 2b maps BOTH m_pert and inner_pv_idx to public slots."""
    pol = _make_small_policy(seed=6296)
    batch_A, st0 = _make_wired_batch_with_readback(seed=9431, permute_slots=True)
    assert batch_A.row_perm is not None and batch_A.mv_perm is not None
    k_fork, H_rec = 5, 22
    snap, main_traj_cpu, prior_b = _run_prefix_and_snapshot(pol, batch_A, st0, k_fork=k_fork)
    pair_traj, stats = collect_paired_recovery_traj(
        policy=pol, m6_cfg=pol.cfg, batch_A=batch_A, snap=snap, main_traj_cpu=main_traj_cpu,
        prior_single=prior_b, prior_mode="full", gauge_single=None, H_rec=H_rec, oracle_horizon=32,
        guard_mode="adaptive_fast", calm=False, wcl_tanh_cap=0.35, omni_wcl_whole_unit=True, id_ticks=3,
        device=torch.device("cpu"), ac_type="cpu", use_bf16=False, rng=random.Random(404),
        mask_obs_fn=_mask_obs_by_prior, mode_override="persistent_sluggish_inner_pi", return_debug=True,
    )
    assert stats["obs0_diff_max"] == 0.0
    assert stats["act0_diff_max"] == 0.0
    assert not bool(pair_traj["pair_diff_mask"][:, :3].any().item())
    assert bool(pair_traj["pair_diff_mask"].any().item()), "Permuted Mode 2b failed to pass Regime 2 observability gate"
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    with torch.no_grad():
        a_can_seq = pol.forward_seq(*(pair_traj[k] for k in seq_keys), state=None)["a_can"][:, k_fork:].float()
    assert float((a_can_seq - stats["a_can_pair_step"].float()).abs().max().item()) < 1e-4


# ==============================================================================
# 6. CLI Flags, Validation, End-to-End `phase1_update`, Even `mb >= 2`, Gradients & Metrics
# ==============================================================================
def test_cli_flags_and_config_validation() -> None:
    ap = build_arg_parser()
    c_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert c_def.paired_recovery_prob == 0.0
    assert c_def.paired_recovery_horizon == 48
    assert c_def.paired_recovery_max_units == 8
    assert c_def.paired_recovery_diff_coef == 0.50
    assert c_def.paired_recovery_id_ticks == 6

    c_on = build_m6_train_config_from_args(ap.parse_args([
        "--paired-recovery-prob", "0.25",
        "--paired-recovery-horizon", "32",
        "--paired-recovery-max-units", "4",
        "--paired-recovery-diff-coef", "0.75",
        "--paired-recovery-id-ticks", "5",
    ]))
    assert c_on.paired_recovery_prob == 0.25
    assert c_on.paired_recovery_horizon == 32
    assert c_on.paired_recovery_max_units == 4
    assert c_on.paired_recovery_diff_coef == 0.75
    assert c_on.paired_recovery_id_ticks == 5

    with pytest.raises(ValueError, match="paired_recovery_prob"):
        M6TrainConfig(paired_recovery_prob=1.5)
    with pytest.raises(ValueError, match="paired_recovery_horizon"):
        M6TrainConfig(paired_recovery_horizon=0)
    with pytest.raises(ValueError, match="paired_recovery_max_units"):
        M6TrainConfig(paired_recovery_max_units=0)
    with pytest.raises(ValueError, match="paired_recovery_diff_coef"):
        M6TrainConfig(paired_recovery_diff_coef=-0.1)
    with pytest.raises(ValueError, match="paired_recovery_id_ticks"):
        M6TrainConfig(paired_recovery_id_ticks=0)


def test_end_to_end_phase1_update_even_mb_grads_metrics_and_phase2_clear(tmp_path: Path) -> None:
    # Build a 4-unit unwired batch (all MVs Art.3 known immediately) and run phase1_collect +
    # phase1_update with update_micro_batch=1 to verify forced even mb >= 2, non-zero finite
    # gradients from l_pair_diff, and logged metrics.
    tkt = SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(6, 3, 2, 1), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode="full", prehistory_steps=4, prehistory_mode="pi",
        quiet=False, use_work_order=False, batch_size=4,
        env_seed=9401, wo_seed=9402, search_seed=9403,
    )

    def _build_unwired_4u(t: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        b, s = _make_unwired_batch(n=4, ncv=6, nmv=3, nd=2, nq=1, seed=t.env_seed)
        return b.to(device=device), s.to(device=device), {"wired": False}

    cfg = M6TrainConfig(
        size="small", obs_version="clean_v2", action_space="box_v2",
        edge_gate_mode="softmax_sink", selective_graph=True,
        out_dir=str(tmp_path / "run_pair"), seed=7501, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="oracle", wired_closed_loop_oracle=True,
        omni_wcl_tanh_cap=0.0,
        aux_coef=0.10, phase1_iters=2, phase1_batch_size=4, episode_steps=24, max_prehistory=4,
        updates_per_iter=2, update_micro_batch=1,  # intentionally 1 to verify forced even mb >= 2 on pair_traj!
        oracle_horizon=24,
        paired_recovery_prob=1.0, paired_recovery_horizon=20, paired_recovery_max_units=2,
        paired_recovery_diff_coef=0.50, paired_recovery_id_ticks=3,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr = M6Trainer(cfg, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_unwired_4u)
    with torch.no_grad():
        tr.policy.mu_head[3].weight.mul_(12.0)
    tr.ema_policy.load_state_dict(tr.policy.state_dict(), strict=True)

    # Intercept forward_seq batch sizes during paired update to prove pairs are NEVER split (mb even >= 2)
    seen_bs_pair: list[int] = []
    orig_fwd = tr._forward_seq_fn

    def _spy_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_bs_pair.append(int(args[0].shape[0]))
        return orig_fwd(*args, **kwargs)

    tr._forward_seq_fn = _spy_fwd
    traj, _ = tr.phase1_collect(1, p_student=0.5)
    assert len(tr.pair_ring) == 1
    tr.recent_ring.append(traj)

    # Ensure pair_traj has non-empty pair_diff_mask with real non-zero da_ora
    pair_traj = tr.pair_ring[-1]
    assert int(pair_traj["pair_diff_mask"].sum().item()) > 0

    # Compare gradients with paired_recovery_diff_coef = 0.50 vs 0.0 on the EXACT SAME pair_traj!
    tr_g0 = M6Trainer(
        M6TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "g0"), "updates_per_iter": 1, "paired_recovery_diff_coef": 0.0}),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_unwired_4u,
    )
    tr_g1 = M6Trainer(
        M6TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "g1"), "updates_per_iter": 1, "paired_recovery_diff_coef": 0.50}),
        ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_unwired_4u,
    )
    tr_g0.policy.load_state_dict(tr.policy.state_dict(), strict=True)
    tr_g0.ema_policy.load_state_dict(tr.policy.state_dict(), strict=True)
    tr_g1.policy.load_state_dict(tr.policy.state_dict(), strict=True)
    tr_g1.ema_policy.load_state_dict(tr.policy.state_dict(), strict=True)
    tr_g0.recent_ring.append(traj); tr_g0.pair_ring.append(pair_traj); tr_g0._pair_fresh_this_step = True
    tr_g1.recent_ring.append(traj); tr_g1.pair_ring.append(pair_traj); tr_g1._pair_fresh_this_step = True

    u0 = tr_g0.phase1_update(lr_now=1e-4)
    u1 = tr_g1.phase1_update(lr_now=1e-4)
    assert u1["loss_pair_diff"] is not None and math.isfinite(u1["loss_pair_diff"]) and u1["loss_pair_diff"] > 0.0
    assert u1["pair_diff_obs_frac"] is not None and 0.0 < u1["pair_diff_obs_frac"] <= 1.0
    assert u1["pair_diff_zero_mae"] is not None and math.isfinite(u1["pair_diff_zero_mae"])
    assert u1["grad_norm"] > 0.0 and math.isfinite(u1["grad_norm"])
    assert u1["loss_total"] > u0["loss_total"] + 1e-6, (
        f"l_pair_diff must strictly contribute to loss_total: u1={u1['loss_total']}, u0={u0['loss_total']}, l_pd={u1['loss_pair_diff']}"
    )
    # Verify actual parameter updates differ due to non-zero l_pair_diff gradient!
    p_diff = max(
        float((p1 - p0).abs().max().item())
        for p0, p1 in zip(tr_g0.policy.parameters(), tr_g1.policy.parameters())
    )
    assert p_diff > 1e-7, "l_pair_diff must produce non-zero finite gradients into policy parameters"

    # Verify microbatch sizes on pair_traj were strictly even >= 2 despite update_micro_batch=1!
    seen_bs_pair.clear()
    tr._pair_fresh_this_step = True
    us2 = tr.phase1_update(lr_now=1e-4)
    assert us2["loss_pair_diff"] is not None
    # u_i=0 ran on main traj (B=4, mb=1 -> four calls of 1); u_i=1 ran on pair_traj (B=4, forced even mb=2 -> two calls of 2)
    assert seen_bs_pair == [1, 1, 1, 1, 2, 2], f"Expected [1,1,1,1,2,2], got {seen_bs_pair}"

    # Verify routing with updates_per_iter=6: u_i=0,2,4 -> recent_ring[-1], u_i=5 -> pair_ring!
    tr.cfg.updates_per_iter = 6
    tr.cfg.update_micro_batch = 4
    seen_bs_pair.clear()
    tr._pair_fresh_this_step = True
    us6 = tr.phase1_update(lr_now=1e-4)
    assert us6["loss_pair_diff"] is not None
    assert len(seen_bs_pair) == 6 and all(b == 4 for b in seen_bs_pair)

    # Verify enter_phase2() clears pair_ring cleanly
    tr.enter_phase2()
    assert len(tr.pair_ring) == 0

    # End-to-end 1-step train() logs metrics to metrics.jsonl cleanly
    cfg_tr = M6TrainConfig(**{**cfg.to_dict(), "out_dir": str(tmp_path / "full_run"), "phase1_iters": 1, "update_micro_batch": 4})
    tr_full = M6Trainer(cfg_tr, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_unwired_4u)
    with torch.no_grad():
        tr_full.policy.mu_head[3].weight.mul_(12.0)
    tr_full.ema_policy.load_state_dict(tr_full.policy.state_dict(), strict=True)
    tr_full.train()
    rows = [json.loads(line) for line in (tmp_path / "full_run" / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    assert "loss_pair_diff" in rows[0] and math.isfinite(rows[0]["loss_pair_diff"])
    assert "pair_diff_obs_frac" in rows[0]

    # Zero overhead when paired_recovery_prob == 0.0: pair metrics are None and omitted from metrics.jsonl
    cfg_off = M6TrainConfig(**{**cfg_tr.to_dict(), "out_dir": str(tmp_path / "off_run"), "paired_recovery_prob": 0.0})
    tr_off = M6Trainer(cfg_off, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_unwired_4u)
    tr_off.train()
    assert len(tr_off.pair_ring) == 0
    rows_off = [json.loads(line) for line in (tmp_path / "off_run" / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert "loss_pair_diff" not in rows_off[0]


def test_fork_plan_and_mode1b_pending_timeout_and_delivery_edge_cases() -> None:
    # 1. choose_paired_fork_plan: prob=0 -> disabled; need_blind_wait -> k_fork >= 40; k_fork + H_rec <= pre + t_ctrl
    do0, _, _, rng0 = choose_paired_fork_plan(0.0, 192, 0, 48, need_blind_wait=False, seed=1, step_idx=1)
    assert (not do0) and (rng0 is None)
    for step_i in range(1, 20):
        do1, h1, tf1, _ = choose_paired_fork_plan(1.0, 192, 0, 48, need_blind_wait=True, seed=7, step_idx=step_i)
        assert do1 and h1 == 48 and 40 <= tf1 <= 144 and (tf1 + h1 <= 192)
        do2, h2, tf2, _ = choose_paired_fork_plan(1.0, 192, 48, 48, need_blind_wait=True, seed=7, step_idx=step_i)
        assert do2 and h2 == 48 and 4 <= tf2 <= 144 and (48 + tf2 + h2 <= 48 + 192)

    # 2. Mode 1b with an already-timed-out pending packet on MV 0 at k_fork MUST preserve obs_B[k_fork] == obs_A[k_fork]
    #    (by excluding pending_to channels from delay_ticks bumping) AND deliver queued delayed packets cleanly under batch_A!
    wb, st = _make_wired_batch_with_readback(seed=9411, explicit_ack_timeout=True)
    # Inject an already-timed-out pending packet on MV 0 (unit 0) at k_fork=5
    st_to = st.clone()
    ws = st_to.wiring_state
    ws.in_flight.valid[0, 0, 0] = True
    ws.in_flight.send_tick[0, 0, 0] = 0
    ws.in_flight.deliver_tick[0, 0, 0] = 6
    ws.in_flight.valid_until_tick[0, 0, 0] = 10
    ws.in_flight.issued_auth_epoch[0, 0, 0] = ws.auth_epoch[0, 0]
    ws.in_flight.write_tag_id[0, 0, 0] = ws.active_write_tag_id[0, 0]
    ws.in_flight.request_id[0, 0, 0] = 1
    ws.in_flight.seq_id[0, 0, 0] = 1
    b_pert, b_post, st_B, meta = build_branch_b_perturbation(
        wb, st_to, k_fork=5, H_rec=12, rng=random.Random(12), mode_override="transient_cmd_delay"
    )
    obs_A = hflash_observe(wb, st_to, 5, units="normalized", unpaired=False)
    obs_B = hflash_observe(b_pert, st_B, 5, units="normalized", unpaired=False)
    _assert_obs_bit_exact(obs_A, obs_B)
    assert int(meta["pert_mv_plant"][0].item()) != 0, "Timed-out MV 0 must be excluded from Mode 1b delay bump"
    assert b_post is wb

    # 3. Verify queued delayed command enqueued under b_pert at k_fork delivers cleanly under b_post (= wb)
    wb_clean, st_clean = _make_wired_batch_with_readback(seed=9411, explicit_ack_timeout=True)
    bp, bpost, stB, m2 = build_branch_b_perturbation(
        wb_clean, st_clean, k_fork=4, H_rec=10, rng=random.Random(13), mode_override="transient_cmd_delay"
    )
    l_sw = int(m2["l_pert_switch"])
    assert l_sw in (1, 2) and bpost is wb_clean
    act = torch.full((wb_clean.n, wb_clean.nmv), 0.25, dtype=wb_clean.dtype)
    st_run = stB.clone()
    for r in range(6):
        b_eff = bpost if r >= l_sw else bp
        st_run, _ = hflash_step(b_eff, st_run, act, 4 + r, guard_mode="adaptive_fast", calm=True, unpermute=True)
    # Delayed commands must settle as adopted without triggering expiry/rejection!
    assert int(st_run.wiring_state.settled_adopted_count.sum().item()) > 0
    assert int(st_run.wiring_state.settled_expired_count.sum().item()) == 0
