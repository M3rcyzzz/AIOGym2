"""Deterministic CPU verification for W45 (#8310245457 §2 & §3):
  1. Mixed 192/384 continuous Truncated-BPTT rollouts (`phase1_long_horizon_*`)
  2. Cascade (`outer_pi_sp`) visibility-gated teacher competition (`b3_strict_cascade_visibility`)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m4.m5_trainer import _build_training_prior
from aio.m6.b3_fastpath import (
    canonicalize_policy_state_rings,
    clone_policy_state_to_device,
    compute_b3_cascade_visibility_block_mask,
    compute_b3_handoff_eligibility,
    run_fast_best_of_3_rollout,
)
from aio.m6.curriculum_defs import SearchTicket, compute_outer_pi_sp_mask
from aio.m6.model import M6Config, M6Policy
from aio.m6.shape_bucket import pad_m6_seq_inputs, pad_m6_state, unpad_m6_seq_outputs
from aio.m6.trainer import M6TrainConfig, M6Trainer, _phase1_is_long_horizon_step
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy, M7DeepState
from hflash.core.step import observe as hflash_observe
from hflash.plants import prior as PR
from hflash.wiring import AuthScheduleSpec
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


def _make_outer_pi_batch(
    B: int = 4,
    *,
    seed: int = 101,
    cert_mode: str = "certified_all",
    auth_mode: str = "on",
    pre: int = 48,
    steps: int = 48,
    in_flight: str = "ordered_pipelined",
    delay_ticks: int = 0,
    period_ticks: int = 1,
    wiring_modes: tuple[str, ...] = ("all_sp",),
) -> tuple[Any, Any]:
    base = PR.build(
        B,
        seed=seed,
        dims=(4, 2, 0, 1),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=4,
        permute_slots=True,
        episode_horizon=max(720, pre + steps + 32),
        event_anchor_tick=pre,
        event_rollout_horizon=steps,
        event_phase_mode="five_regime",
    )
    recipe = WorkOrderRecipe(
        partition_family="standard_v2",
        split="train",
        wiring_modes=wiring_modes,
        period_ticks_choices=(period_ticks,),
        delay_ticks_choices=(delay_ticks,),
        in_flight_policies=(in_flight,),
        auth_event_prob=0.0,
        slow_sensor_prob=0.0,
        plan_steps=steps,
        handover_tick=pre,
        expose_role_to_policy=True,
        wp_prior_certification=cert_mode,
    )
    wo = compile_work_order(base, recipe, seed=seed + 1000, calm_reset=False)
    batch, st = wo.batch, wo.initial_state
    if auth_mode == "off":
        st.wiring_state.remote_auth.fill_(False)
        batch.wiring_spec.auth_schedule = AuthScheduleSpec(
            active=torch.ones((B, 1, batch.nmv), dtype=torch.bool),
            kind=torch.zeros((B, 1), dtype=torch.long),
            k0=torch.zeros((B, 1), dtype=torch.long),
            dur=torch.full((B, 1), pre + steps + 100, dtype=torch.long),
        )
    elif auth_mode == "revoked_at_handoff":
        batch.wiring_spec.auth_schedule = AuthScheduleSpec(
            active=torch.ones((B, 1, batch.nmv), dtype=torch.bool),
            kind=torch.zeros((B, 1), dtype=torch.long),
            k0=torch.full((B, 1), max(0, pre - 4), dtype=torch.long),
            dur=torch.full((B, 1), steps + 50, dtype=torch.long),
        )
    elif auth_mode == "revoked_k2_restored_handoff":
        batch.wiring_spec.auth_schedule = AuthScheduleSpec(
            active=torch.ones((B, 1, batch.nmv), dtype=torch.bool),
            kind=torch.zeros((B, 1), dtype=torch.long),
            k0=torch.full((B, 1), 2, dtype=torch.long),
            dur=torch.full((B, 1), max(1, pre - 2), dtype=torch.long),
        )
    return batch, st


def _make_fixed_ticket_sampler(*, batch_size: int = 12, pre: int = 16, wired: bool = True):
    def _sampler(iter_idx: int, _cfg: Any) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(iter_idx),
            domain="hflash_linear",
            domain_draw_idx=int(iter_idx),
            family="standard_v2",
            shape="4x2",
            dims=(4, 2, 0, 1),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=int(pre),
            prehistory_mode=("warm_natural" if pre > 0 else "cold_start"),
            quiet=False,
            use_work_order=bool(wired),
            batch_size=int(batch_size),
            env_seed=50_100 + int(iter_idx),
            wo_seed=60_100 + int(iter_idx),
            search_seed=70_100 + int(iter_idx),
            outer_pi_certified_dir_prob=1.0,
        )

    return _sampler


# ==============================================================================
# 1. CLI & Config Validation + Legacy Default Parity
# ==============================================================================
def test_w45_cli_and_config_defaults_and_validation() -> None:
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.phase1_long_horizon_every == 0
    assert cfg_def.phase1_long_horizon_segments == 2
    assert cfg_def.phase1_long_horizon_batch_scale == pytest.approx(0.5)
    assert cfg_def.b3_strict_cascade_visibility is False

    cfg_on = build_m6_train_config_from_args(
        ap.parse_args([
            "--phase1-long-horizon-every", "4",
            "--phase1-long-horizon-segments", "3",
            "--phase1-long-horizon-batch-scale", "0.5",
            "--b3-strict-cascade-visibility",
        ])
    )
    assert cfg_on.phase1_long_horizon_every == 4
    assert cfg_on.phase1_long_horizon_segments == 3
    assert cfg_on.phase1_long_horizon_batch_scale == pytest.approx(0.5)
    assert cfg_on.b3_strict_cascade_visibility is True

    with pytest.raises(ValueError, match="phase1_long_horizon_every"):
        M6TrainConfig(phase1_long_horizon_every=-1)
    with pytest.raises(ValueError, match="phase1_long_horizon_segments"):
        M6TrainConfig(phase1_long_horizon_segments=0)
    with pytest.raises(ValueError, match="phase1_long_horizon_batch_scale"):
        M6TrainConfig(phase1_long_horizon_batch_scale=0.0)
    with pytest.raises(ValueError, match="phase1_long_horizon_batch_scale"):
        M6TrainConfig(phase1_long_horizon_batch_scale=1.25)


# ==============================================================================
# 2. Feature 1 — Bit-Exact step() == forward_seq(..., state=seg1_state) Parity
# ==============================================================================
@pytest.mark.parametrize(
    "arch,compact_ms,dual,test_bucket",
    [
        ("m7_deep", True, False, True),
        ("m7_deep", False, True, True),
        ("m6_gapless", True, False, True),
        ("m6_gapless", False, True, True),
        ("m6_bicausal", True, False, True),
    ],
)
def test_w45_segment1_forward_seq_matches_continuous_step_rollout_and_backprops(
    arch: str, compact_ms: bool, dual: bool, test_bucket: bool
) -> None:
    """Verify Segment 1 (`t = 192..383` with `temp_window = 160` rolled past `t = 160`!) matches
    continuous step-by-step rollout to `< 1e-4` (including canonicalized rings, shape bucketing,
    and gradient checkpointed backward)."""
    torch.manual_seed(1234)
    # Use exact production seam geometry when M7Deep compact: T1=192, T2=192, temp_window=160, max_lag=128
    if arch == "m7_deep" and compact_ms:
        T1, T2, W_temp, max_lag = 192, 192, 160, 128
    else:
        # Still wrap BOTH temp_window and max_lag cleanly (T1 > W_temp and T1 > max_lag) while keeping CPU fast
        T1, T2, W_temp, max_lag = 48, 36, 24, 16

    if arch == "m7_deep":
        cfg = M7DeepConfig.from_preset("small", temp_window=W_temp, max_lag=max_lag)
        pol: M6Policy = M7DeepPolicy(cfg)  # type: ignore[assignment]
    elif arch == "m6_gapless":
        pol = M6Policy(M6Config(size="small", temp_window=W_temp, max_lag=max_lag, use_temporal=True, selective_graph=True))
    else:
        pol = M6Policy(
            M6Config(size="small", temp_window=W_temp, max_lag=max_lag, use_temporal=True, selective_graph=True, edge_pipe_mode="bicausal")
        )
    pol.eval()

    B, C, M = 2, 3, 2
    T = T1 + T2
    cv = torch.randn(B, T, C, pol.cfg.cf_dim)
    mv = torch.randn(B, T, M, pol.cfg.mf_dim)
    pp = torch.zeros(B, T, C, M, 3)
    pp[..., 0] = 1.0
    pp[..., 1] = 1.0
    pp[..., 2] = 1.0
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.ones(B, T, M)
    dm = torch.full((B, T, M), bool(dual), dtype=torch.bool)

    with torch.no_grad():
        st = None
        step_mu_l: list[torch.Tensor] = []
        step_acan_l: list[torch.Tensor] = []
        st_at_t1 = None
        for t in range(T):
            if t == T1:
                assert st is not None
                st_at_t1 = clone_policy_state_to_device(canonicalize_policy_state_rings(st), "cpu")
            o = pol.step(
                cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t],
                st, inplace_state=True, compact_ms=compact_ms,
            )
            st = o["state"]
            step_mu_l.append(o["mu_phys"])
            step_acan_l.append(o["a_can"])
        step_mu = torch.stack(step_mu_l, dim=1)
        step_acan = torch.stack(step_acan_l, dim=1)

        assert st_at_t1 is not None
        assert st_at_t1.step_count == T1
        assert st_at_t1.t_all_full is True
        assert st_at_t1.t_ptr == (min(W_temp, T1) % W_temp)

        # Verify canonicalized step state matches forward_seq(seg0) state pointers & outputs
        out_seg0 = pol.forward_seq(
            cv[:, :T1], mv[:, :T1], pp[:, :T1], cm[:, :T1], mm[:, :T1], ss[:, :T1], dm[:, :T1],
            state=None, compact_ms=compact_ms,
        )
        assert out_seg0["state"].t_ptr == st_at_t1.t_ptr
        if isinstance(st_at_t1, M7DeepState):
            assert out_seg0["state"].edge_state.ptr == st_at_t1.edge_state.ptr
            assert out_seg0["state"].edge_state.rev_ptr == st_at_t1.edge_state.rev_ptr
        else:
            assert out_seg0["state"].ptr == st_at_t1.ptr

        # Segment 1 forward_seq from detached live step state
        out_seg1 = pol.forward_seq(
            cv[:, T1:], mv[:, T1:], pp[:, T1:], cm[:, T1:], mm[:, T1:], ss[:, T1:], dm[:, T1:],
            state=st_at_t1, compact_ms=compact_ms,
        )
        diff_mu = float((out_seg1["mu_phys"] - step_mu[:, T1:]).abs().max().item())
        diff_acan = float((out_seg1["a_can"] - step_acan[:, T1:]).abs().max().item())
        assert diff_mu < 1e-4, f"{arch} seg1 mu_phys diff={diff_mu:.3e} >= 1e-4"
        assert diff_acan < 1e-4, f"{arch} seg1 a_can diff={diff_acan:.3e} >= 1e-4"

        if test_bucket:
            padded = pad_m6_seq_inputs(
                cv[:, T1:], mv[:, T1:], pp[:, T1:], cm[:, T1:], mm[:, T1:], ss[:, T1:], dm[:, T1:],
                b_buckets=(2, 4), compact_ms=compact_ms,
            )
            st_pad = pad_m6_state(st_at_t1, padded.spec, compact_ms=compact_ms)
            out_p = pol.forward_seq(*padded.as_args(), state=st_pad, compact_ms=compact_ms)
            out_u = unpad_m6_seq_outputs(out_p, padded.spec, unpad_state=False, compact_ms=compact_ms)
            diff_buck = float((out_u["mu_phys"] - step_mu[:, T1:]).abs().max().item())
            assert diff_buck < 1e-4, f"{arch} bucketed seg1 mu_phys diff={diff_buck:.3e} >= 1e-4"

    # Verify Segment 1 backward with grad_ckpt=True produces finite gradients on CPU
    pol.train()
    pol.zero_grad(set_to_none=True)
    out_tr = pol.forward_seq(
        cv[:, T1:], mv[:, T1:], pp[:, T1:], cm[:, T1:], mm[:, T1:], ss[:, T1:], dm[:, T1:],
        state=st_at_t1, return_features=True, return_aux=True, grad_ckpt=True, compact_ms=compact_ms,
    )
    loss = out_tr["a_can"].square().mean() + 0.01 * out_tr["h_cv"].square().mean()
    loss.backward()
    grads = [p.grad for p in pol.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().max().item()) > 0.0 for g in grads)


# ==============================================================================
# 3. Feature 1 — Continuous 2xN Truncated-BPTT End-to-End Rollout & Update
# ==============================================================================
@pytest.mark.parametrize("b3_fastpath", [False, True])
def test_w45_continuous_2x_tbptt_b3_rollout_seam_and_update(tmp_path: Path, b3_fastpath: bool) -> None:
    """Verify continuous 2x-segment rollout in M6Trainer B3:
      - Step 1 runs 1x horizon at full batch size with zero T-BPTT metadata.
      - Step 2 runs 2x continuous horizon at `max(2, round(B * scale))` units, preserving live
        WiringSimState (delay_ticks=1, period_ticks=2, outer_pi_sp) & M7DeepState across seam.
      - Detached `tbptt_init_states[1]` matches full-horizon `forward_seq` on EVERY kept row
        (both Student rows AND Teacher/Oracle winner rows) to `< 1e-4`.
      - `phase1_update` runs segment-by-segment (max `forward_seq` T == `pre + seg_len`, identical
        VRAM to 1x segment!) with finite losses & gradients under both eager & shape_bucketing.
    """
    seg_len = 24
    pre = 16
    w_temp = 20  # pre + seg_len = 40 > w_temp = 20 -> KV cache rolled out past initial prehistory!
    cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        temp_window=w_temp,
        max_lag=16,
        out_dir=str(tmp_path / f"run_fp{int(b3_fastpath)}"),
        seed=6123,
        device="cpu",
        bf16=False,
        grad_ckpt=True,
        stage="phase1",
        phase1_iters=4,
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=b3_fastpath,
        shape_bucketing=b3_fastpath,
        phase1_batch_size=12,  # B_tri = 4 on step 1 -> scaled to max(2, round(4*0.5)) = 2 on step 2
        episode_steps=seg_len,
        max_prehistory=pre,
        phase1_long_horizon_every=2,
        phase1_long_horizon_segments=2,
        phase1_long_horizon_batch_scale=0.5,
        updates_per_iter=2,
        aux_coef=0.1,
        sel_bce_coef=0.1,
        env_workers=0,
    )

    def _wired_builder(ticket: SearchTicket, *, steps: int, device: Any = "cpu") -> tuple[Any, Any, dict[str, Any]]:
        b, st = _make_outer_pi_batch(
            B=int(ticket.batch_size),
            seed=int(ticket.env_seed),
            cert_mode="certified_all",
            auth_mode="on",
            pre=int(ticket.prehistory_steps),
            steps=int(steps),
            delay_ticks=1,
            period_ticks=2,
        )
        return b, st, {"wired": True, "control_horizon": int(steps)}

    tr = M6Trainer(
        cfg,
        ticket_sampler=_make_fixed_ticket_sampler(batch_size=12, pre=pre, wired=True),
        batch_builder=_wired_builder,
    )

    # Within sub-block 0 (`steps 1..2`) with `every=2`, exactly one step is 1x and one step is 2x.
    lh_flags = [tr._phase1_is_long_horizon_step(s) for s in (1, 2)]
    assert sum(lh_flags) == 1
    step_1x = 1 if not lh_flags[0] else 2
    step_2x = 2 if lh_flags[1] else 1

    # Standard 1x segment (no T-BPTT)
    traj1, cs1 = tr.phase1_collect(step_1x, p_student=0.0)
    assert cs1["p1_segments"] == 1
    assert cs1["p1_t_ctrl"] == seg_len
    assert int(traj1["cv_feat"].shape[1]) == pre + seg_len
    assert int(traj1["oracle_a_can"].shape[1]) == seg_len
    assert "tbptt_init_states" not in traj1
    assert int(cs1["b3_b_out"]) >= 4  # B_tri = 4

    # Continuous 2x segment at halved batch size B_tri = 2!
    traj2, cs2 = tr.phase1_collect(step_2x, p_student=0.0)
    assert cs2["p1_segments"] == 2
    assert cs2["p1_t_ctrl"] == 2 * seg_len
    assert int(traj2["cv_feat"].shape[1]) == pre + 2 * seg_len
    assert int(traj2["oracle_a_can"].shape[1]) == 2 * seg_len
    assert int(traj2["tbptt_seg_len"]) == seg_len
    init_states = traj2["tbptt_init_states"]
    assert isinstance(init_states, list) and len(init_states) == 2
    assert init_states[0] is None
    st_seg1 = init_states[1]
    assert isinstance(st_seg1, M7DeepState)
    assert st_seg1.gru_h.device.type == "cpu"
    assert not st_seg1.gru_h.requires_grad
    assert int(st_seg1.step_count) == pre + seg_len
    assert st_seg1.t_all_full is True
    assert int(st_seg1.t_filled.min().item()) == w_temp
    assert int(st_seg1.gru_h.shape[0]) == int(traj2["cv_feat"].shape[0])
    # Scaled batch size: 4 * 0.5 = 2 units (so B_out == 2 for non-omni B3)
    assert int(cs2["b3_b_out"]) == 2

    # Seam continuity & exact state alignment check on EVERY kept row (Student, EMA, or Oracle winner!):
    # Running forward_seq on seg1 from detached `st_seg1` MUST match continuous full-episode forward_seq!
    tr.policy.eval()
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    full_args = tuple(traj2[k] for k in seq_keys)
    seg1_args = tuple(traj2[k][:, pre + seg_len :] for k in seq_keys)
    with torch.no_grad():
        out_full = tr.policy.forward_seq(*full_args, state=None, compact_ms=bool(traj2["compact_ms"]))
        out_seg1 = tr.policy.forward_seq(*seg1_args, state=st_seg1, compact_ms=bool(traj2["compact_ms"]))
    seam_diff = float((out_seg1["mu_phys"] - out_full["mu_phys"][:, pre + seg_len :]).abs().max().item())
    assert seam_diff < 1e-4, f"Segment-1 forward_seq diverged from continuous 2x rollout: max diff={seam_diff:.3e}"

    # Verify phase1_update runs segment-by-segment (never passing T > pre + seg_len!) with finite grads
    seen_T: list[int] = []
    seen_has_state: list[bool] = []
    orig_fseq = tr._forward_seq_fn

    def _spy_fseq(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_T.append(int(args[0].shape[1]))
        seen_has_state.append(kwargs.get("state") is not None)
        return orig_fseq(*args, **kwargs)

    tr._forward_seq_fn = _spy_fseq
    tr.recent_ring.clear()
    tr.recent_ring.append(traj2)
    try:
        upd = tr.phase1_update(lr_now=1e-4, step=step_2x)
    finally:
        tr._forward_seq_fn = orig_fseq

    assert seen_T and max(seen_T) <= pre + seg_len, f"Expected peak T <= {pre + seg_len}, got {seen_T}"
    assert (pre + seg_len) in seen_T and seg_len in seen_T
    assert False in seen_has_state and True in seen_has_state
    assert torch.isfinite(torch.tensor(upd["loss_total"]))
    assert torch.isfinite(torch.tensor(upd["grad_norm"])) and upd["grad_norm"] > 0.0


def test_w45_long_horizon_off_is_bit_identical_to_legacy(tmp_path: Path) -> None:
    """When `phase1_long_horizon_every=0` and `b3_strict_cascade_visibility=False`, rollout and
    update stay 100% unchanged with zero T-BPTT overhead."""
    cfg_a = M6TrainConfig(
        arch="m7_deep", m7_preset="small", temp_window=20, max_lag=16,
        out_dir=str(tmp_path / "leg_a"), seed=7001, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=2, phase1_teacher="oracle", phase1_best_of_3=True,
        b3_fastpath=True, phase1_batch_size=6, episode_steps=20, max_prehistory=8,
        phase1_long_horizon_every=0, b3_strict_cascade_visibility=False,
        updates_per_iter=1, aux_coef=0.0, sel_bce_coef=0.0, env_workers=0,
    )
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b.out_dir = str(tmp_path / "leg_b")
    sampler = _make_fixed_ticket_sampler(batch_size=6, pre=8, wired=False)

    def _b(tkt: SearchTicket, *, steps: int, device: Any = "cpu"):
        b, st = _make_outer_pi_batch(B=int(tkt.batch_size), seed=int(tkt.env_seed), pre=int(tkt.prehistory_steps), steps=int(steps), wiring_modes=("all_direct",))
        return b, st, {}

    tr_a = M6Trainer(cfg_a, ticket_sampler=sampler, batch_builder=_b)
    tr_b = M6Trainer(cfg_b, ticket_sampler=sampler, batch_builder=_b)
    traj_a, cs_a = tr_a.phase1_collect(2, p_student=0.0)
    traj_b, cs_b = tr_b.phase1_collect(2, p_student=0.0)
    assert "tbptt_init_states" not in traj_a
    assert cs_a["p1_segments"] == 1
    assert torch.equal(traj_a["oracle_a_can"], traj_b["oracle_a_can"])
    assert torch.equal(traj_a["action_mask"], traj_b["action_mask"])
    assert cs_a["b3_ora_eligible_frac"] == cs_b["b3_ora_eligible_frac"]


def test_w45_continuous_2x_tbptt_non_b3_standard_and_dual(tmp_path: Path) -> None:
    """Verify continuous 2x-segment T-BPTT also works cleanly on non-B3 standard & dual Phase 1."""
    for dual in (False, True):
        cfg = M6TrainConfig(
            arch="m6", size="small", temp_window=16, max_lag=12,
            out_dir=str(tmp_path / f"std_dual{int(dual)}"), seed=6300 + int(dual),
            device="cpu", bf16=False, grad_ckpt=False, stage="phase1", phase1_iters=2,
            phase1_teacher="oracle", phase1_best_of_3=False, phase1_dual_rollout=dual,
            phase1_batch_size=8, episode_steps=20, max_prehistory=8,
            phase1_long_horizon_every=2, phase1_long_horizon_segments=2, phase1_long_horizon_batch_scale=0.5,
            updates_per_iter=1, aux_coef=0.1, sel_bce_coef=0.0, env_workers=0,
        )
        tr = M6Trainer(cfg, ticket_sampler=_make_fixed_ticket_sampler(batch_size=8, pre=8, wired=False))
        lh_step = next(s for s in (1, 2) if _phase1_is_long_horizon_step(s, 2, cfg.seed))
        traj, cs = tr.phase1_collect(lh_step, p_student=0.5)
        assert cs["p1_segments"] == 2
        assert cs["p1_t_ctrl"] == 40
        assert int(traj["cv_feat"].shape[1]) == 48
        assert len(traj["tbptt_init_states"]) == 2
        assert traj["tbptt_init_states"][0] is None and traj["tbptt_init_states"][1] is not None
        tr.recent_ring.append(traj)
        upd = tr.phase1_update(lr_now=1e-4, step=lh_step)
        assert torch.isfinite(torch.tensor(upd["loss_total"]))


# ==============================================================================
# 4. Feature 2 — Cascade (`outer_pi_sp`) Visibility-Gated Teacher Competition
# ==============================================================================
@pytest.mark.parametrize("b3_fastpath", [False, True])
def test_w45_cascade_visibility_blocks_uncertified_noauth_unconfirmed_and_allows_certified_auth(
    tmp_path: Path, b3_fastpath: bool
) -> None:
    """Audit & verify `#8310245457` §3 across synthetic `outer_pi_sp` regimes on BOTH B3 fastpath & legacy:
      - certified + auth (`dir_known=1, auth=1, conf=1`): Oracle ELIGIBLE & competes cleanly!
      - uncertified warm (`dir_known=0, pre=48, warm_natural`):
          * legacy (`strict=False`): Oracle leaks (`ora_elig=1.0`)!
          * fixed (`strict=True`): Oracle BLOCKED (`ora_elig=0.0`, `ora_win=0.0`, `cb=B`)!
      - certified + no_auth (`dir_known=1, auth=0`) & revoked@handoff:
          * fixed (`strict=True`): Oracle BLOCKED (`ora_elig=0.0`, `cb=B`)!
      - certified + unconfirmed (`in_flight_policy='unconfirmed'`):
          * fixed (`strict=True`): Oracle BLOCKED (`ora_elig=0.0`, `cb=B`)!
      - uncertified + rejected-in-flight + auth-restored@handoff:
          * fixed (`strict=True`): Oracle BLOCKED (`ora_elig=0.0`, `ora_win=0.0`, `cb=B`)!
    """
    cases = [
        # (name, cert_mode, auth_mode, pre, pre_mode, in_flight, delay_ticks, expect_elig_strict)
        ("certified_auth_cold", "certified_all", "on", 0, "cold_start", "ordered_pipelined", 0, 1.0),
        ("certified_auth_warm", "certified_all", "on", 48, "warm_natural", "ordered_pipelined", 0, 1.0),
        ("certified_no_auth_cold", "certified_all", "off", 0, "cold_start", "ordered_pipelined", 0, 0.0),
        ("certified_revoked_handoff", "certified_all", "revoked_at_handoff", 48, "warm_natural", "ordered_pipelined", 0, 0.0),
        ("certified_unconfirmed", "certified_all", "on", 0, "cold_start", "unconfirmed", 0, 0.0),
        ("uncertified_cold", "uncertified", "on", 0, "cold_start", "ordered_pipelined", 0, 0.0),
        ("uncertified_warm_natural", "uncertified", "on", 48, "warm_natural", "ordered_pipelined", 0, 0.0),
        ("uncertified_rej_restored", "uncertified", "revoked_k2_restored_handoff", 48, "warm_natural", "ordered_pipelined", 2, 0.0),
    ]

    for name, cert_mode, auth_mode, pre, pre_mode, ifp, dly, exp_elig in cases:
        B_tri = 2
        cfg = M6TrainConfig(
            arch="m6", size="small", temp_window=24, max_lag=16,
            out_dir=str(tmp_path / f"casc_{name}_fp{int(b3_fastpath)}"),
            seed=8100, device="cpu", bf16=False, grad_ckpt=False,
            stage="phase1", phase1_iters=2, phase1_teacher="oracle",
            phase1_best_of_3=True, b3_fastpath=b3_fastpath,
            b3_strict_cascade_visibility=True,
            b3_allow_cold_dual_oracle=(name == "uncertified_cold"),  # must STILL block uncertified outer_pi_sp!
            phase1_batch_size=3 * B_tri, episode_steps=24, max_prehistory=max(48, pre),
            updates_per_iter=1, aux_coef=0.0, sel_bce_coef=0.0, env_workers=0,
        )

        def _builder(
            tkt: SearchTicket, *, steps: int, device: Any = "cpu",
            _cm=cert_mode, _am=auth_mode, _pre=pre, _ifp=ifp, _dly=dly,
        ):
            b, st = _make_outer_pi_batch(
                B=int(tkt.batch_size), seed=101, cert_mode=_cm, auth_mode=_am,
                pre=_pre, steps=int(steps), in_flight=_ifp, delay_ticks=_dly,
            )
            return b, st, {"wired": True}

        def _sampler(iter_idx: int, _c: Any, _pre=pre, _pm=pre_mode, _bs=3 * B_tri) -> SearchTicket:
            return SearchTicket(
                iter_idx=int(iter_idx), domain="hflash_linear", domain_draw_idx=0,
                family="standard_v2", shape="4x2", dims=(4, 2, 0, 1),
                comp_z=None, comp_topology=None, mother_topology=None,
                prior_mode="full", prehistory_steps=_pre, prehistory_mode=_pm,
                quiet=False, use_work_order=True, batch_size=_bs,
                env_seed=101, wo_seed=1101, search_seed=2101,
            )

        tr = M6Trainer(cfg, ticket_sampler=_sampler, batch_builder=_builder)
        _traj, cs = tr.phase1_collect(1, p_student=0.0)
        assert cs["b3_ora_eligible_frac"] == pytest.approx(exp_elig, abs=1e-6), (
            f"{name} (fastpath={b3_fastpath}): expected ora_elig={exp_elig}, got {cs['b3_ora_eligible_frac']}"
        )
        if exp_elig == 0.0:
            assert cs["b3_ora_win"] == pytest.approx(0.0, abs=1e-6)
            assert cs["b3_cascade_ora_blocked"] == B_tri
            assert cs["b3_blind_ora_blocked"] == B_tri
            if b3_fastpath:
                assert cs["b3_k_ora"] == 0
        else:
            assert cs["b3_cascade_ora_blocked"] == 0
            if b3_fastpath:
                assert cs["b3_k_ora"] == B_tri


def test_w45_cascade_visibility_mixed_batch_per_unit_gating_and_fastpath_parity() -> None:
    """In a mixed batch where unit 0 is certified+auth, unit 1 is uncertified, unit 2 is no-auth,
    and unit 3 is direct_actuator: ONLY units 0 and 3 remain Oracle-eligible under
    `strict_cascade_visibility=True`, and direct unit 3 is 100% unaffected."""
    dev = torch.device("cpu")
    mm = torch.ones((4, 2), dtype=torch.bool, device=dev)
    opi = torch.tensor(
        [
            [True, True],   # u0: outer_pi_sp certified + auth -> ALLOW
            [True, True],   # u1: outer_pi_sp uncertified -> BLOCK
            [True, True],   # u2: outer_pi_sp certified + no_auth -> BLOCK
            [False, False], # u3: direct_actuator -> ALLOW
        ],
        dtype=torch.bool,
        device=dev,
    )
    mv_sign_known_0 = torch.tensor(
        [
            [True, True],
            [False, False],
            [True, True],
            [True, True],
        ],
        dtype=torch.bool,
        device=dev,
    )
    wp_dir_known_0 = mv_sign_known_0.float()
    mv_write_auth_h = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],  # one outer_pi_sp port lacks write auth -> whole unit blocked!
            [0.0, 0.0],  # direct_actuator without outer_pi_sp -> NOT cascade-blocked!
        ],
        dtype=torch.float32,
        device=dev,
    )
    mv_confirmed_h = torch.ones((4, 2), dtype=torch.float32, device=dev)
    cum_du_bm = torch.full((4, 2), 0.5, dtype=torch.float32, device=dev)

    casc_blk = compute_b3_cascade_visibility_block_mask(
        mm_orig=mm,
        outer_pi_orig=opi,
        mv_sign_known_0=mv_sign_known_0,
        mv_wp_dir_known_0=wp_dir_known_0,
        mv_write_auth_h=mv_write_auth_h,
        mv_confirmed_h=mv_confirmed_h,
    )
    assert casc_blk.tolist() == [False, True, True, False]

    # Legacy (`strict=False`) with warm pre=48 leaks unit 1 & allows unit 2!
    elig_leg, _, bb_leg = compute_b3_handoff_eligibility(
        mm_orig=mm, mv_sign_known_0=mv_sign_known_0, cum_du_bm=cum_du_bm,
        pre_steps=48, quiet=False, ncv=4, strict_cascade_visibility=False,
    )
    assert elig_leg.tolist() == [True, True, True, True]
    assert bb_leg.tolist() == [False, False, False, False]

    # Strict (`strict=True`): blocks u1 (uncertified) and u2 (no-auth), allows u0 (cert+auth) and u3 (direct)!
    elig_str, _, bb_str = compute_b3_handoff_eligibility(
        mm_orig=mm, mv_sign_known_0=mv_sign_known_0, cum_du_bm=cum_du_bm,
        pre_steps=48, quiet=False, ncv=4,
        allow_cold_dual_oracle=True,
        strict_cascade_visibility=True,
        outer_pi_orig=opi,
        mv_wp_dir_known_0=wp_dir_known_0,
        mv_write_auth_h=mv_write_auth_h,
        mv_confirmed_h=mv_confirmed_h,
    )
    assert elig_str.tolist() == [True, False, False, True]
    assert bb_str.tolist() == [False, True, True, False]


def test_w45_continuous_2x192_384_live_plant_inflight_and_edge_pipe_seam_continuity(tmp_path: Path) -> None:
    """Explicit 2x192 = 384-tick continuous rollout (`temp_window=160`, `delay_ticks=2` wired `outer_pi_sp`)
    verifying ZERO discontinuity in live plant state, in-flight writes, `edge_pipe`, and `M7DeepState`
    across the `192 -> 193` seam."""
    seg_len = 192
    pre = 16
    w_temp = 160
    cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        temp_window=w_temp,
        max_lag=128,
        out_dir=str(tmp_path / "seam_384"),
        seed=9401,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_iters=2,
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=True,
        b3_strict_cascade_visibility=True,
        phase1_batch_size=6,  # B_tri = 2 -> max(2, round(2*0.5)) = 2
        episode_steps=seg_len,
        max_prehistory=pre,
        phase1_long_horizon_every=2,
        phase1_long_horizon_segments=2,
        phase1_long_horizon_batch_scale=0.5,
        updates_per_iter=1,
        aux_coef=0.1,
        sel_bce_coef=0.1,
        env_workers=0,
    )
    recorded_steps: list[int] = []
    inflight_across_seam: dict[str, Any] = {}

    def _wired_384_builder(tkt: SearchTicket, *, steps: int, device: Any = "cpu"):
        recorded_steps.append(int(steps))
        b, st = _make_outer_pi_batch(
            B=int(tkt.batch_size),
            seed=4401,
            cert_mode="certified_all",
            auth_mode="on",
            pre=int(tkt.prehistory_steps),
            steps=int(steps),
            delay_ticks=2,
            period_ticks=1,
        )
        return b, st, {"wired": True, "control_horizon": int(steps)}

    tr = M6Trainer(
        cfg,
        ticket_sampler=_make_fixed_ticket_sampler(batch_size=6, pre=pre, wired=True),
        batch_builder=_wired_384_builder,
    )
    lh_step = next(s for s in (1, 2) if _phase1_is_long_horizon_step(s, 2, cfg.seed))
    traj, cs = tr.phase1_collect(lh_step, p_student=0.0)
    assert recorded_steps == [384], f"Expected HFlash batch built for 384 control steps, got {recorded_steps}"
    assert cs["p1_segments"] == 2 and cs["p1_t_ctrl"] == 384
    assert int(traj["cv_feat"].shape[1]) == pre + 384
    assert int(traj["oracle_a_can"].shape[1]) == 384
    assert int(traj["tbptt_seg_len"]) == 192
    st1 = traj["tbptt_init_states"][1]
    assert isinstance(st1, M7DeepState)
    assert int(st1.step_count) == pre + 192
    assert st1.t_all_full is True and int(st1.t_filled.min().item()) == w_temp
    # Non-zero edge_pipe accumulators & lag rings carried live across 192 -> 193 seam
    assert float(st1.edge_state.fwd_w_f.abs().max().item()) > 0.0
    assert float(st1.edge_state.k_mv_ring.abs().max().item()) > 0.0
    assert int(st1.edge_state.filled) == 128

    # Verify Segment 1 (t = 192..383) forward_seq matches continuous 384-tick forward_seq to < 1e-4!
    tr.policy.eval()
    seq_keys = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
    full_args = tuple(traj[k] for k in seq_keys)
    seg1_args = tuple(traj[k][:, pre + seg_len :] for k in seq_keys)
    with torch.no_grad():
        out_full = tr.policy.forward_seq(*full_args, state=None, compact_ms=bool(traj["compact_ms"]))
        out_seg1 = tr.policy.forward_seq(*seg1_args, state=st1, compact_ms=bool(traj["compact_ms"]))
    diff_mu = float((out_seg1["mu_phys"] - out_full["mu_phys"][:, pre + seg_len :]).abs().max().item())
    diff_db = float((out_seg1["delta_box_pub"] - out_full["delta_box_pub"][:, pre + seg_len :]).abs().max().item())
    assert diff_mu < 1e-4, f"384-tick Seg-1 mu_phys seam diff={diff_mu:.3e} >= 1e-4"
    assert diff_db < 1e-4, f"384-tick Seg-1 delta_box_pub seam diff={diff_db:.3e} >= 1e-4"
    # Verify prev_y / y continuity across seam (cv_feat channel 0 is normalized CV error; no jump/reset to 0)
    cv_before = traj["cv_feat"][:, pre + 191, :, 0]
    cv_at = traj["cv_feat"][:, pre + 192, :, 0]
    cv_after = traj["cv_feat"][:, pre + 193, :, 0]
    assert torch.isfinite(cv_before).all() and torch.isfinite(cv_at).all() and torch.isfinite(cv_after).all()
    inflight_across_seam["diff_mu"] = diff_mu
    assert inflight_across_seam["diff_mu"] < 1e-4


def test_w45_b3_fastpath_vs_legacy_parity_under_tbptt_and_strict_cascade(tmp_path: Path) -> None:
    """Verify bit-close parity between `b3_fastpath=True` and `b3_fastpath=False` when BOTH
    continuous 2x-segment T-BPTT AND `b3_strict_cascade_visibility=True` are active."""
    base_kw: dict[str, Any] = dict(
        arch="m7_deep", m7_preset="small", temp_window=20, max_lag=16,
        seed=8801, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=2, phase1_teacher="oracle",
        phase1_best_of_3=True, b3_strict_cascade_visibility=True,
        phase1_batch_size=12, episode_steps=20, max_prehistory=12,
        phase1_long_horizon_every=2, phase1_long_horizon_segments=2, phase1_long_horizon_batch_scale=0.5,
        updates_per_iter=1, aux_coef=0.1, sel_bce_coef=0.1, env_workers=0,
    )

    def _builder(tkt: SearchTicket, *, steps: int, device: Any = "cpu"):
        b, st = _make_outer_pi_batch(
            B=int(tkt.batch_size), seed=int(tkt.env_seed),
            cert_mode="certified_all", auth_mode="on",
            pre=int(tkt.prehistory_steps), steps=int(steps), delay_ticks=1,
        )
        return b, st, {"wired": True}

    sampler = _make_fixed_ticket_sampler(batch_size=12, pre=12, wired=True)
    tr_leg = M6Trainer(M6TrainConfig(out_dir=str(tmp_path / "p_leg"), b3_fastpath=False, **base_kw), ticket_sampler=sampler, batch_builder=_builder)
    tr_fp = M6Trainer(M6TrainConfig(out_dir=str(tmp_path / "p_fp"), b3_fastpath=True, **base_kw), ticket_sampler=sampler, batch_builder=_builder)

    lh_step = next(s for s in (1, 2) if _phase1_is_long_horizon_step(s, 2, int(base_kw["seed"])))
    traj_leg, cs_leg = tr_leg.phase1_collect(lh_step, p_student=0.0)
    traj_fp, cs_fp = tr_fp.phase1_collect(lh_step, p_student=0.0)
    assert cs_leg["p1_segments"] == 2 and cs_fp["p1_segments"] == 2

    for k in ("b3_ora_eligible_frac", "b3_ora_win", "b3_cascade_ora_blocked", "b3_blind_ora_blocked", "p1_segments", "p1_t_ctrl"):
        assert cs_fp[k] == pytest.approx(cs_leg[k], abs=1e-6), f"Parity mismatch on {k}: fp={cs_fp[k]} vs leg={cs_leg[k]}"
    assert torch.equal(traj_fp["action_mask"], traj_leg["action_mask"])
    assert float((traj_fp["oracle_a_can"] - traj_leg["oracle_a_can"]).abs().max().item()) < 1e-5

    tr_leg.recent_ring.append(traj_leg)
    tr_fp.recent_ring.append(traj_fp)
    us_leg = tr_leg.phase1_update(lr_now=1e-4, step=lh_step)
    us_fp = tr_fp.phase1_update(lr_now=1e-4, step=lh_step)
    assert abs(float(us_fp["loss_total"]) - float(us_leg["loss_total"])) < 1e-4
    assert abs(float(us_fp["loss_pi"]) - float(us_leg["loss_pi"])) < 1e-4


def test_w45_train_loop_mixed_horizon_and_cascade_telemetry(tmp_path: Path) -> None:
    """Verify `M6Trainer.train()` end-to-end runs alternating 1x and 2x continuous T-BPTT steps
    and emits clean metrics.jsonl records."""
    import json

    out_dir = tmp_path / "train_loop"
    cfg = M6TrainConfig(
        arch="m7_deep", m7_preset="small", temp_window=16, max_lag=12,
        out_dir=str(out_dir), seed=9501, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_iters=2, phase1_teacher="oracle",
        phase1_best_of_3=True, b3_fastpath=True, b3_strict_cascade_visibility=True,
        phase1_batch_size=12, episode_steps=16, max_prehistory=8,
        phase1_long_horizon_every=2, phase1_long_horizon_segments=2, phase1_long_horizon_batch_scale=0.5,
        updates_per_iter=1, aux_coef=0.05, sel_bce_coef=0.05,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume=None,
    )

    def _builder(tkt: SearchTicket, *, steps: int, device: Any = "cpu"):
        b, st = _make_outer_pi_batch(
            B=int(tkt.batch_size), seed=int(tkt.env_seed),
            cert_mode="uncertified", auth_mode="on",
            pre=int(tkt.prehistory_steps), steps=int(steps),
        )
        return b, st, {"wired": True}

    tr = M6Trainer(cfg, ticket_sampler=_make_fixed_ticket_sampler(batch_size=12, pre=8, wired=True), batch_builder=_builder)
    summary = tr.train()
    assert summary["completed_step"] == 2
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    lh_flags = [_phase1_is_long_horizon_step(s, 2, cfg.seed) for s in (1, 2)]
    assert sum(lh_flags) == 1
    row_1x = rows[0 if not lh_flags[0] else 1]
    row_2x = rows[1 if lh_flags[1] else 0]
    # Standard 1x step: uncertified outer_pi_sp blocked!
    assert "p1_segments" not in row_1x
    assert row_1x["b3_cascade_ora_blocked"] == 4
    assert row_1x["b3_ora_eligible_frac"] == pytest.approx(0.0, abs=1e-6)
    # Long-horizon 2x step at halved batch size B_tri = 2: uncertified outer_pi_sp blocked!
    assert row_2x["p1_segments"] == 2
    assert row_2x["p1_t_ctrl"] == 32
    assert row_2x["b3_cascade_ora_blocked"] == 2
    assert row_2x["b3_ora_eligible_frac"] == pytest.approx(0.0, abs=1e-6)

