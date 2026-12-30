"""Regression tests for P0 M.6 Trainer WCL, Dual-Rollout, Blind-Leak & Phase 2 RL fixes.

Covers all 6 forensic-audit bugs + operational fixes:
  - H2: False-Hold (`0.0`) supervision on untrusted `direct_actuator` / `built_in_sp` ports
        under `--omni-wcl-whole-unit` (both dual and non-dual Phase 1).
  - H3: Cold-start blind wired `WCL-Oracle` zero-excitation privileged-sign leak (causal PRBS
        probe on cold-start blind `wcl_bm` ports + strict `cum_du` realized-excitation gate).
  - H4: Zero-mask `stu_dagger` rows on `outer_pi_u` units under `--phase1-dual-rollout
        --omni-wcl-whole-unit` (per-unit `dagger_eligible` filtering).
  - H5: Phase 2 RLOO (`_compute_rloo_returns_and_advantages`) & M.7 Base-Contrastive RLOO
        (`compute_base_contrastive_rloo_advantages`) post-trip dead-sibling baseline poisoning.
  - H6: Phase 2 AAC `compute_gae_advantages` dead-state critic leakage (exact `0.0` shift).
  - 6A/6B/6C: Non-dual `am_denom` quiet-weight normalization (with `BLIND_WEIGHT` intact),
              Phase 1 `init_from` `aux_heads` warm-start, and `run_m6_dev_eval` GPU index preservation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m6.dual_rollout import DualRolloutSelection, compute_dual_outcomes_and_weights
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from aio.m6.privileged import compute_gae_advantages, symlog
import aio.m6.trainer as m6_tr
from aio.m6.trainer import (
    BLIND_START,
    BLIND_WEIGHT,
    M6TrainConfig,
    M6Trainer,
    _compute_rloo_returns_and_advantages,
    run_m6_dev_eval,
)
from aio.m7.trainer import compute_base_contrastive_rloo_advantages
from hflash.core.types import L_FAIL
from tests.test_m6_omni_wcl_outer_pi import (
    _build_hetero_wired_8u,
    _build_mixed_wired_4u,
    _tiny_omni,
    _wired_ticket,
)
from tests.test_m6_trainer import _fast_linear_ticket


def _base_p1_cfg(out_dir: Path, **overrides: Any) -> M6TrainConfig:
    kw: dict[str, Any] = dict(
        size="small",
        out_dir=str(out_dir),
        seed=8801,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        aux_coef=0.10,
        exec_noise_std=0.0,
        exec_noise_prob=0.0,
        phase1_iters=1,
        phase1_batch_size=8,
        episode_steps=8,
        max_prehistory=40,
        updates_per_iter=1,
        update_micro_batch=8,
        oracle_horizon=24,
        eval_every=0,
        full_eval_steps=(),
        save_every=0,
        env_workers=0,
        resume="",
    )
    kw.update(overrides)
    return M6TrainConfig(**kw)


# ==============================================================================
# H2: Untrusted direct_actuator / built_in_sp ports masked OUT under whole-unit WCL
# ==============================================================================
@pytest.mark.parametrize("dual", [False, True])
def test_h2_omni_wcl_whole_unit_untrusted_direct_masked_out_not_false_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dual: bool
) -> None:
    """Under `--omni-wcl-whole-unit`, untrusted `direct_actuator`/`built_in_sp` ports (stuck or
    valve-stem lagging) MUST be masked OUT (`action_mask=False`) rather than falsely supervised to
    Hold `0.0`, while untrusted `outer_pi_sp` ports KEEP intentional `0.0` Hold supervision!
    """
    omni = _tiny_omni(9001)

    def _build_stuck_direct_and_builtin(tkt: Any, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        wb, st, meta = _build_hetero_wired_8u(tkt, steps=steps, device=device, stick_direct_mv2_u0=True)
        # Also mark u1 MV 2 (built_in_sp) stuck so BOTH direct_actuator (u0) and built_in_sp (u1) have tr_step=False!
        assert wb.faults is not None
        wb.faults.active[1, 0] = True
        wb.faults.kind[1, 0] = wb.faults.kind[0, 0]
        wb.faults.mv_mask[1, 0, 2] = True
        if int(tkt.batch_size) < 8:
            idx = torch.arange(int(tkt.batch_size), dtype=torch.long)
            return wb.select_units(idx), st.select_units(idx), meta
        return wb, st, meta

    if dual:
        orig_sel = m6_tr.compute_dual_outcomes_and_weights

        def _force_tea_win(cs: torch.Tensor, ct: torch.Tensor, ts: torch.Tensor, tt: torch.Tensor, **kw: Any) -> DualRolloutSelection:
            return orig_sel(
                torch.full_like(cs, 10.0), torch.full_like(ct, 2.0),
                torch.zeros_like(ts), torch.zeros_like(tt), **kw,
            )

        monkeypatch.setattr(m6_tr, "compute_dual_outcomes_and_weights", _force_tea_win)

    # For dual=True, phase1_batch_size=16 -> B_dual=8 so all 8 hetero units appear in Teacher rows!
    bsz = 16 if dual else 8
    cfg = _base_p1_cfg(
        tmp_path / f"h2_dual_{dual}",
        phase1_batch_size=bsz,
        update_micro_batch=8,
        max_prehistory=40,
        episode_steps=6,
        omni_wcl_whole_unit=True,
        omni_wcl_tanh_cap=0.0,
        phase1_dual_rollout=dual,
        aux_coef=0.0,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=c.batch_size),
        batch_builder=_build_stuck_direct_and_builtin,
        phase1_teacher_policy=omni,
    )
    traj, _ = tr.phase1_collect(1, p_student=0.0)

    # Locate Teacher rows for u0..u3 (mixed outer_pi_u units):
    # - In non-dual: rows 0, 1, 2, 3 directly.
    # - In dual with H4 fix: u0..u3 are outer_pi_u (dagger_eligible=False), so each emits ONLY its Teacher row -> rows 0, 1, 2, 3!
    am = traj["action_mask"]
    ora = traj["oracle_a_can"]
    opi = traj["outer_pi_bm"]
    assert bool(opi[:4, 0].all().item()) and bool(opi[:4, 1].all().item()) and not bool(opi[:4, 2].any().item())

    # 1. u0 MV 2 (stuck direct_actuator) & u1 MV 2 (stuck built_in_sp): MUST be masked OUT (no false-hold supervision!)
    assert not bool(am[0, :, 2].any().item()), "Untrusted direct_actuator MV 2 MUST be masked OUT (no false-hold!)"
    assert not bool(am[1, :, 2].any().item()), "Untrusted built_in_sp MV 2 MUST be masked OUT (no false-hold!)"
    assert float(ora[:2, :, 2].abs().max().item()) == 0.0

    # 2. Untrusted outer_pi_sp MV 1 (u0..u3, stiction): MUST KEEP intentional 0.0 Hold supervision!
    assert bool(am[:4, :, 1].all().item()), "Untrusted outer_pi_sp MV 1 MUST retain intentional Hold supervision"
    assert float(ora[:4, :, 1].abs().max().item()) == 0.0

    # 3. Trusted outer_pi_sp MV 0 & trusted direct/built_in_sp MV 2 (u2, u3): stay active with non-zero targets!
    assert bool(am[:4, :, 0].all().item()) and float(ora[:4, :, 0].abs().max().item()) > 0.1
    assert bool(am[2:4, :, 2].all().item()) and float(ora[2:4, :, 2].abs().max().item()) > 0.1

    # 4. Also verify normal valve-stem lag (|u - xv| > 0.5 * slew, no fault!) masks built_in_sp MV 2 OUT at t=0!
    def _build_lagging_u1(tkt: Any, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        wb, st, meta = _build_hetero_wired_8u(tkt, steps=steps, device=device)
        st = st.clone()
        slew_u1_m2 = float(wb.c["slew"][1, 2].item())
        st.xv[1, 2] = (st.u[1, 2] - 2.0 * slew_u1_m2).clamp(0.0, 1.0)
        return wb, st, meta

    tr_lag = M6Trainer(
        _base_p1_cfg(
            tmp_path / f"h2_lag_{dual}",
            phase1_batch_size=bsz,
            update_micro_batch=8,
            max_prehistory=0,
            episode_steps=4,
            omni_wcl_whole_unit=True,
            omni_wcl_tanh_cap=0.0,
            phase1_dual_rollout=dual,
            aux_coef=0.0,
        ),
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=0, prior_mode="full", batch_size=c.batch_size),
        batch_builder=_build_lagging_u1,
        phase1_teacher_policy=omni,
    )
    traj_lag, _ = tr_lag.phase1_collect(1, p_student=0.0)
    assert not bool(traj_lag["action_mask"][1, 0, 2].item()), "Stem-lagging built_in_sp MV 2 at t=0 MUST be masked OUT!"
    assert bool(traj_lag["action_mask"][3, 0, 2].item()), "Non-lagging built_in_sp MV 2 at t=0 MUST stay active!"


# ==============================================================================
# H3: Cold-start blind wired WCL-Oracle PRBS probe + strict zero-excitation gate
# ==============================================================================
@pytest.mark.parametrize("dual,all_wcl", [(False, True), (True, True), (True, False)])
def test_h3_cold_start_blind_wired_wcl_runs_prbs_and_gates_unexcited_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dual: bool, all_wcl: bool
) -> None:
    """Verify BOTH halves of H3:
      A. Cold-start blind (`prior_mode="none", pre=0`, `episode_steps=46`): WCL-Oracle executes
         genuine causal PRBS on `wcl_bm` ports for `k=0..39` (with `action_mask=False`), then
         legitimately unlocks supervision at `k=40..45` once `cum_du > tol`.
      B. Zero-excitation blind (`prior_mode="none", pre=40, prehistory_mode="zero"`, `k=40..47`):
         because ZERO actuation occurred during `0..39`, WCL-Oracle supervises ZERO privileged-sign
         targets (`action_mask == False`, `oracle_a_can == 0.0`, `exec == 0.0` on all `wcl_bm` ports)!
    """
    omni = _tiny_omni(9002)

    def _build_batch(tkt: Any, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        if all_wcl:
            wb, st, meta = _build_mixed_wired_4u(tkt, steps=steps, device=device)
            idx = torch.arange(int(tkt.batch_size), dtype=torch.long) % wb.n
            return wb.select_units(idx), st.select_units(idx), meta
        wb, st, meta = _build_hetero_wired_8u(tkt, steps=steps, device=device)
        if int(tkt.batch_size) == 4:
            # 2 outer_pi_u + 2 non-outer_pi_u
            idx = torch.tensor([0, 1, 4, 5], dtype=torch.long)
            return wb.select_units(idx), st.select_units(idx), meta
        return wb, st, meta

    if dual:
        orig_sel = m6_tr.compute_dual_outcomes_and_weights

        def _force_tea_win(cs: torch.Tensor, ct: torch.Tensor, ts: torch.Tensor, tt: torch.Tensor, **kw: Any) -> DualRolloutSelection:
            return orig_sel(
                torch.full_like(cs, 10.0), torch.full_like(ct, 2.0),
                torch.zeros_like(ts), torch.zeros_like(tt), **kw,
            )

        monkeypatch.setattr(m6_tr, "compute_dual_outcomes_and_weights", _force_tea_win)

    # --- Part A: Cold-start blind (pre=0, episode_steps=46 -> k=0..45) ---
    orig_hstep = m6_tr.hflash_step
    exec_pre40: list[torch.Tensor] = []

    def _spy_step_a(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        if k < BLIND_START:
            exec_pre40.append(a.detach().to(torch.float32).clone())
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(m6_tr, "hflash_step", _spy_step_a)
    bsz_a = 8 if dual else 4
    cfg_a = _base_p1_cfg(
        tmp_path / f"h3a_{dual}_{all_wcl}",
        phase1_batch_size=bsz_a,
        update_micro_batch=4,
        max_prehistory=0,
        episode_steps=46,
        omni_wcl_whole_unit=True,
        omni_wcl_tanh_cap=0.0,
        phase1_dual_rollout=dual,
        aux_coef=0.0,
        oracle_horizon=16,
    )
    tr_a = M6Trainer(
        cfg_a,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=0, prior_mode="none", batch_size=c.batch_size),
        batch_builder=_build_batch,
        phase1_teacher_policy=omni,
    )
    traj_a, _ = tr_a.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)

    assert len(exec_pre40) == BLIND_START
    # For dual + all_wcl: pre-handoff rows are B_dual (not yet forked); for dual + mixed: Teacher rows are 1::2; for non-dual: all rows.
    if dual and (not all_wcl):
        tea_exec_pre40 = torch.stack([e[1::2] for e in exec_pre40], dim=1)  # (B_dual=4, 40, 3)
        wcl_rows_a = slice(0, 2)  # units 0, 1 are outer_pi_u
    elif all_wcl:
        tea_exec_pre40 = torch.stack(exec_pre40, dim=1)
        wcl_rows_a = slice(None)
    else:
        tea_exec_pre40 = torch.stack(exec_pre40, dim=1)
        wcl_rows_a = slice(0, 2)

    cum_du_pre40 = tea_exec_pre40[wcl_rows_a].abs().sum(dim=1)  # (n_wcl, M)
    assert float(cum_du_pre40[:, 0].min().item()) > 1.0, "Cold-start blind WCL outer_pi_sp MV 0 MUST receive PRBS excitation!"
    assert float(cum_du_pre40[:, 2].min().item()) > 1.0, "Cold-start blind WCL direct/built_in_sp MV 2 MUST receive PRBS excitation!"

    # Pre-BLIND_START supervision stays strictly masked False & 0.0 on WCL units
    opi_u_rows = traj_a["outer_pi_bm"].any(dim=-1)
    assert bool(opi_u_rows.any().item())
    assert not bool(traj_a["action_mask"][opi_u_rows, :BLIND_START].any().item())
    assert float(traj_a["oracle_a_can"][opi_u_rows, :BLIND_START].abs().max().item()) == 0.0
    # Post-BLIND_START legitimately unlocks on genuinely excited trusted ports (MV 0 and MV 2)!
    assert bool(traj_a["action_mask"][opi_u_rows, BLIND_START:, 0].any().item())
    assert bool(traj_a["action_mask"][opi_u_rows, BLIND_START:, 2].any().item())

    # --- Part B: Zero-excitation blind (pre=40, prehistory_mode="zero", k=40..47) -> ZERO Art. 3 leak! ---
    exec_post40: list[torch.Tensor] = []

    def _spy_step_b(b: Any, st: Any, a: torch.Tensor, k: int, **kw: Any) -> tuple[Any, Any]:
        if k >= BLIND_START:
            exec_post40.append(a.detach().to(torch.float32).clone())
        return orig_hstep(b, st, a, k, **kw)

    monkeypatch.setattr(m6_tr, "hflash_step", _spy_step_b)
    cfg_b = _base_p1_cfg(
        tmp_path / f"h3b_{dual}_{all_wcl}",
        phase1_batch_size=bsz_a,
        update_micro_batch=4,
        max_prehistory=40,
        episode_steps=8,
        omni_wcl_whole_unit=True,
        omni_wcl_tanh_cap=0.0,
        phase1_dual_rollout=dual,
        aux_coef=0.0,
        oracle_horizon=16,
    )
    tr_b = M6Trainer(
        cfg_b,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, prior_mode="none", batch_size=c.batch_size),
        batch_builder=_build_batch,
        phase1_teacher_policy=omni,
    )
    traj_b, _ = tr_b.phase1_collect(1, p_student=0.0)
    monkeypatch.setattr(m6_tr, "hflash_step", orig_hstep)

    opi_u_b = traj_b["outer_pi_bm"].any(dim=-1)
    assert bool(opi_u_b.any().item())
    # ZERO privileged-sign targets supervised on unexcited WCL units!
    assert not bool(traj_b["action_mask"][opi_u_b].any().item()), (
        "Art. 3 violation: unexcited blind WCL unit MUST have ZERO active action_mask ticks!"
    )
    assert float(traj_b["oracle_a_can"][opi_u_b].abs().max().item()) == 0.0, (
        "Art. 3 violation: unexcited blind WCL unit MUST have exact 0.0 oracle_a_can!"
    )
    # Executed teacher actions on unexcited WCL units MUST also stay exact 0.0 (no self-bootstrapping!)
    ex_b = torch.stack(exec_post40, dim=1)
    tea_ex_b = ex_b[1::2] if dual else ex_b
    tea_wcl_b = tea_ex_b if all_wcl else tea_ex_b[:2]
    assert float(tea_wcl_b.abs().max().item()) == 0.0, "Unexcited blind WCL teacher MUST NOT execute privileged moves!"


# ==============================================================================
# H4: Zero-mask `stu_dagger` rows eliminated on `outer_pi_u` units in dual rollout
# ==============================================================================
def test_h4_dual_rollout_dagger_eligible_eliminates_zero_mask_wcl_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `dagger_eligible` unit math AND end-to-end mixed wired batch under
    `--phase1-dual-rollout --omni-wcl-whole-unit`: ZERO rows with `unit_w > 0 & action_mask.sum() == 0`!
    """
    # 1. Direct `compute_dual_outcomes_and_weights` test with `dagger_eligible`
    cs = torch.full((4, 4), 10.0)
    ct = torch.full((4, 4), 2.0)
    ts = torch.zeros(4, dtype=torch.bool)
    tt = torch.zeros(4, dtype=torch.bool)
    elig = torch.tensor([False, False, True, True], dtype=torch.bool)

    sel = compute_dual_outcomes_and_weights(
        cs, ct, ts, tt, w_min=0.15, w_max=3.0, dagger_mult=0.50, use_omni=True, dagger_eligible=elig
    )
    # Units 0, 1: ONLY T[0]=1, T[1]=3 (NO stu_dagger 0, 2!); Units 2, 3: BOTH S_dag & T (4, 5, 6, 7)
    assert sel.keep_rows.tolist() == [1, 3, 4, 5, 6, 7]
    assert sel.is_stu_dagger.tolist() == [False, False, True, False, True, False]
    assert sel.telemetry["dual_b_out"] == 6
    w_t = 0.15 + (3.0 - 0.15) * 0.8
    exp_w = torch.tensor([w_t, w_t, 0.5 * w_t, w_t, 0.5 * w_t, w_t], dtype=torch.float32)
    assert torch.allclose(sel.unit_w, exp_w, atol=1e-6)
    assert sel.telemetry["dual_mean_unit_w"] == pytest.approx(float(exp_w.mean().item()), rel=1e-6)

    with pytest.raises(ValueError, match="dagger_eligible"):
        compute_dual_outcomes_and_weights(cs, ct, ts, tt, dagger_eligible=torch.ones(3, dtype=torch.bool))

    # 2. End-to-end mixed wired batch (4 outer_pi_u + 4 non-outer_pi_u) with Teacher-Win forced on ALL units
    orig_sel = m6_tr.compute_dual_outcomes_and_weights

    def _force_tea_win(c_s: torch.Tensor, c_t: torch.Tensor, t_s: torch.Tensor, t_t: torch.Tensor, **kw: Any) -> DualRolloutSelection:
        return orig_sel(
            torch.full_like(c_s, 10.0), torch.full_like(c_t, 2.0),
            torch.zeros_like(t_s), torch.zeros_like(t_t), **kw,
        )

    monkeypatch.setattr(m6_tr, "compute_dual_outcomes_and_weights", _force_tea_win)
    omni = _tiny_omni(9004)
    cfg = _base_p1_cfg(
        tmp_path / "h4_mixed_dual",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        phase1_batch_size=16,  # B_dual = 8 (4 outer_pi_u + 4 non-outer_pi_u)
        update_micro_batch=8,
        episode_steps=6,
        omni_wcl_whole_unit=True,
        omni_wcl_tanh_cap=0.0,
        phase1_dual_rollout=True,
        aux_coef=0.15,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, c: _wired_ticket(prehistory_steps=40, prior_mode="full", batch_size=c.batch_size),
        batch_builder=_build_hetero_wired_8u,
        phase1_teacher_policy=omni,
    )
    traj, tel = tr.phase1_collect(1, p_student=0.0)

    # 4 outer_pi_u units emit 4 Teacher rows ONLY + 4 non-outer_pi_u units emit 8 rows (4 S_dag + 4 T) = 12 rows!
    assert tel["dual_b_out"] == 12
    assert int(traj["unit_w"].shape[0]) == 12
    row_am_sums = traj["action_mask"].float().sum(dim=(1, 2))
    zero_mask_pos_w = (traj["unit_w"] > 0.0) & (row_am_sums == 0.0)
    assert not bool(zero_mask_pos_w.any().item()), (
        f"Found zero-mask rows with unit_w > 0: unit_w={traj['unit_w']}, am_sums={row_am_sums}"
    )
    assert traj["regret_score"] == pytest.approx(tel["dual_mean_unit_w"], rel=1e-6)
    tr.recent_ring.append(traj)
    upd = tr.phase1_update(1e-4)
    assert math.isfinite(upd["loss_total"]) and math.isfinite(upd["grad_norm"])


# ==============================================================================
# H5: Alive-only RLOO baseline & std in M.6 Phase 2 and M.7 Base-Contrastive RLOO
# ==============================================================================
def test_h5_phase2_rloo_and_m7_alive_only_no_dead_sibling_poisoning() -> None:
    """Verify exact forensic-proof scenario: Fork 0 trips at t=20; surviving Forks 1,2,3 (costs 1,2,4)
    keep full operational contrast & zero mean bias at t=50 (no dead-sibling baseline poisoning!),
    while tripping Fork 0 STILL receives full negative return advantage at t <= 20!
    """
    G, H, gamma = 4, 100, 0.99
    costs = torch.zeros((G, H), dtype=torch.float32)
    costs[0, :20] = 1.0
    costs[0, 20:] = float(L_FAIL)
    costs[1, :] = 1.0
    costs[2, :] = 2.0
    costs[3, :] = 4.0

    alive = torch.ones((G, H), dtype=torch.bool)
    alive[0, 21:] = False  # Fork 0 was alive entering t=20 (tripped during t=20), dead for t >= 21

    # 1. M.6 `_compute_rloo_returns_and_advantages`
    _, adv = _compute_rloo_returns_and_advantages(costs, alive, G=G, gamma=gamma)
    # Reference: pure 3-fork healthy group [1.0, 2.0, 4.0]
    _, adv_healthy3 = _compute_rloo_returns_and_advantages(costs[1:, :], torch.ones((3, H), dtype=torch.bool), G=3, gamma=gamma)

    # Post-trip t=50: dead Fork 0 has adv==0, surviving Forks 1,2,3 match 3-fork healthy group EXACTLY!
    assert float(adv[0, 50].item()) == 0.0
    assert torch.allclose(adv[1:, 50], adv_healthy3[:, 50], atol=1e-5, rtol=1e-5)
    assert float(adv[1:, 50].sum().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(adv[1, 50].item()) > 1.0, "Best surviving fork MUST have strongly positive advantage"
    assert float(adv[3, 50].item()) < -1.0, "Worst surviving fork MUST have strongly negative advantage (not +0.76!)"
    assert float((adv[1, 50] - adv[3, 50]).item()) > 3.0, "Full operational contrast MUST be preserved"

    # Pre-trip & trip tick (t <= 20): Fork 0 WAS alive and pays full post-trip penalty -> strongly negative adv!
    assert float(adv[0, 20].item()) < -1.0
    assert float(adv[0, 0].item()) < -1.0
    assert bool((adv[1:, 20] > 0.0).all().item())

    # Lone survivor (3 of 4 forks dead at t=80): clean 0.0 advantage (no NaN/Inf/poisoning)
    alive_lone = alive.clone()
    alive_lone[1, 60:] = False
    alive_lone[2, 60:] = False
    _, adv_lone = _compute_rloo_returns_and_advantages(costs, alive_lone, G=G, gamma=gamma)
    assert torch.isfinite(adv_lone).all()
    assert float(adv_lone[:, 80].abs().max().item()) == 0.0

    # 2. M.7 `compute_base_contrastive_rloo_advantages` (both `blend` and `union`)
    for mode in ("blend", "union"):
        # 2a. Base (branch 0) alive (cost 1.5), M.7 fork 1 trips at t=20, M.7 forks 2,3,4 alive (costs 1,2,4)
        c_m7 = torch.zeros((1 + G, H), dtype=torch.float32)
        c_m7[0, :] = 1.5
        c_m7[1, :20] = 1.0
        c_m7[1, 20:] = float(L_FAIL)
        c_m7[2, :] = 1.0
        c_m7[3, :] = 2.0
        c_m7[4, :] = 4.0
        al_m7 = torch.ones((1 + G, H), dtype=torch.bool)
        al_m7[1, 21:] = False

        _, adv_m7, _ = compute_base_contrastive_rloo_advantages(c_m7, al_m7, G=G, gamma=gamma, mode=mode)
        # Reference with only the 3 surviving M.7 forks + alive Base
        c_ref = torch.cat((c_m7[0:1], c_m7[2:]), dim=0)
        _, adv_m7_ref, _ = compute_base_contrastive_rloo_advantages(
            c_ref, torch.ones((1 + 3, H), dtype=torch.bool), G=3, gamma=gamma, mode=mode
        )
        assert float(adv_m7[0, 50].item()) == 0.0, f"[{mode}] dead M.7 fork must have 0 adv"
        assert torch.allclose(adv_m7[1:, 50], adv_m7_ref[:, 50], atol=1e-5, rtol=1e-5), f"[{mode}] dead M.7 sibling poisoned survivors!"
        assert float(adv_m7[1, 50].item()) > 0.5 and float(adv_m7[3, 50].item()) < -1.0
        assert float(adv_m7[0, 20].item()) < -1.0, f"[{mode}] tripping M.7 fork must get negative adv at t_trip"

        # 2b. Base (branch 0) trips at t=20, M.7 forks 1,2,3 survive (costs 1,2,4)
        c_bdead = torch.zeros((1 + 3, H), dtype=torch.float32)
        c_bdead[0, :20] = 1.0
        c_bdead[0, 20:] = float(L_FAIL)
        c_bdead[1, :] = 1.0
        c_bdead[2, :] = 2.0
        c_bdead[3, :] = 4.0
        al_bdead = torch.ones((1 + 3, H), dtype=torch.bool)
        al_bdead[0, 21:] = False
        _, adv_bd, _ = compute_base_contrastive_rloo_advantages(c_bdead, al_bdead, G=3, gamma=gamma, mode=mode)
        # At t=50, dead Base is excluded -> surviving M.7 forks have zero-mean pure alive LOO contrast!
        assert float(adv_bd[:, 50].sum().item()) == pytest.approx(0.0, abs=1e-5)
        assert float(adv_bd[0, 50].item()) > 1.0 and float(adv_bd[2, 50].item()) < -1.0
        # At t <= 20, all surviving M.7 forks beat tripping Base -> all positive!
        assert bool((adv_bd[:, 20] > 0.5).all().item())

        # 2c. Lone survivor in M.7 (Base + 2 of 3 M.7 forks dead at t=80) -> exact 0.0 adv
        al_lone_m7 = al_bdead.clone()
        al_lone_m7[1, 60:] = False
        al_lone_m7[2, 60:] = False
        _, adv_lm7, _ = compute_base_contrastive_rloo_advantages(c_bdead, al_lone_m7, G=3, gamma=gamma, mode=mode)
        assert torch.isfinite(adv_lm7).all()
        assert float(adv_lm7[:, 80].abs().max().item()) == 0.0


# ==============================================================================
# H6: Phase 2 AAC `compute_gae_advantages` zero dead-state critic leakage
# ==============================================================================
def test_h6_compute_gae_advantages_zero_dead_state_critic_leakage() -> None:
    """Shifting unsupervised OOD dead-tick critic predictions `V(s_dead)` by `+550` (and `+1e5`)
    MUST produce EXACT `0.0` shift on all live `ret_real`, `ret_sym_target`, and `adv_norm`,
    and preserve exact unattenuated absorbing return at the trip tick!
    """
    H, gamma, lam = 60, 0.99, 0.95
    t_trip = 20
    costs = torch.zeros((2, H), dtype=torch.float32)
    costs[0, :t_trip] = 1.5
    costs[0, t_trip:] = float(L_FAIL)
    costs[1, :] = 2.0

    alive_pre = torch.ones((2, H), dtype=torch.bool)
    alive_pre[0, t_trip + 1 :] = False
    alive_end = torch.tensor([False, True], dtype=torch.bool)

    v_a = torch.full((2, H), -50.0, dtype=torch.float32)
    vb_a = torch.tensor([-50.0, -40.0], dtype=torch.float32)

    v_b = v_a.clone()
    v_b[0, t_trip + 1 :] = 500.0  # +550 OOD shift on dead ticks ONLY!
    vb_b = torch.tensor([500.0, -40.0], dtype=torch.float32)

    v_c = v_a.clone()
    v_c[0, t_trip + 1 :] = 1.0e5  # extreme OOD shift on dead ticks ONLY!
    vb_c = torch.tensor([1.0e5, -40.0], dtype=torch.float32)

    rs_a, adv_a, rr_a = compute_gae_advantages(costs, alive_pre, symlog(v_a), symlog(vb_a), alive_end=alive_end, gamma=gamma, gae_lambda=lam)
    rs_b, adv_b, rr_b = compute_gae_advantages(costs, alive_pre, symlog(v_b), symlog(vb_b), alive_end=alive_end, gamma=gamma, gae_lambda=lam)
    rs_c, adv_c, rr_c = compute_gae_advantages(costs, alive_pre, symlog(v_c), symlog(vb_c), alive_end=alive_end, gamma=gamma, gae_lambda=lam)

    # EXACT 0.0 shift on live AND dead ret_real, ret_sym, and adv_norm!
    assert float((rr_a - rr_b)[alive_pre].abs().max().item()) == 0.0
    assert float((rr_a - rr_c)[alive_pre].abs().max().item()) == 0.0
    assert float((rs_a - rs_b).abs().max().item()) == 0.0
    assert float((adv_a - adv_b).abs().max().item()) == 0.0
    assert float((adv_a - adv_c).abs().max().item()) == 0.0
    assert float(adv_a[0, t_trip + 1 :].abs().max().item()) == 0.0

    # Exact absorbing return at trip tick `t_trip=20` (no `(1-lambda)` attenuation of trip penalty!)
    n_dead_steps = H - t_trip  # 40 steps paying L_FAIL=500
    exp_trip_ret = -float(L_FAIL) * (1.0 - (gamma ** n_dead_steps)) / (1.0 - gamma)
    assert float(rr_a[0, t_trip].item()) == pytest.approx(exp_trip_ret, rel=1e-5)

    # Scale invariance under 100x rescaling still holds even with a tripping row!
    _, adv_100x, _ = compute_gae_advantages(
        costs * 100.0, alive_pre, symlog(v_a * 100.0), symlog(vb_a * 100.0),
        alive_end=alive_end, gamma=gamma, gae_lambda=lam,
    )
    assert torch.allclose(adv_a, adv_100x, atol=1e-4)


# ==============================================================================
# 6A: Non-dual `am_denom` quiet-weight normalization + `BLIND_WEIGHT` preservation
# ==============================================================================
def test_non_dual_am_denom_quiet_invariance_and_blind_weight_preserved(tmp_path: Path) -> None:
    """Non-dual `phase1_update` eliminates `2.43x` quiet LR inflation on pure-quiet batches,
    computes exact weighted averages on mixed quiet/active batches, and preserves `BLIND_WEIGHT=0.5`.
    """
    tr_base = M6Trainer(
        _base_p1_cfg(
            tmp_path / "nd_base",
            phase1_teacher="oracle",
            phase1_batch_size=2,
            update_micro_batch=2,
            max_prehistory=0,
            aux_coef=0.0,
            phase1_quiet_weight=1.0,
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    traj0, _ = tr_base.phase1_collect(1, p_student=0.0)
    traj_quiet = {
        **traj0,
        "oracle_a_can": torch.zeros_like(traj0["oracle_a_can"]),
        "action_mask": torch.ones_like(traj0["action_mask"], dtype=torch.bool),
        "dir_known": torch.ones_like(traj0["dir_known"], dtype=torch.bool),
    }

    def _run_qw(qw: float, traj_in: dict[str, Any]) -> tuple[float, float]:
        tr = M6Trainer(
            _base_p1_cfg(
                tmp_path / f"nd_qw_{qw}_{id(traj_in)}",
                phase1_teacher="oracle",
                phase1_batch_size=2,
                update_micro_batch=2,
                max_prehistory=0,
                aux_coef=0.0,
                phase1_quiet_weight=qw,
            ),
            ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
        )
        tr.policy.load_state_dict(tr_base.policy.state_dict(), strict=True)
        tr.recent_ring.append(traj_in)
        us = tr.phase1_update(lr_now=1e-4)
        return float(us["loss_pi"]), float(us["grad_norm"])

    l1, g1 = _run_qw(1.0, traj_quiet)
    l243, g243 = _run_qw(2.43, traj_quiet)
    l5, g5 = _run_qw(5.0, traj_quiet)
    assert l1 > 0.0 and g1 > 0.0
    assert l243 == pytest.approx(l1, rel=1e-6, abs=1e-7)
    assert l5 == pytest.approx(l1, rel=1e-6, abs=1e-7)
    assert g243 == pytest.approx(g1, rel=1e-5, abs=1e-6)
    assert g5 == pytest.approx(g1, rel=1e-5, abs=1e-6)

    # Pure-blind batch STILL scales by BLIND_WEIGHT = 0.5!
    traj_blind = {**traj_quiet, "dir_known": torch.zeros_like(traj_quiet["dir_known"], dtype=torch.bool)}
    lb, _ = _run_qw(2.43, traj_blind)
    assert lb == pytest.approx(BLIND_WEIGHT * l243, rel=1e-5)


# ==============================================================================
# 6B: Phase 1 `init_from` `aux_heads` warm-start & graceful deploy `actor.pt` skip
# ==============================================================================
def test_phase1_init_from_warmstarts_aux_heads_and_skips_deploy_actor(tmp_path: Path) -> None:
    """Phase 1 `--init-from last.pt` loads matching `aux_heads_state_dict` (including `_orig_mod.`
    and partial/extra keys), while `--init-from actor.pt` (no aux heads) skips cleanly.
    """
    src_dir = tmp_path / "src"
    tr_src = M6Trainer(
        _base_p1_cfg(src_dir, phase1_teacher="oracle", phase1_batch_size=2, update_micro_batch=2, aux_coef=0.25),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    assert tr_src.aux_heads is not None
    with torch.no_grad():
        for p in tr_src.aux_heads.parameters():
            p.fill_(0.31415)
        for p in tr_src.ema_policy.parameters():
            p.mul_(0.77)
    tr_src.save_checkpoint(1)

    # 1. Warm-start Phase 1 from `last.pt` -> BOTH ema_policy AND aux_heads restored!
    tr_ws = M6Trainer(
        _base_p1_cfg(
            tmp_path / "ws_last",
            phase1_teacher="oracle",
            phase1_batch_size=2,
            update_micro_batch=2,
            aux_coef=0.25,
            init_from=str(src_dir / "last.pt"),
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    assert tr_ws.aux_heads is not None
    for k, v in tr_src.aux_heads.state_dict().items():
        assert torch.equal(tr_ws.aux_heads.state_dict()[k], v), f"aux_heads key {k} was NOT warm-started!"
    for k, v in tr_src.ema_policy.state_dict().items():
        assert torch.equal(tr_ws.policy.state_dict()[k], v)
        assert torch.equal(tr_ws.ema_policy.state_dict()[k], v)

    # 2. Compiled `_orig_mod.` prefix + stray extra key in `aux_heads_state_dict` loads matching keys cleanly
    ck_mod = torch.load(src_dir / "last.pt", map_location="cpu", weights_only=False)
    ck_mod["aux_heads_state_dict"] = {
        **{f"_orig_mod.{k}": v for k, v in ck_mod["aux_heads_state_dict"].items()},
        "legacy_unused_head.weight": torch.zeros(3, 3),
    }
    mod_p = tmp_path / "last_compiled_extra.pt"
    torch.save(ck_mod, mod_p)
    tr_mod = M6Trainer(
        _base_p1_cfg(
            tmp_path / "ws_mod",
            phase1_teacher="oracle",
            phase1_batch_size=2,
            update_micro_batch=2,
            aux_coef=0.25,
            init_from=str(mod_p),
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    assert tr_mod.aux_heads is not None
    for k, v in tr_src.aux_heads.state_dict().items():
        assert torch.equal(tr_mod.aux_heads.state_dict()[k], v)

    # 3. Warm-start Phase 1 from deploy `actor.pt` (no `aux_heads_state_dict`) -> succeeds cleanly!
    actor_p = tmp_path / "deploy_actor.pt"
    save_deploy_checkpoint(tr_src.ema_policy, actor_p, checkpoint_step=1)
    tr_act = M6Trainer(
        _base_p1_cfg(
            tmp_path / "ws_actor",
            phase1_teacher="oracle",
            phase1_batch_size=2,
            update_micro_batch=2,
            aux_coef=0.25,
            init_from=str(actor_p),
        ),
        ticket_sampler=lambda i, _c: _fast_linear_ticket(i, prior_mode="full", prehistory_steps=0, batch_size=2),
    )
    assert tr_act.aux_heads is not None
    for k, v in tr_src.ema_policy.state_dict().items():
        assert torch.equal(tr_act.policy.state_dict()[k], v)


# ==============================================================================
# 6C: `run_m6_dev_eval` preserves GPU device index (`cuda:1`, `cuda:2`, ...)
# ==============================================================================
def test_run_m6_dev_eval_preserves_gpu_device_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_m6_dev_eval` MUST preserve explicit CUDA device indices (`cuda:1`, `cuda:2`) instead
    of truncating `torch.device(device).type` to `"cuda"` (which moves eval onto `cuda:0`).
    """
    seen: list[tuple[str, str]] = []

    class _FakeCtl:
        def __init__(self, pol: Any, *, device: str, units: str) -> None:
            seen.append(("ctl", str(device)))

    def _fake_diag(ctl: Any, **kw: Any) -> dict[str, Any]:
        seen.append(("diag", str(kw["device"])))
        return {
            "suites": {
                "s1": {
                    "windows": {
                        "full": {"slot": "full", "mean_loss": 1.0, "in_band_pct": 90.0, "safe_pct": 100.0}
                    }
                }
            }
        }

    monkeypatch.setattr(m6_tr, "AIOM6PublicController", _FakeCtl)
    monkeypatch.setattr(m6_tr, "run_dev_720_diagnostic", _fake_diag)
    monkeypatch.setattr(m6_tr, "score_dev_report_0_100", lambda _r: {"bench_score": 50.0, "suite_bench_scores": {"s1": 50.0}})
    monkeypatch.setattr(m6_tr, "_extract_unit_losses_payload", lambda _r: {})

    pol = M6Policy(M6Config(d_ch=32, d_edge=16, n_layers=1, n_heads=2)).eval()
    for dev_in, exp_str in (("cuda:1", "cuda:1"), (torch.device("cuda", 2), "cuda:2"), ("cpu", "cpu"), ("meta", "cpu")):
        seen.clear()
        res = run_m6_dev_eval(pol, suites=("s1",), steps=8, device=dev_in)
        assert res["bench_score"] == pytest.approx(50.0)
        assert seen == [("ctl", exp_str), ("diag", exp_str)], f"Expected {exp_str!r}, got {seen}"
