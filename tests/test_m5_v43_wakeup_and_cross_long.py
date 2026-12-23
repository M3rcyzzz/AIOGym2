"""M.5 V4.3 PR-5 Verification Suite: Symmetric Hold-to-Act Wakeup (`Branch W`),
Tier-0 `dy_innov` Guard, Cross-Combination Priority Long-Horizon Allocation, and
Hold-Window Split Auto-Print.

Gates covered:
  - Gate 6:  Synthetic Hold-to-Act Wakeup + Coexistence Proof (pure-neural 1-pass `step_act`,
             `max(|mu_p|) < 0.01` on calm Branch P, decisive right-sign wakeup `> +0.35` / `< -0.35`
             at `tau_s=2` on Branch W with bit-exact prefix parity `max_abs_diff == 0.0`, AND
             clean coexistence with Branch R active persist-vs-reverse in ONE joint policy!).
  - Gate W1: Real-Hflash bit-determinism, zero future-segment leakage, zero caller mutation,
             and `SearchReplayItem.is_wakeup_branch` property.
  - Gate W2: `tau_s = 2` bit-exact pre-shock parity (`rev_obs_v2[0] == chunk_obs_v2[0]`,
             `max_abs_diff == 0.0`) + causal post-shock visibility at `tau_s = 2`.
  - Gate W3: Art. 3 blind POMDP lock (`wakeup_trigger_frac == 0.0` on unresolved belief entropy).
  - Gate W4: Hflash decides (canonical `3*tol` shock wins `> 0.5`, sub-deadband `0.1*tol` stays
             `hold_full`), plus sparse direction & disjoint Branch R + Branch W merge.
  - Gate W5: `long_delay_rhp` respects `H_no_prune_u` barrier (`h_no_prune_u > 48` -> full `h_roll_u`).
  - Gate W6: Tier-0 `dy_innov` guard refuses to downgrade an incipient ramp (`dy >= 0.10`) to `K_calm=4`.
  - Gate W7: Issue #591 Comment #15 cross-long ticket simulation (200 draws + 200-step stream pool),
             `--v43-flagship` CLI preset & backward compatibility, and Part 4 `full_720` HoldSplit auto-print.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import HOLD_WINDOW_SPLIT_SUITES, load_hold_pre32_mask
from aio.m4.obs_v2 import (
    CV_IDX,
    F_CV_V2,
    F_MV_V2,
    MV_IDX,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
    stack_obs_v2_steps,
)
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    _SEARCH_LINEAR_FAMILY_DECK,
    _effective_long_stream_prob,
    sample_search_ticket,
)
from aio.m5_search.fork_search import (
    SHOCK_AUTH_FLIP,
    SHOCK_CLIP_OR_SLIP,
    SHOCK_KIND_NAMES,
    SHOCK_SP_REV,
    SHOCK_WAKE_SP_STEP,
    SHOCK_WAKE_Y_STEP,
    SHOCK_Y_STEP,
    SearchConfig,
    _compute_tier0_calm_mask,
    _generate_wakeup_counterfactual_branch,
    search_at_fork,
)
from aio.m5_search.horizon_adapt import compute_causal_delay_horizon
from aio.m5_search.policy_init import apply_safe_near_zero_action_init
from aio.m5_search.replay_reanalyze import SearchReplayItem
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import ProcessBatch, SimState
from hflash.plants import prior as PR
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


# ==============================================================================
# Shared Helpers (Strictly CPU, Zero GPU, Zero hflash/ edits)
# ==============================================================================
def _make_tiny_policy(*, seed: int = 4350, use_intent_memory: bool = True) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        use_temporal_transformer=True,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=use_intent_memory,
    )
    pol = M5Policy(cfg)
    apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


def _set_P_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.lay[key]
    batch.P[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _set_T_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.tlay[key]
    batch.T[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _make_clean_linear_batch(
    *,
    n: int = 6,
    dims: tuple[int, int, int, int] = (6, 3, 1, 1),
    dead: float = 2.0,
    p1r: float = -0.35,
    p2r: float = -0.5,
    c0r: float = 1.0,
    c1r: float = 0.0,
    sp_step: float = 0.0,
    gain: float = 1.6,
    seed: int = 4351,
    nseg: int = 1,
    dmax: int = 96,
) -> tuple[ProcessBatch, SimState]:
    """Build a deterministic, clean, exact-equilibrium linear Hflash batch on CPU."""
    ncv, nmv, _nd, _nq = dims
    b = PR.build(
        n,
        seed=seed,
        dims=dims,
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        dmax=dmax,
        permute_slots=False,
        quiet=True,
    )
    b.c["integ"][:, :] = 0.0
    b.c["lam"][:, :] = 0.0
    b.c["nlag"][:, :] = 0.0
    b.c["bandf"][:, :] = 0.04
    b.c["mvm"][:, :] = 1.0
    b.c["slew"][:, :] = 0.08
    b.c["rowm"][:, :] = 0.0
    b.c["rowm"][:, :nmv] = 1.0
    b.c["prc"][:, :] = 0.0
    b.c["prc"][:, :nmv] = 1.0
    b.c["trk"][:, :] = 0.0
    b.c["trk"][:, :nmv] = 1.0
    b.c["zon"][:, :] = 0.0
    b.c["dvr"][:, :] = 0.0
    b.c["rst"][:, :] = 0.0
    b.c["aa"].zero_()
    b.c["warp"].zero_()
    b.c["c_seat"].zero_()

    for fn in ("fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i"):
        _set_P_field(b, fn, torch.zeros((n, nseg, b.lay[fn][1] - b.lay[fn][0])))
    _set_P_field(b, "gam", torch.ones((n, nseg, b.lay["gam"][1] - b.lay["gam"][0])))
    _set_P_field(b, "dead", torch.full((n, nseg, b.lay["dead"][1] - b.lay["dead"][0]), float(dead)))
    _set_P_field(b, "p1r", torch.full((n, nseg, b.lay["p1r"][1] - b.lay["p1r"][0]), float(p1r)))
    _set_P_field(b, "p2r", torch.full((n, nseg, b.lay["p2r"][1] - b.lay["p2r"][0]), float(p2r)))
    _set_P_field(b, "c0r", torch.full((n, nseg, b.lay["c0r"][1] - b.lay["c0r"][0]), float(c0r)))
    _set_P_field(b, "c1r", torch.full((n, nseg, b.lay["c1r"][1] - b.lay["c1r"][0]), float(c1r)))
    _set_P_field(b, "tlag", torch.ones((n, nseg, b.lay["tlag"][1] - b.lay["tlag"][0])))

    ks, ke, ksh = b.lay["K"]
    K_mat = torch.zeros((n, nseg, *ksh), dtype=torch.float32)
    for m_i in range(nmv):
        K_mat[:, :, m_i, m_i] = float(gain)
    b.P[:, :, ks:ke] = K_mat.reshape(n, nseg, -1)
    # Keep public pairing (`link`) and prior sign (`psign`) strictly consistent with diagonal K_mat
    eye_cm = torch.zeros((n, ncv, nmv), dtype=torch.float32)
    for m_i in range(nmv):
        eye_cm[:, m_i, m_i] = 1.0
    if "link" in b.c:
        b.c["link"] = eye_cm.to(dtype=b.c["link"].dtype)
    if "psign" in b.c:
        b.c["psign"] = torch.full_like(b.c["psign"], 1.0 if gain >= 0.0 else -1.0)

    u0 = torch.full((n, nmv), 0.5, dtype=torch.float32)
    v0 = torch.full((n, ncv), 0.5, dtype=torch.float32)
    b.start["u"] = u0.clone()
    b.start["un"] = u0.clone()
    b.start["ue"] = u0.clone()
    b.start["v"] = v0.clone()
    b.start["tgt"] = v0.clone()
    d0 = b.params(torch.zeros((n,), dtype=torch.long))["dlev"]
    w0 = torch.cat((u0, d0), dim=1) if b.ndq > 0 else u0
    bias_eq = v0[:, None, :].expand(n, nseg, ncv) - (K_mat * w0[:, None, None, :]).sum(dim=-1)
    _set_P_field(b, "bias", bias_eq)
    b.c["bias"] = bias_eq[:, 0, :].clone()

    tgt_new = v0[:, None, :].expand(n, nseg, ncv).clone()
    tgt_new[:, :, :nmv] = 0.5 + float(sp_step)
    _set_T_field(b, "tgt", tgt_new)
    _set_T_field(b, "rtgt", tgt_new)
    if "lo" in b.tlay and "hi" in b.tlay:
        _set_T_field(b, "lo", torch.full((n, nseg, ncv), -1e6, dtype=torch.float32))
        _set_T_field(b, "hi", torch.full((n, nseg, ncv), 1e6, dtype=torch.float32))
    if "plo" in b.tlay and "phi" in b.tlay:
        _set_T_field(b, "plo", torch.full((n, nseg, ncv), -1e6, dtype=torch.float32))
        _set_T_field(b, "phi", torch.full((n, nseg, ncv), 1e6, dtype=torch.float32))
    _set_T_field(b, "cvw", torch.ones((n, nseg, ncv), dtype=torch.float32))
    _set_T_field(b, "ulo", torch.zeros((n, nseg, nmv), dtype=torch.float32))
    _set_T_field(b, "uhi", torch.ones((n, nseg, nmv), dtype=torch.float32))

    st = hflash_reset(b, calm=True)
    return b, st


def _make_synthetic_obs_step(
    *,
    err_val: float,
    dy_val: float,
    mv_req_val: float,
    du_acc_val: float,
    mv_sat_val: float = 0.0,
    ncv: int = 4,
    nmv: int = 2,
) -> ObsV2Step:
    cv_f = torch.zeros((1, ncv, F_CV_V2), dtype=torch.float32)
    cv_f[:, :, CV_IDX["err_eff"]] = err_val
    cv_f[:, :, CV_IDX["err_scale"]] = err_val
    cv_f[:, :, CV_IDX["dy_tol"]] = dy_val
    cv_f[:, :, CV_IDX["dy_scale"]] = dy_val
    cv_f[:, :, CV_IDX["cv_ok"]] = 1.0
    cv_f[:, :, CV_IDX["cv_mask"]] = 1.0
    cv_f[:, :, CV_IDX["cv_weight"]] = 1.0

    mv_f = torch.zeros((1, nmv, F_MV_V2), dtype=torch.float32)
    mv_f[:, :, MV_IDX["u_norm"]] = 0.5
    mv_f[:, :, MV_IDX["du_acc_sym"]] = du_acc_val
    mv_f[:, :, MV_IDX["mv_req"]] = mv_req_val
    mv_f[:, :, MV_IDX["slew_frac"]] = 0.1
    mv_f[:, :, MV_IDX["mv_headroom_lo"]] = 1.0
    mv_f[:, :, MV_IDX["mv_headroom_hi"]] = 0.0 if mv_sat_val > 0.5 else 1.0
    mv_f[:, :, MV_IDX["mv_near_rail"]] = abs(mv_sat_val)
    mv_f[:, :, MV_IDX["mv_sat"]] = mv_sat_val
    mv_f[:, :, MV_IDX["mv_ach_ok"]] = 1.0
    mv_f[:, :, MV_IDX["mv_auth"]] = 1.0
    mv_f[:, :, MV_IDX["mv_mask"]] = 1.0

    return ObsV2Step(
        cv_feat=cv_f,
        mv_feat=mv_f,
        dy_innov=torch.full((1, ncv), dy_val, dtype=torch.float32),
        d2y_innov=torch.zeros((1, ncv), dtype=torch.float32),
        du_innov=torch.full((1, nmv), du_acc_val, dtype=torch.float32),
        cv_mask=torch.ones((1, ncv), dtype=torch.float32),
        mv_mask=torch.ones((1, nmv), dtype=torch.float32),
        is_dv=torch.zeros((1, ncv), dtype=torch.float32),
        is_flat=torch.zeros((1, ncv), dtype=torch.float32),
        err_eff=torch.full((1, ncv), err_val, dtype=torch.float32),
        viol_lo=torch.zeros((1, ncv), dtype=torch.float32),
        viol_hi=torch.zeros((1, ncv), dtype=torch.float32),
        log_stiff=torch.zeros((1, ncv), dtype=torch.float32),
        cv_weight=torch.ones((1, ncv), dtype=torch.float32),
        mv_auth=torch.ones((1, nmv), dtype=torch.float32),
    )


# ==============================================================================
# Gate 6: Synthetic Hold-to-Act Wakeup + Branch R Coexistence Proof
# ==============================================================================
def test_gate_6_synthetic_hold_to_act_wakeup_and_coexistence_proof(tmp_path: Path) -> None:
    """Core PR-5 Proof: train ONE single pure-neural `M5Policy(use_intent_memory=True)` on
    joint paired Branch W (calm Hold -> wakeup at tau_s=2) + Branch R (active push-brake ->
    reverse at tau_s=2), and verify in strict 1-forward-pass/tick deploy mode (`step_act`):
      1. Calm Branch P stays near-zero (`max(|mu_p|) < 0.01`).
      2. Branch W wakes up decisively in the exact right sign (`> +0.35` / `< -0.35`) at `tau_s=2`
         with BIT-EXACT prefix parity (`max_abs_diff == 0.0` for `tau < 2` and `intent_h`).
      3. Branch R coexists cleanly in the EXACT SAME policy (active Branch P sustains `cos > 0.85`
         and active Branch R flips sign immediately at `tau_s=2`)!
    """
    assert SHOCK_WAKE_Y_STEP == 4
    assert SHOCK_WAKE_SP_STEP == 5
    assert SHOCK_KIND_NAMES == (
        "y_step",
        "clip_or_slip",
        "auth_flip",
        "sp_rev",
        "wake_y_step",
        "wake_sp_step",
    )

    ncv, nmv = 4, 2
    prior_pos = torch.zeros((ncv, nmv, 3), dtype=torch.float32)
    prior_pos[:, :, 0] = 1.0
    prior_pos[:, :, 1] = 1.0
    prior_pos[:, :, 2] = 1.0

    def _build_wakeup_pair(
        sgn: float,
        shock_kind: int,
    ) -> tuple[SearchReplayItem, list[ObsV2Step], list[ObsV2Step], torch.Tensor]:
        prefix_steps = [
            _make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
            for _ in range(4)
        ]
        obs_t0 = _make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
        p_actions = torch.zeros((5, nmv), dtype=torch.float32)
        p_tail = [
            _make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
            for _ in range(4)
        ]

        # Branch W: tau=1 is BIT-IDENTICAL to calm Branch P; at tau_s=2 sudden shock arrives!
        w_plan = torch.tensor([0.65, 0.50, 0.25], dtype=torch.float32) * sgn
        w_actions = w_plan[:, None].expand(3, nmv).clone()
        obs_w_1 = copy.deepcopy(p_tail[0])
        obs_w_2 = _make_synthetic_obs_step(
            err_val=2.2 * sgn,
            dy_val=-1.6 * sgn,
            mv_req_val=0.0,
            du_acc_val=0.0,
            ncv=ncv,
            nmv=nmv,
        )
        obs_w_3 = _make_synthetic_obs_step(
            err_val=1.4 * sgn,
            dy_val=0.4 * sgn,
            mv_req_val=float(w_plan[0]),
            du_acc_val=float(w_plan[0]),
            ncv=ncv,
            nmv=nmv,
        )
        obs_w_4 = _make_synthetic_obs_step(
            err_val=0.5 * sgn,
            dy_val=0.3 * sgn,
            mv_req_val=float(w_plan[1]),
            du_acc_val=float(w_plan[1]),
            ncv=ncv,
            nmv=nmv,
        )
        w_tail = [obs_w_1, obs_w_2, obs_w_3, obs_w_4]

        item = SearchReplayItem(
            obs_prefix=prefix_steps,
            obs_v2_at_fork=obs_t0,
            prefix_exec_actions=torch.zeros((0, nmv)),
            prefix_true_obs_y=torch.zeros((0, ncv)),
            prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
            prior=prior_pos.clone(),
            dt=1.0,
            auth_mask=torch.ones((nmv,), dtype=torch.bool),
            cand_actions_t0=torch.stack((torch.zeros(nmv), torch.zeros(nmv)), dim=0),
            cand_weights=torch.tensor([0.0, 1.0], dtype=torch.float32),
            sample_confidence=1.0,
            target_value=0.05,
            elite_macro=torch.zeros((4, nmv), dtype=torch.float32),
            orig_q=0.5,
            best_q=0.05,
            improvement_over_orig=0.45,
            chunk_obs_v2=stack_obs_v2_steps(p_tail, dim=1),
            chunk_actions=p_actions,
            chunk_auth_mask=torch.ones((5, nmv), dtype=torch.bool),
            chunk_value_targets=torch.full((5,), 0.05, dtype=torch.float32),
            chunk_valid_mask=torch.ones((5,), dtype=torch.bool),
            chunk_len=5,
            rev_obs_v2=stack_obs_v2_steps(w_tail, dim=1),
            rev_actions=w_actions,
            rev_auth_mask=torch.ones((3, nmv), dtype=torch.bool),
            rev_shock_tau=2,
            rev_shock_kind=shock_kind,
            rev_confidence=1.0,
        )
        assert item.has_revise_branch is True
        assert item.is_wakeup_branch is True
        return item, prefix_steps + [obs_t0] + p_tail, prefix_steps + [obs_t0] + w_tail, w_actions

    def _build_active_revise_pair(
        sgn: float,
    ) -> tuple[SearchReplayItem, list[ObsV2Step], list[ObsV2Step], torch.Tensor, torch.Tensor]:
        prefix_steps = [
            _make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
            for _ in range(4)
        ]
        p_plan = torch.tensor([0.70, 0.60, 0.40, -0.35, 0.0], dtype=torch.float32) * sgn
        p_actions = p_plan[:, None].expand(5, nmv).clone()
        obs_t0 = _make_synthetic_obs_step(err_val=1.5 * sgn, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
        p_tail = [
            _make_synthetic_obs_step(err_val=1.4 * sgn, dy_val=0.05 * sgn, mv_req_val=float(p_plan[0]), du_acc_val=float(p_plan[0]), ncv=ncv, nmv=nmv),
            _make_synthetic_obs_step(err_val=1.2 * sgn, dy_val=0.10 * sgn, mv_req_val=float(p_plan[1]), du_acc_val=float(p_plan[1]), ncv=ncv, nmv=nmv),
            _make_synthetic_obs_step(err_val=0.6 * sgn, dy_val=0.25 * sgn, mv_req_val=float(p_plan[2]), du_acc_val=float(p_plan[2]), ncv=ncv, nmv=nmv),
            _make_synthetic_obs_step(err_val=0.05 * sgn, dy_val=0.10 * sgn, mv_req_val=float(p_plan[3]), du_acc_val=float(p_plan[3]), ncv=ncv, nmv=nmv),
        ]
        r_plan = torch.tensor([-0.70, -0.45, 0.0], dtype=torch.float32) * sgn
        r_actions = r_plan[:, None].expand(3, nmv).clone()
        r_tail = [
            copy.deepcopy(p_tail[0]),
            _make_synthetic_obs_step(err_val=-1.8 * sgn, dy_val=-1.2 * sgn, mv_req_val=float(p_plan[1]), du_acc_val=0.10 * float(p_plan[1]), mv_sat_val=float(sgn), ncv=ncv, nmv=nmv),
            _make_synthetic_obs_step(err_val=-1.0 * sgn, dy_val=0.4 * sgn, mv_req_val=float(r_plan[0]), du_acc_val=float(r_plan[0]), ncv=ncv, nmv=nmv),
            _make_synthetic_obs_step(err_val=-0.1 * sgn, dy_val=0.2 * sgn, mv_req_val=float(r_plan[1]), du_acc_val=float(r_plan[1]), ncv=ncv, nmv=nmv),
        ]
        item = SearchReplayItem(
            obs_prefix=prefix_steps,
            obs_v2_at_fork=obs_t0,
            prefix_exec_actions=torch.zeros((0, nmv)),
            prefix_true_obs_y=torch.zeros((0, ncv)),
            prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
            prior=prior_pos.clone(),
            dt=1.0,
            auth_mask=torch.ones((nmv,), dtype=torch.bool),
            cand_actions_t0=torch.stack((torch.zeros(nmv), p_actions[0]), dim=0),
            cand_weights=torch.tensor([0.0, 1.0], dtype=torch.float32),
            sample_confidence=1.0,
            target_value=1.0,
            elite_macro=p_actions[:4].clone(),
            orig_q=10.0,
            best_q=1.0,
            improvement_over_orig=9.0,
            chunk_obs_v2=stack_obs_v2_steps(p_tail, dim=1),
            chunk_actions=p_actions,
            chunk_auth_mask=torch.ones((5, nmv), dtype=torch.bool),
            chunk_value_targets=torch.ones((5,), dtype=torch.float32),
            chunk_valid_mask=torch.ones((5,), dtype=torch.bool),
            chunk_len=5,
            rev_obs_v2=stack_obs_v2_steps(r_tail, dim=1),
            rev_actions=r_actions,
            rev_auth_mask=torch.ones((3, nmv), dtype=torch.bool),
            rev_shock_tau=2,
            rev_shock_kind=SHOCK_Y_STEP,
            rev_confidence=1.0,
        )
        assert item.has_revise_branch is True
        assert item.is_wakeup_branch is False
        return item, prefix_steps + [obs_t0] + p_tail, prefix_steps + [obs_t0] + r_tail, p_actions, r_actions

    item_w_pos, seq_wp_pos, seq_ww_pos, _tgt_w_pos = _build_wakeup_pair(+1.0, SHOCK_WAKE_Y_STEP)
    item_w_neg, seq_wp_neg, seq_ww_neg, _tgt_w_neg = _build_wakeup_pair(-1.0, SHOCK_WAKE_SP_STEP)
    item_r_pos, seq_rp_pos, seq_rr_pos, tgt_rp_pos, _tgt_rr_pos = _build_active_revise_pair(+1.0)
    item_r_neg, seq_rp_neg, seq_rr_neg, tgt_rp_neg, _tgt_rr_neg = _build_active_revise_pair(-1.0)
    joint_batch = [item_w_pos, item_w_neg, item_r_pos, item_r_neg]

    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "gate6_wakeup_coexist"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        use_intent_memory=True,
        persist_revise_distill=True,
        lambda_revise=0.50,
        w_val=0.0,
        beta_ema=0.0,
        lr=3e-3,
        huber_beta=0.02,
        safe_init_gain=3e-6,
        device="cpu",
        bf16=False,
        seed=4355,
    )
    eng = M5SearchDistillEngine(cfg)

    last_stats: dict[str, float] = {}
    for _step in range(85):
        last_stats = eng.distill_update(joint_batch, step_optimizer=True)

    assert last_stats["revise_frac"] == pytest.approx(1.0)
    assert last_stats["wakeup_frac"] == pytest.approx(0.5)
    assert math.isfinite(last_stats["loss_pi_wakeup"]) and last_stats["loss_pi_wakeup"] >= 0.0
    assert last_stats["loss_pi_wakeup"] <= last_stats["loss_pi_revise"] + 1e-9

    def _eval_deploy(policy: M5Policy, obs_list: list[ObsV2Step]) -> tuple[torch.Tensor, M5State, M5State]:
        policy.eval()
        st = policy.init_state(1, ncv, nmv, device="cpu")
        pr_1 = prior_pos.unsqueeze(0)
        dt_1 = torch.ones((1,), dtype=torch.float32)
        mus: list[torch.Tensor] = []
        st0: Any = None
        st1: Any = None
        with torch.no_grad():
            for ti, obs_s in enumerate(obs_list):
                mu_t, _ls_t, st = policy.step_act(obs_s, pr_1, dt_1, st)
                if ti >= 4:
                    mus.append(mu_t[0].float().clone())
                if ti == 4:
                    st0 = st.clone()
                elif ti == 5:
                    st1 = st.clone()
        return torch.stack(mus, dim=0), st0, st1

    # 1. Branch W (Hold -> Wakeup at tau_s=2)
    mu_wp_pos, st0_wp_p, st1_wp_p = _eval_deploy(eng.wrapper.policy, seq_wp_pos)
    mu_ww_pos, st0_ww_p, st1_ww_p = _eval_deploy(eng.wrapper.policy, seq_ww_pos)
    mu_wp_neg, st0_wp_n, st1_wp_n = _eval_deploy(eng.wrapper.policy, seq_wp_neg)
    mu_ww_neg, st0_ww_n, st1_ww_n = _eval_deploy(eng.wrapper.policy, seq_ww_neg)

    calm_max_abs = max(float(mu_wp_pos.abs().max().item()), float(mu_wp_neg.abs().max().item()))
    prefix_diff = max(
        float((mu_ww_pos[:2] - mu_wp_pos[:2]).abs().max().item()),
        float((mu_ww_neg[:2] - mu_wp_neg[:2]).abs().max().item()),
        float((st0_ww_p.intent_h - st0_wp_p.intent_h).abs().max().item()),  # type: ignore[operator]
        float((st1_ww_p.intent_h - st1_wp_p.intent_h).abs().max().item()),  # type: ignore[operator]
        float((st0_ww_n.intent_h - st0_wp_n.intent_h).abs().max().item()),  # type: ignore[operator]
        float((st1_ww_n.intent_h - st1_wp_n.intent_h).abs().max().item()),  # type: ignore[operator]
    )
    wake_pos_t2 = float(mu_ww_pos[2].mean().item())
    wake_neg_t2 = float(mu_ww_neg[2].mean().item())

    assert calm_max_abs < 0.01, f"Expected calm Branch P max(|mu_p|) < 0.01, got {calm_max_abs:.5f}"
    assert prefix_diff == 0.0, f"Expected bit-exact prefix parity max_abs_diff == 0.0, got {prefix_diff}"
    assert wake_pos_t2 > 0.35, f"Expected Branch W (+1) wakeup > +0.35 at tau_s=2, got {wake_pos_t2:+.4f}"
    assert wake_neg_t2 < -0.35, f"Expected Branch W (-1) wakeup < -0.35 at tau_s=2, got {wake_neg_t2:+.4f}"

    # 2. Coexistence with active Branch R (Persist vs Reverse in SAME joint policy!)
    mu_rp_pos, _, _ = _eval_deploy(eng.wrapper.policy, seq_rp_pos)
    mu_rr_pos, _, _ = _eval_deploy(eng.wrapper.policy, seq_rr_pos)
    mu_rp_neg, _, _ = _eval_deploy(eng.wrapper.policy, seq_rp_neg)
    mu_rr_neg, _, _ = _eval_deploy(eng.wrapper.policy, seq_rr_neg)

    cos_rp_pos = float(F.cosine_similarity(mu_rp_pos[:4].reshape(1, -1), tgt_rp_pos[:4].reshape(1, -1)).item())
    cos_rp_neg = float(F.cosine_similarity(mu_rp_neg[:4].reshape(1, -1), tgt_rp_neg[:4].reshape(1, -1)).item())
    assert cos_rp_pos > 0.85, f"Active Branch P (+1) cos={cos_rp_pos:.4f} <= 0.85"
    assert cos_rp_neg > 0.85, f"Active Branch P (-1) cos={cos_rp_neg:.4f} <= 0.85"
    assert float(mu_rp_pos[2].mean().item()) > 0.15 and float(mu_rr_pos[2].mean().item()) < -0.25
    assert float(mu_rp_neg[2].mean().item()) < -0.15 and float(mu_rr_neg[2].mean().item()) > 0.25

    print(
        f"[GATE-6 WAKEUP+COEXIST PROOF] calm_max_abs={calm_max_abs:.5f} prefix_diff={prefix_diff:.1f} "
        f"wake_pos@t2={wake_pos_t2:+.4f} wake_neg@t2={wake_neg_t2:+.4f} "
        f"coexist_cos_P=({cos_rp_pos:.4f}, {cos_rp_neg:.4f}) "
        f"rev_R@t2=({mu_rr_pos[2].mean().item():+.4f}, {mu_rr_neg[2].mean().item():+.4f})"
    )


# ==============================================================================
# Gate W1: Bit-Determinism, Zero Future-Segment Leakage, & is_wakeup_branch
# ==============================================================================
def test_w1_bit_determinism_zero_future_leakage_and_item_property() -> None:
    pol = _make_tiny_policy(seed=4361)
    b_2seg, st_0 = _make_clean_linear_batch(n=4, dead=2.0, sp_step=0.0, seed=4361, nseg=2)

    # Snapshot caller's tensors to guarantee ZERO mutation
    t_before = b_2seg.T.clone()
    y_before = st_0.y.clone()
    od_before = st_0.od.clone()

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
        resample_future_disturbances=True,
    )

    res_a = search_at_fork(pol, b_2seg, st_0, fork_tick=0, cfg=cfg, search_seed=7770, calm=True, device="cpu")
    res_b = search_at_fork(pol, b_2seg, st_0, fork_tick=0, cfg=cfg, search_seed=7770, calm=True, device="cpu")

    # Zero caller mutation
    assert torch.equal(b_2seg.T, t_before)
    assert torch.equal(st_0.y, y_before)
    assert torch.equal(st_0.od, od_before)

    # Active wakeup outputs present and bit-deterministic
    assert res_a.stats["wakeup_trigger_frac"] > 0.0
    assert res_a.stats["wakeup_win_frac"] > 0.0
    assert res_a.stats["wakeup_mag_mean"] > 0.0
    assert res_a.rev_actions is not None and res_b.rev_actions is not None
    assert res_a.rev_shock_tau is not None and res_b.rev_shock_tau is not None
    assert res_a.rev_shock_kind is not None and res_b.rev_shock_kind is not None
    assert res_a.rev_confidence is not None and res_b.rev_confidence is not None
    assert res_a.rev_obs_v2 is not None and res_b.rev_obs_v2 is not None

    assert torch.equal(res_a.rev_actions, res_b.rev_actions)
    assert torch.equal(res_a.rev_shock_tau, res_b.rev_shock_tau)
    assert torch.equal(res_a.rev_shock_kind, res_b.rev_shock_kind)
    assert torch.equal(res_a.rev_confidence, res_b.rev_confidence)
    for oa, ob in zip(res_a.rev_obs_v2, res_b.rev_obs_v2):
        assert torch.equal(oa.cv_feat, ob.cv_feat)
        assert torch.equal(oa.mv_feat, ob.mv_feat)

    # Perturb future segment 1 aggressively -> MUST have ZERO effect on fork_tick=0 (zero leakage!)
    b_fut = copy.deepcopy(b_2seg)
    if "tgt" in b_fut.tlay:
        a, e, _ = b_fut.tlay["tgt"]
        b_fut.T[:, 1, a:e] = 0.99
    res_fut = search_at_fork(pol, b_fut, st_0, fork_tick=0, cfg=cfg, search_seed=7770, calm=True, device="cpu")
    assert res_fut.rev_actions is not None
    assert torch.equal(res_a.rev_actions, res_fut.rev_actions)
    assert torch.equal(res_a.rev_shock_kind, res_fut.rev_shock_kind)  # type: ignore[arg-type]
    assert torch.equal(res_a.rev_shock_tau, res_fut.rev_shock_tau)  # type: ignore[arg-type]

    # Verify `SearchReplayItem.is_wakeup_branch` across all 6 shock IDs (0..5)
    dummy_obs = _make_synthetic_obs_step(err_val=0.0, dy_val=0.0, mv_req_val=0.0, du_acc_val=0.0, ncv=4, nmv=2)
    for sk_id in range(6):
        it = SearchReplayItem(
            obs_prefix=[dummy_obs],
            obs_v2_at_fork=dummy_obs,
            prefix_exec_actions=torch.zeros((0, 2)),
            prefix_true_obs_y=torch.zeros((0, 4)),
            prefix_valid_cv=torch.zeros((0, 4), dtype=torch.bool),
            prior=torch.zeros((4, 2, 3)),
            dt=1.0,
            auth_mask=torch.ones((2,), dtype=torch.bool),
            cand_actions_t0=torch.zeros((2, 2)),
            cand_weights=torch.tensor([1.0, 0.0]),
            sample_confidence=1.0,
            target_value=0.0,
            elite_macro=torch.zeros((4, 2)),
            orig_q=0.0,
            best_q=0.0,
            improvement_over_orig=0.0,
            rev_obs_v2=stack_obs_v2_steps([dummy_obs], dim=1),
            rev_actions=torch.zeros((1, 2)),
            rev_shock_tau=1,
            rev_shock_kind=sk_id,
            rev_confidence=0.5,
        )
        assert it.is_wakeup_branch is (sk_id >= SHOCK_WAKE_Y_STEP)


# ==============================================================================
# Gate W2: `tau_s = 2` Bit-Exact Pre-Shock Parity (`rev_obs_v2[0] == chunk_obs_v2[0]`)
# ==============================================================================
def test_w2_tau_s2_bit_exact_pre_shock_parity() -> None:
    pol = _make_tiny_policy(seed=4362)
    b_calm, st_calm = _make_clean_linear_batch(n=4, dead=2.0, sp_step=0.0, seed=4362)

    # Pick exact seeds producing tau_s == 2 and tau_s == 1 via `1 + ((search_seed ^ 0x57414B45) & 1)`
    seed_t2 = 0x57414B44  # (seed ^ 0x57414B45) & 1 == 1 -> tau_s = 2
    seed_t1 = 0x57414B45  # (seed ^ 0x57414B45) & 1 == 0 -> tau_s = 1
    assert 1 + ((seed_t2 ^ 0x57414B45) & 1) == 2
    assert 1 + ((seed_t1 ^ 0x57414B45) & 1) == 1

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
        resample_future_disturbances=True,
    )

    res_t2 = search_at_fork(pol, b_calm, st_calm, fork_tick=0, cfg=cfg, search_seed=seed_t2, calm=True, device="cpu")
    res_t1 = search_at_fork(pol, b_calm, st_calm, fork_tick=0, cfg=cfg, search_seed=seed_t1, calm=True, device="cpu")

    assert res_t2.rev_obs_v2 is not None and res_t2.chunk_obs_v2 is not None
    assert res_t2.rev_shock_tau is not None and res_t2.rev_shock_kind is not None and res_t2.rev_confidence is not None
    won_u2 = [u for u in range(4) if int(res_t2.rev_shock_tau[u].item()) == 2 and float(res_t2.rev_confidence[u].item()) > 0.0]
    assert len(won_u2) >= 2, f"Expected >=2 won Branch W units at tau_s=2, got {won_u2}"

    for u in won_u2:
        assert int(res_t2.rev_shock_kind[u].item()) in (SHOCK_WAKE_Y_STEP, SHOCK_WAKE_SP_STEP)
        # Pre-shock tick tau=1 (`index 0`) MUST be BIT-IDENTICAL to Branch P `chunk_obs_v2[0]`!
        diff_cv = float((res_t2.rev_obs_v2[0].cv_feat[u] - res_t2.chunk_obs_v2[0].cv_feat[u]).abs().max().item())
        diff_mv = float((res_t2.rev_obs_v2[0].mv_feat[u] - res_t2.chunk_obs_v2[0].mv_feat[u]).abs().max().item())
        diff_dy = float((res_t2.rev_obs_v2[0].dy_innov[u] - res_t2.chunk_obs_v2[0].dy_innov[u]).abs().max().item())
        diff_err = float((res_t2.rev_obs_v2[0].err_eff[u] - res_t2.chunk_obs_v2[0].err_eff[u]).abs().max().item())
        assert diff_cv == 0.0 and diff_mv == 0.0 and diff_dy == 0.0 and diff_err == 0.0, (
            f"Unit {u}: pre-shock parity broken! diffs=({diff_cv}, {diff_mv}, {diff_dy}, {diff_err})"
        )
        # Post-shock tick tau=2 (`index 1`) MUST show causal shock divergence vs Branch P!
        shock_err_diff = float((res_t2.rev_obs_v2[1].err_eff[u] - res_t2.chunk_obs_v2[1].err_eff[u]).abs().max().item())
        assert shock_err_diff > 0.5, f"Unit {u}: expected visible wakeup shock at tau_s=2, got diff={shock_err_diff}"

    # Verify tau_s == 1 seed actually produces tau_s == 1!
    assert res_t1.rev_shock_tau is not None and res_t1.rev_confidence is not None
    won_u1 = [u for u in range(4) if int(res_t1.rev_shock_tau[u].item()) == 1 and float(res_t1.rev_confidence[u].item()) > 0.0]
    assert len(won_u1) >= 2, f"Expected >=2 won Branch W units at tau_s=1, got {won_u1}"


# ==============================================================================
# Gate W3: Art. 3 Blind POMDP Lock
# ==============================================================================
def test_w3_art3_blind_pomdp_lock_blocks_branch_w_and_r() -> None:
    pol = _make_tiny_policy(seed=4363)
    b_calm, st_calm = _make_clean_linear_batch(n=4, dead=2.0, sp_step=0.0, seed=4363)

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=20,
        n_belief_worlds=2,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
    )
    res = search_at_fork(
        pol,
        b_calm,
        st_calm,
        fork_tick=0,
        cfg=cfg,
        unpaired_obs=True,
        search_seed=4363,
        calm=True,
        device="cpu",
    )
    assert float(res.belief_entropy.min().item()) > 0.05
    assert float(res.stats["wakeup_trigger_frac"]) == 0.0
    assert float(res.stats["wakeup_win_frac"]) == 0.0
    assert float(res.stats["revise_trigger_frac"]) == 0.0
    assert res.rev_actions is None


# ==============================================================================
# Gate W4: Hflash Decides (`3*tol` Wins > 0.5 vs `0.1*tol` Stays `hold_full`) + Merge
# ==============================================================================
def test_w4_hflash_decides_3tol_vs_subdeadband_and_disjoint_merge() -> None:
    pol = _make_tiny_policy(seed=4364)
    b_calm, st_calm = _make_clean_linear_batch(n=6, dims=(6, 3, 1, 1), dead=2.0, sp_step=0.0, seed=4364)

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
        resample_future_disturbances=False,
    )

    # 1. Canonical 3*tol shock via full search_at_fork -> Hflash decisively picks wakeup (> 0.5)!
    res_3tol = search_at_fork(pol, b_calm, st_calm, fork_tick=0, cfg=cfg, search_seed=4364, calm=True, device="cpu")
    assert float(res_3tol.stats["wakeup_trigger_frac"]) == pytest.approx(1.0)
    assert float(res_3tol.stats["wakeup_win_frac"]) > 0.5, (
        f"Expected canonical 3*tol wakeup_win_frac > 0.5, got {res_3tol.stats['wakeup_win_frac']}"
    )
    assert float(res_3tol.stats["wakeup_mag_mean"]) > 0.05
    assert res_3tol.rev_shock_kind is not None and res_3tol.rev_confidence is not None
    won_kinds = [
        int(res_3tol.rev_shock_kind[u].item())
        for u in range(6)
        if float(res_3tol.rev_confidence[u].item()) > 0.0
    ]
    assert set(won_kinds).issubset({SHOCK_WAKE_Y_STEP, SHOCK_WAKE_SP_STEP})
    assert SHOCK_WAKE_Y_STEP in won_kinds and SHOCK_WAKE_SP_STEP in won_kinds

    # 2. Sub-deadband 0.1*tol shock on exact same calm batch -> Hflash decides hold_full!
    frozen_b = b_calm.freeze_at(0)
    obs_fork = hflash_observe(frozen_b, st_calm, 0, units="normalized", unpaired=False)
    obs_st0 = init_obs_v2_state(6, b_calm.ncv, b_calm.nmv, device="cpu", dtype=torch.float32)
    obs_v2_fork, obs_st_after_0 = build_obs_v2_from_public_obs(
        obs_fork, mv_req=torch.zeros((6, b_calm.nmv)), state=obs_st0, units="normalized", device="cpu"
    )
    from aio.m4.m5_controller import build_prior_v2_from_public_obs

    prior_b = build_prior_v2_from_public_obs(obs_fork, is_paired=True, device="cpu", unbatched=False)
    dt_b = obs_fork["dt"].to(dtype=torch.float32).reshape(6)
    m5_st0 = pol.init_state(6, b_calm.ncv, b_calm.nmv, device="cpu")
    with torch.no_grad():
        _, _, m5_after_0 = pol.step_act(obs_v2_fork, prior_b, dt_b, m5_st0)

    wake_sub = _generate_wakeup_counterfactual_branch(
        policy=pol,
        frozen_b=frozen_b,
        sim_state_0=st_calm,
        obs_v2_fork=obs_v2_fork,
        obs_st_after_0=obs_st_after_0,
        m5_after_0=m5_after_0,
        prior_b=prior_b,
        dt_b=dt_b,
        exec_act_0=torch.zeros((6, b_calm.nmv), dtype=torch.float32),
        chunk_actions_p=torch.zeros((6, 6, b_calm.nmv), dtype=torch.float32),
        auth_fork=torch.ones((6, b_calm.nmv), dtype=torch.bool),
        allow_wake=torch.ones((6,), dtype=torch.bool),
        fork_tick=0,
        search_seed=4364,
        h_roll_eff=24,
        gamma_eff=cfg.gamma,
        cfg=cfg,
        unpaired_obs=False,
        calm=True,
        value_head=None,
        device=torch.device("cpu"),
        max_parallel_envs=256,
        forced_shock_mag_tol=0.10,
    )
    sub_win_frac = wake_sub[8]
    assert sub_win_frac == 0.0, f"Expected sub-deadband 0.1*tol to stay hold_full (win_frac=0.0), got {sub_win_frac}"

    # 3. Mixed batch (units 0..2 active step error -> Branch R; units 3..5 calm -> Branch W) merges cleanly!
    b_mix, st_mix = _make_clean_linear_batch(n=6, dims=(6, 3, 1, 1), dead=2.0, sp_step=0.0, seed=4364)
    for key in ("tgt", "rtgt"):
        a, e, _ = b_mix.tlay[key]
        b_mix.T[:3, :, a : a + 3] = 0.80
    st_mix.target[:3, :3] = 0.80
    st_mix.thist[:3, :, :3] = 0.80
    st_mix.rhist[:3, :, :3] = 0.80

    res_mix = search_at_fork(pol, b_mix, st_mix, fork_tick=0, cfg=cfg, search_seed=4364, calm=True, device="cpu")
    assert float(res_mix.stats["revise_trigger_frac"]) > 0.0
    assert float(res_mix.stats["wakeup_trigger_frac"]) > 0.0
    assert res_mix.rev_shock_kind is not None and res_mix.rev_confidence is not None
    r_units = [u for u in range(3) if float(res_mix.rev_confidence[u].item()) > 0.0]
    w_units = [u for u in range(3, 6) if float(res_mix.rev_confidence[u].item()) > 0.0]
    assert len(w_units) >= 2, f"Expected calm half of mixed batch to produce Branch W winners, got {w_units}"
    for u in r_units:
        assert int(res_mix.rev_shock_kind[u].item()) in (SHOCK_Y_STEP, SHOCK_CLIP_OR_SLIP, SHOCK_AUTH_FLIP, SHOCK_SP_REV)
    for u in w_units:
        assert int(res_mix.rev_shock_kind[u].item()) in (SHOCK_WAKE_Y_STEP, SHOCK_WAKE_SP_STEP)


# ==============================================================================
# Gate W5: `long_delay_rhp` Respects `H_no_prune_u` Barrier
# ==============================================================================
def test_w5_long_delay_rhp_respects_h_no_prune_u() -> None:
    pol = _make_tiny_policy(seed=4365)
    # True long-delay + slow-pole RHP inverse-response plant:
    #   dead=48, p1r=-0.025 (tau=40), p2r=-0.06, c0r=2.2, c1r=-1.2 -> h_no_prune_u > 64, h_roll_eff >= 96!
    b_ld, st_ld = _make_clean_linear_batch(
        n=4,
        dims=(6, 3, 1, 1),
        dead=48.0,
        p1r=-0.025,
        p2r=-0.06,
        c0r=2.2,
        c1r=-1.2,
        sp_step=0.0,
        seed=4365,
    )

    prof = compute_causal_delay_horizon(
        b_ld,
        st_ld,
        fork_tick=0,
        base_horizon=48,
        max_horizon=144,
        refresh=4,
    )
    assert prof.is_long_delay is True
    assert min(prof.h_no_prune_u) > 48, f"Expected h_no_prune_u > 48 on dead=32 plant, got {prof.h_no_prune_u}"
    assert prof.h_roll_eff >= 96

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=48,
        adaptive_horizon=True,
        max_adaptive_horizon=144,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        persist_long_delay_chunk_len=10,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
        resample_future_disturbances=False,
    )
    res = search_at_fork(pol, b_ld, st_ld, fork_tick=0, cfg=cfg, search_seed=4365, calm=True, device="cpu")
    assert float(res.stats["wakeup_trigger_frac"]) == pytest.approx(1.0)
    assert float(res.stats["wakeup_win_frac"]) > 0.5, (
        f"On dead=32 long-delay plant, full h_roll_u wakeup must beat hold_full (>0.5), got {res.stats['wakeup_win_frac']}"
    )
    assert float(res.stats["wakeup_mag_mean"]) > 0.05


# ==============================================================================
# Gate W6: Tier-0 `dy_innov` Guard Refuses to Downgrade Incipient Ramp (`dy >= 0.10`)
# ==============================================================================
def test_w6_tier0_dy_innov_guard_blocks_incipient_ramp() -> None:
    # 1. Direct unit test of `_compute_tier0_calm_mask`
    ncv, nmv = 4, 2
    obs_quiet = _make_synthetic_obs_step(err_val=0.0, dy_val=0.05, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
    obs_ramp_edge = _make_synthetic_obs_step(err_val=0.0, dy_val=0.10, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
    obs_ramp_big = _make_synthetic_obs_step(err_val=0.05, dy_val=0.25, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
    # DV channel ramping while controlled CVs stay quiet MUST remain calm!
    obs_dv_only = _make_synthetic_obs_step(err_val=0.0, dy_val=0.02, mv_req_val=0.0, du_acc_val=0.0, ncv=ncv, nmv=nmv)
    obs_dv_only.is_dv[:, 3] = 1.0
    obs_dv_only.dy_innov[:, 3] = 0.80

    obs_cat = ObsV2Step(
        cv_feat=torch.cat([o.cv_feat for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        mv_feat=torch.cat([o.mv_feat for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        dy_innov=torch.cat([o.dy_innov for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        d2y_innov=torch.cat([o.d2y_innov for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        du_innov=torch.cat([o.du_innov for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        cv_mask=torch.cat([o.cv_mask for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        mv_mask=torch.cat([o.mv_mask for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        is_dv=torch.cat([o.is_dv for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        is_flat=torch.cat([o.is_flat for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        err_eff=torch.cat([o.err_eff for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        viol_lo=torch.cat([o.viol_lo for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        viol_hi=torch.cat([o.viol_hi for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        log_stiff=torch.cat([o.log_stiff for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        cv_weight=torch.cat([o.cv_weight for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
        mv_auth=torch.cat([o.mv_auth for o in (obs_quiet, obs_ramp_edge, obs_ramp_big, obs_dv_only)], dim=0),
    )
    z_m = torch.zeros((4, nmv), dtype=torch.float32)
    mask = _compute_tier0_calm_mask(
        obs_v2_fork=obs_cat,
        a_orig=z_m,
        mu_fork=z_m,
        prev_req_base=z_m,
        is_blind_unit=torch.zeros((4,), dtype=torch.bool),
        diff_active_u=torch.zeros((4,), dtype=torch.bool),
        h_no_prune_t=torch.full((4,), 16, dtype=torch.long),
        prefix_exec_actions=None,
        device=torch.device("cpu"),
    )
    assert mask.tolist() == [True, False, False, True], f"Unexpected Tier-0 mask: {mask.tolist()}"

    # 2. End-to-end real-Hflash `search_at_fork` test: incipient ramp with small err_eff (<0.25)
    #    but `dy_innov >= 0.10` MUST NOT be downgraded to `K_calm = 4`!
    pol = _make_tiny_policy(seed=4366)
    b_calm, st_calm = _make_clean_linear_batch(n=2, dims=(6, 3, 1, 1), dead=2.0, sp_step=0.0, seed=4366)
    # Real physical incipient ramp: prev_y was 0.30 * tol lower -> dy_innov = symlog(0.30) ~= 0.262 >= 0.10, err_eff == 0.0!
    tol0 = b_calm.c["bandf"][:, 0]
    st_calm.prev_y[:, 0] = st_calm.y[:, 0] - 0.30 * tol0

    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        use_bf16=False,
        resample_future_disturbances=False,
    )
    res_ramp = search_at_fork(
        pol,
        b_calm,
        st_calm,
        fork_tick=1,
        cfg=cfg,
        search_seed=4366,
        calm=True,
        device="cpu",
    )
    assert float(res_ramp.stats["tier0_calm_frac"]) == 0.0
    assert int(res_ramp.cand_actions_t0.shape[1]) == 12


# ==============================================================================
# Gate W7: Comment #15 Cross-Long Ticket Simulation, CLI Preset & HoldSplit Auto-Print
# ==============================================================================
def test_w7_cross_long_ticket_coverage_budget_neutrality_and_cli() -> None:
    cfg_prio = SearchDistillConfig(
        seed=5001,
        stream_segments=4,
        stream_pool_size=4,
        long_stream_prob=0.333,
        prioritize_long_cross=True,
    )
    cfg_unif = SearchDistillConfig(
        seed=5001,
        stream_segments=4,
        stream_pool_size=4,
        long_stream_prob=0.333,
        prioritize_long_cross=False,
    )

    from aio.m4.m5_trainer import _mix_hash, _u64_float

    def _draw_is_long(tkt: SearchTicket, cfg: SearchDistillConfig) -> bool:
        p = _effective_long_stream_prob(tkt, cfg)
        return _u64_float(_mix_hash(cfg.seed, tkt.iter_idx, "long_stream_slot")) < p

    n_draws = 200
    prio_tkts = [sample_search_ticket(i, cfg_prio) for i in range(n_draws)]
    unif_tkts = [sample_search_ticket(i, cfg_unif) for i in range(n_draws)]

    # (a) 48x20 x long_delay_rhp drawn >= 1 time in 200 draws AND reaches seg 3/3 in 200 engine steps!
    cnt_48_ld = sum(1 for t in prio_tkts if t.domain == "hflash_linear" and t.shape == "48x20" and t.family == "long_delay_rhp")
    assert cnt_48_ld >= 1, f"Expected 48x20 x long_delay_rhp >= 1 in 200 draws, got {cnt_48_ld}"

    # Simulate exact 200-step stream pool (pool_size=4, stream_segments=4)
    pool: list[Any] = [None] * 4
    cursor = 0
    next_tkt = 0
    seg3_48_ld = 0
    for _step in range(200):
        slot_i = cursor % 4
        cursor += 1
        if pool[slot_i] is not None:
            tkt_s, seg_i, tgt_seg = pool[slot_i]
            seg_i += 1
            if tkt_s.shape == "48x20" and tkt_s.family == "long_delay_rhp" and seg_i == 3:
                seg3_48_ld += 1
            pool[slot_i] = (tkt_s, seg_i, tgt_seg) if seg_i < tgt_seg - 1 else None
        else:
            tkt_new = sample_search_ticket(next_tkt, cfg_prio)
            next_tkt += 1
            tgt_seg = 4 if _draw_is_long(tkt_new, cfg_prio) else 1
            pool[slot_i] = (tkt_new, 0, tgt_seg) if tgt_seg > 1 else None
    assert seg3_48_ld >= 1, f"Expected 48x20 x long_delay_rhp to reach seg 3/3 in 200 steps, got {seg3_48_ld}"

    # (b) Per-shape stratified deck covers 14/14 families for EVERY linear scale within 19 draws!
    fams_by_shape: dict[str, set[str]] = {"12x5": set(), "24x10": set(), "48x20": set()}
    cnt_by_shape: dict[str, int] = {"12x5": 0, "24x10": 0, "48x20": 0}
    for t in prio_tkts:
        if t.domain == "hflash_linear":
            cnt_by_shape[t.shape] += 1
            if cnt_by_shape[t.shape] <= len(_SEARCH_LINEAR_FAMILY_DECK):
                fams_by_shape[t.shape].add(t.family)
    for sh, fset in fams_by_shape.items():
        assert len(fset) == 14, f"Shape {sh} covered only {len(fset)}/14 families in first deck cycle"

    # (c) 48x20 + 24x10 long-slot share roughly doubles vs uniform lsp!
    big_prio_tot = sum(1 for t in prio_tkts if t.shape in ("24x10", "48x20"))
    big_prio_long = sum(1 for t in prio_tkts if t.shape in ("24x10", "48x20") and _draw_is_long(t, cfg_prio))
    big_unif_tot = sum(1 for t in unif_tkts if t.shape in ("24x10", "48x20"))
    big_unif_long = sum(1 for t in unif_tkts if t.shape in ("24x10", "48x20") and _draw_is_long(t, cfg_unif))
    big_prio_rate = big_prio_long / max(1, big_prio_tot)
    big_unif_rate = big_unif_long / max(1, big_unif_tot)
    assert big_prio_rate >= 1.7 * big_unif_rate, (
        f"Expected large-plant long rate to ~double: prio={big_prio_rate:.3f} vs unif={big_unif_rate:.3f}"
    )

    # (d) Overall long_slot_frac stays budget-neutral (~0.30..0.44)!
    long_frac_prio = sum(1 for t in prio_tkts if _draw_is_long(t, cfg_prio)) / float(n_draws)
    assert 0.28 <= long_frac_prio <= 0.44, f"Expected budget-neutral long_slot_frac, got {long_frac_prio:.3f}"

    # (e) Routine 12x5/comp natural random long samples are preserved (>= 10% prob on every ticket!)
    for t in prio_tkts:
        assert _effective_long_stream_prob(t, cfg_prio) >= 0.10 - 1e-9
    tkts_1k = [sample_search_ticket(i, cfg_prio) for i in range(1000)]
    rout_1k = [
        t
        for t in tkts_1k
        if (not t.quiet) and t.shape in ("12x5", "comp") and _effective_long_stream_prob(t, cfg_prio) < 0.25
    ]
    rout_1k_rate = sum(1 for t in rout_1k if _draw_is_long(t, cfg_prio)) / float(max(1, len(rout_1k)))
    assert rout_1k_rate >= 0.10, f"Expected routine 12x5/comp long rate >= 0.10, got {rout_1k_rate:.3f}"

    # (f) Legacy backward compatibility: prioritize_long_cross=False leaves _effective_long_stream_prob == lsp
    for t in unif_tkts[:20]:
        assert _effective_long_stream_prob(t, cfg_unif) == pytest.approx(cfg_unif.long_stream_prob)

    # (g) CLI preset checks (`--v43-flagship` vs legacy / `--v4-flagship` / `--v42-flagship` + overrides!)
    ap = build_arg_parser()
    cfg_leg = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_leg.wakeup_counterfactual_prob == 0.0
    assert cfg_leg.revise_counterfactual_prob == 1.0
    assert cfg_leg.prioritize_long_cross is False

    cfg_v42 = args_to_search_distill_config(ap.parse_args(["--v42-flagship"]))
    assert cfg_v42.wakeup_counterfactual_prob == 0.0
    assert cfg_v42.revise_counterfactual_prob == 1.0
    assert cfg_v42.prioritize_long_cross is False

    cfg_v43 = args_to_search_distill_config(ap.parse_args(["--v43-flagship"]))
    assert cfg_v43.wakeup_counterfactual_prob == pytest.approx(0.50)
    assert cfg_v43.revise_counterfactual_prob == pytest.approx(0.50)
    assert cfg_v43.prioritize_long_cross is True

    cfg_ovr = args_to_search_distill_config(
        ap.parse_args(
            [
                "--v43-flagship",
                "--revise-counterfactual-prob",
                "0.75",
                "--wakeup-counterfactual-prob",
                "0.25",
                "--no-prioritize-long-cross",
            ]
        )
    )
    assert cfg_ovr.revise_counterfactual_prob == pytest.approx(0.75)
    assert cfg_ovr.wakeup_counterfactual_prob == pytest.approx(0.25)
    assert cfg_ovr.prioritize_long_cross is False


def test_part4_full720_hold_window_split_auto_print(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Part 4: `engine.py` auto-prints HoldSplit(58) right after `[m5_search dev-full720 @ step ...]`."""
    mask = load_hold_pre32_mask()
    fake_suites: dict[str, Any] = {}
    for sname in HOLD_WINDOW_SPLIT_SUITES:
        units = []
        for idx_u, is_q in enumerate(mask[sname]):
            units.append(
                {
                    "unit_idx": idx_u,
                    "events": {
                        "first_disturbance": {
                            "pre_32": {
                                "in_band_pct": 100.0 if (is_q and idx_u != 0) else (85.0 if is_q else 55.0),
                                "cmd_tv": 0.001 if is_q else 0.025,
                                "loss": 0.0 if is_q else 10.0,
                            },
                            "post_32": {"in_band_pct": 90.0 if is_q else 48.0, "loss": 1.0 if is_q else 12.0},
                            "post_96": {
                                "in_band_pct": 95.0 if is_q else 62.5,
                                "cmd_tv": 0.002 if is_q else 0.04,
                                "loss": 0.5 if is_q else 8.0,
                            },
                            "recovered": True,
                            "recovery_ticks": 18.0,
                        }
                    },
                }
            )
        fake_suites[sname] = {"units": units}

    def _fake_eval_fn(*_args: Any, return_full_report: bool = False, **_kwargs: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "bench_score": 12.3,
            "safe_pct": 100.0,
            "mean_safe_pct": 100.0,
            "mean_loss": 25.0,
            "dev_score": 12.3,
            "bench_refs": {"static_mpc": 71.9, "omniplan": 44.5},
        }
        if return_full_report:
            out["full_report"] = {"suites": fake_suites}
        return out

    cfg = SearchDistillConfig(
        out_dir=str(tmp_path / "holdsplit_print"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        use_intent_memory=True,
        persist_revise_distill=True,
        wakeup_counterfactual_prob=0.50,
        revise_counterfactual_prob=0.50,
        prioritize_long_cross=True,
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=12,
        max_prehistory=0,
        n_candidates=8,
        horizon_ticks=12,
        n_forks_per_ep=1,
        n_belief_worlds=1,
        replay_capacity=32,
        reanalyze_every=0,
        distill_updates=1,
        distill_batch_size=2,
        prefix_grad_len=4,
        iters=1,
        save_every=1,
        eval_every=0,
        full_eval_every=1,
        final_full_eval=True,
        device="cpu",
        bf16=False,
        seed=4370,
    )
    eng = M5SearchDistillEngine(cfg, eval_fn=_fake_eval_fn)
    eng.train()
    captured = capsys.readouterr().out
    assert "[m5_search dev-full720 @ step 1] score=12.3/100" in captured
    assert "[m5_search dev-full720 @ step 1] HoldSplit(58): quiet33 ko=" in captured
    assert "active25 pre32_ib=55.00% post96_ib=62.50%" in captured

    # Also verify new wakeup telemetry columns exist in metrics.jsonl!
    rows = [json.loads(ln) for ln in eng.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    for k_req in ("wakeup_trigger_frac", "wakeup_win_frac", "wakeup_mag_mean", "loss_pi_wakeup", "wakeup_frac"):
        assert k_req in rows[0], f"Missing {k_req!r} in metrics.jsonl"
        assert math.isfinite(float(rows[0][k_req]))


def test_w8_zone_cv_sparse_uncoupled_mv_and_mech_wired_wakeup() -> None:
    """Verify zone-CV wake shocks (y-jump past bound & zone tightening), exact 0.0 on uncoupled MVs
    via `dir_sparse`, and clean execution on real MIT mechanistic + wired WorkOrder batches."""
    pol = _make_tiny_policy(seed=4380)

    # 1. Sparse uncoupled MV check: in diagonal 6x3 batch, shocking CV c MUST move ONLY MV c (exact 0.0 on other MVs!)
    b_diag, st_diag = _make_clean_linear_batch(n=4, dims=(6, 3, 1, 1), dead=2.0, sp_step=0.0, seed=4380)
    cfg = SearchConfig(
        n_candidates=12,
        horizon_ticks=24,
        n_belief_worlds=1,
        full_horizon_hold=True,
        calm_hold_zero_mixture=True,
        compact_candidate_bank=True,
        adaptive_compute_alloc=True,
        persist_revise_distill=True,
        persist_chunk_len=6,
        revise_counterfactual_prob=1.0,
        wakeup_counterfactual_prob=1.0,
        revise_tail_len=3,
        use_bf16=False,
        resample_future_disturbances=False,
    )
    res_d = search_at_fork(pol, b_diag, st_diag, fork_tick=0, cfg=cfg, search_seed=4380, calm=True, device="cpu")
    assert res_d.rev_actions is not None and res_d.rev_confidence is not None
    won_d = [u for u in range(4) if float(res_d.rev_confidence[u].item()) > 0.0]
    assert len(won_d) == 4
    for u in won_d:
        # Exactly 1 MV is coupled to the single shocked CV -> the other 2 uncoupled MVs MUST be exact 0.0!
        act_u0 = res_d.rev_actions[u, 0].abs()
        nz_mvs = int((act_u0 > 1e-6).sum().item())
        assert nz_mvs == 1, f"Unit {u}: expected sparse 1-MV wakeup on diagonal plant, got {res_d.rev_actions[u, 0].tolist()}"

    # 2. Pure Zone-CV calm plant: both SHOCK_WAKE_Y_STEP (jump 2*tol past bound) & SHOCK_WAKE_SP_STEP (tighten bound)
    b_zon, st_zon = _make_clean_linear_batch(n=4, dims=(6, 3, 1, 1), dead=2.0, sp_step=0.0, seed=4381)
    b_zon.c["trk"][:, :] = 0.0
    b_zon.c["zon"][:, :3] = 1.0
    _set_T_field(b_zon, "lo", torch.full((4, 1, 6), 0.42, dtype=torch.float32))
    _set_T_field(b_zon, "hi", torch.full((4, 1, 6), 0.58, dtype=torch.float32))
    _set_T_field(b_zon, "plo", torch.full((4, 1, 6), 0.42, dtype=torch.float32))
    _set_T_field(b_zon, "phi", torch.full((4, 1, 6), 0.58, dtype=torch.float32))
    st_zon = hflash_reset(b_zon, calm=True)
    # Give pol a tiny drift bias so hold_full genuinely beats original on zone deadband & Branch W triggers cleanly
    pol_drift = _make_tiny_policy(seed=4381)
    with torch.no_grad():
        pol_drift.mu_head.bias.fill_(0.25)
    res_z = search_at_fork(pol_drift, b_zon, st_zon, fork_tick=0, cfg=cfg, search_seed=4381, calm=True, device="cpu")
    assert float(res_z.stats["wakeup_trigger_frac"]) == pytest.approx(1.0)
    assert float(res_z.stats["wakeup_win_frac"]) > 0.5, (
        f"Expected zone-CV wakeup_win_frac > 0.5, got {res_z.stats['wakeup_win_frac']}"
    )
    assert res_z.rev_shock_kind is not None and res_z.rev_confidence is not None
    z_kinds = {
        int(res_z.rev_shock_kind[u].item())
        for u in range(4)
        if float(res_z.rev_confidence[u].item()) > 0.0
    }
    assert z_kinds == {SHOCK_WAKE_Y_STEP, SHOCK_WAKE_SP_STEP}

    # 3. Real wired WorkOrder batch + real MIT mechanistic batch execute cleanly with finite outputs
    from hflash.plants.mech_builder import build_mech
    from hflash.work_order import WorkOrderRecipe, compile_work_order

    b_raw = PR.build(2, seed=4382, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", nseg=1, quiet=True)
    wo_w = compile_work_order(b_raw, WorkOrderRecipe(), seed=4382, calm_reset=True)
    res_w = search_at_fork(pol, wo_w.batch, wo_w.initial_state, fork_tick=0, cfg=cfg, search_seed=4382, calm=True, device="cpu")
    assert math.isfinite(float(res_w.stats["wakeup_trigger_frac"]))
    assert math.isfinite(float(res_w.stats["wakeup_win_frac"]))

    from aio.m4.m5_trainer import M5_TRAIN_MECH_PLANTS

    b_m = build_mech(n=2, seed=4383, plants=M5_TRAIN_MECH_PLANTS[0], device="cpu", nseg=1, quiet=True)
    st_m = hflash_reset(b_m, calm=True)
    res_m = search_at_fork(pol, b_m, st_m, fork_tick=0, cfg=cfg, search_seed=4383, calm=True, device="cpu")
    assert math.isfinite(float(res_m.stats["wakeup_trigger_frac"]))
    assert math.isfinite(float(res_m.stats["wakeup_win_frac"]))

