"""TaSIL-inspired paired recovery rollouts for AIO M.6.2 Phase 1 (100% training-side).

Generates causally coupled `(Branch A, Branch B)` recovery pairs forked from a real
closed-loop prefix `0..k_fork-1` under identical CRN disturbances, gauge factors, and
independent closed-loop WCL-Oracle teachers (`oracle_A` on `batch_A`, `oracle_B` on
`batch_B_eff`), with a strict leak-free public observability gate (`t >= t_obs`) and
full preservation of both non-zero recovery diffs (`da_ora != 0`) and hold-same-action
ports/ticks (`da_ora == 0`).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Mapping, Optional

import torch

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m5_search.teacher_bank import (
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    compute_outer_pi_sp_mask,
)
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    sim_action_to_gauge,
)
from aio.m6.model import (
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    BOX_V2_MAX_DELTA,
    CLEAN_OBS_VERSIONS,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    box_v2_to_slew_action,
    box_v2_to_y,
    clip_delta_box_to_bounds,
    extract_m6_step_features,
    slew_action_to_box_v2,
)
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.core.types import FAULT_SLEW_DEGRADE, FAULT_STICK, FaultSpec, ProcessBatch, SimState
from hflash.protocol.obs import permute_action
from hflash.wiring import (
    IN_FLIGHT_UNCONFIRMED,
    READBACK_MODE_DELAYED,
    READBACK_MODE_NORMAL,
    ROLE_OUTER_PI_SP,
    _compute_pending_stats,
    _effective_ack_timeout_ticks,
)

EXEC_MV_CHS_V2: tuple[int, ...] = (0, 1, 3, 10, 11, 12, 13, 15, 17, 19)
EXEC_MV_CHS_LEGACY: tuple[int, ...] = (0, 1, 8, 9, 12, 13, 14, 15)
CV_OBS_CHS: tuple[int, ...] = (0, 1, 2, 3)
DEFAULT_OBS_DIV_EPS: float = 0.02
_SEQ_KEYS: tuple[str, ...] = ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv")
_BLIND_START: int = 40


@dataclass
class PairedForkSnapshot:
    """Read-only causal fork snapshot captured BEFORE `policy.step` and `hflash_step` at `k_fork`."""

    t_fork: int
    k_fork: int
    pair_idx: torch.Tensor
    sel_stu_pos: Optional[torch.Tensor]
    state_fork: SimState
    pol_st_fork: Optional[M6State]
    obs_tr_fork: Optional[M6ObsTracker]
    prev_yt_fork: torch.Tensor


def choose_paired_fork_plan(
    prob: float,
    t_ctrl: int,
    pre: int,
    horizon: int,
    *,
    need_blind_wait: bool,
    seed: int,
    step_idx: int,
    quiet: bool = False,
    prior_mode: str = "full",
) -> tuple[bool, int, int, Optional[random.Random]]:
    """Causally decide `(do_pair, h_rec, t_fork, pair_rng)` with dedicated RNG (zero main-rollout aliasing)."""
    p = float(prob)
    if p <= 0.0 or int(t_ctrl) < 1 or bool(quiet) or str(prior_mode) == "none":
        return False, 0, -1, None
    rng = random.Random(((int(seed) * 1000003) ^ (int(step_idx) * 9187) ^ 0x50414952) & 0x7FFFFFFF)
    if p < 1.0 and rng.random() >= p:
        return False, 0, -1, None
    h_rec = min(max(1, int(horizon)), int(t_ctrl))
    max_tf = max(0, int(t_ctrl) - h_rec)
    lo_tf = min(max_tf, max(4, _BLIND_START - int(pre)) if need_blind_wait else min(max_tf // 2, 16))
    hi_tf = min(max_tf, lo_tf + max(24, (max_tf - lo_tf) // 2))
    t_fork = rng.randint(lo_tf, hi_tf) if hi_tf > lo_tf else lo_tf
    return True, h_rec, t_fork, rng


def capture_paired_fork_snapshot(
    t_fork: int,
    k_sim: int,
    state: SimState,
    pol_st: Optional[M6State],
    obs_tr: Optional[M6ObsTracker],
    prev_yt: torch.Tensor,
    *,
    stu_idx: torch.Tensor,
    need_stu: bool,
    max_units: int,
    rng: random.Random,
    device: torch.device,
    sim_device: torch.device,
    prefer_mask: Optional[torch.Tensor] = None,
) -> Optional[PairedForkSnapshot]:
    """Capture read-only cloned `PairedForkSnapshot` BEFORE `policy.step(..., inplace_state=True)` at `t_fork`."""
    alive_now = (~(state.fail | state.tripped)).to(device=device, dtype=torch.bool)
    max_u = max(1, int(max_units))
    pref_b = prefer_mask.to(device=device, dtype=torch.bool) if prefer_mask is not None else None

    def _pick_subset(cands: list[int], unit_ids: list[int]) -> list[int]:
        if len(cands) <= max_u:
            return cands
        if pref_b is not None:
            pref_list = [c for c, uid in zip(cands, unit_ids) if bool(pref_b[uid].item())]
            rest_list = [c for c, uid in zip(cands, unit_ids) if not bool(pref_b[uid].item())]
            if len(pref_list) >= max_u:
                return sorted(rng.sample(pref_list, max_u))
            return sorted(pref_list + rng.sample(rest_list, max_u - len(pref_list)))
        return sorted(rng.sample(cands, max_u))

    sel_stu_pos: Optional[torch.Tensor] = None
    pol_st_f: Optional[M6State] = None
    pair_idx: Optional[torch.Tensor] = None
    if need_stu:
        alive_sp = alive_now[stu_idx].nonzero().flatten().detach().cpu().tolist()
        if alive_sp:
            stu_uids = [int(stu_idx[pos].item()) for pos in alive_sp]
            alive_sp = _pick_subset(alive_sp, stu_uids)
            sel_stu_pos = torch.tensor(alive_sp, device=device, dtype=torch.long)
            pair_idx = stu_idx.index_select(0, sel_stu_pos)
            pol_st_f = M6Policy.select_state(pol_st, sel_stu_pos) if pol_st is not None else None
    if pair_idx is None:
        alive_all = alive_now.nonzero().flatten().detach().cpu().tolist()
        if not alive_all:
            return None
        alive_all = _pick_subset(alive_all, alive_all)
        pair_idx = torch.tensor(alive_all, device=device, dtype=torch.long)
    return PairedForkSnapshot(
        t_fork=int(t_fork),
        k_fork=int(k_sim),
        pair_idx=pair_idx,
        sel_stu_pos=sel_stu_pos,
        state_fork=state.select_units(pair_idx.to(sim_device)),
        pol_st_fork=pol_st_f,
        obs_tr_fork=select_obs_tracker(obs_tr, pair_idx),
        prev_yt_fork=prev_yt.index_select(0, pair_idx.to(prev_yt.device)).detach().clone(),
    )


def select_obs_tracker(tr: Optional[M6ObsTracker], idx: torch.Tensor) -> Optional[M6ObsTracker]:
    """Slice and clone all fields of an `M6ObsTracker` along dim 0 (zero aliasing)."""
    if tr is None:
        return None
    ix = idx.to(device=tr.prev_y.device, dtype=torch.long)
    sel = lambda t: (t.index_select(0, ix).detach().clone() if t is not None else None)  # noqa: E731
    return M6ObsTracker(
        prev_y=tr.prev_y.index_select(0, ix).detach().clone(),
        prev_tgt=tr.prev_tgt.index_select(0, ix).detach().clone(),
        prev_u=tr.prev_u.index_select(0, ix).detach().clone(),
        prev_act=tr.prev_act.index_select(0, ix).detach().clone(),
        has_prev=tr.has_prev.index_select(0, ix).detach().clone(),
        prev_du_req_box=sel(tr.prev_du_req_box),
        prev_ach=sel(tr.prev_ach),
        has_prev_ach=sel(tr.has_prev_ach),
        readback_stale_steps=sel(tr.readback_stale_steps),
    )


def clone_obs_tracker(tr: Optional[M6ObsTracker]) -> Optional[M6ObsTracker]:
    """Deep tensor clone of an `M6ObsTracker` (zero shared storage between A and B)."""
    if tr is None:
        return None
    cl = lambda t: (t.detach().clone() if t is not None else None)  # noqa: E731
    return M6ObsTracker(
        prev_y=tr.prev_y.detach().clone(),
        prev_tgt=tr.prev_tgt.detach().clone(),
        prev_u=tr.prev_u.detach().clone(),
        prev_act=tr.prev_act.detach().clone(),
        has_prev=tr.has_prev.detach().clone(),
        prev_du_req_box=cl(tr.prev_du_req_box),
        prev_ach=cl(tr.prev_ach),
        has_prev_ach=cl(tr.has_prev_ach),
        readback_stale_steps=cl(tr.readback_stale_steps),
    )


def _invert_perm(perm: Optional[torch.Tensor], bsz: int, width: int, device: torch.device) -> torch.Tensor:
    """Return `(B, width)` inverse permutation `inv[u, canon_i] = pub_i`."""
    ar = torch.arange(width, device=device, dtype=torch.long)
    if perm is None:
        return ar[None, :].expand(bsz, width)
    p = perm.to(device=device, dtype=torch.long)
    if p.ndim == 1:
        inv1 = torch.empty_like(p)
        inv1[p] = ar
        return inv1[None, :].expand(bsz, width)
    inv2 = torch.empty_like(p)
    inv2.scatter_(1, p, ar[None, :].expand(bsz, width))
    return inv2


def _interleave_ab(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Interleave `(B_p, ...)` branch A and branch B into `(2 * B_p, ...)` with `0::2=A, 1::2=B`."""
    return torch.stack((a, b), dim=1).reshape(a.shape[0] * 2, *a.shape[1:])


def _default_mv_activity(batch_A: ProcessBatch, state_A: SimState, k_fork: int) -> torch.Tensor:
    """Score canonical plant MVs `(B_p, M)` by pre-fork movement + linked CV tracking error."""
    dev = batch_A.device
    mvm = (batch_A.c["mvm"].to(dev) > 0.5).float()
    slew = batch_A.c["slew"].to(dev, torch.float32).clamp_min(1e-6)
    du_score = (state_A.u.to(dev, torch.float32) - state_A.prev_u.to(dev, torch.float32)).abs() / slew
    bandf = batch_A.c["bandf"].to(dev, torch.float32).clamp_min(1e-6)
    cv_err = (state_A.yt.to(dev, torch.float32) - state_A.target.to(dev, torch.float32)).abs() / bandf
    cv_err = cv_err * (batch_A.c["rowm"].to(dev) > 0.5).float()
    link = batch_A.c["link"].to(dev, torch.float32).abs()
    err_score = (cv_err[:, :, None] * link).sum(dim=1)
    score = du_score + 0.5 * err_score
    w = batch_A.wiring_spec
    ws = state_A.wiring_state
    if w is not None and ws is not None:
        is_outer = (w.role_id.to(dev) == ROLE_OUTER_PI_SP) & (mvm > 0.5)
        pv_idx = w.inner_pv_idx.to(dev).clamp(0, max(batch_A.ncv - 1, 0))
        pv_cur = torch.gather(state_A.yt.to(dev, torch.float32), 1, pv_idx)
        sp_move = (ws.effective_sp.to(dev, torch.float32) - ws.prev_effective_sp.to(dev, torch.float32)).abs() / slew
        sp_err = (ws.effective_sp.to(dev, torch.float32) - pv_cur).abs()
        score = score + torch.where(is_outer, sp_move + sp_err, torch.zeros_like(score))
    return score * mvm


def _pick_best_mv(elig_row: list[bool], score_row: list[float], rng: random.Random) -> int:
    cands = [j for j, ok in enumerate(elig_row) if ok]
    if not cands:
        return -1
    return max(cands, key=lambda j: (score_row[j], rng.random()))


def _attach_fault(batch: ProcessBatch, extra: FaultSpec) -> ProcessBatch:
    if batch.faults is not None and batch.faults.n_slots > 0:
        return batch.with_faults(FaultSpec.combine([batch.faults.to(batch.device, batch.dtype), extra]))
    return batch.with_faults(extra)


@torch.no_grad()
def build_branch_b_perturbation(
    batch_A: ProcessBatch,
    state_A: SimState,
    k_fork: int,
    H_rec: int,
    rng: random.Random,
    *,
    mv_activity: Optional[torch.Tensor] = None,
    mode_override: Optional[str] = None,
    readback_delay_prob: float = 0.30,
) -> tuple[ProcessBatch, ProcessBatch, SimState, dict[str, Any]]:
    """Construct Branch B perturbation `(batch_B_pert, batch_B_post, state_B, meta)` at `k_fork`.

    Guarantees `obs_B[k_fork] == obs_A[k_fork]` bit-exact across ALL modes:
      - Regime 1 (65%): `transient_slew_stick` (1a, all units) or `transient_cmd_delay` (1b, wired).
      - Regime 2 (35%): `persistent_slew_lag` (2a, unwired/direct/built_in) or
                        `persistent_sluggish_inner_pi` (2b, wired `outer_pi_sp`, bumpless integrator).
    """
    dev, dt = batch_A.device, batch_A.dtype
    B_p, C, M = int(batch_A.n), int(batch_A.ncv), int(batch_A.nmv)
    state_B = state_A.clone()
    w_A = batch_A.wiring_spec
    ws_A = state_A.wiring_state
    is_wired = (w_A is not None) and (ws_A is not None)

    if mode_override == "none":
        meta = {
            "regime": torch.zeros(B_p, dtype=torch.long, device=dev),
            "mode_names": tuple("none" for _ in range(B_p)),
            "pert_mv_plant": torch.full((B_p,), -1, dtype=torch.long, device=dev),
            "l_pert": torch.zeros(B_p, dtype=torch.long, device=dev),
            "l_pert_switch": 0,
            "is_outer_pert": torch.zeros(B_p, dtype=torch.bool, device=dev),
            "inner_pv_plant": torch.full((B_p,), -1, dtype=torch.long, device=dev),
            "readback_delayed": torch.zeros(B_p, dtype=torch.bool, device=dev),
        }
        return batch_A, batch_A, state_B, meta

    mvm_b = batch_A.c["mvm"].to(dev) > 0.5
    t_k = batch_A.task(batch_A.seg_at(k_fork), k_fork)
    open_u = ((t_k["uhi"].to(dev) - t_k["ulo"].to(dev)) > 1e-4) & (batch_A.c["slew"].to(dev) > 0.0)
    writable = mvm_b & open_u
    is_outer = torch.zeros((B_p, M), dtype=torch.bool, device=dev)
    pending_to_A = torch.zeros((B_p, M), dtype=torch.bool, device=dev)
    q_depth = 0
    if is_wired:
        assert w_A is not None and ws_A is not None
        is_outer = (w_A.role_id.to(dev) == ROLE_OUTER_PI_SP) & mvm_b
        eff_to_A = _effective_ack_timeout_ticks(w_A, dev)
        _, _, pending_to_A = _compute_pending_stats(
            ws_A.in_flight,
            auth_epoch=ws_A.auth_epoch,
            active_write_tag_id=ws_A.active_write_tag_id,
            eff_ack_timeout_ticks=eff_to_A,
            k=int(k_fork),
            last_settled_timed_out=ws_A.last_settled_timed_out,
        )
        auth_ok = ws_A.remote_auth.to(dev) & (~ws_A.local_manual.to(dev))
        not_unconf = w_A.in_flight_policy_id.to(dev) != IN_FLIGHT_UNCONFIRMED
        ack_ok = ws_A.last_ack_ok.to(dev) & (~pending_to_A)
        outer_open = (~w_A.has_sp_lo.to(dev)) | (~w_A.has_sp_hi.to(dev)) | ((w_A.sp_hi.to(dev) - w_A.sp_lo.to(dev)) > 1e-4)
        writable = mvm_b & auth_ok & not_unconf & ack_ok & torch.where(is_outer, outer_open, open_u)
        q_depth = int(ws_A.in_flight.depth)

    scores = (
        mv_activity.to(device=dev, dtype=torch.float32)
        if mv_activity is not None
        else _default_mv_activity(batch_A, state_A, k_fork)
    )
    scores_cpu = scores.detach().cpu().tolist()
    wr_cpu = writable.detach().cpu().tolist()
    mvm_cpu = mvm_b.detach().cpu().tolist()
    outer_cpu = is_outer.detach().cpu().tolist()

    # Decide target regime/mode family
    if mode_override is not None:
        if mode_override not in (
            "transient_slew_stick", "transient_cmd_delay", "persistent_slew_lag", "persistent_sluggish_inner_pi"
        ):
            raise ValueError(f"Unknown mode_override={mode_override!r}")
        if mode_override == "transient_cmd_delay" and not is_wired:
            raise ValueError("mode_override='transient_cmd_delay' requires wired batch_A")
        if mode_override == "persistent_sluggish_inner_pi" and not is_wired:
            raise ValueError("mode_override='persistent_sluggish_inner_pi' requires wired batch_A")
        want_regime = 1 if mode_override.startswith("transient_") else 2
        want_1b = mode_override == "transient_cmd_delay"
    else:
        want_regime = 1 if rng.random() < 0.65 else 2
        want_1b = (want_regime == 1) and is_wired and (q_depth >= 3) and (rng.random() < 0.50)

    regime_u = torch.full((B_p,), want_regime, dtype=torch.long, device=dev)
    pert_mv_l: list[int] = [-1] * B_p
    l_pert_l: list[int] = [0] * B_p
    mode_names: list[str] = ["none"] * B_p
    is_outer_pert_l: list[bool] = [False] * B_p
    inner_pv_l: list[int] = [-1] * B_p
    rb_delayed_l: list[bool] = [False] * B_p

    # Pre-allocate optional 1-slot FaultSpec vectors
    f_active = torch.zeros(B_p, dtype=torch.bool, device=dev)
    f_kind = torch.full((B_p,), FAULT_SLEW_DEGRADE, dtype=torch.long, device=dev)
    f_mv_idx = torch.full((B_p,), -1, dtype=torch.long, device=dev)
    f_dur = torch.ones(B_p, dtype=torch.long, device=dev)
    f_param = torch.ones(B_p, dtype=dt, device=dev)

    w_B = w_A.clone() if is_wired else None
    w_B_modified = False
    aa_B = batch_A.c["aa"].clone() if (not is_wired and "aa" in batch_A.c) else None
    aa_modified = False
    l_pert_switch = 0

    if want_regime == 1:
        l_delay_batch = rng.choice((1, 2)) if want_1b else 0
        delay_elig_cpu: Optional[list[list[bool]]] = None
        if want_1b:
            assert w_A is not None
            per_t = w_A.period_ticks.to(dev).clamp_min(1)
            win_soon = ((int(k_fork) % per_t) == 0) | ((l_delay_batch >= 2) & (((int(k_fork) + 1) % per_t) == 0))
            delay_ok = writable & (~pending_to_A) & (w_A.delay_ticks.to(dev) < (q_depth - 2)) & win_soon
            if mode_override == "transient_cmd_delay":
                # Allow any writable port with headroom when explicitly requested in tests
                delay_ok = delay_ok | (writable & (~pending_to_A) & (w_A.delay_ticks.to(dev) < (q_depth - 2)))
            delay_elig_cpu = delay_ok.detach().cpu().tolist()

        for u in range(B_p):
            m_d = _pick_best_mv(delay_elig_cpu[u], scores_cpu[u], rng) if (want_1b and delay_elig_cpu is not None) else -1
            if m_d >= 0 and w_B is not None:
                d_add = rng.choice((1, 2))
                old_d = int(w_B.delay_ticks[u, m_d].item())
                new_d = min(old_d + d_add, q_depth - 2)
                d_eff = max(0, new_d - old_d)
                w_B.delay_ticks[u, m_d] = new_d
                old_ato = int(w_B.ack_timeout_ticks[u, m_d].item())
                if old_ato >= 0:
                    w_B.ack_timeout_ticks[u, m_d] = old_ato + d_eff
                w_B_modified = True
                pert_mv_l[u] = m_d
                l_pert_l[u] = l_delay_batch
                l_pert_switch = l_delay_batch
                mode_names[u] = "transient_cmd_delay"
            else:
                m_f = _pick_best_mv(wr_cpu[u], scores_cpu[u], rng)
                if m_f < 0:
                    m_f = _pick_best_mv(mvm_cpu[u], scores_cpu[u], rng)
                if m_f >= 0:
                    lp = rng.choice((1, 2, 3))
                    use_stick = rng.random() < 0.30
                    f_active[u] = True
                    f_kind[u] = FAULT_STICK if use_stick else FAULT_SLEW_DEGRADE
                    f_mv_idx[u] = m_f
                    f_dur[u] = lp
                    f_param[u] = 0.0 if use_stick else rng.uniform(0.15, 0.45)
                    pert_mv_l[u] = m_f
                    l_pert_l[u] = lp
                    mode_names[u] = "transient_slew_stick"
                else:
                    regime_u[u] = 0
    else:
        # Regime 2: Persistent degradation (exactly 1 active writable MV per unit)
        assert state_B is not None
        kp_ok_cpu = (w_A.kp.to(dev).abs() > 1e-6).detach().cpu().tolist() if is_wired and w_A is not None else None
        pert_outer_mask = torch.zeros((B_p, M), dtype=torch.bool, device=dev)
        for u in range(B_p):
            outer_elig = [
                bool(wr_cpu[u][j] and outer_cpu[u][j] and (kp_ok_cpu[u][j] if kp_ok_cpu is not None else False))
                for j in range(M)
            ]
            use_2b = (
                is_wired
                and (mode_override != "persistent_slew_lag")
                and any(outer_elig)
            )
            if use_2b and w_B is not None:
                m_o = _pick_best_mv(outer_elig, scores_cpu[u], rng)
                s_kp = rng.uniform(0.35, 0.65)
                s_ti = rng.uniform(1.5, 3.0)
                w_B.kp[u, m_o] = w_B.kp[u, m_o] * s_kp
                w_B.ti[u, m_o] = w_B.ti[u, m_o] * s_ti
                pert_outer_mask[u, m_o] = True
                w_B_modified = True
                # Optional 30% delayed readback (NORMAL -> DELAYED, delay_ticks <= ring_depth - 1)
                ws_B_cur = state_B.wiring_state
                if (
                    w_B.readback_spec is not None
                    and ws_B_cur is not None
                    and ws_B_cur.readback_buf is not None
                    and int(w_B.readback_spec.mode[u, m_o].item()) == READBACK_MODE_NORMAL
                ):
                    max_d = min(int(w_B.readback_spec.ring_depth), int(ws_B_cur.readback_buf.depth)) - 1
                    if max_d >= 1 and rng.random() < float(readback_delay_prob):
                        w_B.readback_spec.mode[u, m_o] = READBACK_MODE_DELAYED
                        w_B.readback_spec.delay_ticks[u, m_o] = min(2, max_d)
                        rb_delayed_l[u] = True
                pert_mv_l[u] = m_o
                is_outer_pert_l[u] = True
                inner_pv_l[u] = int(w_B.inner_pv_idx[u, m_o].item())
                mode_names[u] = "persistent_sluggish_inner_pi"
            else:
                non_outer_wr = [bool(wr_cpu[u][j] and (not outer_cpu[u][j])) for j in range(M)]
                m_s = _pick_best_mv(non_outer_wr, scores_cpu[u], rng)
                if m_s < 0:
                    m_s = _pick_best_mv(wr_cpu[u], scores_cpu[u], rng)
                if m_s < 0:
                    m_s = _pick_best_mv(mvm_cpu[u], scores_cpu[u], rng)
                if m_s >= 0:
                    f_active[u] = True
                    f_kind[u] = FAULT_SLEW_DEGRADE
                    f_mv_idx[u] = m_s
                    f_dur[u] = int(H_rec) + 16
                    f_param[u] = rng.uniform(0.25, 0.55)
                    # Slow actuator lag ONLY on unwired units (avoiding wired oracle stem_ok=False hold trap!)
                    if (not is_wired) and aa_B is not None:
                        tau_mult = rng.uniform(2.0, 3.5)
                        aa_old = float(aa_B[u, m_s].item())
                        tau_old = (-1.0 / math.log(max(min(aa_old, 0.9999), 1e-6))) if aa_old > 1e-6 else 1.0
                        aa_B[u, m_s] = max(0.55, min(0.92, math.exp(-1.0 / (tau_old * tau_mult))))
                        aa_modified = True
                    pert_mv_l[u] = m_s
                    if is_wired and w_A is not None and outer_cpu[u][m_s]:
                        is_outer_pert_l[u] = True
                        inner_pv_l[u] = int(w_A.inner_pv_idx[u, m_s].item())
                    mode_names[u] = "persistent_slew_lag"
                else:
                    regime_u[u] = 0

        # Exact bumpless integrator re-anchoring for Mode 2b so u_pi_B(k_fork) == u_pi_A(k_fork) identically
        if bool(pert_outer_mask.any().item()) and w_A is not None and w_B is not None and state_B.wiring_state is not None:
            ws_B = state_B.wiring_state
            int_dt = ws_B.integrator.dtype
            pv_idx_safe = w_B.inner_pv_idx.to(dev).clamp(0, max(C - 1, 0))
            pv_fork = torch.gather(state_B.yt.to(dev, int_dt), 1, pv_idx_safe)
            kp_A_t = w_A.kp.to(dev, int_dt)
            kp_B_t = w_B.kp.to(dev, int_dt)
            ws_B.integrator = torch.where(
                pert_outer_mask,
                ws_B.integrator + (kp_A_t - kp_B_t) * (ws_B.effective_sp.to(dev, int_dt) - pv_fork),
                ws_B.integrator,
            )

    # Assemble batch_B_pert and batch_B_post without mutating batch_A
    batch_B_pert = batch_A
    if aa_modified and aa_B is not None:
        batch_B_pert = copy.copy(batch_B_pert)
        batch_B_pert.meta = dict(batch_A.meta)
        batch_B_pert.c = dict(batch_A.c)
        batch_B_pert.c["aa"] = aa_B
    if w_B_modified and w_B is not None:
        batch_B_pert = batch_B_pert.with_wiring(w_B)
    has_extra_fault = bool(f_active.any().item())
    if has_extra_fault:
        extra_f = FaultSpec.from_single(
            batch_size=B_p,
            ncv=C,
            nmv=M,
            kind=FAULT_SLEW_DEGRADE,
            k0=int(k_fork),
            dur=f_dur,
            mv_idx=f_mv_idx,
            param=f_param,
            active=f_active,
            device=dev,
            dtype=dt,
        )
        extra_f.kind = f_kind[:, None]
        batch_B_pert = _attach_fault(batch_B_pert, extra_f)

    if want_regime == 1 and l_pert_switch > 0:
        batch_B_post = batch_A if (not has_extra_fault and not aa_modified) else batch_B_pert.with_wiring(w_A)
    else:
        batch_B_post = batch_B_pert

    meta = {
        "regime": regime_u,
        "mode_names": tuple(mode_names),
        "pert_mv_plant": torch.tensor(pert_mv_l, dtype=torch.long, device=dev),
        "l_pert": torch.tensor(l_pert_l, dtype=torch.long, device=dev),
        "l_pert_switch": int(l_pert_switch),
        "is_outer_pert": torch.tensor(is_outer_pert_l, dtype=torch.bool, device=dev),
        "inner_pv_plant": torch.tensor(inner_pv_l, dtype=torch.long, device=dev),
        "readback_delayed": torch.tensor(rb_delayed_l, dtype=torch.bool, device=dev),
    }
    return batch_B_pert, batch_B_post, state_B, meta


@torch.no_grad()
def collect_paired_recovery_traj(
    *,
    policy: M6Policy,
    m6_cfg: M6Config,
    batch_A: ProcessBatch,
    snap: PairedForkSnapshot,
    main_traj_cpu: Mapping[str, Any],
    prior_single: torch.Tensor,
    prior_mode: str,
    gauge_single: Optional[GaugeAugBatch],
    H_rec: int,
    oracle_horizon: int,
    guard_mode: str,
    calm: bool,
    wcl_tanh_cap: float,
    omni_wcl_whole_unit: bool,
    id_ticks: int,
    device: torch.device,
    ac_type: str,
    use_bf16: bool,
    rng: random.Random,
    mask_obs_fn: Callable[[Mapping[str, Any], torch.Tensor, str], Mapping[str, Any]],
    mode_override: Optional[str] = None,
    eps_obs: float = DEFAULT_OBS_DIV_EPS,
    return_debug: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run coupled `(A, B)` recovery rollouts from `snap.k_fork` with two independent WCL-Oracles."""
    sim_dev = batch_A.device
    dev = device
    fp64 = dev.type == "cpu"
    B_p, C, M = int(batch_A.n), int(batch_A.ncv), int(batch_A.nmv)
    k_fork = int(snap.k_fork)
    H = max(1, int(H_rec))
    unpaired = prior_mode == "none"
    obs_v, act_s = m6_cfg.obs_version, m6_cfg.action_space
    is_box_v2 = act_s == "box_v2"
    b_lin = float(getattr(m6_cfg, "box_v2_linear", BOX_V2_LINEAR))
    b_cub = float(getattr(m6_cfg, "box_v2_cubic", BOX_V2_CUBIC))
    need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
    exec_chs = EXEC_MV_CHS_V2 if obs_v in CLEAN_OBS_VERSIONS else EXEC_MV_CHS_LEGACY

    state_A = snap.state_fork.clone()
    batch_B_pert, batch_B_post, state_B, pert_meta = build_branch_b_perturbation(
        batch_A, state_A, k_fork, H, rng, mode_override=mode_override
    )
    l_pert_switch = int(pert_meta["l_pert_switch"])
    l_pert_u = pert_meta["l_pert"].to(dev)
    regime_u = pert_meta["regime"].to(dev)
    transient_exp_ticks = {int(v) for v in l_pert_u.tolist() if int(v) > 0}
    if l_pert_switch > 0:
        transient_exp_ticks.add(l_pert_switch)

    art3_single = compute_art3_identifiable_mask(prior_single, teacher_kind="oracle_m2", prior_mode=prior_mode, device=dev)
    outer_pi_single = compute_outer_pi_sp_mask(batch_A, device=dev)
    outer_pi_u = outer_pi_single.any(dim=-1)
    cap_mask_single = outer_pi_u[:, None].expand(B_p, M) if bool(omni_wcl_whole_unit) else outer_pi_single

    # Two strictly independent WCL-Oracles: zero teacher mismatch & zero cross-branch relin leakage
    oracle_A = AdaptiveCausalOracleM2(
        horizon=int(oracle_horizon), replan_every=1, fast_linear_kernels=True, wired_closed_loop=True
    )
    oracle_B = AdaptiveCausalOracleM2(
        horizon=int(oracle_horizon), replan_every=1, fast_linear_kernels=True, wired_closed_loop=True
    )
    oracle_A.reset(batch_A)
    oracle_B.reset(batch_B_pert)

    # Shared prefix recurrent state (snapshotted directly when student-rolled, else warmed up from CPU prefix)
    pair_idx_cpu = snap.pair_idx.detach().cpu().long()
    pol_st_single: Optional[M6State] = None
    if snap.pol_st_fork is not None:
        pol_st_single = snap.pol_st_fork
    elif k_fork > 0:
        pref_in = tuple(main_traj_cpu[k].index_select(0, pair_idx_cpu)[:, :k_fork].to(dev) for k in _SEQ_KEYS)
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
            pol_st_single = policy.forward_seq(*pref_in, state=None)["state"].detach()
    pol_st_pair: Optional[M6State] = None

    obs_tr_A = clone_obs_tracker(snap.obs_tr_fork)
    obs_tr_B = clone_obs_tracker(snap.obs_tr_fork)

    seq_A: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    seq_B: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    ora_A_l, ora_B_l, auth_A_l, auth_B_l = [], [], [], []
    alive_A_l, alive_B_l, clean_A_l, clean_B_l = [], [], [], []
    ucap_A_l, ucap_B_l, tr_A_l, tr_B_l = [], [], [], []
    dbg_a_stu_A: list[torch.Tensor] = []
    dbg_a_stu_B: list[torch.Tensor] = []
    dbg_a_can_pair: list[torch.Tensor] = []
    dbg_d_diff_max, dbg_od_diff_max = 0.0, 0.0
    dbg_obs0_diff_max, dbg_act0_diff_max = 0.0, 0.0

    def _query_branch_oracle(
        oracle_br: AdaptiveCausalOracleM2,
        batch_br: ProcessBatch,
        state_br: SimState,
        obs_br: Mapping[str, Any],
        s_sign_br: torch.Tensor,
        mm_br: torch.Tensor,
        k_sim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_clean = compute_obs_clean_mask(batch_br, state_br, obs_br, k_sim, teacher_kind="oracle_m2", device=dev)
        if batch_br.cap is not None:
            cu_p = (batch_br.cap.active_at(k_sim) & (~oracle_br._observable_cap_mask(batch_br, state_br, k_sim))).to(torch.float32)
            cap_unobs = ((permute_action(cu_p, batch_br.mv_perm) > 0.5) if batch_br.mv_perm is not None else (cu_p > 0.5)).to(dev)
        else:
            cap_unobs = torch.zeros((B_p, M), device=dev, dtype=torch.bool)
        if unpaired and k_sim < _BLIND_START:
            oracle_br.ensure_linearized(batch_br, state_br, k_sim)
            tr_step = (
                oracle_br._wired_trusted_pub.to(dev, dtype=torch.bool)
                if oracle_br._wired_trusted_pub is not None
                else torch.ones((B_p, M), device=dev, dtype=torch.bool)
            )
            a_o_pub = torch.zeros((B_p, M), device=dev, dtype=torch.float32)
            auth_br, _ = compute_public_write_auth_and_clip(obs_br, a_o_pub, device=dev, unbatched=False, use_fp64=fp64)
            a_o_can = torch.zeros((B_p, M), device=dev, dtype=torch.float32)
        else:
            mv_conf_raw = obs_br.get("mv_confirmed")
            mv_conf_t = (
                (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
                else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
            ) if mv_conf_raw is not None else torch.ones((B_p, M), device=dev, dtype=torch.bool)
            a_oc_r, _ = oracle_br.query(batch_br, state_br, k_sim, s_sign_br, mm_br * mv_conf_t.float())
            tr_step = (
                oracle_br._wired_trusted_pub.to(dev, dtype=torch.bool)
                if oracle_br._wired_trusted_pub is not None
                else torch.ones((B_p, M), device=dev, dtype=torch.bool)
            )
            a_pub_r = (a_oc_r.to(dev) * s_sign_br).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step, 0.0)
            auth_br, a_o_pub = compute_public_write_auth_and_clip(obs_br, a_pub_r, device=dev, unbatched=False, use_fp64=fp64)
            if wcl_tanh_cap > 0.0:
                capped = wcl_tanh_cap * torch.tanh(a_o_pub / wcl_tanh_cap)
                a_o_pub = torch.where(cap_mask_single, capped, a_o_pub)
            a_o_pub = a_o_pub.masked_fill(~tr_step, 0.0)
            a_o_can = torch.where(tr_step, (a_o_pub * s_sign_br * mm_br).clamp(-1.0, 1.0), torch.zeros_like(a_o_pub))
        if is_box_v2:
            d_box = slew_action_to_box_v2(
                a_o_can, obs_br, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
            ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            ora_tgt = box_v2_to_y(d_box, linear=b_lin, cubic=b_cub)
        else:
            ora_tgt = sim_action_to_gauge(a_o_can, gauge_single)
        return ora_tgt, auth_br, obs_clean, cap_unobs, tr_step

    def _exec_branch_student(
        out_sub: torch.Tensor,
        obs_br: Mapping[str, Any],
        obs_br_stu: Mapping[str, Any],
        obs_tr_br: M6ObsTracker,
        alive_br: torch.Tensor,
    ) -> tuple[torch.Tensor, M6ObsTracker]:
        if is_box_v2:
            db = out_sub.float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            a_sim = box_v2_to_slew_action(db, obs_br, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev)
            auth_s, a_stu = compute_public_write_auth_and_clip(obs_br, a_sim, device=dev, unbatched=False, use_fp64=fp64)
            exec_br = a_stu * alive_br[:, None].float()
            du_req = clip_delta_box_to_bounds(db, obs_br, auth_s & alive_br[:, None], device=dev, dtype=torch.float32)
            return exec_br, obs_tr_br.with_prev_act(sim_action_to_gauge(exec_br, gauge_single), prev_du_req_box=du_req)
        a_raw = out_sub.float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        obs_clip_in = obs_br_stu if gauge_single is not None else obs_br
        _, a_stu_g = compute_public_write_auth_and_clip(obs_clip_in, a_raw, device=dev, unbatched=False, use_fp64=fp64)
        if gauge_single is not None:
            _, a_stu = compute_public_write_auth_and_clip(
                obs_br, gauge_action_to_sim(a_stu_g, gauge_single), device=dev, unbatched=False, use_fp64=fp64
            )
        else:
            a_stu = a_stu_g
        exec_br = a_stu * alive_br[:, None].float()
        pa_g = a_stu_g * alive_br[:, None].float()
        if need_box_tr:
            du_req = slew_action_to_box_v2(
                pa_g, obs_clip_in, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
            )
            return exec_br, obs_tr_br.with_prev_act(pa_g, prev_du_req_box=du_req)
        return exec_br, obs_tr_br.with_prev_act(pa_g)

    for r in range(H):
        k_sim = k_fork + r
        batch_B_eff = batch_B_post if (l_pert_switch > 0 and r >= l_pert_switch) else batch_B_pert
        if r in transient_exp_ticks:
            oracle_B.reset(batch_B_eff)

        obs_A = hflash_observe(batch_A, state_A, k_sim, units="normalized", unpaired=unpaired)
        obs_B = hflash_observe(batch_B_eff, state_B, k_sim, units="normalized", unpaired=unpaired)
        obs_A_m = mask_obs_fn(obs_A, prior_single, prior_mode)
        obs_B_m = mask_obs_fn(obs_B, prior_single, prior_mode)
        obs_A_stu = apply_gauge_to_obs(obs_A_m, gauge_single)
        obs_B_stu = apply_gauge_to_obs(obs_B_m, gauge_single)

        feats_A = extract_m6_step_features(
            obs_A_stu, obs_tr_A, units="normalized", use_nominal_slew=m6_cfg.use_nominal_slew,
            obs_version=obs_v, action_space=act_s, device=dev,
        )
        feats_B = extract_m6_step_features(
            obs_B_stu, obs_tr_B, units="normalized", use_nominal_slew=m6_cfg.use_nominal_slew,
            obs_version=obs_v, action_space=act_s, device=dev,
        )
        obs_tr_A, obs_tr_B = feats_A[7], feats_B[7]
        for k_nm, fa, fb in zip(_SEQ_KEYS, feats_A[:7], feats_B[:7]):
            seq_A[k_nm].append(fa)
            seq_B[k_nm].append(fb)

        if r == 0:
            dbg_obs0_diff_max = max(
                float((feats_B[0] - feats_A[0]).abs().max().item()),
                float((feats_B[1] - feats_A[1]).abs().max().item()),
            )

        alive_A = (~(state_A.fail | state_A.tripped)).to(device=dev, dtype=torch.bool)
        alive_B = (~(state_B.fail | state_B.tripped)).to(device=dev, dtype=torch.bool)
        ora_A_t, auth_A_t, cln_A_t, ucp_A_t, tr_A_t = _query_branch_oracle(
            oracle_A, batch_A, state_A, obs_A, feats_A[5], feats_A[4], k_sim
        )
        ora_B_t, auth_B_t, cln_B_t, ucp_B_t, tr_B_t = _query_branch_oracle(
            oracle_B, batch_B_eff, state_B, obs_B, feats_B[5], feats_B[4], k_sim
        )
        ora_A_l.append(ora_A_t); ora_B_l.append(ora_B_t)
        auth_A_l.append(auth_A_t); auth_B_l.append(auth_B_t)
        alive_A_l.append(alive_A); alive_B_l.append(alive_B)
        clean_A_l.append(cln_A_t); clean_B_l.append(cln_B_t)
        ucap_A_l.append(ucp_A_t); ucap_B_l.append(ucp_B_t)
        tr_A_l.append(tr_A_t); tr_B_l.append(tr_B_t)

        out_act_key = "delta_box_pub" if is_box_v2 else "a_pub"
        if r == 0 and all(torch.equal(fa, fb) for fa, fb in zip(feats_A[:7], feats_B[:7])):
            # Single-pass step on B_p guarantees bit-exact 0.0 action & post-fork state across A and B
            # regardless of BLAS/cuBLAS batched row-lane rounding, and never mutates snap.pol_st_fork.
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                out_0 = policy.step(*feats_A[:7], pol_st_single, inplace_state=False)
            pol_st_pair = M6Policy.clone_expand_state(out_0["state"], 2)
            out_a_sub = out_0[out_act_key]
            out_b_sub = out_a_sub.clone()
            a_can_dbg_r = out_0["a_can"].float().repeat_interleave(2, dim=0)
        else:
            if r == 0:
                pol_st_pair = M6Policy.clone_expand_state(pol_st_single, 2) if pol_st_single is not None else None
            feats_pair = tuple(_interleave_ab(fa, fb) for fa, fb in zip(feats_A[:7], feats_B[:7]))
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                out_pair = policy.step(*feats_pair, pol_st_pair, inplace_state=True)
            pol_st_pair = out_pair["state"]
            out_p = out_pair[out_act_key]
            out_a_sub, out_b_sub = out_p[0::2], out_p[1::2]
            a_can_dbg_r = out_pair["a_can"].float()

        exec_A, obs_tr_A = _exec_branch_student(out_a_sub, obs_A, obs_A_stu, obs_tr_A, alive_A)
        exec_B, obs_tr_B = _exec_branch_student(out_b_sub, obs_B, obs_B_stu, obs_tr_B, alive_B)
        if r == 0:
            dbg_act0_diff_max = float((exec_B - exec_A).abs().max().item())
        if return_debug:
            dbg_a_stu_A.append(exec_A.detach().cpu())
            dbg_a_stu_B.append(exec_B.detach().cpu())
            dbg_a_can_pair.append(a_can_dbg_r.detach().cpu())

        state_A, _ = hflash_step(
            batch_A, state_A, exec_A.to(sim_dev, batch_A.dtype), k_sim, guard_mode=guard_mode, calm=calm, unpermute=True
        )
        state_B, _ = hflash_step(
            batch_B_eff, state_B, exec_B.to(sim_dev, batch_B_eff.dtype), k_sim, guard_mode=guard_mode, calm=calm, unpermute=True
        )
        if state_A.d.numel() > 0:
            dbg_d_diff_max = max(dbg_d_diff_max, float((state_B.d - state_A.d).abs().max().item()))
        if state_A.od.numel() > 0:
            dbg_od_diff_max = max(dbg_od_diff_max, float((state_B.od - state_A.od).abs().max().item()))

    # Strict leak-free causal observability gate computed directly on encoded public (cv_feat, mv_feat)
    cv_A_t = torch.stack(seq_A["cv_feat"], dim=1)
    cv_B_t = torch.stack(seq_B["cv_feat"], dim=1)
    mv_A_t = torch.stack(seq_A["mv_feat"], dim=1)
    mv_B_t = torch.stack(seq_B["mv_feat"], dim=1)
    mm_A_t = torch.stack(seq_A["mv_mask"], dim=1)
    mm_B_t = torch.stack(seq_B["mv_mask"], dim=1)

    mv_diff_m = (mv_B_t[:, :, :, exec_chs] - mv_A_t[:, :, :, exec_chs]).abs().amax(dim=-1)  # (B_p, H, M)
    cv_diff_c = (cv_B_t[:, :, :, CV_OBS_CHS] - cv_A_t[:, :, :, CV_OBS_CHS]).abs().amax(dim=-1)  # (B_p, H, C)
    r_idx = torch.arange(H, device=dev, dtype=torch.long)[None, :]

    # Regime 1: observable once r >= L_pert and public features have visibly diverged at least once
    obs_div_u = (mv_diff_m.amax(dim=-1) > float(eps_obs)) | (cv_diff_c.amax(dim=-1) > float(eps_obs))
    div_count_u = obs_div_u.long().cumsum(dim=1)
    obs_ok_r1 = (r_idx >= l_pert_u[:, None].clamp_min(1)) & (div_count_u >= 1)

    # Regime 2: map canonical m_pert (and inner_pv_idx for outer_pi_sp) -> public indices via inverse perms
    inv_mv = _invert_perm(batch_A.mv_perm, B_p, M, dev)
    inv_row = _invert_perm(batch_A.row_perm, B_p, C, dev)
    ar_bp = torch.arange(B_p, device=dev, dtype=torch.long)
    m_pert_c = pert_meta["pert_mv_plant"].to(dev)
    has_m_pert = (m_pert_c >= 0) & (m_pert_c < M)
    m_pert_pub = inv_mv[ar_bp, m_pert_c.clamp(0, max(M - 1, 0))]
    mv_pert_diff = mv_diff_m[ar_bp, :, m_pert_pub]  # (B_p, H)

    is_outer_pert = pert_meta["is_outer_pert"].to(dev)
    pv_c = pert_meta["inner_pv_plant"].to(dev)
    has_valid_pv = is_outer_pert & (pv_c >= 0) & (pv_c < C)
    pv_pub = inv_row[ar_bp, pv_c.clamp(0, max(C - 1, 0))]
    cv_pv_diff = cv_diff_c[ar_bp, :, pv_pub]  # (B_p, H)

    pert_div_u = has_m_pert[:, None] & (
        (mv_pert_diff > float(eps_obs)) | (has_valid_pv[:, None] & (cv_pv_diff > float(eps_obs)))
    )
    l_id = max(1, int(id_ticks))
    obs_ok_r2 = (r_idx >= l_id) & (pert_div_u.long().cumsum(dim=1) >= l_id)

    branch_obs_ok_B = torch.where(
        (regime_u == 1)[:, None],
        obs_ok_r1,
        torch.where((regime_u == 2)[:, None], obs_ok_r2, torch.zeros_like(obs_ok_r1)),
    )
    branch_obs_ok_B[:, 0] = False  # strictly never observable at k_fork!

    k_vec = torch.arange(k_fork, k_fork + H, device=dev, dtype=torch.long)[None, :, None]
    known_single = art3_single[:, None, :] | (k_vec >= _BLIND_START)

    def _wcl_act_mask(
        auth_l: list[torch.Tensor],
        mm_t: torch.Tensor,
        alive_l: list[torch.Tensor],
        clean_l: list[torch.Tensor],
        ucap_l: list[torch.Tensor],
        tr_l: list[torch.Tensor],
    ) -> torch.Tensor:
        tr_all = torch.stack(tr_l, dim=1)
        untrusted_opi = outer_pi_single[:, None, :] & (~tr_all)
        port_ok = tr_all | untrusted_opi
        known_eff = known_single | (untrusted_opi if not unpaired else torch.zeros_like(untrusted_opi))
        return (
            torch.stack(auth_l, dim=1)
            & (mm_t > 0.5)
            & torch.stack(alive_l, dim=1)[:, :, None]
            & torch.stack(clean_l, dim=1)[:, :, None]
            & known_eff
            & port_ok
            & (~torch.stack(ucap_l, dim=1))
        )

    act_mask_A = _wcl_act_mask(auth_A_l, mm_A_t, alive_A_l, clean_A_l, ucap_A_l, tr_A_l)
    act_mask_B = _wcl_act_mask(auth_B_l, mm_B_t, alive_B_l, clean_B_l, ucap_B_l, tr_B_l) & branch_obs_ok_B[:, :, None]
    # Keep ALL valid observable ports & ticks (including da_ora == 0!) so student learns BOTH recovery AND hold-same!
    pair_diff_mask = act_mask_A & act_mask_B

    pin_cpu = (dev.type == "cuda") and torch.cuda.is_available()

    def _to_cpu(t: torch.Tensor) -> torch.Tensor:
        c = t.detach().cpu()
        return c.pin_memory() if pin_cpu else c

    pair_traj: dict[str, Any] = {}
    for k_nm in _SEQ_KEYS:
        rec_pair_cpu = _interleave_ab(torch.stack(seq_A[k_nm], dim=1), torch.stack(seq_B[k_nm], dim=1)).detach().cpu()
        if k_fork > 0:
            pref_pair_cpu = main_traj_cpu[k_nm].index_select(0, pair_idx_cpu)[:, :k_fork].repeat_interleave(2, dim=0)
            full_t = torch.cat((pref_pair_cpu, rec_pair_cpu), dim=1)
        else:
            full_t = rec_pair_cpu
        pair_traj[k_nm] = full_t.pin_memory() if pin_cpu else full_t

    ora_pair = _interleave_ab(torch.stack(ora_A_l, dim=1), torch.stack(ora_B_l, dim=1))
    act_mask_pair = _interleave_ab(act_mask_A, act_mask_B)
    alive_pair = _interleave_ab(torch.stack(alive_A_l, dim=1), torch.stack(alive_B_l, dim=1))
    pair_traj.update({
        "pre_steps": int(k_fork),
        "dir_known": _to_cpu(art3_single.repeat_interleave(2, dim=0)),
        "outer_pi_bm": _to_cpu(outer_pi_single.repeat_interleave(2, dim=0)),
        "oracle_a_can": _to_cpu(ora_pair),
        "action_mask": _to_cpu(act_mask_pair),
        "pair_diff_mask": _to_cpu(pair_diff_mask),
        "alive_ctrl": _to_cpu(alive_pair),
        "has_linear": _to_cpu(torch.ones(2 * B_p, dtype=torch.float32)),
        "aux_targets": {},
        "rma_targets": {},
    })

    act_a_cnt = float(act_mask_A.float().sum().item())
    pd_cnt = float(pair_diff_mask.float().sum().item())
    stats: dict[str, Any] = {
        "b_pairs": B_p,
        "k_fork": k_fork,
        "h_rec": H,
        "sim_ticks": int(2 * B_p * H),
        "modes": pert_meta["mode_names"],
        "obs_frac": (pd_cnt / act_a_cnt) if act_a_cnt > 0.5 else 0.0,
        "obs0_diff_max": dbg_obs0_diff_max,
        "act0_diff_max": dbg_act0_diff_max,
        "d_diff_max": dbg_d_diff_max,
        "od_diff_max": dbg_od_diff_max,
    }
    if return_debug:
        stats["pert_meta"] = pert_meta
        stats["branch_obs_ok_B"] = branch_obs_ok_B.detach().cpu()
        stats["a_stu_A"] = torch.stack(dbg_a_stu_A, dim=1)
        stats["a_stu_B"] = torch.stack(dbg_a_stu_B, dim=1)
        stats["a_can_pair_step"] = torch.stack(dbg_a_can_pair, dim=1)
    return pair_traj, stats


__all__ = [
    "CV_OBS_CHS",
    "DEFAULT_OBS_DIV_EPS",
    "EXEC_MV_CHS_LEGACY",
    "EXEC_MV_CHS_V2",
    "PairedForkSnapshot",
    "build_branch_b_perturbation",
    "capture_paired_fork_snapshot",
    "choose_paired_fork_plan",
    "clone_obs_tracker",
    "collect_paired_recovery_traj",
    "select_obs_tracker",
]
