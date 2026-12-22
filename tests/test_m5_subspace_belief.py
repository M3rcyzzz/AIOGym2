"""Subspace-Identifiable POMDP Belief Verification Suite (`tests/test_m5_subspace_belief.py`).

Verifies the exact mathematical cure for the multi-MV partial-excitation and collinear-valve
identifiability counterexamples raised in `M3rcyzzz/AIOGym2#591#issuecomment-7950125278`:

  1. Exact Two-Valve Counterexample (`K_A = [+1.5, +1.5]` vs `K_B = [+1.5, -1.5]`):
     - Identical public initial state, unknown prior on both MVs, identical history moving ONLY
       MV 1 (`a_1 != 0, a_2 == 0`), handover locks MV 1 at rail (revoking write-auth) with target
       requiring `y` up.
     - (a) Exact same unordered 2-world set `{[+1.5,+1.5], [+1.5,-1.5]}`, exact `50/50` posterior
           (`|w - 0.5| < 1e-5`), bit-exact `0.0` DV column preservation, and `0.0` replay residual.
     - (b) `search_at_fork` (with and without `use_belief_grad_proposal` and with `cem_rounds=2`)
           produces identical `cand_weights` and `best_action` on Plant A & Plant B (`max_diff < 1e-5`).
     - (c) `compute_belief_averaged_gradient` gives `|g_2| < 1e-5` on MV 2 (zero Valve-2 leakage)
           while preserving strong `|g_1| > 0.1` on identified MV 1 when MV 1 has write-auth.
     - (d) After MV 2 executes a small probe move and produces a distinguishable readback, Plant A
           and Plant B posteriors cleanly separate (`w_0 > 0.90` on both) and select strictly
           opposite corrective MV 2 actions.
  2. Exact Collinear / Synchronized-Valves Counterexample (`K_A = [+1.2, +0.4]` vs `K_B = [+0.4, +1.2]`):
     - Identical synchronized excitation history (`Δu_1(t) == Δu_2(t)`), tested with BOTH equal
       slew `(0.06, 0.06)` and unequal slew `(0.05, 0.10)`, and BOTH unpermuted & permuted slots.
     - Verifies `R_sub = [[0, 1], [1, 0]]` swaps `K_1 <-> K_2` with `0.000` replay residual, exact
       `50/50` posterior, identical `search_at_fork` distribution (`max_diff < 1e-5`), and zero
       belief-averaged gradient leakage into the unidentified difference direction `v_null = [1, -1]/√2`.
  3. Multi-World (`W=4`), 3-Valve Partial Excitation, Strict-Nullspace Priority, 1D/2D `mv_perm`,
     Mixed Known/Unknown Priors, and Bit-Exact Zero Future Leakage.
"""
from __future__ import annotations

import math
from typing import Sequence

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import ObsV2State, build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search import (
    DiffProposalConfig,
    SearchConfig,
    build_belief_sister_worlds,
    compute_belief_averaged_gradient,
    search_at_fork,
)
from aio.m5_search.belief_forks import (
    _build_subspace_reflection_matrices,
    _compute_public_canon_mv_displacements,
)
from aio.m5_search.policy_init import apply_safe_near_zero_action_init
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import FaultSpec, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import permute_action


def _make_policy(seed: int = 77) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=32,
        patch=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    pol = M5Policy(cfg)
    apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


def _set_P_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, sh = batch.lay[key]
    batch.P[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _set_T_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, sh = batch.tlay[key]
    batch.T[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _build_clean_linear_plant(
    *,
    K_rows: Sequence[Sequence[float]],
    slew: Sequence[float],
    batch_size: int = 2,
    fork_tick: int = 12,
    handover_target: float = 0.75,
    lock_mv0_at_handover: bool = False,
    mv0_lock_pos: float = 0.5,
    mv_perm: torch.Tensor | None = None,
    row_perm: torch.Tensor | None = None,
    dv_k_val: float = 0.25,
    seed: int = 1001,
) -> ProcessBatch:
    """Build a clean, exact linear Hflash `ProcessBatch` with specified `K` and `slew`."""
    n_active_cv = len(K_rows)
    nmv = len(slew)
    ncv = max(n_active_cv, nmv, 2)
    b = int(batch_size)
    nseg = 2

    batch = PR.build(
        b,
        seed=seed,
        dims=(ncv, nmv, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=nseg,
        permute_slots=False,
        quiet=True,
    )
    batch.seg_k[:, 0] = 0
    batch.seg_k[:, 1] = int(fork_tick)
    batch.ramp.zero_()
    batch.hold_k.zero_()
    if batch.tgt_ramp is not None:
        batch.tgt_ramp.zero_()

    # Deterministic, clean linear plant flags (active tracked CVs 0..n_active_cv-1, active MVs 0..nmv-1)
    c = batch.c
    c["mvm"] = torch.ones((b, nmv), dtype=torch.float32)
    c["rowm"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["rowm"][:, :n_active_cv] = 1.0
    c["trk"] = c["rowm"].clone()
    c["prc"] = c["rowm"].clone()
    c["zon"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["dvr"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["integ"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["rst"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["nlag"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["warp"] = torch.zeros((b,), dtype=torch.float32)
    c["aa"] = torch.zeros((b, nmv), dtype=torch.float32)
    c["c_seat"] = torch.zeros((b, nmv), dtype=torch.float32)
    c["slew"] = torch.tensor(slew, dtype=torch.float32)[None, :].expand(b, nmv).clone()
    c["bandf"] = torch.full((b, ncv), 0.05, dtype=torch.float32)
    c["sband"] = torch.full((b, ncv), 0.05, dtype=torch.float32)
    c["as"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["quant"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["an_T"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["spike"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["bad"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["nw"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["cn_s"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["od_s"] = torch.zeros((b, ncv), dtype=torch.float32)
    c["dact"] = torch.zeros((b, batch.ndq), dtype=torch.float32)
    c["curve_kind"] = torch.zeros((b, ncv), dtype=torch.long)
    c["link"] = torch.zeros((b, ncv, nmv), dtype=torch.float32)
    c["link"][:, :n_active_cv, :] = 1.0
    c["psign"] = torch.zeros((b, nmv), dtype=torch.float32)

    # Identical clean first-order pair dynamics (p1r=-0.5, dead=0, gam=1, fs=fd=0, wa=0)
    nu = batch.nu
    K_mat = torch.zeros((b, nseg, ncv, nu), dtype=torch.float32)
    K_rows_t = torch.tensor(K_rows, dtype=torch.float32)  # (n_active_cv, nmv)
    K_mat[:, :, :n_active_cv, :nmv] = K_rows_t[None, None, :, :]
    if nu > nmv:
        # Non-zero trailing DV gain column to verify DV columns are never modified by R_sub
        K_mat[:, :, :n_active_cv, nmv:] = float(dv_k_val)

    _set_P_field(batch, "K", K_mat)
    _set_P_field(batch, "p1r", torch.full((b, nseg, ncv, nu), -0.5))
    _set_P_field(batch, "p1i", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "p2r", torch.full((b, nseg, ncv, nu), -2.0))
    _set_P_field(batch, "p2i", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "c0r", torch.ones((b, nseg, ncv, nu)))
    _set_P_field(batch, "c0i", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "c1r", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "c1i", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "dead", torch.zeros((b, nseg, ncv, nu)))
    _set_P_field(batch, "gam", torch.ones((b, nseg, nmv)))
    _set_P_field(batch, "fs", torch.zeros((b, nseg, nmv)))
    _set_P_field(batch, "fd", torch.zeros((b, nseg, nmv)))
    _set_P_field(batch, "tlag", torch.ones((b, nseg, ncv)))
    _set_P_field(batch, "wa", torch.zeros((b, nseg, ncv)))
    if "wb" in batch.lay:
        _set_P_field(batch, "wb", torch.full((b, nseg, ncv), 0.5))
    if "wc" in batch.lay:
        _set_P_field(batch, "wc", torch.full((b, nseg, ncv), 0.5))
    if "dlev" in batch.lay:
        _set_P_field(batch, "dlev", torch.zeros((b, nseg, batch.ndq)))

    # Identical equilibrium operating point: u0 = un0 = ue0 = 0.5, v0 = 0.5 -> bias = 0.5 - K @ ue0
    u0 = torch.full((b, nmv), 0.5, dtype=torch.float32)
    v0 = torch.zeros((b, ncv), dtype=torch.float32)
    v0[:, :n_active_cv] = 0.5
    batch.start["u"] = u0.clone()
    batch.start["un"] = u0.clone()
    batch.start["ue"] = u0.clone()
    batch.start["v"] = v0.clone()
    batch.start["tgt"] = v0.clone()

    bias_eq = v0[:, None, :] - (K_mat[:, :, :, :nmv] * u0[:, None, None, :]).sum(dim=-1)
    bias_eq[:, :, n_active_cv:] = 0.0
    _set_P_field(batch, "bias", bias_eq)
    c["bias"] = bias_eq[:, 0, :].clone()

    # Segment 0: hold at 0.5 with full MV authority [0, 1]
    # Segment 1 (at fork_tick): target shifts to handover_target; optionally lock MV 0 at mv0_lock_pos!
    tgt = torch.zeros((b, nseg, ncv), dtype=torch.float32)
    tgt[:, 0, :n_active_cv] = 0.5
    tgt[:, 1, :n_active_cv] = float(handover_target)
    _set_T_field(batch, "tgt", tgt)
    _set_T_field(batch, "rtgt", tgt)
    _set_T_field(batch, "scale", torch.full((b, nseg, ncv), 0.05))
    _set_T_field(batch, "cvw", torch.ones((b, nseg, ncv)))
    _set_T_field(batch, "lo", torch.full((b, nseg, ncv), -1e6))
    _set_T_field(batch, "hi", torch.full((b, nseg, ncv), 1e6))
    _set_T_field(batch, "plo", torch.zeros((b, nseg, ncv)))
    _set_T_field(batch, "phi", torch.ones((b, nseg, ncv)))
    _set_T_field(batch, "alo", torch.zeros((b, nseg, ncv)))
    _set_T_field(batch, "ahi", torch.zeros((b, nseg, ncv)))
    _set_T_field(batch, "blo", torch.zeros((b, nseg, ncv)))
    _set_T_field(batch, "bhi", torch.zeros((b, nseg, ncv)))

    ulo = torch.zeros((b, nseg, nmv), dtype=torch.float32)
    uhi = torch.ones((b, nseg, nmv), dtype=torch.float32)
    if lock_mv0_at_handover:
        ulo[:, 1, 0] = float(mv0_lock_pos)
        uhi[:, 1, 0] = float(mv0_lock_pos)
    _set_T_field(batch, "ulo", ulo)
    _set_T_field(batch, "uhi", uhi)

    if mv_perm is not None:
        batch.mv_perm = mv_perm.clone().long()
        # Recompute cached inverse permutation cleanly
        if batch.mv_perm.ndim == 1:
            inv = torch.empty_like(batch.mv_perm)
            inv[batch.mv_perm] = torch.arange(nmv, dtype=torch.long)
            batch._mv_perm_inv = inv
        else:
            inv = torch.empty_like(batch.mv_perm)
            inv.scatter_(-1, batch.mv_perm, torch.arange(nmv, dtype=torch.long)[None, :].expand_as(batch.mv_perm))
            batch._mv_perm_inv = inv
    if row_perm is not None:
        batch.row_perm = row_perm.clone().long()

    batch._has_non_monotone = False
    batch._has_all_mech = False
    return batch


def _roll_history(
    policy: M5Policy,
    batch: ProcessBatch,
    canon_actions: torch.Tensor,
    *,
    unpaired_obs: bool = True,
    calm: bool = True,
) -> tuple[SimState, ObsV2State, M5State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute `canon_actions (B, T, nmv)` (converted to public slot order) and collect exact prefix history."""
    b, t_len, nmv = canon_actions.shape
    ncv = batch.ncv
    dev = torch.device("cpu")

    st = hflash_reset(batch, calm=calm)
    obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=unpaired_obs)
    prior = build_prior_v2_from_public_obs(obs0, is_paired=(not unpaired_obs), device=dev, unbatched=False)
    dt = obs0["dt"].to(device=dev, dtype=torch.float32).reshape(b)

    obs_st = init_obs_v2_state(b, ncv, nmv, device=dev, dtype=torch.float32)
    m5_st = policy.init_state(b, ncv, nmv, device=dev)
    prev_req = torch.zeros((b, nmv), device=dev, dtype=torch.float32)

    exec_acts: list[torch.Tensor] = []
    obs_ys: list[torch.Tensor] = []
    valid_cvs: list[torch.Tensor] = []

    for t in range(t_len):
        obs_t = hflash_observe(batch, st, t, units="normalized", unpaired=unpaired_obs)
        obs_v2_t, obs_st = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_req, state=obs_st, units="normalized", device=dev
        )
        with torch.no_grad():
            _mu, _ls, m5_st = policy.step_act(obs_v2_t, prior, dt, m5_st)

        # Permute canonical test script action into public MV order
        a_pub = permute_action(canon_actions[:, t, :].float(), batch.mv_perm)
        _auth, clipped = compute_public_write_auth_and_clip(obs_t, a_pub, device=dev, unbatched=False)
        alive = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
        exec_t = clipped * alive[:, None].float()

        obs_ys.append(obs_t["cv_value"].detach().float().clone())
        valid_t = (
            (obs_t["cv_mask"] > 0.5)
            & (obs_t["cv_known"] > 0.5)
            & (obs_t["cv_is_dv"] <= 0.5)
        )
        valid_cvs.append(valid_t)
        exec_acts.append(exec_t.detach().clone())

        st, _ = hflash_step(batch, st, exec_t, t, guard_mode="adaptive_fast", calm=calm, unpermute=True)
        prev_req = exec_t

    return (
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        torch.stack(exec_acts, dim=1),
        torch.stack(obs_ys, dim=1),
        torch.stack(valid_cvs, dim=1),
    )


def _continue_history(
    policy: M5Policy,
    batch: ProcessBatch,
    st: SimState,
    obs_st: ObsV2State,
    m5_st: M5State,
    prev_req: torch.Tensor,
    prior: torch.Tensor,
    dt: torch.Tensor,
    pref_a: torch.Tensor,
    pref_y: torch.Tensor,
    pref_v: torch.Tensor,
    canon_actions_more: torch.Tensor,
    *,
    start_tick: int,
    unpaired_obs: bool = True,
    calm: bool = True,
) -> tuple[SimState, ObsV2State, M5State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Continue rolling a live episode from `start_tick` with `canon_actions_more (B, T_more, nmv)`."""
    dev = torch.device("cpu")
    st_c = st.clone()
    obs_st_c = obs_st.clone()
    m5_st_c = m5_st.detach().clone()
    prev_r = prev_req.clone()

    acts = [pref_a]
    ys = [pref_y]
    vs = [pref_v]

    for off in range(int(canon_actions_more.shape[1])):
        t = int(start_tick) + off
        obs_t = hflash_observe(batch, st_c, t, units="normalized", unpaired=unpaired_obs)
        obs_v2_t, obs_st_c = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_r, state=obs_st_c, units="normalized", device=dev
        )
        with torch.no_grad():
            _mu, _ls, m5_st_c = policy.step_act(obs_v2_t, prior, dt, m5_st_c)

        a_pub = permute_action(canon_actions_more[:, off, :].float(), batch.mv_perm)
        _auth, clipped = compute_public_write_auth_and_clip(obs_t, a_pub, device=dev, unbatched=False)
        alive = (~(st_c.fail | st_c.tripped)).to(device=dev, dtype=torch.bool)
        exec_t = clipped * alive[:, None].float()

        ys.append(obs_t["cv_value"].detach().float().clone()[:, None, :])
        valid_t = (
            (obs_t["cv_mask"] > 0.5)
            & (obs_t["cv_known"] > 0.5)
            & (obs_t["cv_is_dv"] <= 0.5)
        )
        vs.append(valid_t[:, None, :])
        acts.append(exec_t.detach().clone()[:, None, :])

        st_c, _ = hflash_step(batch, st_c, exec_t, t, guard_mode="adaptive_fast", calm=calm, unpermute=True)
        prev_r = exec_t

    return (
        st_c,
        obs_st_c,
        m5_st_c,
        prev_r,
        torch.cat(acts, dim=1),
        torch.cat(ys, dim=1),
        torch.cat(vs, dim=1),
    )


def _extract_K_bw(sister_batch: ProcessBatch, n_units: int, n_worlds: int) -> torch.Tensor:
    k_s, k_e, k_sh = sister_batch.lay["K"]
    return sister_batch.P[:, 0, k_s:k_e].view(n_units, n_worlds, *k_sh)


def _extract_bias_bw(sister_batch: ProcessBatch, n_units: int, n_worlds: int) -> torch.Tensor:
    b_s, b_e, b_sh = sister_batch.lay["bias"]
    return sister_batch.P[:, 0, b_s:b_e].view(n_units, n_worlds, *b_sh)


def _public_slot_of_canon_mv(batch: ProcessBatch, unit_idx: int, canon_mv: int) -> int:
    if batch.mv_perm is None:
        return int(canon_mv)
    perm = batch.mv_perm[unit_idx] if batch.mv_perm.ndim == 2 else batch.mv_perm
    matches = (perm == int(canon_mv)).nonzero(as_tuple=False).reshape(-1)
    assert matches.numel() == 1
    return int(matches[0].item())


# ==============================================================================
# Test 1: Exact #591#issuecomment-7950125278 Two-Valve Counterexample
# ==============================================================================
@pytest.mark.parametrize("perm_mode", ["none", "1d", "2d"])
def test_1_two_valve_counterexample_zero_leakage_and_probe_separation(perm_mode: str) -> None:
    """Exact two-valve counterexample: K_A=[+1.5,+1.5] vs K_B=[+1.5,-1.5], MV 1 excited, MV 2 quiet."""
    pol = _make_policy(seed=101)
    b = 2
    fork_tick = 10

    if perm_mode == "none":
        mv_perm = None
        row_perm = None
    elif perm_mode == "1d":
        mv_perm = torch.tensor([1, 0], dtype=torch.long)
        row_perm = torch.tensor([1, 0], dtype=torch.long)
    else:
        # Distinct per-unit permutations in the same batch!
        mv_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)
        row_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)

    # Prefix history moves ONLY canonical MV 1 (index 0): +0.5 for 4 ticks, then -0.25 for 6 ticks; MV 2 == 0!
    canon_acts = torch.zeros((b, fork_tick, 2), dtype=torch.float32)
    canon_acts[:, :4, 0] = 0.50
    canon_acts[:, 4:, 0] = -0.25
    # With slew_0 = 0.08, u_0 after 10 ticks = 0.5 + 0.08 * (4*0.50 - 6*0.25) = 0.5 + 0.04 = 0.54
    u0_handover = 0.5 + 0.08 * (4 * 0.50 - 6 * 0.25)

    batch_a = _build_clean_linear_plant(
        K_rows=[[1.5, 1.5]],
        slew=[0.08, 0.06],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=True,
        mv0_lock_pos=u0_handover,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )
    batch_b = _build_clean_linear_plant(
        K_rows=[[1.5, -1.5]],
        slew=[0.08, 0.06],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=True,
        mv0_lock_pos=u0_handover,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )

    st_a, obs_st_a, m5_st_a, req_a, prior_a, dt_a, pa_a, py_a, pv_a = _roll_history(
        pol, batch_a, canon_acts, unpaired_obs=True, calm=True
    )
    st_b, obs_st_b, m5_st_b, req_b, prior_b, dt_b, pa_b, py_b, pv_b = _roll_history(
        pol, batch_b, canon_acts, unpaired_obs=True, calm=True
    )

    # Confirm Plant A and Plant B produced identical public history (within 1 FP32 ULP / band)!
    assert float((pa_a - pa_b).abs().max().item()) == 0.0
    assert float((py_a - py_b).abs().max().item()) < 1e-5
    obs_fa = hflash_observe(batch_a.freeze_at(fork_tick), st_a, fork_tick, units="normalized", unpaired=True)
    obs_fb = hflash_observe(batch_b.freeze_at(fork_tick), st_b, fork_tick, units="normalized", unpaired=True)
    assert float((obs_fa["cv_value"] - obs_fb["cv_value"]).abs().max().item()) < 1e-5
    # Confirm MV 1 write-auth is revoked at handover while MV 2 retains write-auth
    auth_fa, a0_fa = compute_public_write_auth_and_clip(
        obs_fa, torch.zeros((b, 2)), device=torch.device("cpu"), unbatched=False
    )
    for u in range(b):
        p0 = _public_slot_of_canon_mv(batch_a, u, 0)
        p1 = _public_slot_of_canon_mv(batch_a, u, 1)
        assert float(auth_fa[u, p0].item()) == 0.0
        assert float(auth_fa[u, p1].item()) == 1.0

    # --- (a) Exact same unordered 2-world set {[+1.5,+1.5], [+1.5,-1.5]} & exact 50/50 posterior ---
    sis_a, st_sis_a, bw_a, ent_a = build_belief_sister_worlds(
        batch_a,
        st_a,
        fork_tick=fork_tick,
        prior=prior_a,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_a,
        prefix_true_obs_y=py_a,
        prefix_valid_cv=pv_a,
        search_seed=42,
    )
    sis_b, st_sis_b, bw_b, ent_b = build_belief_sister_worlds(
        batch_b,
        st_b,
        fork_tick=fork_tick,
        prior=prior_b,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_b,
        prefix_true_obs_y=py_b,
        prefix_valid_cv=pv_b,
        search_seed=42,
    )

    K_a = _extract_K_bw(sis_a, b, 2)  # (B, 2, ncv, nu)
    K_b = _extract_K_bw(sis_b, b, 2)
    bias_a = _extract_bias_bw(sis_a, b, 2)
    bias_b = _extract_bias_bw(sis_b, b, 2)

    # Plant A world 0 == Plant B world 1 == [+1.5, +1.5]; Plant A world 1 == Plant B world 0 == [+1.5, -1.5]!
    assert float((K_a[:, 0, 0, :2] - torch.tensor([1.5, 1.5])).abs().max().item()) < 1e-6
    assert float((K_a[:, 1, 0, :2] - torch.tensor([1.5, -1.5])).abs().max().item()) < 1e-6
    assert float((K_b[:, 0, 0, :2] - torch.tensor([1.5, -1.5])).abs().max().item()) < 1e-6
    assert float((K_b[:, 1, 0, :2] - torch.tensor([1.5, 1.5])).abs().max().item()) < 1e-6
    # Matching equilibrium bias across swapped worlds!
    assert float((bias_a[:, 0, 0] - bias_b[:, 1, 0]).abs().max().item()) < 1e-6
    assert float((bias_a[:, 1, 0] - bias_b[:, 0, 0]).abs().max().item()) < 1e-6
    # Trailing DV columns untouched (bit-exact 0.0)!
    assert float((K_a[:, 1, :, 2:] - K_a[:, 0, :, 2:]).abs().max().item()) == 0.0
    assert float((K_b[:, 1, :, 2:] - K_b[:, 0, :, 2:]).abs().max().item()) == 0.0
    # Zero replay divergence between world 0 and world 1 on both plants!
    assert float((st_sis_a.y[0::2] - st_sis_a.y[1::2]).abs().max().item()) < 1e-6
    assert float((st_sis_b.y[0::2] - st_sis_b.y[1::2]).abs().max().item()) < 1e-6
    # Exact 50/50 belief weights and ln(2) entropy!
    assert float((bw_a - 0.5).abs().max().item()) < 1e-5, f"Plant A posterior leaked: {bw_a}"
    assert float((bw_b - 0.5).abs().max().item()) < 1e-5, f"Plant B posterior leaked: {bw_b}"
    assert float((ent_a - math.log(2.0)).abs().max().item()) < 1e-5
    assert float((ent_b - math.log(2.0)).abs().max().item()) < 1e-5

    # --- (b) search_at_fork produces IDENTICAL cand_weights & best_action on Plant A and Plant B! ---
    for use_diff, cem_r in ((False, 1), (True, 1), (True, 2)):
        cfg = SearchConfig(
            n_candidates=12,
            cem_rounds=cem_r,
            macro_len=3,
            horizon_ticks=20,
            n_belief_worlds=2,
            belief_obs_sigma=0.15,
            resample_future_disturbances=True,
            use_bf16=False,
            use_belief_grad_proposal=use_diff,
            diff_grad_horizon=10,
            diff_step_scales=(0.15, 0.35, 0.65),
        )
        res_a = search_at_fork(
            pol,
            batch_a,
            st_a,
            obs_st_a,
            m5_st_a,
            req_a,
            prior_a,
            dt_a,
            fork_tick=fork_tick,
            cfg=cfg,
            unpaired_obs=True,
            search_seed=777,
            calm=True,
            prefix_exec_actions=pa_a,
            prefix_true_obs_y=py_a,
            prefix_valid_cv=pv_a,
        )
        res_b = search_at_fork(
            pol,
            batch_b,
            st_b,
            obs_st_b,
            m5_st_b,
            req_b,
            prior_b,
            dt_b,
            fork_tick=fork_tick,
            cfg=cfg,
            unpaired_obs=True,
            search_seed=777,
            calm=True,
            prefix_exec_actions=pa_b,
            prefix_true_obs_y=py_b,
            prefix_valid_cv=pv_b,
        )
        assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) < 1e-5
        assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) < 1e-5
        assert float((res_a.best_action - res_b.best_action).abs().max().item()) < 1e-5

    # --- (c) compute_belief_averaged_gradient: |g_2| < 1e-5 (ZERO Valve-2 leakage), |g_1| > 0.1 when MV 1 has auth! ---
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=10, n_grad_steps=1)
    # Case c1: MV 1 locked at handover (only MV 2 writable -> total grad must vanish!)
    ga_locked = compute_belief_averaged_gradient(
        sis_a, st_sis_a, bw_a, a0_fa, auth_fa, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=True
    )
    gb_locked = compute_belief_averaged_gradient(
        sis_b, st_sis_b, bw_b, a0_fa, auth_fa, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=True
    )
    assert ga_locked is not None and gb_locked is not None
    assert float(ga_locked[0].abs().max().item()) < 1e-5
    assert float(gb_locked[0].abs().max().item()) < 1e-5

    # Case c2: Both MV 1 and MV 2 have write-auth -> |g_2| < 1e-5 while |g_1| > 0.1 & g_A == g_B!
    batch_a_open = _build_clean_linear_plant(
        K_rows=[[1.5, 1.5]],
        slew=[0.08, 0.06],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=False,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )
    batch_b_open = _build_clean_linear_plant(
        K_rows=[[1.5, -1.5]],
        slew=[0.08, 0.06],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=False,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )
    sis_ao, st_sis_ao, bw_ao, _ = build_belief_sister_worlds(
        batch_a_open,
        st_a,
        fork_tick=fork_tick,
        prior=prior_a,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_a,
        prefix_true_obs_y=py_a,
        prefix_valid_cv=pv_a,
        search_seed=42,
    )
    sis_bo, st_sis_bo, bw_bo, _ = build_belief_sister_worlds(
        batch_b_open,
        st_b,
        fork_tick=fork_tick,
        prior=prior_b,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_b,
        prefix_true_obs_y=py_b,
        prefix_valid_cv=pv_b,
        search_seed=42,
    )
    auth_both = torch.ones((b, 2), dtype=torch.float32)
    ga_open = compute_belief_averaged_gradient(
        sis_ao, st_sis_ao, bw_ao, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=True
    )
    gb_open = compute_belief_averaged_gradient(
        sis_bo, st_sis_bo, bw_bo, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=True
    )
    assert ga_open is not None and gb_open is not None
    assert float((ga_open[0] - gb_open[0]).abs().max().item()) < 1e-5
    for u in range(b):
        p0 = _public_slot_of_canon_mv(batch_a_open, u, 0)
        p1 = _public_slot_of_canon_mv(batch_a_open, u, 1)
        # ZERO gradient leakage on unexcited MV 2!
        assert abs(float(ga_open[0][u, p1].item())) < 1e-5
        assert abs(float(gb_open[0][u, p1].item())) < 1e-5
        # Strong accurate negative gradient on identified MV 1 (target > y -> descent moves MV 1 positive)!
        assert float(ga_open[0][u, p0].item()) < -0.1
        assert float(gb_open[0][u, p0].item()) < -0.1

    # --- (d) After MV 2 executes a small probe move, posteriors cleanly separate & select opposite actions! ---
    t_probe = 5
    probe_canon = torch.zeros((b, t_probe, 2), dtype=torch.float32)
    probe_canon[:, :3, 1] = 0.25  # small probe on MV 2 (Δu_2 = 0.045 -> Δy ≈ ±0.068 ≈ ±1.35 bands)
    st_ap, obs_ap, m5_ap, req_ap, pa_ap, py_ap, pv_ap = _continue_history(
        pol, batch_a, st_a, obs_st_a, m5_st_a, req_a, prior_a, dt_a, pa_a, py_a, pv_a,
        probe_canon, start_tick=fork_tick, unpaired_obs=True, calm=True,
    )
    st_bp, obs_bp, m5_bp, req_bp, pa_bp, py_bp, pv_bp = _continue_history(
        pol, batch_b, st_b, obs_st_b, m5_st_b, req_b, prior_b, dt_b, pa_b, py_b, pv_b,
        probe_canon, start_tick=fork_tick, unpaired_obs=True, calm=True,
    )
    post_tick = fork_tick + t_probe

    sis_ap, st_sis_ap, bw_ap, ent_ap = build_belief_sister_worlds(
        batch_a,
        st_ap,
        fork_tick=post_tick,
        prior=prior_a,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_ap,
        prefix_true_obs_y=py_ap,
        prefix_valid_cv=pv_ap,
        search_seed=43,
    )
    sis_bp, st_sis_bp, bw_bp, ent_bp = build_belief_sister_worlds(
        batch_b,
        st_bp,
        fork_tick=post_tick,
        prior=prior_b,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_bp,
        prefix_true_obs_y=py_bp,
        prefix_valid_cv=pv_bp,
        search_seed=43,
    )
    assert bool((bw_ap[:, 0] > 0.90).all().item()), f"Plant A failed to separate after probe: {bw_ap}"
    assert bool((bw_bp[:, 0] > 0.90).all().item()), f"Plant B failed to separate after probe: {bw_bp}"
    assert bool((ent_ap < 0.35).all().item()) and bool((ent_bp < 0.35).all().item())

    # Post-probe belief-averaged gradients & search best_action pick strictly opposite MV 2 directions!
    obs_pa = hflash_observe(batch_a.freeze_at(post_tick), st_ap, post_tick, units="normalized", unpaired=True)
    obs_pb = hflash_observe(batch_b.freeze_at(post_tick), st_bp, post_tick, units="normalized", unpaired=True)
    auth_pa, a0_pa = compute_public_write_auth_and_clip(obs_pa, torch.zeros((b, 2)), device=torch.device("cpu"), unbatched=False)
    auth_pb, a0_pb = compute_public_write_auth_and_clip(obs_pb, torch.zeros((b, 2)), device=torch.device("cpu"), unbatched=False)

    gp_a = compute_belief_averaged_gradient(
        sis_ap, st_sis_ap, bw_ap, a0_pa, auth_pa, fork_tick=post_tick, search_seed=43, cfg=dcfg, calm=True
    )
    gp_b = compute_belief_averaged_gradient(
        sis_bp, st_sis_bp, bw_bp, a0_pb, auth_pb, fork_tick=post_tick, search_seed=43, cfg=dcfg, calm=True
    )
    assert gp_a is not None and gp_b is not None

    cfg_post = SearchConfig(
        n_candidates=14,
        cem_rounds=1,
        macro_len=3,
        horizon_ticks=20,
        n_belief_worlds=2,
        belief_obs_sigma=0.15,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=10,
        diff_step_scales=(0.15, 0.35, 0.65),
    )
    res_ap = search_at_fork(
        pol, batch_a, st_ap, obs_ap, m5_ap, req_ap, prior_a, dt_a,
        fork_tick=post_tick, cfg=cfg_post, unpaired_obs=True, search_seed=888, calm=True,
        prefix_exec_actions=pa_ap, prefix_true_obs_y=py_ap, prefix_valid_cv=pv_ap,
    )
    res_bp = search_at_fork(
        pol, batch_b, st_bp, obs_bp, m5_bp, req_bp, prior_b, dt_b,
        fork_tick=post_tick, cfg=cfg_post, unpaired_obs=True, search_seed=888, calm=True,
        prefix_exec_actions=pa_bp, prefix_true_obs_y=py_bp, prefix_valid_cv=pv_bp,
    )
    for u in range(b):
        p1 = _public_slot_of_canon_mv(batch_a, u, 1)
        # Plant A (K_2 = +1.5): target > y => negative gradient => positive MV 2 action!
        assert float(gp_a[0][u, p1].item()) < -0.1
        assert float(res_ap.best_action[u, p1].item()) > 0.05
        # Plant B (K_2 = -1.5): target > y => positive gradient => negative MV 2 action!
        assert float(gp_b[0][u, p1].item()) > 0.1
        assert float(res_bp.best_action[u, p1].item()) < -0.05


# ==============================================================================
# Test 2: Collinear / Synchronized-Valves Counterexample (Equal & Unequal Slew)
# ==============================================================================
@pytest.mark.parametrize("slew_pair", [(0.06, 0.06), (0.05, 0.10)])
@pytest.mark.parametrize("perm_mode", ["none", "2d"])
def test_2_collinear_synchronized_valves_counterexample(
    slew_pair: tuple[float, float],
    perm_mode: str,
) -> None:
    """Synchronized Δu_1(t) == Δu_2(t): K_A=[+1.2,+0.4] vs K_B=[+0.4,+1.2], even with unequal slew!"""
    pol = _make_policy(seed=202)
    b = 2
    fork_tick = 12
    s1, s2 = slew_pair

    mv_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long) if perm_mode == "2d" else None
    row_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long) if perm_mode == "2d" else None

    batch_a = _build_clean_linear_plant(
        K_rows=[[1.2, 0.4]],
        slew=[s1, s2],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=False,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )
    batch_b = _build_clean_linear_plant(
        K_rows=[[0.4, 1.2]],
        slew=[s1, s2],
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=False,
        mv_perm=mv_perm,
        row_perm=row_perm,
    )

    # Construct exact synchronized canonical displacement Δu_1(t) == Δu_2(t):
    # Choose physical step du(t) within min(s1, s2), then a_j(t) = du(t) / s_j!
    du_sched = torch.tensor([0.02, 0.02, 0.02, 0.015, -0.01, -0.01, -0.01, 0.01, 0.01, 0.0, 0.0, 0.0], dtype=torch.float32)
    canon_acts = torch.zeros((b, fork_tick, 2), dtype=torch.float32)
    canon_acts[:, :, 0] = du_sched[None, :] / float(s1)
    canon_acts[:, :, 1] = du_sched[None, :] / float(s2)
    assert float(canon_acts.abs().max().item()) <= 1.0

    st_a, obs_st_a, m5_st_a, req_a, prior_a, dt_a, pa_a, py_a, pv_a = _roll_history(
        pol, batch_a, canon_acts, unpaired_obs=True, calm=True
    )
    st_b, obs_st_b, m5_st_b, req_b, prior_b, dt_b, pa_b, py_b, pv_b = _roll_history(
        pol, batch_b, canon_acts, unpaired_obs=True, calm=True
    )

    # Bit-exact identical public history on Plant A and Plant B!
    assert float((pa_a - pa_b).abs().max().item()) == 0.0
    assert float((py_a - py_b).abs().max().item()) < 1e-6

    # Verify R_sub is the exact swap matrix [[0, 1], [1, 0]]!
    u_disp = _compute_public_canon_mv_displacements(batch_a, pa_a)
    assert float((u_disp[:, :, 0] - u_disp[:, :, 1]).abs().max().item()) < 1e-6
    R_bw = _build_subspace_reflection_matrices(torch.ones((b, 2), dtype=torch.bool), 2, u_disp_canon=u_disp)
    swap_mat = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    assert float((R_bw[:, 1] - swap_mat[None, :, :]).abs().max().item()) < 1e-6

    sis_a, st_sis_a, bw_a, ent_a = build_belief_sister_worlds(
        batch_a, st_a, fork_tick=fork_tick, prior=prior_a, unpaired_obs=True,
        n_worlds=2, obs_sigma=0.15, prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, search_seed=51,
    )
    sis_b, st_sis_b, bw_b, ent_b = build_belief_sister_worlds(
        batch_b, st_b, fork_tick=fork_tick, prior=prior_b, unpaired_obs=True,
        n_worlds=2, obs_sigma=0.15, prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b, search_seed=51,
    )

    K_a = _extract_K_bw(sis_a, b, 2)
    K_b = _extract_K_bw(sis_b, b, 2)
    # R_sub swaps K_1 <-> K_2 on both plants -> identical unordered belief set {[1.2, 0.4], [0.4, 1.2]}!
    assert float((K_a[:, 0, 0, :2] - torch.tensor([1.2, 0.4])).abs().max().item()) < 1e-6
    assert float((K_a[:, 1, 0, :2] - torch.tensor([0.4, 1.2])).abs().max().item()) < 1e-6
    assert float((K_b[:, 0, 0, :2] - torch.tensor([0.4, 1.2])).abs().max().item()) < 1e-6
    assert float((K_b[:, 1, 0, :2] - torch.tensor([1.2, 0.4])).abs().max().item()) < 1e-6

    # Zero replay residual and exact 50/50 posterior!
    assert float((st_sis_a.y[0::2] - st_sis_a.y[1::2]).abs().max().item()) < 1e-6
    assert float((st_sis_b.y[0::2] - st_sis_b.y[1::2]).abs().max().item()) < 1e-6
    assert float((bw_a - 0.5).abs().max().item()) < 1e-5
    assert float((bw_b - 0.5).abs().max().item()) < 1e-5
    assert float((ent_a - math.log(2.0)).abs().max().item()) < 1e-5
    assert float((ent_b - math.log(2.0)).abs().max().item()) < 1e-5

    # Identical search_at_fork distribution on Plant A & Plant B (with and without belief-grad proposals)!
    for use_diff in (False, True):
        cfg = SearchConfig(
            n_candidates=12,
            cem_rounds=1,
            macro_len=3,
            horizon_ticks=20,
            n_belief_worlds=2,
            belief_obs_sigma=0.15,
            use_bf16=False,
            use_belief_grad_proposal=use_diff,
            diff_grad_horizon=10,
            diff_step_scales=(0.15, 0.35, 0.65),
        )
        res_a = search_at_fork(
            pol, batch_a, st_a, obs_st_a, m5_st_a, req_a, prior_a, dt_a,
            fork_tick=fork_tick, cfg=cfg, unpaired_obs=True, search_seed=911, calm=True,
            prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a,
        )
        res_b = search_at_fork(
            pol, batch_b, st_b, obs_st_b, m5_st_b, req_b, prior_b, dt_b,
            fork_tick=fork_tick, cfg=cfg, unpaired_obs=True, search_seed=911, calm=True,
            prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b,
        )
        assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) < 1e-5
        assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) < 1e-5
        assert float((res_a.best_action - res_b.best_action).abs().max().item()) < 1e-5

    # Belief-averaged gradient moves ONLY along the identified sum direction, ZERO along difference direction!
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=10, n_grad_steps=1)
    auth_both = torch.ones((b, 2), dtype=torch.float32)
    ga_res = compute_belief_averaged_gradient(
        sis_a, st_sis_a, bw_a, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=51, cfg=dcfg, calm=True
    )
    gb_res = compute_belief_averaged_gradient(
        sis_b, st_sis_b, bw_b, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=51, cfg=dcfg, calm=True
    )
    assert ga_res is not None and gb_res is not None
    ga, gb = ga_res[0], gb_res[0]
    assert float((ga - gb).abs().max().item()) < 1e-5
    for u in range(b):
        p0 = _public_slot_of_canon_mv(batch_a, u, 0)
        p1 = _public_slot_of_canon_mv(batch_a, u, 1)
        g1 = float(ga[u, p0].item())
        g2 = float(ga[u, p1].item())
        # In canonical u-space, ∂J/∂u_j = g_j / slew_j -> exact zero difference (∂J/∂u_1 - ∂J/∂u_2 == 0)!
        du1 = g1 / float(s1)
        du2 = g2 / float(s2)
        assert abs(du1 - du2) < 1e-4, f"Leakage into unidentified difference direction: du1={du1}, du2={du2}"
        assert abs(du1 + du2) > 1.0, f"Identified sum direction gradient vanished: du1={du1}, du2={du2}"
        if abs(s1 - s2) < 1e-9:
            assert abs(g1 - g2) < 1e-5, f"Expected g1 == g2 for equal slew, got g1={g1}, g2={g2}"


# ==============================================================================
# Test 3: Multi-World (W=4), 3-Valve Partial Excitation, Strict-Nullspace & Leakage
# ==============================================================================
def test_3_multi_world_three_valve_strict_nullspace_and_zero_future_leakage() -> None:
    """Verify W=4 symmetry, 3-valve independent flips, strict-nullspace priority, mixed prior & 0 future leak."""
    pol = _make_policy(seed=303)
    b = 2
    fork_tick = 10

    # --- 3A. Two-valve counterexample with W=4: symmetric paired worlds, exact 0.25 weights, 0 leakage ---
    mv_perm_2 = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)
    canon_acts_2 = torch.zeros((b, fork_tick, 2), dtype=torch.float32)
    canon_acts_2[:, :4, 0] = 0.50
    canon_acts_2[:, 4:, 0] = -0.20

    ba_w4 = _build_clean_linear_plant(K_rows=[[1.5, 1.5]], slew=[0.08, 0.06], batch_size=b, fork_tick=fork_tick, mv_perm=mv_perm_2)
    bb_w4 = _build_clean_linear_plant(K_rows=[[1.5, -1.5]], slew=[0.08, 0.06], batch_size=b, fork_tick=fork_tick, mv_perm=mv_perm_2)
    st_a4, _, _, _, pr_a4, _, pa_a4, py_a4, pv_a4 = _roll_history(pol, ba_w4, canon_acts_2, unpaired_obs=True, calm=True)
    st_b4, _, _, _, pr_b4, _, pa_b4, py_b4, pv_b4 = _roll_history(pol, bb_w4, canon_acts_2, unpaired_obs=True, calm=True)

    sis_a4, st_sa4, bw_a4, ent_a4 = build_belief_sister_worlds(
        ba_w4, st_a4, fork_tick=fork_tick, prior=pr_a4, unpaired_obs=True, n_worlds=4,
        prefix_exec_actions=pa_a4, prefix_true_obs_y=py_a4, prefix_valid_cv=pv_a4, search_seed=19,
    )
    sis_b4, st_sb4, bw_b4, ent_b4 = build_belief_sister_worlds(
        bb_w4, st_b4, fork_tick=fork_tick, prior=pr_b4, unpaired_obs=True, n_worlds=4,
        prefix_exec_actions=pa_b4, prefix_true_obs_y=py_b4, prefix_valid_cv=pv_b4, search_seed=19,
    )
    assert float((bw_a4 - 0.25).abs().max().item()) < 1e-5
    assert float((bw_b4 - 0.25).abs().max().item()) < 1e-5
    assert float((ent_a4 - math.log(4.0)).abs().max().item()) < 1e-5
    Ka4 = _extract_K_bw(sis_a4, b, 4)[:, :, 0, :2]  # (B, 4, 2)
    Kb4 = _extract_K_bw(sis_b4, b, 4)[:, :, 0, :2]
    # MV 1 kept strictly +1.5 across all 4 worlds; MV 2 gets exact symmetric set {+1.5, -1.5, +0.825, -0.825}!
    assert float((Ka4[:, :, 0] - 1.5).abs().max().item()) < 1e-6
    assert float((Kb4[:, :, 0] - 1.5).abs().max().item()) < 1e-6
    assert torch.allclose(torch.sort(Ka4[0, :, 1]).values, torch.sort(Kb4[0, :, 1]).values, atol=1e-6)
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=10, n_grad_steps=1)
    ga4 = compute_belief_averaged_gradient(
        sis_a4, st_sa4, bw_a4, torch.zeros((b, 2)), torch.ones((b, 2)), fork_tick=fork_tick, search_seed=19, cfg=dcfg, calm=True
    )
    assert ga4 is not None
    for u in range(b):
        p1 = _public_slot_of_canon_mv(ba_w4, u, 1)
        assert abs(float(ga4[0][u, p1].item())) < 1e-5

    # --- 3B. Three-valve (MV 1 excited, MV 2 & MV 3 unexcited) with W=4 and 2D mv_perm ---
    mv_perm_3 = torch.tensor([[2, 0, 1], [1, 2, 0]], dtype=torch.long)
    b3 = _build_clean_linear_plant(
        K_rows=[[1.5, 1.2, -0.9], [0.6, -0.8, 1.1]],
        slew=[0.08, 0.06, 0.07],
        batch_size=b,
        fork_tick=fork_tick,
        mv_perm=mv_perm_3,
    )
    acts_3_only0 = torch.zeros((b, fork_tick, 3), dtype=torch.float32)
    acts_3_only0[:, :5, 0] = 0.50
    st3, _, _, _, pr3, _, pa3, py3, pv3 = _roll_history(pol, b3, acts_3_only0, unpaired_obs=True, calm=True)
    sis_3, st_s3, bw_3, ent_3 = build_belief_sister_worlds(
        b3, st3, fork_tick=fork_tick, prior=pr3, unpaired_obs=True, n_worlds=4,
        prefix_exec_actions=pa3, prefix_true_obs_y=py3, prefix_valid_cv=pv3, search_seed=29,
    )
    assert float((bw_3 - 0.25).abs().max().item()) < 1e-5
    K3 = _extract_K_bw(sis_3, b, 4)[:, :, :2, :3]  # (B, 4, 2, 3)
    # MV 0 preserved across all 4 worlds; (MV 1, MV 2) span all 4 independent sign combinations!
    assert float((K3[:, :, :, 0] - K3[:, :1, :, 0]).abs().max().item()) < 1e-6
    sgn_pairs = {
        (int(torch.sign(K3[0, w_i, 0, 1]).item()), int(torch.sign(K3[0, w_i, 0, 2]).item()))
        for w_i in range(4)
    }
    assert sgn_pairs == {(1, -1), (-1, 1), (1, 1), (-1, -1)}, f"Expected all 4 independent sign pairs, got {sgn_pairs}"
    g3_res = compute_belief_averaged_gradient(
        sis_3, st_s3, bw_3, torch.zeros((b, 3)), torch.ones((b, 3)), fork_tick=fork_tick, search_seed=29, cfg=dcfg, calm=True
    )
    g3_w0 = compute_belief_averaged_gradient(
        sis_3, st_s3, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * b), torch.zeros((b, 3)), torch.ones((b, 3)),
        fork_tick=fork_tick, search_seed=29, cfg=dcfg, calm=True,
    )
    assert g3_res is not None and g3_w0 is not None
    for u in range(b):
        p0 = _public_slot_of_canon_mv(b3, u, 0)
        p1 = _public_slot_of_canon_mv(b3, u, 1)
        p2 = _public_slot_of_canon_mv(b3, u, 2)
        assert abs(float(g3_res[0][u, p0].item())) > 0.1
        # Single-world gradients on MV 1 & MV 2 are large (~100+), yet belief-averaged grad cancels to FP32 machine eps!
        assert abs(float(g3_w0[0][u, p1].item())) > 10.0
        assert abs(float(g3_w0[0][u, p2].item())) > 10.0
        assert abs(float(g3_res[0][u, p1].item())) / abs(float(g3_w0[0][u, p1].item())) < 1e-6
        assert abs(float(g3_res[0][u, p2].item())) / abs(float(g3_w0[0][u, p2].item())) < 1e-6

    # --- 3C. Strict-nullspace priority (MV 0 strongly excited, MV 1 weakly excited, MV 2 strictly quiet, W=2) ---
    # MV 1's excitation MUST NOT leak strictly unexcited MV 2's hidden sign!
    acts_3_case9 = torch.zeros((b, fork_tick, 3), dtype=torch.float32)
    acts_3_case9[:, :8, 0] = 0.80   # strong excitation on MV 0 (λ_0 >> 1)
    acts_3_case9[:, :4, 1] = 0.10   # moderate/weak excitation on MV 1 (λ_1 ~ 1e-3, observable!)
    acts_3_case9[:, :, 2] = 0.0     # strictly unexcited MV 2 (λ_2 == 0)
    st3c, _, _, _, pr3c, _, pa3c, py3c, pv3c = _roll_history(pol, b3, acts_3_case9, unpaired_obs=True, calm=True)
    sis_3c, st_s3c, bw_3c, _ = build_belief_sister_worlds(
        b3, st3c, fork_tick=fork_tick, prior=pr3c, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa3c, prefix_true_obs_y=py3c, prefix_valid_cv=pv3c, search_seed=31,
    )
    K3c = _extract_K_bw(sis_3c, b, 2)[:, :, :2, :3]
    # World 1 MUST flip ONLY MV 2, leaving MV 0 AND MV 1 identical -> exact 50/50 posterior!
    assert float((K3c[:, 1, :, 0] - K3c[:, 0, :, 0]).abs().max().item()) < 1e-6
    assert float((K3c[:, 1, :, 1] - K3c[:, 0, :, 1]).abs().max().item()) < 1e-6
    assert float((K3c[:, 1, :, 2] + K3c[:, 0, :, 2]).abs().max().item()) < 1e-6
    assert float((bw_3c - 0.5).abs().max().item()) < 1e-5, f"MV 1 leaked strictly quiet MV 2: {bw_3c}"

    # --- 3D. Mixed known + unknown prior under 2D mv_perm (MV 0 known, MV 1 excited unk, MV 2 quiet unk) ---
    obs3_0 = hflash_observe(b3, st3, 0, units="normalized", unpaired=False)
    prior_mix = build_prior_v2_from_public_obs(obs3_0, is_paired=True, device=torch.device("cpu"), unbatched=False)
    # Mark canonical MV 0 as known (+1), and canonical MVs 1 & 2 as unknown!
    prior_mix[..., 0] = 1.0
    prior_mix[..., 1] = 0.0
    prior_mix[..., 2] = 0.0
    for u in range(b):
        p0 = _public_slot_of_canon_mv(b3, u, 0)
        prior_mix[u, :, p0, 1] = 1.0
        prior_mix[u, :, p0, 2] = 1.0
    acts_3_mix = torch.zeros((b, fork_tick, 3), dtype=torch.float32)
    acts_3_mix[:, :5, 1] = 0.50  # excite unknown MV 1; keep known MV 0 & unknown MV 2 quiet
    st3m, _, _, _, _, _, pa3m, py3m, pv3m = _roll_history(pol, b3, acts_3_mix, unpaired_obs=False, calm=True)
    sis_3m, _, bw_3m, _ = build_belief_sister_worlds(
        b3, st3m, fork_tick=fork_tick, prior=prior_mix, unpaired_obs=False, n_worlds=2,
        prefix_exec_actions=pa3m, prefix_true_obs_y=py3m, prefix_valid_cv=pv3m, search_seed=37,
    )
    K3m = _extract_K_bw(sis_3m, b, 2)[:, :, :2, :3]
    # Known MV 0 is BIT-EXACT unchanged (0.0); excited unknown MV 1 preserved; ONLY quiet unknown MV 2 flipped!
    assert float((K3m[:, 1, :, 0] - K3m[:, 0, :, 0]).abs().max().item()) == 0.0
    assert float((K3m[:, 1, :, 1] - K3m[:, 0, :, 1]).abs().max().item()) < 1e-6
    assert float((K3m[:, 1, :, 2] + K3m[:, 0, :, 2]).abs().max().item()) < 1e-6
    assert float((bw_3m - 0.5).abs().max().item()) < 1e-5

    # --- 3E. Bit-exact zero future leakage on subspace reflection ---
    ba_fut = ba_w4.select_units(list(range(b)))
    ba_fut.seed = 987654321
    ba_fut._rng_row_key = ba_fut._rng_row_key * 0 + 99
    # Add a third segment strictly after fork_tick (or scramble future faults strictly after fork_tick)
    fut_fault = FaultSpec.from_single(
        batch_size=b, ncv=ba_fut.ncv, nmv=ba_fut.nmv, kind="stick", k0=fork_tick + 1, dur=20, mv_idx=1,
        device="cpu", dtype=torch.float32,
    )
    ba_fut = ba_fut.with_faults(fut_fault)
    sis_f1, st_f1, bw_f1, ent_f1 = build_belief_sister_worlds(
        ba_w4, st_a4, fork_tick=fork_tick, prior=pr_a4, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a4, prefix_true_obs_y=py_a4, prefix_valid_cv=pv_a4, search_seed=55,
    )
    sis_f2, st_f2, bw_f2, ent_f2 = build_belief_sister_worlds(
        ba_fut, st_a4, fork_tick=fork_tick, prior=pr_a4, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a4, prefix_true_obs_y=py_a4, prefix_valid_cv=pv_a4, search_seed=55,
    )
    assert float((_extract_K_bw(sis_f1, b, 2) - _extract_K_bw(sis_f2, b, 2)).abs().max().item()) == 0.0
    assert float((bw_f1 - bw_f2).abs().max().item()) == 0.0
    assert float((ent_f1 - ent_f2).abs().max().item()) == 0.0
    assert float((st_f1.y - st_f2.y).abs().max().item()) == 0.0
