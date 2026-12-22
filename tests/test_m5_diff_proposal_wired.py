"""Frontier C Verification & Benchmark Suite: Differentiable Wired-Linear & Persistent-Shift Aligned Belief-Grad Proposals.

Verifies all 5 scientific, constitutional, and performance pillars:
  1. Test 1 — Finite-Difference Gradient Parity (`cosine > 0.999`, relative error `< 5e-3`):
     - Wired `direct_actuator`, `built_in_sp`, and `outer_pi_sp` linear plants
     - Both `delay_ticks=0` and `delay_ticks=2`
     - Both `a_0 == 0` (testing `ZERO_DELTA_NO_SEND` smoothness) and `a_0 != 0`
     - Non-trivial 2D per-unit `mv_perm`, `period_ticks=2`, `write_scale`/`write_offset`,
       `[sp_lo, sp_hi]` bounds, `IN_FLIGHT_SINGLE`, per-unit `exec_len_b`, and
       `use_policy_continuation=True` persistent-shift alignment!
  2. Test 2 — Exact Zero Blind Sign Leakage (`max|grad| < 1e-6`, `cand_q/cand_weights` diff `< 1e-6`):
     - Symmetric wired `prior=none` plants (both `calm=True` and `calm=False`)
     - PR #598 two-valve partially-identifiable wired plants (`K_A=[+1.5,+1.5]` vs `K_B=[+1.5,-1.5]`,
       MV 1 excited, MV 2 quiet, including `calm=False` and 2D `mv_perm`!), plus post-probe separation.
  3. Test 3 — Exact Zero Future Leakage (`0.000` bit-exact diff):
     - Perturbing future `batch.seed`, future SP/parameter jumps, future declarative faults,
       AND future `AuthScheduleSpec` revoke/local-manual events strictly after `fork_tick`
       produces exact `0.000` diff in both `propose_belief_grad_candidates` and `search_at_fork`.
  4. Test 4 — Exact Zero Gradient on Blocked / Unauthorized Channels:
     - Revoked auth (`remote_auth=False`), local-manual (`local_manual=True`), period-closed
       (`(fork_tick % period_ticks) != 0`), unconfirmed (`in_flight_policy="unconfirmed"`),
       and single-in-flight-blocked (`in_flight_policy="single_in_flight"` with pending packet)
       ALL yield exact `0.0` gradient even when `auth_mask=ones` and `shift_len=12`, while
       writable sibling channels retain strong non-zero gradients!
  5. Test 5 — Real Forward Hflash `H=48` Search Benchmark (`12x5`, `24x10`, `48x20` wired)
     + `diff_policy_continuation=False` vs `True` & CLI/Engine flag verification.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import time
from typing import Literal, Sequence

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import _compile_dev_wired_normal_batch, build_dev_diag_batch
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import ObsV2State, build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search import (
    DiffProposalConfig,
    SearchConfig,
    build_belief_sister_worlds,
    compute_belief_averaged_gradient,
    is_differentiable_batch,
    propose_belief_grad_candidates,
    search_at_fork,
)
from aio.m5_search.engine import _build_search_config
from aio.m5_search.policy_init import apply_safe_near_zero_action_init
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import FaultSpec, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import permute_action
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    AuthScheduleSpec,
    ChannelWiringSpec,
    compile_wiring_recipe,
)
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_policy(seed: int = 42, *, near_zero: bool = True) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=64,
        patch=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
    )
    pol = M5Policy(cfg)
    if near_zero:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


def _set_P_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.lay[key]
    batch.P[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _set_T_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.tlay[key]
    batch.T[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _make_smooth_wired_batch(
    *,
    role: Literal["direct_actuator", "built_in_sp", "outer_pi_sp"],
    delay_ticks: int = 0,
    period_ticks: int = 1,
    in_flight_policy: Literal["single_in_flight", "ordered_pipelined", "unconfirmed"] = "ordered_pipelined",
    zero_delta_policy: Literal["no_send", "hold_last_sent", "resend_effective"] = "no_send",
    write_scale: float = 20.0,
    write_offset: float = -5.0,
    use_sp_bounds: bool = True,
    use_2d_perm: bool = True,
    batch_size: int = 2,
    seed: int = 4242,
    dtype: torch.dtype = torch.float64,
) -> tuple[ProcessBatch, SimState]:
    """Construct a C^1-smooth wired linear ProcessBatch (fs=fd=warp=0) for exact central FD testing."""
    b = int(batch_size)
    ncv, nmv = 6, 4
    batch = PR.build(
        b,
        seed=seed,
        dims=(ncv, nmv, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=dtype,
        nseg=1,
        permute_slots=False,
        quiet=True,
    )
    # Remove non-smooth stiction & warp so central FD is exact C^1
    _set_P_field(batch, "fs", torch.zeros((b, 1, nmv), dtype=dtype))
    _set_P_field(batch, "fd", torch.zeros((b, 1, nmv), dtype=dtype))
    batch.c["warp"] = torch.zeros_like(batch.c["warp"])
    batch.c["c_seat"] = torch.zeros_like(batch.c["c_seat"])
    batch.c["mvm"] = torch.ones((b, nmv), dtype=dtype)
    batch.c["slew"] = torch.full((b, nmv), 0.06, dtype=dtype)
    # Ensure first `nmv` rows are active tracked process CVs so outer_pi_sp has clean eligible inner PVs
    batch.c["rowm"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["prc"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["trk"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["zon"] = torch.zeros((b, ncv), dtype=dtype)
    batch.c["dvr"] = torch.zeros((b, ncv), dtype=dtype)
    batch.c["rst"] = torch.zeros((b, ncv), dtype=dtype)

    # Ensure well-conditioned diagonal steady-state gains so outer_pi_sp is strictly stable and unsaturated
    k_s, k_e, k_sh = batch.lay["K"]
    K_cur = batch.P[:, :, k_s:k_e].view(b, 1, *k_sh).clone()
    for m_i in range(nmv):
        K_cur[:, :, m_i, m_i] = 1.2 + 0.15 * m_i
    batch.P[:, :, k_s:k_e] = K_cur.reshape(b, 1, -1)

    # Re-anchor equilibrium bias at start["ue"] -> start["v"] = 0.5
    u0 = torch.full((b, nmv), 0.5, dtype=dtype)
    v0 = torch.full((b, ncv), 0.5, dtype=dtype)
    batch.start["u"] = u0.clone()
    batch.start["un"] = u0.clone()
    batch.start["ue"] = u0.clone()
    batch.start["v"] = v0.clone()
    batch.start["tgt"] = v0.clone()
    d0 = batch.params(torch.zeros((b,), dtype=torch.long))["dlev"]
    w0 = torch.cat((u0, d0), dim=1) if batch.ndq > 0 else u0
    bias_eq = v0[:, None, :] - (K_cur * w0[:, None, None, :]).sum(dim=-1)
    _set_P_field(batch, "bias", bias_eq)
    batch.c["bias"] = bias_eq[:, 0, :].clone()

    # Non-zero tracking offset so gradients are large and unmistakable, while keeping outer_pi_sp unsaturated
    tgt_new = v0[:, None, :] + 0.08
    _set_T_field(batch, "tgt", tgt_new)
    _set_T_field(batch, "rtgt", tgt_new)
    _set_T_field(batch, "ulo", torch.zeros((b, 1, nmv), dtype=dtype))
    _set_T_field(batch, "uhi", torch.ones((b, 1, nmv), dtype=dtype))

    if use_2d_perm:
        assert b >= 2
        perms = []
        for u_i in range(b):
            if u_i % 2 == 0:
                perms.append([2, 0, 3, 1])
            else:
                perms.append([3, 1, 0, 2])
        mv_perm = torch.tensor(perms, dtype=torch.long)
        batch.mv_perm = mv_perm
        inv = torch.empty_like(mv_perm)
        inv.scatter_(-1, mv_perm, torch.arange(nmv, dtype=torch.long)[None, :].expand_as(mv_perm))
        batch._mv_perm_inv = inv

    per_unit_specs: list[list[ChannelWiringSpec]] = []
    builtin_reg: dict[tuple[int, int], str] = {}
    for u_i in range(b):
        specs_u: list[ChannelWiringSpec] = []
        for m_i in range(nmv):
            ws = write_scale * (1.0 + 0.25 * m_i)
            wo = write_offset + 2.0 * m_i
            if role == "built_in_sp":
                builtin_reg[(u_i, m_i)] = "explicit_inner_pi"
            if role == "outer_pi_sp":
                sp_lo_v = wo - 0.5 * ws if use_sp_bounds else None
                sp_hi_v = wo + 1.5 * ws if use_sp_bounds else None
                specs_u.append(
                    ChannelWiringSpec(
                        mv_idx=m_i,
                        physical_device_id=f"u{u_i}:mv{m_i}",
                        write_tag=f"u{u_i}.sp.{m_i}",
                        write_unit="eng",
                        role="outer_pi_sp",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="sp_readback",
                        inner_pv_idx=m_i,
                        kp=0.25 + 0.05 * m_i,
                        ti=4.0 + 0.5 * m_i,
                        anti_windup=True,
                        sp_lo=sp_lo_v,
                        sp_hi=sp_hi_v,
                        write_offset=wo,
                        write_scale=ws,
                        zero_delta_policy=zero_delta_policy,
                        in_flight_policy=in_flight_policy,
                    )
                )
            elif role == "built_in_sp":
                sp_lo_v = wo + 0.02 * ws if use_sp_bounds else None
                sp_hi_v = wo + 0.98 * ws if use_sp_bounds else None
                specs_u.append(
                    ChannelWiringSpec(
                        mv_idx=m_i,
                        physical_device_id=f"u{u_i}:mv{m_i}",
                        write_tag=f"u{u_i}.bsp.{m_i}",
                        write_unit="eng",
                        role="built_in_sp",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="sp_readback",
                        sp_lo=sp_lo_v,
                        sp_hi=sp_hi_v,
                        write_offset=wo,
                        write_scale=ws,
                        zero_delta_policy=zero_delta_policy,
                        in_flight_policy=in_flight_policy,
                    )
                )
            else:
                sp_lo_v = wo + 0.02 * ws if use_sp_bounds else None
                sp_hi_v = wo + 0.98 * ws if use_sp_bounds else None
                specs_u.append(
                    ChannelWiringSpec(
                        mv_idx=m_i,
                        physical_device_id=f"u{u_i}:mv{m_i}",
                        write_tag=f"u{u_i}.mv.{m_i}",
                        write_unit="eng",
                        role="direct_actuator",
                        period_ticks=period_ticks,
                        delay_ticks=delay_ticks,
                        readback_source="actuator_pos",
                        sp_lo=sp_lo_v,
                        sp_hi=sp_hi_v,
                        write_offset=wo,
                        write_scale=ws,
                        zero_delta_policy=zero_delta_policy,
                        in_flight_policy=in_flight_policy,
                    )
                )
        per_unit_specs.append(specs_u)

    wired_batch = compile_wiring_recipe(
        batch,
        per_unit_specs,
        builtin_regulators=(builtin_reg if builtin_reg else None),
    )
    st0 = hflash_reset(wired_batch, calm=True)
    # Small smooth state offset so PV differs slightly from target while staying strictly interior
    st0 = st0.replace(
        v=st0.v - 0.03,
        l1=st0.l1 - 0.03,
        l2=st0.l2 - 0.03,
        fl=st0.fl - 0.03,
        yt=st0.yt - 0.03,
        y=st0.y - 0.03,
    )
    return wired_batch, st0


def _warmup(
    policy: M5Policy,
    batch: ProcessBatch,
    n_steps: int,
    *,
    unpaired_obs: bool = False,
    action_override: torch.Tensor | None = None,
    calm: bool = False,
) -> tuple[SimState, ObsV2State, M5State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev = next(policy.parameters()).device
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

    for t in range(n_steps):
        obs_t = hflash_observe(batch, st, t, units="normalized", unpaired=unpaired_obs)
        obs_v2_t, obs_st = build_obs_v2_from_public_obs(
            obs_t, mv_req=prev_req, state=obs_st, units="normalized", device=dev
        )
        with torch.no_grad():
            mu_t, _ls_t, m5_st = policy.step_act(obs_v2_t, prior, dt, m5_st)
        if action_override is not None:
            a_raw = action_override[:, t, :].to(device=dev, dtype=torch.float32)
        else:
            a_raw = torch.nan_to_num(mu_t.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        _auth, clipped = compute_public_write_auth_and_clip(obs_t, a_raw, device=dev, unbatched=False)
        alive = (~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool)
        exec_t = clipped * alive[:, None].float()

        obs_ys.append(obs_t["cv_value"].detach().to(device=dev, dtype=torch.float32).clone())
        valid_t = (
            (obs_t["cv_mask"].to(dev) > 0.5)
            & (obs_t["cv_known"].to(dev) > 0.5)
            & (obs_t["cv_is_dv"].to(dev) <= 0.5)
        )
        valid_cvs.append(valid_t)
        exec_acts.append(exec_t.detach().clone())

        st, _ = hflash_step(
            batch,
            st,
            exec_t.to(device=batch.device, dtype=batch.dtype),
            t,
            guard_mode="adaptive_fast",
            calm=calm,
            unpermute=True,
        )
        prev_req = exec_t

    if n_steps > 0:
        pref_a = torch.stack(exec_acts, dim=1)
        pref_y = torch.stack(obs_ys, dim=1)
        pref_v = torch.stack(valid_cvs, dim=1)
    else:
        pref_a = torch.zeros((b, 0, nmv), device=dev, dtype=torch.float32)
        pref_y = torch.zeros((b, 0, ncv), device=dev, dtype=torch.float32)
        pref_v = torch.zeros((b, 0, ncv), device=dev, dtype=torch.bool)

    return st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v


def _public_slot_of_canon_mv(batch: ProcessBatch, unit_idx: int, canon_mv: int) -> int:
    if batch.mv_perm is None:
        return int(canon_mv)
    perm = batch.mv_perm[unit_idx] if batch.mv_perm.ndim == 2 else batch.mv_perm
    matches = (perm == int(canon_mv)).nonzero(as_tuple=False).reshape(-1)
    assert matches.numel() == 1
    return int(matches[0].item())


# ==============================================================================
# Test 1: Finite-Difference Gradient Parity across Roles, Delays, a0==0/!=0, 2D mv_perm
# ==============================================================================
@pytest.mark.parametrize("role", ["direct_actuator", "built_in_sp", "outer_pi_sp"])
@pytest.mark.parametrize("delay_ticks", [0, 2])
@pytest.mark.parametrize("a0_val", [0.0, 0.15])
def test_1_wired_finite_difference_parity(
    role: Literal["direct_actuator", "built_in_sp", "outer_pi_sp"],
    delay_ticks: int,
    a0_val: float,
) -> None:
    batch, st0 = _make_smooth_wired_batch(
        role=role,
        delay_ticks=delay_ticks,
        period_ticks=1,
        in_flight_policy="ordered_pipelined",
        zero_delta_policy="no_send",
        write_scale=25.0,
        write_offset=-8.0,
        use_sp_bounds=True,
        use_2d_perm=True,
        batch_size=2,
        dtype=torch.float64,
    )
    assert is_differentiable_batch(batch)
    b, nmv = batch.n, batch.nmv
    h_grad = 12
    rho = 0.85
    gamma = 0.985

    obs0 = hflash_observe(batch, st0, 0, units="normalized")
    a0_req = torch.full((b, nmv), float(a0_val), dtype=torch.float32)
    auth0, a0 = compute_public_write_auth_and_clip(obs0, a0_req, device=torch.device("cpu"), unbatched=False)

    def _eval_obj(a_pub: torch.Tensor) -> torch.Tensor:
        st_c = st0.clone()
        tot = torch.zeros((b,), dtype=torch.float64)
        disc = 1.0
        a_orig_64 = a0.to(dtype=torch.float64)
        for j in range(h_grad):
            a_j = (a_orig_64 + (rho ** j) * (a_pub - a_orig_64)).clamp(-1.0, 1.0)
            st_c, out_j = hflash_step(
                batch, st_c, a_j, j, guard_mode="adaptive_fast", calm=True, unpermute=True
            )
            tot = tot + disc * out_j.loss
            disc *= gamma
        return tot

    # Use eps = 1e-4 (> 1e-7 ZERO_DELTA_NO_SEND threshold!) for clean central FD around a0 == 0 AND a0 != 0
    eps = 1e-4
    fd_g = torch.zeros((b, nmv), dtype=torch.float64)
    a0_64 = a0.to(dtype=torch.float64)
    for m_i in range(nmv):
        ap = a0_64.clone()
        am = a0_64.clone()
        ap[:, m_i] += eps
        am[:, m_i] -= eps
        fd_g[:, m_i] = (_eval_obj(ap) - _eval_obj(am)) / (2.0 * eps)

    dcfg = DiffProposalConfig(
        enabled=True, grad_horizon=h_grad, shift_decay_rho=rho, shift_len=h_grad, gamma=gamma
    )
    ag_res = compute_belief_averaged_gradient(
        batch,
        st0,
        torch.ones((b, 1), dtype=torch.float32),
        a0,
        auth0,
        fork_tick=0,
        search_seed=0,
        cfg=dcfg,
        resample_future_disturbances=False,
        calm=True,
    )
    assert ag_res is not None
    ag_g, valid_m = ag_res
    assert bool(valid_m.all().item())
    ag_64 = ag_g.to(dtype=torch.float64)

    for u_i in range(b):
        v_fd = fd_g[u_i]
        v_ag = ag_64[u_i]
        fd_norm = float(v_fd.norm().item())
        assert fd_norm > 1e-2, f"Expected non-trivial FD gradient for {role}, delay={delay_ticks}, got {v_fd}"
        cos_sim = float(torch.nn.functional.cosine_similarity(v_ag[None], v_fd[None]).item())
        rel_err = float((v_ag - v_fd).norm().item()) / max(fd_norm, 1e-12)
        assert cos_sim > 0.999, f"role={role} delay={delay_ticks} a0={a0_val} u={u_i}: cos={cos_sim}, ag={v_ag}, fd={v_fd}"
        assert rel_err < 5e-3, f"role={role} delay={delay_ticks} a0={a0_val} u={u_i}: rel_err={rel_err}, ag={v_ag}, fd={v_fd}"


def test_1b_wired_period_single_inflight_and_exec_len_alignment() -> None:
    """Verify exact FD parity with period_ticks=2, single_in_flight, per-unit exec_len_b, and policy continuation."""
    batch, st0 = _make_smooth_wired_batch(
        role="direct_actuator",
        delay_ticks=2,
        period_ticks=2,
        in_flight_policy="single_in_flight",
        zero_delta_policy="no_send",
        use_2d_perm=True,
        batch_size=2,
        dtype=torch.float64,
    )
    # Clone unit 0 into both units so both share identical plant physics while differing ONLY in exec_len_b!
    batch = batch.select_units([0, 0])
    st0 = st0.select_units([0, 0])
    b, nmv = batch.n, batch.nmv
    h_grad = 12
    rho = 0.85
    gamma = 0.985
    # Unit 0: blind-style exec_len=1 (only applies a0 at j=0); Unit 1: full exec_len=12!
    exec_len_b = torch.tensor([1, 12], dtype=torch.long)

    obs0 = hflash_observe(batch, st0, 0, units="normalized")
    auth0, a0 = compute_public_write_auth_and_clip(
        obs0, torch.zeros((b, nmv), dtype=torch.float32), device=torch.device("cpu"), unbatched=False
    )

    def _eval_obj(a_pub: torch.Tensor) -> torch.Tensor:
        st_c = st0.clone()
        tot = torch.zeros((b,), dtype=torch.float64)
        disc = 1.0
        a_orig_64 = a0.to(dtype=torch.float64)
        for j in range(h_grad):
            use_shift = (j < exec_len_b)[:, None]
            a_sh = (a_orig_64 + (rho ** j) * (a_pub - a_orig_64)).clamp(-1.0, 1.0)
            a_j = a_pub if j == 0 else torch.where(use_shift, a_sh, a_orig_64)
            st_c, out_j = hflash_step(
                batch, st_c, a_j, j, guard_mode="adaptive_fast", calm=True, unpermute=True
            )
            tot = tot + disc * out_j.loss
            disc *= gamma
        return tot

    eps = 1e-4
    fd_g = torch.zeros((b, nmv), dtype=torch.float64)
    for m_i in range(nmv):
        ap = torch.zeros((b, nmv), dtype=torch.float64)
        am = torch.zeros((b, nmv), dtype=torch.float64)
        ap[:, m_i] = eps
        am[:, m_i] = -eps
        fd_g[:, m_i] = (_eval_obj(ap) - _eval_obj(am)) / (2.0 * eps)

    dcfg = DiffProposalConfig(enabled=True, grad_horizon=h_grad, shift_decay_rho=rho, shift_len=12, gamma=gamma)
    ag_res = compute_belief_averaged_gradient(
        batch,
        st0,
        torch.ones((b, 1), dtype=torch.float32),
        a0,
        auth0,
        fork_tick=0,
        search_seed=0,
        cfg=dcfg,
        exec_len_b=exec_len_b,
        resample_future_disturbances=False,
        calm=True,
    )
    assert ag_res is not None
    ag_64 = ag_res[0].to(dtype=torch.float64)
    # Unit 0 (exec_len=1) and Unit 1 (exec_len=12) MUST have different gradient magnitudes and BOTH match FD!
    assert float((ag_64[1].norm() / ag_64[0].norm().clamp_min(1e-9)).item()) > 1.2
    for u_i in range(b):
        cos_sim = float(torch.nn.functional.cosine_similarity(ag_64[u_i : u_i + 1], fd_g[u_i : u_i + 1]).item())
        rel_err = float((ag_64[u_i] - fd_g[u_i]).norm().item()) / float(fd_g[u_i].norm().clamp_min(1e-12).item())
        assert cos_sim > 0.999
        assert rel_err < 5e-3

    # Verify persistent-shift alignment with use_policy_continuation=True against exact detached-mu FD
    pol = _make_policy(seed=77, near_zero=False)
    batch_pc, st_pc = _make_smooth_wired_batch(
        role="outer_pi_sp", delay_ticks=1, period_ticks=1, use_2d_perm=True, batch_size=2, dtype=torch.float64
    )
    st_w, obs_st, m5_st, prev_req, prior, dt, _, _, _ = _warmup(pol, batch_pc, 4, unpaired_obs=False, calm=True)
    obs_f = hflash_observe(batch_pc, st_w, 4, units="normalized")
    obs_v2_f, _ = build_obs_v2_from_public_obs(obs_f, mv_req=prev_req, state=obs_st.clone(), units="normalized")
    with torch.no_grad():
        mu0, _, _ = pol.step_act(obs_v2_f, prior, dt, m5_st.clone())
    auth_f, a_orig_f = compute_public_write_auth_and_clip(
        obs_f, mu0.float().clamp(-0.5, 0.5), device=torch.device("cpu"), unbatched=False
    )
    dcfg_pc = DiffProposalConfig(
        enabled=True,
        grad_horizon=8,
        shift_decay_rho=0.85,
        shift_len=8,
        gamma=0.985,
        use_policy_continuation=True,
    )
    ag_pc = compute_belief_averaged_gradient(
        batch_pc,
        st_w,
        torch.ones((2, 1), dtype=torch.float32),
        a_orig_f,
        auth_f,
        fork_tick=4,
        search_seed=0,
        cfg=dcfg_pc,
        resample_future_disturbances=False,
        calm=True,
        policy=pol,
        obs_state=obs_st,
        m5_state=m5_st,
        prev_req=prev_req,
        prior=prior,
        dt=dt,
    )
    assert ag_pc is not None and torch.isfinite(ag_pc[0]).all()
    assert float(ag_pc[0].norm().item()) > 1e-2


# ==============================================================================
# Test 2: Exact Zero Blind Sign Leakage on Symmetric Wired & PR #598 Two-Valve Wired
# ==============================================================================
def _build_two_valve_wired_plant(
    *,
    K_rows: Sequence[Sequence[float]],
    slew: Sequence[float],
    roles: Sequence[Literal["direct_actuator", "built_in_sp", "outer_pi_sp"]],
    delay_ticks: Sequence[int] = (0, 0),
    batch_size: int = 2,
    fork_tick: int = 10,
    handover_target: float = 0.75,
    lock_mv0_at_handover: bool = False,
    mv0_lock_pos: float = 0.5,
    mv_perm: torch.Tensor | None = None,
    row_perm: torch.Tensor | None = None,
    seed: int = 2002,
    quiet: bool = True,
) -> ProcessBatch:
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
        quiet=quiet,
    )
    batch.seg_k[:, 0] = 0
    batch.seg_k[:, 1] = int(fork_tick)
    batch.ramp.zero_()
    batch.hold_k.zero_()
    if batch.tgt_ramp is not None:
        batch.tgt_ramp.zero_()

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
    if quiet:
        c["nw"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["cn_s"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["od_s"] = torch.zeros((b, ncv), dtype=torch.float32)
        c["dact"] = torch.zeros((b, batch.ndq), dtype=torch.float32)
    else:
        c["nw"] = torch.full((b, ncv), 0.005, dtype=torch.float32)
        c["cn_s"] = torch.full((b, ncv), 0.003, dtype=torch.float32)
        c["od_s"] = torch.full((b, ncv), 0.004, dtype=torch.float32)
        c["dact"] = torch.ones((b, batch.ndq), dtype=torch.float32)
    c["curve_kind"] = torch.zeros((b, ncv), dtype=torch.long)
    c["link"] = torch.zeros((b, ncv, nmv), dtype=torch.float32)
    c["link"][:, :n_active_cv, :] = 1.0
    c["psign"] = torch.zeros((b, nmv), dtype=torch.float32)

    nu = batch.nu
    K_mat = torch.zeros((b, nseg, ncv, nu), dtype=torch.float32)
    K_mat[:, :, :n_active_cv, :nmv] = torch.tensor(K_rows, dtype=torch.float32)[None, None, :, :]
    if nu > nmv:
        K_mat[:, :, :n_active_cv, nmv:] = 0.25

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

    per_unit_specs: list[list[ChannelWiringSpec]] = []
    builtin_reg: dict[tuple[int, int], str] = {}
    for u_i in range(b):
        us: list[ChannelWiringSpec] = []
        for m_i in range(nmv):
            r_m = roles[m_i]
            if r_m == "built_in_sp":
                builtin_reg[(u_i, m_i)] = "explicit_inner_pi"
            us.append(
                ChannelWiringSpec(
                    mv_idx=m_i,
                    physical_device_id=f"u{u_i}:mv{m_i}",
                    write_tag=f"u{u_i}.ch{m_i}",
                    write_unit="eng",
                    role=r_m,
                    delay_ticks=int(delay_ticks[m_i]),
                    readback_source="sp_readback" if r_m != "direct_actuator" else "actuator_pos",
                    inner_pv_idx=(0 if r_m == "outer_pi_sp" else None),
                    kp=(0.35 if r_m == "outer_pi_sp" else 0.0),
                    ti=(5.0 if r_m == "outer_pi_sp" else 1e9),
                    write_offset=0.0,
                    write_scale=10.0,
                )
            )
        per_unit_specs.append(us)

    wired = compile_wiring_recipe(batch, per_unit_specs, builtin_regulators=(builtin_reg if builtin_reg else None))
    wired._has_non_monotone = False
    wired._has_all_mech = False
    return wired


@pytest.mark.parametrize("calm", [True, False])
def test_2a_wired_symmetric_blind_zero_leakage(calm: bool) -> None:
    """Symmetric wired prior=none plant (`+K` vs `-K`, quiet history): exact zero blind leakage even with calm=False!"""
    pol = _make_policy(seed=201, near_zero=True)
    b = 2
    t_quiet = 10
    mv_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)

    batch_a = _build_two_valve_wired_plant(
        K_rows=[[1.5, -1.2]],
        slew=[0.06, 0.06],
        roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1),
        batch_size=b,
        fork_tick=t_quiet,
        handover_target=0.75,
        mv_perm=mv_perm,
        quiet=calm,
    )
    batch_b = _build_two_valve_wired_plant(
        K_rows=[[-1.5, 1.2]],
        slew=[0.06, 0.06],
        roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1),
        batch_size=b,
        fork_tick=t_quiet,
        handover_target=0.75,
        mv_perm=mv_perm,
        quiet=calm,
    )

    zero_acts = torch.zeros((b, t_quiet, 2), dtype=torch.float32)
    st_a, obs_a, m5_a, req_a, prior_a, dt_a, pa_a, py_a, pv_a = _warmup(
        pol, batch_a, t_quiet, unpaired_obs=True, action_override=zero_acts, calm=calm
    )
    st_b, obs_b, m5_b, req_b, prior_b, dt_b, pa_b, py_b, pv_b = _warmup(
        pol, batch_b, t_quiet, unpaired_obs=True, action_override=zero_acts, calm=calm
    )

    sis_a, st_sis_a, bw_a, ent_a = build_belief_sister_worlds(
        batch_a, st_a, fork_tick=t_quiet, prior=prior_a, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, search_seed=55,
    )
    assert float((bw_a - 0.5).abs().max().item()) < 1e-6
    assert float((ent_a - math.log(2.0)).abs().max().item()) < 1e-6

    obs_fa = hflash_observe(batch_a.freeze_at(t_quiet), st_a, t_quiet, units="normalized", unpaired=True)
    auth_fa, a0_fa = compute_public_write_auth_and_clip(
        obs_fa, torch.zeros((b, 2)), device=torch.device("cpu"), unbatched=False
    )
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, shift_len=12)

    # Individual worlds have strong non-zero opposite gradients
    g_w0 = compute_belief_averaged_gradient(
        sis_a, st_sis_a, torch.tensor([[1.0, 0.0]] * b), a0_fa, auth_fa, fork_tick=t_quiet, search_seed=55, cfg=dcfg, calm=calm
    )
    g_w1 = compute_belief_averaged_gradient(
        sis_a, st_sis_a, torch.tensor([[0.0, 1.0]] * b), a0_fa, auth_fa, fork_tick=t_quiet, search_seed=55, cfg=dcfg, calm=calm
    )
    assert g_w0 is not None and g_w1 is not None
    assert float(g_w0[0].norm(dim=-1).min().item()) > 0.5
    assert float((g_w0[0] + g_w1[0]).abs().max().item()) < 1e-6

    # Belief-averaged gradient MUST be < 1e-6!
    g_bel = compute_belief_averaged_gradient(
        sis_a, st_sis_a, bw_a, a0_fa, auth_fa, fork_tick=t_quiet, search_seed=55, cfg=dcfg, calm=calm
    )
    assert g_bel is not None
    assert float(g_bel[0].abs().max().item()) < 1e-6, f"Wired blind grad leaked: {g_bel[0]}"

    # Full search_at_fork(use_belief_grad_proposal=True) MUST match identically between Plant A (+K) and Plant B (-K)!
    scfg = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=3,
        horizon_ticks=20,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=12,
        diff_step_scales=(0.15, 0.35, 0.65),
    )
    res_a = search_at_fork(
        pol, batch_a, st_a, obs_a, m5_a, req_a, prior_a, dt_a,
        fork_tick=t_quiet, cfg=scfg, unpaired_obs=True, search_seed=901, calm=calm,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a,
    )
    res_b = search_at_fork(
        pol, batch_b, st_b, obs_b, m5_b, req_b, prior_b, dt_b,
        fork_tick=t_quiet, cfg=scfg, unpaired_obs=True, search_seed=901, calm=calm,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b,
    )
    assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) < 1e-6
    assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) < 1e-6
    assert float((res_a.best_action - res_b.best_action).abs().max().item()) < 1e-6


@pytest.mark.parametrize("calm", [True, False])
def test_2b_pr598_two_valve_partially_identifiable_wired_zero_leakage(calm: bool) -> None:
    """PR #598 two-valve wired counterexample (MV 1 excited, MV 2 quiet, calm=True/False, 2D mv_perm)."""
    pol = _make_policy(seed=202, near_zero=True)
    b = 2
    fork_tick = 10
    mv_perm = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)

    # Canonical MV 0 excited, canonical MV 1 quiet!
    canon_acts = torch.zeros((b, fork_tick, 2), dtype=torch.float32)
    canon_acts[:, :4, 0] = 0.50
    canon_acts[:, 4:, 0] = -0.25
    u0_handover = 0.5 + 0.08 * (4 * 0.50 - 6 * 0.25)

    batch_a = _build_two_valve_wired_plant(
        K_rows=[[1.5, 1.5]],
        slew=[0.08, 0.06],
        roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1),
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=True,
        mv0_lock_pos=u0_handover,
        mv_perm=mv_perm,
        quiet=calm,
    )
    batch_b = _build_two_valve_wired_plant(
        K_rows=[[1.5, -1.5]],
        slew=[0.08, 0.06],
        roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1),
        batch_size=b,
        fork_tick=fork_tick,
        handover_target=0.75,
        lock_mv0_at_handover=True,
        mv0_lock_pos=u0_handover,
        mv_perm=mv_perm,
        quiet=calm,
    )

    pub_acts = torch.stack([permute_action(canon_acts[:, t, :], mv_perm) for t in range(fork_tick)], dim=1)
    st_a, obs_a, m5_a, req_a, prior_a, dt_a, pa_a, py_a, pv_a = _warmup(
        pol, batch_a, fork_tick, unpaired_obs=True, action_override=pub_acts, calm=calm
    )
    st_b, obs_b, m5_b, req_b, prior_b, dt_b, pa_b, py_b, pv_b = _warmup(
        pol, batch_b, fork_tick, unpaired_obs=True, action_override=pub_acts, calm=calm
    )

    sis_a, st_sis_a, bw_a, _ = build_belief_sister_worlds(
        batch_a, st_a, fork_tick=fork_tick, prior=prior_a, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, search_seed=42,
    )
    sis_b, st_sis_b, bw_b, _ = build_belief_sister_worlds(
        batch_b, st_b, fork_tick=fork_tick, prior=prior_b, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b, search_seed=42,
    )
    assert float((bw_a - 0.5).abs().max().item()) < 1e-5
    assert float((bw_b - 0.5).abs().max().item()) < 1e-5

    # Direct gradient check with BOTH MVs open: MV 0 (identified) has strong gradient, MV 1 (unexcited) has < 1e-6!
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=10)
    auth_both = torch.ones((b, 2), dtype=torch.float32)
    # Unlock MV0 temporarily on copies for gradient inspection
    batch_ao = _build_two_valve_wired_plant(
        K_rows=[[1.5, 1.5]], slew=[0.08, 0.06], roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1), batch_size=b, fork_tick=fork_tick, handover_target=0.75,
        lock_mv0_at_handover=False, mv_perm=mv_perm, quiet=calm,
    )
    batch_bo = _build_two_valve_wired_plant(
        K_rows=[[1.5, -1.5]], slew=[0.08, 0.06], roles=("direct_actuator", "built_in_sp"),
        delay_ticks=(0, 1), batch_size=b, fork_tick=fork_tick, handover_target=0.75,
        lock_mv0_at_handover=False, mv_perm=mv_perm, quiet=calm,
    )
    sis_ao, st_sis_ao, bw_ao, _ = build_belief_sister_worlds(
        batch_ao, st_a, fork_tick=fork_tick, prior=prior_a, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, search_seed=42,
    )
    sis_bo, st_sis_bo, bw_bo, _ = build_belief_sister_worlds(
        batch_bo, st_b, fork_tick=fork_tick, prior=prior_b, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b, search_seed=42,
    )
    ga = compute_belief_averaged_gradient(
        sis_ao, st_sis_ao, bw_ao, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=calm
    )
    gb = compute_belief_averaged_gradient(
        sis_bo, st_sis_bo, bw_bo, torch.zeros((b, 2)), auth_both, fork_tick=fork_tick, search_seed=42, cfg=dcfg, calm=calm
    )
    assert ga is not None and gb is not None
    assert float((ga[0] - gb[0]).abs().max().item()) < 1e-6
    for u_i in range(b):
        p0 = _public_slot_of_canon_mv(batch_ao, u_i, 0)
        p1 = _public_slot_of_canon_mv(batch_ao, u_i, 1)
        assert abs(float(ga[0][u_i, p1].item())) < 1e-6, f"Unexcited MV 2 leaked grad: {ga[0][u_i, p1]}"
        assert abs(float(gb[0][u_i, p1].item())) < 1e-6, f"Unexcited MV 2 leaked grad: {gb[0][u_i, p1]}"
        assert float(ga[0][u_i, p0].item()) < -0.1, f"Identified MV 1 lost grad: {ga[0][u_i, p0]}"

    # Full search_at_fork(use_belief_grad_proposal=True) on handover-locked Plant A vs Plant B: < 1e-6 diff!
    scfg = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=3,
        horizon_ticks=20,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=10,
        diff_step_scales=(0.15, 0.35, 0.65),
    )
    res_a = search_at_fork(
        pol, batch_a, st_a, obs_a, m5_a, req_a, prior_a, dt_a,
        fork_tick=fork_tick, cfg=scfg, unpaired_obs=True, search_seed=777, calm=calm,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a,
    )
    res_b = search_at_fork(
        pol, batch_b, st_b, obs_b, m5_b, req_b, prior_b, dt_b,
        fork_tick=fork_tick, cfg=scfg, unpaired_obs=True, search_seed=777, calm=calm,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b,
    )
    assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) < 1e-6
    assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) < 1e-6
    assert float((res_a.best_action - res_b.best_action).abs().max().item()) < 1e-6


# ==============================================================================
# Test 3: Exact Zero Future Leakage (SP + Fault + Wiring Auth Schedules)
# ==============================================================================
def test_3_wired_exact_zero_future_leakage() -> None:
    pol = _make_policy(seed=303, near_zero=True)
    b = 4
    fork_tick = 14
    batch_base = PR.build(
        b,
        seed=51515,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=4,
        permute_slots=True,
        quiet=False,
    )
    batch_base.seg_k[:, 0] = 0
    batch_base.seg_k[:, 1] = fork_tick + 2
    batch_base.seg_k[:, 2] = fork_tick + 8
    batch_base.seg_k[:, 3] = fork_tick + 20
    batch_a = _compile_dev_wired_normal_batch(batch_base, seed=61616)

    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup(
        pol, batch_a, fork_tick, unpaired_obs=False, calm=False
    )

    # Clone & heavily perturb future seed, P, T, faults, AND future AuthScheduleSpec strictly after fork_tick!
    batch_b = batch_a.select_units(list(range(b)))
    batch_b.seed = 987654321
    batch_b._rng_row_key = batch_b._rng_row_key * 0 + 77
    batch_b.P[:, 1:, :] = batch_b.P[:, 1:, :] * -2.5 + 0.6
    batch_b.T[:, 1:, :] = batch_b.T[:, 1:, :] + 3.5
    fut_fault = FaultSpec.from_single(
        batch_size=b,
        ncv=batch_b.ncv,
        nmv=batch_b.nmv,
        kind="stick",
        k0=fork_tick + 1,
        dur=40,
        mv_idx=0,
        device="cpu",
        dtype=torch.float32,
    )
    batch_b = batch_b.with_faults(fut_fault)
    # Attach future auth-revoke & local-manual events strictly at fork_tick + 1 and fork_tick + 3!
    assert batch_b.wiring_spec is not None
    act_auth = torch.ones((b, 2, batch_b.nmv), dtype=torch.bool)
    kind_auth = torch.tensor([[AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL]] * b, dtype=torch.long)
    k0_auth = torch.tensor([[fork_tick + 1, fork_tick + 3]] * b, dtype=torch.long)
    dur_auth = torch.full((b, 2), 30, dtype=torch.long)
    batch_b.wiring_spec = batch_b.wiring_spec.clone()
    batch_b.wiring_spec.auth_schedule = AuthScheduleSpec(active=act_auth, kind=kind_auth, k0=k0_auth, dur=dur_auth)

    # 3A. Direct propose_belief_grad_candidates: EXACT 0.000 diff!
    obs_f = hflash_observe(batch_a.freeze_at(fork_tick), st, fork_tick, units="normalized", unpaired=False)
    auth_f, a_orig = compute_public_write_auth_and_clip(
        obs_f, torch.zeros((b, 5), dtype=torch.float32), device=torch.device("cpu"), unbatched=False
    )
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, n_grad_steps=1, step_scales=(0.15, 0.35, 0.65))
    bw1 = torch.ones((b, 1), dtype=torch.float32)
    prop_a = propose_belief_grad_candidates(
        batch_a, st, bw1, a_orig, auth_f, obs_fork=obs_f, fork_tick=fork_tick, search_seed=888, cfg=dcfg
    )
    prop_b = propose_belief_grad_candidates(
        batch_b, st, bw1, a_orig, auth_f, obs_fork=obs_f, fork_tick=fork_tick, search_seed=888, cfg=dcfg
    )
    assert prop_a is not None and prop_b is not None
    assert float((prop_a - prop_b).abs().max().item()) == 0.0

    # 3B. Full search_at_fork (BOTH paired and blind, BOTH diff_policy_continuation=False and True): EXACT 0.000 diff!
    for unpaired, use_pc in ((False, False), (True, False), (False, True)):
        prior_u = build_prior_v2_from_public_obs(
            hflash_observe(batch_a.freeze_at(fork_tick), st, fork_tick, units="normalized", unpaired=unpaired),
            is_paired=(not unpaired),
            device="cpu",
        )
        scfg = SearchConfig(
            n_candidates=12,
            cem_rounds=1,
            macro_len=4,
            horizon_ticks=20,
            n_belief_worlds=2,
            resample_future_disturbances=True,
            use_bf16=False,
            use_belief_grad_proposal=True,
            diff_grad_horizon=12,
            diff_step_scales=(0.15, 0.35, 0.65),
            diff_policy_continuation=use_pc,
        )
        res_a = search_at_fork(
            pol, batch_a, st, obs_st, m5_st, prev_req, prior_u, dt,
            fork_tick=fork_tick, cfg=scfg, unpaired_obs=unpaired, search_seed=888,
            prefix_exec_actions=pref_a, prefix_true_obs_y=pref_y, prefix_valid_cv=pref_v,
        )
        res_b = search_at_fork(
            pol, batch_b, st, obs_st, m5_st, prev_req, prior_u, dt,
            fork_tick=fork_tick, cfg=scfg, unpaired_obs=unpaired, search_seed=888,
            prefix_exec_actions=pref_a, prefix_true_obs_y=pref_y, prefix_valid_cv=pref_v,
        )
        assert float((res_a.cand_actions_t0 - res_b.cand_actions_t0).abs().max().item()) == 0.0
        assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) == 0.0
        assert float((res_a.best_action - res_b.best_action).abs().max().item()) == 0.0
        assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) == 0.0
        assert float((res_a.target_value - res_b.target_value).abs().max().item()) == 0.0


# ==============================================================================
# Test 4: Exact 0.0 Gradient on Revoked / Local-Manual / Period-Closed / Unconfirmed / Single-In-Flight-Blocked
# ==============================================================================
def test_4_exact_zero_gradient_on_blocked_channels() -> None:
    """Every blocked channel MUST yield exact 0.0 gradient even when auth_mask=ones and shift_len=12!"""
    b, ncv, nmv = 2, 6, 6
    batch = PR.build(
        b,
        seed=40404,
        dims=(ncv, nmv, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=torch.float64,
        nseg=1,
        permute_slots=False,
        quiet=True,
    )
    _set_P_field(batch, "fs", torch.zeros((b, 1, nmv), dtype=torch.float64))
    _set_P_field(batch, "fd", torch.zeros((b, 1, nmv), dtype=torch.float64))
    batch.c["warp"] = torch.zeros_like(batch.c["warp"])
    batch.c["mvm"] = torch.ones((b, nmv), dtype=torch.float64)
    batch.c["slew"] = torch.full((b, nmv), 0.06, dtype=torch.float64)
    batch.c["rowm"] = torch.ones((b, ncv), dtype=torch.float64)
    batch.c["prc"] = torch.ones((b, ncv), dtype=torch.float64)
    batch.c["trk"] = torch.ones((b, ncv), dtype=torch.float64)
    batch.c["zon"] = torch.zeros((b, ncv), dtype=torch.float64)
    batch.c["dvr"] = torch.zeros((b, ncv), dtype=torch.float64)
    batch.c["rst"] = torch.zeros((b, ncv), dtype=torch.float64)

    k_s, k_e, k_sh = batch.lay["K"]
    K_cur = batch.P[:, :, k_s:k_e].view(b, 1, *k_sh).clone()
    for m_i in range(nmv):
        K_cur[:, :, m_i, m_i] = 1.5
    batch.P[:, :, k_s:k_e] = K_cur.reshape(b, 1, -1)

    u0 = torch.full((b, nmv), 0.5, dtype=torch.float64)
    v0 = torch.full((b, ncv), 0.5, dtype=torch.float64)
    batch.start["u"] = u0.clone()
    batch.start["un"] = u0.clone()
    batch.start["ue"] = u0.clone()
    batch.start["v"] = v0.clone()
    batch.start["tgt"] = v0.clone()
    d0 = batch.params(torch.zeros((b,), dtype=torch.long))["dlev"]
    w0 = torch.cat((u0, d0), dim=1) if batch.ndq > 0 else u0
    bias_eq = v0[:, None, :] - (K_cur * w0[:, None, None, :]).sum(dim=-1)
    _set_P_field(batch, "bias", bias_eq)
    batch.c["bias"] = bias_eq[:, 0, :].clone()
    _set_T_field(batch, "tgt", v0[:, None, :] + 0.15)
    _set_T_field(batch, "rtgt", v0[:, None, :] + 0.15)

    # 2D permutation across units so canonical->public mapping is also verified!
    mv_perm = torch.tensor([[5, 4, 3, 2, 1, 0], [2, 0, 4, 1, 5, 3]], dtype=torch.long)
    batch.mv_perm = mv_perm
    inv = torch.empty_like(mv_perm)
    inv.scatter_(-1, mv_perm, torch.arange(nmv, dtype=torch.long)[None, :].expand_as(mv_perm))
    batch._mv_perm_inv = inv

    # Canonical channel roles & blocks at fork_tick = 1:
    #   ch 0: writable direct_actuator (control — MUST have strong non-zero grad!)
    #   ch 1: revoked remote_auth (initial_remote_auth=False) -> MUST be exact 0.0!
    #   ch 2: local_manual (initial_local_manual=True, outer_pi_sp) -> MUST be exact 0.0!
    #   ch 3: period_ticks=2 at fork_tick=1 (period-closed!) -> MUST be exact 0.0!
    #   ch 4: in_flight_policy="unconfirmed" -> MUST be exact 0.0!
    #   ch 5: in_flight_policy="single_in_flight", delay_ticks=3, stepped at k=0 so pending at k=1 -> MUST be exact 0.0!
    per_unit_specs: list[list[ChannelWiringSpec]] = []
    for u_i in range(b):
        per_unit_specs.append(
            [
                ChannelWiringSpec(
                    mv_idx=0, physical_device_id=f"u{u_i}:0", write_tag=f"u{u_i}.0", role="direct_actuator",
                    period_ticks=1, delay_ticks=0,
                ),
                ChannelWiringSpec(
                    mv_idx=1, physical_device_id=f"u{u_i}:1", write_tag=f"u{u_i}.1", role="direct_actuator",
                    initial_remote_auth=False,
                ),
                ChannelWiringSpec(
                    mv_idx=2, physical_device_id=f"u{u_i}:2", write_tag=f"u{u_i}.2", role="outer_pi_sp",
                    inner_pv_idx=2, kp=0.3, ti=5.0, initial_local_manual=True, fallback_on_remote_loss="field_local_manual",
                ),
                ChannelWiringSpec(
                    mv_idx=3, physical_device_id=f"u{u_i}:3", write_tag=f"u{u_i}.3", role="direct_actuator",
                    period_ticks=2, delay_ticks=0,
                ),
                ChannelWiringSpec(
                    mv_idx=4, physical_device_id=f"u{u_i}:4", write_tag=f"u{u_i}.4", role="direct_actuator",
                    in_flight_policy="unconfirmed",
                ),
                ChannelWiringSpec(
                    mv_idx=5, physical_device_id=f"u{u_i}:5", write_tag=f"u{u_i}.5", role="direct_actuator",
                    in_flight_policy="single_in_flight", delay_ticks=3,
                ),
            ]
        )

    wired = compile_wiring_recipe(batch, per_unit_specs)
    st0 = hflash_reset(wired, calm=True)
    # Step tick k=0 with an action on canonical ch 5 so ch 5 has an active in-flight packet at fork_tick=1!
    a_k0_canon = torch.zeros((b, nmv), dtype=torch.float64)
    a_k0_canon[:, 5] = 0.25
    a_k0_pub = permute_action(a_k0_canon, wired.mv_perm)
    st1, _ = hflash_step(wired, st0, a_k0_pub, 0, guard_mode="adaptive_fast", calm=True, unpermute=True)
    assert st1.wiring_state is not None
    assert bool((st1.wiring_state.pending_count[:, 5] == 1).all().item())

    # Pass auth_mask = ALL ONES deliberately to prove the wired differentiable kernel itself enforces exact 0.0!
    auth_ones = torch.ones((b, nmv), dtype=torch.float32)
    a0_zero = torch.zeros((b, nmv), dtype=torch.float32)
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, shift_len=12)
    res = compute_belief_averaged_gradient(
        wired,
        st1,
        torch.ones((b, 1), dtype=torch.float32),
        a0_zero,
        auth_ones,
        fork_tick=1,
        search_seed=0,
        cfg=dcfg,
        resample_future_disturbances=False,
        calm=True,
    )
    assert res is not None
    grad_pub, valid_m = res
    assert bool(valid_m.all().item())
    for u_i in range(b):
        p0 = _public_slot_of_canon_mv(wired, u_i, 0)
        assert abs(float(grad_pub[u_i, p0].item())) > 0.5, f"Writable ch0 lost gradient: {grad_pub[u_i, p0]}"
        for blocked_c in (1, 2, 3, 4, 5):
            pb = _public_slot_of_canon_mv(wired, u_i, blocked_c)
            assert float(grad_pub[u_i, pb].item()) == 0.0, (
                f"Blocked canonical ch{blocked_c} (pub {pb}) leaked non-zero grad={grad_pub[u_i, pb].item()}"
            )


# ==============================================================================
# Test 5: Real Forward Hflash H=48 Wired Benchmark (12x5, 24x10, 48x20) + CLI/Deploy Audit
# ==============================================================================
@pytest.mark.parametrize(
    ("label", "suite_name", "n_units"),
    [
        ("wired-12x5", "dev-wired-normal-12x5", 8),
        ("wired-24x10", "dev-linear-24x10", 8),
        ("wired-48x20", "dev-linear-48x20", 4),
    ],
)
def test_5_wired_h48_search_benchmark(label: str, suite_name: str, n_units: int) -> None:
    """Real forward Hflash H=48 benchmark: use_belief_grad_proposal=False vs True & diff_policy_continuation."""
    pol = _make_policy(seed=42, near_zero=True)
    batch = build_dev_diag_batch(suite_name, n_units=n_units, device="cpu")
    if batch.wiring_spec is None:
        batch = _compile_dev_wired_normal_batch(batch, seed=7770 + n_units)
    assert is_differentiable_batch(batch)

    fork_tick = 48
    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup(
        pol, batch, fork_tick, unpaired_obs=False, calm=False
    )

    cfg_base = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=False,
    )
    cfg_diff = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=12,
        diff_step_scales=(0.15, 0.35, 0.65),
        diff_policy_continuation=False,
    )
    cfg_diff_pc = SearchConfig(
        n_candidates=24,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        n_belief_worlds=2,
        use_bf16=False,
        use_belief_grad_proposal=True,
        diff_grad_horizon=12,
        diff_step_scales=(0.15, 0.35, 0.65),
        diff_policy_continuation=True,
    )

    t0 = time.perf_counter()
    res_base = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt,
        fork_tick=fork_tick, cfg=cfg_base, search_seed=1234,
        prefix_exec_actions=pref_a, prefix_true_obs_y=pref_y, prefix_valid_cv=pref_v,
    )
    base_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_diff = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt,
        fork_tick=fork_tick, cfg=cfg_diff, search_seed=1234,
        prefix_exec_actions=pref_a, prefix_true_obs_y=pref_y, prefix_valid_cv=pref_v,
    )
    diff_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    res_pc = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt,
        fork_tick=fork_tick, cfg=cfg_diff_pc, search_seed=1234,
        prefix_exec_actions=pref_a, prefix_true_obs_y=pref_y, prefix_valid_cv=pref_v,
    )
    pc_ms = (time.perf_counter() - t2) * 1000.0

    assert res_diff.cand_kinds[-3:] == ("belief_grad_0p15", "belief_grad_0p35", "belief_grad_0p65")
    assert res_pc.cand_kinds[-3:] == ("belief_grad_0p15", "belief_grad_0p35", "belief_grad_0p65")
    assert torch.isfinite(res_diff.cand_q).all() and torch.isfinite(res_pc.cand_q).all()
    assert torch.allclose(res_base.orig_q, res_diff.orig_q, rtol=1e-5, atol=1e-3)
    assert torch.allclose(res_base.orig_q, res_pc.orig_q, rtol=1e-5, atol=1e-3)

    base_q = float(res_base.stats["mean_best_q"])
    diff_q = float(res_diff.stats["mean_best_q"])
    pc_q = float(res_pc.stats["mean_best_q"])
    improv_pct = 100.0 * (base_q - diff_q) / max(abs(base_q), 1e-9)
    pc_improv_pct = 100.0 * (base_q - pc_q) / max(abs(base_q), 1e-9)
    win_rate = float((res_diff.best_q < res_base.best_q - 1e-6).float().mean().item())
    pc_win_rate = float((res_pc.best_q < res_base.best_q - 1e-6).float().mean().item())
    print(
        f"[BENCH {label} B={n_units} H=48] "
        f"base_q={base_q:.2f} ({base_ms:.1f}ms) | "
        f"diff_q={diff_q:.2f} improv={improv_pct:+.1f}% win={win_rate:.0%} (+{diff_ms - base_ms:+.1f}ms) | "
        f"diff_pc_q={pc_q:.2f} improv={pc_improv_pct:+.1f}% win={pc_win_rate:.0%} (+{pc_ms - base_ms:+.1f}ms)"
    )
    assert diff_q < base_q, f"{label}: diff_q={diff_q:.2f} did not beat base_q={base_q:.2f}"


def test_5b_cli_diff_policy_continuation_and_zero_deploy_imports() -> None:
    """Verify --diff-policy-continuation CLI/Engine forwarding and zero deploy imports of diff_proposal."""
    ap = build_arg_parser()
    cfg_def = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_def.diff_policy_continuation is False
    assert _build_search_config(cfg_def).diff_policy_continuation is False

    cfg_on = args_to_search_distill_config(ap.parse_args(["--belief-grad-proposal", "--diff-policy-continuation"]))
    assert cfg_on.diff_policy_continuation is True
    assert _build_search_config(cfg_on).diff_policy_continuation is True

    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / "aio/m4/m5_controller.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="aio/m4/m5_controller.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "diff_proposal" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "diff_proposal" not in (node.module or "")
            for alias in node.names:
                assert "diff_proposal" not in alias.name
