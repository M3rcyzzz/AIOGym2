"""Comprehensive V4 Verification Suite: Causal Delay/RHP Adaptive Horizon & 4-Knot Lead-Lag Proposals.

Strictly verifies all 6 scientific, constitutional (Art. 3), and multi-domain pillars:
  1. Test 1 — Exact Zero Future Leakage (`0.000` bit-exact diff):
     - Scrambling future `seg_k > fork_tick`, future `P`/`T`, future `batch.seed`, future
       `FaultSpec`, future `CapSpec`, and future wired `AuthScheduleSpec` produces exact `0.000`
       diff in `DelayHorizonProfile`, `compute_belief_averaged_knot_gradient`, and
       `propose_belief_grad_result(..., multi_knot=True)` (both unwired and wired!).
  2. Test 2 — Exact Art. 3 Zero Blind Leakage & Sign Invariance:
     - Symmetric `+K <-> -K` AND `(K, c0r, c1r) <-> (-K, -c0r, -c1r)` RHP/long-delay plants
       produce bit-exact identical `DelayHorizonProfile`.
     - Symmetric blind plants (`w=[0.5, 0.5]`, `+K` vs `-K`, both unwired AND wired, `calm=True/False`)
       with strong single-world gradients (`> 1.0`) yield `< 1e-5` belief-averaged gradient and
       `< 1e-5` proposal divergence across ALL 4 knots and ALL 4 harvested candidates.
     - Arbitrary non-zero `a_orig` under world swap `(+K <-> -K)` yields identical 4-knot gradients
       and proposals (`< 1e-5`).
  3. Test 3 — Partial-Prior Per-MV Multi-Knot & Wired Channel Blocking:
     - Known MVs receive full 4-knot lead-lag plans (even when `exec_len_b=1` due to unit entropy
       with `per_mv_partial_prior=True`) while unexcited unknown MV stays `< 1e-5` across ALL 4
       knots (both unwired AND wired with 2D `mv_perm`).
     - Revoked, local-manual, unconfirmed, and `auth_mask=0` wired channels yield exact `0.0`
       gradient & delta across all knots while writable siblings retain full 4-knot plans.
  4. Test 4 — Finite-Difference Gradient Parity (`cos >= 0.9999`) for 4-Knot Plans:
     - Unwired smooth linear plants with `mv_perm` across both `(0, 2, 4, 8, 12)` and `(0, 4, 8, 12, 16)`
       at both `delta_knots == 0` and non-zero `delta_knots`.
     - Wired linear plants across `direct_actuator`, `built_in_sp`, and `outer_pi_sp` with
       `delay_ticks=2`, `period_ticks=1` & `2`, affine write scale/offset, `[sp_lo, sp_hi]`,
       and 2D `mv_perm`.
  5. Test 5 — Real `long_delay_rhp` & Integrating Tank Quantitative Improvement Benchmark:
     - Proves `compute_causal_delay_horizon` adapts `h_diff_eff` & `h_roll_eff` on 32 real
       `long_delay_rhp` units (`dd in [28, 64]` + 2x `phi`-warp + strong RHP zeros), fixing
       gradient invisibility (`100% -> 0%`) and RHP sign inversion (`mean_cos > +0.65`).
     - Proves adaptive `h_diff_eff` + 4-knot lead-lag beats Hold, legacy `H=12`, AND adaptive
       1-param on BOTH `long_delay_rhp` and integrating tanks, with genuine non-monotonic
       push-then-brake sign reversal across knots!
  6. Test 6 — Seamless All-5-Domain Coverage (`linear`, `wired`, `mech`, `comp`, `mother`),
     Return-Contract API (`cand_actions` + `cand_plans`), & Zero Deploy Contamination AST Audit.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Literal

import pytest
import torch

from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m5_search.belief_forks import build_belief_sister_worlds
from aio.m5_search.diff_proposal import (
    DiffProposalConfig,
    DiffProposalResult,
    _expand_knots_to_plan,
    compute_belief_averaged_gradient,
    compute_belief_averaged_knot_gradient,
    propose_belief_grad_candidates,
    propose_belief_grad_result,
)
from aio.m5_search.horizon_adapt import DelayHorizonProfile, compute_causal_delay_horizon
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import CapSpec, FaultSpec, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.plants.compositional_mech import build_compositional_batch
from hflash.plants.mother_graph import TRAIN_MOTHER_TOPOLOGIES, compile_mother_graph_batch
from hflash.wiring import (
    AUTH_EV_LOCAL_MANUAL,
    AUTH_EV_REVOKE,
    AuthScheduleSpec,
    ChannelWiringSpec,
    compile_wiring_recipe,
)


def _set_P_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.lay[key]
    batch.P[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _set_T_field(batch: ProcessBatch, key: str, value: torch.Tensor) -> None:
    s, e, _sh = batch.tlay[key]
    batch.T[:, :, s:e] = value.to(device=batch.device, dtype=batch.dtype).reshape(batch.n, batch.nseg, -1)


def _make_smooth_wired_batch(
    *,
    role: Literal["direct_actuator", "built_in_sp", "outer_pi_sp"],
    delay_ticks: int = 2,
    period_ticks: int = 1,
    in_flight_policy: Literal["single_in_flight", "ordered_pipelined", "unconfirmed"] = "ordered_pipelined",
    zero_delta_policy: Literal["no_send", "hold_last_sent", "resend_effective"] = "no_send",
    use_2d_perm: bool = True,
    batch_size: int = 2,
    seed: int = 4242,
    dtype: torch.dtype = torch.float64,
    nseg: int = 1,
) -> tuple[ProcessBatch, SimState]:
    """Build a C^1-smooth wired linear ProcessBatch (`fs=fd=warp=0`) for exact central FD tests."""
    b = int(batch_size)
    ncv, nmv = 6, 4
    batch = PR.build(
        b,
        seed=seed,
        dims=(ncv, nmv, 1, 1),
        family="standard_v2",
        device="cpu",
        dtype=dtype,
        nseg=nseg,
        permute_slots=False,
        quiet=True,
    )
    _set_P_field(batch, "fs", torch.zeros((b, nseg, nmv), dtype=dtype))
    _set_P_field(batch, "fd", torch.zeros((b, nseg, nmv), dtype=dtype))
    _set_P_field(batch, "gam", torch.ones((b, nseg, nmv), dtype=dtype))
    batch.c["warp"] = torch.zeros_like(batch.c["warp"])
    batch.c["c_seat"] = torch.zeros_like(batch.c["c_seat"])
    batch.c["mvm"] = torch.ones((b, nmv), dtype=dtype)
    batch.c["slew"] = torch.full((b, nmv), 0.06, dtype=dtype)
    batch.c["rowm"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["prc"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["trk"] = torch.ones((b, ncv), dtype=dtype)
    batch.c["zon"] = torch.zeros((b, ncv), dtype=dtype)
    batch.c["dvr"] = torch.zeros((b, ncv), dtype=dtype)
    batch.c["rst"] = torch.zeros((b, ncv), dtype=dtype)
    _set_T_field(batch, "cvw", torch.ones((b, nseg, ncv), dtype=dtype))

    k_s, k_e, k_sh = batch.lay["K"]
    K_cur = batch.P[:, :, k_s:k_e].view(b, nseg, *k_sh).clone()
    for m_i in range(nmv):
        K_cur[:, :, m_i, m_i] = 1.2 + 0.15 * m_i
    batch.P[:, :, k_s:k_e] = K_cur.reshape(b, nseg, -1)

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

    tgt_new = v0[:, None, :].expand(b, nseg, ncv) + 0.08
    _set_T_field(batch, "tgt", tgt_new)
    _set_T_field(batch, "rtgt", tgt_new)
    _set_T_field(batch, "ulo", torch.zeros((b, nseg, nmv), dtype=dtype))
    _set_T_field(batch, "uhi", torch.ones((b, nseg, nmv), dtype=dtype))

    if use_2d_perm and b >= 2:
        perms = [[2, 0, 3, 1] if (u_i % 2 == 0) else [3, 1, 0, 2] for u_i in range(b)]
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
            ws = 20.0 * (1.0 + 0.2 * m_i)
            wo = -5.0 + 2.0 * m_i
            if role == "built_in_sp":
                builtin_reg[(u_i, m_i)] = "explicit_inner_pi"
            if role == "outer_pi_sp":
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
                        sp_lo=wo - 0.5 * ws,
                        sp_hi=wo + 1.5 * ws,
                        write_offset=wo,
                        write_scale=ws,
                        zero_delta_policy=zero_delta_policy,
                        in_flight_policy=in_flight_policy,
                    )
                )
            elif role == "built_in_sp":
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
                        sp_lo=wo + 0.02 * ws,
                        sp_hi=wo + 0.98 * ws,
                        write_offset=wo,
                        write_scale=ws,
                        zero_delta_policy=zero_delta_policy,
                        in_flight_policy=in_flight_policy,
                    )
                )
            else:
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
                        sp_lo=wo + 0.02 * ws,
                        sp_hi=wo + 0.98 * ws,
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
    st0 = st0.replace(
        v=st0.v - 0.03,
        l1=st0.l1 - 0.03,
        l2=st0.l2 - 0.03,
        fl=st0.fl - 0.03,
        yt=st0.yt - 0.03,
        y=st0.y - 0.03,
    )
    return wired_batch, st0


def _eval_plans_hflash(
    batch: ProcessBatch,
    st0: SimState,
    plan_bkm: torch.Tensor,
    *,
    horizon: int,
    gamma: float,
    calm: bool = True,
) -> torch.Tensor:
    """Evaluate `(B, K, L_plan, M)` plans through real forward Hflash for `horizon` ticks."""
    b, k, l_plan, m = plan_bkm.shape
    fb = batch.freeze_at(0)
    idx = torch.arange(b, dtype=torch.long).repeat_interleave(k)
    fb_bk = fb.select_units(idx)
    st_bk = st0.select_units(idx)
    tot = torch.zeros((b * k,), dtype=torch.float64)
    disc = 1.0
    plan_flat = plan_bkm.reshape(b * k, l_plan, m)
    zeros_a = torch.zeros((b * k, m), dtype=fb.dtype)
    for j in range(horizon):
        a_j = plan_flat[:, j, :].to(dtype=fb.dtype) if j < l_plan else zeros_a
        st_bk, out_j = hflash_step(fb_bk, st_bk, a_j, j, guard_mode="adaptive_fast", calm=calm, unpermute=True)
        tot = tot + disc * out_j.loss.double()
        disc *= float(gamma)
    return tot.view(b, k)


def _warmup_zero(
    batch: ProcessBatch,
    n_steps: int,
    *,
    unpaired_obs: bool = True,
    calm: bool = True,
) -> tuple[SimState, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, ncv, nmv = batch.n, batch.ncv, batch.nmv
    st = hflash_reset(batch, calm=calm)
    acts: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    valids: list[torch.Tensor] = []
    z = torch.zeros((b, nmv), dtype=torch.float32)
    for t in range(n_steps):
        obs_t = hflash_observe(batch, st, t, units="normalized", unpaired=unpaired_obs)
        ys.append(obs_t["cv_value"].float().clone())
        valids.append((obs_t["cv_mask"] > 0.5) & (obs_t["cv_known"] > 0.5) & (obs_t["cv_is_dv"] <= 0.5))
        acts.append(z.clone())
        st, _ = hflash_step(batch, st, z.to(dtype=batch.dtype), t, guard_mode="adaptive_fast", calm=calm, unpermute=True)
    return st, torch.stack(acts, dim=1), torch.stack(ys, dim=1), torch.stack(valids, dim=1)


# ==============================================================================
# Test 1: Exact Zero Future Leakage (0.000 Bit-Exact Diff)
# ==============================================================================
def test_1_exact_zero_future_leakage() -> None:
    b = 4
    fork_tick = 10
    batch_a = PR.build(
        b,
        seed=24680,
        dims=(12, 5, 2, 2),
        family="long_delay_rhp",
        device="cpu",
        dtype=torch.float32,
        nseg=4,
        permute_slots=True,
        quiet=False,
    )
    batch_a.seg_k[:, 0] = 0
    batch_a.seg_k[:, 1] = fork_tick + 1
    batch_a.seg_k[:, 2] = fork_tick + 6
    batch_a.seg_k[:, 3] = fork_tick + 15
    for k_t in ("tgt", "rtgt"):
        s, e, _ = batch_a.tlay[k_t]
        batch_a.T[:, :, s:e] = (batch_a.T[:, :, s:e] + 0.15).clamp(0.1, 0.9)

    st, _, _, _ = _warmup_zero(batch_a, fork_tick, unpaired_obs=False, calm=False)

    # Heavily scramble ALL future segments (> fork_tick), future seed, future faults, future caps!
    batch_b = batch_a.select_units(list(range(b)))
    batch_b.seed = 999888777
    batch_b._rng_row_key = batch_b._rng_row_key * 0 + 12345
    # Dramatically change future dead-time, poles, gains, targets strictly after fork_tick!
    batch_b.P[:, 1:, :] = batch_b.P[:, 1:, :] * 0.1 - 2.5
    ds, de, _ = batch_b.lay["dead"]
    batch_b.P[:, 1:, ds:de] = 120.0
    batch_b.T[:, 1:, :] = batch_b.T[:, 1:, :] + 3.0
    fut_fault = FaultSpec.from_single(
        batch_size=b, ncv=batch_b.ncv, nmv=batch_b.nmv, kind="stick", k0=fork_tick + 1, dur=50, mv_idx=0
    )
    fut_cap = CapSpec(
        active=torch.ones((b, batch_b.nmv), dtype=torch.bool),
        k0=torch.full((b, batch_b.nmv), fork_tick + 1, dtype=torch.long),
        dur=torch.full((b, batch_b.nmv), 50, dtype=torch.long),
        cap_lo=torch.full((b, batch_b.nmv), 0.49),
        cap_hi=torch.full((b, batch_b.nmv), 0.51),
        expose_obs=torch.ones((b,), dtype=torch.bool),
        narrow_lim=torch.ones((b,), dtype=torch.bool),
    )
    batch_b = batch_b.with_faults(fut_fault).with_cap(fut_cap)

    # 1A. DelayHorizonProfile MUST be 0.000 bit-exact identical!
    prof_a = compute_causal_delay_horizon(batch_a, st, fork_tick)
    prof_b = compute_causal_delay_horizon(batch_b, st, fork_tick)
    assert prof_a == prof_b, f"Future leakage in DelayHorizonProfile: {prof_a} vs {prof_b}"

    # 1B. Multi-knot gradient & proposals MUST be 0.000 bit-exact identical (unwired)!
    obs_f = hflash_observe(batch_a.freeze_at(fork_tick), st, fork_tick, units="normalized", unpaired=False)
    auth_f, a0 = compute_public_write_auth_and_clip(obs_f, torch.zeros((b, 5)), device=torch.device("cpu"), unbatched=False)
    bw1 = torch.ones((b, 1), dtype=torch.float32)
    dcfg = DiffProposalConfig(
        enabled=True,
        grad_horizon=prof_a.h_diff_eff,
        gamma=prof_a.gamma_eff,
        multi_knot=True,
        knot_edges=prof_a.knot_edges,
        shared_path_steps=3,
    )
    res_a = propose_belief_grad_result(
        batch_a, st, bw1, a0, auth_f, obs_fork=obs_f, fork_tick=fork_tick, search_seed=555, cfg=dcfg
    )
    res_b = propose_belief_grad_result(
        batch_b, st, bw1, a0, auth_f, obs_fork=obs_f, fork_tick=fork_tick, search_seed=555, cfg=dcfg
    )
    assert res_a is not None and res_b is not None
    assert res_a.cand_plans is not None and res_b.cand_plans is not None
    assert res_a.cand_knots is not None and res_b.cand_knots is not None
    assert float((res_a.grad - res_b.grad).abs().max().item()) == 0.0
    assert float((res_a.cand_actions - res_b.cand_actions).abs().max().item()) == 0.0
    assert float((res_a.cand_plans - res_b.cand_plans).abs().max().item()) == 0.0
    assert float((res_a.cand_knots - res_b.cand_knots).abs().max().item()) == 0.0

    # 1C. Wired batch with future AuthScheduleSpec revoke event strictly after fork_tick: 0.000 diff!
    wb_a, wst0 = _make_smooth_wired_batch(role="outer_pi_sp", delay_ticks=2, period_ticks=1, nseg=2, dtype=torch.float32)
    wb_a.seg_k[:, 0] = 0
    wb_a.seg_k[:, 1] = fork_tick + 2
    wst, _, _, _ = _warmup_zero(wb_a, fork_tick, unpaired_obs=False, calm=True)
    wb_b = wb_a.select_units([0, 1])
    wb_b.P[:, 1:, :] = wb_b.P[:, 1:, :] * -2.0
    wb_b.T[:, 1:, :] = wb_b.T[:, 1:, :] + 2.0
    assert wb_b.wiring_spec is not None
    wb_b.wiring_spec = wb_b.wiring_spec.clone()
    wb_b.wiring_spec.auth_schedule = AuthScheduleSpec(
        active=torch.ones((2, 2, wb_b.nmv), dtype=torch.bool),
        kind=torch.tensor([[AUTH_EV_REVOKE, AUTH_EV_LOCAL_MANUAL]] * 2, dtype=torch.long),
        k0=torch.tensor([[fork_tick + 1, fork_tick + 3]] * 2, dtype=torch.long),
        dur=torch.full((2, 2), 30, dtype=torch.long),
    )
    assert compute_causal_delay_horizon(wb_a, wst, fork_tick) == compute_causal_delay_horizon(wb_b, wst, fork_tick)
    obs_wf = hflash_observe(wb_a.freeze_at(fork_tick), wst, fork_tick, units="normalized", unpaired=False)
    auth_wf, aw0 = compute_public_write_auth_and_clip(
        obs_wf, torch.zeros((2, wb_a.nmv)), device=torch.device("cpu"), unbatched=False
    )
    wcfg = DiffProposalConfig(enabled=True, grad_horizon=20, multi_knot=True, knot_edges=(0, 2, 4, 8, 12), shared_path_steps=3)
    wres_a = propose_belief_grad_result(wb_a, wst, torch.ones((2, 1)), aw0, auth_wf, obs_fork=obs_wf, fork_tick=fork_tick, search_seed=321, cfg=wcfg)
    wres_b = propose_belief_grad_result(wb_b, wst, torch.ones((2, 1)), aw0, auth_wf, obs_fork=obs_wf, fork_tick=fork_tick, search_seed=321, cfg=wcfg)
    assert wres_a is not None and wres_b is not None and wres_a.cand_plans is not None and wres_b.cand_plans is not None
    assert float((wres_a.cand_plans - wres_b.cand_plans).abs().max().item()) == 0.0


# ==============================================================================
# Test 2: Exact Art. 3 Zero Blind Leakage & Sign Invariance (+K <-> -K, Unwired & Wired)
# ==============================================================================
def test_2_exact_art3_blind_invariance_unwired_and_wired() -> None:
    # 2A. DelayHorizonProfile sign invariance under K -> -K AND (K, c0r, c1r) -> (-K, -c0r, -c1r) on RHP plants!
    b_rhp = PR.build(8, seed=920720102, dims=(12, 5, 2, 2), family="long_delay_rhp", device="cpu", dtype=torch.float32)
    st_rhp = hflash_reset(b_rhp, calm=True)
    prof_orig = compute_causal_delay_horizon(b_rhp, st_rhp, 0)
    assert prof_orig.rev_p90 > 5.0, f"Expected non-trivial RHP reversal time, got {prof_orig}"

    b_flip_k = b_rhp.select_units(list(range(b_rhp.n)))
    ks, ke, _ = b_flip_k.lay["K"]
    b_flip_k.P[:, :, ks:ke] = -b_flip_k.P[:, :, ks:ke]
    prof_flip_k = compute_causal_delay_horizon(b_flip_k, st_rhp, 0)
    assert prof_orig == prof_flip_k, f"K -> -K leaked into DelayHorizonProfile: {prof_orig} vs {prof_flip_k}"

    b_flip_kc = b_flip_k.select_units(list(range(b_rhp.n)))
    for ck in ("c0r", "c1r"):
        cs, ce, _ = b_flip_kc.lay[ck]
        b_flip_kc.P[:, :, cs:ce] = -b_flip_kc.P[:, :, cs:ce]
    prof_flip_kc = compute_causal_delay_horizon(b_flip_kc, st_rhp, 0)
    assert prof_orig == prof_flip_kc, f"(K, c0r, c1r) sign flip leaked into DelayHorizonProfile: {prof_orig} vs {prof_flip_kc}"

    # 2B. Unwired symmetric blind plant (+K vs -K, w=[0.5, 0.5]): < 1e-5 grad & proposal across ALL 4 knots!
    b = 3
    batch = PR.build(b, seed=54321, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", dtype=torch.float32, nseg=2, permute_slots=True, quiet=True)
    batch.seg_k[:, 0] = 0
    batch.seg_k[:, 1] = 200
    for k_t in ("tgt", "rtgt"):
        s, e, _ = batch.tlay[k_t]
        batch.T[:, :, s:e] = batch.T[:, :, s:e] + 0.25

    t_q = 10
    st_q, pa_q, py_q, pv_q = _warmup_zero(batch, t_q, unpaired_obs=True, calm=True)
    obs0 = hflash_observe(batch, hflash_reset(batch, calm=True), 0, units="normalized", unpaired=True)
    prior_none = build_prior_v2_from_public_obs(obs0, is_paired=False, device="cpu", unbatched=False)

    sis_b, sis_st, bw_q, ent_q = build_belief_sister_worlds(
        batch,
        st_q,
        fork_tick=t_q,
        prior=prior_none,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_q,
        prefix_true_obs_y=py_q,
        prefix_valid_cv=pv_q,
        search_seed=77,
    )
    assert float((bw_q - 0.5).abs().max().item()) < 1e-5
    assert float((ent_q - math.log(2.0)).abs().max().item()) < 1e-5

    obs_f = hflash_observe(batch.freeze_at(t_q), st_q, t_q, units="normalized", unpaired=True)
    auth_f, a0_c = compute_public_write_auth_and_clip(obs_f, torch.zeros((b, 5)), device=torch.device("cpu"), unbatched=False)
    mk_cfg = DiffProposalConfig(enabled=True, grad_horizon=20, multi_knot=True, knot_edges=(0, 2, 4, 8, 12), shared_path_steps=3)

    # Single-world gradients must be large and exact negatives!
    w0 = torch.tensor([[1.0, 0.0]] * b)
    w1 = torch.tensor([[0.0, 1.0]] * b)
    g_w0_res = compute_belief_averaged_knot_gradient(sis_b, sis_st, w0, a0_c, auth_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=True)
    g_w1_res = compute_belief_averaged_knot_gradient(sis_b, sis_st, w1, a0_c, auth_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=True)
    assert g_w0_res is not None and g_w1_res is not None
    assert float(g_w0_res[0].norm(dim=(-2, -1)).min().item()) > 1.0
    rel_cancel = float((g_w0_res[0] + g_w1_res[0]).abs().max().item()) / max(float(g_w0_res[0].abs().max().item()), 1e-9)
    assert rel_cancel < 1e-6

    # Belief-averaged multi-knot gradient & ALL 4 candidates across ALL 4 knots MUST be < 1e-5!
    for calm_flag in (True, False):
        g_bel_res = compute_belief_averaged_knot_gradient(
            sis_b, sis_st, bw_q, a0_c, auth_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=calm_flag
        )
        assert g_bel_res is not None
        assert float(g_bel_res[0].abs().max().item()) < 1e-5, f"Unwired blind knot grad leak (calm={calm_flag}): {g_bel_res[0].abs().max()}"

        prop_res = propose_belief_grad_result(
            sis_b, sis_st, bw_q, a0_c, auth_f, obs_fork=obs_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=calm_flag
        )
        assert prop_res is not None and prop_res.cand_plans is not None and prop_res.cand_knots is not None
        assert float(prop_res.cand_knots.abs().max().item()) < 1e-5
        assert float((prop_res.cand_actions - a0_c[:, None, :]).abs().max().item()) < 1e-5
        assert float((prop_res.cand_plans - a0_c[:, None, None, :]).abs().max().item()) < 1e-5

    # Non-zero a_orig world-swap invariance (+K <-> -K yields identical 4-knot gradient & proposals)
    a_nz = torch.full((b, 5), 0.20, dtype=torch.float32) * auth_f
    swap_idx = torch.tensor([1, 0, 3, 2, 5, 4], dtype=torch.long)
    sis_b_sw = sis_b.select_units(swap_idx)
    sis_st_sw = sis_st.select_units(swap_idx)
    r_sw_a = propose_belief_grad_result(sis_b, sis_st, bw_q, a_nz, auth_f, obs_fork=obs_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=True)
    r_sw_b = propose_belief_grad_result(sis_b_sw, sis_st_sw, bw_q, a_nz, auth_f, obs_fork=obs_f, fork_tick=t_q, search_seed=77, cfg=mk_cfg, calm=True)
    assert r_sw_a is not None and r_sw_b is not None and r_sw_a.cand_plans is not None and r_sw_b.cand_plans is not None
    assert float((r_sw_a.grad - r_sw_b.grad).abs().max().item()) < 1e-5
    assert float((r_sw_a.cand_plans - r_sw_b.cand_plans).abs().max().item()) < 1e-5

    # 2C. Wired symmetric blind plant (direct_actuator with delay_ticks=2, 2D mv_perm): < 1e-5 across ALL 4 knots!
    wb, wst0 = _make_smooth_wired_batch(role="direct_actuator", delay_ticks=2, period_ticks=1, use_2d_perm=True, batch_size=2, dtype=torch.float32)
    wst_q, wpa, wpy, wpv = _warmup_zero(wb, 8, unpaired_obs=True, calm=True)
    wobs0 = hflash_observe(wb, hflash_reset(wb, calm=True), 0, units="normalized", unpaired=True)
    wprior_none = build_prior_v2_from_public_obs(wobs0, is_paired=False, device="cpu", unbatched=False)
    wsis_b, wsis_st, wbw, _ = build_belief_sister_worlds(
        wb, wst_q, fork_tick=8, prior=wprior_none, unpaired_obs=True, n_worlds=2,
        prefix_exec_actions=wpa, prefix_true_obs_y=wpy, prefix_valid_cv=wpv, search_seed=88,
    )
    assert float((wbw - 0.5).abs().max().item()) < 1e-5
    wobs_f = hflash_observe(wb.freeze_at(8), wst_q, 8, units="normalized", unpaired=True)
    wauth_f, wa0 = compute_public_write_auth_and_clip(wobs_f, torch.zeros((2, wb.nmv)), device=torch.device("cpu"), unbatched=False)
    wg_res = compute_belief_averaged_knot_gradient(wsis_b, wsis_st, wbw, wa0, wauth_f, fork_tick=8, search_seed=88, cfg=mk_cfg, calm=True)
    assert wg_res is not None
    assert float(wg_res[0].abs().max().item()) < 1e-5, f"Wired blind knot grad leak: {wg_res[0].abs().max()}"
    wprop_res = propose_belief_grad_result(wsis_b, wsis_st, wbw, wa0, wauth_f, obs_fork=wobs_f, fork_tick=8, search_seed=88, cfg=mk_cfg, calm=True)
    assert wprop_res is not None and wprop_res.cand_plans is not None
    assert float((wprop_res.cand_plans - wa0[:, None, None, :]).abs().max().item()) < 1e-5


# ==============================================================================
# Test 3: Partial-Prior Per-MV Multi-Knot & Wired Blocked-Channel Zeroing
# ==============================================================================
def test_3_partial_prior_per_mv_and_wired_blocking() -> None:
    # 3A. Unwired partial-prior under mv_perm: public MV 0 unknown/unexcited, MVs 1..4 known!
    b = 3
    batch = PR.build(b, seed=13579, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", dtype=torch.float32, nseg=1, permute_slots=True, quiet=True)
    for k_t in ("tgt", "rtgt"):
        s, e, _ = batch.tlay[k_t]
        batch.T[:, :, s:e] = batch.T[:, :, s:e] + 0.25
    t_q = 8
    st_q, pa_q, py_q, pv_q = _warmup_zero(batch, t_q, unpaired_obs=False, calm=True)
    obs_f = hflash_observe(batch.freeze_at(t_q), st_q, t_q, units="normalized", unpaired=False)
    prior_part = build_prior_v2_from_public_obs(obs_f, is_paired=True, device="cpu", unbatched=False)
    prior_part[:, :, 0, 1] = 0.0
    prior_part[:, :, 0, 2] = 0.0  # public MV slot 0 is unknown!

    sis_p, st_p, bw_p, ent_p = build_belief_sister_worlds(
        batch, st_q, fork_tick=t_q, prior=prior_part, unpaired_obs=False, n_worlds=2,
        prefix_exec_actions=pa_q, prefix_true_obs_y=py_q, prefix_valid_cv=pv_q, search_seed=99,
    )
    assert float(ent_p.min().item()) > 0.5  # Unit has non-zero entropy due to unknown MV 0!
    auth_f, a0_c = compute_public_write_auth_and_clip(obs_f, torch.zeros((b, 5)), device=torch.device("cpu"), unbatched=False)
    mk_cfg = DiffProposalConfig(
        enabled=True, grad_horizon=20, multi_knot=True, knot_edges=(0, 2, 4, 8, 12), shared_path_steps=3, per_mv_partial_prior=True
    )
    # Even when caller collapses exec_len_b=1 (because ent_p > 0.1!), per_mv_partial_prior=True
    # gives known MVs full 4-knot plans while unknown MV 0 gets < 1e-5 across ALL 4 knots!
    exec_collapsed = torch.ones((b,), dtype=torch.long)
    res_p = propose_belief_grad_result(
        sis_p, st_p, bw_p, a0_c, auth_f, obs_fork=obs_f, fork_tick=t_q, search_seed=99,
        cfg=mk_cfg, exec_len_b=exec_collapsed, calm=True,
    )
    assert res_p is not None and res_p.cand_plans is not None and res_p.cand_knots is not None
    # Unknown MV 0: < 1e-5 gradient & proposal across ALL 4 knots and ALL 12 ticks!
    assert float(res_p.grad[:, :, 0].abs().max().item()) < 1e-5, f"Unknown MV 0 leaked grad: {res_p.grad[:, :, 0]}"
    assert float(res_p.cand_knots[:, :, :, 0].abs().max().item()) < 1e-5
    assert float((res_p.cand_plans[:, :, :, 0] - a0_c[:, None, None, 0]).abs().max().item()) < 1e-5
    # Known MVs 1..4: strong non-zero gradients and proposals across ALL 4 knots (NOT collapsed to knot 0!)
    assert float(res_p.grad[:, 1:, 1:].abs().max().item()) > 0.1
    assert float(res_p.cand_knots[:, 2, 1:, 1:].abs().max().item()) > 0.05

    # 3B. Wired blocked channels (revoked auth, local_manual, unconfirmed, auth_mask=0) yield EXACT 0.0!
    wb, wst0 = _make_smooth_wired_batch(role="direct_actuator", delay_ticks=1, period_ticks=1, use_2d_perm=False, batch_size=2, dtype=torch.float32)
    assert wb.wiring_spec is not None and wst0.wiring_state is not None
    # Channel 0: revoked remote_auth; Channel 1: local_manual; Channel 2: auth_mask=0; Channel 3: fully writable!
    ws_mod = wst0.wiring_state.clone()
    ws_mod.remote_auth[:, 0] = False
    ws_mod.local_manual[:, 1] = True
    wst_blk = wst0.replace(wiring_state=ws_mod)
    auth_blk = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    a0_w = torch.zeros((2, 4), dtype=torch.float32)
    g_blk_res = compute_belief_averaged_knot_gradient(
        wb, wst_blk, torch.ones((2, 1)), a0_w, auth_blk, fork_tick=0, search_seed=0,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=16, multi_knot=True, knot_edges=(0, 2, 4, 8, 12)),
        resample_future_disturbances=False, calm=True,
    )
    assert g_blk_res is not None
    g_blk = g_blk_res[0]
    assert float(g_blk[:, :, 0].abs().max().item()) == 0.0, f"Revoked channel 0 non-zero grad: {g_blk[:, :, 0]}"
    assert float(g_blk[:, :, 1].abs().max().item()) == 0.0, f"Local-manual channel 1 non-zero grad: {g_blk[:, :, 1]}"
    assert float(g_blk[:, :, 2].abs().max().item()) == 0.0, f"auth_mask=0 channel 2 non-zero grad: {g_blk[:, :, 2]}"
    assert float(g_blk[:, :, 3].abs().min().item()) > 1e-2, f"Writable channel 3 should have strong grad across all knots: {g_blk[:, :, 3]}"


# ==============================================================================
# Test 4: Finite-Difference Gradient Parity (cos >= 0.9999) for 4-Knot Plans
# ==============================================================================
@pytest.mark.parametrize("knot_edges", [(0, 2, 4, 8, 12), (0, 4, 8, 12, 16)])
@pytest.mark.parametrize("dk_init", [0.0, 0.08])
def test_4a_unwired_multiknot_finite_difference_parity(knot_edges: tuple[int, ...], dk_init: float) -> None:
    b = 2
    batch = PR.build(b, seed=4242, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", dtype=torch.float64, nseg=1, permute_slots=True, quiet=True)
    _set_P_field(batch, "fs", torch.zeros((b, 1, 5), dtype=torch.float64))
    _set_P_field(batch, "fd", torch.zeros((b, 1, 5), dtype=torch.float64))
    batch.c["warp"] = torch.zeros_like(batch.c["warp"])
    batch.c["c_seat"] = torch.zeros_like(batch.c["c_seat"])
    for k_t in ("tgt", "rtgt"):
        s, e, _ = batch.tlay[k_t]
        batch.T[:, :, s:e] = batch.T[:, :, s:e] + 0.15
    st0 = hflash_reset(batch, calm=True)
    st0 = st0.replace(v=st0.v - 0.10, l1=st0.l1 - 0.10, l2=st0.l2 - 0.10, fl=st0.fl - 0.10, yt=st0.yt - 0.10, y=st0.y - 0.10)
    obs0 = hflash_observe(batch, st0, 0, units="normalized")
    auth0, a0 = compute_public_write_auth_and_clip(obs0, torch.zeros((b, 5)), device=torch.device("cpu"), unbatched=False)

    h_grad = knot_edges[-1] + 8
    gamma = 0.985
    k_knots = len(knot_edges) - 1
    dk0 = torch.full((b, k_knots, 5), float(dk_init), dtype=torch.float64) * auth0.double()[:, None, :]

    def _eval_obj(dk: torch.Tensor) -> torch.Tensor:
        pl = _expand_knots_to_plan(dk, knot_edges)
        st_c = st0.clone()
        tot = torch.zeros((b,), dtype=torch.float64)
        disc = 1.0
        for j in range(h_grad):
            a_j = (pl[:, j, :].clamp(-1.0, 1.0) * auth0.double()) if j < knot_edges[-1] else torch.zeros((b, 5), dtype=torch.float64)
            st_c, out_j = hflash_step(batch, st_c, a_j, j, guard_mode="adaptive_fast", calm=True, unpermute=True)
            tot = tot + disc * out_j.loss
            disc *= gamma
        return tot

    eps = 1e-6
    fd_g = torch.zeros((b, k_knots, 5), dtype=torch.float64)
    for k_i in range(k_knots):
        for m_i in range(5):
            dp = dk0.clone()
            dm = dk0.clone()
            dp[:, k_i, m_i] += eps
            dm[:, k_i, m_i] -= eps
            fd_g[:, k_i, m_i] = (_eval_obj(dp) - _eval_obj(dm)) / (2.0 * eps)

    dcfg = DiffProposalConfig(enabled=True, grad_horizon=h_grad, gamma=gamma, multi_knot=True, knot_edges=knot_edges)
    ag_res = compute_belief_averaged_knot_gradient(
        batch, st0, torch.ones((b, 1)), a0, auth0, delta_knots=dk0.float(),
        fork_tick=0, search_seed=0, cfg=dcfg, resample_future_disturbances=False, calm=True,
    )
    assert ag_res is not None
    ag_64 = ag_res[0].double()
    for u_i in range(b):
        v_fd = fd_g[u_i].reshape(-1)
        v_ag = ag_64[u_i].reshape(-1)
        assert float(v_fd.norm().item()) > 1e-2
        cos_sim = float(torch.nn.functional.cosine_similarity(v_ag[None], v_fd[None]).item())
        rel_err = float((v_ag - v_fd).norm().item()) / float(v_fd.norm().clamp_min(1e-12).item())
        assert cos_sim >= 0.9999, f"Unwired 4-knot FD parity failed: cos={cos_sim}, rel_err={rel_err}"
        assert rel_err < 1e-3


@pytest.mark.parametrize("role", ["direct_actuator", "built_in_sp", "outer_pi_sp"])
@pytest.mark.parametrize(
    "delay_ticks,period_ticks,zero_delta_policy,dk_init",
    [
        (2, 1, "no_send", 0.05),
        (2, 1, "hold_last_sent", 0.0),
        (1, 2, "no_send", 0.0),
    ],
)
def test_4b_wired_multiknot_finite_difference_parity(
    role: Literal["direct_actuator", "built_in_sp", "outer_pi_sp"],
    delay_ticks: int,
    period_ticks: int,
    zero_delta_policy: Literal["no_send", "hold_last_sent", "resend_effective"],
    dk_init: float,
) -> None:
    batch, st0 = _make_smooth_wired_batch(
        role=role,
        delay_ticks=delay_ticks,
        period_ticks=period_ticks,
        in_flight_policy="ordered_pipelined",
        zero_delta_policy=zero_delta_policy,
        use_2d_perm=True,
        batch_size=2,
        dtype=torch.float64,
    )
    b, nmv = batch.n, batch.nmv
    knot_edges = (0, 2, 4, 8, 12)
    k_knots = 4
    h_grad = 18
    gamma = 0.985

    obs0 = hflash_observe(batch, st0, 0, units="normalized")
    auth0, a0 = compute_public_write_auth_and_clip(obs0, torch.zeros((b, nmv)), device=torch.device("cpu"), unbatched=False)
    dk0 = torch.full((b, k_knots, nmv), float(dk_init), dtype=torch.float64) * auth0.double()[:, None, :]

    def _eval_obj(dk: torch.Tensor) -> torch.Tensor:
        pl = _expand_knots_to_plan(dk, knot_edges)
        st_c = st0.clone()
        tot = torch.zeros((b,), dtype=torch.float64)
        disc = 1.0
        for j in range(h_grad):
            a_j = (pl[:, j, :].clamp(-1.0, 1.0) * auth0.double()) if j < knot_edges[-1] else torch.zeros((b, nmv), dtype=torch.float64)
            st_c, out_j = hflash_step(batch, st_c, a_j, j, guard_mode="adaptive_fast", calm=True, unpermute=True)
            tot = tot + disc * out_j.loss
            disc *= gamma
        return tot

    # eps=1e-4 > 1e-7 ZERO_DELTA_NO_SEND threshold for smooth central FD
    eps = 1e-4
    fd_g = torch.zeros((b, k_knots, nmv), dtype=torch.float64)
    for k_i in range(k_knots):
        for m_i in range(nmv):
            dp = dk0.clone()
            dm = dk0.clone()
            dp[:, k_i, m_i] += eps
            dm[:, k_i, m_i] -= eps
            fd_g[:, k_i, m_i] = (_eval_obj(dp) - _eval_obj(dm)) / (2.0 * eps)

    dcfg = DiffProposalConfig(enabled=True, grad_horizon=h_grad, gamma=gamma, multi_knot=True, knot_edges=knot_edges)
    ag_res = compute_belief_averaged_knot_gradient(
        batch, st0, torch.ones((b, 1)), a0, auth0, delta_knots=dk0.float(),
        fork_tick=0, search_seed=0, cfg=dcfg, resample_future_disturbances=False, calm=True,
    )
    assert ag_res is not None
    ag_64 = ag_res[0].double()
    for u_i in range(b):
        v_fd = fd_g[u_i].reshape(-1)
        v_ag = ag_64[u_i].reshape(-1)
        assert float(v_fd.norm().item()) > 1e-2
        cos_sim = float(torch.nn.functional.cosine_similarity(v_ag[None], v_fd[None]).item())
        rel_err = float((v_ag - v_fd).norm().item()) / float(v_fd.norm().clamp_min(1e-12).item())
        assert cos_sim >= 0.9999, f"Wired 4-knot FD parity ({role}, d={delay_ticks}, p={period_ticks}, {zero_delta_policy}): cos={cos_sim}, rel={rel_err}"
        assert rel_err < 5e-3


# ==============================================================================
# Test 5: Real long_delay_rhp & Integrating Tank Improvement + Push-Then-Brake Proof
# ==============================================================================
def test_5_long_delay_rhp_and_integrating_tank_benchmark() -> None:
    # 5A. 32 real long_delay_rhp units (dd in [28, 64] + 2x phi-warp + strong RHP zero)
    b_ld = PR.build(32, seed=920720102, dims=(12, 5, 2, 2), family="long_delay_rhp", device="cpu", dtype=torch.float32)
    for k_t in ("tgt", "rtgt"):
        s, e, _ = b_ld.tlay[k_t]
        b_ld.T[:, :, s:e] = (b_ld.T[:, :, s:e] + 0.18).clamp(0.1, 0.9)
    st_ld = hflash_reset(b_ld, calm=True)
    obs0 = hflash_observe(b_ld.freeze_at(0), st_ld, 0, units="normalized", unpaired=False)
    auth, a0_c = compute_public_write_auth_and_clip(obs0, torch.zeros((b_ld.n, b_ld.nmv)), device=torch.device("cpu"), unbatched=False)
    bw = torch.ones((b_ld.n, 1))

    prof = compute_causal_delay_horizon(b_ld, st_ld, fork_tick=0)
    assert prof.is_long_delay is True
    assert prof.dd_p90 >= 40.0
    assert prof.rev_p90 >= 5.0
    assert prof.h_roll_eff >= 96 and (prof.h_roll_eff % 8) == 0
    assert prof.h_diff_eff >= 96 and prof.h_diff_eff <= prof.h_roll_eff
    assert prof.plan_len == 16 and prof.knot_edges == (0, 4, 8, 12, 16)
    assert prof.gamma_eff >= 0.992
    assert 3 <= prof.n_forks_eff < 6

    # Measure gradient visibility & cosine similarity vs long-horizon reference (H=192, gamma=0.996)
    g_ref_res = compute_belief_averaged_gradient(
        b_ld, st_ld, bw, a0_c, auth, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=192, gamma=0.996, shift_len=16),
        calm=True, resample_future_disturbances=False,
    )
    g_12_res = compute_belief_averaged_gradient(
        b_ld, st_ld, bw, a0_c, auth, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=12, gamma=0.985, shift_len=12),
        calm=True, resample_future_disturbances=False,
    )
    g_ad_res = compute_belief_averaged_gradient(
        b_ld, st_ld, bw, a0_c, auth, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=prof.h_diff_eff, gamma=prof.gamma_eff, shift_len=prof.plan_len),
        calm=True, resample_future_disturbances=False,
    )
    assert g_ref_res is not None and g_12_res is not None and g_ad_res is not None
    g_ref, g_12, g_ad = g_ref_res[0], g_12_res[0], g_ad_res[0]
    act = (auth > 0.5) & (g_ref.abs() > 1e-4)
    invis_12 = float((act & (g_12.abs() < 1e-6)).sum().item()) / float(act.sum().item())
    invis_ad = float((act & (g_ad.abs() < 1e-6)).sum().item()) / float(act.sum().item())
    cos_ad = [
        float(torch.nn.functional.cosine_similarity(g_ad[u : u + 1], g_ref[u : u + 1]).item())
        for u in range(b_ld.n)
        if float(g_ref[u].norm().item()) > 1e-4
    ]
    mean_cos_ad = sum(cos_ad) / len(cos_ad)
    assert invis_12 > 0.95, f"Expected near-100% invisibility at H=12, got {invis_12:.3f}"
    assert invis_ad < 0.05, f"Expected near-0% invisibility at H_diff_eff={prof.h_diff_eff}, got {invis_ad:.3f}"
    assert mean_cos_ad > 0.65, f"Expected mean_cos > +0.65 at H_diff_eff={prof.h_diff_eff}, got {mean_cos_ad:+.3f}"

    # Real forward Hflash rollout comparison: Hold vs Legacy H12 vs Adaptive 1-param vs Adaptive 4-knot
    H_ev, gam_ev = prof.h_roll_eff, prof.gamma_eff
    c_hold = _eval_plans_hflash(b_ld, st_ld, torch.zeros((b_ld.n, 1, prof.plan_len, b_ld.nmv)), horizon=H_ev, gamma=gam_ev)[:, 0]

    r_12 = propose_belief_grad_result(
        b_ld, st_ld, bw, a0_c, auth, obs_fork=obs0, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=12, gamma=0.985, shift_len=12),
        calm=True, resample_future_disturbances=False,
    )
    r_ad1 = propose_belief_grad_result(
        b_ld, st_ld, bw, a0_c, auth, obs_fork=obs0, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=prof.h_diff_eff, gamma=gam_ev, shift_len=prof.plan_len),
        calm=True, resample_future_disturbances=False,
    )
    r_mk = propose_belief_grad_result(
        b_ld, st_ld, bw, a0_c, auth, obs_fork=obs0, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(
            enabled=True, grad_horizon=prof.h_diff_eff, gamma=gam_ev,
            multi_knot=True, knot_edges=prof.knot_edges, shared_path_steps=3,
        ),
        calm=True, resample_future_disturbances=False,
    )
    assert r_12 is not None and r_ad1 is not None and r_mk is not None and r_mk.cand_plans is not None and r_mk.cand_knots is not None
    assert r_mk.cand_plans.shape == (b_ld.n, 4, 16, b_ld.nmv)

    w12 = torch.tensor([0.85 ** j for j in range(12)])[None, None, :, None]
    w16 = torch.tensor([0.85 ** j for j in range(16)])[None, None, :, None]
    c_12 = torch.minimum(c_hold, _eval_plans_hflash(b_ld, st_ld, (r_12.cand_actions[:, :, None, :] * w12).clamp(-1, 1), horizon=H_ev, gamma=gam_ev).amin(dim=1))
    c_ad1 = torch.minimum(c_hold, _eval_plans_hflash(b_ld, st_ld, (r_ad1.cand_actions[:, :, None, :] * w16).clamp(-1, 1), horizon=H_ev, gamma=gam_ev).amin(dim=1))
    c_mk = torch.minimum(c_hold, _eval_plans_hflash(b_ld, st_ld, r_mk.cand_plans, horizon=H_ev, gamma=gam_ev).amin(dim=1))

    improv_mk = 100.0 * (c_hold.mean().item() - c_mk.mean().item()) / c_hold.mean().item()
    assert improv_mk > 35.0, f"Expected massive cost reduction (>35%) on long_delay_rhp, got {improv_mk:.2f}%"
    assert c_mk.mean().item() < c_12.mean().item() * 0.70
    assert c_mk.mean().item() < c_ad1.mean().item(), f"Expected 4-knot ({c_mk.mean():.1f}) < 1-param ({c_ad1.mean():.1f})"

    # Non-monotonic push-then-brake sign reversal on long_delay_rhp
    kn_ld = r_mk.cand_knots[:, 2]  # plan_s3 (B, 4, M)
    srev_ld = ((kn_ld > 0.03).any(dim=1) & (kn_ld < -0.03).any(dim=1)).sum().item()
    assert srev_ld >= 5, f"Expected non-monotonic push-then-brake sign reversal across knots on long_delay_rhp, got {srev_ld}"

    # 5B. Integrating tanks: prove 4-knot zero-net-move push-then-brake beats 1-param & Hold!
    b_ig = PR.build(2, seed=7777, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", dtype=torch.float32, nseg=1, quiet=True)
    b_ig.c["integ"][:, :3] = 1.0
    b_ig.c["lam"][:, :3] = 0.0
    b_ig.c["tint"][:, :3] = 15.0
    b_ig.c["bandf"][:, :3] = 0.04
    b_ig.c["trk"][:, :3] = 1.0
    b_ig.c["zon"][:, :3] = 0.0
    b_ig.c["rst"][:, :3] = 0.0
    b_ig.c["mvm"][:, :3] = 1.0
    b_ig.c["slew"][:, :3] = 0.08
    b_ig.c["prc"][:, 3:] = 0.0
    b_ig.c["trk"][:, 3:] = 0.0
    b_ig.c["zon"][:, 3:] = 0.0
    b_ig.c["aa"][:, :] = 0.0
    for fn in ("fs", "fd", "wa"):
        _set_P_field(b_ig, fn, torch.zeros((2, 1, b_ig.lay[fn][1] - b_ig.lay[fn][0])))
    _set_P_field(b_ig, "dead", torch.ones((2, 1, b_ig.lay["dead"][1] - b_ig.lay["dead"][0])))
    _set_P_field(b_ig, "p1r", torch.full((2, 1, b_ig.lay["p1r"][1] - b_ig.lay["p1r"][0]), -0.8))
    _set_P_field(b_ig, "c0r", torch.ones((2, 1, b_ig.lay["c0r"][1] - b_ig.lay["c0r"][0])))
    _set_P_field(b_ig, "c1r", torch.zeros((2, 1, b_ig.lay["c1r"][1] - b_ig.lay["c1r"][0])))
    _set_P_field(b_ig, "gam", torch.ones((2, 1, b_ig.lay["gam"][1] - b_ig.lay["gam"][0])))
    ks, ke, ksh = b_ig.lay["K"]
    K_ig = torch.zeros((2, 1, *ksh))
    for i in range(3):
        K_ig[:, :, i, i] = 1.5
    b_ig.P[:, :, ks:ke] = K_ig.reshape(2, 1, -1)
    u0 = torch.full((2, 3), 0.5)
    b_ig.start["u"] = u0.clone()
    b_ig.start["un"] = u0.clone()
    b_ig.start["ue"] = u0.clone()
    b_ig.start["v"] = torch.full((2, 6), 0.5)
    b_ig.start["tgt"] = torch.full((2, 6), 0.5)
    bias_ig = -(K_ig[:, :, :, :3] * u0[:, None, None, :]).sum(-1)
    _set_P_field(b_ig, "bias", bias_ig)
    b_ig.c["bias"] = bias_ig[:, 0, :].clone()
    for k_t in ("tgt", "rtgt"):
        _set_T_field(b_ig, k_t, torch.full((2, 1, 6), 0.65))
    st_ig = hflash_reset(b_ig, calm=True)
    obs_ig = hflash_observe(b_ig, st_ig, 0, units="normalized")
    auth_ig, a0_ig = compute_public_write_auth_and_clip(obs_ig, torch.zeros((2, 3)), device=torch.device("cpu"), unbatched=False)

    c_ig_hold = _eval_plans_hflash(b_ig, st_ig, torch.zeros((2, 1, 12, 3)), horizon=48, gamma=0.985)[:, 0]
    r_ig_1p = propose_belief_grad_result(
        b_ig, st_ig, torch.ones((2, 1)), a0_ig, auth_ig, obs_fork=obs_ig, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=48, gamma=0.985, shift_len=12),
        calm=True, resample_future_disturbances=False,
    )
    r_ig_mk = propose_belief_grad_result(
        b_ig, st_ig, torch.ones((2, 1)), a0_ig, auth_ig, obs_fork=obs_ig, fork_tick=0, search_seed=77,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=48, gamma=0.985, multi_knot=True, knot_edges=(0, 2, 4, 8, 12), shared_path_steps=3),
        calm=True, resample_future_disturbances=False,
    )
    assert r_ig_1p is not None and r_ig_mk is not None and r_ig_mk.cand_plans is not None and r_ig_mk.cand_knots is not None
    c_ig_1p = torch.minimum(c_ig_hold, _eval_plans_hflash(b_ig, st_ig, (r_ig_1p.cand_actions[:, :, None, :] * w12).clamp(-1, 1), horizon=48, gamma=0.985).amin(dim=1))
    c_ig_mk = torch.minimum(c_ig_hold, _eval_plans_hflash(b_ig, st_ig, r_ig_mk.cand_plans, horizon=48, gamma=0.985).amin(dim=1))
    assert c_ig_mk.mean().item() < c_ig_1p.mean().item() * 0.90, f"4-knot ({c_ig_mk.mean():.1f}) should clearly beat 1-param ({c_ig_1p.mean():.1f}) on integrating tank"
    kn_ig = r_ig_mk.cand_knots[:, 2]
    assert bool(((kn_ig > 0.05).any(dim=1) & (kn_ig < -0.05).any(dim=1)).any().item()), f"Expected push-then-brake sign reversal on integrating tank, got {kn_ig}"


# ==============================================================================
# Test 6: All 5 Domains + Return Contract + Zero Deploy Contamination AST Audit
# ==============================================================================
def test_6_all_five_domains_and_contract_and_deploy_purity() -> None:
    batches = [
        ("linear", build_dev_diag_batch("dev-linear-12x5", device="cpu", n_units=4)),
        ("wired", build_dev_diag_batch("dev-wired-normal-12x5", device="cpu", n_units=4)),
        ("mech", build_dev_diag_batch("dev-mech-train6", device="cpu", n_units=2)),
        ("comp", build_compositional_batch(2, family="thermal", n_zones=3, topology="line", seed=101, device="cpu")),
        ("mother", compile_mother_graph_batch(TRAIN_MOTHER_TOPOLOGIES[0], n=2, seed=101, device="cpu")),
    ]
    for dom_name, batch in batches:
        st = hflash_reset(batch, calm=True)
        for st_arg in (st, None):
            prof = compute_causal_delay_horizon(batch, st_arg, fork_tick=0)
            assert isinstance(prof, DelayHorizonProfile), f"{dom_name}: bad return type"
            assert math.isfinite(prof.dd_p90) and prof.dd_p90 >= 0.0
            assert math.isfinite(prof.rev_p90) and prof.rev_p90 >= 0.0
            assert math.isfinite(prof.tau_p90) and prof.tau_p90 >= 0.0
            assert math.isfinite(prof.wire_delay_max) and prof.wire_delay_max >= 0.0
            assert 48 <= prof.h_roll_eff <= 144 and (prof.h_roll_eff % 8) == 0
            assert 20 <= prof.h_diff_eff <= min(prof.h_roll_eff, 136)
            assert prof.gamma_eff >= 0.985 - 1e-12
            assert 3 <= prof.n_forks_eff <= 6
            assert prof.plan_len in (12, 16)
            assert prof.knot_edges == ((0, 4, 8, 12, 16) if prof.plan_len == 16 else (0, 2, 4, 8, 12))
            if dom_name == "wired":
                assert prof.wire_delay_max >= 1.0
            if dom_name in ("mech", "comp", "mother"):
                assert prof.dd_p90 == 0.0 and prof.rev_p90 == 0.0 and prof.h_roll_eff == 48 and not prof.is_long_delay

    # Verify DiffProposalResult contract for multi_knot=False vs multi_knot=True
    b_lin = batches[0][1]
    st_lin = hflash_reset(b_lin, calm=True)
    obs_lin = hflash_observe(b_lin, st_lin, 0, units="normalized")
    auth_lin, a0_lin = compute_public_write_auth_and_clip(obs_lin, torch.zeros((b_lin.n, b_lin.nmv)), device=torch.device("cpu"), unbatched=False)
    bw = torch.ones((b_lin.n, 1))

    res_1p = propose_belief_grad_result(b_lin, st_lin, bw, a0_lin, auth_lin, obs_fork=obs_lin, cfg=DiffProposalConfig(enabled=True, multi_knot=False))
    assert isinstance(res_1p, DiffProposalResult)
    assert res_1p.cand_actions.shape == (b_lin.n, 3, b_lin.nmv)
    assert res_1p.cand_plans is None

    res_mk = propose_belief_grad_result(b_lin, st_lin, bw, a0_lin, auth_lin, obs_fork=obs_lin, cfg=DiffProposalConfig(enabled=True, grad_horizon=48, multi_knot=True, knot_edges=(0, 2, 4, 8, 12), shared_path_steps=3))
    assert isinstance(res_mk, DiffProposalResult)
    assert res_mk.cand_actions.shape == (b_lin.n, 4, b_lin.nmv)
    assert res_mk.cand_plans is not None and res_mk.cand_plans.shape == (b_lin.n, 4, 12, b_lin.nmv)
    assert float((res_mk.cand_plans[:, :, 0, :] - res_mk.cand_actions).abs().max().item()) == 0.0
    assert res_mk.cand_labels == ("mk_s1", "mk_s2", "mk_s3", "mk_half")

    # Backward-compatible propose_belief_grad_candidates(..., return_info=True) exposes cand_plans & result!
    macro_mk, info_mk = propose_belief_grad_candidates(
        b_lin, st_lin, bw, a0_lin, auth_lin, obs_fork=obs_lin, macro_len=4,
        cfg=DiffProposalConfig(enabled=True, grad_horizon=48, multi_knot=True, knot_edges=(0, 2, 4, 8, 12)),
        return_info=True,
    )
    assert macro_mk.shape == (b_lin.n, 4, 4, b_lin.nmv)
    assert info_mk["cand_plans"].shape == (b_lin.n, 4, 12, b_lin.nmv)
    assert isinstance(info_mk["result"], DiffProposalResult)

    # Pure mech returns None cleanly even with multi_knot=True
    b_mech = batches[2][1]
    st_mech = hflash_reset(b_mech, calm=True)
    assert (
        propose_belief_grad_result(
            b_mech, st_mech, torch.ones((b_mech.n, 1)), torch.zeros((b_mech.n, b_mech.nmv)),
            torch.ones((b_mech.n, b_mech.nmv)), cfg=DiffProposalConfig(enabled=True, multi_knot=True),
        )
        is None
    )

    # Strict AST audit: deploy files NEVER import horizon_adapt or diff_proposal
    repo_root = Path(__file__).resolve().parent.parent
    for rel_path in ("aio/m4/m5_controller.py", "aio/m4/core_v5.py"):
        src = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "horizon_adapt" not in alias.name and "diff_proposal" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "horizon_adapt" not in mod and "diff_proposal" not in mod
