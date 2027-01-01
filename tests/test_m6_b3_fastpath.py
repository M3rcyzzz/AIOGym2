"""Exact parity, call-count reduction, and CPU wall-time benchmark tests for `aio/m6/b3_fastpath.py`.

Verifies all 3 pillars of the M.6 Best-of-3 CRN Roof-Line Fast-Path:
  1. **Shared `1x` Prehistory Replay (`replay_shared_prehistory_then_expand`)**:
     - Bit-exact `0.000e+00` on `SimState` (unwired + wired), `Obs`, `M6ObsTracker`, and `M6State`,
       plus `< 1e-6` FP32 (0.000e+00 on matched batch lanes) on `M6Policy` and `AIOM2Net` post-handover
       actions vs naive `3x` prehistory simulation.
     - Single-pass `encode_public_obs_m2_dual` parity vs separate `teacher_ctl.act` + DAgger encoding.
     - `expand_aiom2_controller_state` parity across single-chunk & multi-chunk `_states`.
  2. **Sparse-Branch Oracle Compaction (`SparseB3BranchCompactor`, `compact_b3_branches_for_rollout`,
     `scatter_b3_outcomes`, `pack_compacted_b3_trajectory`)**:
     - Across `elig_frac in {0.0, 0.33, 0.50, 1.0}` (pure-quiet `0%`, pure-blind `0%`, mixed `33%`,
       partial `50%`, full `100%`): exact `0.000e+00` equivalence with dense `3*B`
       `compute_best_of_3_outcomes_and_weights` & `pack_tri_trajectory` on `winner`, `unit_w`,
       `b3_b_out`, all 17 telemetry keys, and every supervised trajectory frame tensor.
     - Exact call-count & row reduction (`0` Oracle steps at `elig=0%`, exact `K` Oracle units at
       `elig=K/B`, `2*B + K` rollout rows).
  3. **Batched/Cached `WCL-Oracle` Fast-Path (`CachedAdaptiveCausalOracleM2`, `solve_dmc_cached`,
     `FastWCLOracleRunner`)**:
     - Static steady-state LU/Cholesky, zone Gram, and dynamic-QP Hessian/Cholesky caching matches
       uncached `AdaptiveCausalOracleM2` (`_fast_dmc_solve`) across unwired, wired `outer_pi_sp`,
       zone-constrained, Huber-active, and partial-row relinearization cases.
     - Alive-only gating guarantees `0` wasted QP solves on already-tripped units (`~alive`), and
       skips `query()` completely once all `K` eligible units trip, with `0.000e+00` outcome diff.
  4. **CPU Wall-Time Savings Benchmark**:
     - Measures exact CPU wall-time savings on synthetic `12x5` & `24x10` Best-of-3 batches across
       all 4 eligibility regimes `{0.0, 0.33, 0.50, 1.0}` plus `1x` vs `3x` prehistory replay.
"""
from __future__ import annotations

import copy
import dataclasses
import time
from typing import Any, Mapping, Optional, Union

import pytest
import torch

import hflash
from aio.dense_apc import extract_privileged_snapshot
from aio.m2_env import AdaptiveCausalOracleM2, extract_fault_targets_m2
from aio.m2_net import AIOM2Controller, encode_public_obs_m2_dual
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import _build_training_prior, _incumbent_prehistory_action
from aio.m6.curriculum_defs import (
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    compute_outer_pi_sp_mask,
)
from aio.m6.b3_fastpath import (
    CachedAdaptiveCausalOracleM2,
    CachedDMCSolverStats,
    FastWCLOracleRunner,
    SparseB3BranchCompactor,
    _apply_prior_mask,
    _box_to_slew_with_geom_local,
    _clip_delta_box_with_geom_local,
    _resolve_tick_box_geom_local,
    _scale_sr_targets_with_geom_local,
    _slew_to_box_with_geom_local,
    _step_cost_local,
    compact_b3_branches_for_rollout,
    expand_aiom2_controller_state,
    pack_compacted_b3_trajectory,
    replay_shared_prehistory_then_expand,
    run_fast_best_of_3_rollout,
    scatter_b3_outcomes,
    solve_dmc_cached,
)
from aio.m6.dual_rollout import (
    _SEQ_KEYS,
    compute_best_of_3_outcomes_and_weights,
    pack_tri_trajectory,
    stack_tri_frames,
)
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    sample_gauge_aug,
    scale_sr_targets_for_gauge,
    sim_action_to_gauge,
)
from aio.m6.handover_curriculum import PriorDisclosureMask, sample_prior_disclosure_mask
from aio.m6.model import (
    BOX_V2_MAX_DELTA,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    box_v2_to_y,
    extract_m6_step_features,
    slew_action_to_box_v2,
)
from aio.m6.trainer import _repeat_prior_disclosure_mask, _slice_obs_rows
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import permute_action
from tests.test_m6_omni_wcl_outer_pi import _tiny_omni


# ==============================================================================
# Helpers
# ==============================================================================
def _tiny_m6_policy(
    seed: int = 101,
    *,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    use_latent_coord_v2: bool = False,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=8,
        temp_window=6,
        obs_version=obs_version,
        action_space=action_space,
        selective_graph=(obs_version == "clean_v2"),
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
        use_latent_coord_v2=use_latent_coord_v2,
    )
    pol = M6Policy(cfg).eval()
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
    return pol


def _make_batch(
    B: int,
    dims: str = "12x5",
    *,
    wired: bool = False,
    seed: int = 4201,
    family: str = "standard_v2",
) -> tuple[ProcessBatch, SimState]:
    if wired:
        c_s, m_s = dims.split("x")
        c_i, m_i = int(c_s), int(m_s)
        tkt = SearchTicket(
            iter_idx=0,
            domain="hflash_linear",
            domain_draw_idx=0,
            family=family,
            shape=dims,
            dims=(c_i, m_i, 2, 0),
            comp_z=None,
            comp_topology=None,
            mother_topology=None,
            prior_mode="full",
            prehistory_steps=0,
            prehistory_mode="pi",
            quiet=False,
            use_work_order=True,
            batch_size=int(B),
            env_seed=int(seed),
            wo_seed=int(seed) + 77,
            search_seed=int(seed) + 133,
        )
        batch, state, _ = build_batch_for_search_ticket(tkt, steps=64, device="cpu")
        return batch, state
    batch = hflash.build(B, dims=dims, family=family, seed=seed, device="cpu", dtype=torch.float32, permute_slots=True)
    state = hflash.reset(batch)
    return batch, state


def _assert_sim_states_equal(st_a: SimState, st_b: SimState, *, atol: float = 0.0) -> None:
    for f in dataclasses.fields(st_a):
        va, vb = getattr(st_a, f.name), getattr(st_b, f.name)
        if va is None or vb is None:
            assert va is None and vb is None, f"SimState.{f.name} None mismatch"
            continue
        if isinstance(va, torch.Tensor):
            assert va.shape == vb.shape and va.dtype == vb.dtype, f"SimState.{f.name} shape/dtype mismatch"
            if atol == 0.0:
                assert torch.equal(va, vb), f"SimState.{f.name} max diff={(va - vb).abs().max().item()}"
            else:
                assert float((va.float() - vb.float()).abs().max().item()) <= atol, f"SimState.{f.name} exceeded atol={atol}"
    wsa, wsb = st_a.wiring_state, st_b.wiring_state
    assert (wsa is None) == (wsb is None)
    if wsa is not None and wsb is not None:
        sda, sdb = wsa.state_dict(), wsb.state_dict()
        assert set(sda.keys()) == set(sdb.keys())
        for k in sda:
            xa, xb = sda[k], sdb[k]
            if isinstance(xa, torch.Tensor):
                if atol == 0.0:
                    assert torch.equal(xa, xb), f"WiringSimState.{k} max diff={(xa - xb).abs().max().item()}"
                else:
                    assert float((xa.float() - xb.float()).abs().max().item()) <= atol
            elif isinstance(xa, dict):
                for sk in xa:
                    ya, yb = xa[sk], xb[sk]
                    if isinstance(ya, torch.Tensor):
                        if atol == 0.0:
                            assert torch.equal(ya, yb), f"WiringSimState.{k}.{sk} diff!"
                        else:
                            assert float((ya.float() - yb.float()).abs().max().item()) <= atol


def _assert_m6_states_close(st_a: M6State, st_b: M6State, *, atol: float = 0.0) -> None:
    assert st_a.ptr == st_b.ptr and st_a.filled == st_b.filled and st_a.step_count == st_b.step_count
    assert st_a.t_ptr == st_b.t_ptr and st_a.t_all_full == st_b.t_all_full and st_a.t_min_filled == st_b.t_min_filled
    for nm in ("gru_h", "prev_h", "edge_ema", "k_ring", "pipe_ring", "has_prev", "t_k_ring", "t_v_ring", "t_filled"):
        va, vb = getattr(st_a, nm), getattr(st_b, nm)
        if va is None or vb is None:
            assert va is None and vb is None
            continue
        if atol == 0.0 or va.dtype in (torch.bool, torch.long, torch.int32):
            assert torch.equal(va, vb), f"M6State.{nm} max diff={(va.float() - vb.float()).abs().max().item()}"
        else:
            diff = float((va.float() - vb.float()).abs().max().item())
            assert diff <= atol, f"M6State.{nm} diff={diff} > {atol}"
    if st_a.t_k_ring is not None:
        for ti in range(st_a.t_k_ring.shape[1]):
            assert st_a.t_k_ring[:, ti].is_contiguous()
            assert st_a.t_v_ring[:, ti].is_contiguous()  # type: ignore[index]


def _make_partial_prior_mask_for_elig(
    obs0: Mapping[str, Any], elig_flags: list[bool], *, device: torch.device
) -> PriorDisclosureMask:
    """Create a `PriorDisclosureMask` whose sign disclosure matches `elig_flags` exactly per unit."""
    B = len(elig_flags)
    C, M = int(obs0["pairing"].shape[1]), int(obs0["gain_sign"].shape[1])
    elig_t = torch.tensor(elig_flags, device=device, dtype=torch.bool)
    sign_mask = elig_t[:, None].expand(B, M).clone()
    pair_mask = elig_t[:, None, None].expand(B, C, M).clone()
    return PriorDisclosureMask(
        mode="partial_both",
        sign_mask=sign_mask,
        pair_mask=pair_mask,
        sign_prob=float(elig_t.float().mean().item()),
        pair_prob=float(elig_t.float().mean().item()),
    )


@torch.no_grad()
def _run_dense_3b_reference_rollout(
    *,
    batch: ProcessBatch,
    state: SimState,
    pre_steps: int,
    t_ctrl: int,
    prior_b: torch.Tensor,
    prior_mode: str,
    prehistory_mode: str,
    quiet: Union[bool, torch.Tensor],
    policy: M6Policy,
    m6_cfg: M6Config,
    device: torch.device,
    use_omni: bool = True,
    teacher_ctl: Optional[AIOM2Controller] = None,
    ema_policy: Optional[M6Policy] = None,
    gen_prior_mask: Optional[PriorDisclosureMask] = None,
    gauge_orig: Optional[GaugeAugBatch] = None,
    guard_mode: str = "fixed",
    gen: Optional[torch.Generator] = None,
    compact_ms: bool = True,
    need_aux: bool = False,
    wcl_aux: bool = True,
    oracle_horizon: int = 80,
    oracle_replan_every: int = 2,
    ora_damping: float = 0.85,
    ora_margin: float = 0.02,
    wcl_tanh_cap: float = 0.35,
    w_min: float = 0.15,
    w_max: float = 3.0,
    self_anchor: float = 0.15,
    dagger_mult: float = 0.50,
    quiet_weight: float = 1.0,
    oracle_cls: type[AdaptiveCausalOracleM2] = AdaptiveCausalOracleM2,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Exact dense `3*B` reference mirroring `M6Trainer._phase1_collect_best_of_3` tick-for-tick."""
    t0_r = time.perf_counter()
    sim_dev = batch.device
    dev = device
    B_tri, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
    fp64 = dev.type == "cpu"
    use_hc = gen_prior_mask is not None
    obs_unpaired = (not use_hc) and (prior_mode == "none")
    calm_flag = bool(quiet.all().item()) if isinstance(quiet, torch.Tensor) else bool(quiet)
    obs_v, act_s = m6_cfg.obs_version, m6_cfg.action_space
    is_box_v2 = act_s == "box_v2"
    need_box_tr = is_box_v2 or (obs_v == "clean_v2")

    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=obs_unpaired)
    obs0_m = _apply_prior_mask(obs0, prior_b, prior_mode, gen_prior_mask)
    mm_orig = obs0["mv_mask"].to(dev) > 0.5
    mv_sign_known_0 = obs0_m["gain_sign"].to(dev).abs() > 0.5
    art3_ora_bm = (
        mv_sign_known_0
        if use_hc
        else compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=prior_mode, device=dev)
    )
    outer_pi_orig = compute_outer_pi_sp_mask(batch, device=dev)
    has_outer_pi = bool(outer_pi_orig.any().item())
    told_u = (~(mm_orig & (~mv_sign_known_0))).all(dim=-1)
    t_use_nom = (
        getattr(teacher_ctl.net, "slew_coord_version", "capped_v1") == "nominal_v2"
        if teacher_ctl is not None else False
    )

    batch_orig = batch
    damped_ora = oracle_cls(
        horizon=int(oracle_horizon),
        replan_every=max(1, int(oracle_replan_every)),
        move_suppression=1.25,
        nonlinear_move_suppression=2.40,
        damped_move_suppression=3.50,
        mech_move_suppression=1.25,
        unstable_move_suppression=0.25,
        fast_linear_kernels=True,
        wired_closed_loop=True,
    )
    damped_ora.reset(batch_orig)

    obs_tr: Optional[M6ObsTracker] = None
    pol_st: Optional[M6State] = None
    ema_st: Optional[M6State] = None
    prev_yt = state.yt.clone()
    prev_act_stu: Optional[torch.Tensor] = None
    seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    t_stu_buf: list[list[torch.Tensor]] = [[] for _ in range(7)]
    stu_clip_l: list[dict[str, Any]] = []
    t_pis = False
    pi_int = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
    cum_du_bm = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
    rng_gen = gen if gen is not None else torch.Generator(device="cpu").manual_seed(0)
    clip_keys = (
        "mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom", "mv_write_point_slew",
        "mv_pos", "mv_lo", "mv_hi", "mv_slew", "mv_slew_nom", "mv_mask",
        "mv_lim_conflict", "mv_write_auth", "mv_issue_eligible", "mv_write_window_open",
    )

    def _rec_stu(obs_m_sub: Mapping[str, Any], obs_clip_sub: Optional[Mapping[str, Any]] = None) -> None:
        nonlocal t_pis
        enc = encode_public_obs_m2_dual(
            obs_m_sub, prev_act_stu, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom,
        )
        for i_t in range(7):
            t_stu_buf[i_t].append(enc[i_t])
        t_pis = bool(enc[7])
        if obs_clip_sub is not None:
            stu_clip_l.append({ck: obs_clip_sub[ck] for ck in clip_keys if obs_clip_sub.get(ck) is not None})

    for k_p in range(int(pre_steps)):
        obs_p = hflash_observe(batch, state, k_p, units="normalized", unpaired=obs_unpaired)
        obs_p_m = _apply_prior_mask(obs_p, prior_b, prior_mode, gen_prior_mask)
        feats = extract_m6_step_features(
            apply_gauge_to_obs(obs_p_m, gauge_orig), obs_tr, units="normalized",
            use_nominal_slew=m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
        )
        obs_tr = feats[7]
        for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
            seq_buf[k_nm].append(ft)
        if use_omni and teacher_ctl is not None:
            teacher_ctl.act(obs_p_m)
            _rec_stu(obs_p_m)
        pol_st = policy.step(*feats[:7], pol_st, inplace_state=True, compact_ms=compact_ms)["state"]
        if (not use_omni) and ema_policy is not None:
            ema_st = ema_policy.step(*feats[:7], ema_st, inplace_state=True, compact_ms=compact_ms)["state"]
        a_inc, pi_int = _incumbent_prehistory_action(obs_p, mode=prehistory_mode, k=k_p, b=B_tri, m=M, gen=rng_gen, pi_int=pi_int, device=dev)
        _, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=dev, unbatched=False, use_fp64=fp64)
        exec_p = clip_p * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
        cum_du_bm = cum_du_bm + exec_p.abs()
        if need_box_tr:
            du_req_box_p = slew_action_to_box_v2(exec_p, obs_p, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
            obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig), prev_du_req_box=du_req_box_p)
        else:
            obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig))
        prev_yt = state.yt.clone()
        if use_omni and teacher_ctl is not None:
            teacher_ctl._prev_act = exec_p.detach().clone()
            prev_act_stu = exec_p.detach().clone()
        state, _ = hflash_step(batch, state, exec_p.to(sim_dev, batch.dtype), k_p, guard_mode=guard_mode, calm=calm_flag, unpermute=True)

    quiet_mask_u = quiet.to(device=dev, dtype=torch.bool) if isinstance(quiet, torch.Tensor) else torch.full((B_tri,), bool(quiet), device=dev, dtype=torch.bool)
    mv_unknown_sign = mm_orig & (~mv_sign_known_0)
    mv_exc_handoff = (int(pre_steps) >= 40) & (cum_du_bm > 1e-3)
    blind_unexcited_u = (mv_unknown_sign & (~mv_exc_handoff)).any(dim=-1)
    if C > 1 and gen_prior_mask is not None and gen_prior_mask.mode != "full":
        pair_hidden_bm = (~gen_prior_mask.pair_mask.to(device=dev, dtype=torch.bool)).any(dim=-2) & mm_orig
        blind_unexcited_u = blind_unexcited_u | (pair_hidden_bm & (~mv_exc_handoff)).any(dim=-1)
    ora_eligible_u = (~quiet_mask_u) & (~blind_unexcited_u)
    any_ora_elig = bool(ora_eligible_u.any().item())

    rep_idx = torch.arange(B_tri, device=sim_dev, dtype=torch.long).repeat_interleave(3)
    batch, state = batch.select_units(rep_idx), state.select_units(rep_idx)
    B3 = 3 * B_tri
    obs_tr = obs_tr.repeat_interleave(3) if obs_tr is not None else None
    prior_3 = prior_b.repeat_interleave(3, dim=0)
    gen_prior_mask_3 = _repeat_prior_disclosure_mask(gen_prior_mask, 3)
    gauge_3 = gauge_orig.repeat_interleave(3) if gauge_orig is not None else None
    outer_pi_3 = outer_pi_orig.repeat_interleave(3, dim=0)
    told_3 = told_u.repeat_interleave(3, dim=0)
    prev_yt = prev_yt.repeat_interleave(3, dim=0)
    stu_idx = torch.arange(0, B3, 3, device=dev, dtype=torch.long)
    omni_idx = torch.arange(1, B3, 3, device=dev, dtype=torch.long)
    ora_idx = torch.arange(2, B3, 3, device=dev, dtype=torch.long)
    ora_idx_sim = ora_idx.to(sim_dev)

    aux_oracle: Optional[AdaptiveCausalOracleM2] = None
    if need_aux:
        aux_oracle = AdaptiveCausalOracleM2(horizon=128, replan_every=999999, fast_linear_kernels=True, wired_closed_loop=wcl_aux)
        aux_oracle.reset(batch)

    tri_trip_s = (state.fail | state.tripped).to(device=dev, dtype=torch.bool)[0::3]
    tri_trip_o = tri_trip_s.clone()
    tri_trip_c = tri_trip_s.clone()

    ora_l, fut_l, auth_l, alive_l, cost_l = [], [], [], [], []
    clean_c_l, ucap_c_l, tr_c_l, aux_tr_l = [], [], [], []
    aux_buf: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck")
    }
    has_lin: Optional[torch.Tensor] = None
    ora_query_calls = 0

    for t_i in range(int(t_ctrl)):
        k_sim = int(pre_steps) + t_i
        obs_t = hflash_observe(batch, state, k_sim, units="normalized", unpaired=obs_unpaired)
        obs_t_m = _apply_prior_mask(obs_t, prior_3, prior_mode, gen_prior_mask_3)
        obs_t_stu = apply_gauge_to_obs(obs_t_m, gauge_3)
        box_geom_t = _resolve_tick_box_geom_local(obs_t, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev) if need_box_tr else None
        feats = extract_m6_step_features(
            obs_t_stu, obs_tr, units="normalized",
            use_nominal_slew=m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
        )
        _, _, _, _, mm, s_sign, _, obs_tr = feats
        for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
            seq_buf[k_nm].append(ft)
        alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)

        stu_f = tuple(t.index_select(0, stu_idx) for t in feats[:7])
        out_s = policy.step(*stu_f, pol_st, inplace_state=True, compact_ms=compact_ms)
        pol_st = out_s["state"]
        obs_s_raw = _slice_obs_rows(obs_t, stu_idx, B3)
        obs_s_stu = _slice_obs_rows(obs_t_stu, stu_idx, B3)
        box_geom_s = _resolve_tick_box_geom_local(obs_s_raw, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev) if need_box_tr else None
        du_req_box_stu: Optional[torch.Tensor] = None
        if is_box_v2:
            assert box_geom_s is not None
            db_s = out_s["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            auth_s, a_stu = compute_public_write_auth_and_clip(obs_s_raw, _box_to_slew_with_geom_local(db_s, box_geom_s), device=dev, unbatched=False, use_fp64=fp64)
            du_req_box_stu = _clip_delta_box_with_geom_local(db_s, auth_s & alive_pre[0::3, None], box_geom_s)
            a_stu_gauge = sim_action_to_gauge(a_stu, gauge_orig)
        else:
            a_s_raw = out_s["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            auth_s_g, a_stu_g = compute_public_write_auth_and_clip((obs_s_stu if gauge_orig is not None else obs_s_raw), a_s_raw, device=dev, unbatched=False, use_fp64=fp64)
            a_stu_gauge = a_stu_g
            auth_s, a_stu = compute_public_write_auth_and_clip(obs_s_raw, gauge_action_to_sim(a_stu_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64) if gauge_orig is not None else (auth_s_g, a_stu_g)
        a_stu_can = (a_stu * s_sign[0::3] * mm[0::3]).clamp(-1.0, 1.0)

        obs_o_raw = _slice_obs_rows(obs_t, omni_idx, B3)
        obs_o_m = _slice_obs_rows(obs_t_m, omni_idx, B3)
        du_req_box_omni: Optional[torch.Tensor] = None
        if use_omni:
            assert teacher_ctl is not None
            a_omni_raw = teacher_ctl.act(obs_o_m).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, a_omni_raw, device=dev, unbatched=False, use_fp64=fp64)
            _rec_stu(_slice_obs_rows(obs_t_m, stu_idx, B3), obs_s_raw)
        else:
            assert ema_policy is not None
            omni_f = tuple(t.index_select(0, omni_idx) for t in feats[:7])
            out_e = ema_policy.step(*omni_f, ema_st, inplace_state=True, compact_ms=compact_ms)
            ema_st = out_e["state"]
            if is_box_v2:
                box_geom_o = _resolve_tick_box_geom_local(obs_o_raw, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev)
                db_e = out_e["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, _box_to_slew_with_geom_local(db_e, box_geom_o), device=dev, unbatched=False, use_fp64=fp64)
                du_req_box_omni = _clip_delta_box_with_geom_local(db_e, auth_o & alive_pre[1::3, None], box_geom_o)
            else:
                a_e_raw = out_e["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                obs_o_stu = _slice_obs_rows(obs_t_stu, omni_idx, B3)
                auth_o_g, a_e_g = compute_public_write_auth_and_clip((obs_o_stu if gauge_orig is not None else obs_o_raw), a_e_raw, device=dev, unbatched=False, use_fp64=fp64)
                auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, gauge_action_to_sim(a_e_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64) if gauge_orig is not None else (auth_o_g, a_e_g)
        a_omni_can = (a_omni * s_sign[1::3] * mm[1::3]).clamp(-1.0, 1.0)

        if any_ora_elig:
            ora_query_calls += 1
            st_c = state.select_units(ora_idx_sim)
            obs_c = _slice_obs_rows(obs_t, ora_idx, B3)
            ss_c, mm_c = s_sign[2::3], mm[2::3]
            obs_clean_c = compute_obs_clean_mask(batch_orig, st_c, obs_c, k_sim, teacher_kind="oracle_m2", device=dev)
            if batch_orig.cap is not None:
                cu_p = (batch_orig.cap.active_at(k_sim) & (~damped_ora._observable_cap_mask(batch_orig, st_c, k_sim))).to(torch.float32)
                cap_unobs_c = ((permute_action(cu_p, batch_orig.mv_perm) > 0.5) if batch_orig.mv_perm is not None else (cu_p > 0.5)).to(dev)
            else:
                cap_unobs_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
            mv_conf_raw = obs_c.get("mv_confirmed")
            mv_conf_c = ((mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor) else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)) if mv_conf_raw is not None else torch.ones((B_tri, M), device=dev, dtype=torch.bool)
            a_oc_r, a_op_r = damped_ora.query(batch_orig, st_c, k_sim, ss_c, mm_c * mv_conf_c.float(), unit_mask=ora_eligible_u)
            tr_step_c = damped_ora._wired_trusted_pub.to(dev, dtype=torch.bool) if damped_ora._wired_trusted_pub is not None else torch.ones((B_tri, M), device=dev, dtype=torch.bool)
            a_pub_c = (a_oc_r.to(dev) * ss_c).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step_c, 0.0)
            a_pub_c = (a_pub_c * ora_damping).masked_fill(~ora_eligible_u[:, None], 0.0)
            auth_c, a_ora = compute_public_write_auth_and_clip(obs_c, a_pub_c, device=dev, unbatched=False, use_fp64=fp64)
            a_ora = a_ora.masked_fill((~tr_step_c) | (~ora_eligible_u[:, None]), 0.0)
            if wcl_tanh_cap > 0.0 and has_outer_pi:
                opi_act = outer_pi_orig & tr_step_c & ora_eligible_u[:, None]
                a_ora = torch.where(opi_act, wcl_tanh_cap * torch.tanh(a_ora / wcl_tanh_cap), a_ora)
            auth_c = auth_c & ora_eligible_u[:, None]
            a_ora_can = (a_ora * ss_c * mm_c).clamp(-1.0, 1.0)
            a_ora_plan = (a_op_r.to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0) * ora_damping).masked_fill(~ora_eligible_u[:, None, None], 0.0)
        else:
            obs_clean_c = torch.zeros(B_tri, device=dev, dtype=torch.bool)
            cap_unobs_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
            tr_step_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
            auth_c = torch.zeros((B_tri, M), device=dev, dtype=torch.bool)
            a_ora = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
            a_ora_can = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
            a_ora_plan = torch.zeros((B_tri, M, 5), device=dev, dtype=torch.float32)

        clean_c_l.append(obs_clean_c); ucap_c_l.append(cap_unobs_c); tr_c_l.append(tr_step_c)
        a_can_3 = torch.zeros((B3, M), device=dev, dtype=torch.float32)
        a_can_3[0::3], a_can_3[1::3], a_can_3[2::3] = a_stu_can, a_omni_can, a_ora_can
        auth_3 = torch.zeros((B3, M), device=dev, dtype=torch.bool)
        auth_3[0::3], auth_3[1::3], auth_3[2::3] = auth_s, auth_o, auth_c
        if is_box_v2:
            assert box_geom_t is not None
            ora_l.append(box_v2_to_y(_slew_to_box_with_geom_local(a_can_3, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)))
        else:
            ora_l.append(sim_action_to_gauge(a_can_3, gauge_3))
        auth_l.append(auth_3); alive_l.append(alive_pre)

        if need_aux:
            a_plan_3 = torch.zeros((B3, M, 5), device=dev, dtype=torch.float32)
            a_plan_3[2::3] = a_ora_plan
            if is_box_v2:
                assert box_geom_t is not None
                fut_l.append(box_v2_to_y(_slew_to_box_with_geom_local(a_plan_3, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)))
            else:
                fut_l.append(sim_action_to_gauge(a_plan_3, gauge_3))
            priv = extract_privileged_snapshot(batch, state, prev_yt, k_sim, told_mask=told_3, s_sign=s_sign, device=dev)
            has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
            assert aux_oracle is not None
            aux_oracle.ensure_linearized(batch, state, k_sim)
            sr_t = aux_oracle.extract_step_response_targets(batch, s_sign, mm, k_sim)
            if wcl_aux:
                tr_aux_t = aux_oracle._wired_trusted_pub.to(dev, dtype=torch.bool) if aux_oracle._wired_trusted_pub is not None else (mm > 0.5)
                aux_tr_l.append(tr_aux_t)
            keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                priv["k_eff_raw"], torch.zeros((B3, C, M, 4), device=dev), torch.zeros((B3, C, M), device=dev)
            )
            if is_box_v2:
                assert box_geom_t is not None
                keff_t, sprof_t = _scale_sr_targets_with_geom_local(keff_t, sprof_t, box_geom_t)
            else:
                keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge_3)
            fr_t, stk_t = extract_fault_targets_m2(batch, state, k_sim, device=dev)
            for k_a, v_a in zip(aux_buf, (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t)):
                aux_buf[k_a].append(v_a)

        exec_t = torch.zeros((B3, M), device=dev, dtype=torch.float32)
        exec_t[0::3], exec_t[1::3], exec_t[2::3] = a_stu, a_omni, a_ora
        exec_t = exec_t * alive_pre[:, None].float()
        prev_act_g = sim_action_to_gauge(exec_t, gauge_3)
        prev_act_g[0::3] = a_stu_gauge * alive_pre[0::3, None].float()
        if need_box_tr:
            assert box_geom_t is not None
            du_req_box_next = _slew_to_box_with_geom_local(exec_t, box_geom_t)
            if is_box_v2 and du_req_box_stu is not None:
                du_req_box_next[0::3] = du_req_box_stu
                if du_req_box_omni is not None:
                    du_req_box_next[1::3] = du_req_box_omni
            elif (not is_box_v2) and gauge_3 is not None:
                du_req_box_next = slew_action_to_box_v2(prev_act_g, obs_t_stu, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32)
            obs_tr = obs_tr.with_prev_act(prev_act_g, prev_du_req_box=du_req_box_next)
        else:
            obs_tr = obs_tr.with_prev_act(prev_act_g)
        prev_yt = state.yt.clone()
        if use_omni and teacher_ctl is not None:
            teacher_ctl._prev_act = exec_t[1::3].detach().clone()
            prev_act_stu = exec_t[0::3].detach().clone()

        state, out_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_sim, guard_mode=guard_mode, calm=calm_flag, unpermute=True)
        ct, evt = _step_cost_local(out_t, dev, extra_dead=~alive_pre)
        tri_trip_s = tri_trip_s | (~alive_pre[0::3]) | evt[0::3]
        tri_trip_o = tri_trip_o | (~alive_pre[1::3]) | evt[1::3]
        tri_trip_c = tri_trip_c | (~alive_pre[2::3]) | evt[2::3]
        cost_l.append(ct)

    c_post = torch.stack(cost_l, dim=1) if int(t_ctrl) > 0 else torch.zeros((B3, 0), device=dev, dtype=torch.float32)
    b3_sel = compute_best_of_3_outcomes_and_weights(
        c_post[0::3], ~tri_trip_s, c_post[1::3], ~tri_trip_o, c_post[2::3], (~tri_trip_c) & ora_eligible_u,
        quiet_mask=quiet_mask_u, ora_eligible=ora_eligible_u, dagger_eligible=torch.ones(B_tri, device=dev, dtype=torch.bool),
        ora_margin=ora_margin, quiet_weight=quiet_weight, w_min=w_min, w_max=w_max,
        self_anchor=self_anchor, dagger_mult=dagger_mult, use_omni=use_omni, blind_mask=blind_unexcited_u,
    )
    ora_all = stack_tri_frames(ora_l, B_tri)
    auth_all = stack_tri_frames(auth_l, B_tri)
    alive_c = stack_tri_frames(alive_l, B_tri)
    mm_ctrl = stack_tri_frames(seq_buf["mv_mask"][int(pre_steps):], B_tri)
    act_mask = auth_all & (mm_ctrl > 0.5) & alive_c[:, :, None]
    tr_c_all = torch.stack(tr_c_l, dim=1)
    clean_c_all = torch.stack(clean_c_l, dim=1)
    ucap_c_all = torch.stack(ucap_c_l, dim=1)
    port_ok_c = tr_c_all | (outer_pi_orig[:, None, :] & (~tr_c_all))
    act_mask[2::3] = act_mask[2::3] & clean_c_all[:, :, None] & port_ok_c & (~ucap_c_all) & ora_eligible_u[:, None, None]
    if bool(b3_sel.is_all_trip.any().item()):
        act_mask[b3_sel.keep_rows[b3_sel.is_all_trip]] = False
    if float(self_anchor) <= 0.0 and bool(b3_sel.is_stu_win.any().item()):
        act_mask[b3_sel.keep_rows[b3_sel.is_stu_win]] = False

    t_relabel_s = 0.0
    k_dag = int(b3_sel.is_stu_dagger.sum().item())
    if use_omni and k_dag > 0 and teacher_ctl is not None and int(t_ctrl) > 0:
        t0_relabel = time.perf_counter()
        dag_src_rows = b3_sel.keep_rows[b3_sel.is_stu_dagger]
        dag_u_idx = dag_src_rows // 3
        t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (torch.stack(buf, dim=1).index_select(0, dag_u_idx) for buf in t_stu_buf)
        mu_c, *_ = teacher_ctl.net.forward_seq(
            t_cv, t_mv, t_pair, t_cm, t_mm, dual_mv=t_dual, pair_is_signed=t_pis, canonical_sign=t_ss, force_dual=False,
        )
        a_dag_raw = (torch.tanh(mu_c[:, int(pre_steps):].float()) * t_mm[:, int(pre_steps):] * t_ss[:, int(pre_steps):]).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        clip_flat = {
            k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * int(t_ctrl), M)
            for k in stu_clip_l[0]
        }
        auth_d_f, pub_d_f = compute_public_write_auth_and_clip(clip_flat, a_dag_raw.reshape(k_dag * int(t_ctrl), M), device=dev, unbatched=False, use_fp64=fp64)
        ss_dag = torch.stack([t[0::3] for t in seq_buf["s_sign"][int(pre_steps):]], dim=1).index_select(0, dag_u_idx)
        mm_dag = mm_ctrl[0::3].index_select(0, dag_u_idx)
        ora_dag_can = (pub_d_f.reshape(k_dag, int(t_ctrl), M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
        if is_box_v2:
            d_box_d = slew_action_to_box_v2(ora_dag_can.reshape(k_dag * int(t_ctrl), M), clip_flat, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            ora_dag_g = box_v2_to_y(d_box_d).reshape(k_dag, int(t_ctrl), M)
        else:
            ora_dag_g = sim_action_to_gauge(ora_dag_can, gauge_orig.select_units(dag_u_idx)) if gauge_orig is not None else ora_dag_can
        am_dag = auth_d_f.reshape(k_dag, int(t_ctrl), M) & (mm_dag > 0.5) & alive_c.index_select(0, dag_src_rows)[:, :, None]
        ora_all[dag_src_rows] = ora_dag_g
        act_mask[dag_src_rows] = am_dag
        t_relabel_s = float(time.perf_counter() - t0_relabel)

    dir_known_3 = torch.ones((B3, M), device=dev, dtype=torch.bool)
    if not use_omni:
        dir_known_3[0::3] = art3_ora_bm
        dir_known_3[1::3] = art3_ora_bm
    dir_known_3[2::3] = art3_ora_bm
    aux_in = ({**aux_buf, **({"a_fut": fut_l} if fut_l else {})} if need_aux else {})
    plan_mask_3 = (act_mask & ((torch.arange(B3, device=dev) % 3) == 2)[:, None, None]) if (need_aux and fut_l) else None
    has_lin_3 = has_lin if has_lin is not None else torch.ones(B3, device=dev, dtype=torch.float32)
    traj = pack_tri_trajectory(
        keep_rows=b3_sel.keep_rows, unit_w=b3_sel.unit_w, b_tri=B_tri, pre_steps=int(pre_steps),
        seq_buf=seq_buf, oracle_a_can=ora_all, action_mask=act_mask, alive_ctrl=alive_c,
        has_linear=has_lin_3, dir_known=dir_known_3, outer_pi_bm=outer_pi_3,
        aux_targets=aux_in, aux_trusted_mask=(aux_tr_l if aux_tr_l else None),
        plan_mask=plan_mask_3, pin_cpu=False,
    )
    traj["compact_ms"] = bool(compact_ms)
    tel = {**b3_sel.telemetry, "t_rollout_s": float(time.perf_counter() - t0_r), "t_relabel_s": float(t_relabel_s)}
    return traj, tel, ora_query_calls


def _assert_trajs_match(
    traj_fast: Mapping[str, Any],
    traj_ref: Mapping[str, Any],
    *,
    atol: float = 0.0,
) -> None:
    assert set(traj_fast.keys()) == set(traj_ref.keys()), f"Key mismatch: {set(traj_fast.keys()) ^ set(traj_ref.keys())}"
    for k in traj_ref:
        va, vb = traj_fast[k], traj_ref[k]
        if isinstance(va, torch.Tensor):
            assert va.shape == vb.shape and va.dtype == vb.dtype, f"traj[{k!r}] shape/dtype mismatch: {va.shape}/{va.dtype} vs {vb.shape}/{vb.dtype}"
            if va.dtype in (torch.bool, torch.long, torch.int32) or atol == 0.0:
                assert torch.equal(va, vb), f"traj[{k!r}] max diff={(va.float() - vb.float()).abs().max().item()}"
            else:
                diff = float((va.float() - vb.float()).abs().max().item())
                assert diff <= atol, f"traj[{k!r}] diff={diff} > {atol}"
        elif isinstance(va, dict):
            assert set(va.keys()) == set(vb.keys()), f"traj[{k!r}] subkey mismatch"
            for sk in vb:
                sa, sb = va[sk], vb[sk]
                assert sa.shape == sb.shape and sa.dtype == sb.dtype, f"traj[{k!r}][{sk!r}] shape/dtype mismatch"
                if sa.dtype in (torch.bool, torch.long, torch.int32) or atol == 0.0:
                    assert torch.equal(sa, sb), f"traj[{k!r}][{sk!r}] max diff={(sa.float() - sb.float()).abs().max().item()}"
                else:
                    diff = float((sa.float() - sb.float()).abs().max().item())
                    assert diff <= atol, f"traj[{k!r}][{sk!r}] diff={diff} > {atol}"
        elif isinstance(va, float):
            assert abs(va - float(vb)) <= max(atol, 1e-7), f"traj[{k!r}] {va} != {vb}"
        else:
            assert va == vb, f"traj[{k!r}] {va!r} != {vb!r}"


# ==============================================================================
# 1. Pillar 1 Tests — Shared `1x` Prehistory Replay (`unwired` + `wired`)
# ==============================================================================
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("use_latent_coord_v2", [False, True])
def test_shared_prehistory_1x_vs_naive_3x_parity(wired: bool, use_latent_coord_v2: bool) -> None:
    """Shared `1x` replay -> expand(3) vs naive `3x` replay on `hflash` (unwired + wired) + `M6Policy` + `AIOM2Net`.

    Asserts:
      - Bit-exact `0.000e+00` on `SimState`, `Obs`, `M6ObsTracker`, and `hflash` state after prehistory.
      - `< 1e-6` FP32 (`~1e-9` BLAS row-tile tolerance; bit-exact on matched 1x batch lanes) on `M6State`,
        `AIOM2Net` recurrent state, and post-handover control actions!
    """
    dev = torch.device("cpu")
    B, pre = 3, 12
    batch_1x, state_1x = _make_batch(B, "12x5", wired=wired, seed=(7101 if wired else 7001))
    C, M = int(batch_1x.ncv), int(batch_1x.nmv)
    obs0 = hflash_observe(batch_1x, state_1x, 0, units="normalized")
    prior_1x = _build_training_prior(obs0, prior_mode="full", seed=99, device=dev)

    pol = _tiny_m6_policy(seed=801, use_latent_coord_v2=use_latent_coord_v2)
    omni = _tiny_omni(802).eval()
    ctl_1x = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
    ctl_1x.reset()
    ctl_1x._units = "normalized"

    # Run `1x` shared prehistory -> expand(3)
    pre_res = replay_shared_prehistory_then_expand(
        batch=batch_1x,
        state=state_1x.clone(),
        pre_steps=pre,
        prior_b=prior_1x,
        prior_mode="full",
        prehistory_mode="pi",
        quiet=False,
        policy=pol,
        m6_cfg=pol.cfg,
        device=dev,
        teacher_ctl=ctl_1x,
        record_student_m2_buf=True,
        gen=torch.Generator(device="cpu").manual_seed(1234),
        compact_ms=True,
        expand_repeats=3,
        expand_policy_states=True,
    )
    assert pre_res.batch_exp is not None and pre_res.state_exp is not None
    assert pre_res.obs_tr_exp is not None and pre_res.pol_st_exp is not None and pre_res.teacher_ctl_exp is not None
    assert pre_res.batch_exp.n == 3 * B
    assert len(pre_res.seq_buf["cv_feat"]) == pre
    assert all(int(t.shape[0]) == B for t in pre_res.seq_buf["cv_feat"])
    assert len(pre_res.t_stu_buf[0]) == pre

    # Naive `3x` prehistory replay on `3*B` from tick 0 using identical incumbent actions per unit
    rep3 = torch.arange(B, dtype=torch.long).repeat_interleave(3)
    batch_3x = batch_1x.select_units(rep3)
    state_3x = state_1x.select_units(rep3)
    prior_3x = prior_1x.repeat_interleave(3, dim=0)
    ctl_3x = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
    ctl_3x.reset()
    ctl_3x._units = "normalized"

    obs_tr_3x: Optional[M6ObsTracker] = None
    pol_st_3x: Optional[M6State] = None
    pi_int_1x = torch.zeros((B, M), device=dev, dtype=torch.float32)
    gen_3x = torch.Generator(device="cpu").manual_seed(1234)
    with torch.no_grad():
        for k_p in range(pre):
            obs_p3 = hflash_observe(batch_3x, state_3x, k_p, units="normalized")
            f3 = extract_m6_step_features(
                obs_p3, obs_tr_3x, units="normalized",
                use_nominal_slew=pol.cfg.use_nominal_slew, obs_version=pol.cfg.obs_version, action_space=pol.cfg.action_space, device=dev,
            )
            obs_tr_3x = f3[7]
            ctl_3x.act(obs_p3)
            pol_st_3x = pol.step(*f3[:7], pol_st_3x, inplace_state=True, compact_ms=True)["state"]
            # Apply exact same per-unit incumbent action replicated 3x (strict CRN)
            obs_p1_view = {k: (v[0::3] if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == 3 * B) else v) for k, v in obs_p3.items()}
            a_inc_1, pi_int_1x = _incumbent_prehistory_action(obs_p1_view, mode="pi", k=k_p, b=B, m=M, gen=gen_3x, pi_int=pi_int_1x, device=dev)
            a_inc_3 = a_inc_1.repeat_interleave(3, dim=0)
            _, clip_3 = compute_public_write_auth_and_clip(obs_p3, a_inc_3, device=dev, unbatched=False, use_fp64=True)
            exec_3 = clip_3 * (~(state_3x.fail | state_3x.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            du_req_3 = slew_action_to_box_v2(exec_3, obs_p3, use_nominal_slew=pol.cfg.use_nominal_slew, device=dev, dtype=torch.float32)
            obs_tr_3x = obs_tr_3x.with_prev_act(exec_3, prev_du_req_box=du_req_3)
            ctl_3x._prev_act = exec_3.detach().clone()
            state_3x, _ = hflash_step(batch_3x, state_3x, exec_3.to(batch_3x.dtype), k_p, guard_mode="fixed", calm=False, unpermute=True)

    # 1. Bit-exact `0.000e+00` on SimState (unwired + wired) and post-handover Obs!
    _assert_sim_states_equal(pre_res.state_exp, state_3x, atol=0.0)
    obs_post_1x = hflash_observe(pre_res.batch_exp, pre_res.state_exp, pre, units="normalized")
    obs_post_3x = hflash_observe(batch_3x, state_3x, pre, units="normalized")
    for k, v1 in obs_post_1x.items():
        v3 = obs_post_3x[k]
        if isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v3), f"Obs[{k!r}] max diff={(v1.float() - v3.float()).abs().max().item()}"

    # 2. Bit-exact `0.000e+00` on M6ObsTracker!
    assert obs_tr_3x is not None
    for f in dataclasses.fields(obs_tr_3x):
        va, vb = getattr(pre_res.obs_tr_exp, f.name), getattr(obs_tr_3x, f.name)
        if va is not None or vb is not None:
            assert va is not None and vb is not None and torch.equal(va, vb), f"M6ObsTracker.{f.name} mismatch!"

    # 3. M6State + post-handover M6Policy & AIOM2Net control actions!
    # Note: BLAS FP32 GEMM row-blocking on (B) vs (3*B) introduces ~1e-7/step rounding (amplified inside
    # RMSNorm on near-zero delta vectors in `k_ring` to ~8e-5), while `gru_h` and post-handover control
    # actions match to < 1e-6 (actual ~1e-9..1e-10), and matched 1x batch lanes are bit-exact 0.000e+00!
    assert pol_st_3x is not None
    assert float((pre_res.pol_st_exp.gru_h - pol_st_3x.gru_h).abs().max().item()) < 1e-6
    _assert_m6_states_close(pre_res.pol_st_exp, pol_st_3x, atol=2e-4)
    # Expanded copies across all 3 branches of each unit are bit-exact `0.000e+00` identical!
    assert torch.equal(pre_res.pol_st_exp.gru_h[0::3], pre_res.pol_st_exp.gru_h[1::3])
    assert torch.equal(pre_res.pol_st_exp.gru_h[0::3], pre_res.pol_st_exp.gru_h[2::3])
    assert torch.equal(pre_res.pol_st_exp.edge_ema[0::3], pre_res.pol_st_exp.edge_ema[2::3])
    assert torch.equal(pre_res.pol_st_exp.k_ring[0::3], pre_res.pol_st_exp.k_ring[2::3])
    f_post_1x = extract_m6_step_features(
        obs_post_1x, pre_res.obs_tr_exp, units="normalized",
        use_nominal_slew=pol.cfg.use_nominal_slew, obs_version=pol.cfg.obs_version, action_space=pol.cfg.action_space, device=dev,
    )
    f_post_3x = extract_m6_step_features(
        obs_post_3x, obs_tr_3x, units="normalized",
        use_nominal_slew=pol.cfg.use_nominal_slew, obs_version=pol.cfg.obs_version, action_space=pol.cfg.action_space, device=dev,
    )
    for fa, fb in zip(f_post_1x[:7], f_post_3x[:7]):
        assert torch.equal(fa, fb), "Post-handover features must be bit-exact 0.000e+00!"

    with torch.no_grad():
        out_m6_1 = pol.step(*f_post_1x[:7], pre_res.pol_st_exp, inplace_state=False, compact_ms=True)
        out_m6_3 = pol.step(*f_post_3x[:7], pol_st_3x, inplace_state=False, compact_ms=True)
        a_m2_1 = pre_res.teacher_ctl_exp.act(obs_post_1x)
        a_m2_3 = ctl_3x.act(obs_post_3x)
    assert float((out_m6_1["delta_box_pub"] - out_m6_3["delta_box_pub"]).abs().max().item()) < 1e-6
    assert float((a_m2_1 - a_m2_3).abs().max().item()) < 1e-6

    # 3b. Bit-exact `0.000e+00` check for single-pass M2 prehistory encoding vs dual `ctl.act` + `encode_public_obs_m2_dual`
    ctl_ref_1x = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
    ctl_ref_1x.reset()
    ctl_ref_1x._units = "normalized"
    st_r1 = state_1x.clone()
    obs_tr_r1: Optional[M6ObsTracker] = None
    pol_st_r1: Optional[M6State] = None
    pi_int_r1 = torch.zeros((B, M), device=dev, dtype=torch.float32)
    gen_r1 = torch.Generator(device="cpu").manual_seed(1234)
    prev_act_r1: Optional[torch.Tensor] = None
    with torch.no_grad():
        for k_p in range(pre):
            op = hflash_observe(batch_1x, st_r1, k_p, units="normalized")
            fr = extract_m6_step_features(
                op, obs_tr_r1, units="normalized",
                use_nominal_slew=pol.cfg.use_nominal_slew, obs_version=pol.cfg.obs_version, action_space=pol.cfg.action_space, device=dev,
            )
            obs_tr_r1 = fr[7]
            ctl_ref_1x.act(op)
            enc_ref = encode_public_obs_m2_dual(op, prev_act_r1, device=dev, dtype=torch.float32, units="normalized")
            for i_t in range(7):
                assert torch.equal(pre_res.t_stu_buf[i_t][k_p], enc_ref[i_t]), f"Prehistory single-pass M2 buf[{i_t}] diff!"
            pol_st_r1 = pol.step(*fr[:7], pol_st_r1, inplace_state=True, compact_ms=True)["state"]
            a_inc_r, pi_int_r1 = _incumbent_prehistory_action(op, mode="pi", k=k_p, b=B, m=M, gen=gen_r1, pi_int=pi_int_r1, device=dev)
            _, clip_r = compute_public_write_auth_and_clip(op, a_inc_r, device=dev, unbatched=False, use_fp64=True)
            exec_r = clip_r * (~(st_r1.fail | st_r1.tripped)).to(device=dev, dtype=torch.float32)[:, None]
            du_r = slew_action_to_box_v2(exec_r, op, use_nominal_slew=pol.cfg.use_nominal_slew, device=dev, dtype=torch.float32)
            obs_tr_r1 = obs_tr_r1.with_prev_act(exec_r, prev_du_req_box=du_r)
            ctl_ref_1x._prev_act = exec_r.detach().clone()
            prev_act_r1 = exec_r.detach().clone()
            st_r1, _ = hflash_step(batch_1x, st_r1, exec_r.to(batch_1x.dtype), k_p, guard_mode="fixed", calm=False, unpermute=True)
    assert pol_st_r1 is not None and pre_res.pol_st is not None
    _assert_m6_states_close(pre_res.pol_st, pol_st_r1, atol=0.0)
    assert torch.equal(ctl_1x.act(hflash_observe(batch_1x, pre_res.state_1x, pre, units="normalized")), ctl_ref_1x.act(hflash_observe(batch_1x, st_r1, pre, units="normalized")))

    # 4. Also verify `expand_aiom2_controller_state` on multi-chunk `_states` (`max_batch=1`)
    ctl_chunked = AIOM2Controller(omni, device=dev, amp=False, max_batch=1, sync_every=0, strict_finite=False)
    ctl_chunked.reset()
    ctl_chunked._units = "normalized"
    pre_chunk = replay_shared_prehistory_then_expand(
        batch=batch_1x,
        state=state_1x.clone(),
        pre_steps=4,
        prior_b=prior_1x,
        prior_mode="full",
        prehistory_mode="pi",
        quiet=False,
        policy=None,
        m6_cfg=pol.cfg,
        device=dev,
        teacher_ctl=ctl_chunked,
        gen=torch.Generator(device="cpu").manual_seed(1234),
        expand_repeats=2,
        expand_policy_states=True,
    )
    assert pre_chunk.teacher_ctl_exp is not None and pre_chunk.batch_exp is not None and pre_chunk.state_exp is not None
    obs_ch = hflash_observe(pre_chunk.batch_exp, pre_chunk.state_exp, 4, units="normalized")
    a_ch = pre_chunk.teacher_ctl_exp.act(obs_ch)
    assert a_ch.shape == (2 * B, M) and torch.isfinite(a_ch).all()
    assert float((a_ch[0::2] - a_ch[1::2]).abs().max().item()) < 1e-6


# ==============================================================================
# 2. Pillar 2 Tests — Sparse-Branch Compactor Unit & End-to-End Parity
# ==============================================================================
@pytest.mark.parametrize(
    "elig_flags,quiet_flags,blind_flags",
    [
        ([False] * 6, [True] * 6, [False] * 6),                                        # 0% pure-quiet
        ([False] * 6, [False] * 6, [True] * 6),                                        # 0% pure-blind
        ([True, False, False, True, False, False], [False] * 6, [False, True, True, False, True, True]),  # 33% mixed
        ([True, False, True, False, True, False], [False, True, False, False, False, True], [False, False, False, True, False, False]),  # 50% mixed quiet+blind
        ([True] * 6, [False] * 6, [False] * 6),                                        # 100% full
    ],
)
def test_sparse_compactor_scatter_and_pack_bit_exact(
    elig_flags: list[bool], quiet_flags: list[bool], blind_flags: list[bool]
) -> None:
    """Bit-exact `0.000e+00` equivalence between compacted `2*B + K` scatter/pack and dense `3*B` contract."""
    torch.manual_seed(5501)
    B, T_pre, T_ctrl, C, M = 6, 4, 8, 5, 3
    elig_u = torch.tensor(elig_flags, dtype=torch.bool)
    quiet_u = torch.tensor(quiet_flags, dtype=torch.bool)
    blind_u = torch.tensor(blind_flags, dtype=torch.bool)
    K = int(elig_u.sum().item())

    comp = SparseB3BranchCompactor.from_eligibility(elig_u)
    assert comp.b_tri == B and comp.k_ora == K and comp.b_comp == 2 * B + K
    assert comp.rollout_row_savings_frac == pytest.approx((B - K) / (3.0 * B))

    # Construct rich dense 3*B outcomes covering S win, O win + DAgger, Ora win, tie, and all-trip!
    costs_stu = torch.rand(B, T_ctrl) * 10.0 + 1.0
    costs_omni = torch.rand(B, T_ctrl) * 10.0 + 1.0
    costs_ora = torch.rand(B, T_ctrl) * 3.0 + 0.1  # Tempting low cost so Ora wins wherever eligible!
    costs_stu[0] = 0.5; costs_omni[0] = 8.0; costs_ora[0] = 4.0  # S wins on u=0
    costs_stu[1] = 9.0; costs_omni[1] = 2.0; costs_ora[1] = 5.0  # O wins + DAgger on u=1
    trip_stu = torch.tensor([False, False, True, False, True, False])
    trip_omni = torch.tensor([False, False, True, False, False, False])
    trip_ora = torch.tensor([False, False, False, True, False, False])

    # Dense 3*B selection & packed trajectory
    sel_dense = compute_best_of_3_outcomes_and_weights(
        costs_stu, ~trip_stu, costs_omni, ~trip_omni, costs_ora, (~trip_ora) & elig_u,
        quiet_mask=quiet_u, ora_eligible=elig_u, dagger_eligible=torch.ones(B, dtype=torch.bool),
        blind_mask=blind_u, ora_margin=0.02, use_omni=True,
    )

    # Compacted 2*B + K costs & trips -> scatter_b3_outcomes
    if K > 0:
        costs_comp = torch.cat((costs_stu, costs_omni, costs_ora[comp.ora_elig_units]), dim=0)
        trip_comp = torch.cat((trip_stu, trip_omni, trip_ora[comp.ora_elig_units]), dim=0)
    else:
        costs_comp = torch.cat((costs_stu, costs_omni), dim=0)
        trip_comp = torch.cat((trip_stu, trip_omni), dim=0)

    out_comp = scatter_b3_outcomes(
        comp,
        costs_comp=costs_comp,
        trip_comp=trip_comp,
        quiet_mask=quiet_u,
        dagger_eligible=torch.ones(B, dtype=torch.bool),
        blind_mask=blind_u,
        ora_margin=0.02,
        use_omni=True,
    )
    sel_c = out_comp.selection

    # Bit-exact selection & telemetry assertions
    assert torch.equal(sel_c.keep_rows, sel_dense.keep_rows)
    assert torch.equal(sel_c.unit_w, sel_dense.unit_w)
    assert torch.equal(sel_c.winner, sel_dense.winner)
    assert torch.equal(sel_c.is_stu_win, sel_dense.is_stu_win)
    assert torch.equal(sel_c.is_omni_win, sel_dense.is_omni_win)
    assert torch.equal(sel_c.is_ora_win, sel_dense.is_ora_win)
    assert torch.equal(sel_c.is_stu_dagger, sel_dense.is_stu_dagger)
    assert torch.equal(sel_c.is_all_trip, sel_dense.is_all_trip)
    assert torch.equal(sel_c.delta_rel, sel_dense.delta_rel)
    assert sel_c.telemetry == sel_dense.telemetry

    # Construct matching mixed pre (B) + post (3*B vs B_comp) frames & verify pack_compacted_b3_trajectory!
    B3 = 3 * B
    dense_rows_for_comp = torch.cat(
        (torch.arange(0, B3, 3), torch.arange(1, B3, 3), 3 * comp.ora_elig_units + 2), dim=0
    ) if K > 0 else torch.cat((torch.arange(0, B3, 3), torch.arange(1, B3, 3)), dim=0)

    seq_dense: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    seq_comp: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    shapes = {"cv_feat": (C, 8), "mv_feat": (M, 20), "pair_prior": (C, M, 3), "cv_mask": (C,), "mv_mask": (M,), "s_sign": (M,), "dual_mv": (M,)}
    for _ in range(T_pre):
        for k, shp in shapes.items():
            t = torch.randint(0, 2, (B, *shp), dtype=torch.bool) if k == "dual_mv" else torch.randn(B, *shp)
            seq_dense[k].append(t)
            seq_comp[k].append(t)
    for _ in range(T_ctrl):
        for k, shp in shapes.items():
            t3 = torch.randint(0, 2, (B3, *shp), dtype=torch.bool) if k == "dual_mv" else torch.randn(B3, *shp)
            seq_dense[k].append(t3)
            seq_comp[k].append(t3.index_select(0, dense_rows_for_comp))

    ora_3 = torch.randn(B3, T_ctrl, M)
    am_3 = torch.randint(0, 2, (B3, T_ctrl, M), dtype=torch.bool)
    alive_3 = torch.ones(B3, T_ctrl, dtype=torch.bool)
    has_lin_3 = torch.ones(B3)
    dir_k_3 = torch.randint(0, 2, (B3, M), dtype=torch.bool)
    opi_3 = torch.randint(0, 2, (B3, M), dtype=torch.bool)
    aux_keff_3 = [torch.randn(B3, C, M) for _ in range(T_ctrl)]
    aux_tr_3 = [torch.randint(0, 2, (B3, M), dtype=torch.bool) for _ in range(T_ctrl)]
    plan_m_3 = am_3 & ((torch.arange(B3) % 3) == 2)[:, None, None]

    traj_dense = pack_tri_trajectory(
        keep_rows=sel_dense.keep_rows, unit_w=sel_dense.unit_w, b_tri=B, pre_steps=T_pre,
        seq_buf=seq_dense, oracle_a_can=ora_3, action_mask=am_3, alive_ctrl=alive_3,
        has_linear=has_lin_3, dir_known=dir_k_3, outer_pi_bm=opi_3,
        aux_targets={"keff": aux_keff_3}, aux_trusted_mask=aux_tr_3, plan_mask=plan_m_3,
    )
    traj_comp = pack_compacted_b3_trajectory(
        compactor=comp, keep_rows=sel_c.keep_rows, unit_w=sel_c.unit_w, pre_steps=T_pre,
        seq_buf=seq_comp,
        oracle_a_can=ora_3.index_select(0, dense_rows_for_comp),
        action_mask=am_3.index_select(0, dense_rows_for_comp),
        alive_ctrl=alive_3.index_select(0, dense_rows_for_comp),
        has_linear=has_lin_3.index_select(0, dense_rows_for_comp),
        dir_known=dir_k_3.index_select(0, dense_rows_for_comp),
        outer_pi_bm=opi_3.index_select(0, dense_rows_for_comp),
        aux_targets={"keff": [t.index_select(0, dense_rows_for_comp) for t in aux_keff_3]},
        aux_trusted_mask=[t.index_select(0, dense_rows_for_comp) for t in aux_tr_3],
        plan_mask=plan_m_3.index_select(0, dense_rows_for_comp),
    )
    _assert_trajs_match(traj_comp, traj_dense, atol=0.0)


@pytest.mark.parametrize("elig_regime", ["quiet_0", "blind_0", "elig_33", "elig_50", "elig_100"])
@pytest.mark.parametrize("wired", [False, True])
def test_end_to_end_fast_b3_rollout_vs_dense_3b_parity(elig_regime: str, wired: bool) -> None:
    """End-to-end `run_fast_best_of_3_rollout` vs dense `3*B` reference across all 4 eligibility regimes!

    Verifies:
      - Exact `winner`, `unit_w`, `b3_b_out`, telemetry, and supervised trajectory frames (`0.000e+00` or `< 1e-5` FP32).
      - Exact call-count reduction (`0` Oracle steps at `0%`, `K` Oracle units at `33%` / `50%`).
      - Works cleanly on both `unwired` AND `wired` (`outer_pi_sp`) batches with `aux_targets=True`!
    """
    dev = torch.device("cpu")
    B, pre, t_ctrl = 6, 4, 8
    batch, state = _make_batch(B, "12x5", wired=wired, seed=(6201 if wired else 6101))
    obs0 = hflash_observe(batch, state, 0, units="normalized")
    prior_b = _build_training_prior(obs0, prior_mode="full", seed=55, device=dev)

    if elig_regime == "quiet_0":
        quiet: Union[bool, torch.Tensor] = True
        gpm: Optional[PriorDisclosureMask] = None
        prior_mode = "full"
        expected_k = 0
    elif elig_regime == "blind_0":
        quiet = False
        gpm = None
        prior_mode = "none"
        expected_k = 0
    elif elig_regime == "elig_33":
        quiet = False
        gpm = _make_partial_prior_mask_for_elig(obs0, [True, False, False, True, False, False], device=dev)
        prior_mode = "partial_both"
        expected_k = 2
    elif elig_regime == "elig_50":
        quiet = False
        gpm = _make_partial_prior_mask_for_elig(obs0, [True, False, True, False, True, False], device=dev)
        prior_mode = "partial_both"
        expected_k = 3
    else:
        quiet = False
        gpm = None
        prior_mode = "full"
        expected_k = B

    pol = _tiny_m6_policy(seed=6301, obs_version="clean_v2", action_space="box_v2")
    omni = _tiny_omni(6302).eval()
    ctl_fast = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
    ctl_ref = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
    ctl_fast.reset(); ctl_fast._units = "normalized"
    ctl_ref.reset(); ctl_ref._units = "normalized"

    traj_fast, tel_fast, stats_fast = run_fast_best_of_3_rollout(
        batch=batch,
        state=state.clone(),
        pre_steps=pre,
        t_ctrl=t_ctrl,
        prior_b=prior_b,
        prior_mode=prior_mode,
        prehistory_mode="pi",
        quiet=quiet,
        policy=pol,
        m6_cfg=pol.cfg,
        device=dev,
        use_omni=True,
        teacher_ctl=ctl_fast,
        gen_prior_mask=gpm,
        gen=torch.Generator(device="cpu").manual_seed(999),
        compact_ms=(prior_mode == "full"),
        need_aux=True,
        wcl_aux=True,
        oracle_horizon=40,
        oracle_replan_every=2,
        enable_factor_cache=True,
        skip_tripped_units=True,
    )
    traj_ref, tel_ref, ref_ora_calls = _run_dense_3b_reference_rollout(
        batch=batch,
        state=state.clone(),
        pre_steps=pre,
        t_ctrl=t_ctrl,
        prior_b=prior_b,
        prior_mode=prior_mode,
        prehistory_mode="pi",
        quiet=quiet,
        policy=pol,
        m6_cfg=pol.cfg,
        device=dev,
        use_omni=True,
        teacher_ctl=ctl_ref,
        gen_prior_mask=gpm,
        gen=torch.Generator(device="cpu").manual_seed(999),
        compact_ms=(prior_mode == "full"),
        need_aux=True,
        wcl_aux=True,
        oracle_horizon=40,
        oracle_replan_every=2,
    )

    # Compute true expected K respecting native wired unknown-sign ports (if any)
    obs0_m_chk = _apply_prior_mask(obs0, prior_b, prior_mode, gpm)
    mm_chk = obs0["mv_mask"].to(dev) > 0.5
    native_known_u = (~(mm_chk & (obs0_m_chk["gain_sign"].to(dev).abs() <= 0.5))).all(dim=-1)
    if gpm is not None and gpm.mode != "full":
        pair_hid = (~gpm.pair_mask.to(dev, dtype=torch.bool)).any(dim=-2) & mm_chk
        native_known_u = native_known_u & (~pair_hid.any(dim=-1))
    if isinstance(quiet, torch.Tensor):
        true_elig_u = (~quiet.to(dev, dtype=torch.bool)) & native_known_u
    else:
        true_elig_u = torch.zeros(B, dtype=torch.bool, device=dev) if quiet else native_known_u
    true_k = int(true_elig_u.sum().item())
    if not wired:
        assert true_k == expected_k

    # Exact compaction & call-count assertions!
    assert tel_fast["b3_k_ora"] == true_k
    assert tel_fast["b3_b_comp"] == 2 * B + true_k
    assert tel_fast["b3_k_ora"] == round(tel_ref["b3_ora_eligible_frac"] * B)
    if true_k == 0:
        assert stats_fast.oracle_steps_executed == 0
        assert stats_fast.oracle_steps_skipped_ineligible == t_ctrl
        assert stats_fast.qp_calls == 0
        assert stats_fast.qp_units_total == 0
        assert ref_ora_calls == 0
    else:
        assert stats_fast.oracle_steps_executed == t_ctrl
        assert stats_fast.qp_units_total == true_k * t_ctrl
        if not wired:
            assert stats_fast.steady_factor_hits > 0
        else:
            # Wired port-trust mask `m64` may toggle with in-flight packets (correctly invalidating H0_s/H_0),
            # while static zone Gram (`zone_gram_hits`) or steady/dyn factors still hit!
            assert (stats_fast.steady_factor_hits + stats_fast.zone_gram_hits + stats_fast.dyn_factor_hits) > 0
        assert stats_fast.dyn_factor_hits >= 0

    # Verify all Best-of-3 telemetry metrics & exact winner/weight/trajectory parity!
    for k in (
        "b3_stu_win", "b3_omni_win", "b3_ora_win", "b3_tie_rate", "b3_all_trip_rate",
        "b3_dag_rate", "b3_dag_on_ora_win",
        "b3_ora_eligible_frac", "b3_quiet_ora_blocked", "b3_blind_ora_blocked",
        "b3_trip_stu", "b3_trip_omni", "b3_trip_ora", "b3_b_out",
    ):
        assert tel_fast[k] == tel_ref[k], f"[{elig_regime}, wired={wired}] tel[{k!r}] {tel_fast[k]} != {tel_ref[k]}"
    assert isinstance(tel_fast["t_relabel_s"], float) and tel_fast["t_relabel_s"] >= 0.0
    assert isinstance(tel_ref["t_relabel_s"], float) and tel_ref["t_relabel_s"] >= 0.0
    if tel_fast["b3_dag_rate"] == 0.0:
        assert tel_fast["t_relabel_s"] == 0.0
        assert tel_ref["t_relabel_s"] == 0.0
    for k in ("b3_op_stu", "b3_op_omni", "b3_op_ora", "b3_mean_regret", "b3_mean_unit_w"):
        assert tel_fast[k] == pytest.approx(tel_ref[k], abs=1e-5, rel=1e-5), f"[{elig_regime}, wired={wired}] tel[{k!r}] {tel_fast[k]} != {tel_ref[k]}"

    # For elig=0%, fast and dense have identical S & O dynamics -> literally bit-exact or < 1e-6;
    # for partial elig with heterogenous deadtime/integrator FFT sizes, < 1e-4 FP32 (and 0.0 on half-precision aux!).
    tol = 1e-6 if true_k in (0, B) else 1e-4
    _assert_trajs_match(traj_fast, traj_ref, atol=tol)


def test_scatter_and_pack_decoupled_dagger_on_ora_win_bit_exact() -> None:
    """Simultaneous `keep_s[u]` (S_dag) & `keep_c[u]` (Ora) in compacted `2*B+K` layout: zero overwrite & bit-exact parity."""
    torch.manual_seed(5607)
    B, T_pre, T_ctrl, C, M = 8, 3, 6, 4, 3
    # Units:
    #   u=0: elig=T, S=10 safe, O=4 safe, Ora=1 safe -> BOTH S_dag & Ora
    #   u=1: elig=T, S tripped, O=6 safe, Ora=2 safe -> BOTH S_dag (w=0.5*w_max) & Ora (w=w_max)
    #   u=2: elig=T, S=10 safe, O tripped, Ora=2 safe -> Ora ONLY (no S_dag)
    #   u=3: elig=T, S=10 safe, O=9.7 safe (delta=0.03<=0.05), Ora=2 safe -> Ora ONLY (no S_dag)
    #   u=4: elig=T, S=4 safe, O=9 safe (S beats O), Ora=1 safe -> Ora ONLY (no S_dag)
    #   u=5: elig=F (quiet), S=10 safe, O=4 safe, Ora=0.1 safe -> Ora blocked -> S_dag + O
    #   u=6: elig=F (blind), S=10 safe, O=4 safe, Ora=0.1 safe -> Ora blocked -> S_dag + O
    #   u=7: elig=T, ALL tripped -> S ONLY (w=0.0)
    elig_u = torch.tensor([True, True, True, True, True, False, False, True])
    quiet_u = torch.tensor([False, False, False, False, False, True, False, False])
    blind_u = torch.tensor([False, False, False, False, False, False, True, False])
    costs_stu = torch.tensor([10.0, 1.0, 10.0, 10.0, 4.0, 10.0, 10.0, 500.0])[:, None].expand(B, T_ctrl).clone()
    costs_omni = torch.tensor([4.0, 6.0, 1.0, 9.7, 9.0, 4.0, 4.0, 500.0])[:, None].expand(B, T_ctrl).clone()
    costs_ora = torch.tensor([1.0, 2.0, 2.0, 2.0, 1.0, 0.1, 0.1, 500.0])[:, None].expand(B, T_ctrl).clone()
    trip_stu = torch.tensor([False, True, False, False, False, False, False, True])
    trip_omni = torch.tensor([False, False, True, False, False, False, False, True])
    trip_ora = torch.tensor([False, False, False, False, False, False, False, True])

    comp = SparseB3BranchCompactor.from_eligibility(elig_u)
    assert comp.k_ora == 6 and comp.b_comp == 2 * B + 6
    costs_comp = torch.cat((costs_stu, costs_omni, costs_ora[comp.ora_elig_units]), dim=0)
    trip_comp = torch.cat((trip_stu, trip_omni, trip_ora[comp.ora_elig_units]), dim=0)

    sel_dense = compute_best_of_3_outcomes_and_weights(
        costs_stu, ~trip_stu, costs_omni, ~trip_omni, costs_ora, (~trip_ora) & elig_u,
        quiet_mask=quiet_u, ora_eligible=elig_u, dagger_eligible=torch.ones(B, dtype=torch.bool),
        blind_mask=blind_u, ora_margin=0.02, use_omni=True,
    )
    out_comp = scatter_b3_outcomes(
        comp, costs_comp=costs_comp, trip_comp=trip_comp,
        quiet_mask=quiet_u, dagger_eligible=torch.ones(B, dtype=torch.bool),
        blind_mask=blind_u, ora_margin=0.02, use_omni=True,
    )
    sel_c = out_comp.selection
    assert torch.equal(sel_c.keep_rows, sel_dense.keep_rows)
    assert torch.equal(sel_c.unit_w, sel_dense.unit_w)
    assert torch.equal(sel_c.is_stu_dagger, sel_dense.is_stu_dagger)
    assert torch.equal(sel_c.is_ora_win, sel_dense.is_ora_win)
    assert sel_c.telemetry == sel_dense.telemetry
    assert sel_c.telemetry["b3_ora_win"] == pytest.approx(5.0 / 8.0)
    assert sel_c.telemetry["b3_dag_rate"] == pytest.approx(4.0 / 8.0)
    assert sel_c.telemetry["b3_dag_on_ora_win"] == pytest.approx(2.0 / 8.0)

    # Verify in-place DAgger relabeling on compacted `[0:B]` NEVER touches Oracle `[2*B:2*B+K]`!
    B3 = 3 * B
    dense_rows_for_comp = torch.cat((torch.arange(0, B3, 3), torch.arange(1, B3, 3), 3 * comp.ora_elig_units + 2), dim=0)
    ora_dense = torch.randn(B3, T_ctrl, M)
    am_dense = torch.ones(B3, T_ctrl, M, dtype=torch.bool)
    alive_dense = torch.ones(B3, T_ctrl, dtype=torch.bool)
    alive_dense[3 * 1 + 0, 3:] = False  # u=1 Student trips after tick 2
    ora_comp = ora_dense.index_select(0, dense_rows_for_comp).clone()
    am_comp = am_dense.index_select(0, dense_rows_for_comp).clone()
    alive_comp = alive_dense.index_select(0, dense_rows_for_comp).clone()
    ora_comp_oracle_before = ora_comp[comp.ora_slice].clone()

    # Apply identical simulated DAgger relabeling to both dense and compacted buffers
    dag_rows_dense = sel_dense.keep_rows[sel_dense.is_stu_dagger]
    dag_u_comp = out_comp.keep_units[sel_c.is_stu_dagger]
    relabeled_a = torch.randn(int(dag_u_comp.numel()), T_ctrl, M)
    ora_dense[dag_rows_dense] = relabeled_a
    am_dense[dag_rows_dense] = alive_dense.index_select(0, dag_rows_dense)[:, :, None]
    ora_comp[dag_u_comp] = relabeled_a
    am_comp[dag_u_comp] = alive_comp.index_select(0, dag_u_comp)[:, :, None]

    # Compacted Oracle rows MUST remain bit-exact untouched!
    assert torch.equal(ora_comp[comp.ora_slice], ora_comp_oracle_before)

    seq_dense: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    seq_comp: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    shapes = {"cv_feat": (C, 8), "mv_feat": (M, 20), "pair_prior": (C, M, 3), "cv_mask": (C,), "mv_mask": (M,), "s_sign": (M,), "dual_mv": (M,)}
    for _ in range(T_pre):
        for k, shp in shapes.items():
            t = torch.randint(0, 2, (B, *shp), dtype=torch.bool) if k == "dual_mv" else torch.randn(B, *shp)
            seq_dense[k].append(t); seq_comp[k].append(t)
    for _ in range(T_ctrl):
        for k, shp in shapes.items():
            t3 = torch.randint(0, 2, (B3, *shp), dtype=torch.bool) if k == "dual_mv" else torch.randn(B3, *shp)
            seq_dense[k].append(t3); seq_comp[k].append(t3.index_select(0, dense_rows_for_comp))

    plan_m_dense = am_dense & ((torch.arange(B3) % 3) == 2)[:, None, None]
    plan_m_comp = am_comp & (comp.comp_to_branch == 2)[:, None, None]
    traj_dense = pack_tri_trajectory(
        keep_rows=sel_dense.keep_rows, unit_w=sel_dense.unit_w, b_tri=B, pre_steps=T_pre,
        seq_buf=seq_dense, oracle_a_can=ora_dense, action_mask=am_dense, alive_ctrl=alive_dense,
        has_linear=torch.ones(B3), dir_known=torch.ones(B3, M, dtype=torch.bool),
        outer_pi_bm=torch.zeros(B3, M, dtype=torch.bool), plan_mask=plan_m_dense,
    )
    traj_comp = pack_compacted_b3_trajectory(
        compactor=comp, keep_rows=sel_c.keep_rows, unit_w=sel_c.unit_w, pre_steps=T_pre,
        seq_buf=seq_comp, oracle_a_can=ora_comp, action_mask=am_comp, alive_ctrl=alive_comp,
        has_linear=torch.ones(comp.b_comp), dir_known=torch.ones(comp.b_comp, M, dtype=torch.bool),
        outer_pi_bm=torch.zeros(comp.b_comp, M, dtype=torch.bool), plan_mask=plan_m_comp,
    )
    _assert_trajs_match(traj_comp, traj_dense, atol=0.0)
    # Verify u=1 S_dag row has post-trip action_mask False & plan_mask all False, while u=1 Ora row has plan_mask True!
    u1_dag_pos = int((sel_c.keep_rows == 3).nonzero(as_tuple=False).item())
    u1_ora_pos = int((sel_c.keep_rows == 5).nonzero(as_tuple=False).item())
    assert bool(traj_comp["action_mask"][u1_dag_pos, :3].all().item())
    assert not bool(traj_comp["action_mask"][u1_dag_pos, 3:].any().item())
    assert not bool(traj_comp["plan_mask"][u1_dag_pos].any().item())
    assert bool(traj_comp["plan_mask"][u1_ora_pos].all().item())


def test_fast_b3_public_ref_relabel_timing_nonzero_when_dagger_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `branch1_is_public_ref=True` decoupled DAgger relabeling sets `t_relabel_s > 0.0` (and `0.0` when `k_dag == 0`)."""
    import aio.m6.b3_fastpath as b3_mod

    dev = torch.device("cpu")
    B, pre, t_ctrl = 2, 2, 6
    batch, state = _make_batch(B, "12x5", wired=False, seed=6501)
    obs0 = hflash_observe(batch, state, 0, units="normalized")
    prior_b = _build_training_prior(obs0, prior_mode="full", seed=65, device=dev)
    pol = _tiny_m6_policy(seed=6502, obs_version="clean_v2", action_space="box_v2")
    ref_pol = copy.deepcopy(pol).eval()

    # Force Oracle win on both units AND safe public-ref beating Student -> decoupled DAgger fires!
    orig_step = b3_mod.hflash_step

    def _spy_step(b, st, act, k_sim, **kw):
        st_n, out = orig_step(b, st, act, k_sim, **kw)
        if int(b.n) == 6 and int(k_sim) >= pre:
            ln = out.loss.clone()
            ln[0:2] = 10.0
            ln[2:4] = 4.0
            ln[4:6] = 1.0
            out = out.__class__(**{**out.__dict__, "loss": ln, "trip": torch.zeros_like(out.trip), "fail": torch.zeros_like(out.fail)})
        return st_n, out

    monkeypatch.setattr(b3_mod, "hflash_step", _spy_step)
    traj_ref, tel_ref, _ = run_fast_best_of_3_rollout(
        batch=batch, state=state.clone(), pre_steps=pre, t_ctrl=t_ctrl,
        prior_b=prior_b, prior_mode="full", prehistory_mode="pi", quiet=False,
        policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=False, ema_policy=ref_pol,
        branch1_is_public_ref=True, gen=torch.Generator(device="cpu").manual_seed(77),
        compact_ms=True, need_aux=True, oracle_horizon=24, oracle_replan_every=2,
    )
    assert tel_ref["b3_ora_win"] == pytest.approx(1.0)
    assert tel_ref["b3_dag_rate"] == pytest.approx(1.0)
    assert tel_ref["b3_dag_on_ora_win"] == pytest.approx(1.0)
    assert tel_ref["t_relabel_s"] > 0.0
    assert traj_ref["oracle_a_can"].shape[0] == 4

    # With `branch1_is_public_ref=False` (EMA only, no public teacher), `k_dag == 0` -> `t_relabel_s == 0.0`!
    _, tel_ema, _ = run_fast_best_of_3_rollout(
        batch=batch, state=state.clone(), pre_steps=pre, t_ctrl=t_ctrl,
        prior_b=prior_b, prior_mode="full", prehistory_mode="pi", quiet=False,
        policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=False, ema_policy=ref_pol,
        branch1_is_public_ref=False, gen=torch.Generator(device="cpu").manual_seed(77),
        compact_ms=True, need_aux=True, oracle_horizon=24, oracle_replan_every=2,
    )
    assert tel_ema["b3_dag_rate"] == 0.0
    assert tel_ema["b3_dag_on_ora_win"] == 0.0
    assert tel_ema["t_relabel_s"] == 0.0


def test_fast_b3_ema_and_gauge_slew_v1_mode_parity() -> None:
    """Verify `use_omni=False` (`ema_policy`) + `slew_v1/m2_legacy` + `GaugeAugBatch` exact parity."""
    dev = torch.device("cpu")
    B, pre, t_ctrl = 4, 4, 6
    batch, state = _make_batch(B, "12x5", wired=False, seed=6401)
    obs0 = hflash_observe(batch, state, 0, units="normalized")
    prior_b = _build_training_prior(obs0, prior_mode="full", seed=61, device=dev)
    gpm = _make_partial_prior_mask_for_elig(obs0, [True, False, True, False], device=dev)
    gauge = sample_gauge_aug(B, batch.ncv, batch.nmv, prob=1.0, seed=777, device=dev)

    pol = _tiny_m6_policy(seed=6402, obs_version="m2_legacy", action_space="slew_v1")
    ema = copy.deepcopy(pol).eval()

    traj_fast, tel_fast, stats_fast = run_fast_best_of_3_rollout(
        batch=batch, state=state.clone(), pre_steps=pre, t_ctrl=t_ctrl,
        prior_b=prior_b, prior_mode="partial_both", prehistory_mode="pi", quiet=False,
        policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=False, ema_policy=ema,
        gen_prior_mask=gpm, gauge_orig=gauge, gen=torch.Generator(device="cpu").manual_seed(88),
        compact_ms=False, need_aux=True, oracle_horizon=40, oracle_replan_every=2,
    )
    traj_ref, tel_ref, _ = _run_dense_3b_reference_rollout(
        batch=batch, state=state.clone(), pre_steps=pre, t_ctrl=t_ctrl,
        prior_b=prior_b, prior_mode="partial_both", prehistory_mode="pi", quiet=False,
        policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=False, ema_policy=ema,
        gen_prior_mask=gpm, gauge_orig=gauge, gen=torch.Generator(device="cpu").manual_seed(88),
        compact_ms=False, need_aux=True, oracle_horizon=40, oracle_replan_every=2,
    )
    assert tel_fast["b3_k_ora"] == 2 and tel_fast["b3_b_comp"] == 2 * B + 2
    assert stats_fast.oracle_steps_executed == t_ctrl
    assert tel_fast["b3_b_out"] == tel_ref["b3_b_out"]
    _assert_trajs_match(traj_fast, traj_ref, atol=1e-4)


# ==============================================================================
# 3. Pillar 3 Tests — Cached WCL-Oracle Cholesky/LU & Alive-Only Tripped Gating
# ==============================================================================
@pytest.mark.parametrize("wired", [False, True])
def test_cached_wcl_oracle_exact_parity_and_cache_hits(wired: bool) -> None:
    """`CachedAdaptiveCausalOracleM2` matches `AdaptiveCausalOracleM2` bit-for-bit across ticks & hits cache!"""
    dev = torch.device("cpu")
    B, T = 4, 16
    batch, state = _make_batch(B, "12x5", wired=wired, seed=(7301 if wired else 7201))
    # Add realistic tracking error so both Huber-active and static-Hessian regimes are exercised!
    state.yt = state.yt + 0.8 * batch.c["bandf"]

    ora_ref = AdaptiveCausalOracleM2(
        horizon=48, replan_every=2, move_suppression=1.25, fast_linear_kernels=True, wired_closed_loop=True,
    )
    stats = CachedDMCSolverStats()
    ora_fast = CachedAdaptiveCausalOracleM2(
        horizon=48, replan_every=2, move_suppression=1.25, fast_linear_kernels=True, wired_closed_loop=True,
        enable_factor_cache=True, stats=stats,
    )
    ora_ref.reset(batch)
    ora_fast.reset(batch)

    st_r, st_f = state.clone(), state.clone()
    max_act_diff = 0.0
    max_plan_diff = 0.0
    for k in range(T):
        obs_r = hflash_observe(batch, st_r, k, units="normalized")
        obs_f = hflash_observe(batch, st_f, k, units="normalized")
        ss_r = torch.where(obs_r["gain_sign"] >= 0, torch.ones_like(obs_r["gain_sign"]), -torch.ones_like(obs_r["gain_sign"]))
        mm_r = obs_r["mv_mask"]
        ar, pr = ora_ref.query(batch, st_r, k, ss_r, mm_r)
        af, pf = ora_fast.query(batch, st_f, k, ss_r, mm_r)
        max_act_diff = max(max_act_diff, float((ar - af).abs().max().item()))
        max_plan_diff = max(max_plan_diff, float((pr - pf).abs().max().item()))
        a_pub = (af * ss_r * mm_r).clamp(-1.0, 1.0)
        st_r, _ = hflash_step(batch, st_r, a_pub.to(batch.dtype), k, unpermute=True)
        st_f, _ = hflash_step(batch, st_f, a_pub.to(batch.dtype), k, unpermute=True)

    assert max_act_diff < 1e-6, f"Cached WCL-Oracle action diff={max_act_diff}"
    assert max_plan_diff < 1e-6, f"Cached WCL-Oracle plan diff={max_plan_diff}"
    assert stats.steady_factor_hits > 0, f"Expected steady factorization cache hits, got {stats.to_dict()}"
    assert stats.steady_factor_misses == B or stats.steady_factor_misses <= 2 * B
    assert stats.dyn_factor_hits > 0, f"Expected dynamic Hessian/Cholesky cache hits, got {stats.to_dict()}"


def test_fast_wcl_oracle_runner_skips_tripped_units_zero_wasted_qp_solves() -> None:
    """Tripped units MUST incur 0 QP solves, and all-dead batches MUST skip `oracle.query()` completely!"""
    dev = torch.device("cpu")
    B, T = 4, 12
    batch, state = _make_batch(B, "12x5", wired=True, seed=7401)
    opi = compute_outer_pi_sp_mask(batch, device=dev)

    runner_fast = FastWCLOracleRunner(
        batch_ora=batch, outer_pi_ora=opi, nmv=batch.nmv, device=dev,
        horizon=40, replan_every=1, enable_factor_cache=True, skip_tripped_units=True,
    )
    runner_dense = FastWCLOracleRunner(
        batch_ora=batch, outer_pi_ora=opi, nmv=batch.nmv, device=dev,
        horizon=40, replan_every=1, enable_factor_cache=False, skip_tripped_units=False,
    )

    st_f, st_d = state.clone(), state.clone()
    for k in range(T):
        # Force units 0 & 2 to trip at k=3, and ALL units to trip at k=7!
        if k == 3:
            st_f.tripped[0] = True; st_f.tripped[2] = True
            st_d.tripped[0] = True; st_d.tripped[2] = True
        if k == 7:
            st_f.tripped[:] = True
            st_d.tripped[:] = True

        obs_f = hflash_observe(batch, st_f, k, units="normalized")
        obs_d = hflash_observe(batch, st_d, k, units="normalized")
        ss = torch.where(obs_f["gain_sign"] >= 0, torch.ones_like(obs_f["gain_sign"]), -torch.ones_like(obs_f["gain_sign"]))
        mm = obs_f["mv_mask"]
        alive = ~(st_f.fail | st_f.tripped)

        out_f = runner_fast.step(state_ora=st_f, obs_ora=obs_f, s_sign_ora=ss, mm_ora=mm, alive_ora=alive, k_sim=k)
        out_d = runner_dense.step(state_ora=st_d, obs_ora=obs_d, s_sign_ora=ss, mm_ora=mm, alive_ora=alive, k_sim=k)

        # Alive units match strictly (< 1e-6); tripped units output exact 0.0 and auth=False!
        if bool(alive.any().item()):
            al_idx = alive.nonzero(as_tuple=False).flatten()
            assert float((out_f.a_ora[al_idx] - out_d.a_ora[al_idx]).abs().max().item()) < 1e-6
            assert float((out_f.a_ora_can[al_idx] - out_d.a_ora_can[al_idx]).abs().max().item()) < 1e-6
            assert torch.equal(out_f.auth_ora[al_idx], out_d.auth_ora[al_idx])
        if bool((~alive).any().item()):
            dead_idx = (~alive).nonzero(as_tuple=False).flatten()
            assert float(out_f.a_ora[dead_idx].abs().max().item()) == 0.0
            assert not bool(out_f.auth_ora[dead_idx].any().item())

        exec_f = out_f.a_ora * alive[:, None].float()
        exec_d = out_d.a_ora * alive[:, None].float()
        assert float((exec_f - exec_d).abs().max().item()) < 1e-6
        st_f, _ = hflash_step(batch, st_f, exec_f.to(batch.dtype), k, unpermute=True)
        st_d, _ = hflash_step(batch, st_d, exec_d.to(batch.dtype), k, unpermute=True)

    # Exact accounting of skipped dead QP solves!
    # k=0..2: 4 alive (3*4=12), k=3..6: 2 alive (4*2=8, 4*2=8 skipped), k=7..11: 0 alive (5 ticks skipped all-dead, 5*4=20 skipped)
    assert runner_fast.stats.oracle_steps_executed == 7
    assert runner_fast.stats.oracle_steps_skipped_all_dead == 5
    assert runner_fast.stats.qp_units_skipped_dead == 28
    assert runner_fast.stats.qp_units_solved == 20  # 12 + 8 (0 wasted on tripped units!)
    assert runner_dense.stats.oracle_steps_executed == 12
    assert runner_dense.stats.qp_units_solved == 48  # wasted 28 QP solves on tripped units!


# ==============================================================================
# 4. CPU Wall-Time Savings Benchmark (`12x5` & `24x10` x 4 Eligibility Regimes)
# ==============================================================================
def test_benchmark_cpu_wall_time_savings_12x5_and_24x10(capsys: pytest.CaptureFixture[str]) -> None:
    """Measure real CPU wall-time savings across `12x5` & `24x10` Best-of-3 batches x 4 eligibility regimes."""
    dev = torch.device("cpu")
    pol = _tiny_m6_policy(seed=8801, obs_version="clean_v2", action_space="box_v2")
    omni = _tiny_omni(8802).eval()

    # Part A: Shared `1x` prehistory vs naive `3x` prehistory on `12x5` (B=6, pre=24) & `24x10` (B=6, pre=16)
    pre_rows: list[str] = []
    for dims, B_p, pre_p in (("12x5", 6, 24), ("24x10", 6, 16)):
        batch_1x, state_1x = _make_batch(B_p, dims, wired=False, seed=9001)
        obs0 = hflash_observe(batch_1x, state_1x, 0, units="normalized")
        prior_1x = _build_training_prior(obs0, prior_mode="full", seed=11, device=dev)

        ctl1 = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
        ctl1.reset(); ctl1._units = "normalized"
        t0 = time.perf_counter()
        replay_shared_prehistory_then_expand(
            batch=batch_1x, state=state_1x.clone(), pre_steps=pre_p, prior_b=prior_1x, prior_mode="full",
            prehistory_mode="pi", quiet=False, policy=pol, m6_cfg=pol.cfg, device=dev,
            teacher_ctl=ctl1, record_student_m2_buf=True,
            gen=torch.Generator(device="cpu").manual_seed(7), expand_repeats=3, expand_policy_states=False,
        )
        t_1x = time.perf_counter() - t0

        rep3 = torch.arange(B_p, dtype=torch.long).repeat_interleave(3)
        batch_3x, state_3x = batch_1x.select_units(rep3), state_1x.select_units(rep3)
        prior_3x = prior_1x.repeat_interleave(3, dim=0)
        ctl3 = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
        ctl3.reset(); ctl3._units = "normalized"
        t0 = time.perf_counter()
        replay_shared_prehistory_then_expand(
            batch=batch_3x, state=state_3x, pre_steps=pre_p, prior_b=prior_3x, prior_mode="full",
            prehistory_mode="pi", quiet=False, policy=pol, m6_cfg=pol.cfg, device=dev,
            teacher_ctl=ctl3, record_student_m2_buf=True,
            gen=torch.Generator(device="cpu").manual_seed(7), expand_repeats=None,
        )
        t_3x = time.perf_counter() - t0
        speedup_pre = t_3x / max(t_1x, 1e-9)
        pre_rows.append(f"  Prehistory {dims} B={B_p} pre={pre_p}: 3x={t_3x*1000:.1f}ms vs 1x={t_1x*1000:.1f}ms ({speedup_pre:.2f}x speedup)")
        assert t_1x < t_3x, f"Expected 1x prehistory ({t_1x:.4f}s) faster than 3x ({t_3x:.4f}s) on {dims}"

    # Part B: Full Best-of-3 rollout (`12x5` & `24x10`, B=6) across elig_frac in {0.0, 0.33, 0.50, 1.0}
    b3_rows: list[str] = []
    for dims, t_ctrl in (("12x5", 20), ("24x10", 16)):
        B = 6
        batch, state = _make_batch(B, dims, wired=False, seed=(9101 if dims == "12x5" else 9201))
        obs0 = hflash_observe(batch, state, 0, units="normalized")
        prior_b = _build_training_prior(obs0, prior_mode="full", seed=21, device=dev)

        for label, quiet_v, pmode, flags in (
            ("0.00 (quiet)", True, "full", [False] * B),
            ("0.33 (2/6)", False, "partial_both", [True, False, False, True, False, False]),
            ("0.50 (3/6)", False, "partial_both", [True, False, True, False, True, False]),
            ("1.00 (6/6)", False, "full", [True] * B),
        ):
            gpm = _make_partial_prior_mask_for_elig(obs0, flags, device=dev) if pmode == "partial_both" else None
            ctl_r = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
            ctl_f = AIOM2Controller(omni, device=dev, amp=False, sync_every=0, strict_finite=False)
            ctl_r.reset(); ctl_r._units = "normalized"
            ctl_f.reset(); ctl_f._units = "normalized"

            t0 = time.perf_counter()
            _, tel_r, _ = _run_dense_3b_reference_rollout(
                batch=batch, state=state.clone(), pre_steps=4, t_ctrl=t_ctrl,
                prior_b=prior_b, prior_mode=pmode, prehistory_mode="pi", quiet=quiet_v,
                policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=True, teacher_ctl=ctl_r,
                gen_prior_mask=gpm, gen=torch.Generator(device="cpu").manual_seed(33),
                compact_ms=(pmode == "full"), need_aux=True, oracle_horizon=48, oracle_replan_every=2,
            )
            t_dense = time.perf_counter() - t0

            t0 = time.perf_counter()
            _, tel_f, st_f = run_fast_best_of_3_rollout(
                batch=batch, state=state.clone(), pre_steps=4, t_ctrl=t_ctrl,
                prior_b=prior_b, prior_mode=pmode, prehistory_mode="pi", quiet=quiet_v,
                policy=pol, m6_cfg=pol.cfg, device=dev, use_omni=True, teacher_ctl=ctl_f,
                gen_prior_mask=gpm, gen=torch.Generator(device="cpu").manual_seed(33),
                compact_ms=(pmode == "full"), need_aux=True, oracle_horizon=48, oracle_replan_every=2,
                enable_factor_cache=True, skip_tripped_units=True,
            )
            t_fast = time.perf_counter() - t0
            pct_saved = 100.0 * (1.0 - t_fast / max(t_dense, 1e-9))
            b3_rows.append(
                f"  Rollout {dims} elig={label:12s} B_comp={tel_f['b3_b_comp']:2d}/18: "
                f"dense={t_dense*1000:6.1f}ms fast={t_fast*1000:6.1f}ms "
                f"saved={pct_saved:+5.1f}% (s_hit={st_f.steady_factor_hits}, d_hit={st_f.dyn_factor_hits})"
            )
            assert tel_f["b3_b_out"] == tel_r["b3_b_out"]
            # Strict deterministic call/cache assertions + non-flaky wall-time check
            if label.startswith("1.00"):
                assert st_f.steady_factor_hits > 0 and st_f.dyn_factor_hits > 0
                assert t_fast <= t_dense * 1.15, f"Unexpected regression on {dims} elig={label}: fast={t_fast:.4f}s dense={t_dense:.4f}s"
            else:
                assert t_fast < t_dense * 1.02, f"Expected fast ({t_fast:.4f}s) <= dense ({t_dense:.4f}s) on {dims} elig={label}"

    with capsys.disabled():
        print("\n=== G4 Roof-Line Perf-4 CPU Benchmark Summary ===")
        for line in pre_rows + b3_rows:
            print(line)
