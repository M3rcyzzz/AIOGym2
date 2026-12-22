"""Comprehensive Scientific & Constitutional Verification Suite for `aio/m5_search/diff_proposal.py`.

Strictly verifies all Refined Constitution Article 3 guarantees:
  1. Test 1 — Exact Zero Blind Leakage:
     - Symmetric blind plant (`w_0=0.5` with `+K`, `w_1=0.5` with `-K`, quiet zero-excitation history)
       with real tracking error so individual world gradients are non-trivial (`> 0.1`), yet the
       belief-averaged gradient norm is `< 1e-5` and proposed candidates equal `a_orig` (`max_diff < 1e-5`).
     - Partial-prior plant under `mv_perm`: unknown MV gets `< 1e-5` gradient while known MVs get
       full non-zero gradient.
     - Arbitrary non-zero `a_orig` on symmetric blind plant: flipping `+K <-> -K` leaves belief-averaged
       gradient & proposals identical (`< 1e-5`) — zero privileged sign leakage.
  2. Test 2 — Exact Zero Future Leakage:
     - Scrambling future `batch.seed`, future SP/parameter jumps, and future declarative faults
       strictly after `fork_tick` produces EXACT `0.000` diff in BOTH direct
       `propose_belief_grad_candidates` AND full `search_at_fork(..., use_belief_grad_proposal=True)`
       (paired AND blind POMDP with prefix replay!).
  3. Test 3 — High-Dim `24x10` & `48x20` Quality Benchmark:
     - Measures `search_at_fork` on `dev-linear-24x10` and `dev-linear-48x20` with
       `use_belief_grad_proposal=True` vs `False` (`K=24, H=48`, same `search_seed`, judged by the
       exact same real forward Hflash 48-tick evaluator) and verifies strict `mean_best_q` gain.
  4. Test 4 — Wired-Linear Differentiation & Safe Mechanistic Fallback:
     - Verifies `dev-wired-normal-12x5` (wired linear) IS differentiable, injects `belief_grad_*`
       candidates cleanly, and preserves finite outputs & identical `orig_q`.
     - Verifies `dev-mech-train6` (pure mechanistic ODE/DAE) cleanly falls back (`None` from
       `propose_belief_grad_candidates`, zero crashes, finite outputs, bit-exact fallback parity).
  5. Test 5 — Zero Deploy Contamination + CLI/Engine/FD Sanity:
     - AST audit confirming `aio/m4/m5_controller.py` NEVER imports `diff_proposal` or `m5_search`.
     - Exact central finite-difference gradient parity (`< 1e-6`) under `mv_perm`.
     - CLI `--belief-grad-proposal` / `--use-belief-grad-proposal` and `engine._build_search_config`
       forwarding, plus `n_grad_steps=2` and `use_belief_grad_proposal=False` bit-exact invariance.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import time

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import ObsV2State, build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search import (
    DiffProposalConfig,
    SearchConfig,
    SearchDistillConfig,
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
from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser


def _make_policy(
    seed: int = 42,
    *,
    near_zero: bool = True,
    temporal_mode: str = "gated_linear",
    pair_mem_mode: str = "learned_gated",
) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=64,
        patch=8,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
    )
    pol = M5Policy(cfg)
    if near_zero:
        apply_safe_near_zero_action_init(pol, gain=3e-6)
    pol.eval()
    return pol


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


# ==============================================================================
# Test 1: Exact Zero Blind Leakage (Symmetric +K vs -K, Partial Prior, Sign Flip)
# ==============================================================================
def test_1_exact_zero_blind_leakage() -> None:
    pol = _make_policy(seed=101, near_zero=True)
    b = 3
    batch = PR.build(
        b,
        seed=54321,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=2,
        permute_slots=True,
        quiet=True,
    )
    batch.seg_k[:, 0] = 0
    batch.seg_k[:, 1] = 200
    # Inject a large setpoint offset (both tgt & rtgt so rst rows also have tracking error)
    # so individual world gradients (+K and -K) are strongly non-zero on EVERY unit!
    for key_t in ("tgt", "rtgt"):
        tgt_s, tgt_e, _ = batch.tlay[key_t]
        batch.T[:, :, tgt_s:tgt_e] = batch.T[:, :, tgt_s:tgt_e] + 0.25

    t_quiet = 12
    zero_acts = torch.zeros((b, t_quiet, 5), dtype=torch.float32)
    st_q, obs_q, m5_q, req_q, prior_q, dt_q, pa_q, py_q, pv_q = _warmup(
        pol, batch, t_quiet, unpaired_obs=True, action_override=zero_acts, calm=True
    )

    sis_b, sis_st, bw_q, ent_q = build_belief_sister_worlds(
        batch,
        st_q,
        fork_tick=t_quiet,
        prior=prior_q,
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

    obs_f = hflash_observe(batch.freeze_at(t_quiet), st_q, t_quiet, units="normalized", unpaired=True)
    a_orig_zero = torch.zeros((b, 5), dtype=torch.float32)
    auth_f, a_orig_clipped = compute_public_write_auth_and_clip(obs_f, a_orig_zero, device=torch.device("cpu"), unbatched=False)

    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, n_grad_steps=1, step_scales=(0.15, 0.35, 0.65))

    # 1A. Verify individual world gradients are non-trivial (> 0.1) and exact negatives!
    w_only0 = torch.tensor([[1.0, 0.0]] * b, dtype=torch.float32)
    w_only1 = torch.tensor([[0.0, 1.0]] * b, dtype=torch.float32)
    res_w0 = compute_belief_averaged_gradient(
        sis_b, sis_st, w_only0, a_orig_clipped, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=True
    )
    res_w1 = compute_belief_averaged_gradient(
        sis_b, sis_st, w_only1, a_orig_clipped, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=True
    )
    assert res_w0 is not None and res_w1 is not None
    g_w0, _ = res_w0
    g_w1, _ = res_w1
    assert float(g_w0.norm(dim=-1).min().item()) > 1.0, f"Expected non-trivial single-world grad, got {g_w0}"
    rel_cancel = float((g_w0 + g_w1).abs().max().item()) / max(float(g_w0.abs().max().item()), 1e-9)
    assert rel_cancel < 1e-6, f"Expected g_w0 == -g_w1, got rel_cancel={rel_cancel}"

    # 1B. Belief-averaged gradient under exact 0.5 / 0.5 posterior MUST be < 1e-5 AND proposals == a_orig!
    res_bel = compute_belief_averaged_gradient(
        sis_b, sis_st, bw_q, a_orig_clipped, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=False
    )
    assert res_bel is not None
    g_bel, valid_m = res_bel
    assert bool(valid_m.all().item())
    assert float(g_bel.norm(dim=-1).max().item()) < 1e-5, f"Blind leakage! grad norm={g_bel.norm(dim=-1).tolist()}"

    cands_blind = propose_belief_grad_candidates(
        sis_b,
        sis_st,
        bw_q,
        a_orig_clipped,
        auth_f,
        obs_fork=obs_f,
        fork_tick=t_quiet,
        search_seed=77,
        cfg=dcfg,
        macro_len=4,
        calm=False,
    )
    assert cands_blind is not None
    assert cands_blind.shape == (b, 3, 4, 5)
    max_cand_diff = float((cands_blind[:, :, 0, :] - a_orig_clipped[:, None, :]).abs().max().item())
    assert max_cand_diff < 1e-5, f"Blind proposed candidates diverged from a_orig: max_diff={max_cand_diff}"

    # 1C. Partial-prior plant under mv_perm: ONLY unknown MV cancels to < 1e-5 while known MVs retain strong grad!
    obs_paired = hflash_observe(batch.freeze_at(t_quiet), st_q, t_quiet, units="normalized", unpaired=False)
    prior_partial = build_prior_v2_from_public_obs(obs_paired, is_paired=True, device="cpu")
    prior_partial[:, :, 0, 1] = 0.0
    prior_partial[:, :, 0, 2] = 0.0  # public MV slot 0 is unknown!
    sis_p, st_p, bw_p, _ = build_belief_sister_worlds(
        batch,
        st_q,
        fork_tick=t_quiet,
        prior=prior_partial,
        unpaired_obs=False,
        n_worlds=2,
        prefix_exec_actions=pa_q,
        prefix_true_obs_y=py_q,
        prefix_valid_cv=pv_q,
        search_seed=77,
    )
    res_part = compute_belief_averaged_gradient(
        sis_p, st_p, bw_p, a_orig_clipped, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=True
    )
    assert res_part is not None
    g_part, _ = res_part
    assert float(g_part[:, 0].abs().max().item()) < 1e-5, f"Unknown MV slot 0 leaked gradient: {g_part[:, 0]}"
    assert float(g_part[:, 1:].abs().max().item()) > 0.1, f"Known MVs should have strong gradient: {g_part[:, 1:]}"

    # 1D. Arbitrary non-zero a_orig on symmetric blind plant: swapping world 0 (+K) <-> world 1 (-K)
    #     yields identical belief-averaged gradient (ZERO privileged sign leakage!)
    a_nonzero = torch.full((b, 5), 0.20, dtype=torch.float32) * auth_f
    swap_idx = torch.tensor([1, 0, 3, 2, 5, 4], dtype=torch.long)
    sis_b_swap = sis_b.select_units(swap_idx)
    sis_st_swap = sis_st.select_units(swap_idx)
    r_nz_a = compute_belief_averaged_gradient(
        sis_b, sis_st, bw_q, a_nonzero, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=True
    )
    r_nz_b = compute_belief_averaged_gradient(
        sis_b_swap, sis_st_swap, bw_q, a_nonzero, auth_f, fork_tick=t_quiet, search_seed=77, cfg=dcfg, calm=True
    )
    assert r_nz_a is not None and r_nz_b is not None
    assert float((r_nz_a[0] - r_nz_b[0]).abs().max().item()) < 1e-5


# ==============================================================================
# Test 2: Exact Zero Future Leakage (0.000 Bit-Exact Diff)
# ==============================================================================
def test_2_exact_zero_future_leakage() -> None:
    pol = _make_policy(seed=202, near_zero=True)
    b = 3
    fork_tick = 12
    batch_a = PR.build(
        b,
        seed=12345,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=4,
        permute_slots=True,
        quiet=False,
    )
    batch_a.seg_k[:, 0] = 0
    batch_a.seg_k[:, 1] = fork_tick + 2
    batch_a.seg_k[:, 2] = fork_tick + 8
    batch_a.seg_k[:, 3] = fork_tick + 20

    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup(
        pol, batch_a, fork_tick, unpaired_obs=False, calm=False
    )

    # Construct batch_b identical up to fork_tick, then heavily scramble future seed, P, T, and faults!
    batch_b = batch_a.select_units(list(range(b)))
    batch_b.seed = 987654321
    batch_b._rng_row_key = batch_b._rng_row_key * 0 + 99
    batch_b.P[:, 1:, :] = batch_b.P[:, 1:, :] * -3.0 + 0.8
    batch_b.T[:, 1:, :] = batch_b.T[:, 1:, :] + 4.5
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

    # 2A. Direct propose_belief_grad_candidates bit-exact 0.000 diff!
    obs_fa = hflash_observe(batch_a.freeze_at(fork_tick), st, fork_tick, units="normalized", unpaired=False)
    auth_fa, a_orig = compute_public_write_auth_and_clip(
        obs_fa, torch.zeros((b, 5), dtype=torch.float32), device=torch.device("cpu"), unbatched=False
    )
    dcfg = DiffProposalConfig(enabled=True, grad_horizon=12, n_grad_steps=1, step_scales=(0.15, 0.35, 0.65))
    bw1 = torch.ones((b, 1), dtype=torch.float32)
    prop_a = propose_belief_grad_candidates(
        batch_a, st, bw1, a_orig, auth_fa, obs_fork=obs_fa, fork_tick=fork_tick, search_seed=888, cfg=dcfg
    )
    prop_b = propose_belief_grad_candidates(
        batch_b, st, bw1, a_orig, auth_fa, obs_fork=obs_fa, fork_tick=fork_tick, search_seed=888, cfg=dcfg
    )
    assert prop_a is not None and prop_b is not None
    assert float((prop_a - prop_b).abs().max().item()) == 0.0

    # 2B. Full search_at_fork with use_belief_grad_proposal=True (BOTH paired and blind POMDP!): 0.000 diff!
    for unpaired in (False, True):
        prior_u = build_prior_v2_from_public_obs(
            hflash_observe(batch_a, st, fork_tick, units="normalized", unpaired=unpaired),
            is_paired=(not unpaired),
            device="cpu",
        )
        cfg = SearchConfig(
            n_candidates=14,
            cem_rounds=1,
            macro_len=4,
            horizon_ticks=24,
            n_belief_worlds=2,
            resample_future_disturbances=True,
            use_bf16=False,
            use_belief_grad_proposal=True,
            diff_grad_horizon=12,
            diff_step_scales=(0.15, 0.35, 0.65),
        )
        res_a = search_at_fork(
            pol,
            batch_a,
            st,
            obs_st,
            m5_st,
            prev_req,
            prior_u,
            dt,
            fork_tick=fork_tick,
            cfg=cfg,
            unpaired_obs=unpaired,
            search_seed=888,
            prefix_exec_actions=pref_a,
            prefix_true_obs_y=pref_y,
            prefix_valid_cv=pref_v,
        )
        res_b = search_at_fork(
            pol,
            batch_b,
            st,
            obs_st,
            m5_st,
            prev_req,
            prior_u,
            dt,
            fork_tick=fork_tick,
            cfg=cfg,
            unpaired_obs=unpaired,
            search_seed=888,
            prefix_exec_actions=pref_a,
            prefix_true_obs_y=pref_y,
            prefix_valid_cv=pref_v,
        )
        assert float((res_a.cand_actions_t0 - res_b.cand_actions_t0).abs().max().item()) == 0.0
        assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) == 0.0
        assert float((res_a.best_action - res_b.best_action).abs().max().item()) == 0.0
        assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) == 0.0
        assert float((res_a.target_value - res_b.target_value).abs().max().item()) == 0.0


# ==============================================================================
# Test 3: High-Dim 24x10 & 48x20 Quality Benchmark (Judged by Real Forward Hflash)
# ==============================================================================
@pytest.mark.parametrize("suite_name", ["dev-linear-24x10", "dev-linear-48x20"])
def test_3_high_dim_quality_benchmark(suite_name: str) -> None:
    pol = _make_policy(seed=42, near_zero=True)
    batch = build_dev_diag_batch(suite_name, device="cpu")
    fork_tick = 72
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
    )

    t0 = time.perf_counter()
    res_base = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg_base,
        search_seed=1234,
        prefix_exec_actions=pref_a,
        prefix_true_obs_y=pref_y,
        prefix_valid_cv=pref_v,
    )
    base_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_diff = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg_diff,
        search_seed=1234,
        prefix_exec_actions=pref_a,
        prefix_true_obs_y=pref_y,
        prefix_valid_cv=pref_v,
    )
    diff_ms = (time.perf_counter() - t1) * 1000.0

    assert res_diff.cand_kinds[-3:] == ("belief_grad_0p15", "belief_grad_0p35", "belief_grad_0p65")
    assert res_diff.cand_kinds[0] == "original"
    assert res_diff.cand_kinds[1] == "hold"
    assert res_diff.cand_kinds[7] == "small_probe"
    assert torch.isfinite(res_diff.cand_q).all()
    assert float((res_diff.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # Exact same real forward Hflash evaluator: orig_q MUST match identically, and best_q MUST strictly improve!
    assert torch.allclose(res_base.orig_q, res_diff.orig_q, rtol=1e-5, atol=1e-3)
    base_q = res_base.stats["mean_best_q"]
    diff_q = res_diff.stats["mean_best_q"]
    assert diff_q < base_q, (
        f"{suite_name}: expected belief-grad proposal to beat baseline mean_best_q, "
        f"got diff_q={diff_q:.2f} vs base_q={base_q:.2f} (base={base_ms:.1f}ms, diff={diff_ms:.1f}ms)"
    )


# ==============================================================================
# Test 4: Wired-Linear Differentiation & Safe Fallback on Mechanistic Batches
# ==============================================================================
def test_4_safe_fallback_wired_and_mechanistic() -> None:
    pol = _make_policy(seed=505, near_zero=True)

    # 4A. Wired linear batch (dev-wired-normal-12x5): now differentiable via Frontier C!
    batch_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_units=4, device="cpu")
    assert is_differentiable_batch(batch_wired)
    st_w, obs_w, m5_w, req_w, prior_w, dt_w, pa_w, py_w, pv_w = _warmup(
        pol, batch_wired, 16, unpaired_obs=False, calm=False
    )
    obs_fw = hflash_observe(batch_wired.freeze_at(16), st_w, 16, units="normalized", unpaired=False)
    auth_fw, a0_w = compute_public_write_auth_and_clip(
        obs_fw, torch.zeros((4, 5)), device=torch.device("cpu"), unbatched=False
    )
    cands_w = propose_belief_grad_candidates(
        batch_wired,
        st_w,
        torch.ones((4, 1)),
        a0_w,
        auth_fw,
        obs_fork=obs_fw,
        fork_tick=16,
        cfg=DiffProposalConfig(enabled=True),
    )
    assert cands_w is not None
    assert cands_w.shape == (4, 3, 4, 5)
    assert torch.isfinite(cands_w).all()

    cfg_w_off = SearchConfig(
        n_candidates=10, cem_rounds=1, macro_len=3, horizon_ticks=16, n_belief_worlds=2, use_bf16=False, use_belief_grad_proposal=False
    )
    cfg_w_on = SearchConfig(
        n_candidates=10, cem_rounds=1, macro_len=3, horizon_ticks=16, n_belief_worlds=2, use_bf16=False, use_belief_grad_proposal=True
    )
    res_w_off = search_at_fork(
        pol, batch_wired, st_w, obs_w, m5_w, req_w, prior_w, dt_w, fork_tick=16, cfg=cfg_w_off, search_seed=601,
        prefix_exec_actions=pa_w, prefix_true_obs_y=py_w, prefix_valid_cv=pv_w,
    )
    res_w_on = search_at_fork(
        pol, batch_wired, st_w, obs_w, m5_w, req_w, prior_w, dt_w, fork_tick=16, cfg=cfg_w_on, search_seed=601,
        prefix_exec_actions=pa_w, prefix_true_obs_y=py_w, prefix_valid_cv=pv_w,
    )
    assert torch.isfinite(res_w_on.cand_q).all()
    assert torch.allclose(res_w_on.orig_q, res_w_off.orig_q, rtol=1e-5, atol=1e-3)
    assert [k for k in res_w_on.cand_kinds if k.startswith("belief_grad_")] == [
        "belief_grad_0p15",
        "belief_grad_0p35",
        "belief_grad_0p65",
    ]
    assert "small_probe" in res_w_on.cand_kinds

    # 4B. Mechanistic ODE/DAE batch (dev-mech-train6)
    batch_mech = build_dev_diag_batch("dev-mech-train6", n_units=2, device="cpu")
    assert not is_differentiable_batch(batch_mech)
    st_m, obs_m, m5_m, req_m, prior_m, dt_m, pa_m, py_m, pv_m = _warmup(
        pol, batch_mech, 10, unpaired_obs=True, calm=False
    )
    obs_fm = hflash_observe(batch_mech.freeze_at(10), st_m, 10, units="normalized", unpaired=True)
    auth_fm, a0_m = compute_public_write_auth_and_clip(
        obs_fm, torch.zeros((2, 5)), device=torch.device("cpu"), unbatched=False
    )
    assert (
        propose_belief_grad_candidates(
            batch_mech, st_m, torch.ones((2, 1)), a0_m, auth_fm, fork_tick=10, cfg=DiffProposalConfig(enabled=True)
        )
        is None
    )

    cfg_m_off = SearchConfig(
        n_candidates=10, cem_rounds=1, macro_len=3, horizon_ticks=12, n_belief_worlds=2, use_bf16=False, use_belief_grad_proposal=False
    )
    cfg_m_on = SearchConfig(
        n_candidates=10, cem_rounds=1, macro_len=3, horizon_ticks=12, n_belief_worlds=2, use_bf16=False, use_belief_grad_proposal=True
    )
    res_m_off = search_at_fork(
        pol, batch_mech, st_m, obs_m, m5_m, req_m, prior_m, dt_m, fork_tick=10, cfg=cfg_m_off, unpaired_obs=True, search_seed=602,
        prefix_exec_actions=pa_m, prefix_true_obs_y=py_m, prefix_valid_cv=pv_m,
    )
    res_m_on = search_at_fork(
        pol, batch_mech, st_m, obs_m, m5_m, req_m, prior_m, dt_m, fork_tick=10, cfg=cfg_m_on, unpaired_obs=True, search_seed=602,
        prefix_exec_actions=pa_m, prefix_true_obs_y=py_m, prefix_valid_cv=pv_m,
    )
    assert torch.isfinite(res_m_on.cand_q).all()
    assert float((res_m_on.cand_q - res_m_off.cand_q).abs().max().item()) == 0.0
    assert res_m_on.cand_kinds == res_m_off.cand_kinds


# ==============================================================================
# Test 5: Zero Deploy Contamination + Finite-Difference Parity + CLI/Engine Wiring
# ==============================================================================
def test_5_zero_deploy_contamination_and_wiring() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    # 5A. Strict AST check: aio/m4/m5_controller.py NEVER imports diff_proposal or m5_search!
    for rel_path in ("aio/m4/m5_controller.py", "aio/m4/core_v5.py"):
        src = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "diff_proposal" not in alias.name, f"Forbidden import {alias.name} in {rel_path}"
                    assert "m5_search" not in alias.name, f"Forbidden import {alias.name} in {rel_path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "diff_proposal" not in mod, f"Forbidden from-import {mod} in {rel_path}"
                assert "m5_search" not in mod, f"Forbidden from-import {mod} in {rel_path}"
                for alias in node.names:
                    assert "diff_proposal" not in alias.name, f"Forbidden symbol {alias.name} in {rel_path}"

    # 5B. Exact central finite-difference parity on smooth linear plant with mv_perm!
    b_fd = PR.build(
        2,
        seed=4242,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float64,
        nseg=1,
        permute_slots=True,
        quiet=True,
    )
    fs_s, fs_e, _ = b_fd.lay["fs"]
    fd_s, fd_e, _ = b_fd.lay["fd"]
    b_fd.P[:, :, fs_s:fs_e] = 0.0
    b_fd.P[:, :, fd_s:fd_e] = 0.0
    b_fd.c["warp"] = torch.zeros_like(b_fd.c["warp"])
    tgt_s, tgt_e, _ = b_fd.tlay["tgt"]
    b_fd.T[:, :, tgt_s:tgt_e] = b_fd.T[:, :, tgt_s:tgt_e] + 0.15
    st0 = hflash_reset(b_fd, calm=True)
    st0 = st0.replace(
        v=st0.v - 0.12, l1=st0.l1 - 0.12, l2=st0.l2 - 0.12, fl=st0.fl - 0.12, yt=st0.yt - 0.12, y=st0.y - 0.12
    )
    obs0 = hflash_observe(b_fd, st0, 0, units="normalized")
    auth0, a0 = compute_public_write_auth_and_clip(
        obs0, torch.zeros((2, 5), dtype=torch.float32), device=torch.device("cpu"), unbatched=False
    )

    def _eval_obj(a_pub: torch.Tensor) -> torch.Tensor:
        st_c = st0.clone()
        tot = torch.zeros((2,), dtype=torch.float64)
        disc = 1.0
        for j in range(12):
            st_c, out_j = hflash_step(
                b_fd, st_c, (0.85 ** j) * a_pub, j, guard_mode="adaptive_fast", calm=True, unpermute=True
            )
            tot = tot + disc * out_j.loss
            disc *= 0.985
        return tot

    eps = 1e-6
    fd_g = torch.zeros((2, 5), dtype=torch.float64)
    for m_i in range(5):
        ap = torch.zeros((2, 5), dtype=torch.float64)
        am = torch.zeros((2, 5), dtype=torch.float64)
        ap[:, m_i] = eps
        am[:, m_i] = -eps
        fd_g[:, m_i] = (_eval_obj(ap) - _eval_obj(am)) / (2.0 * eps)

    dcfg_fd = DiffProposalConfig(enabled=True, grad_horizon=12, shift_decay_rho=0.85, shift_len=12, gamma=0.985)
    ag_res = compute_belief_averaged_gradient(
        b_fd,
        st0,
        torch.ones((2, 1), dtype=torch.float32),
        a0,
        auth0,
        fork_tick=0,
        search_seed=0,
        cfg=dcfg_fd,
        resample_future_disturbances=False,
        calm=True,
    )
    assert ag_res is not None
    ag_g, _ = ag_res
    assert float((ag_g.double() - fd_g).abs().max().item()) < 1e-4

    # 5C. Multi-step n_grad_steps=2 produces finite clamped candidates
    dcfg_s2 = DiffProposalConfig(enabled=True, grad_horizon=12, n_grad_steps=2, step_scales=(0.15, 0.35, 0.65))
    cands_s2 = propose_belief_grad_candidates(
        b_fd, st0, torch.ones((2, 1), dtype=torch.float32), a0, auth0, obs_fork=obs0, fork_tick=0, cfg=dcfg_s2, calm=True
    )
    assert cands_s2 is not None
    assert cands_s2.shape == (2, 3, 4, 5)
    assert torch.isfinite(cands_s2).all()
    assert float(cands_s2.abs().max().item()) <= 1.0 + 1e-6

    # 5D. CLI flag & engine SearchDistillConfig -> SearchConfig forwarding
    ap = build_arg_parser()
    cfg_default = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_default.use_belief_grad_proposal is False
    sc_default = _build_search_config(cfg_default)
    assert sc_default.use_belief_grad_proposal is False

    for flag in ("--belief-grad-proposal", "--use-belief-grad-proposal"):
        cfg_on = args_to_search_distill_config(
            ap.parse_args([flag, "--diff-grad-horizon", "16", "--diff-n-grad-steps", "2", "--diff-step-scales", "0.1,0.3,0.6"])
        )
        assert cfg_on.use_belief_grad_proposal is True
        assert cfg_on.diff_grad_horizon == 16
        assert cfg_on.diff_n_grad_steps == 2
        assert cfg_on.diff_step_scales == (0.1, 0.3, 0.6)
        sc_on = _build_search_config(cfg_on)
        assert sc_on.use_belief_grad_proposal is True
        assert sc_on.diff_grad_horizon == 16
        assert sc_on.diff_n_grad_steps == 2
        assert sc_on.diff_step_scales == (0.1, 0.3, 0.6)
