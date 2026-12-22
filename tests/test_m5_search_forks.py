"""Comprehensive verification suite for `aio/m5_search/` (Line A: Belief Forks & Fork Search).

Tests all 4 mandatory gates + architectural invariants:
  1. Zero Future Leakage:
     - Perturbing `batch.seed`, injecting future SP/parameter regime jumps at `k > fork_tick`,
       or injecting severe future declarative faults at `k0 > fork_tick` causes EXACT `0.000`
       difference in `make_causal_eval_batch` rollouts AND full `search_at_fork` results (both
       paired and blind/POMDP with prefix replay!).
     - Verifies exact Common Random Numbers (`_rng_row_key` identical across all `repeat_k`
       candidates of unit `u`) and statistical independence from `batch.seed`.
  2. POMDP Blind Dual-Control Belief Test:
     - Quiet-history `prior_mode="none"` (`unpaired_obs=True`) -> `belief_weights ≈ 0.5 / 0.5`,
       `belief_entropy ≈ ln(2)` (including with `mv_perm` / `row_perm` permutations & 4 worlds!).
     - Informative excitation history -> `belief_weights[:, 0] > 0.90` and low entropy.
     - Under `0.5 / 0.5` ambiguity, reckless large outward action strictly loses to safe Hold/Probe!
  3. Real Search Gain Proof:
     - On `dev-linear-12x5` (`B=4, H=48, K=16`) with near-zero `M5Policy`, `search_at_fork`
       finds strictly lower cost (`best_q < orig_q`, `improvement_over_orig > 0`) on majority of
       units, with finite `cand_weights` summing to `1.0`, valid `target_value`, zero caller mutation,
       and exact chunked-vs-unchunked parity + `value_head` tail-value bootstrapping!
  4. CEM 2-Round, Elite Reuse, Dual Temporal/Pair Backbones, Wired & Mechanistic Batches:
     - Runs cleanly on BOTH `gru_ms+fixed_stats` AND `gated_linear+learned_gated`, with
       `cem_rounds=2` monotonic non-worse guarantee and `elite_macro_prev` warm-start reuse.
     - Runs cleanly on `dev-wired-normal-12x5` (compiled wired work-order batch) AND
       `dev-mech-train6` (mechanistic ODE/DAE batch with `W=1` zero-overhead fast path!).
"""
from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import build_prior_v2_from_public_obs, compute_public_write_auth_and_clip
from aio.m4.obs_v2 import ObsV2State, ObsV2Step, build_obs_v2_from_public_obs, init_obs_v2_state
from aio.m5_search import (
    ForkSearchResult,
    SearchConfig,
    build_belief_sister_worlds,
    make_causal_eval_batch,
    propose_structured_candidates,
    search_at_fork,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import FaultSpec, ProcessBatch, SimState
from hflash.plants import prior as PR


def _make_tiny_policy(
    seed: int = 17,
    *,
    temporal_mode: str = "gru_ms",
    pair_mem_mode: str = "fixed_stats",
    refresh: int = 4,
) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        refresh=refresh,
        window=32,
        patch=8,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
    )
    pol = M5Policy(cfg)
    pol.eval()
    return pol


def _warmup_episode(
    policy: M5Policy,
    batch: ProcessBatch,
    n_steps: int,
    *,
    unpaired_obs: bool = False,
    action_override: torch.Tensor | None = None,
    calm: bool = False,
    guard_mode: str = "adaptive_fast",
) -> tuple[SimState, ObsV2State, M5State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal ticks `0 .. n_steps - 1` returning pre-fork states and recorded prefix history."""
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
            guard_mode=guard_mode,  # type: ignore[arg-type]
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

    return st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v  # type: ignore[return-value]


# ==============================================================================
# Test 1: Zero Future Leakage & Exact CRN Row-Key Guarantees
# ==============================================================================
def test_1_zero_future_leakage_eval_batch_and_search_at_fork() -> None:
    pol = _make_tiny_policy(seed=101)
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
    # Ensure segment 1 occurs strictly after fork_tick so we can perturb future segments aggressively
    batch_a.seg_k[:, 0] = 0
    batch_a.seg_k[:, 1] = fork_tick + 3
    batch_a.seg_k[:, 2] = fork_tick + 12
    batch_a.seg_k[:, 3] = fork_tick + 24

    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup_episode(
        pol, batch_a, fork_tick, unpaired_obs=False, calm=False
    )

    # Construct batch_b identical up to fork_tick, EXCEPT:
    #   1) Completely different batch.seed
    #   2) Huge future SP/parameter jump at seg_k > fork_tick
    #   3) Severe future declarative stick + bad faults injected at k0 = fork_tick + 1
    batch_b = batch_a.select_units(list(range(b)))
    batch_b.seed = 987654321
    batch_b._rng_row_key = batch_b._rng_row_key * 0 + 42  # completely different env row key
    batch_b.P[:, 1:, :] = batch_b.P[:, 1:, :] * -2.5 + 0.7
    batch_b.T[:, 1:, :] = batch_b.T[:, 1:, :] + 3.0
    future_fault = FaultSpec.from_single(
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
    batch_b = batch_b.with_faults(future_fault)

    # 1A. Verify make_causal_eval_batch produces 0.000 diff & exact CRN across repeat_k
    repeat_k = 4
    ev_a = make_causal_eval_batch(batch_a, fork_tick=fork_tick, search_seed=777, repeat_k=repeat_k)
    ev_b = make_causal_eval_batch(batch_b, fork_tick=fork_tick, search_seed=777, repeat_k=repeat_k)

    # All repeat_k copies of each unit u share IDENTICAL _rng_row_key (Common Random Numbers)
    for u in range(b):
        rk_slice = ev_a._rng_row_key[u * repeat_k : (u + 1) * repeat_k]
        assert bool((rk_slice == rk_slice[0]).all().item()), "CRN row_key mismatch across repeat_k"
    # Distinct units get distinct row keys, and statistically independent of batch_a.seed
    assert int(ev_a._rng_row_key[0].item()) != int(ev_a._rng_row_key[repeat_k].item())
    ev_same_num_seed = make_causal_eval_batch(batch_a, fork_tick=fork_tick, search_seed=12345, repeat_k=1)
    assert not torch.equal(ev_same_num_seed._rng_row_key, batch_a._rng_row_key)

    # Rollout ev_a vs ev_b for 16 steps with identical actions -> EXACT 0.000 difference!
    idx_rep = torch.arange(b).repeat_interleave(repeat_k)
    st_a = st.select_units(idx_rep)
    st_b = st.select_units(idx_rep)
    g_act = torch.Generator(device="cpu").manual_seed(55)
    for off in range(16):
        act = (torch.rand((b * repeat_k, 5), generator=g_act) * 0.6 - 0.3).float()
        st_a, out_a = hflash_step(ev_a, st_a, act, fork_tick + off, calm=False)
        st_b, out_b = hflash_step(ev_b, st_b, act, fork_tick + off, calm=False)
        assert float((out_a.loss - out_b.loss).abs().max().item()) == 0.0
        assert float((st_a.y - st_b.y).abs().max().item()) == 0.0

    # 1B. Verify full search_at_fork (BOTH paired and blind POMDP w/ prefix replay) has EXACT 0.000 diff!
    for unpaired in (False, True):
        prior_use = (
            build_prior_v2_from_public_obs(
                hflash_observe(batch_a, st, fork_tick, units="normalized", unpaired=unpaired),
                is_paired=(not unpaired),
                device="cpu",
            )
        )
        cfg = SearchConfig(
            n_candidates=10,
            cem_rounds=2,
            macro_len=3,
            horizon_ticks=20,
            n_belief_worlds=2,
            resample_future_disturbances=True,
            use_bf16=False,
        )
        res_a = search_at_fork(
            pol,
            batch_a,
            st,
            obs_st,
            m5_st,
            prev_req,
            prior_use,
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
            prior_use,
            dt,
            fork_tick=fork_tick,
            cfg=cfg,
            unpaired_obs=unpaired,
            search_seed=888,
            prefix_exec_actions=pref_a,
            prefix_true_obs_y=pref_y,
            prefix_valid_cv=pref_v,
        )
        assert float((res_a.cand_q - res_b.cand_q).abs().max().item()) == 0.0
        assert float((res_a.cand_rollout_cost - res_b.cand_rollout_cost).abs().max().item()) == 0.0
        assert float((res_a.best_action - res_b.best_action).abs().max().item()) == 0.0
        assert float((res_a.cand_weights - res_b.cand_weights).abs().max().item()) == 0.0
        assert float((res_a.belief_weights - res_b.belief_weights).abs().max().item()) == 0.0
        assert float((res_a.target_value - res_b.target_value).abs().max().item()) == 0.0


# ==============================================================================
# Test 2: POMDP Blind Dual-Control Belief Set & Non-Clairvoyance
# ==============================================================================
def test_2_pomdp_blind_dual_control_belief_and_non_clairvoyance() -> None:
    pol = _make_tiny_policy(seed=202)
    b = 4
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
    # Keep segment 0 active during warmup so dynamics are clean
    batch.seg_k[:, 0] = 0
    batch.seg_k[:, 1] = 200

    # --- Part 2A: Quiet zero-excitation history -> belief_weights == ~0.5 / 0.5, entropy == ln(2) ---
    t_quiet = 12
    zero_acts = torch.zeros((b, t_quiet, 5), dtype=torch.float32)
    st_q, obs_q, m5_q, req_q, prior_q, dt_q, pa_q, py_q, pv_q = _warmup_episode(
        pol, batch, t_quiet, unpaired_obs=True, action_override=zero_acts, calm=False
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
        search_seed=11,
    )
    assert sis_b.n == b * 2
    assert bw_q.shape == (b, 2)
    assert ent_q.shape == (b,)
    # World 0 state is anchored strictly to caller's exact sim_state (zero numerical drift!)
    assert float((sis_st.y[0::2] - st_q.y).abs().max().item()) == 0.0
    assert float((sis_st.v[0::2] - st_q.v).abs().max().item()) == 0.0
    # Exact 0.5 / 0.5 weights and entropy ≈ ln(2) on quiet zero-excitation history!
    assert float((bw_q - 0.5).abs().max().item()) < 1e-4, f"Expected 0.5/0.5 on quiet history, got {bw_q}"
    assert float((ent_q - math.log(2.0)).abs().max().item()) < 1e-4

    # Also verify W=4 builds 4 worlds with uniform 0.25 weights on cold start (T_pre=0)
    sis_b4, _, bw_cold4, ent_cold4 = build_belief_sister_worlds(
        batch,
        st_q,
        fork_tick=t_quiet,
        prior=prior_q,
        unpaired_obs=True,
        n_worlds=4,
        obs_sigma=0.15,
    )
    assert sis_b4.n == b * 4
    assert bw_cold4.shape == (b, 4)
    assert float((bw_cold4 - 0.25).abs().max().item()) < 1e-5
    assert float((ent_cold4 - math.log(4.0)).abs().max().item()) < 1e-5

    # --- Part 2B: Informative excitation history -> posterior collapses onto true plant w_0 > 0.90 ---
    t_exc = 30
    g_exc = torch.Generator(device="cpu").manual_seed(909)
    # Multi-MV PRBS-like persistent excitation over 30 ticks
    step_blocks = (torch.randint(0, 2, (b, 6, 5), generator=g_exc).float() * 2.0 - 1.0) * 0.55
    exc_acts = step_blocks.repeat_interleave(5, dim=1)  # (B, 30, 5)
    st_e, _obs_e, _m5_e, _req_e, prior_e, _dt_e, pa_e, py_e, pv_e = _warmup_episode(
        pol, batch, t_exc, unpaired_obs=True, action_override=exc_acts, calm=False
    )
    _, _, bw_exc, ent_exc = build_belief_sister_worlds(
        batch,
        st_e,
        fork_tick=t_exc,
        prior=prior_e,
        unpaired_obs=True,
        n_worlds=2,
        obs_sigma=0.15,
        prefix_exec_actions=pa_e,
        prefix_true_obs_y=py_e,
        prefix_valid_cv=pv_e,
        search_seed=11,
    )
    assert bool((bw_exc[:, 0] > 0.90).all().item()), f"Expected w_0 > 0.90 after excitation, got {bw_exc}"
    assert bool((ent_exc < 0.35).all().item()), f"Expected low entropy after excitation, got {ent_exc}"

    # --- Part 2C: Under 0.5/0.5 ambiguity, reckless large outward action loses to safe Probe/Hold! ---
    # Create a reckless policy whose action head outputs a huge outward move (~+0.95 on all MVs)
    reckless_pol = copy.deepcopy(pol)
    with torch.no_grad():
        for name, p in reckless_pol.named_parameters():
            if "act_head" in name or "mu_head" in name or "out_mu" in name:
                if name.endswith(".bias") and p.numel() == 1:
                    p.fill_(4.0)
        # Fallback: directly wrap step_act if bias structure differs, ensuring mu == +0.95 at fork
    orig_step_act = reckless_pol.step_act

    def _reckless_step_act(obs: Any, prior: Any, dt: Any, state: Any = None, **kw: Any) -> Any:
        mu, ls, nxt = orig_step_act(obs, prior, dt, state, **kw)
        # Reckless large outward move at tick 0, then calm/near-zero reaction afterward so tick-0
        # reckless choice is cleanly isolated against safe Hold/Probe!
        if state is None or int(state.tick) <= t_quiet:
            mu_out = torch.full_like(mu, 0.95)
        else:
            mu_out = torch.zeros_like(mu)
        return mu_out, ls, nxt

    reckless_pol.step_act = _reckless_step_act  # type: ignore[method-assign]

    cfg_blind = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=32,
        delta_scale=0.25,
        n_belief_worlds=2,
        belief_obs_sigma=0.15,
        tie_rel_tol=0.005,
        tie_abs_tol=0.01,
        use_bf16=False,
    )
    res_blind = search_at_fork(
        reckless_pol,
        batch,
        st_q,
        obs_q,
        m5_q,
        req_q,
        prior_q,
        dt_q,
        fork_tick=t_quiet,
        cfg=cfg_blind,
        unpaired_obs=True,
        search_seed=303,
        calm=True,
        prefix_exec_actions=pa_q,
        prefix_true_obs_y=py_q,
        prefix_valid_cv=pv_q,
    )
    assert float((res_blind.belief_weights - 0.5).abs().max().item()) < 1e-4
    # Index 0 = reckless +0.95 ("original"), Index 1 = "hold", Index 7 = "small_probe"
    hold_q = res_blind.cand_q[:, 1]
    probe_q = res_blind.cand_q[:, 7]
    reckless_q = res_blind.cand_q[:, 0]
    # Safe Hold and Small Probe MUST strictly beat reckless large outward move under 0.5/0.5 belief!
    assert bool((torch.minimum(hold_q, probe_q) < reckless_q).all().item()), (
        f"Reckless Q={reckless_q.tolist()} was not beaten by Hold={hold_q.tolist()} / Probe={probe_q.tolist()}"
    )
    assert bool((res_blind.best_idx != 0).all().item()), f"Reckless action won on some unit: {res_blind.best_idx}"
    # Best action must be significantly gentler than reckless 0.95
    assert float(res_blind.best_action.abs().mean().item()) < 0.65


# ==============================================================================
# Test 3: Real Search Gain Proof on dev-linear-12x5 + Chunking & Value Bootstrap
# ==============================================================================
class _MockValueHead:
    """Minimal duck-typed TwoHot value head matching the Line B contract."""

    def __init__(self, const_val: float = 5.0) -> None:
        self.const_val = float(const_val)
        self.calls = 0

    def forward_from_state(self, policy: M5Policy, m5_state: M5State, obs_v2: ObsV2Step) -> torch.Tensor:
        self.calls += 1
        b = obs_v2.cv_feat.shape[0]
        return torch.full((b, 1), self.const_val, device=obs_v2.cv_feat.device, dtype=torch.float32)

    def predict_value(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.squeeze(-1)


def test_3_real_search_gain_dev_linear_12x5_and_invariants() -> None:
    pol = _make_tiny_policy(seed=303)
    batch = build_dev_diag_batch("dev-linear-12x5", n_units=4, device="cpu")
    fork_tick = 72  # past first SP/disturbance step across dev-linear-12x5 units

    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup_episode(
        pol, batch, fork_tick, unpaired_obs=False, calm=False
    )
    st_y_before = st.y.clone()
    st_u_before = st.u.clone()
    m5_tick_before = m5_st.tick

    cfg = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        gamma=0.985,
        delta_scale=0.30,
        n_belief_worlds=2,
        tie_rel_tol=0.01,
        tie_abs_tol=0.05,
        use_bf16=False,
    )
    res = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg,
        unpaired_obs=False,
        search_seed=1234,
        prefix_exec_actions=pref_a,
        prefix_true_obs_y=pref_y,
        prefix_valid_cv=pref_v,
    )

    # Zero caller state mutation!
    assert torch.equal(st.y, st_y_before)
    assert torch.equal(st.u, st_u_before)
    assert m5_st.tick == m5_tick_before

    # Exact shapes, finiteness, and weight normalization
    assert isinstance(res, ForkSearchResult)
    assert res.cand_actions_t0.shape == (4, 16, 5)
    assert res.cand_macro.shape == (4, 16, 4, 5)
    assert res.cand_q.shape == (4, 16)
    assert res.cand_weights.shape == (4, 16)
    assert res.sample_confidence.shape == (4,)
    assert res.best_action.shape == (4, 5)
    assert res.elite_macro.shape == (4, 4, 5)
    assert res.target_value.shape == (4,)
    assert len(res.cand_kinds) == 16
    assert torch.isfinite(res.cand_q).all()
    assert torch.isfinite(res.cand_weights).all()
    assert torch.isfinite(res.target_value).all()
    assert float((res.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert bool((res.cand_weights >= 0.0).all().item())

    # Real search gain proof: strictly lower cost on majority (>= 3/4) of units!
    improved = (res.best_q < res.orig_q) & (res.improvement_over_orig > 0.0)
    n_improved = int(improved.sum().item())
    assert n_improved >= 3, (
        f"Expected search gain on majority (>=3/4) of dev-linear-12x5 units, got {n_improved}/4: "
        f"orig_q={res.orig_q.tolist()}, best_q={res.best_q.tolist()}, imp={res.improvement_over_orig.tolist()}"
    )
    assert float(res.improvement_over_orig.mean().item()) > 0.5
    assert bool((res.sample_confidence[improved] > 0.0).all().item())

    # Verify chunking produces identical results within FP32 GEMM associativity (max_parallel_envs=11 vs unchunked)
    res_chunked = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg,
        unpaired_obs=False,
        search_seed=1234,
        prefix_exec_actions=pref_a,
        prefix_true_obs_y=pref_y,
        prefix_valid_cv=pref_v,
        max_parallel_envs=11,
    )
    assert torch.allclose(res.cand_q, res_chunked.cand_q, rtol=1e-5, atol=1e-3)
    assert torch.allclose(res.best_action, res_chunked.best_action, rtol=1e-5, atol=1e-5)

    # Verify value_head tail bootstrapping adds exact bootstrap_weight * gamma^H * v_tail on surviving branches
    vh = _MockValueHead(const_val=10.0)
    cfg_boot = SearchConfig(
        n_candidates=16,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=48,
        gamma=0.985,
        delta_scale=0.30,
        n_belief_worlds=2,
        bootstrap_weight=0.5,
        tie_rel_tol=0.01,
        tie_abs_tol=0.05,
        use_bf16=False,
    )
    res_boot = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg_boot,
        unpaired_obs=False,
        search_seed=1234,
        value_head=vh,
    )
    assert vh.calls > 0
    expected_tail = 0.5 * (0.985 ** 48) * 10.0
    surv_mask = res_boot.cand_survived
    if bool(surv_mask.any().item()):
        assert float((res_boot.cand_tail_value[surv_mask] - expected_tail).abs().max().item()) < 1e-4
    # target_value includes full gamma^H * raw_tail_value on surviving best branch
    best_surv = res_boot.cand_survived[torch.arange(4), res_boot.best_idx]
    if bool(best_surv.any().item()):
        expected_tv = (
            res_boot.cand_rollout_cost[torch.arange(4), res_boot.best_idx]
            + (0.985 ** 48) * 10.0
        )
        assert torch.allclose(res_boot.target_value[best_surv], expected_tv[best_surv], rtol=1e-6, atol=1e-3)

    # Verify n_mc_noise=2 multi-draw MC averaging runs cleanly and produces finite normalized outputs
    cfg_mc2 = SearchConfig(
        n_candidates=10,
        cem_rounds=1,
        macro_len=3,
        horizon_ticks=16,
        n_belief_worlds=1,
        n_mc_noise=2,
        use_bf16=False,
    )
    res_mc2 = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt, fork_tick=fork_tick, cfg=cfg_mc2, search_seed=1235
    )
    assert torch.isfinite(res_mc2.cand_q).all()
    assert float((res_mc2.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


# ==============================================================================
# Test 4: CEM 2-Round, Elite Reuse, Both Backbones, Wired & Mechanistic Batches
# ==============================================================================
@pytest.mark.parametrize(
    ("temporal_mode", "pair_mem_mode"),
    [
        ("gru_ms", "fixed_stats"),
        ("gated_linear", "learned_gated"),
    ],
)
def test_4a_cem_two_round_and_elite_reuse_both_backbones(
    temporal_mode: str,
    pair_mem_mode: str,
) -> None:
    pol = _make_tiny_policy(seed=404, temporal_mode=temporal_mode, pair_mem_mode=pair_mem_mode)
    batch = build_dev_diag_batch("dev-linear-12x5", n_units=2, device="cpu")
    fork_tick = 48
    st, obs_st, m5_st, prev_req, prior, dt, pref_a, pref_y, pref_v = _warmup_episode(
        pol, batch, fork_tick, unpaired_obs=False, calm=False
    )

    cfg_r1 = SearchConfig(
        n_candidates=12,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        delta_scale=0.30,
        n_belief_worlds=1,
        use_bf16=False,
    )
    cfg_r2 = SearchConfig(
        n_candidates=12,
        cem_rounds=2,
        macro_len=4,
        horizon_ticks=24,
        delta_scale=0.30,
        n_belief_worlds=1,
        use_bf16=False,
    )
    res_r1 = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt, fork_tick=fork_tick, cfg=cfg_r1, search_seed=515
    )
    res_r2 = search_at_fork(
        pol, batch, st, obs_st, m5_st, prev_req, prior, dt, fork_tick=fork_tick, cfg=cfg_r2, search_seed=515
    )
    assert res_r2.stats["cem_rounds"] == 2.0
    assert res_r2.cand_kinds[:3] == ("original", "hold", "cem_best")
    # CEM round 2 MUST be monotonically non-worse than round 1 on the same causal eval batch!
    assert bool((res_r2.best_q <= res_r1.best_q + 1e-4).all().item()), (
        f"CEM round 2 regressed: r1={res_r1.best_q.tolist()}, r2={res_r2.best_q.tolist()}"
    )

    # Advance 1 tick and pass res_r2.elite_macro as elite_macro_prev -> verify elite_reuse slot!
    res_next = search_at_fork(
        pol,
        batch,
        st,
        obs_st,
        m5_st,
        prev_req,
        prior,
        dt,
        fork_tick=fork_tick,
        cfg=cfg_r1,
        elite_macro_prev=res_r2.elite_macro,
        search_seed=516,
    )
    assert res_next.cand_kinds[8] == "elite_reuse"
    assert torch.isfinite(res_next.cand_q).all()
    assert float((res_next.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


def test_4b_wired_and_mechanistic_batches() -> None:
    pol_gru = _make_tiny_policy(seed=505, temporal_mode="gru_ms", pair_mem_mode="fixed_stats")
    pol_glr = _make_tiny_policy(seed=506, temporal_mode="gated_linear", pair_mem_mode="learned_gated")

    # 1. Wired normal batch (direct_actuator, built_in_sp, outer_pi_sp, mixed)
    batch_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_units=4, device="cpu")
    fork_w = 16
    st_w, obs_w, m5_w, req_w, prior_w, dt_w, pa_w, py_w, pv_w = _warmup_episode(
        pol_gru, batch_wired, fork_w, unpaired_obs=False, calm=False
    )
    cfg_w = SearchConfig(
        n_candidates=10,
        cem_rounds=2,
        macro_len=3,
        horizon_ticks=20,
        n_belief_worlds=2,
        use_bf16=False,
    )
    res_w = search_at_fork(
        pol_gru,
        batch_wired,
        st_w,
        obs_w,
        m5_w,
        req_w,
        prior_w,
        dt_w,
        fork_tick=fork_w,
        cfg=cfg_w,
        unpaired_obs=False,
        search_seed=601,
        prefix_exec_actions=pa_w,
        prefix_true_obs_y=py_w,
        prefix_valid_cv=pv_w,
    )
    assert res_w.cand_q.shape == (4, 10)
    assert torch.isfinite(res_w.cand_q).all()
    assert torch.isfinite(res_w.cand_weights).all()
    assert float((res_w.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # 2. Mechanistic ODE/DAE batch (dev-mech-train6): must hit W=1 zero-overhead fast path cleanly!
    batch_mech = build_dev_diag_batch("dev-mech-train6", n_units=2, device="cpu")
    fork_m = 10
    st_m, obs_m, m5_m, req_m, prior_m, dt_m, pa_m, py_m, pv_m = _warmup_episode(
        pol_glr, batch_mech, fork_m, unpaired_obs=True, calm=False
    )
    cfg_m = SearchConfig(
        n_candidates=10,
        cem_rounds=2,
        macro_len=3,
        horizon_ticks=16,
        n_belief_worlds=3,  # requests 3 worlds, but mechanistic batch must cleanly return W=1!
        use_bf16=False,
    )
    res_m = search_at_fork(
        pol_glr,
        batch_mech,
        st_m,
        obs_m,
        m5_m,
        req_m,
        prior_m,
        dt_m,
        fork_tick=fork_m,
        cfg=cfg_m,
        unpaired_obs=True,
        search_seed=602,
        prefix_exec_actions=pa_m,
        prefix_true_obs_y=py_m,
        prefix_valid_cv=pv_m,
    )
    assert res_m.belief_weights.shape == (2, 1)
    assert float((res_m.belief_weights - 1.0).abs().max().item()) == 0.0
    assert float(res_m.belief_entropy.abs().max().item()) == 0.0
    assert res_m.cand_q.shape == (2, 10)
    assert torch.isfinite(res_m.cand_q).all()
    assert float((res_m.cand_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5


def test_5_pure_noise_tie_gate_zero_confidence() -> None:
    """Verify pure noise ties produce exact sample_confidence == 0.0 (never train student on noise!)."""
    pol = _make_tiny_policy(seed=707)
    batch = PR.build(
        2,
        seed=7070,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=1,
        quiet=True,
    )
    st = hflash_reset(batch, calm=True)
    # Huge tie_abs_tol guarantees no candidate can beat orig beyond tolerance
    cfg_tie = SearchConfig(
        n_candidates=8,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=12,
        n_belief_worlds=1,
        tie_rel_tol=1.0,
        tie_abs_tol=1e6,
        use_bf16=False,
    )
    res = search_at_fork(pol, batch, st, fork_tick=0, cfg=cfg_tie, search_seed=707, calm=True)
    assert bool((res.best_idx == 0).all().item())
    assert float(res.sample_confidence.abs().max().item()) == 0.0
    assert float((res.cand_weights[:, 0] - 1.0).abs().max().item()) == 0.0
    assert float(res.cand_weights[:, 1:].abs().max().item()) == 0.0


def test_6_partial_unknown_prior_respects_mv_perm() -> None:
    """Verify sister-world K flipping unpermutes public unknown-MV indices accurately under mv_perm."""
    batch = PR.build(
        2,
        seed=8080,
        dims=(12, 5, 2, 2),
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        nseg=1,
        permute_slots=True,
        quiet=True,
    )
    assert batch.mv_perm is not None
    st = hflash_reset(batch, calm=True)
    obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
    prior_full = build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu")
    # Blank out ONLY public MV slot 0 on unit 0, leaving all other MVs on unit 0 and ALL MVs on unit 1 known!
    prior_partial = prior_full.clone()
    prior_partial[0, :, 0, 1] = 0.0
    prior_partial[0, :, 0, 2] = 0.0

    sis_b, _sis_st, bw, ent = build_belief_sister_worlds(
        batch,
        st,
        fork_tick=0,
        prior=prior_partial,
        unpaired_obs=False,
        n_worlds=2,
    )
    # Unit 0 has 1 unknown MV -> uniform 0.5/0.5; Unit 1 has all priors known -> deterministic [1.0, 0.0]!
    assert float((bw[0] - 0.5).abs().max().item()) < 1e-5
    assert float((bw[1] - torch.tensor([1.0, 0.0])).abs().max().item()) < 1e-5
    assert float(ent[1].item()) < 1e-5

    k_s, k_e, k_sh = sis_b.lay["K"]
    K_bw = sis_b.P[:, 0, k_s:k_e].view(2, 2, *k_sh)  # (B=2, W=2, ncv, nu)
    canon_mv0 = int(batch.mv_perm[0, 0].item()) if batch.mv_perm.ndim == 2 else int(batch.mv_perm[0].item())
    # On unit 0: ONLY canonical column `canon_mv0` is flipped in world 1!
    assert float((K_bw[0, 1, :, canon_mv0] + K_bw[0, 0, :, canon_mv0]).abs().max().item()) < 1e-6
    for j in range(5):
        if j != canon_mv0:
            assert float((K_bw[0, 1, :, j] - K_bw[0, 0, :, j]).abs().max().item()) == 0.0
    # On unit 1: ALL columns unchanged!
    assert float((K_bw[1, 1] - K_bw[1, 0]).abs().max().item()) == 0.0


def test_7_inflight_pad_depth_by_one_and_wired_belief_reanalyze_regression() -> None:
    """Regression for G4 step-10 crash: InFlightQueue.pad_depth(depth + 1) used to pad by 2."""
    from hflash.wiring import InFlightQueue, WiringSimState, concat_wiring_states

    # 1. Exact depth increment by +1 across depths 2..5 (InFlightQueue.empty clamps >= 2)
    for d in (2, 3, 4, 5):
        q = InFlightQueue.empty(2, d, 3, device=torch.device("cpu"), dtype=torch.float32)
        q.valid[:, 0, 0] = True
        q.value[:, 0, 0] = 0.42
        qp = q.pad_depth(d + 1)
        assert qp.depth == d + 1, f"Expected depth {d + 1}, got {qp.depth}"
        assert bool(qp.valid[:, 0, 0].all().item())
        assert not bool(qp.valid[:, -1, :].any().item())
        assert float((qp.value[:, 0, 0] - 0.42).abs().max().item()) == 0.0

    # 2. WiringSimState.where & concat_wiring_states with mismatched depths (5 vs 4)
    batch_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_units=2, device="cpu")
    st_a = hflash_reset(batch_wired, calm=True)
    st_b = hflash_reset(batch_wired, calm=True)
    assert st_a.wiring_state is not None and st_b.wiring_state is not None
    base_d = st_a.wiring_state.in_flight.depth
    st_a.wiring_state.in_flight = st_a.wiring_state.in_flight.pad_depth(base_d + 1)
    assert st_a.wiring_state.in_flight.depth == base_d + 1
    assert st_b.wiring_state.in_flight.depth == base_d

    mask = torch.tensor([True, False], dtype=torch.bool)
    merged = WiringSimState.where(mask, st_a.wiring_state, st_b.wiring_state)
    assert merged.in_flight.depth == base_d + 1
    cat_ws = concat_wiring_states([st_a.wiring_state, st_b.wiring_state])
    assert cat_ws.in_flight.depth == base_d + 1

    # 3. Wired build_belief_sister_worlds when sim_state has depth = replayed_depth + 1
    pol = _make_tiny_policy(seed=909, temporal_mode="gated_linear", pair_mem_mode="learned_gated")
    st_w, obs_w, m5_w, req_w, prior_w, dt_w, pa_w, py_w, pv_w = _warmup_episode(
        pol, batch_wired, 16, unpaired_obs=False, calm=False
    )
    assert st_w.wiring_state is not None
    st_w.wiring_state.in_flight = st_w.wiring_state.in_flight.pad_depth(st_w.wiring_state.in_flight.depth + 1)
    sis_b, sis_st, bw, ent = build_belief_sister_worlds(
        batch_wired,
        st_w,
        fork_tick=16,
        prior=prior_w,
        unpaired_obs=False,
        n_worlds=2,
        prefix_exec_actions=pa_w,
        prefix_true_obs_y=py_w,
        prefix_valid_cv=pv_w,
        search_seed=919,
    )
    assert sis_st.wiring_state is not None
    assert sis_st.wiring_state.in_flight.depth == st_w.wiring_state.in_flight.depth
    assert torch.isfinite(bw).all() and torch.isfinite(ent).all()


# ==============================================================================
# Test 8: Scale-Invariant Confidence, Calm Anchor, Noise Tie & Vectorized Parity
# ==============================================================================
def test_8_scale_invariant_confidence_calm_anchor_and_vectorized_parity() -> None:
    """Verify delicate low-cost plants match high-cost plants in confidence & vectorized parity holds."""
    from aio.m5_search.fork_search import _compute_weights_and_confidence, _lexicographic_order

    # 5 synthetic units covering:
    #   u=0: delicate low-cost plant (`orig_q=0.13 -> best_q=0.01`, -92.3% via Hold)
    #   u=1: high-cost linear plant (`orig_q=1000.0 -> best_q=80.0`, -92.0%)
    #   u=2: calm-Hold confirmation (`orig_q=0.02`, moving hurts -> `med_other=0.25`)
    #   u=3: pure zero-signal noise tie (`orig_q=0.10`, all cands within tie_abs_tol=0.05)
    #   u=4: survival rescue (`orig` tripped, cands 1..3 survived)
    K = 8
    cand_q = torch.tensor(
        [
            [0.13, 0.01, 0.04, 0.06, 0.08, 0.10, 0.20, 0.35],
            [1000.0, 80.0, 310.0, 460.0, 620.0, 770.0, 1500.0, 2600.0],
            [0.02, 0.02, 0.18, 0.22, 0.25, 0.28, 0.30, 0.40],
            [0.10, 0.095, 0.102, 0.104, 0.105, 0.108, 0.110, 0.115],
            [1.0e6, 0.20, 0.25, 0.40, 1.0e6, 1.0e6, 1.0e6, 1.0e6],
        ],
        dtype=torch.float64,
    )
    cand_surv = torch.tensor(
        [
            [True] * K,
            [True] * K,
            [True] * K,
            [True] * K,
            [False, True, True, True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    surv_prob = cand_surv.to(torch.float64)
    cand_sticks = torch.where(cand_surv, torch.full((5, K), 48, dtype=torch.long), torch.full((5, K), 5, dtype=torch.long))

    order_final = _lexicographic_order(cand_q, cand_surv, surv_prob, cand_sticks)
    raw_best_idx = order_final[:, 0]
    ar_b = torch.arange(5, dtype=torch.long)
    orig_q = cand_q[:, 0]
    raw_best_q = cand_q[ar_b, raw_best_idx]
    any_surv = cand_surv.any(dim=1)
    best_surv_tier_mask = torch.where(any_surv[:, None], cand_surv, torch.ones_like(cand_surv))
    orig_in_best_tier = best_surv_tier_mask[:, 0]

    cost_scale = torch.maximum(orig_q.abs(), raw_best_q.abs()).clamp_min(1e-12)
    tie_thresh = torch.maximum(torch.full_like(cost_scale, 0.05), 0.01 * cost_scale)
    beat_by_cost = (orig_q - raw_best_q) > tie_thresh
    genuine_improve = (raw_best_idx != 0) & ((~orig_in_best_tier) | beat_by_cost)
    best_idx = torch.where(genuine_improve, raw_best_idx, torch.where(orig_in_best_tier, torch.zeros_like(raw_best_idx), raw_best_idx))
    best_q = cand_q[ar_b, best_idx]

    w, conf = _compute_weights_and_confidence(
        cand_q,
        cand_surv,
        best_surv_tier_mask,
        order_final,
        best_idx,
        orig_q,
        best_q,
        tie_thresh,
        genuine_improve,
        beta=12.0,
        top_k_cap=3,
        orig_scale_floor=0.05,
    )

    # (a) Delicate low-cost plant (`0.13 -> 0.01`, -92%) gets high sample_confidence > 0.70, matching 1000 -> 80!
    assert float(conf[0].item()) > 0.70, f"Delicate plant confidence crushed: {conf[0].item()}"
    assert math.isclose(float(conf[0].item()), 0.12 / 0.13, rel_tol=1e-6)
    assert math.isclose(float(conf[1].item()), 920.0 / 1000.0, rel_tol=1e-6)
    assert abs(float(conf[0].item()) - float(conf[1].item())) < 0.01
    # Top-k=3 capping enforced strictly (at most 3 nonzero weights, exact sum == 1.0, sharp concentration on best!)
    assert int((w[0] > 0.0).sum().item()) == 3
    assert int((w[1] > 0.0).sum().item()) == 3
    assert float(w[0, 1].item()) > 0.90
    assert float(w[1, 1].item()) > 0.90

    # (b) Calm-Hold confirmation (`0.02 -> med 0.25`) gets strong confirmation in [0.40, 0.60], NOT crushed by 1.0!
    assert 0.40 <= float(conf[2].item()) <= 0.60, f"Calm-Hold anchor crushed: {conf[2].item()}"
    assert float(w[2, 0].item()) == 1.0

    # (c) Pure noise tie gets EXACT sample_confidence == 0.0!
    assert float(conf[3].item()) == 0.0
    assert float(w[3, 0].item()) == 1.0

    # (d) Survival rescue gets exact sample_confidence == 1.0 and zero weight on tripped candidates!
    assert float(conf[4].item()) == 1.0
    assert float(w[4, ~cand_surv[4]].abs().max().item()) == 0.0
    assert float((w.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12


# ==============================================================================
# Test 9: Surgical Fine-Scale Candidates Preserve All Structured Anchors
# ==============================================================================
@pytest.mark.parametrize("persistent_shift", [True, False])
@pytest.mark.parametrize("n_candidates", [16, 24])
def test_9_surgical_fine_scale_candidates_preserve_anchors(
    persistent_shift: bool,
    n_candidates: int,
) -> None:
    """Verify K>=16 includes surgical fine-scale shifts (`~0.25 * delta`) without moving slots 0..8."""
    b, nmv = 3, 5
    batch = PR.build(b, seed=9091, dims=(12, nmv, 2, 2), family="standard_v2", device="cpu", quiet=True)
    st = hflash_reset(batch, calm=True)
    obs = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
    prior = build_prior_v2_from_public_obs(obs, is_paired=True, device="cpu", unbatched=False)
    obs_st = init_obs_v2_state(b, 12, nmv, device="cpu", dtype=torch.float32)
    obs_v2, _ = build_obs_v2_from_public_obs(obs, mv_req=torch.zeros((b, nmv)), state=obs_st, units="normalized", device="cpu")
    a_orig = torch.zeros((b, nmv), dtype=torch.float32)
    auth_mask, a_orig_c = compute_public_write_auth_and_clip(obs, a_orig, device="cpu", unbatched=False)

    cfg = SearchConfig(
        n_candidates=n_candidates,
        macro_len=4,
        delta_scale=0.35,
        persistent_shift=persistent_shift,
        use_bf16=False,
    )
    elite_prev = torch.full((b, 4, nmv), 0.11, dtype=torch.float32)
    cand_macro, cand_exec_len, cand_kinds = propose_structured_candidates(
        a_orig=a_orig_c,
        obs_fork=obs,
        obs_v2_fork=obs_v2,
        prior=prior,
        auth_mask=auth_mask,
        cfg=cfg,
        elite_macro_prev=elite_prev,
        search_seed=42,
        fork_tick=12,
    )

    assert cand_macro.shape == (b, n_candidates, 4, nmv)
    assert cand_exec_len.shape == (b, n_candidates)
    assert len(cand_kinds) == n_candidates
    # Exact canonical anchor slots 0, 1, 2, 3, 7, 8 preserved!
    assert cand_kinds[0] == "original"
    assert cand_kinds[1] == "hold"
    assert cand_kinds[2] == "decel"
    assert cand_kinds[3] == "feasible_inward"
    assert cand_kinds[7] == "small_probe"
    assert cand_kinds[8] == "elite_reuse"

    # Non-anchor candidates (slots 9..K-1) must include surgical fine moves (`<= 0.12` L-inf shift)
    # alongside wider moves (`>= 0.20`) so delicate plants & linear rescue plants are BOTH covered!
    diffs_t0 = (cand_macro[:, 9:, 0, :] - a_orig_c[:, None, :]).abs().amax(dim=-1)  # (B, K-9)
    has_fine = (diffs_t0 > 1e-4) & (diffs_t0 <= 0.12)
    has_wide = diffs_t0 >= 0.20
    assert bool(has_fine.any(dim=1).all().item()), f"Missing surgical fine-scale candidate: {diffs_t0}"
    assert bool(has_wide.any(dim=1).all().item()), f"Missing full-scale rescue candidate: {diffs_t0}"

    if persistent_shift:
        assert "prior_shift_fine_neg" in cand_kinds
        assert "coord_fine_pos" in cand_kinds and "coord_fine_neg" in cand_kinds
        assert "coord_pos" in cand_kinds and "coord_neg" in cand_kinds
        if n_candidates >= 18:
            assert "prior_shift_0p08" in cand_kinds



