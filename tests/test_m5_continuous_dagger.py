"""Tests for Long-Horizon Continuous Multi-Segment Streaming Rollout & Side-Branch DAgger.

Verifies:
  1. Bit-exact continuous multi-segment parity (unwired + wired `SimState` / `WiringSimState` /
     `ObsV2State` / `M5State` across CPU-parked streaming segments vs one continuous rollout).
  2. Exact `init_m5_state` long-horizon replay parity (`< 1e-5` FP32 across `forward_items_with_prefix_grad`,
     `_compute_ema_mu_at_fork`, and `reconstruct_m5_states_for_items` in both `gated_linear`+`learned_gated`
     and `gru_ms`+`fixed_stats` modes, vs divergence under zero-init).
  3. Pure-student side-branch DAgger contract on `seg_idx >= 1` (`late_segment_guided_prob = 0.0`:
     fork search populates replay items while trajectory executes 100% unmodified student actions).
  4. Zero future leakage on late segments (`fork_tick = 240`, mutating post-fork SP/P/faults/seed
     produces exact `0.000` diff in real `search_at_fork` outputs) + 768+ horizon event coverage.
  5. End-to-end multi-segment smoke test (`stream_segments=3, stream_pool_size=2, episode_steps=32`)
     covering `seg 0 -> seg 1 -> seg 2 -> reset -> seg 0`, linear/wired/mech/blind domains,
     periodic Reanalyze, `metrics.jsonl` telemetry, CLI parsing, and lightweight checkpoint resume.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Union

import pytest
import torch

from aio.m4.core_v5 import M5Config, M5Policy, M5State
from aio.m4.m5_controller import (
    build_prior_v2_from_public_obs,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
)
from aio.m4.obs_v2 import (
    OBS_CONTRACT_V2_VERSION,
    ObsV2State,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    init_obs_v2_state,
)
from aio.m4.temporal_v5 import LearnedPairState
from aio.m5_search.engine import (
    M5SearchDistillEngine,
    SearchDistillConfig,
    SearchTicket,
    _compute_ema_mu_at_fork,
    _episode_control_horizon,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.fork_search import ForkSearchResult, SearchConfig, search_at_fork
from aio.m5_search.replay_reanalyze import (
    SearchReplayItem,
    forward_items_with_prefix_grad,
    m5_state_to_cpu,
    obs_v2_step_to_cpu,
    prepare_obs_prefix_groups,
    reconstruct_m5_states_for_items,
    select_m5_state_unit_cpu,
    select_obs_v2_step,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.step import reset as hflash_reset
from hflash.core.step import step as hflash_step
from hflash.core.types import FaultSpec, ProcessBatch, SimState
from hflash.plants import prior as PR
from hflash.wiring import WiringSimState


# ==============================================================================
# Helpers: Recursive Bit-Exact & Numeric Comparisons + Memory Measurement
# ==============================================================================
def _assert_nested_equal(va: Any, vb: Any, *, path: str) -> None:
    if va is None or vb is None:
        assert va is None and vb is None, f"{path} None mismatch: {va is None} vs {vb is None}"
    elif isinstance(va, torch.Tensor):
        assert isinstance(vb, torch.Tensor), f"{path} type mismatch: Tensor vs {type(vb).__name__}"
        assert torch.equal(va.cpu(), vb.cpu()), (
            f"{path} mismatch: max_abs={float((va.float().cpu() - vb.float().cpu()).abs().max().item()):.3e}"
        )
    elif hasattr(va, "__dataclass_fields__"):
        assert type(va) is type(vb), f"{path} dataclass mismatch: {type(va).__name__} vs {type(vb).__name__}"
        for f in fields(va):
            _assert_nested_equal(getattr(va, f.name), getattr(vb, f.name), path=f"{path}.{f.name}")
    elif isinstance(va, (list, tuple)):
        assert len(va) == len(vb), f"{path} length mismatch: {len(va)} vs {len(vb)}"
        for i, (xa, xb) in enumerate(zip(va, vb)):
            _assert_nested_equal(xa, xb, path=f"{path}[{i}]")
    else:
        assert va == vb, f"{path} value mismatch: {va!r} != {vb!r}"


def _assert_sim_states_equal(a: SimState, b: SimState, *, label: str = "SimState") -> None:
    for f in fields(SimState):
        _assert_nested_equal(getattr(a, f.name), getattr(b, f.name), path=f"{label}.{f.name}")
    _assert_nested_equal(a.wiring_state, b.wiring_state, path=f"{label}.wiring_state")


def _assert_obs_states_equal(a: ObsV2State, b: ObsV2State, *, label: str = "ObsV2State") -> None:
    for f in fields(ObsV2State):
        va = getattr(a, f.name)
        vb = getattr(b, f.name)
        assert torch.equal(va.cpu(), vb.cpu()), (
            f"{label}.{f.name} mismatch: max_abs="
            f"{float((va.float().cpu() - vb.float().cpu()).abs().max().item()):.3e}"
        )


def _m5_state_max_abs_diff(a: M5State, b: M5State) -> tuple[float, str]:
    assert int(a.tick) == int(b.tick), f"M5State.tick mismatch: {a.tick} != {b.tick}"
    assert bool(a.has_ctx) == bool(b.has_ctx), f"M5State.has_ctx mismatch: {a.has_ctx} != {b.has_ctx}"
    worst = 0.0
    worst_name = "none"
    for f in fields(M5State):
        if f.name in ("tick", "has_ctx", "cached_edge_proj", "pair_state_stale"):
            continue
        va = getattr(a, f.name)
        vb = getattr(b, f.name)
        if va is None or vb is None:
            assert va is None and vb is None, f"M5State.{f.name} None mismatch"
            continue
        if isinstance(va, LearnedPairState):
            assert isinstance(vb, LearnedPairState)
            for idx_t, (ta, tb) in enumerate(zip(va.to_tuple(), vb.to_tuple())):
                if ta.numel() == 0 and tb.numel() == 0:
                    continue
                d = float((ta.detach().cpu().float() - tb.detach().cpu().float()).abs().max().item())
                if d > worst:
                    worst = d
                    worst_name = f"learned_pair_state[{idx_t}]"
        elif isinstance(va, torch.Tensor):
            if va.numel() == 0 and vb.numel() == 0:
                continue
            d = float((va.detach().cpu().float() - vb.detach().cpu().float()).abs().max().item())
            if d > worst:
                worst = d
                worst_name = f.name
    return worst, worst_name


def _assert_m5_states_equal(a: M5State, b: M5State, *, label: str = "M5State") -> None:
    diff, fname = _m5_state_max_abs_diff(a, b)
    assert diff == 0.0, f"{label}.{fname} not bit-exact: max_abs={diff:.3e}"


def _assert_all_tensors_on_cpu(obj: Any, path: str = "slot") -> None:
    if isinstance(obj, torch.Tensor):
        assert obj.device.type == "cpu", f"{path} tensor left on {obj.device} instead of CPU!"
    elif isinstance(obj, (list, tuple)):
        for idx, x in enumerate(obj):
            _assert_all_tensors_on_cpu(x, f"{path}[{idx}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_tensors_on_cpu(v, f"{path}[{k!r}]")
    elif hasattr(obj, "__dataclass_fields__"):
        for f in fields(obj):
            _assert_all_tensors_on_cpu(getattr(obj, f.name), f"{path}.{f.name}")
        if isinstance(obj, SimState) and obj.wiring_state is not None:
            _assert_all_tensors_on_cpu(obj.wiring_state, f"{path}.wiring_state")


def _tensor_nbytes(obj: Any, seen: Optional[set[int]] = None) -> int:
    if seen is None:
        seen = set()
    if isinstance(obj, torch.Tensor):
        key = (obj.data_ptr(), obj.numel(), obj.element_size())
        h = hash(key)
        if h in seen:
            return 0
        seen.add(h)
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_nbytes(x, seen) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v, seen) for v in obj.values())
    if hasattr(obj, "__dataclass_fields__"):
        tot = sum(_tensor_nbytes(getattr(obj, f.name), seen) for f in fields(obj))
        if isinstance(obj, SimState) and obj.wiring_state is not None:
            tot += _tensor_nbytes(obj.wiring_state, seen)
        return tot
    return 0


def _make_nontrivial_policy(
    *,
    temporal_mode: str = "gated_linear",
    pair_mem_mode: str = "learned_gated",
    window: int = 32,
    patch: int = 8,
    refresh: int = 8,
    seed: int = 1234,
) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(
        size="tiny",
        window=window,
        patch=patch,
        refresh=refresh,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,  # type: ignore[arg-type]
        pair_mem_mode=pair_mem_mode,  # type: ignore[arg-type]
    )
    pol = M5Policy(cfg).eval()
    # Ensure action heads have rich non-zero magnitude so recurrent state differences show clearly in mu!
    with torch.no_grad():
        torch.nn.init.normal_(pol.mu_head.weight, mean=0.0, std=0.25)
        if pol.mu_head.bias is not None:
            torch.nn.init.normal_(pol.mu_head.bias, mean=0.0, std=0.05)
        torch.nn.init.normal_(pol.act_init_head.weight, mean=0.0, std=0.25)
    return pol


# ==============================================================================
# Test 1: Bit-Exact Continuous Multi-Segment Parity (Unwired & Wired)
# ==============================================================================
@pytest.mark.parametrize("use_work_order", [False, True])
def test_bit_exact_continuous_multi_segment_parity(tmp_path: Path, use_work_order: bool) -> None:
    """Advancing 2 segments x 32 ticks via streaming pool matches 1 continuous 64-tick rollout bit-for-bit."""
    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=16,
        prehistory_mode="prbs",
        quiet=False,
        use_work_order=use_work_order,
        batch_size=3,
        env_seed=12_100_001 + (10 if use_work_order else 0),
        wo_seed=12_200_001 + (10 if use_work_order else 0),
        search_seed=12_300_001,
    )

    batch0, state0, wo_meta0 = build_batch_for_search_ticket(tkt, steps=160, device="cpu")
    batch_a, state_a = copy.deepcopy(batch0), state0.clone()
    batch_b, state_b = copy.deepcopy(batch0), state0.clone()

    base_cfg_kw: dict[str, Any] = dict(
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        batch_size=3,
        max_prehistory=16,
        max_prefix_len=32,
        n_candidates=4,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=2,
        n_belief_worlds=2,
        guided_rollout_prob=0.0,
        late_segment_guided_prob=0.0,
        reanalyze_store_frac=0.0,
        safe_init_gain=0.0,
        device="cpu",
        seed=8101,
    )

    cfg_stream = SearchDistillConfig(
        out_dir=str(tmp_path / f"stream_{use_work_order}"),
        episode_steps=32,
        stream_segments=2,
        stream_pool_size=1,
        **base_cfg_kw,
    )
    cfg_cont = SearchDistillConfig(
        out_dir=str(tmp_path / f"cont_{use_work_order}"),
        episode_steps=64,
        stream_segments=1,
        stream_pool_size=1,
        **base_cfg_kw,
    )

    eng_stream = M5SearchDistillEngine(cfg_stream)
    eng_cont = M5SearchDistillEngine(cfg_cont)
    # Use identical non-trivial weights on both engines so actions drive rich dynamics
    rich_pol = _make_nontrivial_policy(window=32, patch=8, refresh=8, seed=8101)
    eng_stream.wrapper.policy.load_state_dict(rich_pol.state_dict(), strict=True)
    eng_cont.wrapper.policy.load_state_dict(rich_pol.state_dict(), strict=True)

    # Engine A: Segment 0 (ticks 16..47) -> parks on CPU
    col_s0 = eng_stream.collect_search_step(0, ticket=tkt, batch_override=(batch_a, state_a, copy.deepcopy(wo_meta0)))
    assert col_s0["seg_idx"] == 0
    assert col_s0["pure_student_rollout"] is True
    assert eng_stream._stream_pool[0] is not None
    parked = eng_stream._stream_pool[0]
    assert parked.seg_idx == 1
    assert parked.k_offset == 16 + 32
    assert parked.m5_state.cached_edge_proj is None
    _assert_all_tensors_on_cpu(parked)

    # Engine A: Segment 1 (ticks 48..79) -> finishes and unparks
    col_s1 = eng_stream.collect_search_step(1, return_end_state=True)
    assert col_s1["seg_idx"] == 1
    assert col_s1["pure_student_rollout"] is True
    assert col_s1["mean_fork_tick"] >= 48.0
    assert eng_stream._stream_pool[0] is None

    # Engine B: Single continuous 64-tick rollout (ticks 16..79)
    col_cont = eng_cont.collect_search_step(
        0,
        ticket=tkt,
        batch_override=(batch_b, state_b, copy.deepcopy(wo_meta0)),
        return_end_state=True,
    )
    assert col_cont["seg_idx"] == 0

    _assert_sim_states_equal(col_s1["end_state"], col_cont["end_state"], label=f"SimState(wired={use_work_order})")
    _assert_obs_states_equal(
        col_s1["end_obs_state"], col_cont["end_obs_state"], label=f"ObsV2State(wired={use_work_order})"
    )
    _assert_m5_states_equal(
        col_s1["end_m5_state"], col_cont["end_m5_state"], label=f"M5State(wired={use_work_order})"
    )
    assert col_s1["end_m5_state"].tick == 16 + 64

    # Verify late-segment replay items captured exact non-None init_m5_state matching fork_tick - prefix_len
    late_items = [it for it in eng_stream.replay_buffer.items if it.fork_tick >= 48]
    assert len(late_items) > 0
    for it in late_items:
        assert it.prefix_len == 32
        assert it.init_m5_state is not None
        assert it.init_m5_state.tick == it.fork_tick - it.prefix_len
        assert it.init_m5_state.has_ctx is True
        assert it.init_m5_state.cached_edge_proj is None


# ==============================================================================
# Test 2: Exact `init_m5_state` Long-Horizon Replay Parity (`t = 250`)
# ==============================================================================
@pytest.mark.parametrize(
    "temporal_mode,pair_mem_mode",
    [
        ("gated_linear", "learned_gated"),
        ("gru_ms", "fixed_stats"),
    ],
)
def test_init_m5_state_long_horizon_replay_parity(temporal_mode: str, pair_mem_mode: str) -> None:
    """`forward_items_with_prefix_grad` with `init_m5_state` at t=250 matches 0..250 rollout to <1e-5."""
    policy = _make_nontrivial_policy(
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
        window=32,
        patch=8,
        refresh=8,
        seed=9011,
    )
    b = 3
    ncv, nmv = 12, 5
    max_prefix_len = 64
    t_fork = 250  # 250 - 64 = 186, non-aligned (186 % 8 == 2)!
    t_fork_aligned = 256  # 256 - 64 = 192, aligned (192 % 8 == 0)!
    t_total = t_fork_aligned + 1

    batch = PR.build(b, seed=12_400_001, dims=(ncv, nmv, 2, 2), family="standard_v2", nseg=8, episode_horizon=400)
    state = hflash_reset(batch, calm=False)
    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=False)
    prior_b = build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu", unbatched=False)
    dt_b = obs0["dt"].float().reshape(b)
    obs_state = init_obs_v2_state(b, ncv, nmv, device="cpu", dtype=torch.float32)
    m5_state = policy.init_state(b, ncv, nmv, device="cpu")
    prev_req = torch.zeros((b, nmv), dtype=torch.float32)

    obs_all: list[ObsV2Step] = []
    m5_before: dict[int, M5State] = {}
    mu_ref: dict[int, torch.Tensor] = {}
    m5_after_ref: dict[int, M5State] = {}

    with torch.no_grad():
        for k in range(t_total):
            obs = hflash_observe(batch, state, k, units="normalized", unpaired=False)
            obs_v2, obs_state = build_obs_v2_from_public_obs(
                obs, mv_req=prev_req, state=obs_state, units="normalized", device="cpu"
            )
            obs_all.append(obs_v2_step_to_cpu(obs_v2))
            if k in (t_fork - max_prefix_len, t_fork, t_fork_aligned - max_prefix_len, t_fork_aligned):
                m5_before[k] = m5_state_to_cpu(m5_state, clone=True)
            mu_k, _ls_k, m5_state = policy.step_act(obs_v2, prior_b, dt_b, m5_state)
            if k in (t_fork, t_fork_aligned):
                mu_ref[k] = mu_k.detach().float().clone()
                m5_after_ref[k] = m5_state_to_cpu(m5_state, clone=True)
            mu_f = mu_k.detach().float().clamp(-1.0, 1.0)
            _auth, clip_k = compute_public_write_auth_and_clip(obs, mu_f, device="cpu", unbatched=False)
            state, _ = hflash_step(batch, state, clip_k, k, guard_mode="adaptive_fast", calm=False, unpermute=True)
            prev_req = clip_k

    def _build_items(tf: int, *, use_init: bool) -> list[SearchReplayItem]:
        t0 = max(0, tf - max_prefix_len)
        items_out: list[SearchReplayItem] = []
        for u in range(b):
            pre_u = [select_obs_v2_step(obs_all[t], u, device="cpu") for t in range(t0, tf)]
            fk_u = select_obs_v2_step(obs_all[tf], u, device="cpu")
            init_u = select_m5_state_unit_cpu(m5_before[t0], u) if (use_init and t0 > 0) else None
            items_out.append(
                SearchReplayItem(
                    obs_prefix=pre_u,
                    obs_v2_at_fork=fk_u,
                    prefix_exec_actions=torch.zeros((0, nmv), dtype=torch.float32),
                    prefix_true_obs_y=torch.zeros((0, ncv), dtype=torch.float32),
                    prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
                    prior=prior_b[u].clone(),
                    dt=float(dt_b[u].item()),
                    auth_mask=torch.ones((nmv,), dtype=torch.bool),
                    cand_actions_t0=torch.zeros((2, nmv), dtype=torch.float32),
                    cand_weights=torch.tensor([0.5, 0.5], dtype=torch.float32),
                    sample_confidence=1.0,
                    target_value=0.0,
                    elite_macro=torch.zeros((2, nmv), dtype=torch.float32),
                    orig_q=1.0,
                    best_q=0.5,
                    improvement_over_orig=0.5,
                    init_m5_state=init_u,
                    fork_tick=tf,
                )
            )
        return items_out

    items_init_250 = _build_items(t_fork, use_init=True)
    items_zero_250 = _build_items(t_fork, use_init=False)
    items_init_256 = _build_items(t_fork_aligned, use_init=True)

    # 1. forward_items_with_prefix_grad exact parity at t = 250 (non-aligned init tick 186!)
    prep_250 = prepare_obs_prefix_groups(items_init_250, device="cpu", refresh_cadence=policy.cfg.refresh)
    subs_init = forward_items_with_prefix_grad(
        policy, items_init_250, device="cpu", use_bf16=False, prefix_grad_len=16, prepared_groups=prep_250
    )
    assert len(subs_init) == 1
    idxs, mu_init_250, st_after_250, _obs_fk = subs_init[0]
    assert idxs == [0, 1, 2]
    max_mu_err = float((mu_init_250.detach() - mu_ref[t_fork]).abs().max().item())
    st_err, st_field = _m5_state_max_abs_diff(st_after_250, m5_after_ref[t_fork])
    assert max_mu_err < 1e-5, f"init_m5_state mu parity failed ({temporal_mode}/{pair_mem_mode}): {max_mu_err:.3e}"
    assert st_err < 1e-5, f"init_m5_state M5State.{st_field} parity failed: {st_err:.3e}"

    # Verify gradients flow cleanly through differentiable tail
    mu_init_250.pow(2).mean().backward()
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in policy.parameters())
    policy.zero_grad(set_to_none=True)

    # 2. _compute_ema_mu_at_fork exact parity using shared prepared_groups
    mu_ema_250 = _compute_ema_mu_at_fork(
        policy, items_init_250, device=torch.device("cpu"), use_bf16=False, prepared_groups=prep_250
    )
    assert float((mu_ema_250 - mu_ref[t_fork]).abs().max().item()) < 1e-5

    # 3. reconstruct_m5_states_for_items exact parity (used by Reanalyze!)
    rec_states = reconstruct_m5_states_for_items(policy, items_init_250, device="cpu", use_bf16=False)
    for u, st_u in enumerate(rec_states):
        ref_u = select_m5_state_unit_cpu(m5_before[t_fork], u)
        rec_err, rec_f = _m5_state_max_abs_diff(st_u, ref_u)
        assert rec_err < 1e-5, f"Reanalyze M5State.{rec_f} parity failed for unit {u}: {rec_err:.3e}"

    # 4. Zero-init diverges significantly from true continuous rollout!
    subs_zero = forward_items_with_prefix_grad(
        policy, items_zero_250, device="cpu", use_bf16=False, prefix_grad_len=16
    )
    mu_zero_250 = subs_zero[0][1].detach()
    zero_err = float((mu_zero_250 - mu_ref[t_fork]).abs().max().item())
    assert zero_err > max(1e-3, 100.0 * max_mu_err), (
        f"Expected zero-init to diverge from true t=250 state; zero_err={zero_err:.3e}, init_err={max_mu_err:.3e}"
    )

    # 5. Mixed batch (early zero-init item + non-aligned t=250 + aligned t=256) maintains < 1e-5 for EVERY item!
    early_item = SearchReplayItem(
        obs_prefix=[select_obs_v2_step(obs_all[t], 0, device="cpu") for t in range(0, 16)],
        obs_v2_at_fork=select_obs_v2_step(obs_all[16], 0, device="cpu"),
        prefix_exec_actions=torch.zeros((0, nmv), dtype=torch.float32),
        prefix_true_obs_y=torch.zeros((0, ncv), dtype=torch.float32),
        prefix_valid_cv=torch.zeros((0, ncv), dtype=torch.bool),
        prior=prior_b[0].clone(),
        dt=float(dt_b[0].item()),
        auth_mask=torch.ones((nmv,), dtype=torch.bool),
        cand_actions_t0=torch.zeros((2, nmv), dtype=torch.float32),
        cand_weights=torch.tensor([0.5, 0.5], dtype=torch.float32),
        sample_confidence=1.0,
        target_value=0.0,
        elite_macro=torch.zeros((2, nmv), dtype=torch.float32),
        orig_q=1.0,
        best_q=0.5,
        improvement_over_orig=0.5,
        init_m5_state=None,
        fork_tick=16,
    )
    mixed = [early_item, items_init_250[0], items_init_256[1], items_init_250[2]]
    prep_mix = prepare_obs_prefix_groups(mixed, device="cpu", refresh_cadence=policy.cfg.refresh)
    subs_mix = forward_items_with_prefix_grad(
        policy, mixed, device="cpu", use_bf16=False, prefix_grad_len=16, prepared_groups=prep_mix
    )
    mu_mix = torch.empty((len(mixed), nmv))
    for grp_idxs, grp_mu, _, _ in subs_mix:
        for loc_j, orig_i in enumerate(grp_idxs):
            mu_mix[orig_i] = grp_mu[loc_j].detach()
    assert float((mu_mix[1] - mu_ref[t_fork][0]).abs().max().item()) < 1e-5
    assert float((mu_mix[2] - mu_ref[t_fork_aligned][1]).abs().max().item()) < 1e-5
    assert float((mu_mix[3] - mu_ref[t_fork][2]).abs().max().item()) < 1e-5
    mu_ema_mix = _compute_ema_mu_at_fork(
        policy, mixed, device=torch.device("cpu"), use_bf16=False, prepared_groups=prep_mix
    )
    assert float((mu_ema_mix[1] - mu_ref[t_fork][0]).abs().max().item()) < 1e-5
    assert float((mu_ema_mix[2] - mu_ref[t_fork_aligned][1]).abs().max().item()) < 1e-5
    assert float((mu_ema_mix[3] - mu_ref[t_fork][2]).abs().max().item()) < 1e-5


# ==============================================================================
# Test 3: Pure-Student Side-Branch DAgger Contract on `seg_idx >= 1`
# ==============================================================================
def test_pure_student_side_branch_dagger_on_late_segments(tmp_path: Path) -> None:
    """With `late_segment_guided_prob=0.0`, seg>=1 executes 100% pure student while collecting fork search items."""
    def _extreme_search_fn(
        policy: M5Policy,
        batch: ProcessBatch,
        sim_state: SimState,
        *,
        fork_tick: int = 0,
        cfg: Optional[Any] = None,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any,
    ) -> ForkSearchResult:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        b, nmv = int(batch.n), int(batch.nmv)
        k = int(getattr(cfg, "n_candidates", 4)) if cfg is not None else 4
        l_mac = int(getattr(cfg, "macro_len", 2)) if cfg is not None else 2
        cand_t0 = torch.zeros((b, k, nmv), device=dev, dtype=torch.float32)
        cand_t0[:, 1, :] = 0.95  # Extreme search override that would massively perturb rollout if executed!
        cand_macro = cand_t0.unsqueeze(2).expand(b, k, l_mac, nmv).clone()
        cand_q = torch.full((b, k), 10.0, device=dev, dtype=torch.float32)
        cand_q[:, 1] = 2.0
        cand_w = torch.zeros((b, k), device=dev, dtype=torch.float32)
        cand_w[:, 1] = 1.0
        return ForkSearchResult(
            cand_actions_t0=cand_t0,
            cand_macro=cand_macro,
            cand_q=cand_q,
            cand_rollout_cost=cand_q,
            cand_tail_value=torch.zeros_like(cand_q),
            cand_survived=torch.ones((b, k), device=dev, dtype=torch.bool),
            cand_survival_ticks=torch.full((b, k), 8, device=dev, dtype=torch.long),
            cand_weights=cand_w,
            sample_confidence=torch.full((b,), 0.95, device=dev, dtype=torch.float32),
            best_idx=torch.ones((b,), device=dev, dtype=torch.long),
            best_action=cand_t0[:, 1].clone(),
            orig_q=cand_q[:, 0].clone(),
            best_q=cand_q[:, 1].clone(),
            improvement_over_orig=(cand_q[:, 0] - cand_q[:, 1]).clone(),
            target_value=cand_q[:, 1].clone(),
            elite_macro=cand_macro[:, 1].clone(),
            belief_weights=torch.ones((b, 1), device=dev, dtype=torch.float32),
            belief_entropy=torch.zeros((b,), device=dev, dtype=torch.float32),
            cand_kinds=tuple(["original", "winner"] + [f"c{i}" for i in range(2, k)]),
            stats={},
        )

    tkt = SearchTicket(
        iter_idx=0,
        domain="hflash_linear",
        domain_draw_idx=0,
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=8,
        prehistory_mode="prbs",
        quiet=False,
        use_work_order=False,
        batch_size=3,
        env_seed=12_500_001,
        wo_seed=12_500_002,
        search_seed=12_500_003,
    )
    batch0, state0, wo_meta0 = build_batch_for_search_ticket(tkt, steps=128, device="cpu")

    cfg_pure = SearchDistillConfig(
        out_dir=str(tmp_path / "pure_late"),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        batch_size=3,
        episode_steps=24,
        stream_segments=2,
        stream_pool_size=1,
        max_prehistory=8,
        max_prefix_len=24,
        n_candidates=4,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=3,
        guided_rollout_prob=1.0,       # Guided on seg 0
        late_segment_guided_prob=0.0,  # 100% pure student side-branch DAgger on seg >= 1!
        reanalyze_store_frac=0.0,
        device="cpu",
        seed=8201,
    )
    eng = M5SearchDistillEngine(cfg_pure, search_fn=_extreme_search_fn)
    pol = _make_nontrivial_policy(window=16, patch=4, refresh=4, seed=8201)
    eng.wrapper.policy.load_state_dict(pol.state_dict(), strict=True)

    # Seg 0: guided rollout
    col0 = eng.collect_search_step(0, ticket=tkt, batch_override=(copy.deepcopy(batch0), state0.clone(), dict(wo_meta0)))
    assert col0["seg_idx"] == 0
    assert col0["pure_student_rollout"] is False
    slot_boundary = copy.deepcopy(eng._stream_pool[0])
    assert slot_boundary is not None and slot_boundary.seg_idx == 1
    n_buf_after_s0 = len(eng.replay_buffer)

    # Seg 1: MUST execute 100% unmodified student policy while collecting extreme side-branch search targets!
    col1 = eng.collect_search_step(1, return_end_state=True)
    assert col1["seg_idx"] == 1
    assert col1["pure_student_rollout"] is True
    assert col1["n_forks_added"] > 0
    assert col1["late_improv_mean"] > 0.0
    assert len(eng.replay_buffer) > n_buf_after_s0
    late_items = eng.replay_buffer.items[n_buf_after_s0:]
    assert all(it.fork_tick >= 8 + 24 for it in late_items)
    assert all(torch.allclose(it.cand_actions_t0[1], torch.full((5,), 0.95)) for it in late_items)

    # Independent pure-student rollout from exact same boundary snapshot (ZERO fork search calls!)
    b_ref = copy.deepcopy(slot_boundary.batch)
    st_ref = slot_boundary.state.clone()
    obs_st_ref = copy.deepcopy(slot_boundary.obs_state)
    m5_ref = slot_boundary.m5_state.clone()
    prev_req_ref = slot_boundary.prev_req.clone()
    prior_ref = slot_boundary.prior_b.clone()
    dt_ref = slot_boundary.dt_b.clone()
    stopped_ref = slot_boundary.stopped.clone()
    pol_eval = eng.wrapper.policy.eval()
    with torch.no_grad():
        for ti in range(24):
            k_sim = slot_boundary.k_offset + ti
            obs_k = hflash_observe(b_ref, st_ref, k_sim, units="normalized", unpaired=False)
            obs_v2_k, obs_st_next = build_obs_v2_from_public_obs(
                obs_k, mv_req=prev_req_ref, state=obs_st_ref, units="normalized", device="cpu"
            )
            mu_k, _ls_k, m5_ref = pol_eval.step_act(obs_v2_k, prior_ref, dt_ref, m5_ref)
            cmd_k = torch.nan_to_num(mu_k.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
            alive_pre = (~stopped_ref).float()
            auth_k, clip_k = compute_public_write_auth_and_clip(obs_k, cmd_k, device="cpu", unbatched=False)
            exec_k = (cmd_k * auth_k.float()) * alive_pre[:, None]
            st_ref, out_k = hflash_step(b_ref, st_ref, exec_k, k_sim, guard_mode=cfg_pure.guard_mode, calm=False, unpermute=True)
            stopped_ref = stopped_ref | out_k.fail | (~torch.isfinite(out_k.loss)) | out_k.trip
            obs_st_ref = obs_st_next
            prev_req_ref = clip_k * alive_pre[:, None]

    # Exact bit-for-bit equality proves ZERO search override on seg_idx >= 1!
    _assert_sim_states_equal(col1["end_state"], st_ref, label="PureStudentLateSimState")
    _assert_obs_states_equal(col1["end_obs_state"], obs_st_ref, label="PureStudentLateObsState")
    _assert_m5_states_equal(col1["end_m5_state"], m5_ref, label="PureStudentLateM5State")

    # Counterfactual check: enabling late_segment_guided_prob=1.0 MUST steer the trajectory away from pure student
    cfg_guided_late = copy.deepcopy(cfg_pure)
    cfg_guided_late.out_dir = str(tmp_path / "guided_late")
    cfg_guided_late.late_segment_guided_prob = 1.0
    eng_g = M5SearchDistillEngine(cfg_guided_late, search_fn=_extreme_search_fn)
    eng_g.wrapper.policy.load_state_dict(pol.state_dict(), strict=True)
    eng_g._stream_pool[0] = copy.deepcopy(slot_boundary)
    col1_g = eng_g.collect_search_step(1, return_end_state=True)
    assert col1_g["pure_student_rollout"] is False
    assert not torch.allclose(col1_g["end_state"].u, st_ref.u, atol=1e-4)


# ==============================================================================
# Test 4: Zero Future Leakage on Late Segments (`fork_tick = 240`) + Long Horizon
# ==============================================================================
@pytest.mark.parametrize("unpaired_obs", [False, True])
def test_zero_future_leakage_on_late_segments(unpaired_obs: bool) -> None:
    """Mutating Hflash SP/P/fault schedules after fork_tick=240 yields exact 0.000 diff in fork search targets."""
    b, ncv, nmv = 2, 12, 5
    fork_tick = 240
    batch = PR.build(b, seed=12_600_001, dims=(ncv, nmv, 2, 2), family="standard_v2", nseg=12, episode_horizon=900)
    batch_mut = copy.deepcopy(batch)

    # Aggressively mutate ALL future segments strictly after fork_tick = 240
    future_mask = batch_mut.seg_k > fork_tick
    # Force at least one future segment > fork_tick if none randomly landed there
    if not bool(future_mask.any().item()):
        batch_mut.seg_k[:, -1] = fork_tick + 12
        future_mask = batch_mut.seg_k > fork_tick
    batch_mut.T = torch.where(future_mask[:, :, None], batch_mut.T + 15.0, batch_mut.T)
    batch_mut.P = torch.where(future_mask[:, :, None], batch_mut.P * 0.5 + 1.25, batch_mut.P)
    # Attach severe future fault starting strictly after fork_tick = 240!
    future_fault = FaultSpec.from_single(
        batch_size=b,
        ncv=ncv,
        nmv=nmv,
        kind="drift",
        k0=fork_tick + 5,
        dur=80,
        row_idx=0,
        param=9.0,
    )
    batch_mut = batch_mut.with_faults(future_fault)
    batch_mut.seed = int(batch_mut.seed) + 99991 if isinstance(batch_mut.seed, int) else (batch_mut.seed + 99991)

    pol = _make_nontrivial_policy(window=32, patch=8, refresh=8, seed=8301)

    def _roll_to_fork(b_in: ProcessBatch):
        st = hflash_reset(b_in, calm=True)
        obs0 = hflash_observe(b_in, st, 0, units="normalized", unpaired=unpaired_obs)
        prior_b = (
            torch.stack(
                (
                    obs0["cv_mask"][:, :, None] * obs0["mv_mask"][:, None, :],
                    torch.zeros((b, ncv, nmv)),
                    torch.zeros((b, ncv, nmv)),
                ),
                dim=-1,
            )
            if unpaired_obs
            else build_prior_v2_from_public_obs(obs0, is_paired=True, device="cpu", unbatched=False)
        )
        dt_b = obs0["dt"].float().reshape(b)
        obs_st = init_obs_v2_state(b, ncv, nmv, device="cpu", dtype=torch.float32)
        m5_st = pol.init_state(b, ncv, nmv, device="cpu")
        prev_req = torch.zeros((b, nmv), dtype=torch.float32)
        acts, ys, vs = [], [], []
        with torch.no_grad():
            for t in range(fork_tick):
                o = hflash_observe(b_in, st, t, units="normalized", unpaired=unpaired_obs)
                ov2, obs_st = build_obs_v2_from_public_obs(o, mv_req=prev_req, state=obs_st, units="normalized", device="cpu")
                mu_t, _, m5_st = pol.step_act(ov2, prior_b, dt_b, m5_st)
                a_t = torch.where(
                    torch.tensor(t < 20),
                    torch.full((b, nmv), 0.15 if (t % 2 == 0) else -0.15),
                    mu_t.float().clamp(-1.0, 1.0),
                )
                auth_t, clip_t = compute_public_write_auth_and_clip(o, a_t, device="cpu", unbatched=False)
                exec_t = a_t * auth_t.float()
                st, _ = hflash_step(b_in, st, exec_t, t, guard_mode="adaptive_fast", calm=True, unpermute=True)
                acts.append(exec_t)
                ys.append(o["cv_value"].float())
                vs.append((o["cv_known"] > 0.5) & (o["cv_mask"] > 0.5) & (o["cv_is_dv"] <= 0.5))
                prev_req = clip_t
        return st, obs_st, m5_st, prev_req, prior_b, dt_b, torch.stack(acts, 1), torch.stack(ys, 1), torch.stack(vs, 1)

    st_a, ost_a, m5_a, prq_a, pri_a, dt_a, pa_a, py_a, pv_a = _roll_to_fork(batch)
    st_b, ost_b, m5_b, prq_b, pri_b, dt_b, pa_b, py_b, pv_b = _roll_to_fork(batch_mut)
    _assert_sim_states_equal(st_a, st_b, label="PreFork240SimState")

    scfg = SearchConfig(
        n_candidates=6,
        cem_rounds=1,
        macro_len=4,
        horizon_ticks=24,
        n_belief_worlds=2,
        use_bf16=False,
        guard_mode="adaptive_fast",
    )
    res_a = search_at_fork(
        pol, batch, st_a, ost_a, m5_a, prq_a, pri_a, dt_a,
        fork_tick=fork_tick, cfg=scfg, unpaired_obs=unpaired_obs, search_seed=77777,
        prefix_exec_actions=pa_a, prefix_true_obs_y=py_a, prefix_valid_cv=pv_a, device="cpu",
    )
    res_b = search_at_fork(
        pol, batch_mut, st_b, ost_b, m5_b, prq_b, pri_b, dt_b,
        fork_tick=fork_tick, cfg=scfg, unpaired_obs=unpaired_obs, search_seed=77777,
        prefix_exec_actions=pa_b, prefix_true_obs_y=py_b, prefix_valid_cv=pv_b, device="cpu",
    )

    for field_name in (
        "cand_actions_t0",
        "cand_q",
        "cand_weights",
        "best_action",
        "orig_q",
        "best_q",
        "improvement_over_orig",
        "target_value",
        "belief_weights",
        "belief_entropy",
    ):
        ta = getattr(res_a, field_name)
        tb = getattr(res_b, field_name)
        assert float((ta.float() - tb.float()).abs().max().item()) == 0.0, (
            f"FUTURE LEAKAGE detected on {field_name} at fork_tick={fork_tick} (unpaired={unpaired_obs})!"
        )

    # Also confirm multi-segment batch horizon formula & 768+ schedule coverage
    cfg_long = SearchDistillConfig(
        episode_steps=192, stream_segments=4, max_prehistory=96, horizon_ticks=48, use_work_order=True
    )
    h_ctrl = _episode_control_horizon(cfg_long)
    assert h_ctrl >= 96 + 4 * 192 + 48 + 16
    tkt_long = SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2", shape="12x5",
        dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None, prior_mode="full",
        prehistory_steps=64, prehistory_mode="prbs", quiet=False, use_work_order=True, batch_size=4,
        env_seed=12_700_001, wo_seed=12_700_002, search_seed=12_700_003,
    )
    b_long, _st_long, _wm_long = build_batch_for_search_ticket(tkt_long, steps=h_ctrl, device="cpu")
    assert b_long.nseg >= 10
    valid_seg_k = b_long.seg_k[b_long.seg_k < 10**8]
    assert int(valid_seg_k.max().item()) > 400, f"Expected SP/regime events past tick 400, got max {valid_seg_k.max()}"


# ==============================================================================
# Test 5: End-to-End 6+ Iteration Streaming Smoke Test + Reanalyze + Resume + CLI
# ==============================================================================
def test_end_to_end_multi_segment_streaming_smoke_and_resume(tmp_path: Path) -> None:
    """7-iter smoke test (stream_segments=3, pool=2, ep=32) + multi-domain + Reanalyze + checkpoint resume."""
    out_dir = tmp_path / "stream_smoke"
    cfg = SearchDistillConfig(
        out_dir=str(out_dir),
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        batch_size=2,
        max_batch_24=2,
        max_batch_48=2,
        max_batch_mech=2,
        max_batch_mech_heavy=2,
        max_batch_comp=2,
        max_batch_mother=2,
        episode_steps=32,
        stream_segments=3,
        stream_pool_size=2,
        max_prehistory=16,
        max_prefix_len=48,
        use_work_order=True,
        use_mother_graph=False,
        n_candidates=4,
        cem_rounds=1,
        macro_len=2,
        horizon_ticks=8,
        n_forks_per_ep=2,
        n_belief_worlds=2,
        guided_rollout_prob=0.5,
        late_segment_guided_prob=0.0,
        replay_capacity=128,
        reanalyze_store_frac=1.0,
        reanalyze_every=3,
        reanalyze_batch_size=6,
        reanalyze_min_age=1,
        distill_updates=2,
        distill_batch_size=8,
        prefix_grad_len=8,
        iters=7,
        seed=8401,
        device="cpu",
        log_every=1,
        save_every=3,
        save_milestones=False,
        eval_every=0,
        full_eval_every=0,
        final_full_eval=False,
    )

    eng = M5SearchDistillEngine(cfg)
    summary = eng.train()
    assert summary["completed_step"] == 7
    assert len(eng.replay_buffer) > 0

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 7

    # Verify required streaming telemetry keys on every row
    for r in rows:
        for key in ("seg_idx", "mean_fork_tick", "pure_student_rollout", "late_improv_mean"):
            assert key in r, f"Missing telemetry key {key!r} in metrics.jsonl"
        if r["seg_idx"] >= 1:
            assert r["pure_student_rollout"] is True, "seg_idx >= 1 must be 100% pure student when late_guided_prob=0!"

    # Verify seg 0 -> seg 1 -> seg 2 -> reset -> seg 0 progression (for surviving slots)
    seen_segs = {r["seg_idx"] for r in rows}
    assert {0, 1, 2}.issubset(seen_segs), f"Expected all segments 0,1,2 to run, saw {seen_segs}"
    assert rows[0]["seg_idx"] == 0 and rows[1]["seg_idx"] == 0
    # After 2 slots complete 3 segments (6 steps), step 7 resets back to seg 0!
    assert rows[6]["seg_idx"] == 0

    # Verify mean_fork_tick grows across segments for same slot
    s0_ticks = [r["mean_fork_tick"] for r in rows if r["seg_idx"] == 0]
    s2_ticks = [r["mean_fork_tick"] for r in rows if r["seg_idx"] == 2]
    assert max(s2_ticks) > max(s0_ticks)

    # Verify late-segment replay items carry detached CPU init_m5_state and Reanalyze ran!
    items_with_init = [it for it in eng.replay_buffer.items if it.init_m5_state is not None]
    assert len(items_with_init) > 0, "Expected late-segment replay items to carry init_m5_state!"
    for it in items_with_init:
        assert it.init_m5_state is not None
        assert it.init_m5_state.tick == it.fork_tick - it.prefix_len
        assert it.init_m5_state.cached_edge_proj is None
        _assert_all_tensors_on_cpu(it.init_m5_state, "replay_init_m5_state")

    assert any(r["reanalyze_n"] > 0 for r in rows), "Expected periodic Reanalyze to execute!"

    # Verify checkpoint cleanliness: last.pt does NOT bloat with streaming slots, actor.pt is pure deploy!
    ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert "_stream_pool" not in ck and "stream_pool" not in ck
    assert "next_episode_ticket_idx" in ck and "stream_cursor" in ck
    loaded_pol, meta = load_m5_deploy_checkpoint(out_dir / "actor.pt", device="cpu")
    assert isinstance(loaded_pol, M5Policy)
    assert meta["obs_contract"] == OBS_CONTRACT_V2_VERSION

    # Verify --resume cleanly re-seeds streaming slots and completes steps 8..9
    cfg_res = copy.deepcopy(cfg)
    cfg_res.iters = 9
    cfg_res.resume = str(out_dir / "last.pt")
    eng_res = M5SearchDistillEngine(cfg_res)
    summary_res = eng_res.train()
    assert summary_res["completed_step"] == 9
    rows_after = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["step"] for r in rows_after] == list(range(1, 10))
    # First resumed step re-seeds cleanly at seg_idx == 0!
    assert rows_after[7]["seg_idx"] == 0

    # Also verify explicit multi-domain streaming across linear, wired, mech, and blind tickets!
    explicit_tickets = [
        SearchTicket(
            iter_idx=100, domain="hflash_linear", domain_draw_idx=0, family="standard_v2", shape="12x5",
            dims=(12, 5, 2, 2), comp_z=None, comp_topology=None, mother_topology=None, prior_mode="none",
            prehistory_steps=8, prehistory_mode="prbs", quiet=False, use_work_order=True, batch_size=2,
            env_seed=12_800_001, wo_seed=12_800_002, search_seed=12_800_003,
        ),
        SearchTicket(
            iter_idx=101, domain="hflash_mech", domain_draw_idx=0, family="qtank", shape="mech",
            dims=None, comp_z=None, comp_topology=None, mother_topology=None, prior_mode="full",
            prehistory_steps=8, prehistory_mode="prbs", quiet=False, use_work_order=False, batch_size=2,
            env_seed=12_800_011, wo_seed=12_800_012, search_seed=12_800_013,
        ),
    ]
    cfg_dom = copy.deepcopy(cfg)
    cfg_dom.out_dir = str(tmp_path / "stream_domains")
    cfg_dom.stream_segments = 2
    cfg_dom.stream_pool_size = 2
    cfg_dom.episode_steps = 20
    cfg_dom.max_prefix_len = 24
    eng_dom = M5SearchDistillEngine(cfg_dom)
    c0 = eng_dom.collect_search_step(0, ticket=explicit_tickets[0])
    c1 = eng_dom.collect_search_step(1, ticket=explicit_tickets[1])
    assert c0["domain"] == "hflash_linear" and c0["wired"] is True and c0["prior"] == "none" and c0["seg_idx"] == 0
    assert c1["domain"] == "hflash_mech" and c1["family"] == "qtank" and c1["seg_idx"] == 0
    # Measure CPU memory of parked slots (verify lightweight!)
    for s_i, sl in enumerate(eng_dom._stream_pool):
        if sl is not None:
            _assert_all_tensors_on_cpu(sl, f"dom_slot_{s_i}")
            mb = _tensor_nbytes(sl) / (1024.0 * 1024.0)
            assert mb < 50.0, f"Parked slot {s_i} unexpectedly large: {mb:.2f} MiB"
    # Continue both slots into seg 1!
    c2 = eng_dom.collect_search_step(2)
    c3 = eng_dom.collect_search_step(3)
    if c2["seg_idx"] == 1:
        assert c2["domain"] == "hflash_linear" and c2["pure_student_rollout"] is True
    if c3["seg_idx"] == 1:
        assert c3["domain"] == "hflash_mech" and c3["pure_student_rollout"] is True

    # Run a distillation update on the mixed-domain (linear + mech) buffer!
    sampled = eng_dom.replay_buffer.sample_grouped_by_shape(8, rng=1234)
    d_stats = eng_dom.distill_update(sampled, step_optimizer=True)
    assert math.isfinite(d_stats["distill_loss"])


def test_streaming_cli_flags_and_validation() -> None:
    """Verify CLI parser flags and SearchDistillConfig bounds validation."""
    from scripts.train_m5_search import args_to_search_distill_config, build_arg_parser

    ap = build_arg_parser()
    cfg_def = args_to_search_distill_config(ap.parse_args([]))
    assert cfg_def.stream_segments == 1
    assert cfg_def.stream_pool_size == 4
    assert math.isclose(cfg_def.late_segment_guided_prob, 0.0)

    cfg_on = args_to_search_distill_config(
        ap.parse_args(["--stream-segments", "4", "--stream-pool-size", "8", "--late-segment-guided-prob", "0.25"])
    )
    assert cfg_on.stream_segments == 4
    assert cfg_on.stream_pool_size == 8
    assert math.isclose(cfg_on.late_segment_guided_prob, 0.25)

    with pytest.raises(ValueError, match="stream_segments"):
        SearchDistillConfig(stream_segments=0)
    with pytest.raises(ValueError, match="stream_pool_size"):
        SearchDistillConfig(stream_pool_size=0)
    with pytest.raises(ValueError, match="late_segment_guided_prob"):
        SearchDistillConfig(late_segment_guided_prob=1.5)
