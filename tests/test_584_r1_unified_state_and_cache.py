"""Tests for Issue #584 Reviewer Audit Requirement 1: Unified M5State, Continuation Parity & Cache Isolation.

Verifies across ALL 4 `(temporal_mode x pair_mem_mode)` combinations:
  `{gru_ms, gated_linear} x {fixed_stats, learned_gated}`:
  1. Reviewer Repro 1 (`seed=41`, `batch=1`, `steps=64`, `groups=4`, `prehistory=32`):
     `rollout_m5_batch` + fork + PPO replay + frozen backward (`0` optimizer steps) succeeds cleanly.
  2. Complete canonical `M5State` methods (`clone`, `detach`, `to`, `repeat_interleave`,
     `index_select`, `slice_batch`, `cat_batch`, `reset_masked`, `clear_short_term_context`,
     `validate_for_config`, `fields_summary`) plus `AIOM5PublicController.clear_context`,
     `deduplicate_sibling_prehistory_cache`, and `tiled_policy_context` on all 4 combos.
  3. Exact cross-chunk reverse-mode BPTT gradient parity (`16+16` vs `32`, FP32 `< 1e-5`)
     through `M5TrainWrapper` / `m5_trainer.ppo_update_m5(..., step_optimizer=False)` for ALL 4 combos.
  4. Cached replay -> uncached continuation parity (`cached 32 -> uncached 32 == raw 64`,
     FP32 `< 1e-5` on outputs AND every terminal `M5State` tensor) across ALL 4 combos and
     both `fp32` and `recompute` cache modes, plus explicit `RuntimeError` guard on
     `cache_only_noncontinuable=True`.
  5. Parameter-dependent cache isolation (`policy_cache_fingerprint`):
     - Modifying any `pair_mem` weight rejects reusing an old `learned_gated` cache (`ValueError`).
     - Feeding online model's `learned_gated` cache to an EMA copy raises `ValueError`.
     - Untagged bare 2-tuple cache is rejected in `learned_gated` mode (`ValueError`).
     - `fixed_stats` cache explicitly tags `parameter_dependent=False` and shares safely with EMA.
  6. `M5TrainConfig` & `scripts/train_m5.py` CLI wiring for `--temporal-mode`,
     `--pair-mem-mode`, `--refresh-cache-policy`, and `--tile-axial-c`.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import importlib.util
from pathlib import Path
from typing import Literal

import pytest
import torch

from aio.m4.core_v5 import (
    CachedRefreshChunk,
    LearnedPairState,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    PolicyCacheFingerprint,
    policy_cache_fingerprint,
)
from aio.m4.m5_controller import AIOM5PublicController
from aio.m4.m5_trainer import (
    M5TrainConfig,
    PRIV_DIM_V5,
    build_hflash_batch_for_ticket,
    ppo_update_m5,
    rollout_m5_batch,
    sample_v50_ticket,
)
from aio.m4.obs_v2 import F_CV_V2, F_MV_V2, F_PRIOR_V2, ObsV2Step
from aio.m4.scale_opt_v5 import (
    RefreshStatsCache,
    deduplicate_sibling_prehistory_cache,
    tiled_policy_context,
)

TemporalMode = Literal["gru_ms", "gated_linear"]
PairMemMode = Literal["fixed_stats", "learned_gated"]

ALL_4_COMBOS: tuple[tuple[TemporalMode, PairMemMode], ...] = (
    ("gru_ms", "fixed_stats"),
    ("gru_ms", "learned_gated"),
    ("gated_linear", "fixed_stats"),
    ("gated_linear", "learned_gated"),
)


def _make_obs_seq(
    b: int,
    t: int,
    c: int,
    m: int,
    *,
    seed: int = 123,
) -> tuple[ObsV2Step, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cv_mask = torch.ones((b, t, c), dtype=torch.float32)
    mv_mask = torch.ones((b, t, m), dtype=torch.float32)
    if b >= 2 and c >= 4 and m >= 3:
        cv_mask[-1, :, -1:] = 0.0
        mv_mask[-1, :, -1:] = 0.0
    obs_seq = ObsV2Step(
        cv_feat=torch.randn((b, t, c, F_CV_V2), generator=g) * cv_mask[..., None],
        mv_feat=torch.randn((b, t, m, F_MV_V2), generator=g) * mv_mask[..., None],
        dy_innov=torch.randn((b, t, c), generator=g) * cv_mask,
        d2y_innov=torch.randn((b, t, c), generator=g) * cv_mask,
        du_innov=torch.randn((b, t, m), generator=g) * mv_mask,
        cv_mask=cv_mask,
        mv_mask=mv_mask,
        is_dv=torch.zeros((b, t, c), dtype=torch.float32),
        is_flat=torch.zeros((b, t, c), dtype=torch.float32),
        err_eff=torch.randn((b, t, c), generator=g) * cv_mask,
        viol_lo=torch.zeros((b, t, c), dtype=torch.float32),
        viol_hi=torch.zeros((b, t, c), dtype=torch.float32),
        log_stiff=torch.zeros((b, t, c), dtype=torch.float32),
        cv_weight=cv_mask.clone(),
        mv_auth=mv_mask.clone(),
    )
    prior = torch.zeros((b, c, m, F_PRIOR_V2), dtype=torch.float32)
    prior[..., 0] = cv_mask[:, 0, :, None] * mv_mask[:, 0, None, :]
    dt = torch.full((b,), 2.0, dtype=torch.float32)
    return obs_seq, prior, dt


def _slice_obs_time(obs_seq: ObsV2Step, t_sl: slice) -> ObsV2Step:
    return ObsV2Step(**{f.name: getattr(obs_seq, f.name)[:, t_sl] for f in fields(obs_seq)})


def _obs_step_at(obs_seq: ObsV2Step, ti: int) -> ObsV2Step:
    return ObsV2Step(**{f.name: getattr(obs_seq, f.name)[:, ti] for f in fields(obs_seq)})


def _max_state_diff(st_a: M5State, st_b: M5State) -> dict[str, float]:
    diffs: dict[str, float] = {}
    assert st_a.tick == st_b.tick, f"tick mismatch: {st_a.tick} != {st_b.tick}"
    assert st_a.has_ctx == st_b.has_ctx, f"has_ctx mismatch: {st_a.has_ctx} != {st_b.has_ctx}"
    assert st_a._hist_stage_len == st_b._hist_stage_len, (
        f"_hist_stage_len mismatch: {st_a._hist_stage_len} != {st_b._hist_stage_len}"
    )
    for f in fields(st_a):
        va = getattr(st_a, f.name)
        vb = getattr(st_b, f.name)
        if f.name in ("tick", "has_ctx", "pair_state_stale", "cached_edge_proj", "_hist_stage_len"):
            continue
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"Field {f.name} type mismatch"
            assert va.shape == vb.shape, f"Field {f.name} shape mismatch: {va.shape} vs {vb.shape}"
            diffs[f.name] = float((va.float() - vb.float()).abs().max().item()) if va.numel() > 0 else 0.0
        elif isinstance(va, LearnedPairState):
            assert isinstance(vb, LearnedPairState), f"Field {f.name} type mismatch"
            for lf in fields(va):
                ta = getattr(va, lf.name)
                tb = getattr(vb, lf.name)
                diffs[f"learned_pair_state.{lf.name}"] = float((ta.float() - tb.float()).abs().max().item())
        else:
            assert va is None and vb is None, f"Field {f.name} None mismatch: {va!r} vs {vb!r}"
    return diffs


# ==============================================================================
# 1. Reviewer Repro 1 across ALL 4 combos (rollout + fork + PPO replay + frozen bwd)
# ==============================================================================
@pytest.mark.parametrize("temporal_mode,pair_mem_mode", ALL_4_COMBOS)
def test_reviewer_repro1_all_4_combos_rollout_and_frozen_ppo(
    temporal_mode: TemporalMode,
    pair_mem_mode: PairMemMode,
) -> None:
    """Exact Reviewer Repro 1 (`seed=41`, `batch=1`, `steps=64`, `groups=4`, `prehistory=32`)."""
    torch.manual_seed(41)
    cfg = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=1,
        steps=64,
        groups=4,
        time_chunk=32,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    ticket = sample_v50_ticket(0, cfg)
    assert ticket.prehistory_steps == 32

    cfg_m5 = cfg.to_m5_config()
    model = M5TrainWrapper(cfg_m5, priv_dim=PRIV_DIM_V5, use_critic=True).eval()
    ema = M5Policy(cfg_m5).eval()
    ema.load_state_dict(model.policy.state_dict(), strict=True)
    model.policy._cache_ema_tag = "online"  # type: ignore[attr-defined]
    ema._cache_ema_tag = "ema"  # type: ignore[attr-defined]

    batch, sim_state, _wo = build_hflash_batch_for_ticket(ticket, steps=64, device="cpu")
    buf = rollout_m5_batch(model, batch, sim_state, ticket, cfg, device=torch.device("cpu"), use_bf16=False)

    buf.init_m5_state.validate_for_config(cfg_m5, batch=4, nc=batch.ncv, nm=batch.nmv)
    assert buf.refresh_cache is not None
    assert buf.refresh_cache.parameter_dependent == (pair_mem_mode == "learned_gated")

    # Frozen backward (0 optimizer steps)
    weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    metrics = ppo_update_m5(
        model,
        ema,
        opt,
        buf,
        cfg,
        device=torch.device("cpu"),
        use_bf16=False,
        step_optimizer=False,
    )
    assert metrics["replay_error"] < 1e-5, f"replay_error too high: {metrics['replay_error']:.3e}"
    assert metrics["grad_norm"] > 0.0 and torch.isfinite(torch.tensor(metrics["grad_norm"]))
    for k, v_before in weights_before.items():
        assert torch.equal(model.state_dict()[k], v_before), f"Weight {k} mutated during 0-step backward!"


# ==============================================================================
# 2. Unified Canonical M5State Methods + Controller + Prehistory Dedup + Tiling
# ==============================================================================
@pytest.mark.parametrize("temporal_mode,pair_mem_mode", ALL_4_COMBOS)
def test_m5_state_canonical_methods_all_4_combos(
    temporal_mode: TemporalMode,
    pair_mem_mode: PairMemMode,
) -> None:
    torch.manual_seed(58401)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    policy = M5Policy(cfg).eval()
    obs_seq, prior, dt = _make_obs_seq(2, 6, 6, 4, seed=901)

    # Populate non-zero state + cached_edge_proj via step_act
    with torch.no_grad():
        st = policy.init_state(2, 6, 4)
        for ti in range(6):
            _, _, st = policy.step_act(_obs_step_at(obs_seq, ti), prior, dt, st)

    st.validate_for_config(cfg, batch=2, nc=6, nm=4)
    summary = st.fields_summary()
    assert summary["tick"] == 6 and summary["has_ctx"] is True
    assert (summary["glr_h"] is not None) == (temporal_mode == "gated_linear")
    assert (summary["learned_pair_state"] is not None) == (pair_mem_mode == "learned_gated")
    assert summary["cached_edge_proj"] is not None

    # clone() & detach() preserve every field and decouple storage
    st_clone = st.clone()
    assert max(_max_state_diff(st, st_clone).values()) == 0.0
    st_clone.du_ring.zero_()
    assert float(st.du_ring.abs().max()) > 0.0
    st_det = st.detach()
    st_det.validate_for_config(cfg, batch=2, nc=6, nm=4)

    # to() preserves every field
    st_to = st.to(device=torch.device("cpu"))
    assert max(_max_state_diff(st, st_to).values()) == 0.0

    # repeat_interleave()
    st_rep = st.repeat_interleave(3, dim=0)
    st_rep.validate_for_config(cfg, batch=6, nc=6, nm=4)
    assert st_rep.cached_edge_proj is not None and st_rep.cached_edge_proj.pipe_w.shape[0] == 6
    assert max(_max_state_diff(st_rep.slice_batch(slice(0, 1)), st_rep.slice_batch(slice(2, 3))).values()) == 0.0
    assert max(_max_state_diff(st_rep.slice_batch(slice(3, 4)), st.slice_batch(slice(1, 2))).values()) == 0.0

    # index_select(), slice_batch(), cat_batch() round-trip
    st_a = st.slice_batch(slice(0, 1))
    st_b = st.slice_batch(slice(1, 2))
    st_cat = M5State.cat_batch([st_a, st_b], dim=0)
    assert max(_max_state_diff(st, st_cat).values()) == 0.0
    st_rev = st.index_select(torch.tensor([1, 0], dtype=torch.long))
    assert max(_max_state_diff(st_rev.slice_batch(slice(0, 1)), st_b).values()) == 0.0
    assert max(_max_state_diff(st_rev.slice_batch(slice(1, 2)), st_a).values()) == 0.0

    # reset_masked() zeros entry 0 across ALL fields (including glr_h and learned_pair_state) while keeping entry 1
    st_rst = st.reset_masked(torch.tensor([True, False]))
    st_rst.validate_for_config(cfg, batch=2, nc=6, nm=4)
    assert st_rst.cached_edge_proj is None
    assert max(_max_state_diff(st_rst.slice_batch(slice(1, 2)), st_b).values()) == 0.0
    if temporal_mode == "gated_linear":
        assert st_rst.glr_h is not None and float(st_rst.glr_h[0].abs().max()) == 0.0
    if pair_mem_mode == "learned_gated":
        assert st_rst.learned_pair_state is not None
        for t_lp in st_rst.learned_pair_state.to_tuple():
            assert float(t_lp[0].abs().max()) == 0.0

    # clear_short_term_context(keep_plant_memory=True) preserves mode fields & persistent pair belief
    st_clr = st.clear_short_term_context(keep_plant_memory=True)
    st_clr.validate_for_config(cfg, batch=2, nc=6, nm=4)
    assert st_clr.tick == 0 and st_clr.has_ctx is False
    if temporal_mode == "gated_linear":
        assert st_clr.glr_h is not None and float(st_clr.glr_h.abs().max()) == 0.0
    if pair_mem_mode == "learned_gated":
        assert st_clr.learned_pair_state is not None and st.learned_pair_state is not None
        assert float(st_clr.learned_pair_state.z_u.abs().max()) == 0.0
        assert torch.equal(st_clr.learned_pair_state.pair_mem, st.learned_pair_state.pair_mem)

    # validate_for_config catches dropped mode-specific fields with ValueError
    if temporal_mode == "gated_linear":
        bad_glr = copy.copy(st)
        bad_glr.glr_h = None
        with pytest.raises(ValueError, match="glr_h"):
            bad_glr.validate_for_config(cfg, batch=2, nc=6, nm=4)
    if pair_mem_mode == "learned_gated":
        bad_lp = copy.copy(st)
        bad_lp.learned_pair_state = None
        with pytest.raises(ValueError, match="learned_pair_state"):
            bad_lp.validate_for_config(cfg, batch=2, nc=6, nm=4)

    # Controller clear_context(keep_plant_memory=True) preserves mode fields
    ctl = AIOM5PublicController(policy, device="cpu")
    ctl._m5_state = st.clone()
    ctl.clear_context(keep_plant_memory=True)
    assert ctl._m5_state is not None
    ctl._m5_state.validate_for_config(cfg, batch=2, nc=6, nm=4)

    # scale_opt_v5.deduplicate_sibling_prehistory_cache works on all 4 combos!
    obs_pre, pr_pre, dt_pre = _make_obs_seq(1, 8, 6, 4, seed=902)
    obs_pre_g = ObsV2Step(**{f.name: getattr(obs_pre, f.name).repeat_interleave(4, dim=0) for f in fields(obs_pre)})
    pr_pre_g = pr_pre.repeat_interleave(4, dim=0)
    dt_pre_g = dt_pre.repeat_interleave(4, dim=0)
    with torch.no_grad():
        st_dedup, dinfo = deduplicate_sibling_prehistory_cache(
            policy, obs_pre_g, pr_pre_g, dt_pre_g, groups=4, init_state=policy.init_state(4, 6, 4)
        )
        _, _, st_ref = policy.forward_sequence(obs_pre_g, pr_pre_g, dt_pre_g)
    assert dinfo["deduplicated"] is True
    st_dedup.validate_for_config(cfg, batch=4, nc=6, nm=4)
    assert max(_max_state_diff(st_dedup, st_ref).values()) < 1e-5

    # tiled_policy_context works on ALL 4 combos (including learned_gated!) with < 1e-5 parity
    with torch.no_grad():
        mu_plain, ls_plain, st_plain = policy.forward_sequence(obs_seq, prior, dt)
        with tiled_policy_context(policy, c_tile=3, checkpoint_tiles=False):
            mu_tiled, ls_tiled, st_tiled = policy.forward_sequence(obs_seq, prior, dt)
    assert float((mu_plain - mu_tiled).abs().max()) < 1e-5
    assert float((ls_plain - ls_tiled).abs().max()) < 1e-5
    assert max(_max_state_diff(st_plain, st_tiled).values()) < 1e-5


# ==============================================================================
# 3. Cross-Chunk Reverse-Mode BPTT Gradient Parity (16+16 vs 32, FP32 < 1e-5)
# ==============================================================================
@pytest.mark.parametrize("temporal_mode,pair_mem_mode", ALL_4_COMBOS)
@pytest.mark.parametrize("cache_policy", ["fp32", "recompute"])
def test_cross_chunk_gradient_parity_all_4_combos(
    temporal_mode: TemporalMode,
    pair_mem_mode: PairMemMode,
    cache_policy: Literal["fp32", "recompute"],
) -> None:
    """Verify `time_chunk=16` (`16+16`) matches `time_chunk=32` (`32`) to `< 1e-5` FP32 on ALL params."""
    torch.manual_seed(58403)
    cfg_32 = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=1,
        steps=32,
        groups=4,
        micro_batch=4,
        time_chunk=32,
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
        refresh_cache_policy=cache_policy,
    )
    cfg_16 = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=1,
        steps=32,
        groups=4,
        micro_batch=4,
        time_chunk=16,
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
        refresh_cache_policy=cache_policy,
    )
    ticket = sample_v50_ticket(0, cfg_32)
    batch, sim_state, _wo = build_hflash_batch_for_ticket(ticket, steps=32, device="cpu")

    m5_cfg = cfg_32.to_m5_config()
    w32 = M5TrainWrapper(m5_cfg, priv_dim=PRIV_DIM_V5, use_critic=True).eval()
    buf = rollout_m5_batch(w32, batch, sim_state, ticket, cfg_32, device=torch.device("cpu"), use_bf16=False)

    w16 = copy.deepcopy(w32)
    ema32 = M5Policy(m5_cfg).eval()
    ema32.load_state_dict(w32.policy.state_dict(), strict=True)
    ema16 = copy.deepcopy(ema32)

    opt32 = torch.optim.AdamW(w32.parameters(), lr=1e-4)
    opt16 = torch.optim.AdamW(w16.parameters(), lr=1e-4)

    w32.train()
    w16.train()
    m32 = ppo_update_m5(w32, ema32, opt32, buf, cfg_32, device=torch.device("cpu"), use_bf16=False, step_optimizer=False)
    m16 = ppo_update_m5(w16, ema16, opt16, buf, cfg_16, device=torch.device("cpu"), use_bf16=False, step_optimizer=False)

    assert m32["replay_error"] < 1e-5
    assert m16["replay_error"] < 1e-5
    assert abs(m32["loss_total"] - m16["loss_total"]) < 1e-5

    max_grad_diff = 0.0
    checked_params = 0
    for (n32, p32), (n16, p16) in zip(w32.named_parameters(), w16.named_parameters()):
        assert n32 == n16
        if p32.grad is None and p16.grad is None:
            continue
        assert p32.grad is not None and p16.grad is not None, f"Grad presence mismatch on {n32}"
        diff = float((p32.grad.float() - p16.grad.float()).abs().max().item())
        max_grad_diff = max(max_grad_diff, diff)
        assert diff < 1e-5, f"Cross-chunk grad diff on {n32}: {diff:.3e} ({temporal_mode}, {pair_mem_mode})"
        checked_params += 1
    assert checked_params > 20, "Expected gradients across model parameters"
    if pair_mem_mode == "learned_gated":
        assert w16.policy.pair_mem is not None
        pm_grad_norm = sum(
            float(p.grad.abs().max().item())
            for p in w16.policy.pair_mem.parameters()
            if p.grad is not None
        )
        assert pm_grad_norm > 0.0, "Expected non-zero gradients flowing into learned_gated pair_mem!"


# ==============================================================================
# 4. Cached Replay (32) -> Uncached Continuation (32) == Raw Uncached (64)
# ==============================================================================
@pytest.mark.parametrize("temporal_mode,pair_mem_mode", ALL_4_COMBOS)
@pytest.mark.parametrize("cache_policy", ["fp32", "recompute"])
def test_cached_32_then_uncached_32_matches_raw_64_all_4_combos(
    temporal_mode: TemporalMode,
    pair_mem_mode: PairMemMode,
    cache_policy: Literal["fp32", "recompute"],
) -> None:
    """Running 32 steps WITH cache -> 32 NEW steps WITHOUT cache MUST match raw 64 steps (< 1e-5 FP32)."""
    torch.manual_seed(58404)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    policy = M5Policy(cfg).eval()
    obs_64, prior, dt = _make_obs_seq(2, 64, 6, 4, seed=404)
    obs_0_32 = _slice_obs_time(obs_64, slice(0, 32))
    obs_32_64 = _slice_obs_time(obs_64, slice(32, 64))
    init_st = policy.init_state(2, 6, 4)

    with torch.no_grad():
        # Raw uncached 64-step reference
        mu_raw, ls_raw, st64_raw = policy.forward_sequence(obs_64, prior, dt, init_state=init_st)

        # Build cache for first 32 steps -> run 32 cached -> continue 32 uncached
        cache_32 = RefreshStatsCache.build_from_sequence(
            policy, obs_0_32, init_st, policy_mode=cache_policy, time_chunk=16
        )
        assert cache_32.parameter_dependent == (pair_mem_mode == "learned_gated")

        mu_c1, ls_c1, st32_c = policy.forward_sequence(
            obs_0_32, prior, dt, init_state=init_st, cached_refresh_stats=cache_32
        )
        assert st32_c.pair_state_stale is False

        mu_c2, ls_c2, st64_c = policy.forward_sequence(
            obs_32_64, prior, dt, init_state=st32_c, precomputed_pair_gram=None
        )
        assert st64_c.pair_state_stale is False

        mu_comb = torch.cat((mu_c1, mu_c2), dim=1)
        ls_comb = torch.cat((ls_c1, ls_c2), dim=1)

    mu_diff = float((mu_comb - mu_raw).abs().max().item())
    ls_diff = float((ls_comb - ls_raw).abs().max().item())
    st_diffs = _max_state_diff(st64_c, st64_raw)
    max_st_diff = max(st_diffs.values())

    assert mu_diff < 1e-5, f"mu diff={mu_diff:.3e} ({temporal_mode}, {pair_mem_mode}, {cache_policy})"
    assert ls_diff < 1e-5, f"log_std diff={ls_diff:.3e} ({temporal_mode}, {pair_mem_mode}, {cache_policy})"
    assert max_st_diff < 1e-5, f"final state diff={max_st_diff:.3e}: {st_diffs}"

    # Also verify single-tick `step_act` continuation from `st32_c` matches raw step 32!
    with torch.no_grad():
        mu_step32, ls_step32, _ = policy.step_act(_obs_step_at(obs_64, 32), prior, dt, st32_c)
    assert float((mu_step32 - mu_raw[:, 32]).abs().max()) < 1e-5
    assert float((ls_step32 - ls_raw[:, 32]).abs().max()) < 1e-5


@pytest.mark.parametrize("temporal_mode,pair_mem_mode", ALL_4_COMBOS)
def test_noncontinuable_cache_marks_state_stale_and_raises_on_uncached_continuation(
    temporal_mode: TemporalMode,
    pair_mem_mode: PairMemMode,
) -> None:
    """Explicit `cache_only_noncontinuable=True` marks `pair_state_stale=True` and blocks silent stale continuation."""
    torch.manual_seed(58405)
    cfg = M5Config(
        size="tiny",
        window=16,
        patch=4,
        refresh=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
    )
    policy = M5Policy(cfg).eval()
    obs_64, prior, dt = _make_obs_seq(2, 64, 6, 4, seed=405)
    obs_0_32 = _slice_obs_time(obs_64, slice(0, 32))
    obs_32_64 = _slice_obs_time(obs_64, slice(32, 64))
    init_st = policy.init_state(2, 6, 4)

    with torch.no_grad():
        cache_nc = RefreshStatsCache.build_from_sequence(
            policy, obs_0_32, init_st, policy_mode="fp32", time_chunk=16, cache_only_noncontinuable=True
        )
        _, _, st32_stale = policy.forward_sequence(
            obs_0_32, prior, dt, init_state=init_st, cached_refresh_stats=cache_nc
        )
        assert st32_stale.pair_state_stale is True

        with pytest.raises(RuntimeError, match="pair_state_stale"):
            policy.forward_sequence(obs_32_64, prior, dt, init_state=st32_stale, precomputed_pair_gram=None)

        with pytest.raises(RuntimeError, match="pair_state_stale"):
            policy.step_act(_obs_step_at(obs_64, 32), prior, dt, st32_stale)


# ==============================================================================
# 5. Parameter-Dependent Cache Isolation (EMA & learned_gated vs fixed_stats)
# ==============================================================================
def test_parameter_dependent_cache_isolation_learned_gated_vs_fixed_stats() -> None:
    torch.manual_seed(58406)
    obs_seq, prior, dt = _make_obs_seq(2, 32, 6, 4, seed=406)

    # A. learned_gated: parameter_dependent=True -> rejects weight change, EMA copy, and untagged tuple
    cfg_lg = M5Config(size="tiny", window=16, patch=4, refresh=4, temporal_mode="gated_linear", pair_mem_mode="learned_gated")
    pol_online = M5Policy(cfg_lg).eval()
    pol_online._cache_ema_tag = "online"  # type: ignore[attr-defined]
    pol_ema = copy.deepcopy(pol_online).eval()
    pol_ema._cache_ema_tag = "ema"  # type: ignore[attr-defined]
    pol_untagged_copy = copy.deepcopy(pol_online).eval()

    fp_online = policy_cache_fingerprint(pol_online)
    assert isinstance(fp_online, PolicyCacheFingerprint)
    assert fp_online.parameter_dependent is True
    assert fp_online.ema_tag == "online"

    init_st = pol_online.init_state(2, 6, 4)
    cache_lg = RefreshStatsCache.build_from_sequence(pol_online, obs_seq, init_st, policy_mode="fp32", time_chunk=16)
    assert cache_lg.parameter_dependent is True
    chunk_lg = cache_lg.get_chunk(policy=pol_online, obs_seq=obs_seq, b_sl=slice(0, 2), t0=0, t1=32, as_fp32=False)
    assert isinstance(chunk_lg, CachedRefreshChunk)
    assert chunk_lg.parameter_dependent is True

    # Valid consumption by the exact source policy before any weight change
    with torch.no_grad():
        pol_online.forward_sequence(obs_seq, prior, dt, init_state=init_st, cached_refresh_stats=cache_lg)
        pol_online.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=chunk_lg)

    # (b) Feeding online model's learned_gated cache to an EMA copy (even with identical weights!) raises ValueError
    with torch.no_grad():
        with pytest.raises(ValueError, match="EMA tag mismatch|policy isolation"):
            cache_lg.get_chunk(policy=pol_ema, obs_seq=obs_seq, b_sl=slice(0, 2), t0=0, t1=32)
        with pytest.raises(ValueError, match="EMA tag mismatch|policy isolation"):
            pol_ema.forward_sequence(obs_seq, prior, dt, init_state=init_st, cached_refresh_stats=cache_lg)
        with pytest.raises(ValueError, match="EMA tag mismatch|policy isolation"):
            pol_ema.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=chunk_lg)
        # Even without an explicit _cache_ema_tag difference, a distinct policy object is rejected!
        with pytest.raises(ValueError, match="policy isolation|policy_id"):
            pol_untagged_copy.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=chunk_lg)

    # Untagged bare 2-tuple is forbidden in learned_gated mode
    raw_tuple = (chunk_lg[0], chunk_lg[1])
    with torch.no_grad():
        with pytest.raises(ValueError, match="untagged raw"):
            pol_online.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=raw_tuple)

    # (a) Modifying a pair_mem weight invalidates/rejects reusing the old learned_gated cache (no_grad AND grad!)
    assert pol_online.pair_mem is not None
    with torch.no_grad():
        pol_online.pair_mem.pair_alpha_logits.add_(1e-2)
    with torch.no_grad():
        with pytest.raises(ValueError, match="stale"):
            cache_lg.get_chunk(policy=pol_online, obs_seq=obs_seq, b_sl=slice(0, 2), t0=0, t1=32)
        with pytest.raises(ValueError, match="stale"):
            pol_online.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=chunk_lg)
    # Also rejected when grad is enabled!
    pol_online.train()
    with pytest.raises(ValueError, match="stale"):
        pol_online.forward_sequence(obs_seq, prior, dt, init_state=init_st, precomputed_pair_gram=chunk_lg)

    # (c) fixed_stats cache explicitly tags parameter_dependent=False and can be safely shared with EMA copy
    cfg_fs = M5Config(size="tiny", window=16, patch=4, refresh=4, temporal_mode="gated_linear", pair_mem_mode="fixed_stats")
    pol_fs = M5Policy(cfg_fs).eval()
    pol_fs._cache_ema_tag = "online"  # type: ignore[attr-defined]
    pol_fs_ema = copy.deepcopy(pol_fs).eval()
    pol_fs_ema._cache_ema_tag = "ema"  # type: ignore[attr-defined]
    init_fs = pol_fs.init_state(2, 6, 4)

    cache_fs = RefreshStatsCache.build_from_sequence(pol_fs, obs_seq, init_fs, policy_mode="fp32", time_chunk=16)
    assert cache_fs.parameter_dependent is False
    assert cache_fs.fingerprint is not None and cache_fs.fingerprint.parameter_dependent is False
    with torch.no_grad():
        mu_e_c, _, st_e_c = pol_fs_ema.forward_sequence(obs_seq, prior, dt, init_state=init_fs, cached_refresh_stats=cache_fs)
        mu_e_u, _, st_e_u = pol_fs_ema.forward_sequence(obs_seq, prior, dt, init_state=init_fs, precomputed_pair_gram=None)
    assert float((mu_e_c - mu_e_u).abs().max()) < 1e-6
    assert max(_max_state_diff(st_e_c, st_e_u).values()) < 1e-6


# ==============================================================================
# 6. CLI & M5TrainConfig Wiring (`scripts/train_m5.py`) + BF16 / Tiled End-to-End
# ==============================================================================
def test_train_m5_cli_and_config_wiring() -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_m5.py"
    spec = importlib.util.spec_from_file_location("train_m5_cli_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ap = mod.build_arg_parser()
    args = ap.parse_args(
        [
            "--size", "tiny",
            "--temporal-mode", "gated_linear",
            "--pair-mem-mode", "learned_gated",
            "--refresh-cache-policy", "recompute",
            "--tile-axial-c", "16",
            "--device", "cpu",
        ]
    )
    tcfg = mod.args_to_train_config(args)
    assert tcfg.temporal_mode == "gated_linear"
    assert tcfg.pair_mem_mode == "learned_gated"
    assert tcfg.refresh_cache_policy == "recompute"
    assert tcfg.tile_axial_c == 16

    m5_cfg = tcfg.to_m5_config()
    assert m5_cfg.temporal_mode == "gated_linear"
    assert m5_cfg.pair_mem_mode == "learned_gated"

    # End-to-end smoke of bf16 cache + tiled_axial_c=4 on Arm 2 (gated_linear + learned_gated), 0 opt steps
    torch.manual_seed(58407)
    cfg_arm2 = M5TrainConfig(
        size="tiny",
        device="cpu",
        batch=1,
        steps=32,
        groups=4,
        time_chunk=16,
        window=16,
        patch=4,
        refresh=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        refresh_cache_policy="bf16",
        tile_axial_c=4,
    )
    ticket = sample_v50_ticket(0, cfg_arm2)
    batch, sim_state, _wo = build_hflash_batch_for_ticket(ticket, steps=32, device="cpu")
    w = M5TrainWrapper(cfg_arm2.to_m5_config(), priv_dim=PRIV_DIM_V5, use_critic=True).eval()
    ema = M5Policy(cfg_arm2.to_m5_config()).eval()
    ema.load_state_dict(w.policy.state_dict(), strict=True)
    buf = rollout_m5_batch(w, batch, sim_state, ticket, cfg_arm2, device=torch.device("cpu"), use_bf16=False)
    assert buf.refresh_cache is not None and buf.refresh_cache.policy == "bf16"
    opt = torch.optim.AdamW(w.parameters(), lr=1e-4)
    w.train()
    upd = ppo_update_m5(w, ema, opt, buf, cfg_arm2, device=torch.device("cpu"), use_bf16=False, step_optimizer=False)
    assert upd["replay_error"] < 1e-5
    assert upd["grad_norm"] > 0.0
