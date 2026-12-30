"""Comprehensive parity, zero-sync, ControlV1 & speedup tests for `AIOM6PublicController` compact `Ms = M` fast-path.

Verifies:
  1. Exact `< 1e-6` FP32 action parity between `compact_ms=True` (default) and `compact_ms=False`
     across `1x1`, `12x5`, `24x10`, `48x20` known-sign rollouts (unwired + wired `all_direct`),
     both `clean_v2 + box_v2` and `m2_legacy + slew_v1`, unbatched 1-D & NumPy `Obs`,
     `observe_external_step` prehistory handover, `restart(failed_mask)`, `clear_context`, and `resume`,
     confirming compact `Ms = M` state/KV-cache dimensions and in-place ring buffer reuse.
  2. Exact `0.0` bit-for-bit parity on `blind` / `unpaired`, `partial_prior`, 2-D-only `pair_sign`,
     mid-episode `blind -> known`, and wired `mixed_direct_sp` (`outer_pi_sp`) rollouts where
     `compact_ms=True` automatically disables itself (`_episode_compact_ms is False`, `Ms = 2*M`).
  3. Clean `resume(spec)` re-verification & compact `M -> 2*M` promotion when transitioning from
     known-sign to unknown-sign under `stay=True`.
  4. Exact `0` per-tick `aten._local_scalar_dense` sync regression on `act()` and `observe_external_step()`
     across CPU tensor, NumPy, blind, `compact_ms=False`, and device-tensor-fallback (`bfloat16`) paths.
  5. Exact `0.0` `AIOM6ControlV1Session` parity across signed links, unsigned `direction="unknown"` links,
     causal `known_at` arrivals, and wired `build_v1_point_table_from_wiring` point tables, plus
     `from_checkpoint` / `load_m6_controller` plumbing and zero-leakage isolation.
  6. CPU wall-time `act()` speedup benchmark on `24x10` and `48x20` (`compact_ms=True` vs `False`).
"""
from __future__ import annotations

import collections
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from aio.m6.controller import AIOM6ControlV1Session, AIOM6PublicController, load_m6_controller
from aio.m6.model import M6Config, M6Policy, save_deploy_checkpoint
from hflash.bench.audit import _contains_forbidden_ref
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        return func(*args, **(kwargs or {}))


def _make_policy(
    seed: int = 7560,
    *,
    d_ch: int = 64,
    d_edge: int = 32,
    n_layers: int = 2,
    n_heads: int = 2,
    d_ff: int = 128,
    max_lag: int = 16,
    temp_window: int = 8,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    selective_graph: bool = True,
    edge_gate_mode: str = "softmax_sink",
    phys_log_n: bool = True,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_lag=max_lag,
        temp_window=temp_window,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
        obs_version=obs_version,
        action_space=action_space,
        phys_log_n=phys_log_n,
    )
    pol = M6Policy(cfg).eval()
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02)
        pol.mu_head[3].weight.mul_(8.0)
        if selective_graph:
            assert pol.edge_pipe.pipe_sel is not None
            pol.edge_pipe.pipe_sel.weight.normal_(0.0, 0.2)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)
            if selective_graph:
                assert blk.sel_c2m is not None and blk.sel_m2c is not None
                assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
                blk.sel_c2m.weight.normal_(0.0, 0.2)
                blk.sel_m2c.weight.normal_(0.0, 0.2)
                blk.attn_sink_k.normal_(0.0, 0.2)
                blk.attn_sink_bias.normal_(0.0, 0.3)
    return pol


def _build_known_sign_batch(C: int, M: int, *, wired: bool, seed: int, batch_size: int | None = None) -> tuple[Any, Any]:
    B = batch_size if batch_size is not None else (2 if C <= 24 else 1)
    dims = (1, 1, 1, 0) if (C == 1 and M == 1) else (C, M, max(1, M // 3), max(1, M // 4))
    raw = PR.build(B, seed=seed, dims=dims, family="standard_v2", device="cpu", faults=0.0, permute_slots=(C > 1))
    if not wired:
        return raw, reset(raw, calm=True)
    wo = compile_work_order(
        raw,
        WorkOrderRecipe(
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            auth_event_prob=0.15,
            plan_steps=16,
        ),
        seed=seed + 1,
        calm_reset=True,
    )
    return wo.batch, wo.initial_state.clone()


# ==============================================================================
# 1. Known-Sign Rollout Parity (`< 1e-6` FP32) Across 1x1, 12x5, 24x10, 48x20
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(1, 1), (12, 5), (24, 10), (48, 20)])
@pytest.mark.parametrize("wired", [False, True])
def test_controller_compact_ms_known_sign_parity_all_shapes_unwired_and_wired(
    shape_cm: tuple[int, int], wired: bool
) -> None:
    """Verify `< 1e-6` FP32 action parity, compact `Ms = M` KV/state layout & in-place buffer reuse."""
    C, M = shape_cm
    T = 10 if C <= 12 else 6
    pol = _make_policy(seed=7561 + C + M + int(wired) * 50)
    batch, st0 = _build_known_sign_batch(C, M, wired=wired, seed=7600 + C * 10 + int(wired))

    ctl_c = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=True)
    ctl_d = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=False)
    spec = batch.public_spec(units="physical", unpaired=False)
    ctl_c.reset(spec)
    ctl_d.reset(spec)

    # A. Identical-obs trajectory parity across all ticks (< 1e-6) + compact state shape & pointer reuse
    st_ref = st0.clone()
    max_open_diff = 0.0
    max_raw_diff = 0.0
    ip_ptrs: tuple[int, ...] = ()
    for k in range(T):
        obs = observe(batch, st_ref, k, units="physical", unpaired=False)
        a_c = ctl_c.act(obs)
        a_d = ctl_d.act(obs)
        assert ctl_c._episode_compact_ms is True
        assert ctl_d._episode_compact_ms is False
        assert ctl_c._m6_state is not None and ctl_d._m6_state is not None
        assert ctl_c._m6_state.edge_ema.shape[2] == M
        assert ctl_c._m6_state.gru_h.shape[1] == C + M
        assert ctl_c._m6_state.t_k_ring is not None and ctl_c._m6_state.t_k_ring.shape[2] == C + M
        assert ctl_d._m6_state.edge_ema.shape[2] == 2 * M
        assert ctl_d._m6_state.gru_h.shape[1] == C + 2 * M
        assert ctl_d._m6_state.t_k_ring is not None and ctl_d._m6_state.t_k_ring.shape[2] == C + 2 * M

        cur_ptrs = (
            ctl_c._m6_state.k_ring.data_ptr(),
            ctl_c._m6_state.pipe_ring.data_ptr(),
            ctl_c._m6_state.t_k_ring.data_ptr(),
            ctl_c._m6_state.t_v_ring.data_ptr(),  # type: ignore[union-attr]
        )
        if k == 0:
            ip_ptrs = cur_ptrs
        else:
            assert cur_ptrs == ip_ptrs, "compact controller step must reuse ring buffers in-place"

        max_open_diff = max(max_open_diff, float((a_c - a_d).abs().max().item()))
        assert ctl_c.last_raw_action is not None and ctl_d.last_raw_action is not None
        max_raw_diff = max(max_raw_diff, float((ctl_c.last_raw_action - ctl_d.last_raw_action).abs().max().item()))
        st_ref, _ = step(batch, st_ref, a_d.to(batch.dtype), k, calm=True, unpermute=True)

    assert max_open_diff < 1e-6, f"{C}x{M} wired={wired}: action parity {max_open_diff:.3e} >= 1e-6"
    assert max_raw_diff < 1e-6, f"{C}x{M} wired={wired}: raw action parity {max_raw_diff:.3e} >= 1e-6"

    # B. Independent closed-loop rollout parity (< 1e-6)
    ctl_c.reset(spec)
    ctl_d.reset(spec)
    st_c, st_d = st0.clone(), st0.clone()
    max_cl_diff = 0.0
    for k in range(T):
        oc = observe(batch, st_c, k, units="physical", unpaired=False)
        od = observe(batch, st_d, k, units="physical", unpaired=False)
        ac = ctl_c.act(oc)
        ad = ctl_d.act(od)
        max_cl_diff = max(max_cl_diff, float((ac - ad).abs().max().item()))
        st_c, _ = step(batch, st_c, ac.to(batch.dtype), k, calm=True, unpermute=True)
        st_d, _ = step(batch, st_d, ad.to(batch.dtype), k, calm=True, unpermute=True)
    assert max_cl_diff < 1e-6, f"{C}x{M} wired={wired}: closed-loop action diff {max_cl_diff:.3e} >= 1e-6"


@pytest.mark.parametrize(
    "obs_version,action_space,selective_graph,edge_gate_mode",
    [
        ("clean_v2", "box_v2", True, "softmax_sink"),
        ("m2_legacy", "slew_v1", False, "sigmoid_sq"),
    ],
)
def test_controller_compact_ms_lifecycle_prehistory_restart_clear_resume_unbatched_and_numpy(
    obs_version: str, action_space: str, selective_graph: bool, edge_gate_mode: str
) -> None:
    """Verify `< 1e-6` parity across prehistory, restart, clear_context, resume, unbatched 1-D, and NumPy `Obs`."""
    pol = _make_policy(
        seed=7570,
        obs_version=obs_version,
        action_space=action_space,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
    )
    batch = PR.build(3, seed=7571, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", permute_slots=True)
    spec = batch.public_spec(units="physical", unpaired=False)

    ctl_c = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=True)
    ctl_d = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=False)
    ctl_c.reset(spec)
    ctl_d.reset(spec)

    st = reset(batch, calm=True)
    g = torch.Generator().manual_seed(7572)
    max_diff = 0.0
    for k in range(12):
        obs = observe(batch, st, k, units="physical", unpaired=False)
        if k < 3:
            # External prehistory via observe_external_step
            a_ext = (0.25 * torch.randn((batch.n, batch.nmv), generator=g)).clamp(-1.0, 1.0)
            ctl_c.observe_external_step(obs, a_ext)
            ctl_d.observe_external_step(obs, a_ext)
            assert ctl_c._episode_compact_ms is True and ctl_d._episode_compact_ms is False
            a_step = a_ext
        else:
            if k == 5:
                ctl_c.restart(torch.tensor([True, False, True]))
                ctl_d.restart(torch.tensor([True, False, True]))
            elif k == 7:
                ctl_c.clear_context(keep_plant_memory=True)
                ctl_d.clear_context(keep_plant_memory=True)
            elif k == 9:
                ctl_c.resume(spec)
                ctl_d.resume(spec)
            a_c = ctl_c.act(obs)
            a_d = ctl_d.act(obs)
            assert ctl_c._episode_compact_ms is True and ctl_c._m6_state is not None
            assert ctl_c._m6_state.edge_ema.shape[2] == batch.nmv
            max_diff = max(max_diff, float((a_c - a_d).abs().max().item()))
            a_step = a_d
        st, _ = step(batch, st, a_step.to(batch.dtype), k, calm=True, unpermute=True)
    assert max_diff < 1e-6, f"Lifecycle parity diff {max_diff:.3e} >= 1e-6"

    # Unbatched 1-D NumPy Obs parity (< 1e-6)
    obs0 = observe(batch, reset(batch, calm=True), 0, units="physical", unpaired=False)
    obs_1d_np = {
        k: (
            v[0].detach().cpu().numpy()
            if isinstance(v, torch.Tensor) and v.ndim >= 2
            else (v[0].detach().cpu().numpy() if isinstance(v, torch.Tensor) and v.shape[0] == batch.n else v)
        )
        for k, v in obs0.items()
    }
    ctl_c.reset(spec)
    ctl_d.reset(spec)
    a1_c = ctl_c.act(obs_1d_np)  # type: ignore[arg-type]
    a1_d = ctl_d.act(obs_1d_np)  # type: ignore[arg-type]
    assert ctl_c._episode_compact_ms is True
    assert a1_c.ndim == 1 and a1_c.shape == (batch.nmv,)
    assert float((a1_c - a1_d).abs().max().item()) < 1e-6


# ==============================================================================
# 2. Automatic Dual Fallback (`0.0` Bit-Exact): Blind, Partial, Wired Outer-PI
# ==============================================================================
def test_controller_compact_ms_auto_disables_bit_exact_on_blind_partial_and_wired_outer_pi() -> None:
    """`compact_ms=True` MUST auto-disable (`Ms = 2*M`) and match `compact_ms=False` bit-for-bit (`0.0`)."""
    pol = _make_policy(seed=7580)
    batch = PR.build(2, seed=7581, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", permute_slots=True)
    st0 = reset(batch, calm=True)

    # A. Blind episode (`spec.paired=False`, `unpaired=True`) -> exact 0.0
    ctl_c = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=True)
    ctl_d = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=False)
    spec_unp = batch.public_spec(units="physical", unpaired=True)
    ctl_c.reset(spec_unp)
    ctl_d.reset(spec_unp)
    st = st0.clone()
    for k in range(6):
        obs = observe(batch, st, k, units="physical", unpaired=True)
        ac, ad = ctl_c.act(obs), ctl_d.act(obs)
        assert ctl_c._episode_compact_ms is False
        assert ctl_c._m6_state is not None and ctl_c._m6_state.edge_ema.shape[2] == 2 * batch.nmv
        assert torch.equal(ac, ad), f"Blind tick {k}: expected exact 0.0 diff"
        st, _ = step(batch, st, ad.to(batch.dtype), k, calm=True, unpermute=True)

    # B. Blind obs WITHOUT spec (`spec=None`, `gain_sign == 0` in obs) AND mid-episode blind->known -> exact 0.0
    ctl_c.reset(None)
    ctl_d.reset(None)
    st = st0.clone()
    for k in range(8):
        obs = observe(batch, st, k, units="physical", unpaired=(k < 4))
        ac, ad = ctl_c.act(obs), ctl_d.act(obs)
        assert ctl_c._episode_compact_ms is False
        assert ctl_c._m6_state is not None and ctl_c._m6_state.edge_ema.shape[2] == 2 * batch.nmv
        assert torch.equal(ac, ad), f"Blind->known tick {k}: expected exact 0.0 diff"
        st, _ = step(batch, st, ad.to(batch.dtype), k, calm=True, unpermute=True)

    # C. Partial prior (`gain_sign` zeroed on one active MV while `spec.paired=True`) -> exact 0.0
    spec_p = batch.public_spec(units="physical", unpaired=False)
    ctl_c.reset(spec_p)
    ctl_d.reset(spec_p)
    st = st0.clone()
    for k in range(6):
        obs = dict(observe(batch, st, k, units="physical", unpaired=False))
        gs = obs["gain_sign"].clone()
        gs[:, 0] = 0.0
        obs["gain_sign"] = gs
        ac, ad = ctl_c.act(obs), ctl_d.act(obs)  # type: ignore[arg-type]
        assert ctl_c._episode_compact_ms is False
        assert ctl_c._m6_state is not None and ctl_c._m6_state.edge_ema.shape[2] == 2 * batch.nmv
        assert torch.equal(ac, ad), f"Partial-prior tick {k}: expected exact 0.0 diff"
        st, _ = step(batch, st, ad.to(batch.dtype), k, calm=True, unpermute=True)

    # D. Wired `dev-wired-normal-12x5` (contains uncertified `outer_pi_sp` MVs with `gain_sign == 0`) -> exact 0.0
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    stw = reset(bw, calm=True)
    spec_w = bw.public_spec(units="physical", unpaired=False)
    ctl_c.reset(spec_w)
    ctl_d.reset(spec_w)
    for k in range(6):
        obw = observe(bw, stw, k, units="physical", unpaired=False)
        ac, ad = ctl_c.act(obw), ctl_d.act(obw)
        assert ctl_c._episode_compact_ms is False
        assert ctl_c._m6_state is not None and ctl_c._m6_state.edge_ema.shape[2] == 2 * bw.nmv
        assert torch.equal(ac, ad), f"Wired outer_pi_sp tick {k}: expected exact 0.0 diff"
        stw, _ = step(bw, stw, ad.to(bw.dtype), k, calm=True, unpermute=True)

    # E. `resume(spec)` switching from known-sign (`Ms = M`) to partial-unknown (`Ms = 2*M`) promotes cleanly!
    ctl_c.reset(spec_p)
    st = st0.clone()
    for k in range(3):
        obs = observe(batch, st, k, units="physical", unpaired=False)
        a = ctl_c.act(obs)
        assert ctl_c._episode_compact_ms is True and ctl_c._m6_state is not None
        assert ctl_c._m6_state.edge_ema.shape[2] == batch.nmv
        st, _ = step(batch, st, a.to(batch.dtype), k, calm=True, unpermute=True)
    ctl_c.resume(spec_p)
    obs_unk = dict(observe(batch, st, 3, units="physical", unpaired=False))
    gs_u = obs_unk["gain_sign"].clone()
    gs_u[:, 0] = 0.0
    obs_unk["gain_sign"] = gs_u
    a_prom = ctl_c.act(obs_unk)  # type: ignore[arg-type]
    assert torch.isfinite(a_prom).all()
    assert ctl_c._episode_compact_ms is False
    assert ctl_c._m6_state is not None and ctl_c._m6_state.edge_ema.shape[2] == 2 * batch.nmv


# ==============================================================================
# 3. Exact Zero Per-Tick `aten._local_scalar_dense` Sync Regression on `act()`
# ==============================================================================
@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_controller_act_zero_per_tick_scalar_sync_regression(obs_version: str, action_space: str, units: str) -> None:
    """Verify exact 0 `aten._local_scalar_dense` syncs per `act()` tick across all controller modes."""
    pol = _make_policy(
        seed=7590,
        obs_version=obs_version,
        action_space=action_space,
        selective_graph=(obs_version == "clean_v2"),
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
    )
    batch = PR.build(2, seed=7591, dims=(12, 5, 2, 2), family="standard_v2", device="cpu", permute_slots=True)
    st0 = reset(batch, calm=True)
    spec_p = batch.public_spec(units=units, unpaired=False)
    spec_u = batch.public_spec(units=units, unpaired=True)

    # A. Known-sign compact mode (CPU tensor obs): 0 scalar reads on ALL ticks (0..T-1)!
    ctl = AIOM6PublicController(pol, device="cpu", units=units, compact_ms=True)
    ctl.reset(spec_p)
    st = st0.clone()
    obs_seq = []
    for k in range(8):
        obs_seq.append(observe(batch, st, k, units=units, unpaired=False))
        st, _ = step(batch, st, torch.zeros((batch.n, batch.nmv), dtype=batch.dtype), k, calm=True, unpermute=True)

    with _ScalarReadCounter() as ctr_known:
        for k, obs in enumerate(obs_seq):
            if k < 2:
                ctl.observe_external_step(obs, torch.zeros(batch.n, batch.nmv))
            else:
                _ = ctl.act(obs)
    assert ctl._episode_compact_ms is True
    assert ctr_known.counts["scalar_read"] == 0, f"Unexpected scalar reads on known-sign obs: {dict(ctr_known.counts)}"

    # B. Device-tensor-fallback branch (`bfloat16` gain_sign cannot use `.numpy()`): <= 1 on tick 0, EXACT 0 on ticks 1..T-1!
    ctl.reset(spec_p)
    obs_bf16 = [{**o, "gain_sign": o["gain_sign"].to(torch.bfloat16)} for o in obs_seq]
    with _ScalarReadCounter() as ctr_t0:
        _ = ctl.act(obs_bf16[0])
    assert ctl._episode_compact_ms is True
    assert ctr_t0.counts["scalar_read"] <= 1, f"Expected <=1 hoisted check on tick 0, got {dict(ctr_t0.counts)}"
    with _ScalarReadCounter() as ctr_steady:
        for obs in obs_bf16[1:]:
            _ = ctl.act(obs)
    assert ctr_steady.counts["scalar_read"] == 0, (
        f"Expected 0 per-tick scalar reads on ticks 1..T-1, got {dict(ctr_steady.counts)}"
    )

    # C. Blind mode (`spec.paired=False`): 0 scalar reads across ALL ticks (0..T-1)!
    ctl.reset(spec_u)
    obs_blind = [observe(batch, st0, 0, units=units, unpaired=True) for _ in range(5)]
    with _ScalarReadCounter() as ctr_blind:
        for obs in obs_blind:
            _ = ctl.act(obs)
    assert ctl._episode_compact_ms is False
    assert ctr_blind.counts["scalar_read"] == 0, f"Unexpected scalar reads on blind obs: {dict(ctr_blind.counts)}"

    # D. Explicit `compact_ms=False`: 0 scalar reads across ALL ticks (0..T-1)!
    ctl_dual = AIOM6PublicController(pol, device="cpu", units=units, compact_ms=False)
    ctl_dual.reset(spec_p)
    with _ScalarReadCounter() as ctr_dual:
        for obs in obs_seq[:5]:
            _ = ctl_dual.act(obs)
    assert ctl_dual._episode_compact_ms is False
    assert ctr_dual.counts["scalar_read"] == 0, f"Unexpected scalar reads with compact_ms=False: {dict(ctr_dual.counts)}"


# ==============================================================================
# 4. Exact `AIOM6ControlV1Session` Parity (Signed + Unsigned `direction="unknown"`)
# ==============================================================================
@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
def test_control_v1_session_compact_ms_parity_and_unsigned_links_dual_mode(
    tmp_path: Path, obs_version: str, action_space: str
) -> None:
    """`AIOM6ControlV1Session` keeps exact 0.0 parity and dual `2*M` mode for unsigned/signed 2-D links."""
    pol = _make_policy(
        seed=7600,
        obs_version=obs_version,
        action_space=action_space,
        selective_graph=(obs_version == "clean_v2"),
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
    )
    ckpt = tmp_path / f"m6_v1_{obs_version}.pt"
    save_deploy_checkpoint(pol, ckpt, checkpoint_step=3)

    # A. Point table mixing unsigned `direction="unknown"`, signed positive/negative, `connected=False`, and `known_at`
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10.0)
    t2 = t0 + timedelta(seconds=20.0)
    pt = {
        "version": "aio.control/v1",
        "id": "compact_ms_v1_site",
        "revision": "1",
        "period_s": 10.0,
        "max_age_s": 30.0,
        "ttl_s": 10.0,
        "cv": {
            "cv0": {"range": [0.0, 100.0], "target": 50.0, "limits": {"low": 10.0, "high": 90.0}, "tolerance": 2.0},
            "cv1": {"range": [0.0, 100.0], "target": 50.0, "limits": {"low": 10.0, "high": 90.0}, "tolerance": 2.0},
        },
        "mv": {
            "mv0": {"kind": "direct", "range": [0.0, 100.0], "limits": {"low": 0.0, "high": 100.0}, "max_step": 5.0},
            "mv1": {"kind": "direct", "range": [0.0, 100.0], "limits": {"low": 0.0, "high": 100.0}, "max_step": 5.0},
        },
        "links": [
            {"from": "mv0", "to": "cv0", "connected": True, "direction": "unknown"},
            {"from": "mv1", "to": "cv0", "connected": True, "direction": "positive"},
            {"from": "mv0", "to": "cv1", "connected": False},
            {"from": "mv1", "to": "cv1", "connected": True, "direction": "negative", "known_at": t1.isoformat()},
        ],
    }

    s_true = AIOM6ControlV1Session.from_checkpoint(pt, ckpt, device="cpu", decision_mode="shadow", compact_ms=True)
    s_false = AIOM6ControlV1Session.from_checkpoint(pt, ckpt, device="cpu", decision_mode="shadow", compact_ms=False)
    assert _contains_forbidden_ref(s_true) is None

    for i, tk in enumerate((t0, t1, t2)):
        evs = [
            {"signal": "cv0.pv", "value": 52.0 - 0.8 * i, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            {"signal": "cv1.pv", "value": 47.5 + 0.6 * i, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            {"signal": "mv0.applied", "value": 50.0 + 0.5 * i, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            {"signal": "mv1.applied", "value": 49.0 - 0.4 * i, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
        ]
        s_true.ingest(evs)
        s_false.ingest(evs)
        d_true = s_true.suggest(tk)
        d_false = s_false.suggest(tk)
        assert s_true._m6_bridge._episode_compact_ms is False
        assert s_true._m6_bridge._m6_state is not None
        assert s_true._m6_bridge._m6_state.edge_ema.shape[2] == 2 * len(pt["mv"])
        assert torch.equal(s_true._m6_bridge._m6_state.gru_h, s_false._m6_bridge._m6_state.gru_h)  # type: ignore[arg-type]
        for mid in pt["mv"]:
            assert d_true["moves"][mid] == d_false["moves"][mid]

    # B. Wired point table (`dev-wired-normal-12x5`) + `load_m6_controller(..., compact_ms=...)` plumbing
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    stw = reset(bw, calm=True)
    obs0 = observe(bw, stw, 0, units="physical")
    pt_w = build_v1_point_table_from_wiring("wired_v1_parity", bw, obs0, episode=0, units="physical")
    sw_t = AIOM6ControlV1Session(pt_w, policy=pol, device="cpu", compact_ms=True)
    sw_f = AIOM6ControlV1Session(pt_w, policy=pol, device="cpu", compact_ms=False)
    dt_s = float(obs0["dt"][0].item())
    for k in range(4):
        ok = observe(bw, stw, k, units="physical")
        tk = t0 + timedelta(seconds=k * dt_s)
        evs = build_v1_events_from_wiring(bw, ok, stw, episode=0, ts=tk, dt_s=dt_s)
        sw_t.ingest(evs)
        sw_f.ingest(evs)
        dt_t = sw_t.suggest(tk)
        dt_f = sw_f.suggest(tk)
        assert sw_t._m6_bridge._episode_compact_ms is False
        for mid in pt_w["mv"]:
            assert dt_t["moves"][mid] == dt_f["moves"][mid]
        stw, _ = step(bw, stw, torch.zeros((bw.n, bw.nmv), dtype=bw.dtype), k, calm=True, unpermute=True)

    ctl_plug, _ = load_m6_controller(ckpt, device="cpu", compact_ms=True)
    ctl_plug_off, _ = load_m6_controller(ckpt, device="cpu", compact_ms=False)
    assert ctl_plug.compact_ms is True and ctl_plug_off.compact_ms is False
    assert _contains_forbidden_ref(ctl_plug) is None


# ==============================================================================
# 5. CPU Wall-Time `act()` Speedup Benchmark on `24x10` & `48x20`
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(24, 10), (48, 20)])
def test_controller_compact_ms_cpu_act_speedup_benchmark(shape_cm: tuple[int, int]) -> None:
    """Benchmark steady-state CPU `AIOM6PublicController.act()` speedup on `24x10` and `48x20`."""
    C, M = shape_cm
    pol = _make_policy(
        seed=7610 + C,
        d_ch=128,
        d_edge=64,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        max_lag=16,
        temp_window=16,
    )
    batch, st0 = _build_known_sign_batch(C, M, wired=False, seed=7620 + C, batch_size=2)
    spec = batch.public_spec(units="physical", unpaired=False)

    n_warm, n_bench = 4, 16
    obs_seq = []
    st = st0.clone()
    for k in range(n_warm + n_bench):
        obs_seq.append(observe(batch, st, k, units="physical", unpaired=False))
        st, _ = step(batch, st, torch.zeros((batch.n, batch.nmv), dtype=batch.dtype), k, calm=True, unpermute=True)

    ctl_d = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=False)
    ctl_c = AIOM6PublicController(pol, device="cpu", units="physical", compact_ms=True)
    ctl_d.reset(spec)
    ctl_c.reset(spec)

    # Warmup + parity check on first `n_warm` ticks
    max_diff = 0.0
    for k in range(n_warm):
        ad = ctl_d.act(obs_seq[k])
        ac = ctl_c.act(obs_seq[k])
        max_diff = max(max_diff, float((ac - ad).abs().max().item()))
    assert ctl_c._episode_compact_ms is True and ctl_d._episode_compact_ms is False
    assert max_diff < 1e-6, f"Benchmark warmup parity failed on {C}x{M}: {max_diff:.3e}"

    # Interleave 3 benchmark rounds (resetting to identical warmup state) to eliminate OS/CI jitter bias
    dual_times: list[float] = []
    comp_times: list[float] = []
    bench_diff = 0.0
    for r in range(3):
        ctl_d.reset(spec)
        ctl_c.reset(spec)
        for k in range(n_warm):
            ctl_d.act(obs_seq[k])
            ctl_c.act(obs_seq[k])
        if r % 2 == 0:
            t0 = time.perf_counter()
            acts_d = [ctl_d.act(obs_seq[k]) for k in range(n_warm, n_warm + n_bench)]
            dual_times.append((time.perf_counter() - t0) / n_bench)
            t0 = time.perf_counter()
            acts_c = [ctl_c.act(obs_seq[k]) for k in range(n_warm, n_warm + n_bench)]
            comp_times.append((time.perf_counter() - t0) / n_bench)
        else:
            t0 = time.perf_counter()
            acts_c = [ctl_c.act(obs_seq[k]) for k in range(n_warm, n_warm + n_bench)]
            comp_times.append((time.perf_counter() - t0) / n_bench)
            t0 = time.perf_counter()
            acts_d = [ctl_d.act(obs_seq[k]) for k in range(n_warm, n_warm + n_bench)]
            dual_times.append((time.perf_counter() - t0) / n_bench)
        bench_diff = max(bench_diff, max(float((ac - ad).abs().max().item()) for ac, ad in zip(acts_c, acts_d)))

    dt_dual = sorted(dual_times)[1]
    dt_comp = sorted(comp_times)[1]
    speedup = dt_dual / max(dt_comp, 1e-9)
    print(
        f"\n[bench {C}x{M} controller.act] dual(2M)={dt_dual*1e3:.2f}ms/tick, "
        f"compact(M)={dt_comp*1e3:.2f}ms/tick, speedup={speedup:.2f}x, max_diff={bench_diff:.3e}"
    )
    assert bench_diff < 1e-6, f"Benchmark parity failed on {C}x{M}: {bench_diff:.3e}"
    assert speedup > 1.15, (
        f"Expected >1.15x CPU act() speedup on {C}x{M}, got {speedup:.2f}x "
        f"(dual={dt_dual*1e3:.2f}ms vs compact={dt_comp*1e3:.2f}ms)"
    )
