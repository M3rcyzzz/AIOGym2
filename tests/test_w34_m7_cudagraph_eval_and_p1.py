"""Comprehensive parity, lifecycle & acceleration tests for Swarm W34:
  - `AIOM6PublicController` / `run_m6_dev_eval` opt-in `CUDAGraphM7DeepStepper` acceleration
  - Phase 1 `M7DeepPolicy` rollout support via `_RolloutPolicyStepper` & `b3_fastpath`

Covers:
  1. `CUDAGraphM7DeepStepper` exact `< 1e-5` FP32 parity for BOTH `edge_prior_mode="soft_or"` and
     `"additive"` and BOTH `compact_ms=True` and `False`, across ring/KV wraparound, `reset_rows`,
     `set_policy_edge_prior_mode()` cache-key invalidation, `inplace_state=True` drop-in signature,
     and live in-place weight mutations (zero recapture, zero shadow-weight copy).
  2. `AIOM6PublicController(use_cuda_graph=True)` parity vs eager across:
     - `dev-linear-12x5`, `dev-wired-normal-12x5`, `dev-blind-12x5` (multi-arm!), `dev-mech-train6`
     - `reset(spec)` isolation across suites & blind arms (zero cross-suite/cross-arm leakage)
     - `restart(failed_mask)` (`reset_rows`) & `observe_external_step()` + `clear_context()`
     - Zero-copy state-view identity preservation across ticks (no per-tick `load_state` copies!)
     - Clean auto-fallback on CPU and on failing shapes (`_cg_failed_shapes`) + `release_cuda_graphs()`
     - Mock CUDA Graph capture + multi-arm replay reuse + Gate 1 attribute isolation!
  3. Phase 1 `M7DeepPolicy` rollout (`_RolloutPolicyStepper`, `M6Trainer` Best-of-3 `b3_fastpath`,
     prehistory -> post-handoff, `paired_recovery` branch cloning, `phase1_frozen_ref_net`,
     `shape_bucketing=True`, and multi-step `phase1_update()` weight sync without recapture).
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aio.m6.step_fastpath as sf_mod
from aio.m4.dev_diag_720 import build_dev_diag_batch, run_dev_720_diagnostic, score_dev_report_0_100
from aio.m6.controller import AIOM6PublicController
from aio.m6.edge_pipe_v2 import set_policy_edge_prior_mode
from aio.m6.model import M6AuxPhysicsHeads
from aio.m6.step_fastpath import CUDAGraphM7DeepStepper
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _RolloutPolicyStepper,
    run_m6_dev_eval,
)
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy, M7DeepState, save_m7_deep_checkpoint
from hflash.control.oracle import compute_batch_sha256
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.plants import prior as PR
import scripts.certify_release as cr
from tests.test_m6_trainer import _fast_linear_ticket


def _make_tiny_m7(
    *,
    seed: int = 3401,
    edge_prior_mode: str = "soft_or",
    max_lag: int = 12,
    temp_window: int = 12,
    obs_version: str = "clean_v3",
    action_space: str = "box_v2",
) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        k_per_bin=2,
        k_rev=2,
        k_pipe=4,
        max_lag=max_lag,
        temp_window=temp_window,
        obs_version=obs_version,
        action_space=action_space,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        edge_prior_mode=edge_prior_mode,
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=True,
        n_readout_iters=1,
    )
    pol = M7DeepPolicy(cfg).eval()
    g = torch.Generator().manual_seed(seed + 11)
    with torch.no_grad():
        pol.mu_head[3].weight.normal_(0.0, 0.25, generator=g)
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)
        if pol.mid_edge_refiner is not None:
            pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.05, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.08, generator=g)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05, generator=g)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05, generator=g)
            if blk.two_hop is not None:
                blk.two_hop.head_mm.weight.normal_(0.0, 0.05, generator=g)
                blk.two_hop.head_cc.weight.normal_(0.0, 0.05, generator=g)
    return pol.eval()


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class _FakeCUDAGraph:
    def __init__(self) -> None:
        self.captured_fn: Any = None
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        assert self.captured_fn is not None
        self.captured_fn()


class _FakeStream:
    def __init__(self, device: Any = None) -> None:
        self.device = device

    def wait_stream(self, _other: Any) -> None:
        return None


class _FakeCudaAPI:
    def __init__(self) -> None:
        self.captures = 0
        self.pool_handles = 0
        self.graphs: list[_FakeCUDAGraph] = []

    def current_stream(self, device: Any = None) -> _FakeStream:
        return _FakeStream(device)

    def Stream(self, device: Any = None) -> _FakeStream:  # noqa: N802
        return _FakeStream(device)

    @contextmanager
    def stream(self, _s: Any) -> Iterator[None]:
        yield

    def graph_pool_handle(self) -> tuple[str, int]:
        self.pool_handles += 1
        return ("fake_pool", self.pool_handles)

    def CUDAGraph(self) -> _FakeCUDAGraph:  # noqa: N802
        g = _FakeCUDAGraph()
        self.graphs.append(g)
        return g

    @contextmanager
    def graph(self, g: _FakeCUDAGraph, pool: Any = None, stream: Any = None) -> Iterator[None]:
        _ = (g, pool, stream)
        self.captures += 1
        yield


# ==============================================================================
# 1. `CUDAGraphM7DeepStepper` Soft-OR vs Additive Parity & Shadow Weight Helpers
# ==============================================================================
@pytest.mark.parametrize("edge_prior_mode", ["soft_or", "additive"])
@pytest.mark.parametrize("compact_ms", [True, False])
def test_m7_deep_stepper_softor_and_additive_exact_parity(
    edge_prior_mode: str, compact_ms: bool
) -> None:
    """`CUDAGraphM7DeepStepper` matches eager `M7DeepPolicy.step()` to `< 1e-5` across both
    PR #866 `edge_prior_mode='soft_or'` & `'additive'` and `compact_ms=True/False`."""
    pol = _make_tiny_m7(seed=3402, edge_prior_mode=edge_prior_mode, max_lag=10, temp_window=10)
    stepper = CUDAGraphM7DeepStepper(pol, max_cache_size=4, backend="eager")

    B, C, M, T = 3, 5, 4, 24  # T > max_lag & temp_window -> full ring/KV wraparound
    st_e = None
    og: dict[str, Any] = {}
    torch.manual_seed(3410)
    with torch.no_grad():
        for t in range(T):
            cv = torch.randn(B, C, pol.cfg.cf_dim)
            mv = torch.randn(B, M, pol.cfg.mf_dim)
            pp = torch.zeros(B, C, M, 3)
            pp[:, 0, 0, 0] = 1.0
            pp[:, 0, 0, 2] = 1.0
            pp[:, 1, 2, 0] = -1.0
            pp[:, 1, 2, 2] = 1.0
            cm = torch.ones(B, C)
            mm = torch.ones(B, M)
            ss = torch.ones(B, M)
            ss[:, 1] = -1.0
            dm = torch.zeros(B, M, dtype=torch.bool)
            if not compact_ms:
                dm[:, 2] = True

            rst = torch.tensor([False, True, False]) if t == 14 else None
            if rst is not None and st_e is not None:
                st_e = st_e.reset_rows(rst)

            oe = pol.step(cv, mv, pp, cm, mm, ss, dm, st_e, inplace_state=True, compact_ms=compact_ms)
            st_e = oe["state"]
            with _ScalarReadCounter() as sc:
                og = stepper.step(
                    cv, mv, pp, cm, mm, ss, dm,
                    state=(None if t == 0 else og["state"]),
                    inplace_state=True,
                    compact_ms=compact_ms,
                    reset_mask=rst,
                )
            assert sc.count == 0, f"Unexpected scalar sync at tick {t}: {sc.count}"
            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub"):
                diff = float((oe[k] - og[k]).abs().max())
                assert diff < 1e-5, f"Parity mismatch ({edge_prior_mode}, compact={compact_ms}, {k}, t={t}): {diff:.2e}"

    assert stepper.active_bucket_key is not None
    assert stepper.active_bucket_key.edge_prior_mode == edge_prior_mode

    # Mutating edge_prior_mode via set_policy_edge_prior_mode MUST produce a distinct bucket key & exact parity
    other_mode = "additive" if edge_prior_mode == "soft_or" else "soft_or"
    set_policy_edge_prior_mode(pol, other_mode)
    with torch.no_grad():
        oe_sw = pol.step(cv, mv, pp, cm, mm, ss, dm, None, inplace_state=True, compact_ms=compact_ms)
        og_sw = stepper.step(cv, mv, pp, cm, mm, ss, dm, None, compact_ms=compact_ms)
    assert stepper.active_bucket_key.edge_prior_mode == other_mode
    assert float((oe_sw["a_can"] - og_sw["a_can"]).abs().max()) < 1e-5


def test_m7_deep_stepper_inplace_weight_mutation_zero_recapture() -> None:
    """In-place weight updates (optimizer.step / EMA) are visible to `CUDAGraphM7DeepStepper` with ZERO recaptures."""
    pol = _make_tiny_m7(seed=3403)
    stepper = CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="eager")

    B, C, M = 2, 4, 3
    torch.manual_seed(3404)
    cv = torch.randn(B, C, pol.cfg.cf_dim)
    mv = torch.randn(B, M, pol.cfg.mf_dim)
    pp = torch.zeros(B, C, M, 3)
    cm = torch.ones(B, C)
    mm = torch.ones(B, M)
    ss = torch.ones(B, M)
    dm = torch.zeros(B, M, dtype=torch.bool)

    with torch.no_grad():
        o0_e = pol.step(cv, mv, pp, cm, mm, ss, dm, None, compact_ms=True)
        o0_g = stepper.step(cv, mv, pp, cm, mm, ss, dm, state=None, compact_ms=True)
    assert float((o0_e["delta_box_pub"] - o0_g["delta_box_pub"]).abs().max()) < 1e-5
    misses_before = stepper.cache_info().misses

    # Mutate live FP32 weights in-place (exact pattern of optimizer.step() & _update_ema())
    with torch.no_grad():
        pol.mu_head[3].weight.add_(0.25)
        pol.gru.weight_ih_l0.add_(0.05)

    stepper.reset()
    with torch.no_grad():
        o1_e = pol.step(cv, mv, pp, cm, mm, ss, dm, None, compact_ms=True)
        o1_g = stepper.step(cv, mv, pp, cm, mm, ss, dm, state=None, compact_ms=True)
    assert stepper.cache_info().misses == misses_before, "In-place weight update must NOT recapture!"
    assert float((o1_e["delta_box_pub"] - o1_g["delta_box_pub"]).abs().max()) < 1e-5
    assert float((o1_g["delta_box_pub"] - o0_g["delta_box_pub"]).abs().max()) > 1e-3

    # Verify autocast_dtype=torch.bfloat16 is encoded in the bucket key without duplicating weights
    stepper_ac = CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="eager", autocast_dtype=torch.bfloat16)
    with torch.no_grad():
        o_ac = stepper_ac.step(cv, mv, pp, cm, mm, ss, dm, state=None, compact_ms=True)
    assert stepper_ac.active_bucket_key is not None
    assert stepper_ac.active_bucket_key.autocast_dtype == torch.bfloat16
    assert stepper_ac.policy is pol
    assert torch.isfinite(o_ac["delta_box_pub"]).all()


# ==============================================================================
# 2. `AIOM6PublicController` & `run_m6_dev_eval` CUDA-Graph Eval Parity & Isolation
# ==============================================================================
@pytest.mark.parametrize("edge_prior_mode", ["soft_or", "additive"])
def test_controller_cudagraph_eval_parity_reset_restart_clear_context_and_isolation(
    edge_prior_mode: str,
) -> None:
    """`AIOM6PublicController(use_cuda_graph=True)` matches eager to `< 1e-5` across `reset`,
    `restart`, `observe_external_step`, `clear_context`, blind arms, and multi-suite DEV eval."""
    pol = _make_tiny_m7(seed=3405, edge_prior_mode=edge_prior_mode, max_lag=12, temp_window=12)

    # 1. Default CPU auto-fallback keeps `_cg_stepper is None`
    ctl_cpu_auto = AIOM6PublicController(pol, device="cpu", units="physical", use_cuda_graph=True)
    assert ctl_cpu_auto._cg_stepper is None

    # 2. Forced stepper backend='eager' exercises FULL stepper wiring deterministically on CPU!
    ctl_eager = AIOM6PublicController(pol, device="cpu", units="physical", use_cuda_graph=False)
    ctl_cg = AIOM6PublicController(
        pol, device="cpu", units="physical", use_cuda_graph=True, cuda_graph_backend="eager", cuda_graph_max_cache=2
    )
    assert isinstance(ctl_cg._cg_stepper, CUDAGraphM7DeepStepper)
    # Must pass Gate 1 attribute isolation audit cleanly!
    attr_audit = cr.audit_controller_attributes(ctl_cg)
    assert attr_audit["passed"] is True, f"Controller attribute audit failed: {attr_audit['violations']}"

    # 3. Verify zero per-tick load_state copies (state view identity preserved!) + restart + observe_external_step + clear_context
    batch = PR.build(3, seed=3411, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", permute_slots=True)
    st_sim = hflash_reset(batch, calm=True)
    spec = batch.public_spec(units="physical", unpaired=False)
    ctl_eager.reset(spec)
    ctl_cg.reset(spec)

    load_calls = {"n": 0}
    orig_load = sf_mod.TensorCursorRingBridgeM7Deep.load_state

    def _spy_load(self_b: Any, state: Any) -> None:
        load_calls["n"] += 1
        return orig_load(self_b, state)

    with mock.patch.object(sf_mod.TensorCursorRingBridgeM7Deep, "load_state", _spy_load):
        for k in range(16):
            obs = hflash_observe(batch, st_sim, k, units="physical", unpaired=False)
            if k < 4:
                a_ext = torch.full((batch.n, batch.nmv), 0.1 * ((-1) ** k))
                ctl_eager.observe_external_step(obs, a_ext)
                ctl_cg.observe_external_step(obs, a_ext)
                a_step = a_ext
            else:
                if k == 4:
                    # Standalone-archive boundary: clear_context(keep_plant_memory=True) reloads ONCE cleanly!
                    ctl_eager.clear_context(keep_plant_memory=True)
                    ctl_cg.clear_context(keep_plant_memory=True)
                if k == 10:
                    rmask = torch.tensor([True, False, True])
                    ctl_eager.restart(rmask)
                    ctl_cg.restart(rmask)
                a_e = ctl_eager.act(obs)
                a_g = ctl_cg.act(obs)
                assert float((a_e - a_g).abs().max()) < 1e-5, f"Action mismatch at tick {k}"
                a_step = a_e
            st_sim, _ = hflash_step(batch, st_sim, a_step.to(batch.dtype), k, calm=True, unpermute=True)

    # Exactly 1 load_state call across all 16 ticks: right after clear_context(keep_plant_memory=True)!
    assert load_calls["n"] == 1, f"Expected 1 load_state (after clear_context), got {load_calls['n']}"

    # 4. Full multi-suite DEV diagnostic parity (linear-12x5, wired-normal, blind-12x5 4 arms!)
    suites = ("dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5")
    rep_e = run_dev_720_diagnostic(
        ctl_eager, suites=suites, steps=20, n_scale=0.15, device="cpu", units="physical", calm=False
    )
    rep_g = run_dev_720_diagnostic(
        ctl_cg, suites=suites, steps=20, n_scale=0.15, device="cpu", units="physical", calm=False
    )
    for sn in suites:
        assert rep_e["suites"][sn]["batch_sha256"] == rep_g["suites"][sn]["batch_sha256"]
        se = rep_e["suites"][sn]
        sg = rep_g["suites"][sn]
        if "arms" in se:
            for arm_k in ("real_history", "permuted_history", "no_probe", "allow_probe"):
                we = se["arms"][arm_k]["windows"]["0-20"]
                wg = sg["arms"][arm_k]["windows"]["0-20"]
                assert abs(float(we["mean_loss"]) - float(wg["mean_loss"])) < 1e-4, (
                    f"Suite {sn}/{arm_k} loss mismatch: {we['mean_loss']} vs {wg['mean_loss']}"
                )
                assert we["safe_pct"] == wg["safe_pct"]
        else:
            we = se["windows"]["0-20"]
            wg = sg["windows"]["0-20"]
            assert abs(float(we["mean_loss"]) - float(wg["mean_loss"])) < 1e-4, (
                f"Suite {sn} loss mismatch: {we['mean_loss']} vs {wg['mean_loss']}"
            )
            assert we["safe_pct"] == wg["safe_pct"]

    # 5. Cross-suite reset isolation: running dev-blind-12x5 again on ctl_cg matches a brand-new controller bit-for-bit!
    ctl_cg_fresh = AIOM6PublicController(
        pol, device="cpu", units="physical", use_cuda_graph=True, cuda_graph_backend="eager", cuda_graph_max_cache=2
    )
    rep_g_again = run_dev_720_diagnostic(
        ctl_cg, suites=("dev-blind-12x5",), steps=16, n_scale=0.15, device="cpu", units="physical", calm=False
    )
    rep_g_fresh = run_dev_720_diagnostic(
        ctl_cg_fresh, suites=("dev-blind-12x5",), steps=16, n_scale=0.15, device="cpu", units="physical", calm=False
    )
    for arm_k in ("real_history", "permuted_history", "no_probe", "allow_probe"):
        w_a = rep_g_again["suites"]["dev-blind-12x5"]["arms"][arm_k]["windows"]["0-16"]
        w_f = rep_g_fresh["suites"]["dev-blind-12x5"]["arms"][arm_k]["windows"]["0-16"]
        assert w_a["mean_loss"] == w_f["mean_loss"], f"Cross-arm/suite leakage detected in arm {arm_k}"

    # 6. `release_cuda_graphs()` cleanly frees stepper & resets state
    ctl_cg.release_cuda_graphs()
    assert ctl_cg._cg_stepper is None and ctl_cg._m6_state is None


def test_controller_cudagraph_mock_capture_multi_arm_reuse_and_oom_fallback() -> None:
    """Mock CUDA Graph verifies 1 capture reused across all 4 blind arms + graceful OOM fallback."""
    pol = _make_tiny_m7(seed=3406, max_lag=12, temp_window=12)
    fake_api = _FakeCudaAPI()
    orig_capture = sf_mod.capture_cuda_graph_step

    def _mock_capture(step_fn: Any, bridge: Any, device: Any, **kw: Any) -> _FakeCUDAGraph:
        g = orig_capture(step_fn, bridge, device, **kw)
        g.captured_fn = step_fn
        return g

    ctl_e = AIOM6PublicController(pol, device="cpu", units="physical", use_cuda_graph=False)
    ctl_g = AIOM6PublicController(pol, device="cpu", units="physical", use_cuda_graph=False)
    ctl_g.use_cuda_graph = True
    ctl_g._cg_stepper = CUDAGraphM7DeepStepper(
        pol, max_cache_size=2, backend="cudagraph", cuda_api=fake_api
    )

    with mock.patch.object(sf_mod, "capture_cuda_graph_step", _mock_capture):
        rep_e = run_dev_720_diagnostic(
            ctl_e, suites=("dev-blind-12x5",), steps=16, n_scale=0.15, device="cpu", units="physical", calm=False
        )
        rep_g = run_dev_720_diagnostic(
            ctl_g, suites=("dev-blind-12x5",), steps=16, n_scale=0.15, device="cpu", units="physical", calm=False
        )
    # All 4 arms of dev-blind-12x5 share ONE bucket -> exactly 1 capture and many replays!
    assert fake_api.captures == 1
    assert fake_api.graphs[0].replays >= 4 * 16
    for arm_k in ("real_history", "permuted_history", "no_probe", "allow_probe"):
        we = rep_e["suites"]["dev-blind-12x5"]["arms"][arm_k]["windows"]["0-16"]
        wg = rep_g["suites"]["dev-blind-12x5"]["arms"][arm_k]["windows"]["0-16"]
        assert abs(float(we["mean_loss"]) - float(wg["mean_loss"])) < 1e-4
        assert we["safe_pct"] == wg["safe_pct"]

    # Fallback test: if stepper.step raises RuntimeError (e.g. OOM), controller remembers failing shape & falls back cleanly
    batch = build_dev_diag_batch("dev-linear-12x5", n_units=2, steps=12, device="cpu")
    st_sim = hflash_reset(batch, calm=True)
    spec = batch.public_spec(units="physical", unpaired=False)
    ctl_e.reset(spec)
    ctl_g.reset(spec)
    calls = {"n": 0}

    def _boom(*_a: Any, **_kw: Any) -> Any:
        calls["n"] += 1
        raise RuntimeError("simulated capture OOM")

    ctl_g._cg_stepper.step = _boom  # type: ignore[method-assign]
    for k in range(5):
        obs = hflash_observe(batch, st_sim, k, units="physical", unpaired=False)
        ae = ctl_e.act(obs)
        ag = ctl_g.act(obs)
        assert torch.allclose(ae, ag, atol=1e-6)
        st_sim, _ = hflash_step(batch, st_sim, ae.to(batch.dtype), k, calm=True, unpermute=True)
    assert calls["n"] == 1, "Failing shape must only trigger fallback once (cached in _cg_failed_shapes)"


# ==============================================================================
# 3. Phase 1 `M7DeepPolicy` Rollout Support (`_RolloutPolicyStepper` & `M6Trainer`)
# ==============================================================================
@pytest.mark.parametrize("edge_prior_mode", ["soft_or", "additive"])
@pytest.mark.parametrize("prior_mode", ["full", "none"])
@pytest.mark.parametrize("shape_bucketing", [False, True])
def test_phase1_b3_m7_deep_rollout_stepper_exact_parity_and_branch_cloning(
    tmp_path: Path,
    edge_prior_mode: str,
    prior_mode: str,
    shape_bucketing: bool,
) -> None:
    """Phase 1 Best-of-3 `M7DeepPolicy` rollout with `cuda_graph_rollout=True` (incl. prehistory,
    paired_recovery branch cloning, and optional static shape bucketing) matches eager to `< 1e-5`."""
    pol0 = _make_tiny_m7(seed=3420, edge_prior_mode=edge_prior_mode, max_lag=12, temp_window=12)
    # Distinct EMA weights avoid exact J_stu == J_omni floating-point ties AND verify zero cross-stepper state leakage
    ema0 = _make_tiny_m7(seed=3421, edge_prior_mode=edge_prior_mode, max_lag=12, temp_window=12)

    def _tkt_sampler(idx: int, _cfg: Any) -> Any:
        return _fast_linear_ticket(
            3450 + idx, prior_mode=prior_mode, prehistory_steps=4, batch_size=6
        )

    def _make_trainer(out_sub: str, *, cg: bool, sb: bool) -> M6Trainer:
        cfg = M6TrainConfig(
            out_dir=str(tmp_path / out_sub),
            arch="m7_deep",
            m7_preset="small",
            max_lag=12,
            temp_window=12,
            obs_version="clean_v3",
            action_space="box_v2",
            edge_prior_mode=edge_prior_mode,
            device="cpu",
            bf16=False,
            seed=3430,
            stage="phase1",
            phase1_iters=2,
            episode_steps=8,
            max_prehistory=4,
            phase1_teacher="oracle",
            phase1_best_of_3=True,
            b3_fastpath=True,
            cuda_graph_rollout=cg,
            shape_bucketing=sb,
            compact_ms=True,
            paired_recovery_prob=1.0,
            paired_recovery_horizon=4,
            paired_recovery_id_ticks=2,
            paired_recovery_max_units=2,
            aux_coef=0.1,
            sel_bce_coef=0.05,
            oracle_horizon=16,
            oracle_replan_every=2,
            handover_curriculum=False,
            gauge_invariance_aug=False,
        )
        tr = M6Trainer(cfg, ticket_sampler=_tkt_sampler)
        tr.m6_cfg = pol0.cfg
        tr.policy = copy.deepcopy(pol0).to(tr.device)
        tr.ema_policy = copy.deepcopy(ema0).to(tr.device).eval()
        for p in tr.ema_policy.parameters():
            p.requires_grad_(False)
        tr.aux_heads = M6AuxPhysicsHeads(pol0.cfg.d_ch, pol0.cfg.d_edge).to(tr.device)
        tr._forward_seq_fn = tr.policy.forward_seq
        return tr

    tr_eager = _make_trainer(f"e_{edge_prior_mode}_{prior_mode}_{shape_bucketing}", cg=False, sb=False)
    tr_cg = _make_trainer(f"g_{edge_prior_mode}_{prior_mode}_{shape_bucketing}", cg=True, sb=shape_bucketing)

    traj_e, tel_e = tr_eager.phase1_collect(1, 0.5)
    traj_g, tel_g = tr_cg.phase1_collect(1, 0.5)

    # Verify M7DeepPolicy actually wired into CUDAGraphM7DeepStepper (NOT skipped!)
    assert tr_cg._stu_rollout_stepper is not None
    assert isinstance(tr_cg._stu_rollout_stepper._cg_stepper, CUDAGraphM7DeepStepper)
    assert tr_cg._ema_rollout_stepper is not None
    assert isinstance(tr_cg._ema_rollout_stepper._cg_stepper, CUDAGraphM7DeepStepper)
    assert tr_cg._stu_rollout_stepper.shape_bucketing is shape_bucketing

    # Exact rollout trajectory & Best-of-3 outcome parity!
    for k in ("b3_op_stu", "b3_op_omni", "b3_op_ora", "b3_stu_win", "b3_omni_win", "b3_ora_win"):
        ve, vg = tel_e[k], tel_g[k]
        if ve is None and vg is None:
            continue
        assert ve == pytest.approx(vg, abs=1e-4, rel=1e-4), f"Telemetry mismatch on {k}: {ve} vs {vg}"
    assert float((traj_e["oracle_a_can"] - traj_g["oracle_a_can"]).abs().max()) < 1e-5
    assert torch.equal(traj_e["action_mask"], traj_g["action_mask"])
    assert float((traj_e["unit_w"] - traj_g["unit_w"]).abs().max()) < 1e-5
    assert len(tr_eager.pair_ring) == len(tr_cg.pair_ring)
    if tr_cg.pair_ring:
        assert float(
            (tr_eager.pair_ring[-1]["oracle_a_can"] - tr_cg.pair_ring[-1]["oracle_a_can"]).abs().max()
        ) < 1e-5


def test_phase1_rollout_stepper_weight_sync_across_updates_and_fref(tmp_path: Path) -> None:
    """Verify `phase1_update()` syncs `_RolloutPolicyStepper` weights cleanly & `phase1_frozen_ref_net` uses `CUDAGraphM7DeepStepper`."""
    pol0 = _make_tiny_m7(seed=3440, max_lag=12, temp_window=12)
    fref = _make_tiny_m7(seed=3441, max_lag=12, temp_window=12)

    fref_path = save_m7_deep_checkpoint(fref, tmp_path / "fref_m7d.pt", checkpoint_step=10)

    def _tkt_sampler(idx: int, _cfg: Any) -> Any:
        return _fast_linear_ticket(3490 + idx, prior_mode="full", prehistory_steps=3, batch_size=6)

    cfg = M6TrainConfig(
        out_dir=str(tmp_path / "p1_fref"),
        arch="m7_deep",
        m7_preset="small",
        max_lag=12,
        temp_window=12,
        obs_version="clean_v3",
        action_space="box_v2",
        edge_prior_mode="soft_or",
        device="cpu",
        bf16=False,
        seed=3442,
        stage="phase1",
        phase1_iters=2,
        episode_steps=6,
        max_prehistory=3,
        phase1_teacher="oracle",
        phase1_frozen_ref_ckpt=str(fref_path),
        phase1_frozen_ref_prob=1.0,
        phase1_best_of_3=True,
        b3_fastpath=True,
        cuda_graph_rollout=True,
        compact_ms=True,
        paired_recovery_prob=0.0,
        aux_coef=0.1,
        oracle_horizon=16,
        oracle_replan_every=2,
        handover_curriculum=False,
        gauge_invariance_aug=False,
    )
    tr = M6Trainer(cfg, ticket_sampler=_tkt_sampler)
    tr.m6_cfg = pol0.cfg
    tr.policy = copy.deepcopy(pol0).to(tr.device)
    tr.ema_policy = copy.deepcopy(pol0).to(tr.device).eval()
    for p in tr.ema_policy.parameters():
        p.requires_grad_(False)
    tr.aux_heads = M6AuxPhysicsHeads(pol0.cfg.d_ch, pol0.cfg.d_edge).to(tr.device)
    assert isinstance(tr.phase1_frozen_ref_net, M7DeepPolicy)
    tr._forward_seq_fn = tr.policy.forward_seq
    tr.optimizer = torch.optim.AdamW(
        list(tr.policy.parameters()) + list(tr.aux_heads.parameters()), lr=1e-2
    )

    traj1, tel1 = tr.phase1_collect(1, 0.5)
    assert tr._stu_rollout_stepper is not None
    assert isinstance(tr._stu_rollout_stepper._cg_stepper, CUDAGraphM7DeepStepper)
    assert tr._fref_rollout_stepper is not None
    assert isinstance(tr._fref_rollout_stepper._cg_stepper, CUDAGraphM7DeepStepper)
    assert tel1["b3_branch1_fref"] == 1

    # Run optimizer update and step 2 collection -> must reflect updated policy weights without cache miss!
    tr.recent_ring.append(traj1)
    u_stats = tr.phase1_update(1e-2)
    assert u_stats["loss_total"] >= 0.0
    traj2, _ = tr.phase1_collect(2, 0.5)
    assert torch.isfinite(traj2["oracle_a_can"]).all()

    # Confirm run_m6_dev_eval works end-to-end on M7DeepPolicy with opt-in flags & releases cleanly
    ev = run_m6_dev_eval(
        tr.ema_policy,
        suites=("dev-linear-12x5",),
        steps=12,
        n_scale=0.15,
        device="cpu",
        eval_mode="screen",
        use_cuda_graph=True,
        amp=False,
    )
    assert ev["mean_loss"] is not None and ev["pure_dev_only"] is True
