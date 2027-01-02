"""Regression & acceleration tests for Swarm W31 (`RLOOV2Trainer` fixes & `M7DeepPolicy` step fastpath).

Covers:
  1. Bug fix: `_write_config_json()` with `--anchor-active-mode ema` (removed stray `last_payload`
     NameError) + `save_checkpoint()` / `--resume AUTO` exact reload of `active_anchor_model` &
     EMA refresh counters.
  2. Spot preemption safety: graceful `SIGTERM` handler in `RLOOV2Trainer.train()` (both
     mid-rollout abort before update and post-update clean exit skipping eval), atomic `last.pt`
     checkpointing, `_trim_jsonl_after_step` resilience, CLI exit code `143` -> `0`, and exact
     `--resume AUTO` continuation with zero duplicate `metrics.jsonl` steps.
  3. Scoped TF32 (`_cuda_tf32_matmul_scope`) wrapping `step_update_multi()` and
     `evaluate_anchor_loss()` without leaking into HFlash rollouts or DEV evaluations.
  4. `CUDAGraphM7DeepStepper` + `pad_m7_deep_state` / `unpad_m7_deep_state` exact `< 1e-5` FP32
     parity across wraparound, `compact_ms=True/False`, `reset_rows`, `M -> 2*M` promotion,
     custom `box_v2` coeffs, `single_slot_mv=True`, zero `.item()` syncs, and mock CUDA Graph capture.
  5. `M7DeepPolicy.compile_modules(seq=True, step=True)` (incl. `BiCausalNormEdgePipe` step
     compilation) multi-shape parity, zero Dynamo graph breaks, Triton-missing fallback, and
     end-to-end `RLOOV2Trainer` static-bucketed compilation with zero repeat recompiles.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import math
import os
from pathlib import Path
import signal
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aio.m6.rloo_v2_trainer as rloo_v2_mod
from aio.m6.rloo_v2_trainer import (
    RLOO_V2_TRAIN_SEED_MIN,
    RLOOV2TrainConfig,
    RLOOV2Trainer,
    _trim_jsonl_after_step,
    build_hflash_linear_arena_batch,
)
from aio.m6.shape_bucket import (
    DEFAULT_SHAPE_BUCKETS,
    build_shape_bucket_spec,
    pad_m6_seq_inputs,
    pad_m6_step_inputs,
    pad_m7_deep_state,
    unpad_m6_seq_outputs,
    unpad_m6_step_outputs,
    unpad_m7_deep_state,
)
from aio.m6.step_fastpath import CUDAGraphM7DeepStepper
from aio.m6.trainer import _cuda_tf32_matmul_scope
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from scripts import train_m6_rloo_v2 as cli_mod
from tests.test_m6_trainer import _fast_linear_ticket


def _make_tiny_m7(
    *,
    seed: int = 3101,
    max_lag: int = 16,
    temp_window: int = 16,
    single_slot_mv: bool = False,
    box_v2_linear: float = 0.25,
    box_v2_cubic: float = 0.25,
    activate_zero_init: bool = True,
) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="small",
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
        obs_version="clean_v3",
        action_space="box_v2",
        selective_graph=True,
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=True,
        n_readout_iters=1,
        single_slot_mv=single_slot_mv,
        box_v2_linear=box_v2_linear,
        box_v2_cubic=box_v2_cubic,
    )
    pol = M7DeepPolicy(cfg).eval()
    if activate_zero_init:
        with torch.no_grad():
            if pol.ms_ema is not None:
                pol.ms_ema.out_proj.weight.normal_(0.0, 0.05)
            if pol.mid_edge_refiner is not None:
                pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.05)
            if pol.latent_readout is not None:
                pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.05)
            for blk in pol.blocks:
                if blk.two_hop is not None:
                    blk.two_hop.head_mm.weight.normal_(0.0, 0.05)
                    blk.two_hop.head_cc.weight.normal_(0.0, 0.05)
    return pol


def _tiny_ticket_sampler(idx: int, _cfg: RLOOV2TrainConfig) -> Any:
    return _fast_linear_ticket(200 + idx, prior_mode="full", prehistory_steps=2, batch_size=2)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class _LocalScalarDenseCounter(TorchDispatchMode):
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
        self.pools_seen: list[Any] = []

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
        self.captures += 1
        self.pools_seen.append(pool)
        # Capture by executing the body once (during capture) and recording a wrapper
        # Note: capture_cuda_graph_step passes `step_fn` inside the with-block; we let it execute
        # once normally, and record a flag so replay works in our dedicated replay hook below.
        yield


# ==============================================================================
# 1. Fix #1: `--anchor-active-mode ema` `_write_config_json` + Checkpoint Resume
# ==============================================================================
def test_ema_anchor_write_config_save_and_resume_auto_roundtrip(tmp_path: Path) -> None:
    """Fix #1: `_write_config_json`, `save_checkpoint`, and `--resume AUTO` work cleanly with `anchor_active_mode='ema'`."""
    out_dir = tmp_path / "ema_anchor_run"
    pol0 = _make_tiny_m7(seed=3102)

    cfg1 = RLOOV2TrainConfig(
        out_dir=str(out_dir),
        arch="m7_deep",
        steps=2,
        seed=6210,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=2,
        max_explore_mvs=2,
        ppo_epochs=1,
        microbatch_units=1,
        lr=5e-3,
        ema_tau=0.5,
        anchor_active_mode="ema",
        anchor_ema_refresh_steps=2,
        anchor_weight=0.25,
        eval_mode="none",
        save_every=2,
        resume="AUTO",
    )
    tr1 = RLOOV2Trainer(cfg1, model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)
    assert tr1.active_anchor_model is not None

    # Must not raise NameError: name 'last_payload' is not defined!
    s1 = tr1.train()
    assert s1["completed_step"] == 2
    assert tr1._anchor_ema_refresh_count == 1
    assert tr1._anchor_ema_steps_since_refresh == 0

    cfg_json = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["train_cfg"]["anchor_active_mode"] == "ema"
    assert cfg_json["train_cfg"]["anchor_ema_refresh_steps"] == 2
    assert "m7_deep_cfg" in cfg_json

    ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert "active_anchor_policy_state_dict" in ck
    assert ck["anchor_ema_refresh_count"] == 1
    assert ck["anchor_ema_steps_since_refresh"] == 0

    # Active anchor refreshed from EMA must differ from Step-0 frozen anchor after 2 steps
    diffs = [
        float((p_a - p_f).abs().max())
        for p_a, p_f in zip(tr1.active_anchor_model.parameters(), tr1.anchor_model.parameters())
    ]
    assert max(diffs) > 0.0, "Expected refreshed active_anchor_model to diverge from frozen Step-0 anchor"

    saved_active_sd = {k: v.clone() for k, v in tr1.active_anchor_model.state_dict().items()}

    # Resume AUTO into a fresh trainer targeting steps=4
    cfg2 = RLOOV2TrainConfig(
        out_dir=str(out_dir),
        arch="m7_deep",
        steps=4,
        seed=6210,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=2,
        max_explore_mvs=2,
        ppo_epochs=1,
        microbatch_units=1,
        lr=5e-3,
        ema_tau=0.5,
        anchor_active_mode="ema",
        anchor_ema_refresh_steps=2,
        anchor_weight=0.25,
        eval_mode="none",
        save_every=2,
        resume="AUTO",
    )
    tr2 = RLOOV2Trainer(cfg2, model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)
    tr2.load_checkpoint(out_dir / "last.pt")
    assert tr2.active_anchor_model is not None
    assert tr2.completed_step == 2
    assert tr2._anchor_ema_refresh_count == 1
    assert tr2._anchor_ema_steps_since_refresh == 0
    for k, v in saved_active_sd.items():
        assert torch.equal(v, tr2.active_anchor_model.state_dict()[k]), f"active_anchor mismatch on {k}"

    s2 = tr2.train()
    assert s2["completed_step"] == 4
    assert tr2._anchor_ema_refresh_count == 2
    rows = _read_jsonl(out_dir / "metrics.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4]


# ==============================================================================
# 2. Fix #2: Spot Preemption Graceful `SIGTERM` Handler & Zero-Dup Resume
# ==============================================================================
def test_sigterm_mid_rollout_saves_clean_checkpoint_and_resumes_without_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #2a: Real `SIGTERM` during step 3 rollout aborts cleanly before update, saves `last.pt` @ step 2, and `--resume AUTO` finishes 1..4 with zero duplicate `metrics.jsonl` rows."""
    out_dir = tmp_path / "sigterm_mid_rollout"
    pol0 = _make_tiny_m7(seed=3103)

    def _mk_cfg(steps: int) -> RLOOV2TrainConfig:
        return RLOOV2TrainConfig(
            out_dir=str(out_dir),
            arch="m7_deep",
            steps=steps,
            seed=6211,
            device="cpu",
            bf16=False,
            grad_ckpt=False,
            batch_units=2,
            group_size=2,
            t_bptt=4,
            t_tail=2,
            max_explore_mvs=2,
            ppo_epochs=1,
            microbatch_units=1,
            eval_mode="none",
            save_every=99,  # Deliberately large so ONLY preemption saves step 2!
            resume="AUTO",
        )

    prev_handler_before = signal.getsignal(signal.SIGTERM)
    tr1 = RLOOV2Trainer(_mk_cfg(steps=4), model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)

    orig_rollout = tr1._rollout_crn_group
    rollout_calls = 0

    def _rollout_sending_sigterm(*args: Any, **kwargs: Any) -> Any:
        nonlocal rollout_calls
        rollout_calls += 1
        if rollout_calls == 3:
            # Fire a real POSIX SIGTERM right as step 3 begins rolling out!
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_rollout(*args, **kwargs)

    monkeypatch.setattr(tr1, "_rollout_crn_group", _rollout_sending_sigterm)
    s1 = tr1.train()

    # Signal handler must be restored cleanly after train() exits
    assert signal.getsignal(signal.SIGTERM) == prev_handler_before
    assert s1["preempted"] is True
    assert s1["stop_signal"] == int(signal.SIGTERM)
    assert s1["completed_step"] == 2
    assert (out_dir / "last.pt").is_file()

    ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    rows_pre = _read_jsonl(out_dir / "metrics.jsonl")
    assert [r["step"] for r in rows_pre] == [1, 2]

    # Resume AUTO must pick up at step 3 and finish step 4 cleanly with ZERO duplicate steps!
    tr2 = RLOOV2Trainer(_mk_cfg(steps=4), model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)
    s2 = tr2.train()
    assert s2["preempted"] is False
    assert s2["completed_step"] == 4
    rows_post = _read_jsonl(out_dir / "metrics.jsonl")
    assert [r["step"] for r in rows_post] == [1, 2, 3, 4]


def test_sigterm_during_update_finishes_step_skips_slow_eval_and_saves_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #2b: `SIGTERM` during `step_update_multi` finishes the atomic optimizer step, skips slow `run_eval`, writes `metrics.jsonl` once, saves `last.pt`, and resumes cleanly."""
    out_dir = tmp_path / "sigterm_post_update"
    pol0 = _make_tiny_m7(seed=3104)

    cfg = RLOOV2TrainConfig(
        out_dir=str(out_dir),
        arch="m7_deep",
        steps=4,
        seed=6212,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=2,
        max_explore_mvs=2,
        ppo_epochs=1,
        microbatch_units=1,
        eval_every=2,
        eval_mode="screen_384",
        full_eval_steps=(),
        save_every=99,
        resume="AUTO",
    )
    tr1 = RLOOV2Trainer(cfg, model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)

    eval_called = 0

    def _spy_eval(*_a: Any, **_kw: Any) -> tuple[dict[str, Any], float]:
        nonlocal eval_called
        eval_called += 1
        return {}, 0.1

    orig_upd = tr1.step_update_multi
    upd_calls = 0

    def _upd_with_sigterm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal upd_calls
        upd_calls += 1
        if upd_calls == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_upd(*args, **kwargs)

    monkeypatch.setattr(tr1, "run_eval", _spy_eval)
    monkeypatch.setattr(tr1, "step_update_multi", _upd_with_sigterm)

    s1 = tr1.train()
    assert s1["preempted"] is True
    assert s1["completed_step"] == 2
    assert eval_called == 0, "Preempted step must skip slow run_eval() to fit inside 30s Spot grace window"
    assert [r["step"] for r in _read_jsonl(out_dir / "metrics.jsonl")] == [1, 2]
    assert torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)["step"] == 2

    # Inject an orphan trailing step + truncated line to verify hard-crash recovery too
    with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 3, "op_cost": 999.0}) + "\n")
        fh.write('{"step": 4, "truncated": ')
    trimmed = _trim_jsonl_after_step(out_dir / "metrics.jsonl", 2)
    assert trimmed == 2
    assert [r["step"] for r in _read_jsonl(out_dir / "metrics.jsonl")] == [1, 2]

    # Resume AUTO completes 3..4 cleanly with zero duplicates
    tr2 = RLOOV2Trainer(cfg, model=copy.deepcopy(pol0), ticket_sampler=_tiny_ticket_sampler)
    monkeypatch.setattr(tr2, "run_eval", _spy_eval)
    s2 = tr2.train()
    assert s2["preempted"] is False
    assert s2["completed_step"] == 4
    assert [r["step"] for r in _read_jsonl(out_dir / "metrics.jsonl")] == [1, 2, 3, 4]


def test_cli_main_exit_code_143_on_preemption_and_0_on_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #2c: `scripts/train_m6_rloo_v2.main()` returns `143` when preempted early and `0` when all steps complete."""
    out_dir = tmp_path / "cli_exit_code"
    with mock.patch.object(
        cli_mod.RLOOV2Trainer,
        "train",
        return_value={
            "completed_step": 3,
            "preempted": True,
            "stop_signal": int(signal.SIGTERM),
            "best_screen_score": None,
            "best_screen_step": -1,
            "best_full720_score": None,
            "best_full720_step": -1,
            "last_metrics": {},
        },
    ):
        rc = cli_mod.main(["--out-dir", str(out_dir), "--steps", "10", "--device", "cpu", "--eval-mode", "none"])
        assert rc == 143

    with mock.patch.object(
        cli_mod.RLOOV2Trainer,
        "train",
        return_value={
            "completed_step": 10,
            "preempted": True,
            "stop_signal": int(signal.SIGTERM),
            "best_screen_score": None,
            "best_screen_step": -1,
            "best_full720_score": None,
            "best_full720_step": -1,
            "last_metrics": {},
        },
    ):
        rc_done = cli_mod.main(["--out-dir", str(out_dir), "--steps", "10", "--device", "cpu", "--eval-mode", "none"])
        assert rc_done == 0


# ==============================================================================
# 3. Fix #3a: Scoped TF32 in `RLOOV2Trainer`
# ==============================================================================
def test_rloo_v2_scoped_tf32_wraps_updates_and_anchor_eval_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #3a: `_cuda_tf32_matmul_scope` wraps `step_update_multi` & `evaluate_anchor_loss` and restores IEEE FP32 cleanly."""
    seen: list[bool] = []
    orig_scope = rloo_v2_mod._cuda_tf32_matmul_scope

    @contextmanager
    def _spy_scope(*, enabled: bool) -> Iterator[None]:
        seen.append(bool(enabled))
        with orig_scope(enabled=enabled):
            yield

    monkeypatch.setattr(rloo_v2_mod, "_cuda_tf32_matmul_scope", _spy_scope)

    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "tf32_scope"),
        arch="m7_deep",
        steps=1,
        seed=6213,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=2,
        max_explore_mvs=2,
        ppo_epochs=1,
        microbatch_units=1,
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=_make_tiny_m7(seed=3105), ticket_sampler=_tiny_ticket_sampler)
    batch, state, _ = tr._sample_and_build_batch(0)
    ro, _ = tr._rollout_crn_group(batch, state, step_idx=0, prehistory_steps=2, prior_mode="full")
    # Rollouts MUST keep HFlash in untouched IEEE FP32 (0 TF32 scope entries during rollout)
    assert seen == []

    _ = tr.evaluate_anchor_loss(ro)
    assert seen == [False]
    _ = tr.step_update(ro, lr_now=1e-4)
    assert seen == [False, False]

    # Verify the context manager itself toggles & restores float32_matmul_precision cleanly even on exception
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with _cuda_tf32_matmul_scope(enabled=True):
                assert torch.get_float32_matmul_precision() == "high"
                raise RuntimeError("boom")
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(prev_prec)


# ==============================================================================
# 4. Fix #3b: `CUDAGraphM7DeepStepper` & `M7DeepState` Shape Bucketing Parity
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [True, False])
def test_m7_deep_stepper_exact_parity_wraparound_reset_and_zero_sync(compact_ms: bool) -> None:
    """`CUDAGraphM7DeepStepper` matches eager `M7DeepPolicy.step()` to `< 1e-5` across ring & KV wraparound with 0 `.item()` syncs."""
    pol = _make_tiny_m7(seed=3106, max_lag=12, temp_window=12, box_v2_linear=0.18, box_v2_cubic=0.32)
    stepper = CUDAGraphM7DeepStepper(pol, max_cache_size=4, backend="eager")

    B, C, M, T = 3, 5, 4, 30  # T=30 > max_lag=12 & temp_window=12 -> exercises full wraparound!
    st_e = None
    og: dict[str, Any] = {}
    ptrs_init: dict[str, int] = {}

    torch.manual_seed(7711)
    with torch.no_grad():
        for t in range(T):
            cv = torch.randn(B, C, pol.cfg.cf_dim)
            mv = torch.randn(B, M, pol.cfg.mf_dim)
            pp = torch.zeros(B, C, M, 3)
            pp[:, 0, 0, 0] = 1.0
            pp[:, 0, 0, 2] = 1.0
            cm = torch.ones(B, C)
            mm = torch.ones(B, M)
            ss = torch.ones(B, M)
            ss[:, 1] = -1.0
            dm = torch.zeros(B, M, dtype=torch.bool)
            if not compact_ms:
                dm[:, 2] = True

            rst = None
            if t == 18:
                rst = torch.tensor([True, False, True], dtype=torch.bool)
                assert st_e is not None
                st_e = st_e.reset_rows(rst)

            oe = pol.step(cv, mv, pp, cm, mm, ss, dm, st_e, inplace_state=True, compact_ms=compact_ms)
            st_e = oe["state"]

            with _LocalScalarDenseCounter() as sync_cnt:
                og = stepper.step(
                    cv, mv, pp, cm, mm, ss, dm,
                    state=(None if t == 0 else og["state"]),
                    compact_ms=compact_ms,
                    reset_mask=rst,
                )
            assert sync_cnt.count == 0, f"Per-tick .item() sync detected at tick {t}: {sync_cnt.count}"

            if t == 0:
                ptrs_init = stepper.buffer_ptrs()
            else:
                assert stepper.buffer_ptrs() == ptrs_init, "Static buffer pointers mutated across ticks!"

            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub"):
                diff = float((oe[k] - og[k]).abs().max())
                assert diff < 1e-5, f"Parity mismatch on {k} at tick {t} (compact={compact_ms}): {diff:.2e}"

        # Export -> reload roundtrip preserves exact continuation parity
        st_exp = stepper.export_state(clone=True)
        stepper.reset()
        assert stepper.buffer_ptrs() == ptrs_init
        stepper.load_state(st_exp)
        assert stepper.buffer_ptrs() == ptrs_init

        cv_n = torch.randn(B, C, pol.cfg.cf_dim)
        mv_n = torch.randn(B, M, pol.cfg.mf_dim)
        pp_n = torch.zeros(B, C, M, 3)
        cm_n = torch.ones(B, C)
        mm_n = torch.ones(B, M)
        ss_n = torch.ones(B, M)
        dm_n = torch.zeros(B, M, dtype=torch.bool)
        if not compact_ms:
            dm_n[:, 2] = True
        oe_n = pol.step(cv_n, mv_n, pp_n, cm_n, mm_n, ss_n, dm_n, st_e, inplace_state=True, compact_ms=compact_ms)
        og_n = stepper.step(cv_n, mv_n, pp_n, cm_n, mm_n, ss_n, dm_n, compact_ms=compact_ms)
        assert float((oe_n["a_can"] - og_n["a_can"]).abs().max()) < 1e-5


def test_m7_deep_stepper_single_slot_dual_promotion_and_mock_cuda_capture() -> None:
    """Verify `single_slot_mv=True`, mid-episode `M -> 2*M` promotion, and shared-pool CUDA Graph capture."""
    # 1. single_slot_mv=True forces Ms == M even when compact_ms=False
    pol_ss = _make_tiny_m7(seed=3107, single_slot_mv=True)
    st_ss = CUDAGraphM7DeepStepper(pol_ss, backend="eager")
    B, C, M = 2, 4, 3
    inps = (
        torch.randn(B, C, pol_ss.cfg.cf_dim),
        torch.randn(B, M, pol_ss.cfg.mf_dim),
        torch.zeros(B, C, M, 3),
        torch.ones(B, C),
        torch.ones(B, M),
        torch.ones(B, M),
        torch.ones(B, M, dtype=torch.bool),
    )
    with torch.no_grad():
        oe = pol_ss.step(*inps, None, compact_ms=False)
        og = st_ss.step(*inps, state=None, compact_ms=False)
    assert og["state"].ms_slots == M
    assert float((oe["a_can"] - og["a_can"]).abs().max()) < 1e-5

    # 2. Mid-episode M -> 2*M promotion in CUDAGraphM7DeepStepper matches eager step()
    pol = _make_tiny_m7(seed=3108)
    stepper = CUDAGraphM7DeepStepper(pol, max_cache_size=4, backend="eager")
    with torch.no_grad():
        oe1 = pol.step(*inps[:-1], torch.zeros(B, M, dtype=torch.bool), None, compact_ms=True)
        og1 = stepper.step(*inps[:-1], torch.zeros(B, M, dtype=torch.bool), state=None, compact_ms=True)
        oe2 = pol.step(*inps, oe1["state"], compact_ms=False)
        og2 = stepper.step(*inps, state=og1["state"], compact_ms=False)
    assert og2["state"].ms_slots == 2 * M
    assert float((oe2["a_can"] - og2["a_can"]).abs().max()) < 1e-5

    # 3. Mock CUDA Graph capture + shared graph pool across main & prefix steppers
    fake_api = _FakeCudaAPI()
    main_st = CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="cudagraph", cuda_api=fake_api)
    shared_pool = main_st.cache._resolve_graph_pool(torch.device("cpu"))
    pre_st = CUDAGraphM7DeepStepper(pol, max_cache_size=2, backend="cudagraph", graph_pool=shared_pool, cuda_api=fake_api)
    # Attach replay hook by monkeypatching capture_cuda_graph_step so _FakeCUDAGraph.replay executes step_fn
    orig_cap = rloo_v2_mod.CUDAGraphM7DeepStepper
    _ = orig_cap
    import aio.m6.step_fastpath as sf_mod

    orig_capture = sf_mod.capture_cuda_graph_step

    def _mock_capture(step_fn: Any, bridge: Any, device: Any, **kw: Any) -> _FakeCUDAGraph:
        g = orig_capture(step_fn, bridge, device, **kw)
        g.captured_fn = step_fn
        return g

    with mock.patch.object(sf_mod, "capture_cuda_graph_step", _mock_capture):
        with torch.no_grad():
            o_m = main_st.step(*inps[:-1], torch.zeros(B, M, dtype=torch.bool), state=None, compact_ms=True)
            o_p = pre_st.step(*inps[:-1], torch.zeros(B, M, dtype=torch.bool), state=None, compact_ms=True)
    assert fake_api.captures == 2
    assert fake_api.pool_handles == 1, "Main and prefix steppers must share ONE CUDA graph pool handle!"
    assert fake_api.pools_seen == [shared_pool, shared_pool]
    assert main_st.cache_info().captures == 1 and pre_st.cache_info().captures == 1
    assert float((o_m["a_can"] - o_p["a_can"]).abs().max()) == 0.0


@pytest.mark.parametrize("compact_ms", [True, False])
def test_pad_unpad_m7_deep_state_and_bucketed_parity(compact_ms: bool) -> None:
    """`pad_m7_deep_state` / `unpad_m7_deep_state` preserve exact `< 1e-5` parity for bucketed `step()` & `forward_seq()`."""
    pol = _make_tiny_m7(seed=3109)
    B, T, C, M = 2, 6, 7, 4  # Pads cleanly into bucket (4, 12, 5)
    spec = build_shape_bucket_spec(B, C, M, buckets=DEFAULT_SHAPE_BUCKETS, b_buckets=(2, 4), compact_ms=compact_ms)
    assert not spec.is_exact

    torch.manual_seed(3110)
    cv_s = torch.randn(B, T, C, pol.cfg.cf_dim)
    mv_s = torch.randn(B, T, M, pol.cfg.mf_dim)
    pp_s = torch.zeros(B, T, C, M, 3)
    pp_s[:, :, 0, 0, 0] = 1.0
    pp_s[:, :, 0, 0, 2] = 1.0
    cm_s = torch.ones(B, T, C)
    mm_s = torch.ones(B, T, M)
    ss_s = torch.ones(B, T, M)
    ss_s[:, :, 1] = -1.0
    dm_s = torch.zeros(B, T, M, dtype=torch.bool)
    if not compact_ms:
        dm_s[:, :, 2] = True

    with torch.no_grad():
        # Unbucketed prefix + continuation
        o_pre_u = pol.forward_seq(
            cv_s[:, :3], mv_s[:, :3], pp_s[:, :3], cm_s[:, :3], mm_s[:, :3], ss_s[:, :3], dm_s[:, :3],
            compact_ms=compact_ms,
        )
        o_cont_u = pol.forward_seq(
            cv_s[:, 3:], mv_s[:, 3:], pp_s[:, 3:], cm_s[:, 3:], mm_s[:, 3:], ss_s[:, 3:], dm_s[:, 3:],
            state=o_pre_u["state"], compact_ms=compact_ms,
        )

        # Bucketed prefix -> unpad -> pad -> bucketed continuation
        p_pre = pad_m6_seq_inputs(
            cv_s[:, :3], mv_s[:, :3], pp_s[:, :3], cm_s[:, :3], mm_s[:, :3], ss_s[:, :3], dm_s[:, :3],
            target_shape=(spec.bucket_cv, spec.bucket_mv), target_batch=spec.bucket_b, compact_ms=compact_ms,
        )
        o_pre_b = unpad_m6_seq_outputs(
            pol.forward_seq(*p_pre.as_args(), compact_ms=compact_ms),
            p_pre.spec, unpad_state=True, compact_ms=compact_ms,
        )
        st_repad = pad_m7_deep_state(o_pre_b["state"], p_pre.spec, compact_ms=compact_ms)
        st_rt = unpad_m7_deep_state(st_repad, p_pre.spec, compact_ms=compact_ms)
        assert st_rt is not None and torch.equal(st_rt.gru_h, o_pre_b["state"].gru_h)

        p_cont = pad_m6_seq_inputs(
            cv_s[:, 3:], mv_s[:, 3:], pp_s[:, 3:], cm_s[:, 3:], mm_s[:, 3:], ss_s[:, 3:], dm_s[:, 3:],
            target_shape=(spec.bucket_cv, spec.bucket_mv), target_batch=spec.bucket_b, compact_ms=compact_ms,
        )
        o_cont_b = unpad_m6_seq_outputs(
            pol.forward_seq(*p_cont.as_args(), state=st_repad, compact_ms=compact_ms),
            p_cont.spec, unpad_state=True, compact_ms=compact_ms,
        )
        assert float((o_cont_u["a_can"] - o_cont_b["a_can"]).abs().max()) < 1e-5

        # Bucketed single step parity
        p_step = pad_m6_step_inputs(
            cv_s[:, 0], mv_s[:, 0], pp_s[:, 0], cm_s[:, 0], mm_s[:, 0], ss_s[:, 0], dm_s[:, 0],
            target_shape=(spec.bucket_cv, spec.bucket_mv), target_batch=spec.bucket_b, compact_ms=compact_ms,
        )
        os_u = pol.step(
            cv_s[:, 0], mv_s[:, 0], pp_s[:, 0], cm_s[:, 0], mm_s[:, 0], ss_s[:, 0], dm_s[:, 0],
            o_cont_u["state"], compact_ms=compact_ms,
        )
        os_b = unpad_m6_step_outputs(
            pol.step(*p_step.as_args(), pad_m7_deep_state(o_cont_b["state"], p_step.spec, compact_ms=compact_ms), compact_ms=compact_ms),
            p_step.spec, unpad_state=True, compact_ms=compact_ms,
        )
        assert float((os_u["a_can"] - os_b["a_can"]).abs().max()) < 1e-5


# ==============================================================================
# 5. Fix #3c: `M7DeepPolicy.compile_modules(seq=True, step=True)` & RLOOV2Trainer
# ==============================================================================
def test_m7_deep_compile_modules_step_true_multishape_zero_breaks_and_clean_state_dict() -> None:
    """`M7DeepPolicy.compile_modules(seq=True, step=True)` has `< 1e-5` parity across varying shapes with 0 graph breaks."""
    import torch._dynamo as _dynamo
    from torch._dynamo.utils import counters as _dynamo_counters

    pol_e = _make_tiny_m7(seed=3111)
    keys_orig = list(pol_e.state_dict().keys())
    pol_c = copy.deepcopy(pol_e).compile_modules(
        seq=True, step=True, mode="default", dynamic=True, backend="aot_eager", allow_b1=True
    )
    assert "step_ema_finish" in pol_c.edge_pipe._compiled_fns
    assert "step_spatial_base" in pol_c.blocks[0]._compiled_fns
    assert "step_readout_compact" in pol_c._compiled_fns
    assert "step_readout_dual" in pol_c._compiled_fns
    assert list(pol_c.state_dict().keys()) == keys_orig

    # deepcopy must strip compiled hooks cleanly
    pol_dup = copy.deepcopy(pol_c)
    assert pol_dup._compiled_fns == {} and pol_dup.edge_pipe._compiled_fns == {}

    _dynamo.reset()
    _dynamo_counters.clear()

    test_shapes = [
        (2, 5, 3, True),
        (4, 8, 4, True),
        (1, 6, 3, False),
    ]
    with torch.no_grad():
        for idx, (B, C, M, cmp) in enumerate(test_shapes):
            torch.manual_seed(3200 + idx)
            st_e = st_c = None
            for t in range(4):
                cv = torch.randn(B, C, pol_e.cfg.cf_dim)
                mv = torch.randn(B, M, pol_e.cfg.mf_dim)
                pp = torch.zeros(B, C, M, 3)
                cm = torch.ones(B, C)
                mm = torch.ones(B, M)
                ss = torch.ones(B, M)
                dm = torch.zeros(B, M, dtype=torch.bool)
                if not cmp:
                    dm[:, 0] = True
                oe = pol_e.step(cv, mv, pp, cm, mm, ss, dm, st_e, inplace_state=True, compact_ms=cmp)
                oc = pol_c.step(cv, mv, pp, cm, mm, ss, dm, st_c, inplace_state=True, compact_ms=cmp)
                st_e, st_c = oe["state"], oc["state"]
                assert float((oe["a_can"] - oc["a_can"]).abs().max()) < 1e-5
                assert float((oe["mu_phys"] - oc["mu_phys"]).abs().max()) < 1e-5

    assert int(_dynamo_counters["frames"]["ok"]) > 0
    assert sum(_dynamo_counters["graph_break"].values()) == 0, (
        f"Unexpected Dynamo graph breaks in M7DeepPolicy.step(): {dict(_dynamo_counters['graph_break'])}"
    )

    pol_c.uncompile_modules()
    assert pol_c._compiled_fns == {}
    assert pol_c.edge_pipe._compiled_fns == {}
    assert all(not blk._compiled_fns for blk in pol_c.blocks)


def test_rloo_v2_m7_deep_compiled_bucketed_zero_repeat_recompiles_and_triton_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`RLOOV2Trainer` wires `CUDAGraphM7DeepStepper` + `step=True` + zero repeat recompiles on bucketed shapes + clean Triton-missing fallback."""
    import torch._dynamo as _dynamo
    from torch._dynamo.utils import counters as _dynamo_counters

    _dynamo.reset()
    _dynamo_counters.clear()

    cfg = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "m7_bucket_compile"),
        arch="m7_deep",
        steps=1,
        seed=6214,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=6,
        t_tail=4,
        max_explore_mvs=2,
        ppo_epochs=1,
        microbatch_units=1,
        use_compact_ms=True,
        shape_bucketing=True,
        cuda_graph_rollout=True,
        compile_model=True,
        compile_backend="aot_eager",
        eval_mode="none",
        resume=None,
    )
    tr = RLOOV2Trainer(cfg, model=_make_tiny_m7(seed=3112))
    assert tr._use_compile is True
    assert tr._use_shape_bucketing is True
    assert tr._use_cuda_graph_stepper is True
    assert isinstance(tr._rollout_stepper, CUDAGraphM7DeepStepper)
    assert isinstance(tr._pre_rollout_stepper, CUDAGraphM7DeepStepper)
    assert "step_ema_finish" in tr.model.edge_pipe._compiled_fns

    frame_counts: list[int] = []
    for idx, (c, m) in enumerate([(7, 4), (9, 4), (11, 5)]):
        batch, state, _ = build_hflash_linear_arena_batch(
            batch_units=2,
            dims=(c, m, 1, 1),
            seed=RLOO_V2_TRAIN_SEED_MIN + 70_000 + idx * 101,
            steps=12,
            device="cpu",
            prior="full",
            family="standard_v2",
            use_work_order=False,
        )
        ro, rstats = tr._rollout_crn_group(batch, state, step_idx=idx, prehistory_steps=2, prior_mode="full")
        assert ro["compact_ms"] is True
        assert rstats["shape_bucket"] == "12x5"
        up = tr.step_update(ro, lr_now=1e-4)
        assert math.isfinite(up["ppo_loss"]) and math.isfinite(up["anchor_loss"])
        frame_counts.append(int(_dynamo_counters["frames"]["ok"]))

    assert frame_counts[0] > 0
    assert frame_counts[1] == frame_counts[0], f"Repeat Dynamo compile on shape 2: {frame_counts}"
    assert frame_counts[2] == frame_counts[0], f"Repeat Dynamo compile on shape 3: {frame_counts}"
    assert sum(_dynamo_counters["graph_break"].values()) == 0, (
        f"Unexpected graph breaks: {dict(_dynamo_counters['graph_break'])}"
    )
    assert tr._rollout_stepper.cache_info().size == 1
    assert tr._pre_rollout_stepper.cache_info().size == 1

    tr.model.uncompile_modules()
    tr.anchor_model.uncompile_modules()

    # Verify graceful Triton-missing fallback when compile_backend="inductor" / "auto" on CUDA-like host
    monkeypatch.setattr(rloo_v2_mod, "_has_inductor_triton", lambda: False)
    cfg_notriton = RLOOV2TrainConfig(
        out_dir=str(tmp_path / "m7_notriton"),
        arch="m7_deep",
        steps=1,
        seed=6215,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        batch_units=2,
        group_size=2,
        t_bptt=4,
        t_tail=2,
        compile_model=True,
        compile_backend="auto",
        cuda_graph_rollout=True,
        eval_mode="none",
        resume=None,
    )
    tr_nt = RLOOV2Trainer(cfg_notriton, model=_make_tiny_m7(seed=3113))
    # On CPU, auto resolves to aot_eager regardless of Triton; verify stepper stays active!
    assert isinstance(tr_nt._rollout_stepper, CUDAGraphM7DeepStepper)
    tr_nt.model.uncompile_modules()
    tr_nt.anchor_model.uncompile_modules()
