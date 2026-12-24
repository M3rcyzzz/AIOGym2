"""Verification suite for AIO M.5 V5 Zero-Effect-Loss Speedup, PR #635x#634 Synergy,
and Issue #591 Comment #19 additions:
  1. ComputeLedger BatchedSectionTimer: zero per-tick torch.cuda.synchronize() stalls in
     stage1_dagger.py & v5_stage3_engine.py (_run_regime_probe), accurate teacher/student split,
     backward-compatible time_section(sync=...).
  2. FrozenOmniPlanTeacher acceleration: graceful compile_step=True fallback on CPU & runtime
     Inductor error fallback, cached prior-mask 0.00e+00 bit parity across full/none/primary/mixed,
     and FP32 fast clip < 1e-6 parity.
  3. Safe async next-ticket env prefetch (env_prefetch=True via SearchBatchPrefetcher) achieving
     bit-exact parity against env_prefetch=False in Stage 1 and Stage 3.
  4. PR #635 x #634 Synergy: DisagreementRootScorer wired into V5Stage3Engine handback search
     (Art. 3 blind masking -> D_act=0, Stage 3b teacher-free -> teacher_act_seq=None & 0 teacher
     calls, 16-tick refractory cooldown, 15-20% random floor with force_full_eval=True, and
     handback_root_source / handback_disagree_score logging).
  5. Issue #591 Comment #19:
       (a) Exact stage-handoff full_720 milestones (zero duplicate evals, incl. across --resume),
       (b) Explicit Stage 3b pure-PPO option (stage3b_disable_handback_search=True),
       (c) Stage 3a kickstart_alpha bucket counters (max / partial / zero) persisted & logged.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import pytest
import torch

from aio.m2_net import AIOM2Net, SLEW_COORD_CAPPED_V1
from aio.m4.m5_trainer import _build_training_prior
from aio.m5_search import stage1_dagger as s1_mod
from aio.m5_search import teacher_bank as tb_mod
from aio.m5_search import v5_stage3_engine as s3_mod
from aio.m5_search.disagreement_roots import (
    ROOT_SOURCE_DISAGREEMENT,
    ROOT_SOURCE_RANDOM_FLOOR,
)
from aio.m5_search.engine import (
    SearchDistillConfig,
    SearchTicket,
    build_batch_for_search_ticket,
    sample_search_ticket,
)
from aio.m5_search.regime_withdrawal import make_regime_key
from aio.m5_search.stage1_dagger import (
    M5Stage1DaggerTrainer,
    Stage1DaggerConfig,
)
from aio.m5_search.teacher_bank import (
    BatchedSectionTimer,
    CausalTeacherBank,
    ComputeLedger,
    FrozenOmniPlanTeacher,
    _mask_obs_for_omniplan_prior,
    compute_obs_clean_mask,
)
from aio.m5_search.v5_stage3_engine import (
    V5Stage3Config,
    V5Stage3Engine,
)
from hflash.core.step import observe as hflash_observe
from hflash.core.types import FAULT_FREEZE, FaultSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cli_module():
    script_path = REPO_ROOT / "scripts" / "train_m5_v5.py"
    spec = importlib.util.spec_from_file_location("train_m5_v5_cli_speed_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_omniplan_net(seed: int = 7101) -> AIOM2Net:
    torch.manual_seed(seed)
    net = AIOM2Net(
        d=32,
        n_layers=2,
        n_heads=4,
        d_pair=8,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8),
        lag_bins=((1, 1), (2, 2), (3, 4), (5, 8)),
        max_lag=8,
        slew_coord_version=SLEW_COORD_CAPPED_V1,
    )
    net.eval()
    return net


def _make_tiny_bank(seed: int = 7101, *, oracle_prob: float = 0.0) -> CausalTeacherBank:
    omni = FrozenOmniPlanTeacher.from_net(_make_tiny_omniplan_net(seed=seed), device="cpu", use_bf16=False)
    return CausalTeacherBank(
        omniplan=omni,
        device="cpu",
        use_bf16=False,
        seed=seed,
        oracle_prob=oracle_prob,
        allow_partial_oracle=False,
        allow_download=False,
    )


def _fixed_linear_ticket(
    iter_idx: int,
    *,
    prior_mode: str = "full",
    prehistory_steps: int = 4,
    batch_size: int = 2,
    use_work_order: bool = False,
    quiet: bool = False,
    seed_base: int = 10_600_000,
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode=("prbs" if prehistory_steps > 0 else "cold_start"),
        quiet=bool(quiet),
        use_work_order=bool(use_work_order),
        batch_size=int(batch_size),
        env_seed=seed_base + int(iter_idx) * 17,
        wo_seed=seed_base + 1_000_000 + int(iter_idx) * 23,
        search_seed=seed_base + 2_000_000 + int(iter_idx) * 29,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ==============================================================================
# TEST 1: ComputeLedger BatchedSectionTimer & Zero Per-Tick CUDA Sync Stalls
# ==============================================================================
def test_compute_ledger_batched_timer_zero_per_tick_syncs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
      (a) BatchedSectionTimer records CUDA events with ZERO per-tick torch.cuda.synchronize calls
          and flushes with <= 1 sync while splitting teacher/student compute accurately.
      (b) Stage 1 collect_trajectory (1a & 1b) and Stage 3 _run_regime_probe make <= 2 syncs per
          episode/probe (down from 2 * (pre + ctrl) = 40..512+!).
      (c) Existing ComputeLedger.time_section(sync=True/False) stays 100% backward-compatible.
    """
    sync_calls: list[Any] = []
    event_counter = {"n": 0}

    class _FakeCudaEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.tag = event_counter["n"]
            event_counter["n"] += 1
            self.recorded = False

        def record(self, stream: Any = None) -> None:
            self.recorded = True

        def elapsed_time(self, other: "_FakeCudaEvent") -> float:
            # Deterministic synthetic GPU kernel time: 2.5 ms per recorded pair
            return 2.5

    def _fake_sync(dev: Any = None) -> None:
        sync_calls.append(dev)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: "fake_stream")
    monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEvent)

    # (a) Direct BatchedSectionTimer over 200 simulated ticks: 0 syncs inside loop, 1 on flush!
    ledger = ComputeLedger()
    step_acc: dict[str, float] = {}
    with ledger.batched_timer(device="cuda", step_accum=step_acc) as bt:
        for _ in range(100):
            with bt.section("t_teacher_omniplan_s"):
                pass
            with bt.section("t_student_rollout_s"):
                pass
        assert len(sync_calls) == 0, f"Expected ZERO syncs inside tick loop, got {len(sync_calls)}"

    assert len(sync_calls) == 1, f"Expected EXACTLY 1 flush sync, got {len(sync_calls)}"
    assert ledger.t_teacher_omniplan_s == pytest.approx(0.25, rel=0.05)  # 100 * 2.5ms
    assert ledger.t_student_rollout_s == pytest.approx(0.25, rel=0.05)
    assert ledger.t_teacher_s == pytest.approx(0.25, rel=0.05)
    assert ledger.gpu_hours_train >= ledger.gpu_hours_teacher > 0.0
    assert step_acc["t_teacher_omniplan_s"] == pytest.approx(ledger.t_teacher_omniplan_s)

    # Backward compatibility: time_section(sync=True) calls 2 syncs; sync=False calls 0 syncs
    sync_calls.clear()
    with ledger.time_section("t_env_build_s", device="cuda", sync=False):
        pass
    assert len(sync_calls) == 0
    with ledger.time_section("t_env_build_s", device="cuda", sync=True):
        pass
    assert len(sync_calls) == 2

    # (b) Real M5Stage1DaggerTrainer.collect_trajectory (1a & 1b) + V5Stage3Engine._run_regime_probe:
    # Enable fake CUDA-event mode inside BatchedSectionTimer & _sync_device while tensors run on CPU!
    orig_bt_init = BatchedSectionTimer.__init__

    def _force_cuda_events_bt_init(self, led, *, device=None, step_accum=None, sync_on_enter=False):
        orig_bt_init(self, led, device="cuda", step_accum=step_accum, sync_on_enter=sync_on_enter)

    monkeypatch.setattr(BatchedSectionTimer, "__init__", _force_cuda_events_bt_init)
    monkeypatch.setattr(tb_mod, "_sync_device", lambda dev: _fake_sync(dev))

    s1_cfg = Stage1DaggerConfig(
        out_dir=str(tmp_path / "s1_sync_test"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage1a_iters=1,
        stage1b_iters=1,
        batch_size=2,
        episode_steps=16,
        max_prehistory=4,
        updates_per_iter=1,
        use_aux_sysid=True,
        eval_every=0,
        full_eval_every=0,
        device="cpu",
        seed=7101,
    )
    trainer = M5Stage1DaggerTrainer(
        s1_cfg,
        teacher_bank=_make_tiny_bank(seed=7101, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, prehistory_steps=4, batch_size=2),
    )

    sync_calls.clear()
    timers_1a: dict[str, float] = {}
    _traj_1a, _info_1a = trainer.collect_trajectory(0, phase="1a", step_timers=timers_1a)
    assert len(sync_calls) <= 2, f"Stage 1a collect_trajectory synced {len(sync_calls)} times (expected <= 2!)"
    assert timers_1a.get("t_teacher_omniplan_s", 0.0) > 0.0
    assert timers_1a.get("t_env_build_s", 0.0) > 0.0

    sync_calls.clear()
    timers_1b: dict[str, float] = {}
    _traj_1b, _info_1b = trainer.collect_trajectory(1, phase="1b", step_timers=timers_1b)
    assert len(sync_calls) <= 2, f"Stage 1b collect_trajectory synced {len(sync_calls)} times (expected <= 2!)"
    assert timers_1b.get("t_student_rollout_s", 0.0) > 0.0
    assert timers_1b.get("t_teacher_omniplan_s", 0.0) > 0.0
    assert trainer.ledger.gpu_hours_train > trainer.ledger.gpu_hours_teacher > 0.0

    # Real V5Stage3Engine._run_regime_probe with prehistory=4, H_eval=16 -> <= 2 syncs (NOT 32+!)
    s3_cfg = V5Stage3Config(
        out_dir=str(tmp_path / "s3_probe_sync_test"),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=1,
        stage3b_iters=0,
        batch_size=2,
        episode_steps=16,
        max_prehistory=4,
        groups=2,
        probe_every=1,
        probe_max_units=2,
        probe_max_steps=16,
        eval_every=0,
        full_eval_every=0,
        device="cpu",
        seed=7102,
    )
    eng = V5Stage3Engine(
        s3_cfg,
        teacher_bank=_make_tiny_bank(seed=7102, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, prehistory_steps=4, batch_size=2),
    )
    tkt = _fixed_linear_ticket(0, prehistory_steps=4, batch_size=2)
    batch, st_init, wo_meta = build_batch_for_search_ticket(tkt, steps=16, device="cpu")
    obs0 = hflash_observe(batch, st_init, 0, units="normalized", unpaired=False)
    prior_b = _build_training_prior(obs0, prior_mode="full", seed=tkt.env_seed, device=torch.device("cpu"))
    dt_b = obs0["dt"].float().reshape(2)
    m5_tkt = s3_mod._search_ticket_to_m5_ticket(tkt)
    pre_info = eng._replay_prehistory_base(
        batch, st_init, m5_tkt, prior_b=prior_b, dt_b=dt_b, warm_ema_policy=True, n_ema_units=2
    )
    sync_calls.clear()
    probe_timers: dict[str, float] = {}
    eng._run_regime_probe(
        tkt=tkt,
        regime=make_regime_key("hflash_linear", "12x5", False, prior_mode="full"),
        batch=batch,
        wo_meta=wo_meta,
        pre_info=pre_info,
        prior_b=prior_b,
        dt_b=dt_b,
        step_timers=probe_timers,
    )
    assert len(sync_calls) <= 2, f"_run_regime_probe synced {len(sync_calls)} times (expected <= 2!)"
    assert probe_timers.get("t_teacher_omniplan_s", 0.0) > 0.0
    assert eng.ledger.t_teacher_omniplan_s > 0.0
    assert eng.ledger.gpu_hours_train >= eng.ledger.gpu_hours_teacher > 0.0

    # Also verify compute_obs_clean_mask (zero .item() refactor) catches active silent FAULT_FREEZE cleanly
    batch_f, st_f, _ = build_batch_for_search_ticket(tkt, steps=8, device="cpu")
    batch_f.faults = FaultSpec(
        active=torch.tensor([[True], [False]], dtype=torch.bool),
        kind=torch.tensor([[FAULT_FREEZE], [FAULT_FREEZE]], dtype=torch.long),
        k0=torch.tensor([[0], [0]], dtype=torch.long),
        dur=torch.tensor([[10], [10]], dtype=torch.long),
        row_mask=torch.ones((2, 1, batch_f.ncv), dtype=torch.bool),
        mv_mask=torch.zeros((2, 1, batch_f.nmv), dtype=torch.bool),
        param=torch.zeros((2, 1), dtype=torch.float32),
        flagged=torch.zeros((2, 1), dtype=torch.bool),
    )
    obs_f = hflash_observe(batch_f, st_f, 1, units="normalized", unpaired=False)
    mask_orc = compute_obs_clean_mask(batch_f, st_f, obs_f, 1, teacher_kind="oracle_m2")
    assert mask_orc.tolist() == [False, True]
    mask_op = compute_obs_clean_mask(batch_f, st_f, obs_f, 1, teacher_kind="omniplan")
    assert mask_op.tolist() == [True, True]


# ==============================================================================
# TEST 2: FrozenOmniPlanTeacher compile_step Graceful Fallback & Bit Parity
# ==============================================================================
def test_frozen_omniplan_compile_step_fallback_and_parity() -> None:
    """Verify:
      (a) compile_step=True on CPU gracefully falls back to eager with zero crash & logs once.
      (b) Runtime compiled forward_step failure falls back cleanly to eager with 0.00e+00 parity.
      (c) Cached prior-mask matches uncached reference bit-for-bit across all 4 prior modes
          (including cache invalidation on in-place prior mutation), and FP32 clip matches FP64 < 1e-6.
    """
    tkt = _fixed_linear_ticket(0, prehistory_steps=0, batch_size=2)
    batch, st, _ = build_batch_for_search_ticket(tkt, steps=8, device="cpu")
    obs0 = hflash_observe(batch, st, 0, units="normalized", unpaired=False)
    obs1 = hflash_observe(batch, st, 1, units="normalized", unpaired=False)

    net_a = _make_tiny_omniplan_net(seed=7201)
    net_b = _make_tiny_omniplan_net(seed=7201)
    tea_eager = FrozenOmniPlanTeacher.from_net(net_a, device="cpu", compile_step=False, use_fp64_clip=True)
    tea_comp = FrozenOmniPlanTeacher.from_net(net_b, device="cpu", compile_step=True, use_fp64_clip=True)

    assert tea_comp.compile_step_requested is True
    assert tea_comp.compile_step_active is False
    assert tea_comp.compile_step_fallback_reason is not None

    # Exact 0.00e+00 parity across all 4 prior modes & multiple ticks (testing cache hit + reuse)
    for pm in ("full", "none", "primary_only", "mixed"):
        prior = _build_training_prior(obs0, prior_mode=pm, seed=tkt.env_seed, device=torch.device("cpu"))
        st_e = None
        st_c = None
        pa = torch.zeros((batch.n, batch.nmv), dtype=torch.float32)
        for obs_k in (obs0, obs1):
            a_e, au_e, st_e, raw_e = tea_eager.step(
                obs_k, prev_act=pa, state=st_e, prior=prior, prior_mode=pm, return_raw=True
            )
            a_c, au_c, st_c, raw_c = tea_comp.step(
                obs_k, prev_act=pa, state=st_c, prior=prior, prior_mode=pm, return_raw=True
            )
            assert float((a_e - a_c).abs().max().item()) == 0.0
            assert float((raw_e - raw_c).abs().max().item()) == 0.0
            assert torch.equal(au_e, au_c)

            # Verify cached masked obs matches uncached _mask_obs_for_omniplan_prior bit-for-bit!
            uncached_obs = _mask_obs_for_omniplan_prior(obs_k, prior, prior_mode=pm)
            cached_obs = _mask_obs_for_omniplan_prior(
                obs_k, prior, prior_mode=pm, precomputed=tea_comp._get_prior_mask_cache(obs_k, prior, pm)
            )
            assert torch.equal(uncached_obs["pairing"], cached_obs["pairing"])
            assert torch.equal(uncached_obs["gain_sign"], cached_obs["gain_sign"])
            pa = a_e

    # In-place mutation of `prior` must invalidate the versioned cache cleanly
    pr_mut = _build_training_prior(obs0, prior_mode="mixed", seed=tkt.env_seed, device=torch.device("cpu"))
    c1 = tea_comp._get_prior_mask_cache(obs0, pr_mut, "mixed")
    pr_mut.zero_()  # bumps pr_mut._version
    c2 = tea_comp._get_prior_mask_cache(obs0, pr_mut, "mixed")
    assert c1 is not c2
    assert c2 is not None and c2.known_edge is not None and not bool(c2.known_edge.any().item())

    # FP32 fast clip parity (< 1e-6 vs FP64 default)
    a_64, au_64, _ = tea_eager.step(obs0, use_fp64_clip=True)
    a_32, au_32, _ = tea_eager.step(obs0, use_fp64_clip=False)
    assert float((a_64 - a_32).abs().max().item()) < 1e-6
    assert torch.equal(au_64, au_32)

    # Simulated runtime compiled forward_step crash -> graceful fallback to eager with 0.00e+00 parity!
    orig_fwd = tea_comp.net.forward_step
    crash_once = {"called": False}

    def _boom_then_ok(*args, **kwargs):
        if tea_comp.compile_step_active and not crash_once["called"]:
            crash_once["called"] = True
            raise RuntimeError("Simulated Triton/Inductor backend failure")
        return orig_fwd(*args, **kwargs)

    tea_comp.compile_step_active = True
    tea_comp.net.forward_step = _boom_then_ok  # type: ignore[method-assign]
    a_fb, au_fb, _ = tea_comp.step(obs0, use_fp64_clip=True)
    assert crash_once["called"] is True
    assert tea_comp.compile_step_active is False
    assert float((a_64 - a_fb).abs().max().item()) == 0.0
    assert torch.equal(au_64, au_fb)


# ==============================================================================
# TEST 3: Async Next-Ticket Env Prefetch Bit-Exact Parity (Stage 1 & Stage 3)
# ==============================================================================
def test_stage1_and_stage3_env_prefetch_bit_exact_parity(tmp_path: Path) -> None:
    """Verify env_prefetch=True (SearchBatchPrefetcher) matches env_prefetch=False bit-for-bit."""
    # Stage 1 parity (1a + 1b)
    def _run_s1(prefetch: bool) -> dict[str, Any]:
        cfg = Stage1DaggerConfig(
            out_dir=str(tmp_path / f"s1_pre_{int(prefetch)}"),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage1a_iters=1,
            stage1b_iters=1,
            batch_size=2,
            max_batch_24=2,
            max_batch_48=2,
            max_batch_mech=2,
            max_batch_mech_heavy=2,
            max_batch_comp=2,
            max_batch_mother=2,
            episode_steps=12,
            max_prehistory=0,
            updates_per_iter=1,
            use_mother_graph=False,
            eval_every=0,
            full_eval_every=0,
            save_every=2,
            env_prefetch=prefetch,
            env_workers=1,
            device="cpu",
            seed=7301,
        )
        tr = M5Stage1DaggerTrainer(cfg, teacher_bank=_make_tiny_bank(seed=7301, oracle_prob=0.0))
        res = tr.train()
        return {"res": res, "sd": {k: v.detach().clone() for k, v in tr.policy.state_dict().items()}}

    out_sync = _run_s1(False)
    out_async = _run_s1(True)
    assert out_sync["res"]["last_metrics"]["loss_pi"] == pytest.approx(
        out_async["res"]["last_metrics"]["loss_pi"], abs=1e-7
    )
    assert out_sync["res"]["last_metrics"]["disagreement_rms"] == pytest.approx(
        out_async["res"]["last_metrics"]["disagreement_rms"], abs=1e-7
    )
    for k in out_sync["sd"]:
        if out_sync["sd"][k].dtype == torch.bool:
            assert torch.equal(out_sync["sd"][k], out_async["sd"][k]), f"Stage 1 env_prefetch bool mismatch on {k}"
        else:
            diff = float((out_sync["sd"][k] - out_async["sd"][k]).abs().max().item())
            assert diff == 0.0, f"Stage 1 env_prefetch mismatch on param {k}: max_diff={diff:.3e}"

    # Stage 3 parity (1 iter)
    def _run_s3(prefetch: bool) -> dict[str, Any]:
        cfg = V5Stage3Config(
            out_dir=str(tmp_path / f"s3_pre_{int(prefetch)}"),
            size="tiny",
            window=32,
            patch=8,
            refresh=4,
            stage3a_iters=1,
            stage3b_iters=0,
            batch_size=2,
            max_batch_24=2,
            max_batch_48=2,
            max_batch_mech=2,
            max_batch_mech_heavy=2,
            max_batch_comp=2,
            max_batch_mother=2,
            micro_batch=4,
            micro_batch_48=4,
            time_chunk=16,
            time_chunk_48=16,
            episode_steps=12,
            max_prehistory=0,
            groups=2,
            ppo_epochs=1,
            probe_every=0,
            use_mother_graph=False,
            eval_every=0,
            full_eval_every=0,
            save_every=1,
            env_prefetch=prefetch,
            env_workers=1,
            device="cpu",
            seed=7302,
        )
        eng = V5Stage3Engine(cfg, teacher_bank=_make_tiny_bank(seed=7302, oracle_prob=0.0))
        res = eng.train()
        return {"res": res, "sd": {k: v.detach().clone() for k, v in eng.wrapper.policy.state_dict().items()}}

    s3_sync = _run_s3(False)
    s3_async = _run_s3(True)
    for k in s3_sync["sd"]:
        if s3_sync["sd"][k].dtype == torch.bool:
            assert torch.equal(s3_sync["sd"][k], s3_async["sd"][k]), f"Stage 3 env_prefetch bool mismatch on {k}"
        else:
            diff = float((s3_sync["sd"][k] - s3_async["sd"][k]).abs().max().item())
            assert diff == 0.0, f"Stage 3 env_prefetch mismatch on param {k}: max_diff={diff:.3e}"


# ==============================================================================
# TEST 4: PR #635 x #634 Synergy — DisagreementRootScorer in Stage 3 Handback
# ==============================================================================
def test_v5_stage3_handback_disagreement_root_scorer_synergy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V5Stage3Engine._run_handback_search_aux_step uses PR #635 DisagreementRootScorer:
      (a) Art. 3 blind masking (`prior_mode == "none"` -> `d_act_mean == 0.0` even with huge teacher!).
      (b) Stage 3b teacher-free (`use_teacher_candidates=False` -> `teacher_act_seq=None`, `d_act == 0.0`,
          zero teacher calls, `teacher_act_0=None` to `search_at_fork`).
      (c) 16-tick refractory cooldown on multiple triggers.
      (d) 15-20% random full-length floor (`force_full_eval=True`) + step metrics logging.
    """
    cfg = V5Stage3Config(
        out_dir=str(tmp_path / "s3_disagree_synergy"),
        size="tiny",
        window=32,
        patch=8,
        refresh=8,
        stage3a_iters=1,
        stage3b_iters=1,
        batch_size=2,
        micro_batch=4,
        time_chunk=32,
        episode_steps=40,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        probe_every=0,
        beta_search=0.10,
        handback_search_every=1,
        handback_search_units=2,
        handback_search_candidates=8,
        handback_search_horizon=12,
        handback_random_floor_frac=0.20,
        handback_refractory_ticks=16,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=7401,
    )
    eng = V5Stage3Engine(
        cfg,
        teacher_bank=_make_tiny_bank(seed=7401, oracle_prob=0.0),
        ticket_sampler=lambda idx, _tc: _fixed_linear_ticket(idx, prior_mode="full", prehistory_steps=0, batch_size=2),
    )

    # Prepare a real 40-tick blind trajectory for (a) Art. 3 masking and full-prior trajectory for (c) cooldown
    tkt_blind = _fixed_linear_ticket(0, prior_mode="none", prehistory_steps=0, batch_size=2)
    b_bl, st_bl, _ = build_batch_for_search_ticket(tkt_blind, steps=40, device="cpu")
    obs0_bl = hflash_observe(b_bl, st_bl, 0, units="normalized", unpaired=True)
    prior_bl = _build_training_prior(obs0_bl, prior_mode="none", seed=tkt_blind.env_seed, device=torch.device("cpu"))
    dt_bl = obs0_bl["dt"].float().reshape(2)
    pre_bl = eng._replay_prehistory_base(
        b_bl, st_bl, s3_mod._search_ticket_to_m5_ticket(tkt_blind), prior_b=prior_bl, dt_b=dt_bl, warm_ema_policy=True, n_ema_units=2
    )
    exec_zeros = torch.zeros((2, 40, b_bl.nmv), dtype=torch.float32)
    alive_ones = torch.ones((2, 40), dtype=torch.bool)
    huge_priv_tea = torch.full((2, 40, b_bl.nmv), 0.95, dtype=torch.float32)

    # (a) Art. 3 blind masking: EVEN with huge privileged teacher passed, d_act MUST be strictly 0.0!
    sel_blind = eng._select_handback_root_with_scorer(
        tkt=tkt_blind,
        batch_sub=b_bl,
        st_after_pre=pre_bl["state_after_pre"],
        obs_st_after_pre=pre_bl["obs_state_after_pre"],
        m5_st_after_pre=pre_bl["ema_state_after_pre"],
        prev_req_after_pre=pre_bl["prev_req_after_pre"],
        prior_sub=prior_bl,
        dt_sub=dt_bl,
        exec_sub=exec_zeros,
        alive_sub=alive_ones,
        teacher_act_seq=huge_priv_tea,
        teacher_active_seq=alive_ones,
        force_random_floor=False,
    )
    assert sel_blind["root_source"] == ROOT_SOURCE_DISAGREEMENT
    assert sel_blind["d_act_mean"] == 0.0, f"Art. 3 leak: blind d_act_mean={sel_blind['d_act_mean']} != 0.0!"

    # (c) Known-prior with huge teacher divergence at EVERY tick -> verify 16-tick refractory cooldown!
    tkt_full = _fixed_linear_ticket(1, prior_mode="full", prehistory_steps=0, batch_size=2)
    b_fu, st_fu, _ = build_batch_for_search_ticket(tkt_full, steps=40, device="cpu")
    obs0_fu = hflash_observe(b_fu, st_fu, 0, units="normalized", unpaired=False)
    prior_fu = _build_training_prior(obs0_fu, prior_mode="full", seed=tkt_full.env_seed, device=torch.device("cpu"))
    dt_fu = obs0_fu["dt"].float().reshape(2)
    pre_fu = eng._replay_prehistory_base(
        b_fu, st_fu, s3_mod._search_ticket_to_m5_ticket(tkt_full), prior_b=prior_fu, dt_b=dt_fu, warm_ema_policy=True, n_ema_units=2
    )
    sel_full = eng._select_handback_root_with_scorer(
        tkt=tkt_full,
        batch_sub=b_fu,
        st_after_pre=pre_fu["state_after_pre"],
        obs_st_after_pre=pre_fu["obs_state_after_pre"],
        m5_st_after_pre=pre_fu["ema_state_after_pre"],
        prev_req_after_pre=pre_fu["prev_req_after_pre"],
        prior_sub=prior_fu,
        dt_sub=dt_fu,
        exec_sub=exec_zeros,
        alive_sub=alive_ones,
        teacher_act_seq=huge_priv_tea,
        teacher_active_seq=alive_ones,
        force_random_floor=False,
    )
    assert sel_full["d_act_mean"] > 0.25
    assert sel_full["disagree_score"] > 1.0
    trigs = sel_full["triggered_ticks"]
    assert len(trigs) >= 2, f"Expected >= 2 triggers across 40 ticks with cooldown=16, got {trigs}"
    for i in range(len(trigs) - 1):
        assert trigs[i + 1] - trigs[i] >= 16, f"Refractory cooldown=16 violated: {trigs}"

    # (d) Random floor distribution across 100 tickets & force_full_eval=True guarantee
    n_rf = 0
    for ep_i in range(100):
        t_ep = _fixed_linear_ticket(ep_i, prior_mode="full", prehistory_steps=0, batch_size=2)
        u_rf = tb_mod.splitmix64_float(
            int(cfg.seed), int(t_ep.search_seed), int(t_ep.iter_idx), "v5_stage3_handback_random_floor_v1"
        )
        if u_rf < float(cfg.handback_random_floor_frac):
            n_rf += 1
    assert 12 <= n_rf <= 28, f"Expected ~20% random floor across 100 episodes, got {n_rf}/100"

    sel_rf = eng._select_handback_root_with_scorer(
        tkt=tkt_full,
        batch_sub=b_fu,
        st_after_pre=pre_fu["state_after_pre"],
        obs_st_after_pre=pre_fu["obs_state_after_pre"],
        m5_st_after_pre=pre_fu["ema_state_after_pre"],
        prev_req_after_pre=pre_fu["prev_req_after_pre"],
        prior_sub=prior_fu,
        dt_sub=dt_fu,
        exec_sub=exec_zeros,
        alive_sub=alive_ones,
        teacher_act_seq=None,
        teacher_active_seq=None,
        force_random_floor=True,
    )
    assert sel_rf["root_source"] == ROOT_SOURCE_RANDOM_FLOOR
    assert sel_rf["force_full_eval"] is True
    assert sel_rf["disagree_score"] == 0.0

    # (b) End-to-end Stage 3a -> Stage 3b run spying on search_at_fork + _select_handback_root_with_scorer
    seen_search_kw: list[dict[str, Any]] = []
    seen_selector_teacher: list[bool] = []
    orig_search = s3_mod.search_at_fork
    orig_sel = eng._select_handback_root_with_scorer

    def _spy_search(*args, **kwargs):
        seen_search_kw.append(
            {
                "teacher_act_0_is_none": kwargs.get("teacher_act_0") is None,
                "force_full_eval": bool(kwargs.get("force_full_eval", False)),
            }
        )
        return orig_search(*args, **kwargs)

    def _spy_sel(*args, **kwargs):
        seen_selector_teacher.append(kwargs.get("teacher_act_seq") is not None)
        return orig_sel(*args, **kwargs)

    # Mock fast dev eval for Stage 3b entry baseline
    monkeypatch.setattr(
        s3_mod,
        "run_m5_dev_eval",
        lambda *a, **kw: {
            "bench_score": 55.0,
            "dev_score": 55.0,
            "safe_pct": 100.0,
            "mean_loss": 0.5,
            "mean_in_band_pct": 90.0,
            "steps": 384,
            "n_scale": 0.5,
        },
    )
    monkeypatch.setattr(s3_mod, "search_at_fork", _spy_search)
    monkeypatch.setattr(eng, "_select_handback_root_with_scorer", _spy_sel)

    eng.train()
    rows = _read_jsonl(Path(cfg.out_dir) / "metrics.jsonl")
    assert len(rows) == 2
    assert seen_selector_teacher == [True, False], f"Stage 3b MUST pass teacher_act_seq=None; got {seen_selector_teacher}"
    assert seen_search_kw[0]["teacher_act_0_is_none"] is False
    assert seen_search_kw[1]["teacher_act_0_is_none"] is True
    assert rows[0]["stage"] == "3a" and rows[0]["handback_root_source"] in (
        ROOT_SOURCE_DISAGREEMENT,
        ROOT_SOURCE_RANDOM_FLOOR,
    )
    assert rows[1]["stage"] == "3b" and rows[1]["teacher_calls_step"] == 0
    assert rows[1]["handback_root_source"] in (ROOT_SOURCE_DISAGREEMENT, ROOT_SOURCE_RANDOM_FLOOR)
    assert math.isfinite(float(rows[0]["handback_disagree_score"]))
    assert math.isfinite(float(rows[1]["handback_disagree_score"]))


# ==============================================================================
# TEST 5: Comment #19 Item 1 — Exact Stage-Handoff full_720 Milestones (Zero Dups!)
# ==============================================================================
def test_comment19_handoff_full_eval_milestones_zero_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
      (a) CLI computes exact handoff milestones for --stage all / 1 / 3a / 3b and honors overrides.
      (b) End-to-end --stage all runs full_720 at EXACT handoff steps (1, 2, 4, 5) with ZERO
          duplicate full_720 at the Stage 3a->3b transition step (4), AND zero duplicate across
          --stop-after 4 + --resume!
    """
    cli = _load_cli_module()
    ap = cli.build_arg_parser()

    # (a) CLI handoff milestone presets across all --stage modes
    _, s1_all, s3_all = cli.build_v5_configs_from_args(ap.parse_args(["--v5-flagship"]))
    assert s1_all is not None and s3_all is not None
    assert s1_all.full_eval_milestones == (80, 160, 340, 440)
    assert s3_all.full_eval_milestones == (80, 160, 340, 440)
    assert s1_all.full_eval_every == 0 and s3_all.full_eval_every == 0

    _, s1_only, s3_none = cli.build_v5_configs_from_args(
        ap.parse_args(["--stage", "1", "--full-eval-at-handoffs", "--stage1a-iters", "50", "--stage1b-iters", "30"])
    )
    assert s1_only is not None and s3_none is None
    assert s1_only.full_eval_milestones == (50, 80) and s1_only.full_eval_every == 0

    _, _, s3a_only = cli.build_v5_configs_from_args(
        ap.parse_args(["--stage", "3a", "--full-eval-at-handoffs", "--stage3a-iters", "120"])
    )
    assert s3a_only is not None
    assert s3a_only.full_eval_milestones == (120,) and s3a_only.full_eval_every == 0

    _, _, s3b_only = cli.build_v5_configs_from_args(
        ap.parse_args(["--stage", "3b", "--full-eval-at-handoffs", "--stage3b-iters", "90"])
    )
    assert s3b_only is not None
    assert s3b_only.full_eval_milestones == (90,) and s3b_only.full_eval_every == 0

    _, s1_custom, s3_custom = cli.build_v5_configs_from_args(
        ap.parse_args(["--v5-flagship", "--full-eval-milestones", "10,25,40", "--full-eval-every", "50"])
    )
    assert s1_custom is not None and s3_custom is not None
    assert s1_custom.full_eval_milestones == (10, 25, 40)
    assert s3_custom.full_eval_milestones == (10, 25, 40)
    assert s1_custom.full_eval_every == 50 and s3_custom.full_eval_every == 50

    # (b) End-to-end --stage all (1 / 1 / 2 / 1 -> milestones 1, 2, 4, 5) with mocked fast dev eval!
    eval_calls: list[dict[str, Any]] = []

    def _mock_dev_eval(policy, **kw):
        mode = str(kw.get("eval_mode", "screen"))
        eval_calls.append({"eval_mode": mode, "steps": int(kw.get("steps", 0))})
        return {
            "bench_score": 61.5 if mode == "full_720" else 60.0,
            "dev_score": 61.5 if mode == "full_720" else 60.0,
            "safe_pct": 100.0,
            "mean_loss": 0.42,
            "mean_in_band_pct": 92.0,
            "steps": int(kw.get("steps", 384)),
            "n_scale": float(kw.get("n_scale", 1.0)),
            "full_report": None,
        }

    monkeypatch.setattr(s1_mod, "run_m5_dev_eval", _mock_dev_eval)
    monkeypatch.setattr(s3_mod, "run_m5_dev_eval", _mock_dev_eval)

    def _base_cli_args(out_dir: Path) -> list[str]:
        return [
            "--stage", "all",
            "--out", str(out_dir),
            "--size", "tiny",
            "--use-intent-memory",
            "--window", "32",
            "--patch", "8",
            "--refresh", "4",
            "--stage1a-iters", "1",
            "--stage1b-iters", "1",
            "--stage3a-iters", "2",
            "--stage3b-iters", "1",
            "--stage1-updates-per-iter", "1",
            "--ppo-epochs", "1",
            "--batch-size", "2",
            "--max-batch-24", "2",
            "--max-batch-48", "2",
            "--max-batch-mech", "2",
            "--max-batch-mech-heavy", "2",
            "--max-batch-comp", "2",
            "--max-batch-mother", "2",
            "--micro-batch", "4",
            "--micro-batch-48", "4",
            "--time-chunk", "16",
            "--time-chunk-48", "16",
            "--episode-steps", "12",
            "--max-prehistory", "0",
            "--groups", "2",
            "--probe-every", "0",
            "--eval-every", "0",
            "--full-eval-at-handoffs",
            "--final-full-eval",
            "--save-every", "1",
            "--no-use-mother-graph",
            "--device", "cpu",
            "--seed", "7501",
        ]

    # Case 1: Uninterrupted run -> EXACT 4 full_720 calls at steps (1, 2, 4, 5), ZERO duplicates!
    out_unint = tmp_path / "handoff_uninterrupted"
    eval_calls.clear()
    res_unint = cli.run_cli(_base_cli_args(out_unint), teacher_bank=_make_tiny_bank(seed=7501))
    assert res_unint["completed_step"] == 5
    full_calls = [c for c in eval_calls if c["eval_mode"] == "full_720"]
    assert len(full_calls) == 4, f"Expected EXACTLY 4 full_720 evals at (1,2,4,5), got {len(full_calls)}: {eval_calls}"
    assert len(eval_calls) == 4, f"Expected ZERO extra screen evals when eval_every=0, got {eval_calls}"

    ev_hist = _read_jsonl(out_unint / "eval_history.jsonl")
    assert [(int(r["step"]), r["eval_mode"]) for r in ev_hist] == [
        (1, "full_720"),
        (2, "full_720"),
        (4, "full_720"),
        (5, "full_720"),
    ]
    entry_doc = json.loads((out_unint / "stage3b_entry_eval.json").read_text(encoding="utf-8"))
    assert entry_doc["step"] == 4
    assert entry_doc["eval_mode"] == "full_720"
    assert entry_doc["dev_eval"]["bench_score"] == pytest.approx(61.5)

    # Case 2: Split right at Stage 3a->3b boundary (--stop-after 4 -> --resume) -> STILL EXACT 4 full_720 calls!
    out_split = tmp_path / "handoff_split_resume"
    eval_calls.clear()
    cli.run_cli(_base_cli_args(out_split) + ["--stop-after", "4"], teacher_bank=_make_tiny_bank(seed=7501))
    assert len([c for c in eval_calls if c["eval_mode"] == "full_720"]) == 3  # steps 1, 2, 4
    cli.run_cli(_base_cli_args(out_split) + ["--resume"], teacher_bank=_make_tiny_bank(seed=7501))
    assert len([c for c in eval_calls if c["eval_mode"] == "full_720"]) == 4  # step 5 ONLY (reused step 4!)
    entry_split = json.loads((out_split / "stage3b_entry_eval.json").read_text(encoding="utf-8"))
    assert entry_split["step"] == 4 and entry_split["eval_mode"] == "full_720"


# ==============================================================================
# TEST 6: Comment #19 Items 2 & 3 — Stage 3b Pure-PPO Option & Alpha Buckets
# ==============================================================================
def test_comment19_stage3b_disable_handback_search_and_alpha_buckets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
      (a) stage3b_disable_handback_search=True runs handback search during Stage 3a, then skips it
          completely in Stage 3b (zero teacher calls AND zero fork-search calls in Stage 3b!),
          logging stage3b_handback_search_disabled in config.json & stage3b_entry_eval.json.
      (b) Stage 3a kickstart_alpha bucket counters (max / partial / zero) classify every Stage 3a
          step accurately, persist across last.pt resume, and appear in stage3b_entry_eval.json
          and train() summary!
    """
    monkeypatch.setattr(
        s3_mod,
        "run_m5_dev_eval",
        lambda *a, **kw: {
            "bench_score": 65.0,
            "dev_score": 65.0,
            "safe_pct": 100.0,
            "mean_loss": 0.3,
            "mean_in_band_pct": 95.0,
            "steps": 384,
            "n_scale": 0.5,
        },
    )

    # Craft 3 distinct tickets for Stage 3a steps 0, 1, 2 with distinct parent keys so we hit all 3 alpha buckets:
    #   step 0: 24x10 full unwired (unobserved parent -> alpha = alpha_max = 0.25 -> max bucket)
    #   step 1: 12x5 blind unwired (pre-seeded to partial alpha = 0.125 -> partial bucket)
    #   step 2: 12x5 full wired (pre-seeded to withdrawn alpha = 0.0 -> zero bucket)
    def _three_regime_sampler(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
        if iter_idx == 0:
            t0 = _fixed_linear_ticket(iter_idx, prior_mode="full", use_work_order=False, prehistory_steps=0, batch_size=2)
            return SearchTicket(
                **{**t0.__dict__, "shape": "24x10", "dims": (24, 10, 4, 4)}
            )
        if iter_idx == 1:
            return _fixed_linear_ticket(iter_idx, prior_mode="none", use_work_order=False, prehistory_steps=0, batch_size=2)
        return _fixed_linear_ticket(iter_idx, prior_mode="full", use_work_order=True, prehistory_steps=0, batch_size=2)

    out_dir = tmp_path / "s3_c19_buckets_and_pure_ppo"
    cfg = V5Stage3Config(
        out_dir=str(out_dir),
        size="tiny",
        window=32,
        patch=8,
        refresh=4,
        stage3a_iters=3,
        stage3b_iters=2,
        batch_size=2,
        micro_batch=4,
        time_chunk=16,
        episode_steps=12,
        max_prehistory=0,
        groups=2,
        ppo_epochs=1,
        alpha_max=0.25,
        probe_every=0,
        beta_search=0.10,
        handback_search_every=1,
        handback_search_units=2,
        handback_search_candidates=6,
        handback_search_horizon=8,
        stage3b_disable_handback_search=True,
        eval_every=0,
        full_eval_every=0,
        save_every=1,
        device="cpu",
        seed=7601,
    )
    eng = V5Stage3Engine(
        cfg,
        teacher_bank=_make_tiny_bank(seed=7601, oracle_prob=0.0),
        ticket_sampler=_three_regime_sampler,
    )
    # Pre-seed partial regime (step 1: blind unwired) and withdrawn regime (step 2: full wired)
    reg_partial = make_regime_key("hflash_linear", "12x5", False, prior_mode="none")
    reg_zero = make_regime_key("hflash_linear", "12x5", True, prior_mode="full")
    for _ in range(5):
        eng.tracker.record_probe(reg_partial, [0.5, 0.5], [0.5, 0.5], [True, True], [True, True])
    # Set exact partial alpha between 0 and alpha_max
    st_part = eng.tracker.get_state(reg_partial)
    assert st_part is not None
    st_part.alpha = 0.125
    st_part.withdrawn = False
    for _ in range(10):
        eng.tracker.record_probe(reg_zero, [0.1, 0.1], [1.0, 1.0], [True, True], [True, True])
    assert eng.tracker.get_alpha(reg_partial) == pytest.approx(0.125)
    assert eng.tracker.get_alpha(reg_zero) == 0.0

    # Spy on _run_handback_search_aux_step to prove ZERO calls during Stage 3b!
    hs_stages: list[str] = []
    orig_hs = eng._run_handback_search_aux_step

    def _spy_hs(*args, **kwargs):
        hs_stages.append("3b" if eng.tracker.force_teacher_free else "3a")
        return orig_hs(*args, **kwargs)

    monkeypatch.setattr(eng, "_run_handback_search_aux_step", _spy_hs)

    res = eng.train()
    assert res["completed_step"] == 5
    assert hs_stages == ["3a", "3a", "3a"], f"Stage 3b MUST skip handback search; ran in stages={hs_stages}"

    # Verify all 3 alpha buckets in summary, stage3b_entry_eval.json, config.json, and last.pt!
    assert res["s3a_alpha_max_steps"] == 1
    assert res["s3a_alpha_partial_steps"] == 1
    assert res["s3a_alpha_zero_steps"] == 1
    assert res["stage3b_handback_search_disabled"] is True

    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["stage3b_handback_search_disabled"] is True

    entry_doc = json.loads((out_dir / "stage3b_entry_eval.json").read_text(encoding="utf-8"))
    assert entry_doc["stage3b_handback_search_disabled"] is True
    assert entry_doc["s3a_alpha_max_steps"] == 1
    assert entry_doc["s3a_alpha_partial_steps"] == 1
    assert entry_doc["s3a_alpha_zero_steps"] == 1

    rows = _read_jsonl(out_dir / "metrics.jsonl")
    assert len(rows) == 5
    assert rows[3]["stage"] == "3b" and rows[3]["handback_root_source"] is None and rows[3]["teacher_calls_step"] == 0
    assert rows[4]["stage"] == "3b" and rows[4]["handback_root_source"] is None and rows[4]["teacher_calls_step"] == 0

    # Verify alpha bucket counters persist cleanly across last.pt load_checkpoint
    eng_reload = V5Stage3Engine(cfg, teacher_bank=_make_tiny_bank(seed=7601, oracle_prob=0.0))
    eng_reload.load_checkpoint(out_dir / "last.pt")
    assert eng_reload.stage3a_alpha_buckets() == {
        "s3a_alpha_max_steps": 1,
        "s3a_alpha_partial_steps": 1,
        "s3a_alpha_zero_steps": 1,
    }

    # Verify CLI flag --stage3b-disable-handback-search wires cleanly
    cli = _load_cli_module()
    ap = cli.build_arg_parser()
    _, _, s3_cli = cli.build_v5_configs_from_args(ap.parse_args(["--stage3b-disable-handback-search"]))
    assert s3_cli is not None and s3_cli.stage3b_disable_handback_search is True
