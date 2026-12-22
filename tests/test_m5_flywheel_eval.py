"""Comprehensive tests for the AIO M.5 Three-Metric Flywheel Gate (`aio/m5_search/flywheel_eval.py`).

Uses lightweight test-only fakes for Line A (`fork_search`) and Line B (`twohot_critic`)
strictly inside this test module so Line D has ZERO file overlap with parallel swarm lines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Optional

import pytest
import torch
from torch import nn

from aio.m4.core_v5 import M5Config, M5Policy, export_deploy_state_dict
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_trainer import save_m5_deploy_checkpoint
import aio.m5_search.flywheel_eval as fw
from scripts.eval_m5_flywheel import main as flywheel_cli_main


# ==============================================================================
# Lightweight Test-Only Fakes for Line A (`fork_search`) & Line B (`twohot_critic`)
# ==============================================================================
@dataclass
class _FakeSearchConfig:
    n_candidates: int = 24
    cem_rounds: int = 1
    macro_len: int = 4
    horizon_ticks: int = 48
    gamma: float = 0.985
    delta_scale: float = 0.25
    n_belief_worlds: int = 2
    belief_obs_sigma: float = 0.15
    resample_future_disturbances: bool = True
    n_mc_noise: int = 1
    bootstrap_weight: float = 0.0


@dataclass
class _FakeForkSearchResult:
    best_action: torch.Tensor
    orig_q: torch.Tensor
    best_q: torch.Tensor
    improvement_over_orig: torch.Tensor
    elite_macro: torch.Tensor
    belief_entropy: torch.Tensor
    cand_survived: torch.Tensor
    stats: dict[str, Any] = field(default_factory=dict)


class _FakeSymlogTwoHotValueHead(nn.Module):
    """Test-only fake matching Line B's exact `SymlogTwoHotValueHead` constructor & keys."""

    def __init__(
        self,
        d_ch: int,
        *,
        num_bins: int = 129,
        min_symlog: float = -12.0,
        max_symlog: float = 12.0,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.d_ch = int(d_ch)
        self.num_bins = int(num_bins)
        self.min_symlog = float(min_symlog)
        self.max_symlog = float(max_symlog)
        self.hidden_dim = int(hidden_dim)
        self.feat_dim = 6 * self.d_ch + 12
        self.register_buffer("bins", torch.linspace(self.min_symlog, self.max_symlog, self.num_bins))
        self.trunk = nn.Sequential(nn.Linear(self.feat_dim, self.hidden_dim))
        self.logits_head = nn.Linear(self.hidden_dim, self.num_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits_head(self.trunk(x))


def _make_recording_fake_search(
    *,
    action_value: float = 0.0,
    macro_len: int = 2,
    macro_step1_value: float = 0.05,
    gain_per_fork: float = 1.75,
    belief_entropy_val: float = 0.42,
) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def _fake_search_at_fork(
        policy: M5Policy,
        batch: Any,
        sim_state: Any,
        obs_state: Any = None,
        m5_state: Any = None,
        prev_req: Any = None,
        prior: Any = None,
        dt: Any = None,
        *,
        fork_tick: int = 0,
        cfg: Optional[_FakeSearchConfig] = None,
        unpaired_obs: bool = False,
        search_seed: int = 0,
        calm: bool = False,
        value_head: Optional[Any] = None,
        elite_macro_prev: Optional[torch.Tensor] = None,
        device: Any = None,
    ) -> _FakeForkSearchResult:
        cfg_use = _FakeSearchConfig() if cfg is None else cfg
        calls.append(
            {
                "k": int(fork_tick),
                "frozen_at": batch.meta.get("frozen_at"),
                "frozen_replay_only": batch.meta.get("frozen_replay_only"),
                "n_candidates": cfg_use.n_candidates,
                "horizon_ticks": cfg_use.horizon_ticks,
                "macro_len": cfg_use.macro_len,
                "n_belief_worlds": cfg_use.n_belief_worlds,
                "resample_future_disturbances": cfg_use.resample_future_disturbances,
                "bootstrap_weight": cfg_use.bootstrap_weight,
                "unpaired_obs": bool(unpaired_obs),
                "has_critic": value_head is not None,
                "search_seed": int(search_seed),
                "has_prior": prior is not None,
                "has_dt": dt is not None,
            }
        )
        # Deliberately mutate the passed cloned state to verify live rollout isolation!
        sim_state.u.fill_(9999.0)

        b, m = int(batch.n), int(batch.nmv)
        dev = batch.device
        best_a = torch.full((b, m), float(action_value), device=dev, dtype=torch.float32)
        eff_l = max(1, int(macro_len))
        macro = torch.full((b, eff_l, m), float(action_value), device=dev, dtype=torch.float32)
        if eff_l > 1:
            macro[:, 1:, :] = float(macro_step1_value)
        orig_q = torch.full((b,), -10.0, device=dev, dtype=torch.float32)
        best_q = orig_q + float(gain_per_fork)
        imp = best_q - orig_q
        ent = torch.full((b,), float(belief_entropy_val), device=dev, dtype=torch.float32)
        surv = torch.ones((b, max(1, int(cfg_use.n_candidates))), device=dev, dtype=torch.bool)
        return _FakeForkSearchResult(
            best_action=best_a,
            orig_q=orig_q,
            best_q=best_q,
            improvement_over_orig=imp,
            elite_macro=macro,
            belief_entropy=ent,
            cand_survived=surv,
            stats={"fake": True, "k": int(fork_tick)},
        )

    return _fake_search_at_fork, calls


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def _make_round(
    label: str,
    *,
    st_loss: float,
    se_loss: float,
    st_safe: float = 100.0,
    se_safe: float = 100.0,
    st_ib: float = 75.0,
    se_ib: float = 82.0,
    st_po_full: float = 3.0,
    st_po_late: float = 2.5,
    se_po_full: float = 2.0,
    se_po_late: float = 1.8,
    st_clip_eat: float = 4.0,
    suite_linear_st: Optional[float] = None,
    suite_linear_se: Optional[float] = None,
) -> dict[str, Any]:
    lin_st = st_loss if suite_linear_st is None else suite_linear_st
    lin_se = se_loss if suite_linear_se is None else suite_linear_se
    return {
        "label": label,
        "aggregate": {
            "student": {
                "mean_loss": st_loss,
                "safe_rate_pct": st_safe,
                "in_band_pct": st_ib,
                "cmd_tv": 0.12,
                "boundary_push_out_rate_pct": st_po_full,
                "boundary_push_out_rate_384_720_pct": st_po_late,
                "pre_clip_mean_abs": 0.25,
                "post_clip_mean_abs": 0.24,
                "clip_eat_frac_pct": st_clip_eat,
            },
            "search": {
                "mean_loss": se_loss,
                "safe_rate_pct": se_safe,
                "in_band_pct": se_ib,
                "cmd_tv": 0.11,
                "boundary_push_out_rate_pct": se_po_full,
                "boundary_push_out_rate_384_720_pct": se_po_late,
                "pre_clip_mean_abs": 0.22,
                "post_clip_mean_abs": 0.21,
                "clip_eat_frac_pct": 3.0,
                "mean_search_gain_per_fork": max(0.0, st_loss - se_loss) * 0.1,
                "mean_belief_entropy": 0.35,
            },
        },
        "suites": {
            "dev-linear-12x5": {
                "student": {"mean_loss": lin_st},
                "search": {"mean_loss": lin_se},
            }
        },
    }


def _tiny_policy(seed: int = 0) -> M5Policy:
    torch.manual_seed(seed)
    cfg = M5Config(size="tiny", window=16, patch=8, refresh=4)
    return M5Policy(cfg).eval()


# ==============================================================================
# 1. Three-Metric Flywheel Verdict Unit Tests (a, b, c, d + edge cases)
# ==============================================================================
def test_verdict_case_a_passing_compounding_flywheel() -> None:
    """(a) Passing compounding flywheel: all 3 metrics PASS, Hold/OmniPlan refs & Markdown valid."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0, st_po_full=4.0, st_po_late=3.5),
        _make_round("iter_25", st_loss=55.0, se_loss=46.0, st_po_full=3.0, st_po_late=2.5),
        _make_round("iter_50", st_loss=48.0, se_loss=41.0, st_po_full=2.2, st_po_late=1.8),
        _make_round("iter_100", st_loss=42.0, se_loss=36.0, st_po_full=1.5, st_po_late=1.2),
    ]
    verdict = fw.compute_flywheel_verdict(rounds)
    _assert_no_nan_or_inf(verdict)
    _ = json.dumps(verdict, allow_nan=False)

    assert verdict["metric1_pass"] is True
    assert verdict["metric2_pass"] is True
    assert verdict["metric3_pass"] is True
    assert verdict["flywheel_pass"] is True
    assert verdict["status"] == "PASS"

    # Check exact Metric 1 formulas on round 0: search_delta = 52 - 62 = -10, gain_pct = 100 * 10 / 62
    r0 = verdict["rounds"][0]
    assert r0["search_delta"] == pytest.approx(-10.0, abs=1e-9)
    assert r0["search_gain_pct"] == pytest.approx(100.0 * 10.0 / 62.0, abs=1e-9)

    # Check exact Metric 2 transition formulas:
    # r0->r1: student_delta = 62 - 55 = 7, search_gap = 62 - 52 = 10 => retention = 0.70
    # r1->r2: student_delta = 55 - 48 = 7, search_gap = 55 - 46 = 9 => retention = 7/9
    # r2->r3: student_delta = 48 - 42 = 6, search_gap = 48 - 41 = 7 => retention = 6/7
    tr = verdict["transitions"]
    assert len(tr) == 3
    assert tr[0]["student_delta"] == pytest.approx(7.0, abs=1e-9)
    assert tr[0]["retention_ratio"] == pytest.approx(0.70, abs=1e-9)
    assert tr[1]["retention_ratio"] == pytest.approx(7.0 / 9.0, abs=1e-9)
    assert tr[2]["retention_ratio"] == pytest.approx(6.0 / 7.0, abs=1e-9)

    # Check Metric 3 compounding flags
    m3 = verdict["metric3_compounding_progress"]
    assert m3["student_compounding"] is True
    assert m3["search_compounding"] is True
    assert m3["student_monotonic_improving"] is True
    assert m3["search_monotonic_improving"] is True
    assert m3["boundary_controlled"] is True

    # Check Hold (63.45) and OmniPlan (44.77) reference comparisons on final round (42.0 < 44.77 < 63.45)
    vr_last = verdict["rounds"][-1]["vs_references"]
    assert vr_last["hold_ref"] == pytest.approx(63.45)
    assert vr_last["omniplan_ref"] == pytest.approx(44.77)
    assert vr_last["student_beats_hold"] is True
    assert vr_last["student_beats_omniplan"] is True
    assert vr_last["student_vs_hold_delta"] == pytest.approx(42.0 - 63.45, abs=1e-9)
    assert vr_last["student_vs_omniplan_delta"] == pytest.approx(42.0 - 44.77, abs=1e-9)

    # Check Markdown table renders both baselines & PASS verdict cleanly
    md = fw.format_flywheel_markdown(verdict)
    assert "**PASS**" in md
    assert "63.45" in md
    assert "44.77" in md
    assert "AIO M.2.30M.OmniPlan" in md
    assert "iter_100" in md


def test_verdict_case_b_failed_metric1_search_does_not_beat_student() -> None:
    """(b) Failed Metric 1: search does not reduce loss (or reduces safe_rate_pct) -> FAIL."""
    # (b1) Search worse than student
    rounds_worse_loss = [
        _make_round("iter_0", st_loss=58.0, se_loss=60.5),
        _make_round("iter_25", st_loss=54.0, se_loss=55.0),
    ]
    v1 = fw.compute_flywheel_verdict(rounds_worse_loss)
    assert v1["metric1_pass"] is False
    assert v1["flywheel_pass"] is False
    assert v1["status"] == "FAIL"
    assert len(v1["metric1_search_gain"]["failure_reasons"]) >= 1

    # (b2) Search reduces loss slightly, BUT degrades safe_rate_pct (100% -> 87.5%)
    rounds_unsafe = [
        _make_round("iter_0", st_loss=60.0, se_loss=52.0, st_safe=100.0, se_safe=87.5),
        _make_round("iter_25", st_loss=54.0, se_loss=47.0, st_safe=100.0, se_safe=100.0),
    ]
    v2 = fw.compute_flywheel_verdict(rounds_unsafe)
    assert v2["metric1_pass"] is False
    assert v2["flywheel_pass"] is False
    assert any("safe_rate_pct" in r for r in v2["metric1_search_gain"]["failure_reasons"])


def test_verdict_case_c_failed_metric2_no_distillation_retention() -> None:
    """(c) Failed Metric 2: search beats student strongly, but pure-neural student doesn't retain gains -> FAIL."""
    rounds = [
        _make_round("iter_0", st_loss=60.0, se_loss=45.0),
        _make_round("iter_25", st_loss=59.5, se_loss=44.0),  # retention = 0.5 / 15 = 3.3%
        _make_round("iter_50", st_loss=59.2, se_loss=43.0),  # retention = 0.3 / 15.5 = 1.9%
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True
    assert v["metric2_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["status"] == "FAIL"
    assert v["metric2_distill_retention"]["mean_retention_ratio"] < 0.20


def test_verdict_case_d_failed_metric3_stall_and_search_regression() -> None:
    """(d) Failed Metric 3: student improves once then stalls while search regresses -> FAIL."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0),
        _make_round("iter_25", st_loss=56.0, se_loss=50.0),  # student gained 6 (60% retention!)
        _make_round("iter_50", st_loss=56.0, se_loss=53.0),  # student stalled, search regressed 52 -> 53
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True  # search still < student in every round (52<62, 50<56, 53<56)
    assert v["metric2_pass"] is True  # mean retention = (0.60 + 0.0)/2 = 30% >= 20%
    assert v["metric3_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["status"] == "FAIL"
    assert v["metric3_compounding_progress"]["search_compounding"] is False
    assert v["metric3_compounding_progress"]["student_not_stalled"] is False


def test_verdict_metric3_fails_on_excessive_boundary_push_out() -> None:
    """Metric 3 must FAIL when final student boundary_push_out_rate_pct >= 15% even if losses decrease."""
    rounds = [
        _make_round("iter_0", st_loss=62.0, se_loss=52.0, st_po_full=8.0, st_po_late=9.0),
        _make_round("iter_25", st_loss=54.0, se_loss=46.0, st_po_full=12.0, st_po_late=18.5),
    ]
    v = fw.compute_flywheel_verdict(rounds)
    assert v["metric1_pass"] is True
    assert v["metric2_pass"] is True
    assert v["metric3_pass"] is False
    assert v["flywheel_pass"] is False
    assert v["metric3_compounding_progress"]["boundary_controlled"] is False


# ==============================================================================
# 2. Exact #584 Boundary Push-Out & Clip Telemetry Accuracy Tests
# ==============================================================================
def test_boundary_push_out_and_clip_metrics_exact_formula() -> None:
    """Verify exact `#584` formula: alive writable `(z<1e-5 & a<-1e-5) | (z>1-1e-5 & a>1e-5)`."""
    # Shape: (T=4, B=1, M=4)
    z = torch.tensor(
        [
            [[0.0, 1.0, 0.0, 0.5]],          # t=0: lo-rail push, hi-rail push, lo-rail inward, interior
            [[5e-6, 1.0 - 5e-6, 0.5, 0.0]],  # t=1: lo-rail push, hi-rail inward, interior, lo-rail tiny a
            [[0.0, 1.0, 0.5, 1.0]],          # t=2: push, push, interior, push-but-not-writable
            [[0.0, 1.0, 0.0, 1.0]],          # t=3: unit dead (alive_writable=False) -> must be excluded!
        ],
        dtype=torch.float64,
    )
    a_pre = torch.tensor(
        [
            [[-0.8, 0.6, 0.4, 0.2]],         # t=0: push, push, inward, interior
            [[-0.5, -0.5, 0.0, -5e-6]],      # t=1: push, inward, zero, |a| <= 1e-5 (NOT push)
            [[-1.0, 1.0, 0.2, 0.9]],         # t=2: push, push, interior, masked-out
            [[-1.0, 1.0, -1.0, 1.0]],        # t=3: dead unit (excluded)
        ],
        dtype=torch.float64,
    )
    # Rail clipping zeroes out push-out moves at z=0 / z=1, keeps inward & interior moves intact
    a_post = torch.tensor(
        [
            [[0.0, 0.0, 0.4, 0.2]],
            [[0.0, -0.5, 0.0, 0.0]],
            [[0.0, 0.0, 0.2, 0.0]],
            [[0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    alive_writable = torch.tensor(
        [
            [[True, True, True, True]],
            [[True, True, True, True]],
            [[True, True, True, False]],     # 3 writable
            [[False, False, False, False]],  # 0 alive writable
        ],
        dtype=torch.bool,
    )

    # Full [0, 4): 4 + 4 + 3 + 0 = 11 alive writable ticks
    # Push-outs: t=0 has 2, t=1 has 1, t=2 has 2, t=3 has 0 => 5 / 11
    m_full = fw.compute_boundary_and_clip_metrics(
        z_pos=z, a_pre=a_pre, a_post=a_post, alive_writable=alive_writable, start_tick=0, end_tick=4
    )
    assert m_full["n_alive_writable"] == 11
    assert m_full["n_boundary_push_out"] == 5
    assert m_full["boundary_push_out_rate_pct"] == pytest.approx(100.0 * 5.0 / 11.0, abs=1e-9)

    expected_pre_sum = (0.8 + 0.6 + 0.4 + 0.2) + (0.5 + 0.5 + 0.0 + 5e-6) + (1.0 + 1.0 + 0.2)
    expected_post_sum = (0.4 + 0.2) + 0.5 + 0.2
    expected_eaten = expected_pre_sum - expected_post_sum
    assert m_full["pre_clip_mean_abs"] == pytest.approx(expected_pre_sum / 11.0, abs=1e-9)
    assert m_full["post_clip_mean_abs"] == pytest.approx(expected_post_sum / 11.0, abs=1e-9)
    assert m_full["clip_eat_frac_pct"] == pytest.approx(100.0 * expected_eaten / expected_pre_sum, abs=1e-7)

    # Late slice [2, 4): 3 alive writable ticks, 2 push-outs => 66.666...%
    m_late = fw.compute_boundary_and_clip_metrics(
        z_pos=z, a_pre=a_pre, a_post=a_post, alive_writable=alive_writable, start_tick=2, end_tick=4
    )
    assert m_late["n_alive_writable"] == 3
    assert m_late["n_boundary_push_out"] == 2
    assert m_late["boundary_push_out_rate_pct"] == pytest.approx(100.0 * 2.0 / 3.0, abs=1e-9)


def test_boundary_push_out_detected_on_real_hflash_rollout() -> None:
    """A policy forced to slam MV to the lower rail (`mu = -1.0`) must register positive push-out & clip-eat."""
    batch = build_dev_diag_batch("dev-linear-12x5", n_scale=0.1, steps=32, device="cpu")
    pol_slam = _tiny_policy(seed=11)
    with torch.no_grad():
        # Force deterministic rail-slamming output via large negative bias on the final head
        orig_step = pol_slam.step_act

        def _slam_step_act(obs_step: Any, prior: Any, dt: Any, state: Any = None, **kw: Any) -> Any:
            mu, log_std, nxt = orig_step(obs_step, prior, dt, state, **kw)
            return torch.full_like(mu, -1.0), log_std, nxt

        pol_slam.step_act = _slam_step_act  # type: ignore[method-assign]

    res_slam = fw.eval_student_pure_neural(pol_slam, batch, steps=32, units="physical", device="cpu", calm=True)
    _assert_no_nan_or_inf(res_slam)
    assert res_slam["n_alive_writable_ticks"] > 0
    assert res_slam["boundary_push_out_rate_pct"] > 0.0
    assert res_slam["boundary_push_out_rate_384_720_pct"] > 0.0
    assert res_slam["clip_eat_frac_pct"] > 0.0
    assert res_slam["pre_clip_mean_abs"] > res_slam["post_clip_mean_abs"]

    # Contrast: a zero-move policy must have EXACTLY 0.0% boundary push-out and 0.0% clip-eat
    pol_zero = _tiny_policy(seed=12)
    with torch.no_grad():
        orig_step_z = pol_zero.step_act

        def _zero_step_act(obs_step: Any, prior: Any, dt: Any, state: Any = None, **kw: Any) -> Any:
            mu, log_std, nxt = orig_step_z(obs_step, prior, dt, state, **kw)
            return torch.zeros_like(mu), log_std, nxt

        pol_zero.step_act = _zero_step_act  # type: ignore[method-assign]

    res_zero = fw.eval_student_pure_neural(pol_zero, batch, steps=32, units="physical", device="cpu", calm=True)
    assert res_zero["boundary_push_out_rate_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_zero["boundary_push_out_rate_384_720_pct"] == pytest.approx(0.0, abs=1e-12)
    assert res_zero["clip_eat_frac_pct"] == pytest.approx(0.0, abs=1e-12)


# ==============================================================================
# 3. End-to-End Student + Mocked Search on Real DEV Suites (Causal & POMDP)
# ==============================================================================
def test_end_to_end_student_and_mocked_search_linear_wired_and_blind(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end eval on `dev-linear-12x5`, `dev-wired-normal-12x5`, and `dev-blind-12x5` (`steps=32, n_scale=0.1`)."""
    fake_fn, calls = _make_recording_fake_search(
        action_value=0.0, macro_len=2, macro_step1_value=0.04, gain_per_fork=2.5, belief_entropy_val=0.61
    )
    monkeypatch.setattr(fw, "SearchConfig", _FakeSearchConfig)
    monkeypatch.setattr(fw, "search_at_fork", fake_fn)

    policy = _tiny_policy(seed=7)

    # 1. Paired linear suite: exact same ProcessBatch in both modes
    batch_lin = build_dev_diag_batch("dev-linear-12x5", n_scale=0.1, steps=32, device="cpu")
    st_res = fw.eval_student_pure_neural(policy, batch_lin, steps=32, units="physical", device="cpu")
    se_res = fw.eval_search_augmented(
        policy,
        batch_lin,
        steps=32,
        search_candidates=8,
        search_horizon=12,
        search_stride=4,
        macro_len=2,
        units="physical",
        device="cpu",
    )

    for res in (st_res, se_res):
        _assert_no_nan_or_inf(res)
        _ = json.dumps(res, allow_nan=False)
        for req_key in (
            "mean_loss",
            "in_band_pct",
            "safe_rate_pct",
            "cmd_tv",
            "boundary_push_out_rate_pct",
            "boundary_push_out_rate_384_720_pct",
            "pre_clip_mean_abs",
            "post_clip_mean_abs",
            "clip_eat_frac_pct",
        ):
            assert req_key in res and res[req_key] is not None

    assert st_res["search_used"] is False
    assert st_res["privileged"] is False
    assert se_res["search_used"] is True
    assert se_res["causal_frozen_verified"] is True
    assert se_res["resample_future_disturbances"] is True
    assert se_res["n_belief_worlds"] == 1
    assert se_res["mean_search_gain_per_fork"] == pytest.approx(2.5, abs=1e-6)
    assert se_res["mean_belief_entropy"] == pytest.approx(0.61, abs=1e-6)
    assert se_res["n_fork_calls"] == len(calls) > 0

    # Strict causal zero-future-leakage verified on every fork call!
    seeds_seen: set[int] = set()
    for c in calls:
        assert c["frozen_at"] == c["k"]
        assert c["frozen_replay_only"] is True
        assert c["resample_future_disturbances"] is True
        assert c["horizon_ticks"] == 12
        assert c["n_belief_worlds"] == 1
        assert c["unpaired_obs"] is False
        assert c["bootstrap_weight"] == pytest.approx(0.0)
        assert c["has_prior"] is True
        assert c["has_dt"] is True
        assert c["k"] % 4 == 0
        seeds_seen.add(c["search_seed"])
    assert len(seeds_seen) == len(calls)

    # 2. Blind suite (`dev-blind-12x5`): MUST automatically use POMDP belief-set worlds (n_belief_worlds >= 2)
    calls.clear()
    batch_blind = build_dev_diag_batch("dev-blind-12x5", n_scale=0.1, steps=32, device="cpu")
    se_blind = fw.eval_search_augmented(
        policy,
        batch_blind,
        steps=32,
        search_candidates=8,
        search_horizon=12,
        search_stride=8,
        units="physical",
        device="cpu",
    )
    _assert_no_nan_or_inf(se_blind)
    assert se_blind["unpaired"] is True
    assert se_blind["n_belief_worlds"] >= 2
    assert len(calls) > 0
    for c in calls:
        assert c["frozen_at"] == c["k"]
        assert c["resample_future_disturbances"] is True
        assert c["n_belief_worlds"] >= 2
        assert c["unpaired_obs"] is True

    # 3. Wired suite (`dev-wired-normal-12x5`): student & search both run cleanly without NaNs
    batch_wired = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=0.1, steps=32, device="cpu")
    st_wired = fw.eval_student_pure_neural(policy, batch_wired, steps=32, units="physical", device="cpu")
    se_wired = fw.eval_search_augmented(
        policy, batch_wired, steps=32, search_candidates=4, search_horizon=8, search_stride=8, device="cpu"
    )
    _assert_no_nan_or_inf(st_wired)
    _assert_no_nan_or_inf(se_wired)
    assert st_wired["wired"] is True
    assert se_wired["wired"] is True


# ==============================================================================
# 4. Checkpoint Auto-Discovery, Full-Checkpoint Critic Loading & CLI End-to-End
# ==============================================================================
def test_checkpoint_discovery_and_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify numeric checkpoint discovery, deploy+full checkpoint loading, JSON schema & CLI."""
    # Register fake modules cleanly via monkeypatch in sys.modules to test lazy locked import resolution too
    fake_fn, calls = _make_recording_fake_search(action_value=0.0, gain_per_fork=1.2, belief_entropy_val=0.33)
    fake_fork_mod = types.ModuleType("aio.m5_search.fork_search")
    fake_fork_mod.SearchConfig = _FakeSearchConfig  # type: ignore[attr-defined]
    fake_fork_mod.ForkSearchResult = _FakeForkSearchResult  # type: ignore[attr-defined]
    fake_fork_mod.search_at_fork = fake_fn  # type: ignore[attr-defined]

    fake_critic_mod = types.ModuleType("aio.m5_search.twohot_critic")
    fake_critic_mod.SymlogTwoHotValueHead = _FakeSymlogTwoHotValueHead  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "aio.m5_search.fork_search", fake_fork_mod)
    monkeypatch.setitem(sys.modules, "aio.m5_search.twohot_critic", fake_critic_mod)
    monkeypatch.setattr(fw, "SearchConfig", None)
    monkeypatch.setattr(fw, "search_at_fork", None)
    monkeypatch.setattr(fw, "SymlogTwoHotValueHead", None)

    run_dir = tmp_path / "run_flywheel"
    run_dir.mkdir()

    # Create checkpoints across non-lexicographic iteration numbers: 0, 25, 100
    pol0 = _tiny_policy(seed=100)
    pol25 = _tiny_policy(seed=101)
    pol100 = _tiny_policy(seed=102)
    critic25 = _FakeSymlogTwoHotValueHead(d_ch=pol25.cfg.d_ch, num_bins=33, min_symlog=-8.0, max_symlog=8.0, hidden_dim=64)

    # iter 0: deploy-only actor_iter0.pt
    save_m5_deploy_checkpoint(run_dir / "actor_iter0.pt", pol0, step_idx=0)
    # iter 25: full checkpoint ckpt_iter25.pt WITH critic weights & NO explicit critic_cfg (tests state_dict inference!)
    save_m5_deploy_checkpoint(run_dir / "actor_iter25.pt", pol25, step_idx=25)
    torch.save(
        {
            "iter": 25,
            "config": pol25.cfg.to_dict(),
            "ema_state_dict": export_deploy_state_dict(pol25),
            "value_head_state_dict": critic25.state_dict(),
        },
        run_dir / "ckpt_iter25.pt",
    )
    # iter 100: deploy-only actor_iter100.pt (must sort AFTER 25, NOT before 25!)
    save_m5_deploy_checkpoint(run_dir / "actor_iter100.pt", pol100, step_idx=100)

    discovered = fw.discover_run_checkpoints(run_dir)
    assert [p.name for p in discovered] == ["actor_iter0.pt", "ckpt_iter25.pt", "actor_iter100.pt"]

    # Confirm critic loads from ckpt_iter25.pt with inferred num_bins/min_symlog/max_symlog/hidden_dim
    loaded25 = fw.load_flywheel_checkpoint(run_dir / "ckpt_iter25.pt", device="cpu")
    assert isinstance(loaded25.policy, M5Policy)
    assert isinstance(loaded25.critic, _FakeSymlogTwoHotValueHead)
    assert loaded25.critic.num_bins == 33
    assert loaded25.critic.hidden_dim == 64
    assert loaded25.critic.min_symlog == pytest.approx(-8.0)
    assert loaded25.critic.max_symlog == pytest.approx(8.0)
    assert loaded25.meta["has_critic"] is True
    assert loaded25.meta["checkpoint_step"] == 25

    # Run CLI end-to-end with --run-dir, --out-json, --out-md on small dev-linear-12x5
    out_json = tmp_path / "flywheel_report.json"
    out_md = tmp_path / "flywheel_verdict.md"
    rc = flywheel_cli_main(
        [
            "--run-dir",
            str(run_dir),
            "--suites",
            "dev-linear-12x5",
            "--steps",
            "32",
            "--n-scale",
            "0.1",
            "--search-candidates",
            "4",
            "--search-horizon",
            "8",
            "--search-stride",
            "8",
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    # Verify strict RFC-8259 JSON parsing & exact schema
    raw_txt = out_json.read_text(encoding="utf-8")
    payload = json.loads(raw_txt)
    _assert_no_nan_or_inf(payload)
    _ = json.dumps(payload, allow_nan=False)

    assert payload["schema"] == fw.SCHEMA_VERSION
    assert payload["pure_dev_only"] is True
    assert payload["frozen_eval_touched"] is False
    assert payload["anti_overfit_audit"]["disjoint_from_frozen_h5_suites"] is True
    assert payload["anti_overfit_audit"]["disjoint_from_frozen_eval_mech_20"] is True
    assert len(payload["rounds"]) == 3
    assert [r["checkpoint_step"] for r in payload["rounds"]] == [0, 25, 100]
    assert payload["rounds"][1]["has_critic"] is True
    assert any(c["has_critic"] and c["bootstrap_weight"] == pytest.approx(1.0) for c in calls)
    assert any((not c["has_critic"]) and c["bootstrap_weight"] == pytest.approx(0.0) for c in calls)

    verdict = payload["verdict"]
    for k in (
        "flywheel_pass",
        "status",
        "metric1_pass",
        "metric2_pass",
        "metric3_pass",
        "metric1_search_gain",
        "metric2_distill_retention",
        "metric3_compounding_progress",
        "references",
        "rounds",
        "transitions",
    ):
        assert k in verdict
    assert verdict["references"]["hold_ref"] == pytest.approx(63.45)
    assert verdict["references"]["omniplan_ref"] == pytest.approx(44.77)

    md_txt = out_md.read_text(encoding="utf-8")
    assert "Three-Metric Flywheel Gate" in md_txt
    assert "Hold" in md_txt and "AIO M.2.30M.OmniPlan" in md_txt
