"""Regression tests for #278: dev-val candidate eligibility gate across all 3 entry points."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.dev_val import (
    DEV_SELECTION_ELIGIBILITY_VERSION,
    DEV_VAL_PROTOCOL,
    DEV_VAL_SPECS,
    DevValCache,
    _cli_main,
    dev_eval_id,
    evaluate_dev_candidate_eligibility,
    evaluate_dev_validation,
    rescore_dev_candidates,
    should_promote_dev_candidate,
)
from aio.m2_net import AIOM2Net, save_aio_m2_ckpt
from aio.m2_train import _resume_dev_selection_state
from hflash.control.baselines import Hold


class _FeedbackCtl:
    """Exact #278 reproducer controller with configurable invalid-action injection."""

    def __init__(
        self,
        *,
        bad_step: int | None = None,
        bad_units: tuple[int, ...] | None = None,
        gain: float = 0.09,
        bad_val: float = float("nan"),
    ) -> None:
        self.bad_step = bad_step
        self.bad_units = bad_units
        self.gain = float(gain)
        self.bad_val = float(bad_val)
        self.step = 0

    def reset(self, spec: Any) -> None:
        self.step = 0

    def act(self, o: dict[str, Any]) -> torch.Tensor:
        e = (o["cv_target"] - o["cv_value"]) * o["cv_is_tracked"].float()
        a = (o["pairing"] * e[..., None]).sum(-2) * o["gain_sign"] * self.gain
        cur = self.step
        self.step += 1
        out = a.clamp(-1.0, 1.0)
        if self.bad_step is not None and cur == self.bad_step:
            if self.bad_units is None:
                return torch.full_like(out, self.bad_val)
            out = out.clone()
            for idx in self.bad_units:
                out[idx] = self.bad_val
        return out


class _TripThenPlaceholderNaNCtl:
    """Drives unit 0 into an early physical trip, then emits placeholder NaN ONLY AFTER unit 0 is dead."""

    def __init__(self, *, trip_step: int) -> None:
        self.trip_step = int(trip_step)
        self.step = 0

    def reset(self, spec: Any) -> None:
        self.step = 0

    def act(self, o: dict[str, Any]) -> torch.Tensor:
        u = o["mv_mask"]
        a = torch.zeros_like(u)
        cur = self.step
        self.step += 1
        if cur > self.trip_step:
            a[0] = float("nan")
        return a


def test_278_exact_reproducer_final_step_nan_loses_to_hold() -> None:
    """Exact #278 reproducer: 6/6 final-step NaN keeps dev_main=+4.02 & safe=0%, but is ineligible -> Hold wins."""
    torch.set_num_threads(1)
    spec1 = DEV_VAL_SPECS[:1]
    report = rescore_dev_candidates(
        [("hold", Hold), ("last_invalid", lambda: _FeedbackCtl(bad_step=359))],
        torch.device("cpu"),
        steps=360,
        specs=spec1,
        unit_scale=0.25,
        sim_device="cpu",
        verbose=False,
    )
    assert report["dev_selection_eligibility"]["version"] == DEV_SELECTION_ELIGIBILITY_VERSION
    assert report["has_eligible_candidate"] is True
    assert report["best_label"] == "hold"
    assert report["best_dev"] == pytest.approx(0.0, abs=1e-2)

    by_lbl = {c["label"]: c for c in report["candidates"]}
    c_hold = by_lbl["hold"]
    c_bad = by_lbl["last_invalid"]
    assert c_hold["eligible"] is True
    assert c_bad["dev_main"] > 0.0, "Score calculation must remain preserved"
    assert c_bad["suites"]["dev-mimo-12x5"]["safe"] == 0.0
    assert c_bad["eligible"] is False
    assert c_bad["eligibility"]["status"] == "ineligible"
    tr_bad = c_bad["audit"]["tracks"]["dev-mimo-12x5"]
    n_inv = c_bad["eligibility"]["summary"]["n_invalid_action_units"]
    n_trip = c_bad["eligibility"]["summary"]["n_trip_units"]
    assert n_inv >= 1 and (n_inv + n_trip) == 6
    for i, r in enumerate(tr_bad["termination_reasons"]):
        if r == "invalid_action":
            assert tr_bad["first_anomaly_steps"][i] == 359
            assert tr_bad["invalid_action_while_alive"][i] is True
            assert tr_bad["action_finite_while_alive"][i] is False
        else:
            assert r == "trip"
            assert tr_bad["first_anomaly_steps"][i] < 359
            assert tr_bad["invalid_action_while_alive"][i] is False

    # Live promotion gate agrees identically
    assert should_promote_dev_candidate(c_bad["dev_main"], 0.0, c_bad["eligibility"]) is False
    assert should_promote_dev_candidate(c_hold["dev_main"], -1e9, c_hold["eligibility"]) is True


def test_278_single_unit_step0_all_ineligible_and_post_termination_placeholder() -> None:
    """Covers the 4 additional #278 acceptance cases:
      1. Single unit emitting NaN while alive -> ineligible.
      2. Step-0 invalid action -> ineligible with first_anomaly_step=0.
      3. Post-termination placeholder NaN after an earlier physical trip -> NOT falsely flagged invalid_action.
      4. All candidates ineligible -> best_label is None and has_eligible_candidate is False.
    """
    torch.set_num_threads(1)
    spec1 = DEV_VAL_SPECS[:1]
    cache = DevValCache(steps=32)

    # 1 & 2: single-unit NaN and step-0 Inf both lose to Hold
    rep = rescore_dev_candidates(
        [
            ("hold", Hold),
            ("one_bad", lambda: _FeedbackCtl(bad_step=20, bad_units=(0,))),
            ("step0_inf", lambda: _FeedbackCtl(bad_step=0, bad_val=float("inf"))),
        ],
        torch.device("cpu"),
        steps=32,
        cache=cache,
        specs=spec1,
        unit_scale=0.25,
        sim_device="cpu",
        verbose=False,
    )
    by_lbl = {c["label"]: c for c in rep["candidates"]}
    assert rep["best_label"] == "hold"
    assert by_lbl["one_bad"]["eligible"] is False
    assert by_lbl["one_bad"]["eligibility"]["summary"]["n_invalid_action_units"] == 1
    assert by_lbl["one_bad"]["audit"]["tracks"]["dev-mimo-12x5"]["first_anomaly_steps"][0] == 20
    assert by_lbl["step0_inf"]["eligible"] is False
    assert by_lbl["step0_inf"]["audit"]["tracks"]["dev-mimo-12x5"]["first_anomaly_steps"] == [0] * 6
    assert by_lbl["step0_inf"]["audit"]["tracks"]["dev-mimo-12x5"]["termination_reasons"] == ["invalid_action"] * 6

    # 4: All candidates ineligible -> best_label is None
    rep_none = rescore_dev_candidates(
        [
            ("one_bad", lambda: _FeedbackCtl(bad_step=20, bad_units=(0,))),
            ("step0_inf", lambda: _FeedbackCtl(bad_step=0, bad_val=float("nan"))),
        ],
        torch.device("cpu"),
        steps=32,
        cache=cache,
        specs=spec1,
        unit_scale=0.25,
        sim_device="cpu",
        verbose=False,
    )
    assert rep_none["has_eligible_candidate"] is False
    assert rep_none["best_label"] is None
    assert rep_none["best_dev"] == -1e9

    # 3: Post-termination placeholder NaN after a physical trip is NOT falsely penalized
    import hflash
    from aio.dev_val import _run_dev_window

    batch_trip = hflash.build(4, family="safety_trip_unstable", seed=900_999)
    # Force an immediate deterministic physical trip on unit 0 at step 0 via tight synthetic trip bounds
    batch_trip.c["trip_lo"] = batch_trip.c["trip_lo"].clone()
    batch_trip.c["trip_hi"] = batch_trip.c["trip_hi"].clone()
    batch_trip.c["trip_lo"][0, :] = 1e6
    batch_trip.c["trip_hi"][0, :] = -1e6
    batch_trip.c["trip_lo"][1:, :] = -1e9
    batch_trip.c["trip_hi"][1:, :] = 1e9

    _, safe_pct, det = _run_dev_window(
        batch_trip, _TripThenPlaceholderNaNCtl(trip_step=0), steps=10, is_mech=False, return_details=True
    )
    assert safe_pct == pytest.approx(75.0, abs=1e-6)
    assert det["termination_reasons"][0] == "trip"
    assert det["first_anomaly_steps"][0] == 0
    assert det["invalid_action_while_alive"][0] is False
    assert det["post_termination_nonfinite_action"][0] is True
    assert det["n_invalid_action_units"] == 0
    assert det["n_trip_units"] == 1
    audit_mock = {
        "protocol": DEV_VAL_PROTOCOL,
        "dev_main": 12.5,
        "tracks": {"synthetic-trip": {**det, "candidate_losses": [500.0, 1.0, 1.0, 1.0]}},
    }
    elig_trip = evaluate_dev_candidate_eligibility(audit_mock, dev_main=12.5)
    assert elig_trip["eligible"] is True
    assert elig_trip["summary"]["n_invalid_action_units"] == 0
    assert elig_trip["summary"]["n_trip_units"] == 1

    # Missing telemetry on legacy audit -> status == "unknown" and eligible == False
    legacy_elig = evaluate_dev_candidate_eligibility(
        {"protocol": DEV_VAL_PROTOCOL, "dev_main": 50.0, "tracks": {"dev-mimo-12x5": {"safe": 100.0}}},
        dev_main=50.0,
    )
    assert legacy_elig["status"] == "unknown"
    assert legacy_elig["eligible"] is False


def test_278_three_entrypoints_agree_on_nan_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All 3 entry points (CLI rescore, rescore_dev_candidates, _resume_dev_selection_state) agree on NaN checkpoint."""
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    spec1 = DEV_VAL_SPECS[:1]

    net_good = AIOM2Net(d=16, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2), max_lag=2).eval()
    net_nan = AIOM2Net(d=16, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=16, lags=(1, 2), max_lag=2).eval()
    with torch.no_grad():
        net_nan.planner.mu_init[-1].bias.fill_(float("nan"))

    p_good = tmp_path / "good.pt"
    p_nan = tmp_path / "best_dev.pt"
    save_aio_m2_ckpt(str(p_good), net_good, policy_ema=net_good, meta={"iter": 10, "best_dev": 1.0, "best_dev_id": "legacy"})
    save_aio_m2_ckpt(str(p_nan), net_nan, policy_ema=net_nan, meta={"iter": 20, "best_dev": 99.0, "best_dev_id": "legacy"})

    # 1. CLI entrypoint (`_cli_main` -> `rescore_checkpoint_paths` -> `rescore_dev_candidates`)
    out_json = tmp_path / "cli_report.json"
    # Use small steps=16 and 1 track via rescore_checkpoint_paths directly AND test _cli_main JSON dump
    from aio.dev_val import rescore_checkpoint_paths

    rep = rescore_checkpoint_paths(
        [p_good, p_nan], cpu, steps=16, specs=spec1, unit_scale=0.25, sim_device="cpu", verbose=False
    )
    assert rep["best_label"] == str(p_good)
    by_p = {c["label"]: c for c in rep["candidates"]}
    assert by_p[str(p_good)]["eligible"] is True
    assert by_p[str(p_nan)]["eligible"] is False
    assert by_p[str(p_nan)]["eligibility"]["summary"]["n_invalid_action_units"] == 6

    # 2. Historical candidate rescore (`_resume_dev_selection_state`) when ONLY the NaN best_dev.pt exists
    cur_id = dev_eval_id(steps=16, specs=spec1, unit_scale=0.25, sim_device="cpu", eval_device="cpu", amp=False)
    orig_bytes = p_nan.read_bytes()
    best_dev, _, rows = _resume_dev_selection_state(
        {"best_dev": 99.0, "best_dev_id": "legacy"},
        best_dev_id=cur_id,
        reset_best=False,
        start_iter=20,
        out_dir=tmp_path,
        select_by="dev",
        dev_val_every=10,
        dev_val_steps=16,
        policy_template=net_good,
        device=cpu,
        amp=False,
        eval_ema=True,
        sim_device="cpu",
        dev_val_cache=DevValCache(steps=16),
        run_name="test278",
        rescore_legacy_candidates=True,
        specs=spec1,
        unit_scale=0.25,
        verbose=False,
    )
    assert best_dev == -1e9
    assert len(rows) == 1 and rows[0]["eligible"] is False
    assert p_nan.read_bytes() == orig_bytes, "Ineligible rescore must NOT overwrite existing file"

    # 3. Live evaluation gate matches identically on net_nan
    cache_live = DevValCache(steps=16)
    from aio.m2_net import AIOM2Controller

    _, dm_nan = evaluate_dev_validation(
        lambda: AIOM2Controller(net_nan, device=cpu, amp=False),
        cpu,
        steps=16,
        cache=cache_live,
        specs=spec1,
        unit_scale=0.25,
        sim_device="cpu",
        verbose=False,
    )
    elig_live = evaluate_dev_candidate_eligibility(cache_live.last_audit, dev_main=dm_nan)
    assert elig_live["eligible"] is False
    assert should_promote_dev_candidate(dm_nan, -1e9, elig_live) is False

    # Confirm CLI prints cleanly when best_label is None (doesn't crash)
    import aio.dev_val as dv_mod

    monkeypatch.setattr(dv_mod, "DEV_VAL_SPECS", spec1)
    out_none = tmp_path / "cli_none.json"
    rc = _cli_main(["--ckpt", str(p_nan), "--steps", "8", "--unit-scale", "0.25", "--sim-device", "cpu", "--device", "cpu", "--out", str(out_none)])
    assert rc == 0
    cli_data = json.loads(out_none.read_text(encoding="utf-8"))
    assert cli_data["best_label"] is None
    assert cli_data["has_eligible_candidate"] is False
