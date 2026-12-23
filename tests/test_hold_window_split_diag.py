"""Tests for the exact 33-Quiet / 25-Active Hold-Window diagnostic (Issue #591 Comment #14)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from aio.m4.dev_diag_720 import (
    HOLD_PRE32_IN_BAND_THRESHOLD,
    HOLD_WINDOW_SPLIT_SUITES,
    dumps_strict_json,
    format_hold_window_split_line,
    load_dev_bench_refs,
    load_hold_pre32_mask,
    run_dev_720_diagnostic,
    summarize_hold_window_split,
)
from hflash.control.baselines import Hold

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLI_SCRIPT = _REPO_ROOT / "scripts" / "eval_hold_window_split.py"

EXPECTED_SUITE_COUNTS: dict[str, tuple[int, int, int]] = {
    # suite_name: (total, quiet, active)
    "dev-linear-12x5": (16, 9, 7),
    "dev-linear-24x10": (8, 4, 4),
    "dev-linear-48x20": (4, 1, 3),
    "dev-wired-normal-12x5": (16, 11, 5),
    "dev-fault-12x5": (8, 3, 5),
    "dev-mech-train6": (6, 5, 1),
}


def _strict_json_loads(raw: str) -> Any:
    def _forbid(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON token: {token!r}")

    return json.loads(raw, parse_constant=_forbid)


def _make_synthetic_58_report(
    mask: dict[str, list[bool]],
    *,
    quiet_ko_indices: set[int] | None = None,
    quiet_pre32_tv: float = 0.01,
    active_pre32_ib_list: list[float] | None = None,
    active_pre32_tv_list: list[float] | None = None,
    active_post32_ib_list: list[float] | None = None,
    active_post96_ib_list: list[float] | None = None,
    active_post96_tv_list: list[float] | None = None,
    active_recovered_list: list[bool] | None = None,
    active_recovery_ticks_list: list[float | None] | None = None,
    include_windows: bool = True,
    loss_scale_vs_hold: float = 1.0,
    bench_score: float | None = None,
) -> dict[str, Any]:
    """Build a deterministic 58-unit full_720 report for unit & CLI testing."""
    refs = load_dev_bench_refs()
    full_suites_ref = refs["modes"]["full_720"]["suites"]
    ko_set = set(quiet_ko_indices or ())

    suites_out: dict[str, Any] = {}
    q_idx = 0
    a_idx = 0

    for sname in HOLD_WINDOW_SPLIT_SUITES:
        m_list = mask[sname]
        h_losses = full_suites_ref[sname]["hold_losses"]
        units_out: list[dict[str, Any]] = []
        for u_i, is_quiet in enumerate(m_list):
            if is_quiet:
                pre_ib = 85.0 if (q_idx in ko_set) else 100.0
                pre_tv = quiet_pre32_tv
                pre_loss = 2.0 if (q_idx in ko_set) else 0.0
                p32_ib = 70.0
                p32_loss = 4.0
                p96_ib = 75.0
                p96_tv = 0.02
                p96_loss = 3.0
                rec = True
                rec_t: float | None = 10.0
                q_idx += 1
            else:
                pre_ib = active_pre32_ib_list[a_idx] if active_pre32_ib_list is not None else 55.0
                pre_tv = active_pre32_tv_list[a_idx] if active_pre32_tv_list is not None else 0.05
                pre_loss = 10.0 + float(a_idx)
                p32_ib = active_post32_ib_list[a_idx] if active_post32_ib_list is not None else 45.0
                p32_loss = 12.0 + float(a_idx)
                p96_ib = active_post96_ib_list[a_idx] if active_post96_ib_list is not None else 48.0
                p96_tv = active_post96_tv_list[a_idx] if active_post96_tv_list is not None else 0.08
                p96_loss = 15.0 + float(a_idx)
                rec = active_recovered_list[a_idx] if active_recovered_list is not None else (a_idx % 2 == 0)
                if active_recovery_ticks_list is not None:
                    rec_t = active_recovery_ticks_list[a_idx]
                else:
                    rec_t = float(10 + 2 * a_idx) if rec else None
                a_idx += 1

            u_rec: dict[str, Any] = {
                "unit_idx": u_i,
                "events": {
                    "first_disturbance": {
                        "detected": True,
                        "event_tick": 40,
                        "pre_32": {
                            "start_tick": 8,
                            "end_tick": 40,
                            "n_ticks": 32,
                            "in_band_pct": pre_ib,
                            "cmd_tv": pre_tv,
                            "loss": pre_loss,
                            "actuator_tv": pre_tv,
                        },
                        "post_32": {
                            "start_tick": 40,
                            "end_tick": 72,
                            "n_ticks": 32,
                            "in_band_pct": p32_ib,
                            "cmd_tv": p96_tv,
                            "loss": p32_loss,
                            "actuator_tv": p96_tv,
                        },
                        "post_96": {
                            "start_tick": 40,
                            "end_tick": 136,
                            "n_ticks": 96,
                            "in_band_pct": p96_ib,
                            "cmd_tv": p96_tv,
                            "loss": p96_loss,
                            "actuator_tv": p96_tv,
                        },
                        "recovered": rec,
                        "recovery_ticks": rec_t,
                    }
                },
            }
            if include_windows:
                u_loss = float(h_losses[u_i]) * float(loss_scale_vs_hold)
                u_rec["windows"] = {
                    "0-720": {
                        "slot": "full",
                        "scored_loss": u_loss,
                        "loss": u_loss,
                    }
                }
            units_out.append(u_rec)

        suites_out[sname] = {
            "n_units": len(m_list),
            "steps": 720,
            "full_window_label": "0-720",
            "units": units_out,
        }

    report: dict[str, Any] = {
        "schema": "aio-dev-720-diag/1.0",
        "config": {
            "suites": list(HOLD_WINDOW_SPLIT_SUITES),
            "steps": 720,
            "n_scale": 1.0,
            "units": "physical",
        },
        "suites": suites_out,
    }
    if bench_score is not None:
        report["bench_score"] = float(bench_score)
    return report


def test_cached_hold_pre32_mask_exact_counts_and_strict_json() -> None:
    refs = load_dev_bench_refs()
    encoded = dumps_strict_json(refs, indent=0)
    _strict_json_loads(encoded)

    mask = load_hold_pre32_mask()
    assert list(mask.keys()) == list(HOLD_WINDOW_SPLIT_SUITES)

    total_n = 0
    total_q = 0
    total_a = 0
    for sname, (exp_n, exp_q, exp_a) in EXPECTED_SUITE_COUNTS.items():
        m = mask[sname]
        assert all(isinstance(v, bool) for v in m)
        assert len(m) == exp_n
        q_cnt = sum(1 for v in m if v)
        a_cnt = len(m) - q_cnt
        assert q_cnt == exp_q, f"{sname}: expected {exp_q} quiet, got {q_cnt}"
        assert a_cnt == exp_a, f"{sname}: expected {exp_a} active, got {a_cnt}"
        total_n += len(m)
        total_q += q_cnt
        total_a += a_cnt

    assert total_q == 33
    assert total_a == 25
    assert total_n == 58

    # Returned mask must be a defensive copy so mutations do not pollute cached refs
    first_val = mask["dev-linear-12x5"][0]
    mask["dev-linear-12x5"][0] = not first_val
    assert load_hold_pre32_mask()["dev-linear-12x5"][0] == first_val


def test_summarize_hold_window_split_raw_wrapped_and_exact_metrics() -> None:
    mask = load_hold_pre32_mask()
    rec_flags = [i < 12 for i in range(25)]  # 12/25 = 48.0%
    rec_ticks: list[float | None] = [float(4 * (i + 1)) if i < 12 else None for i in range(25)]
    # Median of [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48] = (24 + 28) / 2 = 26.0
    raw = _make_synthetic_58_report(
        mask,
        quiet_ko_indices={0, 5, 10, 15, 20, 25, 30, 32},  # 8 knocked out
        quiet_pre32_tv=0.0125,
        active_pre32_ib_list=[50.0 + float(i) for i in range(25)],  # mean = 62.0
        active_pre32_tv_list=[0.02 + 0.001 * i for i in range(25)],  # mean = 0.032
        active_post32_ib_list=[40.0 + float(i) for i in range(25)],  # mean = 52.0
        active_post96_ib_list=[30.0 + 2.0 * i for i in range(25)],  # mean = 54.0
        active_post96_tv_list=[0.04] * 25,
        active_recovered_list=rec_flags,
        active_recovery_ticks_list=rec_ticks,
    )
    wrapped = {"step": 100, "dev_eval": {"bench_score": -29.66}, "report": raw}

    t0 = time.perf_counter()
    s_raw = summarize_hold_window_split(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    s_wrap = summarize_hold_window_split(wrapped)

    assert s_raw == s_wrap
    assert elapsed_ms < 25.0  # typically < 0.5 ms
    _strict_json_loads(dumps_strict_json(s_raw, indent=0))

    assert s_raw["n_total"] == 58
    assert s_raw["has_ref"] is False

    q = s_raw["quiet33"]
    assert q["n"] == 33
    assert q["knocked_out"] == 8
    assert q["pre32_in_band_pct"] == pytest.approx((25 * 100.0 + 8 * 85.0) / 33.0, abs=1e-9)
    assert q["pre32_cmd_tv"] == pytest.approx(0.0125, abs=1e-9)
    assert q["pre32_loss"] == pytest.approx((8 * 2.0) / 33.0, abs=1e-9)
    assert q["post96_in_band_pct"] == pytest.approx(75.0, abs=1e-9)
    assert q["post96_cmd_tv"] == pytest.approx(0.02, abs=1e-9)
    assert q["post96_loss"] == pytest.approx(3.0, abs=1e-9)

    a = s_raw["active25"]
    assert a["n"] == 25
    assert a["pre32_in_band_pct"] == pytest.approx(62.0, abs=1e-9)
    assert a["pre32_cmd_tv"] == pytest.approx(0.032, abs=1e-9)
    assert a["pre32_loss"] == pytest.approx(22.0, abs=1e-9)
    assert a["post32_in_band_pct"] == pytest.approx(52.0, abs=1e-9)
    assert a["post32_loss"] == pytest.approx(24.0, abs=1e-9)
    assert a["post96_in_band_pct"] == pytest.approx(54.0, abs=1e-9)
    assert a["post96_cmd_tv"] == pytest.approx(0.04, abs=1e-9)
    assert a["post96_loss"] == pytest.approx(27.0, abs=1e-9)
    assert a["recovery_rate_pct"] == pytest.approx(48.0, abs=1e-9)
    assert a["median_recovery_ticks"] == pytest.approx(26.0, abs=1e-9)
    assert "lower_pre32_cmd_tv_count" not in a

    line = format_hold_window_split_line(s_raw, prefix="[step 100]")
    assert line.startswith("[step 100] HoldSplit(58):")
    assert "quiet33 ko=8/33" in line
    assert "active25 pre32_ib=62.00%" in line
    assert "post96_ib=54.00%" in line
    assert "rec=48.0%(26.0t)" in line


def test_summarize_hold_window_split_pairwise_ref_counters_and_validation() -> None:
    mask = load_hold_pre32_mask()
    ref_raw = _make_synthetic_58_report(
        mask,
        active_pre32_tv_list=[0.10] * 25,
        active_pre32_ib_list=[60.0] * 25,
        active_post96_ib_list=[50.0] * 25,
    )
    # 21 units strictly lower cmd_tv, 2 tied (within 1e-13), 2 higher
    cand_tv = [0.05] * 21 + [0.10, 0.10 - 1e-14, 0.12, 0.15]
    # 4 improved (> +1e-6), 15 worse (< -1e-6), 6 tied (within +-1e-6) — mirrors Comment #14
    cand_p96 = [55.0] * 4 + [40.0] * 15 + [50.0, 50.0 + 1e-7, 50.0 - 1e-7, 50.0, 50.0, 50.0]
    cand_pre = [65.0] * 7 + [55.0] * 10 + [60.0] * 8

    cand_raw = _make_synthetic_58_report(
        mask,
        active_pre32_tv_list=cand_tv,
        active_pre32_ib_list=cand_pre,
        active_post96_ib_list=cand_p96,
    )
    ref_wrapped = {"step": 100, "report": ref_raw}

    summary = summarize_hold_window_split(cand_raw, ref_report=ref_wrapped)
    assert summary["has_ref"] is True
    a = summary["active25"]
    assert a["lower_pre32_cmd_tv_count"] == 21
    assert a["post96_in_band_improved"] == 4
    assert a["post96_in_band_worse"] == 15
    assert a["post96_in_band_tied"] == 6
    assert a["pre32_in_band_improved"] == 7
    assert a["pre32_in_band_worse"] == 10
    assert a["pre32_in_band_tied"] == 8

    line = format_hold_window_split_line(summary)
    assert "vs_ref: tv_down=21/25 post96_ib=+4/-15/=6" in line

    # Unit-count mismatch (e.g., screen_384 n_scale=0.5) must fail loudly
    bad_rep = _make_synthetic_58_report(mask)
    bad_rep["suites"]["dev-linear-12x5"]["units"] = bad_rep["suites"]["dev-linear-12x5"]["units"][:8]
    with pytest.raises(ValueError, match="unit count mismatch"):
        summarize_hold_window_split(bad_rep)


def test_hold_live_full720_reproduces_comment_14_zero_knocked_out() -> None:
    """Live Hold rollout on the 6 standard full_720 suites reproduces Comment #14 exact numbers."""
    hold_rep = run_dev_720_diagnostic(
        Hold,
        suites=HOLD_WINDOW_SPLIT_SUITES,
        steps=720,
        n_scale=1.0,
        device="cpu",
        units="physical",
        calm=False,
    )
    summary = summarize_hold_window_split(hold_rep)
    assert summary["n_total"] == 58
    assert summary["quiet33"]["n"] == 33
    assert summary["quiet33"]["knocked_out"] == 0
    assert summary["quiet33"]["pre32_in_band_pct"] == pytest.approx(100.0, abs=1e-6)
    assert summary["quiet33"]["pre32_cmd_tv"] == pytest.approx(0.0, abs=1e-9)

    assert summary["active25"]["n"] == 25
    assert summary["active25"]["pre32_in_band_pct"] == pytest.approx(52.42, abs=0.05)
    assert summary["active25"]["post96_in_band_pct"] == pytest.approx(39.36, abs=0.05)
    assert summary["active25"]["pre32_cmd_tv"] == pytest.approx(0.0, abs=1e-9)

    # Verify live Hold report breadth = 0/58 and warm audit latency < 1 ms
    from scripts.eval_hold_window_split import extract_full720_score_and_breadth

    meta = extract_full720_score_and_breadth(hold_rep)
    assert meta["beats_hold_units"] == 0
    assert meta["beats_hold_total"] == 58
    assert meta["bench_score"] == pytest.approx(0.0, abs=1e-2)

    _ = summarize_hold_window_split(hold_rep)  # warm cache
    t0 = time.perf_counter()
    _ = summarize_hold_window_split(hold_rep)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 5.0

    # Verify per-unit mask matches cached threshold identically
    cached_mask = load_hold_pre32_mask()
    for sname in HOLD_WINDOW_SPLIT_SUITES:
        live_mask = [
            float(u["events"]["first_disturbance"]["pre_32"]["in_band_pct"]) >= HOLD_PRE32_IN_BAND_THRESHOLD
            for u in hold_rep["suites"][sname]["units"]
        ]
        assert live_mask == cached_mask[sname]


def test_cli_eval_hold_window_split_markdown_and_json(tmp_path: Path) -> None:
    mask = load_hold_pre32_mask()
    v2_raw = _make_synthetic_58_report(
        mask,
        quiet_ko_indices=set(range(10)),  # 10/33 KO
        active_pre32_ib_list=[61.12] * 25,
        active_post96_ib_list=[49.23] * 25,
        active_pre32_tv_list=[0.08] * 25,
        loss_scale_vs_hold=0.8,  # beats Hold on all 57/58 non-zero Hold-loss units (1 mech unit has Hold loss=0.0)
        bench_score=-5.07,
    )
    v42_raw = _make_synthetic_58_report(
        mask,
        quiet_ko_indices=set(range(8)),  # 8/33 KO
        active_pre32_ib_list=[53.47] * 25,
        active_post96_ib_list=[55.0] * 4 + [40.0] * 15 + [49.23] * 6,
        active_pre32_tv_list=[0.03] * 25,  # 25/25 lower than V2
        loss_scale_vs_hold=1.2,  # beats Hold on 0/58 units
    )
    v42_wrapped = {
        "step": 100,
        "dev_eval": {"bench_score": -29.66},
        "report": v42_raw,
    }
    minimal_no_windows = _make_synthetic_58_report(mask, include_windows=False)

    p_v2 = tmp_path / "v2_step100.json"
    p_v42 = tmp_path / "eval_full_720_step100.json"
    p_min = tmp_path / "minimal.json"
    p_v2.write_text(dumps_strict_json(v2_raw), encoding="utf-8")
    p_v42.write_text(dumps_strict_json(v42_wrapped), encoding="utf-8")
    p_min.write_text(dumps_strict_json(minimal_no_windows), encoding="utf-8")

    # 1) Markdown table with --ref LABEL
    proc_md = subprocess.run(
        [
            sys.executable,
            str(_CLI_SCRIPT),
            "--report",
            f"V2={p_v2}",
            "--report",
            f"V4.2={p_v42}",
            "--ref",
            "V2",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    md = proc_md.stdout
    assert "| Run | full_720 Score | Beats Hold | Quiet-33 KO ↓ | Active-25 pre32 IB ↑ | Active-25 post96 IB ↑ | Active-25 pre32 cmd_tv |" in md
    assert "| V2 | -5.07 | 57/58 | 10/33 | 61.12% | 49.23% | 0.0800 | — (ref) | — (ref) |" in md
    assert "| V4.2 | -29.66 | 0/58 | 8/33 | 53.47% |" in md
    assert "| 0.0300 | 25/25 | +4/-15/=6 |" in md

    # 2) Strict JSON output with --ref-path PATH
    proc_json = subprocess.run(
        [
            sys.executable,
            str(_CLI_SCRIPT),
            "--report",
            f"V4.2={p_v42}",
            "--report",
            f"Minimal={p_min}",
            "--ref-path",
            str(p_v2),
            "--json",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    payload = _strict_json_loads(proc_json.stdout)
    assert payload["schema"] == "aio-hold-window-split/1.0"
    assert payload["ref_label"] == "v2_step100"
    r42 = payload["reports"]["V4.2"]
    assert r42["step"] == 100
    assert r42["bench_score"] == pytest.approx(-29.66, abs=1e-6)
    assert r42["beats_hold_units"] == 0
    assert r42["beats_hold_total"] == 58
    assert r42["summary"]["quiet33"]["knocked_out"] == 8
    assert r42["summary"]["active25"]["lower_pre32_cmd_tv_count"] == 25
    assert r42["summary"]["active25"]["post96_in_band_improved"] == 4
    assert r42["summary"]["active25"]["post96_in_band_worse"] == 15
    assert r42["summary"]["active25"]["post96_in_band_tied"] == 6

    rmin = payload["reports"]["Minimal"]
    assert rmin["bench_score"] is None
    assert rmin["beats_hold_units"] is None
    assert rmin["summary"]["quiet33"]["knocked_out"] == 0
