"""Regression tests for Issue #808: Bench v2 Static-MPC reference column consistency.

Verifies:
  1. `composite_11_track.tracks[*]["static_mpc_*"]` reference columns come strictly from
     the single canonical locked reference (`extract_locked_static_mpc_v2_tracks(refs)`) and
     are bit-exact identical across `--hold`, `--oracle`, `--static-mpc`, and `--ckpt`
     entries under the same `aio/bench_v2_refs.json`.
  2. Live evaluated `Static-model MPC` metrics (`score`, `mean_raw_loss`,
     `worst_10pct_raw_recovery`, `safe_pct`, `tracks[*]["per_unit_loss"]`) remain clearly
     separated from frozen reference columns (`static_mpc_*`), with explicit provenance
     (`refs_meta`, `static_mpc_ref_source`, `paired_stats_static_mpc_source`) and per-unit
     reproduction error audit (`static_mpc_repro_audit`) plus CLI formatting.
  3. Single-track / subset evaluations and `--no-refs` (`refs=None`) runs preserve complete
     entry-point invariance across Hold and Static-MPC without silently dropping comparable
     tracks or switching reference sources.
  4. Real end-to-end `run_bench_v2` on `invariance-adaptation` (no mocking) confirms Hold
     and Static-MPC produce identical `static_mpc_*` columns under `aio/bench_v2_refs.json`.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional

import numpy as np
import pytest

import aio.bench_v2 as bv2
from aio.bench_v2 import (
    ARCHIVED_V1_TRACKS,
    BENCH_V2_REFS_PATH,
    V1_CORE_6_TRACKS,
    V2_ALL_11_TRACKS,
    V2_NEW_TRACKS,
    audit_static_mpc_reproduction,
    extract_locked_static_mpc_v2_tracks,
    format_bench_v2_summary,
    load_bench_v2_controller,
    load_bench_v2_refs,
    run_bench_v2,
    score_per_unit_v2,
)
from hflash.bench.scale import dumps_strict

_STATIC_MPC_REF_FIELDS: tuple[str, ...] = (
    "static_mpc_score",
    "static_mpc_mean_raw_loss",
    "static_mpc_worst_10pct_raw_recovery",
    "static_mpc_safe_pct",
    "static_mpc_ref_source",
)


def _make_stub_track_report(
    tname: str,
    ref_tr: Mapping[str, Any],
    *,
    mode: str,
    live_mpc_overrides: Optional[Mapping[int, float]] = None,
) -> dict[str, Any]:
    h_l = [float(x) for x in ref_tr["hold_losses"]]
    o_l = [float(x) for x in ref_tr["oracle_losses"]]
    tf = float(ref_tr["tau_floor"])
    n_u = int(ref_tr["n_units"])

    if mode == "hold":
        losses: list[Optional[float]] = list(h_l)
    elif mode == "oracle":
        losses = [float(x) for x in ref_tr["oracle_raw_losses"]]
    elif mode == "public":
        losses = [float(x) for x in ref_tr["omniplan_losses"]]
    else:
        assert mode == "static_mpc"
        losses = [None if x is None else float(x) for x in ref_tr["static_mpc_losses"]]
        if live_mpc_overrides:
            for idx, val in live_mpc_overrides.items():
                losses[idx] = float(val)

    all_present = all(x is not None for x in losses)
    if all_present:
        f_losses = [float(x) for x in losses]
        sc = score_per_unit_v2(f_losses, h_l, o_l, tau_floor=tf)
        bench_score: Optional[float] = sc["bench_score"]
        mean_j: Optional[float] = sc["mean_raw_loss"]
        w10: Optional[float] = sc["worst_10pct_raw_recovery"]
        safe_pct: Optional[float] = 100.0
        per_unit_score: list[Optional[float]] = list(sc["per_unit_score"])
        per_unit_raw: list[Optional[float]] = list(sc["per_unit_raw_score"])
    else:
        bench_score = None
        mean_j = None
        w10 = None
        safe_pct = None
        per_unit_score = [None] * n_u
        per_unit_raw = [None] * n_u

    return {
        "track": tname,
        "n_units": n_u,
        "steps": int(ref_tr["steps"]),
        "batch_sha256": str(ref_tr["batch_sha256"]),
        "tau_floor": tf,
        "hold_losses": h_l,
        "oracle_losses": o_l,
        "per_unit_loss": losses,
        "per_unit_score": per_unit_score,
        "per_unit_raw_score": per_unit_raw,
        "per_unit_safe": [None if x is None else True for x in losses],
        "bench_score": bench_score,
        "mean_raw_loss": mean_j,
        "mean_loss": mean_j,
        "worst_10pct_raw_recovery": w10,
        "worst10": w10,
        "safe_pct": safe_pct,
    }


def _patch_fast_evaluators(
    monkeypatch: pytest.MonkeyPatch,
    refs: Mapping[str, Any],
    mpc_overrides: Mapping[str, Mapping[int, float]],
) -> None:
    def _mk(tname: str):
        def _eval(ctl: Any, *, mode: str = "public", device: str = "cpu", refs_track: Any = None, **kw: Any) -> dict[str, Any]:
            return _make_stub_track_report(
                tname,
                refs["tracks"][tname],
                mode=mode,
                live_mpc_overrides=mpc_overrides.get(tname),
            )

        return _eval

    monkeypatch.setattr(bv2, "evaluate_siso_1x1", _mk("siso-1x1"))
    monkeypatch.setattr(bv2, "evaluate_wired_cascade_12x5", _mk("wired-cascade-12x5"))
    monkeypatch.setattr(bv2, "evaluate_scale_invariance_n48", _mk("scale-invariance-n48"))
    monkeypatch.setattr(bv2, "evaluate_invariance_adaptation_v2", _mk("invariance-adaptation"))


def test_issue_808_hold_and_static_mpc_identical_reference_columns_under_locked_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold, Oracle, Static-MPC, and candidate entries emit identical `static_mpc_*` reference columns."""
    refs = load_bench_v2_refs(BENCH_V2_REFS_PATH)
    # Reproduce the exact Issue #808 live-vs-locked per-unit discrepancies on CPU
    mpc_overrides = {
        "siso-1x1": {7: 60.112388},
        "wired-cascade-12x5": {6: 70.452705},
        "scale-invariance-n48": {2: 26.173326},
        "invariance-adaptation": {10: 86.378829},
    }
    _patch_fast_evaluators(monkeypatch, refs, mpc_overrides)

    reports = {
        "hold": run_bench_v2(
            ctl=None,
            mode="hold",
            controller_meta={"name": "Hold", "type": "hold"},
            tracks=V2_NEW_TRACKS,
            device="cpu",
            refs=refs,
            refs_path=BENCH_V2_REFS_PATH,
        ),
        "oracle": run_bench_v2(
            ctl=None,
            mode="oracle",
            controller_meta={"name": "Causal Oracle", "type": "oracle"},
            tracks=V2_NEW_TRACKS,
            device="cpu",
            refs=refs,
            refs_path=BENCH_V2_REFS_PATH,
        ),
        "static_mpc": run_bench_v2(
            ctl=None,
            mode="static_mpc",
            controller_meta={"name": "Static-model MPC", "type": "static_mpc"},
            tracks=V2_NEW_TRACKS,
            device="cpu",
            refs=refs,
            refs_path=BENCH_V2_REFS_PATH,
        ),
        "public": run_bench_v2(
            ctl=None,
            mode="public",
            controller_meta={"name": "AIO M.6 TestCandidate", "type": "m6"},
            tracks=V2_NEW_TRACKS,
            device="cpu",
            refs=refs,
            refs_path=BENCH_V2_REFS_PATH,
        ),
    }

    exp_sha = hashlib.sha256(BENCH_V2_REFS_PATH.read_bytes()).hexdigest()
    for name, rep in reports.items():
        _ = dumps_strict(rep)
        assert rep["refs_meta"]["loaded"] is True
        assert rep["refs_meta"]["sha256"] == exp_sha
        assert rep["refs_meta"]["static_mpc_ref_source"] == "locked_refs"
        assert rep["refs_meta"]["paired_stats_static_mpc_source"] == "locked_refs"
        comp = rep["composite_11_track"]
        assert comp["evaluated_v2_source"] == "live_rerun"
        assert comp["static_mpc_ref_source"] == "locked_refs"
        assert comp["paired_stats_static_mpc_source"] == "locked_refs"
        assert comp["mpc_comparable_count"] == 8
        assert comp["mpc_comparable_mean"] == 68.56
        assert comp["mpc_comparable_safe_pct"] == 100.0
        if name != "static_mpc":
            assert "static_mpc_repro_audit" not in rep

    # All 11 tracks must have bit-exact identical `static_mpc_*` reference columns across all modes
    hold_tracks = reports["hold"]["composite_11_track"]["tracks"]
    for mode_name in ("oracle", "static_mpc", "public"):
        other_tracks = reports[mode_name]["composite_11_track"]["tracks"]
        for tname in V2_ALL_11_TRACKS:
            for field in _STATIC_MPC_REF_FIELDS:
                assert other_tracks[tname][field] == hold_tracks[tname][field], (
                    f"{mode_name} vs hold mismatch on {tname}.{field}: "
                    f"{other_tracks[tname][field]!r} != {hold_tracks[tname][field]!r}"
                )

    # Verify locked reference values on wired-cascade-12x5 & invariance-adaptation match canonical refs
    sm_tracks = reports["static_mpc"]["composite_11_track"]["tracks"]
    wc_row = sm_tracks["wired-cascade-12x5"]
    ia_row = sm_tracks["invariance-adaptation"]

    assert wc_row["static_mpc_score"] == 23.19
    assert wc_row["static_mpc_mean_raw_loss"] == pytest.approx(92.944157, abs=1e-6)
    assert wc_row["static_mpc_worst_10pct_raw_recovery"] == pytest.approx(-5449.2614, abs=1e-4)
    assert wc_row["static_mpc_ref_source"] == "locked_refs"

    assert ia_row["static_mpc_score"] == 62.63
    assert ia_row["static_mpc_mean_raw_loss"] == pytest.approx(13.053518, abs=1e-6)
    assert ia_row["static_mpc_worst_10pct_raw_recovery"] == pytest.approx(-250.7888, abs=1e-4)
    assert ia_row["static_mpc_ref_source"] == "locked_refs"

    # Live evaluated Static-MPC columns stay clearly distinguished from the frozen reference columns
    assert wc_row["mean_raw_loss"] != wc_row["static_mpc_mean_raw_loss"]
    assert wc_row["mean_raw_loss"] == pytest.approx(91.633139, abs=1e-4)
    assert ia_row["mean_raw_loss"] != ia_row["static_mpc_mean_raw_loss"]
    assert ia_row["mean_raw_loss"] == pytest.approx(14.838262, abs=1e-4)
    assert ia_row["worst_10pct_raw_recovery"] == pytest.approx(-462.0777, abs=1e-3)

    # Static-MPC report carries explicit per-unit reproduction error audit
    audit = reports["static_mpc"]["static_mpc_repro_audit"]
    assert audit["evaluated_source"] == "live_rerun"
    assert audit["reference_source"] == "locked_refs"
    assert audit["paired_stats_static_mpc_source"] == "locked_refs"
    assert audit["max_abs_unit_track"] == "invariance-adaptation"
    assert audit["max_abs_unit_idx"] == 10
    assert audit["max_abs_unit_diff_overall"] == pytest.approx(35.694877, abs=1e-5)

    wc_a = audit["tracks"]["wired-cascade-12x5"]
    assert wc_a["n_comparable_units"] == 16 and wc_a["n_units_total"] == 16
    assert wc_a["none_mask_match"] is True and wc_a["batch_sha256_match"] is True
    assert wc_a["max_abs_unit_idx"] == 6
    assert wc_a["max_abs_unit_live_loss"] == pytest.approx(70.452705, abs=1e-6)
    assert wc_a["max_abs_unit_locked_loss"] == pytest.approx(91.428985, abs=1e-6)
    assert wc_a["max_abs_unit_diff"] == pytest.approx(20.976280, abs=1e-5)

    ia_a = audit["tracks"]["invariance-adaptation"]
    assert ia_a["n_comparable_units"] == 20 and ia_a["n_units_total"] == 20
    assert ia_a["max_abs_unit_idx"] == 10
    assert ia_a["max_abs_unit_live_loss"] == pytest.approx(86.378829, abs=1e-6)
    assert ia_a["max_abs_unit_locked_loss"] == pytest.approx(50.683952, abs=1e-6)
    assert ia_a["max_abs_unit_diff"] == pytest.approx(35.694877, abs=1e-5)

    assert audit["tracks"]["siso-1x1"]["n_comparable_units"] == 28
    assert audit["tracks"]["siso-1x1"]["none_mask_match"] is True
    assert audit["tracks"]["scale-invariance-n48"]["n_comparable_units"] == 4
    assert audit["tracks"]["scale-invariance-n48"]["none_mask_match"] is True

    # CLI summary clearly distinguishes live rerun vs locked baseline and prints per-unit audit
    tbl_hold = format_bench_v2_summary(reports["hold"])
    tbl_mpc = format_bench_v2_summary(reports["static_mpc"])
    assert "RefMPC" in tbl_hold and "paired_stats_source=locked_refs" in tbl_hold
    assert "Static-MPC live rerun" not in tbl_hold
    assert "Eval columns = live_rerun, mode=static_mpc" in tbl_mpc
    assert "RefMPC columns = v1=v1_archived, v2=locked_refs" in tbl_mpc
    assert "Static-MPC live rerun" in tbl_mpc
    assert "unit 10" in tbl_mpc and "35.694877" in tbl_mpc
    assert "unit 6" in tbl_mpc and "20.976280" in tbl_mpc


def test_issue_808_subset_tracks_preserves_full_locked_reference_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-track runs still populate all 11 canonical `static_mpc_*` reference columns identically."""
    refs = load_bench_v2_refs(BENCH_V2_REFS_PATH)
    _patch_fast_evaluators(monkeypatch, refs, {"wired-cascade-12x5": {6: 70.452705}})

    rep_h = run_bench_v2(
        ctl=None,
        mode="hold",
        controller_meta={"name": "Hold", "type": "hold"},
        tracks=("wired-cascade-12x5",),
        device="cpu",
        refs=refs,
    )
    rep_m = run_bench_v2(
        ctl=None,
        mode="static_mpc",
        controller_meta={"name": "Static-model MPC", "type": "static_mpc"},
        tracks=("wired-cascade-12x5",),
        device="cpu",
        refs=refs,
    )

    ch = rep_h["composite_11_track"]
    cm = rep_m["composite_11_track"]
    assert ch["mpc_comparable_tracks"] == cm["mpc_comparable_tracks"]
    assert ch["mpc_comparable_count"] == cm["mpc_comparable_count"] == 8
    assert ch["mpc_comparable_mean"] == cm["mpc_comparable_mean"] == 68.56
    # Unselected comparable track `invariance-adaptation` has no live score -> paired eval mean is None
    assert ch["aio_on_mpc_comparable_mean"] is None
    assert cm["aio_on_mpc_comparable_mean"] is None
    for tname in V2_ALL_11_TRACKS:
        for field in _STATIC_MPC_REF_FIELDS:
            assert cm["tracks"][tname][field] == ch["tracks"][tname][field]


def test_issue_808_no_refs_mode_is_entry_point_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even under `--no-refs` (`refs=None`), Hold and Static-MPC emit identical `static_mpc_*` columns."""
    refs = load_bench_v2_refs(BENCH_V2_REFS_PATH)
    _patch_fast_evaluators(monkeypatch, refs, {"invariance-adaptation": {10: 86.378829}})

    rep_h = run_bench_v2(
        ctl=None,
        mode="hold",
        controller_meta={"name": "Hold", "type": "hold"},
        tracks=("invariance-adaptation",),
        device="cpu",
        refs=None,
    )
    rep_m = run_bench_v2(
        ctl=None,
        mode="static_mpc",
        controller_meta={"name": "Static-model MPC", "type": "static_mpc"},
        tracks=("invariance-adaptation",),
        device="cpu",
        refs=None,
    )

    for rep in (rep_h, rep_m):
        _ = dumps_strict(rep)
        assert rep["refs_meta"]["loaded"] is False
        assert rep["refs_meta"]["static_mpc_ref_source"] == "none"
        assert rep["refs_meta"]["paired_stats_static_mpc_source"] == "v1_archived_only"
        assert "static_mpc_repro_audit" not in rep

    ch = rep_h["composite_11_track"]
    cm = rep_m["composite_11_track"]
    assert ch["mpc_comparable_tracks"] == cm["mpc_comparable_tracks"] == list(V1_CORE_6_TRACKS)
    for tname in V2_ALL_11_TRACKS:
        for field in _STATIC_MPC_REF_FIELDS:
            assert cm["tracks"][tname][field] == ch["tracks"][tname][field]
    for tname in V2_NEW_TRACKS:
        assert cm["tracks"][tname]["static_mpc_score"] is None
        assert cm["tracks"][tname]["static_mpc_mean_raw_loss"] is None
        assert cm["tracks"][tname]["static_mpc_ref_source"] == "none"
    for tname in V1_CORE_6_TRACKS + ("unpaired-12x5",):
        assert cm["tracks"][tname]["static_mpc_score"] == ARCHIVED_V1_TRACKS[tname]["static_mpc_score"]
        assert cm["tracks"][tname]["static_mpc_ref_source"] == "v1_archived"
    # Live evaluated Static-MPC score/loss is still populated on the evaluated track
    assert cm["tracks"]["invariance-adaptation"]["score"] is not None
    assert cm["tracks"]["invariance-adaptation"]["mean_raw_loss"] is not None


def test_extract_locked_static_mpc_v2_tracks_canonical_and_fallback() -> None:
    """`extract_locked_static_mpc_v2_tracks` works for official refs, None, and tracks-only fallback."""
    assert extract_locked_static_mpc_v2_tracks(None) == {}
    assert extract_locked_static_mpc_v2_tracks({}) == {}
    assert audit_static_mpc_reproduction({}, None) is None

    refs = load_bench_v2_refs(BENCH_V2_REFS_PATH)
    extracted = extract_locked_static_mpc_v2_tracks(refs)
    assert set(extracted.keys()) == set(V2_NEW_TRACKS)
    assert extracted["siso-1x1"]["bench_score"] is None
    assert "mean_raw_loss" not in extracted["siso-1x1"]
    assert extracted["scale-invariance-n48"]["bench_score"] is None
    assert extracted["wired-cascade-12x5"]["bench_score"] == pytest.approx(23.1949, abs=1e-4)
    assert extracted["wired-cascade-12x5"]["mean_raw_loss"] == pytest.approx(92.944157, abs=1e-6)
    assert extracted["invariance-adaptation"]["bench_score"] == pytest.approx(62.6339, abs=1e-4)
    assert extracted["invariance-adaptation"]["mean_raw_loss"] == pytest.approx(13.053518, abs=1e-6)

    # Fallback when `static_mpc_tracks` is absent but `tracks` has `scores.static_mpc` + `static_mpc_losses`
    refs_tracks_only = {"tracks": refs["tracks"]}
    extracted_fb = extract_locked_static_mpc_v2_tracks(refs_tracks_only)
    for k in V2_NEW_TRACKS:
        assert extracted_fb[k]["bench_score"] == extracted[k]["bench_score"]
        assert extracted_fb[k].get("mean_raw_loss") == extracted[k].get("mean_raw_loss")
        assert extracted_fb[k].get("worst_10pct_raw_recovery") == extracted[k].get("worst_10pct_raw_recovery")


def test_issue_808_real_live_invariance_adaptation_hold_vs_static_mpc() -> None:
    """Real end-to-end (unmocked) Hold vs Static-MPC on `invariance-adaptation` with `aio/bench_v2_refs.json`."""
    refs = load_bench_v2_refs(BENCH_V2_REFS_PATH)
    h_ctl, h_mode, h_meta = load_bench_v2_controller(hold=True, device="cpu")
    m_ctl, m_mode, m_meta = load_bench_v2_controller(static_mpc=True, device="cpu")

    rep_h = run_bench_v2(
        ctl=h_ctl,
        mode=h_mode,  # type: ignore[arg-type]
        controller_meta=h_meta,
        tracks=("invariance-adaptation",),
        device="cpu",
        refs=refs,
        refs_path=BENCH_V2_REFS_PATH,
    )
    rep_m = run_bench_v2(
        ctl=m_ctl,
        mode=m_mode,  # type: ignore[arg-type]
        controller_meta=m_meta,
        tracks=("invariance-adaptation",),
        device="cpu",
        refs=refs,
        refs_path=BENCH_V2_REFS_PATH,
    )

    _ = dumps_strict(rep_h)
    _ = dumps_strict(rep_m)

    # Hold & Oracle anchors match locked refs verbatim
    ref_ia = refs["tracks"]["invariance-adaptation"]
    for rep in (rep_h, rep_m):
        tr = rep["tracks"]["invariance-adaptation"]
        assert tr["batch_sha256"] == ref_ia["batch_sha256"]
        assert tr["hold_losses"] == ref_ia["hold_losses"]
        assert tr["oracle_losses"] == ref_ia["oracle_losses"]

    # Every `static_mpc_*` reference column across all 11 tracks must match bit-for-bit
    ch_tracks = rep_h["composite_11_track"]["tracks"]
    cm_tracks = rep_m["composite_11_track"]["tracks"]
    for tname in V2_ALL_11_TRACKS:
        for field in _STATIC_MPC_REF_FIELDS:
            assert cm_tracks[tname][field] == ch_tracks[tname][field]

    # Reference column matches locked refs (`13.053518`), while live `tracks` + `mean_raw_loss` holds live rerun
    assert cm_tracks["invariance-adaptation"]["static_mpc_score"] == 62.63
    assert cm_tracks["invariance-adaptation"]["static_mpc_mean_raw_loss"] == pytest.approx(13.053518, abs=1e-6)
    live_losses = rep_m["tracks"]["invariance-adaptation"]["per_unit_loss"]
    assert cm_tracks["invariance-adaptation"]["mean_raw_loss"] == pytest.approx(float(np.mean(live_losses)), abs=1e-5)

    audit = rep_m["static_mpc_repro_audit"]
    assert audit["tracks"]["invariance-adaptation"]["n_comparable_units"] == 20
    assert audit["tracks"]["invariance-adaptation"]["batch_sha256_match"] is True
