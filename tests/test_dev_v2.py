"""Unit & integration tests for Pure-DEV v2 Extended 9-Track Scorer (`aio/m4/dev_v2.py` + `scripts/eval_dev_v2.py`).

Verifies:
  1. Strict anti-leakage seed disjointness across Training (`<880000` / `[10M, 800M)`),
     Frozen H5 v1 (`500000..600000`), Official Bench v2 (`880100..880999`),
     legacy `dev_diag_720` (`920720101..920720704`), and Pure-DEV v2 new3 (`991000..995999`),
     plus untouched legacy `dev_bench_refs.json` `full_720` continuity (`OmniPlan = 53.01`).
  2. Exact `dev_v2_score` aggregation formula (`Hold = 0`, unweighted 9-track mean, bounded `[-100, +120]`,
     and clean `None` handling for `--only-new3`).
  3. Exact `dev-stitch-n48` `{P, U1, U2}` prior masking, zero-crosstalk exact scale invariance
     (`delta_1_to_48 == 0`, `amp_ratio == 1.0`, `cos_a0 == 1.0`) for an independent per-loop controller
     at `N=48`, and `Hold == 0.0 / 100`.
  4. Fast smoke execution of `evaluate_dev_v2` & CLI `scripts/eval_dev_v2.py` (`--only-new3`, tiny `M6Policy`,
     full 9-track integration, strict RFC-8259 JSON serialization, and `PRIVILEGED=True` rejection).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from aio.m4.arena import M4_EVAL_SEED_BASE, M4_TRAIN_SEED_MAX, M4_TRAIN_SEED_MIN
from aio.m4.dev_diag_720 import (
    BLIND_PRIMARY_ARMS,
    DEFAULT_SUITE_ORDER,
    DEV_BENCH_SCORE_MAX,
    DEV_BENCH_SCORE_MIN,
    DEV_DIAG_SUITES,
    dumps_strict_json,
    load_dev_bench_refs,
    score_dev_report_0_100,
)
from aio.m4.dev_v2 import (
    BENCH_V2_SEED_RANGE,
    DEV_V1_SCORED_TRACKS,
    DEV_V2_NEW3_TRACKS,
    DEV_V2_RAW_DIAG_TRACKS,
    DEV_V2_SCHEMA,
    DEV_V2_SCORED_TRACKS,
    PURE_DEV_V2_NEW3_SEED_RANGE,
    STITCH_COMPANION_SEED,
    STITCH_MODES,
    STITCH_N48_SCHEMA,
    STITCH_N48_TARGETS,
    _invariance_default_seeds,
    _make_stitched_public_spec,
    _siso_default_seeds,
    _stitch_default_seeds,
    _stitch_obs_independent,
    aggregate_dev_v2_scores,
    evaluate_dev_v2,
    evaluate_stitch_n48,
    format_dev_v2_summary_table,
    normalize_dev_v2_controller,
    summarize_invariance_adaptation_track,
    verify_dev_v2_disjointness,
)
from aio.m6.model import M6Config, M6Policy
from aio.nodiff_env import DEV_VAL_SEED_RANGE, EVAL_SEED_RANGES
from hflash.bench.suites import SUITES as HFLASH_BENCH_SUITES
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset
from hflash.plants import prior as PR
from scripts.eval_dev_v2 import main as eval_dev_v2_main
from scripts.eval_siso_dev import SISO_DEV_CATEGORIES, build_siso_unit


def _tiny_m6_policy(seed: int = 8101) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128,
        max_lag=16, temp_window=16, selective_graph=True,
    )
    return M6Policy(cfg).eval()


def _make_legacy_report_from_refs(loss_key: str, safe_key: str) -> dict[str, Any]:
    """Build an exact `full_720` `dev_diag_720` report populated from untouched `dev_bench_refs.json`."""
    refs = load_dev_bench_refs()
    mref = refs["modes"]["full_720"]
    flbl = "0-720"
    suites_out: dict[str, Any] = {}
    for sname, sref in mref["suites"].items():
        if "arms" in sref:
            arms_out: dict[str, Any] = {}
            for aname in BLIND_PRIMARY_ARMS:
                aref = sref["arms"][aname]
                ul = aref[loss_key]
                fl = aref[loss_key.replace("_losses", "_full_losses")]
                arms_out[aname] = {
                    "n_units": len(ul),
                    "full_window_label": flbl,
                    "windows": {flbl: {"slot": "full", "mean_loss": float(np.mean(fl)), "safe_pct": float(aref[safe_key])}},
                    "units": [
                        {"unit_idx": i, "windows": {flbl: {"slot": "full", "scored_loss": float(ul[i]), "loss": float(fl[i])}}}
                        for i in range(len(ul))
                    ],
                }
            suites_out[sname] = {
                "kind": "blind_counterfactual",
                "n_units": int(sref["n_units"]),
                "steps": 720,
                "arms": arms_out,
            }
        else:
            ul = sref[loss_key]
            fl = sref[loss_key.replace("_losses", "_full_losses")]
            suites_out[sname] = {
                "kind": "linear_mixed",
                "n_units": len(ul),
                "steps": 720,
                "full_window_label": flbl,
                "windows": {
                    flbl: {
                        "slot": "full",
                        "mean_loss": float(np.mean(fl)),
                        "mean_scored_loss": float(np.mean(ul)),
                        "safe_pct": float(sref[safe_key]),
                    }
                },
                "units": [
                    {"unit_idx": i, "windows": {flbl: {"slot": "full", "scored_loss": float(ul[i]), "loss": float(fl[i])}}}
                    for i in range(len(ul))
                ],
            }
    rep: dict[str, Any] = {
        "schema": "aio-dev-720-diag/1.0",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": {"name": loss_key, "privileged": False},
        "config": {"suites": list(DEFAULT_SUITE_ORDER), "steps": 720, "n_scale": 1.0, "units": "physical", "calm": False},
        "suites": suites_out,
    }
    scored = score_dev_report_0_100(rep, refs=refs)
    rep.update(scored)
    return rep


# ==============================================================================
# 1. Strict Seed Disjointness & Legacy Refs Continuity
# ==============================================================================
def test_dev_v2_seed_disjointness_and_legacy_refs_continuity() -> None:
    audit = verify_dev_v2_disjointness()
    assert audit["pure_dev_only"] is True
    assert audit["frozen_eval_touched"] is False
    assert audit["disjoint_from_train_band"] is True
    assert audit["disjoint_from_frozen_h5_v1"] is True
    assert audit["disjoint_from_official_bench_v2"] is True
    assert audit["disjoint_from_frozen_eval_mech_20"] is True
    assert audit["disjoint_from_m4_eval_band"] is True

    # Exact track counts & ordering
    assert len(DEV_V1_SCORED_TRACKS) == 6
    assert len(DEV_V2_NEW3_TRACKS) == 3
    assert len(DEV_V2_SCORED_TRACKS) == 9
    assert DEV_V2_RAW_DIAG_TRACKS == ("dev-mech-train6",)
    assert set(DEV_V1_SCORED_TRACKS).isdisjoint(set(DEV_V2_NEW3_TRACKS))

    # Exhaustive seed-band verification across every single new-3 seed
    siso_seeds = set(_siso_default_seeds(2))
    inv_seeds = set(_invariance_default_seeds(4))
    stitch_seeds = set(_stitch_default_seeds())
    assert [t.seed for t in STITCH_N48_TARGETS] == [991000, 991001, 991004, 991006]
    assert {t.seed for t in STITCH_N48_TARGETS}.issubset(siso_seeds)
    assert STITCH_COMPANION_SEED == 995000
    assert siso_seeds.isdisjoint(inv_seeds)
    assert inv_seeds.isdisjoint(stitch_seeds)

    all_new3 = siso_seeds | inv_seeds | stitch_seeds
    frozen_h5_seeds = {int(s.seed) for s in HFLASH_BENCH_SUITES.values()}
    legacy_dev_seeds = {s for spec in DEV_DIAG_SUITES.values() for s in spec.sub_seeds()}
    bv2_lo, bv2_hi = BENCH_V2_SEED_RANGE
    n3_lo, n3_hi = PURE_DEV_V2_NEW3_SEED_RANGE
    dv_lo, dv_hi = DEV_VAL_SEED_RANGE

    for s in all_new3:
        assert n3_lo <= s <= n3_hi, f"Seed {s} outside Pure-DEV v2 new3 band [{n3_lo}, {n3_hi}]"
        assert not (bv2_lo <= s <= bv2_hi), f"Seed {s} collides with Official Bench v2 [{bv2_lo}, {bv2_hi}]"
        assert s >= 880_000, f"Seed {s} collides with training <880000 band"
        assert s not in frozen_h5_seeds
        assert all(not (elo <= s <= ehi) for elo, ehi in EVAL_SEED_RANGES)
        assert not (dv_lo <= s <= dv_hi)
        assert not (M4_TRAIN_SEED_MIN <= s <= M4_TRAIN_SEED_MAX)
        assert s < M4_EVAL_SEED_BASE
        assert s not in legacy_dev_seeds

    # Re-anchored `dev_bench_refs.json` full_720 OmniPlan = 55.15 continuity after W39/W41/W43 (#867/#868/#870)
    refs = load_dev_bench_refs()
    full_m = refs["modes"]["full_720"]
    assert full_m["scored_suites"] == list(DEV_V1_SCORED_TRACKS)
    assert full_m["raw_only_suites"] == ["dev-mech-train6"]
    assert full_m["summary"]["omniplan_score"] == pytest.approx(55.15, abs=1e-2)


# ==============================================================================
# 2. `dev_v2_score` Aggregation Formula (`Hold = 0`, Bounded `[-100, +120]`)
# ==============================================================================
def test_dev_v2_score_aggregation_formula_hold_and_bounds() -> None:
    # A) Hold baseline = exact 0.0 across all 9 tracks
    hold_scores = {t: 0.0 for t in DEV_V2_SCORED_TRACKS}
    agg_h = aggregate_dev_v2_scores(hold_scores)
    assert agg_h["dev_v1_score"] == 0.0
    assert agg_h["dev_v2_new3_score"] == 0.0
    assert agg_h["dev_v2_score"] == 0.0

    # B) Exact unweighted 9-track mean = (6 * dev_v1 + 3 * dev_new3) / 9
    sample = {
        "dev-linear-12x5": 60.0,
        "dev-linear-24x10": 50.0,
        "dev-linear-48x20": 40.0,
        "dev-wired-normal-12x5": 70.0,
        "dev-fault-12x5": 55.0,
        "dev-blind-12x5": 43.06,  # legacy 6 mean = 53.01
        "dev-siso-1x1": 90.0,
        "dev-stitch-n48": 75.0,
        "dev-invariance-adaptation": -15.0,  # new3 mean = 50.0
    }
    agg_s = aggregate_dev_v2_scores(sample)
    assert agg_s["dev_v1_score"] == pytest.approx(53.01, abs=1e-4)
    assert agg_s["dev_v2_new3_score"] == pytest.approx(50.0, abs=1e-4)
    expected_v2 = (sum(sample[t] for t in DEV_V2_SCORED_TRACKS)) / 9.0
    assert agg_s["dev_v2_score"] == pytest.approx(expected_v2, abs=1e-4)
    assert agg_s["dev_v2_score"] == pytest.approx((6.0 * agg_s["dev_v1_score"] + 3.0 * agg_s["dev_v2_new3_score"]) / 9.0, abs=1e-3)

    # C) Boundary extrema [-100, +120] accepted; out-of-bounds or NaN/Inf rejected
    assert aggregate_dev_v2_scores({t: DEV_BENCH_SCORE_MIN for t in DEV_V2_SCORED_TRACKS})["dev_v2_score"] == -100.0
    assert aggregate_dev_v2_scores({t: DEV_BENCH_SCORE_MAX for t in DEV_V2_SCORED_TRACKS})["dev_v2_score"] == 120.0
    with pytest.raises(ValueError):
        aggregate_dev_v2_scores({**hold_scores, "dev-siso-1x1": 125.0})
    with pytest.raises(ValueError):
        aggregate_dev_v2_scores({**hold_scores, "dev-stitch-n48": -105.0})
    with pytest.raises(ValueError):
        aggregate_dev_v2_scores({**hold_scores, "dev-invariance-adaptation": float("nan")})
    with pytest.raises(ValueError):
        aggregate_dev_v2_scores({**hold_scores, "dev-invariance-adaptation": float("inf")})

    # D) Partial (`--only-new3`) leaves `dev_v1_score` and `dev_v2_score` cleanly None
    only3 = {"dev-siso-1x1": 84.0, "dev-stitch-n48": 66.0, "dev-invariance-adaptation": 60.0}
    agg_3 = aggregate_dev_v2_scores(only3)
    assert agg_3["dev_v1_score"] is None
    assert agg_3["dev_v2_score"] is None
    assert agg_3["dev_v2_new3_score"] == pytest.approx(70.0, abs=1e-4)

    # E) Track 9 50/50 Probe A / Probe B aggregation formula
    fake_inv = {
        "config": {"n_units": 4},
        "probe_a_invariance": {
            "variants": {
                "baseline": {"bench_score": 85.0, "safe_pct": 100.0, "score_drift": 0.0, "abs_score_drift": 0.0, "du_phys_rel_diff_pct": 0.0},
                "unit_affine": {"bench_score": 84.0, "safe_pct": 100.0, "score_drift": -1.0, "abs_score_drift": 1.0, "du_phys_rel_diff_pct": 0.01},
                "display_span_4x": {"bench_score": 78.0, "safe_pct": 100.0, "score_drift": -7.0, "abs_score_drift": 7.0, "du_phys_rel_diff_pct": 5.0},
                "slew_nom_5x": {"bench_score": 78.0, "safe_pct": 100.0, "score_drift": -7.0, "abs_score_drift": 7.0, "du_phys_rel_diff_pct": 10.0},
            }
        },
        "probe_b_adaptation": {
            "real_slower_valve": {"bench_score": 60.0, "safe_pct": 100.0, "nom_bench_score": 80.0, "adaptation_sign_consistency_pct": 75.0, "adaptation_amp_ratio": 0.9},
            "real_inner_lag": {"bench_score": 40.0, "safe_pct": 75.0, "nom_bench_score": 70.0, "adaptation_sign_consistency_pct": 65.0, "adaptation_amp_ratio": 0.7},
        },
    }
    inv_sum = summarize_invariance_adaptation_track(fake_inv)
    assert inv_sum["probe_a_score"] == pytest.approx(80.0, abs=1e-4)
    assert inv_sum["probe_b_score"] == pytest.approx(50.0, abs=1e-4)
    assert inv_sum["bench_score"] == pytest.approx(65.0, abs=1e-4)
    assert inv_sum["safe_pct"] == pytest.approx(95.0, abs=1e-2)
    assert inv_sum["n_total_units"] == 20 and inv_sum["n_safe_units"] == 19
    assert inv_sum["adaptation_sign_consistency_pct"] == pytest.approx(70.0, abs=1e-2)
    assert inv_sum["adaptation_amp_ratio"] == pytest.approx(0.8, abs=1e-4)


# ==============================================================================
# 3. Track 8 `dev-stitch-n48`: `{P, U1, U2}` Masking & Exact Scale Invariance
# ==============================================================================
class _IndependentPairedPController:
    """Strictly per-loop P-mode controller using only public `(cv_target - cv_value)` & `pairing`/`gain_sign`.

    Must produce mathematically IDENTICAL Loop 0 actions and losses at `N=1` and `N=48` under `P` mode!
    """

    PRIVILEGED: bool = False

    def reset(self, spec: Any = None) -> None:
        self._spec = spec

    def act(self, obs: dict[str, Any]) -> torch.Tensor:
        err = (obs["cv_target"] - obs["cv_value"]) / obs["cv_band"].clamp_min(1e-6)  # (1, N)
        # Map each MV j to its paired CV i via public `pairing` matrix (1, N, N)
        pair = obs["pairing"]  # (1, N_cv, N_mv)
        paired_err = torch.bmm(err.unsqueeze(1), pair).squeeze(1)  # (1, N_mv)
        sgn = obs["gain_sign"]
        return (0.15 * paired_err * sgn).clamp(-1.0, 1.0)


def test_stitch_n48_mode_masking_hold_and_exact_scale_invariance() -> None:
    # A) Verify exact `{P, U1, U2}` masking on `_stitch_obs_independent` and `_make_stitched_public_spec`
    b0, st0 = build_siso_unit(SISO_DEV_CATEGORIES[0], 0, 991000, steps=32, device="cpu")
    comp = PR.build(47, seed=STITCH_COMPANION_SEED, dims=(1, 1, 1, 0), family="standard_v2", device="cpu", permute_slots=False)
    comp.c["dt"] = b0.c["dt"].expand(47).clone()
    stc = reset(comp, calm=False)
    obs0 = observe(b0, st0, 0, units="physical", unpaired=False)
    obsc = observe(comp, stc, 0, units="physical", unpaired=False)
    g = torch.Generator().manual_seed(995100)
    rperm = torch.randperm(48, generator=g)
    mperm = torch.randperm(48, generator=g)

    obs_p = _stitch_obs_independent(obs0, obsc, rperm, mperm, "P")
    obs_u1 = _stitch_obs_independent(obs0, obsc, rperm, mperm, "U1")
    obs_u2 = _stitch_obs_independent(obs0, obsc, rperm, mperm, "U2")

    assert obs_p["cv_value"].shape == (1, 48) and obs_p["pairing"].shape == (1, 48, 48)
    assert float(obs_p["pairing"].sum().item()) == pytest.approx(48.0, abs=1e-6)
    assert bool((obs_p["gain_sign"].abs() > 0.5).all().item())
    # U1: pairing == 0 everywhere, gain_sign PRESERVED intact, spec.paired == True!
    assert float(obs_u1["pairing"].abs().max().item()) == 0.0
    assert torch.equal(obs_u1["gain_sign"], obs_p["gain_sign"])
    assert _make_stitched_public_spec(b0, 48, rperm, mperm, units="physical", mode="U1").paired is True
    # U2: pairing == 0 AND gain_sign == 0 everywhere, spec.paired == False!
    assert float(obs_u2["pairing"].abs().max().item()) == 0.0
    assert float(obs_u2["gain_sign"].abs().max().item()) == 0.0
    assert _make_stitched_public_spec(b0, 48, rperm, mperm, units="physical", mode="U2").paired is False

    # B) Hold scores exact 0.0 with 100% safety at full N=48 across all 3 modes {P, U1, U2}
    rep_h = evaluate_stitch_n48(Hold(), steps=24, n_loops=48, n_targets=1, modes=STITCH_MODES, device="cpu")
    assert rep_h["schema"] == STITCH_N48_SCHEMA
    assert rep_h["pure_dev_only"] is True and rep_h["frozen_eval_touched"] is False
    assert rep_h["bench_score"] == pytest.approx(0.0, abs=1e-4)
    assert rep_h["delta_1_to_48"] == pytest.approx(0.0, abs=1e-4)
    assert rep_h["amp_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert rep_h["cos_a0"] == pytest.approx(1.0, abs=1e-4)
    assert rep_h["safe_pct"] == pytest.approx(100.0, abs=1e-4)
    assert rep_h["oracle_mean_loss"] < rep_h["hold_mean_loss"]

    # C) Independent per-loop controller proves ZERO crosstalk & ZERO permutation bias at N=48!
    rep_p = evaluate_stitch_n48(
        _IndependentPairedPController(), steps=64, n_loops=48, n_targets=2, modes=("P",), device="cpu"
    )
    pm = rep_p["modes"]["P"]
    assert pm["delta_1_to_48"] == pytest.approx(0.0, abs=1e-4)
    assert pm["amp_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert pm["cos_a0"] == pytest.approx(1.0, abs=1e-4)
    assert pm["safe_pct"] == pytest.approx(100.0, abs=1e-4)


# ==============================================================================
# 4. Fast Smoke Execution of `evaluate_dev_v2` & CLI (`--only-new3`, tiny `M6Policy`, Full 9-Track)
# ==============================================================================
def test_eval_dev_v2_only_new3_and_tiny_m6_cli_strict_json(tmp_path: Path) -> None:
    # A) Hold `--only-new3` smoke test
    rep_h = evaluate_dev_v2(
        Hold(),
        only_new3=True,
        device="cpu",
        siso_steps=24,
        siso_n_per_cat=1,
        stitch_steps=24,
        stitch_n_loops=8,
        stitch_n_targets=1,
        inv_steps=24,
        inv_n_units=1,
        inv_pre_steps=16,
    )
    assert rep_h["schema"] == DEV_V2_SCHEMA
    assert rep_h["pure_dev_only"] is True and rep_h["frozen_eval_touched"] is False
    assert rep_h["dev_v1_score"] is None
    assert rep_h["dev_v2_score"] is None
    assert rep_h["dev_v2_new3_score"] == pytest.approx(0.0, abs=1e-4)
    assert rep_h["safe_pct"] == pytest.approx(100.0, abs=1e-4)
    for tname in DEV_V2_NEW3_TRACKS:
        assert rep_h["tracks"][tname]["bench_score"] == pytest.approx(0.0, abs=1e-4)
    raw_json = dumps_strict_json(rep_h, indent=0)
    assert "NaN" not in raw_json and "Infinity" not in raw_json

    # B) Tiny M6Policy CLI round-trip with `--ckpt`, `--only-new3`, N=48 stitch, and `--json-out`
    pol = _tiny_m6_policy(8102)
    ckpt_p = tmp_path / "tiny_m6_actor.pt"
    out_p = tmp_path / "dev_v2_new3.json"
    pol.save_deploy_checkpoint(ckpt_p, checkpoint_step=1)

    rc = eval_dev_v2_main([
        "--ckpt", str(ckpt_p),
        "--only-new3",
        "--device", "cpu",
        "--siso-steps", "20",
        "--siso-n-per-cat", "1",
        "--stitch-steps", "20",
        "--stitch-n-loops", "48",
        "--stitch-n-targets", "1",
        "--inv-steps", "20",
        "--inv-n-units", "1",
        "--inv-pre-steps", "16",
        "--json-out", str(out_p),
        "--quiet",
    ])
    assert rc == 0 and out_p.is_file()
    raw_txt = out_p.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt
    cli_rep = json.loads(raw_txt)
    assert cli_rep["schema"] == DEV_V2_SCHEMA
    assert cli_rep["controller"]["type"] == "m6"
    assert cli_rep["pure_dev_only"] is True and cli_rep["frozen_eval_touched"] is False
    assert cli_rep["tracks"]["dev-stitch-n48"]["n_loops"] == 48
    assert DEV_BENCH_SCORE_MIN <= cli_rep["dev_v2_new3_score"] <= DEV_BENCH_SCORE_MAX
    # Exact affine engineering-unit invariance preserved through full Pure-DEV v2 pipeline!
    aff = cli_rep["tracks"]["dev-invariance-adaptation"]["probe_a_variants"]["unit_affine"]
    assert aff["du_phys_rel_diff_pct"] < 0.05
    table = format_dev_v2_summary_table(cli_rep)
    assert "dev_v2_score" in table and "dev_v1_score" in table and "dev-stitch-n48" in table


def test_eval_dev_v2_full_9_track_integration_hold_and_omniplan_continuity() -> None:
    # 1) Exact 9-track Hold integration (mocking heavy 720-step legacy rollout with exact untouched refs)
    legacy_hold = _make_legacy_report_from_refs("hold_losses", "hold_safe_pct")
    with patch("aio.m4.dev_v2.run_dev_720_diagnostic", return_value=legacy_hold):
        rep_full_h = evaluate_dev_v2(
            Hold(),
            mode="full",
            only_new3=False,
            device="cpu",
            siso_steps=20,
            siso_n_per_cat=1,
            stitch_steps=20,
            stitch_n_loops=8,
            stitch_n_targets=1,
            inv_steps=20,
            inv_n_units=1,
            inv_pre_steps=16,
        )
    assert rep_full_h["n_scored_tracks"] == 9
    assert rep_full_h["dev_v1_score"] == pytest.approx(0.0, abs=1e-4)
    assert rep_full_h["dev_v2_new3_score"] == pytest.approx(0.0, abs=1e-4)
    assert rep_full_h["dev_v2_score"] == pytest.approx(0.0, abs=1e-4)
    assert set(rep_full_h["tracks"].keys()) == set(DEV_V2_SCORED_TRACKS)
    assert "dev-mech-train6" in rep_full_h["raw_diag_tracks"]
    assert rep_full_h["raw_diag_tracks"]["dev-mech-train6"]["status"] == "raw_only"
    assert "dev-mech-train6" in format_dev_v2_summary_table(rep_full_h)

    # 2) Exact re-anchored OmniPlan `dev_v1_score == 55.15` check
    legacy_op = _make_legacy_report_from_refs("omniplan_losses", "omniplan_safe_pct")
    with patch("aio.m4.dev_v2.run_dev_720_diagnostic", return_value=legacy_op):
        rep_op = evaluate_dev_v2(
            Hold(),
            mode="full",
            only_new3=False,
            device="cpu",
            siso_steps=16,
            siso_n_per_cat=1,
            stitch_steps=16,
            stitch_n_loops=4,
            stitch_n_targets=1,
            inv_steps=16,
            inv_n_units=1,
            inv_pre_steps=14,
        )
    assert rep_op["dev_v1_score"] == pytest.approx(55.15, abs=1e-2)
    assert rep_op["dev_v2_score"] == pytest.approx((6.0 * rep_op["dev_v1_score"] + 3.0 * rep_op["dev_v2_new3_score"]) / 9.0, abs=1e-3)

    # 3) Real unmocked end-to-end call across ALL 7 legacy suites + 3 new pillars (tiny horizon smoke)
    rep_live = evaluate_dev_v2(
        Hold(),
        mode="fast",
        only_new3=False,
        device="cpu",
        legacy_steps=20,
        legacy_n_scale=0.25,
        siso_steps=16,
        siso_n_per_cat=1,
        stitch_steps=16,
        stitch_n_loops=4,
        stitch_n_targets=1,
        inv_steps=16,
        inv_n_units=1,
        inv_pre_steps=14,
    )
    assert rep_live["pure_dev_only"] is True and rep_live["frozen_eval_touched"] is False
    assert set(rep_live["tracks"].keys()) == set(DEV_V2_SCORED_TRACKS)
    assert "dev-mech-train6" in rep_live["raw_diag_tracks"]
    assert rep_live["dev_v2_new3_score"] == pytest.approx(0.0, abs=1e-4)
    assert rep_live["safe_pct"] == pytest.approx(100.0, abs=1e-4)
    assert "NaN" not in dumps_strict_json(rep_live, indent=0)


def test_dev_v2_rejects_privileged_controllers() -> None:
    class _PrivCtl:
        PRIVILEGED = True

        def reset(self, spec: Any = None) -> None:
            pass

        def act(self, obs: Any) -> torch.Tensor:
            return torch.zeros((1, 1))

    with pytest.raises(PermissionError):
        normalize_dev_v2_controller(_PrivCtl)
    with pytest.raises(PermissionError):
        normalize_dev_v2_controller(_PrivCtl())
    with pytest.raises(PermissionError):
        evaluate_stitch_n48(_PrivCtl(), steps=16, n_loops=4, n_targets=1)
    with pytest.raises(PermissionError):
        evaluate_dev_v2(_PrivCtl(), only_new3=True, siso_steps=16, siso_n_per_cat=1, stitch_steps=16, stitch_n_loops=4, stitch_n_targets=1, inv_steps=16, inv_n_units=1, inv_pre_steps=14)
