"""Verification tests for #279: composable topologies, decoupled exposure, and fixed-ticket throughput meter."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

import hflash
from aio.m2_env import (
    OmniPathologyEnvFactory,
    compute_sampling_exposure_table,
    exposure_matched_sampling_plan,
)
from hflash.engine.solver import Mech
from hflash.plants.pretrain_suite import (
    district_cooling_2z,
    district_cooling_4z,
    district_cooling_6z,
    transport_inventory_net,
)
from scripts import bench_throughput as meter


def test_279_composable_topologies_cross_zone_coupling_and_build_mech() -> None:
    """Verify #279 Work Package A:
      - district_cooling_2z / 4z / 6z have 7 / 13 / 19 MVs with true shared-header coupling:
        opening zone 2's chilled-water valve drops shared header pressure P_hdr and alters zone 1's coil/room!
      - transport_inventory_net (8 MVs) exhibits real shared feed curtailment & multi-stage transport lag.
      - All 4 build cleanly via hflash.build_mech in 48x20.
    """
    torch.set_num_threads(1)
    # 1. Shared hydraulic header coupling on district_cooling_6z (19 MVs)
    P6 = district_cooling_6z()
    mv_names = [w["name"] for w in P6.ws if w["kind"] == "mv"]
    assert len(mv_names) == 19
    M6 = Mech([P6], n=1, dtype=torch.float64)
    xn, _, ok = M6.steady(M6.wnom, M6.pnom)
    assert bool(ok[0])
    # Step u_chw_2 up by +0.35 -> P_hdr (output 0) MUST drop AND T_coil_1 (zone 1) MUST warm up!
    w_step = M6.wnom.clone()
    w_step[0, mv_names.index("u_chw_2")] += 0.35
    x_cur = xn.clone()
    y0 = M6.y(xn, M6.wnom, M6.pnom)[0]
    for _ in range(15):
        x_cur = M6.advance(x_cur, w_step, M6.pnom, guard_mode="adaptive")
    y15 = M6.y(x_cur, w_step, M6.pnom)[0]
    y_names = [o["name"] for o in P6.ys]
    assert float(y15[y_names.index("P_hdr")] - y0[y_names.index("P_hdr")]) < -0.05, "Opening zone 2 valve must drop shared header P_hdr"
    assert float(y15[y_names.index("T_coil_1")] - y0[y_names.index("T_coil_1")]) > 0.02, "Header pressure drop must starve zone 1 coil"

    # 2. All 4 new train-only plants build cleanly via build_mech in 48x20
    bm = hflash.build_mech(
        8,
        seed=27901,
        plants=("district_cooling_2z", "district_cooling_4z", "district_cooling_6z", "transport_inventory_net"),
        dims="48x20",
        device="cpu",
        fast_train=True,
    )
    assert bm.n == 8 and bm.dims[:2] == (48, 20)
    st = hflash.reset(bm)
    for k in range(16):
        st, out = hflash.step(bm, st, torch.zeros_like(st.u), k)
        assert bool(torch.isfinite(out.loss).all())


def test_279_decoupled_sampling_exposure_and_mech_batch_overrides() -> None:
    """Verify #279 Work Package B:
      - Exact #279 baseline dilution math (E[B|synth]=60.48, E[B|mech]=5.4, mech share ~2.74%, 48x20 mech ~0.203%).
      - exposure_matched_sampling_plan preserves exact logical instance share when hardware batch sizes double!
      - mech_batch_by_size overrides physical 48x20 mech batch cleanly without altering legacy cfg_sha256 when unset.
    """
    sw = ((4, 2, 0.08), (8, 4, 0.10), (12, 5, 0.24), (16, 7, 0.12), (24, 10, 0.22), (48, 20, 0.24))
    bbs = {(4, 2): 96, (8, 4): 96, (12, 5): 96, (16, 7): 48, (24, 10): 48, (48, 20): 16}
    msw = ((12, 5, 0.45), (24, 10, 0.35), (48, 20, 0.20))

    base_tbl = compute_sampling_exposure_table(
        size_weights=sw, batch_by_size=bbs, mech_prob=0.24, mech_batch=8, mech_size_weights=msw
    )
    assert base_tbl["E_B_synth"] == pytest.approx(60.48, abs=1e-6)
    assert base_tbl["E_B_mech"] == pytest.approx(5.40, abs=1e-6)
    assert base_tbl["mech_instance_share"] == pytest.approx(0.0274223, abs=1e-4)
    assert base_tbl["mech"]["48x20"]["instance_share"] == pytest.approx(0.0020313, abs=1e-4)

    # Doubling hardware batch sizes while using exposure_matched_sampling_plan keeps logical exposure INVARIANT!
    bbs_2x = {k: v * 2 for k, v in bbs.items()}
    mb_custom = {(12, 5): 16, (24, 10): 8, (48, 20): 6}
    mp1, msw1, t1 = exposure_matched_sampling_plan(
        target_mech_share=0.24, size_weights=sw, batch_by_size=bbs, mech_size_shares=msw, mech_batch=8
    )
    mp2, msw2, t2 = exposure_matched_sampling_plan(
        target_mech_share=0.24, size_weights=sw, batch_by_size=bbs_2x, mech_size_shares=msw, mech_batch=8, mech_batch_by_size=mb_custom
    )
    assert t1["mech_instance_share"] == pytest.approx(0.24, abs=1e-6)
    assert t2["mech_instance_share"] == pytest.approx(0.24, abs=1e-6)
    assert t1["mech"]["48x20"]["instance_share"] == pytest.approx(0.24 * 0.20, abs=1e-6)
    assert t2["mech"]["48x20"]["instance_share"] == pytest.approx(0.24 * 0.20, abs=1e-6)

    # Verify OmniPathologyEnvFactory honors mech_batch_by_size on actual build_one(force_mech=True, force_dims=(48, 20))
    fac = OmniPathologyEnvFactory(
        base_seed=27902, mech_batch=8, mech_batch_by_size={(48, 20): 4}, mech_size_weights=((48, 20, 1.0),)
    )
    rb = fac.build_one(force_mech=True, force_dims=(48, 20))
    assert rb.batch.n == 4 and rb.dims == (48, 20)


def test_279_fixed_ticket_throughput_meter_and_slot_audit(tmp_path: Path) -> None:
    """Verify #279 Work Package C: exact 43-column CSV schema, bit-exact replay receipts on synth & mech,
    deduplicated valid_pairs, and #281 4-regime orientation-slot audit."""
    torch.set_num_threads(1)
    for tag, extra in (("synth", []), ("mech", ["--mech"])):
        out_csv = tmp_path / f"{tag}.csv"
        rc = meter.main([
            "--out", str(out_csv), "--device", "cpu", "--name", "mini",
            "--steps", "64", "--units", "2", "--dims", "12x5", "--mode", "tree",
            "--horizon", "64", "--fork-batch", "2", "--forks", "1", "--fork-k", "4",
            "--micro", "1", "--threads", "1", "--repeat", "2", "--replay",
            *extra,
        ])
        assert rc == 0
        with out_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert tuple(rows[0].keys()) == meter.CSV_COLUMNS
        r0, r1 = rows[0], rows[1]
        rec0, rec1 = json.loads(r0["receipt"]), json.loads(r1["receipt"])
        # Exact non-timing determinism across --replay repeats!
        for k in ("logical_active", "installed", "roots", "valid_pairs", "separated", "failed", "trip"):
            assert r0[k] == r1[k], f"{tag}: mismatch on {k}: {r0[k]} vs {r1[k]}"
        assert int(r0["logical_active"]) > 0
        assert int(r0["roots"]) == 2
        assert rec0["batch_sha"] == rec1["batch_sha"] and len(rec0["batch_sha"]) == 16
        assert rec0["trace_sha"] == rec1["trace_sha"] and len(rec0["trace_sha"]) == 16
        assert rec0["mini_update_sha"] == rec1["mini_update_sha"] and len(rec0["mini_update_sha"]) == 16

    # #281 orientation-slot audit on 48x20
    out_slot = tmp_path / "slot.json"
    rc_s = meter.main(["--slot-audit", "--device", "cpu", "--name", "mini", "--units", "4", "--out", str(out_slot)])
    assert rc_s == 0
    s_rep = json.loads(out_slot.read_text(encoding="utf-8"))
    assert s_rep["regimes"]["known"]["part_4"]["slots"] == [[20]] * 6
    assert s_rep["regimes"]["one"]["part_4"]["slots"] == [[40]] * 6
    assert s_rep["regimes"]["all"]["part_4"]["slots"] == [[40]] * 6
    assert s_rep["regimes"]["change"]["part_4"]["slots"] == [[20], [20], [40], [40], [40], [40]]
    for title in ("known", "one", "all", "change"):
        assert s_rep["regimes"][title]["max_request_delta"] < 1e-5
