"""Comprehensive tests for Issue #558 vNext Hflash infrastructure (Items 1, 4, 5).

Covers:
  - Item 1: Per-unit physical port names & units (`unit_row_names`, `unit_mv_names`,
    `unit_row_units`, `unit_mv_units`, `unit_plant_names`) across `build_mech`,
    `ProcessBatch.select_units`, `concat_batches`, `ProcessBatch.public_spec`,
    `export_replay`, `freeze_pack`/`thaw_pack`, and legacy fallback compatibility.
  - Item 4: Opt-in `preserve_track_limits` coexistence of tracking targets and declared
    operating limits (`declared_cv_lo`/`declared_cv_hi`, `obs['cv_lo']`/`obs['cv_hi']`,
    simultaneous `out.viol > 0` and `out.track > 0`, 4-zone `header` `P_hdr` `hi=6.4 -> 7.0`,
    plus zero frozen benchmark hash drift under default `preserve_track_limits=False`).
  - Item 5: Self-describing compositional `freeze_pack`/`thaw_pack` across all 34/34 train
    mechanistic plants and all 60/60 compositional configs (`5 × 3 × 4`) with zero
    `plant_registry`, bit-exact `g.chan` and SHA-256, plus strict rejection of unknown
    external plants and tampered/forged generator descriptors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.replay import export_replay
from hflash.bench.suites import build_suite_batches
from hflash.control.baselines import Hold
from hflash.control.oracle import compute_batch_sha256
from hflash.core.step import observe, reset, step
from hflash.engine.solver import Plant
from hflash.plants.compositional_mech import (
    COMPOSITIONAL_GENERATOR_ID,
    COMPOSITIONAL_MECH_FAMILIES,
    COMPOSITIONAL_TRAIN_TOPOLOGIES,
    COMPOSITIONAL_TRAIN_Z,
    _build_header_buffer_net,
    build_compositional_batch,
    build_compositional_plant,
)
from hflash.plants.mech_builder import build_mech, next_mech_window
from hflash.plants.prior import concat_batches
from hflash.plants.registry import list_plants


# ---------------------------------------------------------------- Item 1: Per-unit physical port names
def test_558_item1_excstr_per_unit_port_names_select_concat_and_replay(tmp_path: Path) -> None:
    """Exact #558 excstr reproducer: episode 1 Tsp (~350 K) & q (~98) stay labeled accurately everywhere."""
    b = build_mech(8, seed=0, plants=["excstr"], permute_slots=False)

    assert len(b.meta["unit_row_names"]) == 8
    assert len(b.meta["unit_mv_names"]) == 8
    assert len(b.meta["unit_row_units"]) == 8
    assert len(b.meta["unit_mv_units"]) == 8
    assert b.meta["unit_plant_names"] == ("excstr",) * 8

    # Confirm shuffling actually produced at least two distinct MV placements across the 8 episodes.
    distinct_mv_orders = {b.public_spec(units="physical", episode=i).mv_names[:2] for i in range(8)}
    assert len(distinct_mv_orders) == 2, f"Expected both (Tsp, q) and (q, Tsp) orders, got {distinct_mv_orders}"

    st = reset(b, calm=True)
    obs_phys = observe(b, st, 0, units="physical")
    pm = b.meta["phys_map"]

    def _assert_unit_physical_alignment(batch_obj, obs_obj, ep: int) -> None:
        spec = batch_obj.public_spec(units="physical", episode=ep)
        mv_map = {name: idx for idx, name in enumerate(spec.mv_names)}
        row_map = {name: idx for idx, name in enumerate(spec.row_names)}

        tsp_i = mv_map["Tsp"]
        q_i = mv_map["q"]
        tsp_val = float(obs_obj["mv_pos"][ep, tsp_i].item())
        q_val = float(obs_obj["mv_pos"][ep, q_i].item())
        assert 330.0 <= tsp_val <= 375.0, f"ep={ep} Tsp value out of Kelvin range: {tsp_val}"
        assert 60.0 <= q_val <= 140.0, f"ep={ep} q value out of flow range: {q_val}"
        assert 330.0 <= float(obs_obj["mv_lo"][ep, tsp_i].item()) <= 335.0
        assert 370.0 <= float(obs_obj["mv_hi"][ep, tsp_i].item()) <= 375.0
        assert 60.0 <= float(obs_obj["mv_lo"][ep, q_i].item()) <= 68.0
        assert 132.0 <= float(obs_obj["mv_hi"][ep, q_i].item()) <= 140.0

        ca_i = row_map["CA"]
        prod_i = row_map["prod"]
        tc_i = row_map["Tc"]
        t_i = row_map["T"]
        assert 0.0 <= float(obs_obj["cv_value"][ep, ca_i].item()) <= 1.0
        assert 20.0 <= float(obs_obj["cv_value"][ep, prod_i].item()) <= 80.0
        assert 250.0 <= float(obs_obj["cv_value"][ep, tc_i].item()) <= 350.0
        assert 320.0 <= float(obs_obj["cv_value"][ep, t_i].item()) <= 380.0

    for ep in range(8):
        _assert_unit_physical_alignment(b, obs_phys, ep)

    # Specifically verify episode 1 before and after select_units([1])
    spec1_before = b.public_spec(units="physical", episode=1)
    assert float(pm["mv_offset"][1, spec1_before.mv_names.index("Tsp")].item()) == pytest.approx(330.0)
    assert float(pm["mv_offset"][1, spec1_before.mv_names.index("q")].item()) == pytest.approx(60.0)

    b1 = b.select_units([1])
    obs1 = observe(b1, reset(b1, calm=True), 0, units="physical")
    _assert_unit_physical_alignment(b1, obs1, 0)
    assert b1.public_spec(units="physical", episode=None).mv_names == spec1_before.mv_names
    assert b1.public_spec(units="physical", episode=0).row_names == spec1_before.row_names
    assert b1.mv_names == spec1_before.mv_names
    assert b1.row_names == spec1_before.row_names

    # Verify export_replay(index=1) matches episode 1's exact physical columns & slews/bands
    rep1 = export_replay(b, {"hold": Hold()}, index=1, steps=8, units="physical")
    rep_mvs = {m["name"]: m for m in rep1["struct"]["mvs"]}
    rep_rows = {r["name"]: r for r in rep1["struct"]["rows"]}
    assert rep_mvs["Tsp"]["index"] == spec1_before.mv_names.index("Tsp")
    assert rep_mvs["q"]["index"] == spec1_before.mv_names.index("q")
    # Tsp normalized slew is 0.25/45 = 0.00556*pace; q normalized slew is 1.0/80 = 0.0125*pace -> q > Tsp strictly
    assert rep_mvs["q"]["slew"] > rep_mvs["Tsp"]["slew"] * 1.8
    assert rep_rows["CA"]["index"] == spec1_before.row_names.index("CA")
    assert rep_rows["prod"]["index"] == spec1_before.row_names.index("prod")
    assert rep_rows["CA"]["band"] == pytest.approx(0.01, abs=1e-4)
    assert rep_rows["prod"]["band"] == pytest.approx(0.5 / 60.0, abs=1e-4)

    # Verify concat_batches preserves per-unit port names, units, phys_map & mech_groups (with and without reorder)
    b_cat = concat_batches([b.select_units([1]), b.select_units([0])])
    obs_cat = observe(b_cat, reset(b_cat, calm=True), 0, units="physical")
    _assert_unit_physical_alignment(b_cat, obs_cat, 0)
    _assert_unit_physical_alignment(b_cat, obs_cat, 1)
    assert b_cat.public_spec(units="physical", episode=0).mv_names == spec1_before.mv_names
    assert b_cat.public_spec(units="physical", episode=1).mv_names == b.public_spec(units="physical", episode=0).mv_names

    b_reord = concat_batches([b.select_units([1]), b.select_units([0])], order=torch.tensor([1, 0]))
    obs_reord = observe(b_reord, reset(b_reord, calm=True), 0, units="physical")
    _assert_unit_physical_alignment(b_reord, obs_reord, 0)
    _assert_unit_physical_alignment(b_reord, obs_reord, 1)
    assert b_reord.public_spec(units="physical", episode=1).mv_names == spec1_before.mv_names

    # Verify per-unit port names survive freeze_pack / thaw_pack in BOTH backends
    for use_mb in (True, False):
        fp = tmp_path / f"excstr_mb_{int(use_mb)}.npz"
        freeze_pack(b, fp, use_mech_builder=use_mb)
        (b_th,), _ = thaw_pack(fp)
        for ep in range(8):
            assert b_th.public_spec(units="physical", episode=ep).mv_names == b.public_spec(units="physical", episode=ep).mv_names
            assert b_th.public_spec(units="physical", episode=ep).row_names == b.public_spec(units="physical", episode=ep).row_names

    # Verify permute_slots=True keeps public_spec aligned with permuted obs AND export_replay aligned with canonical columns
    bp = build_mech(4, seed=7, plants=["excstr"], permute_slots=True)
    obs_p = observe(bp, reset(bp, calm=True), 0, units="physical")
    for ep in range(4):
        _assert_unit_physical_alignment(bp, obs_p, ep)
    rep_p = export_replay(bp, {"hold": Hold()}, index=1, steps=6, units="physical")
    rep_p_mvs = {m["name"]: m for m in rep_p["struct"]["mvs"]}
    assert rep_p_mvs["q"]["slew"] > rep_p_mvs["Tsp"]["slew"] * 1.8

    # Verify custom per-unit engineering units propagate through select_units, concat_batches, and public_spec (incl. perm)
    bp.meta["unit_row_units"] = tuple(tuple(f"cu_{ep}_{r}" for r in range(bp.ncv)) for ep in range(bp.n))
    bp.meta["unit_mv_units"] = tuple(tuple(f"mu_{ep}_{j}" for j in range(bp.nmv)) for ep in range(bp.n))
    sp_u1 = bp.public_spec(units="physical", episode=1)
    assert sp_u1.row_perm is not None and sp_u1.mv_perm is not None
    assert sp_u1.cv_units == tuple(f"cu_1_{r}" for r in sp_u1.row_perm)
    assert sp_u1.mv_units == tuple(f"mu_1_{j}" for j in sp_u1.mv_perm)
    bp_sel = bp.select_units([2, 1])
    assert bp_sel.public_spec(units="physical", episode=1).cv_units == sp_u1.cv_units
    assert bp_sel.public_spec(units="physical", episode=1).mv_units == sp_u1.mv_units

    # Verify legacy backward compatibility when per-unit lists are absent from meta
    b_legacy = b.select_units([0, 1])
    for k_rm in ("unit_row_names", "unit_mv_names", "unit_row_units", "unit_mv_units"):
        b_legacy.meta.pop(k_rm, None)
    spec_leg = b_legacy.public_spec(units="physical", episode=1)
    assert spec_leg.row_names == b_legacy.row_names
    assert spec_leg.mv_names == b_legacy.mv_names


# ---------------------------------------------------------------- Item 4: Tracked-CV operating limits coexistence
def test_558_item4_tracked_cv_declared_limits_coexistence_and_header_counterfactual(tmp_path: Path) -> None:
    """Verify preserve_track_limits opt-in on 4-zone header P_hdr (hi=6.4 vs 7.0) and zero default drift."""
    # 1. Default preserve_track_limits=False preserves exact legacy task['lo']/task['hi'] AND records declared_cv_lo/hi
    b_def = build_compositional_batch(4, "header", n_zones=4, topology="line", seed=42, permute_slots=False)
    assert b_def.meta.get("preserve_track_limits") is False
    assert "declared_cv_lo" in b_def.meta and "declared_cv_hi" in b_def.meta

    spec_def = b_def.public_spec(units="physical", episode=0)
    r_phdr_def = spec_def.row_names.index("P_hdr")
    assert float(b_def.meta["declared_cv_lo"][0, r_phdr_def].item()) == pytest.approx(1.4, abs=1e-4)
    assert float(b_def.meta["declared_cv_hi"][0, r_phdr_def].item()) == pytest.approx(6.4, abs=1e-4)

    t0_def = b_def.task(torch.zeros(b_def.n, dtype=torch.long), 0)
    assert float(t0_def["hi"][0, r_phdr_def].item()) > 5e5
    assert float(t0_def["lo"][0, r_phdr_def].item()) < -5e5
    obs0_def = observe(b_def, reset(b_def, calm=True), 0, units="physical")
    # Default mode exposes full display range [0.8, 7.5] on tracked CVs
    assert float(obs0_def["cv_lo"][0, r_phdr_def].item()) == pytest.approx(0.8, abs=1e-4)
    assert float(obs0_def["cv_hi"][0, r_phdr_def].item()) == pytest.approx(7.5, abs=1e-4)

    # 2. Opt-in preserve_track_limits=True on 4-zone header: P_hdr hi=6.4 vs hi=7.0 counterfactual
    p_64 = build_compositional_plant("header", 4, "line")
    p_70 = _build_header_buffer_net(4, "line")
    for o in p_70.ys:
        if o["name"] == "P_hdr":
            o["hi"] = 7.0
            break

    b_64 = build_compositional_batch(
        4, "header", n_zones=4, topology="line", seed=42, permute_slots=False, preserve_track_limits=True
    )
    b_70 = build_mech(
        4,
        seed=42,
        plants=[p_70],
        dims="compact",
        permute_slots=False,
        include_contrib=False,
        dv_delay_max=8,
        fast_train=True,
        preserve_track_limits=True,
    )
    assert b_64.meta.get("preserve_track_limits") is True
    assert b_70.meta.get("preserve_track_limits") is True

    # Identical channel placement & trajectories since episode sampling is unchanged
    for ep in range(4):
        sp64 = b_64.public_spec(units="physical", episode=ep)
        sp70 = b_70.public_spec(units="physical", episode=ep)
        assert sp64.row_names == sp70.row_names
        assert sp64.mv_names == sp70.mv_names

    st_64 = reset(b_64, calm=True)
    st_70 = reset(b_70, calm=True)
    obs_64_phys = observe(b_64, st_64, 0, units="physical")
    obs_70_phys = observe(b_70, st_70, 0, units="physical")
    obs_64_norm = observe(b_64, st_64, 0, units="normalized")
    obs_70_norm = observe(b_70, st_70, 0, units="normalized")

    for ep in range(4):
        r_p = b_64.public_spec(units="physical", episode=ep).row_names.index("P_hdr")
        assert float(obs_64_phys["cv_lo"][ep, r_p].item()) == pytest.approx(1.4, abs=1e-4)
        assert float(obs_64_phys["cv_hi"][ep, r_p].item()) == pytest.approx(6.4, abs=1e-4)
        assert float(obs_70_phys["cv_lo"][ep, r_p].item()) == pytest.approx(1.4, abs=1e-4)
        assert float(obs_70_phys["cv_hi"][ep, r_p].item()) == pytest.approx(7.0, abs=1e-4)
        # Normalized shift equals (7.0 - 6.4) / band = 0.6 / 0.35
        diff_norm = float((obs_70_norm["cv_hi"][ep, r_p] - obs_64_norm["cv_hi"][ep, r_p]).item())
        assert diff_norm == pytest.approx(0.6 / 0.35, abs=1e-3)

    # Drive P_hdr into the (6.4, 7.0) window by initializing P_hdr state (mx[:, 0]) at 6.75 bar
    # and pushing u_hdr open so P_hdr stays between 6.4 and 7.0 without tripping (trip_hi=8.0).
    st_def = reset(b_def, calm=True)
    st_def.mx[:, 0] = 6.75
    st_64.mx[:, 0] = 6.75
    st_70.mx[:, 0] = 6.75

    # Open u_hdr, throttle u_in slightly so header pressure stays around ~6.6-6.8 bar across multiple steps
    act = torch.zeros(4, b_64.nmv)
    for ep in range(4):
        mnames = b_64.public_spec(units="physical", episode=ep).mv_names
        act[ep, mnames.index("u_hdr")] = 1.0
        for z_k in range(1, 5):
            act[ep, mnames.index(f"u_in_{z_k}")] = -0.6

    viol_cnt_def = 0
    viol_cnt_64 = 0
    viol_cnt_70 = 0
    saw_simultaneous_track_and_viol = False
    for k in range(12):
        st_def, out_def = step(b_def, st_def, act, k, calm=True)
        st_64, out_64 = step(b_64, st_64, act, k, calm=True)
        st_70, out_70 = step(b_70, st_70, act, k, calm=True)
        for ep in range(4):
            r_p = b_64.public_spec(units="physical", episode=ep).row_names.index("P_hdr")
            p_val = float(st_64.mx[ep, 0].item())
            v_def = float(out_def.viol[ep, r_p].item())
            v_64 = float(out_64.viol[ep, r_p].item())
            v_70 = float(out_70.viol[ep, r_p].item())
            assert v_def == 0.0, f"Default preserve_track_limits=False must have zero track viol, got {v_def}"
            if v_64 > 0.0:
                viol_cnt_64 += 1
            if v_70 > 0.0:
                viol_cnt_70 += 1
            if 6.45 < p_val < 6.95 and not bool(out_64.trip[ep].item()):
                assert v_64 > 0.0, f"Expected viol > 0 at P_hdr={p_val:.3f} > 6.4"
                assert v_70 == 0.0, f"Expected viol == 0 at P_hdr={p_val:.3f} < 7.0"
                assert float(out_64.zone[ep].item()) > 0.0
                assert float(out_64.track[ep].item()) > 0.0
                assert bool(out_64.outside[ep, r_p].item()) is True
                saw_simultaneous_track_and_viol = True

    assert viol_cnt_def == 0
    assert viol_cnt_64 > viol_cnt_70, f"Expected hi=6.4 viols ({viol_cnt_64}) > hi=7.0 viols ({viol_cnt_70})"
    assert saw_simultaneous_track_and_viol, "Did not observe simultaneous P_hdr in (6.45, 6.95) with viol>0 and track>0"

    # 3. Verify next_mech_window and freeze_pack/thaw_pack preserve preserve_track_limits=True
    b_next = next_mech_window(b_64)
    assert b_next.meta.get("preserve_track_limits") is True
    obs_next = observe(b_next, reset(b_next, calm=True), 0, units="physical")
    r_p0 = b_next.public_spec(units="physical", episode=0).row_names.index("P_hdr")
    assert float(obs_next["cv_hi"][0, r_p0].item()) == pytest.approx(6.4, abs=1e-4)

    fp = tmp_path / "header_ptl.npz"
    freeze_pack(b_64, fp)
    (b_64_th,), _ = thaw_pack(fp)
    assert b_64_th.meta.get("preserve_track_limits") is True
    assert compute_batch_sha256([b_64_th]) == compute_batch_sha256([b_64])
    obs_th = observe(b_64_th, reset(b_64_th, calm=True), 0, units="physical")
    assert float(obs_th["cv_hi"][0, r_p0].item()) == pytest.approx(6.4, abs=1e-4)

    # 4. Verify clipping when declared hi > range_hi
    p_clip = _build_header_buffer_net(2, "line")
    for o in p_clip.ys:
        if o["name"] == "P_hdr":
            o["hi"] = 12.0  # > range_hi=7.5
            o["lo"] = -5.0  # < range_lo=0.8
            break
    b_clip = build_mech(2, seed=11, plants=[p_clip], dims="compact", permute_slots=False, fast_train=True, preserve_track_limits=True)
    obs_clip = observe(b_clip, reset(b_clip, calm=True), 0, units="physical")
    rc = b_clip.public_spec(units="physical", episode=0).row_names.index("P_hdr")
    assert float(obs_clip["cv_lo"][0, rc].item()) == pytest.approx(0.8, abs=1e-4)
    assert float(obs_clip["cv_hi"][0, rc].item()) == pytest.approx(7.5, abs=1e-4)


# ---------------------------------------------------------------- Item 5: Self-describing compositional packs
def test_558_item5_all_34_train_mech_and_all_60_compositional_freeze_thaw_default(tmp_path: Path) -> None:
    """ALL 34/34 train mech plants AND ALL 60/60 compositional configs thaw cleanly with ZERO plant_registry."""
    # 1. All 34/34 train mech plants freeze & thaw by default with bit-exact g.chan & SHA-256
    train_plants = [info.name for info in list_plants(split="train", include_contrib=False)]
    assert len(train_plants) == 34
    for idx, pname in enumerate(train_plants):
        b = build_mech(1, seed=100 + idx, plants=[pname], dims="compact", nseg=2, fast_train=True, include_contrib=False)
        fp = tmp_path / f"train34_{pname}.npz"
        entry = freeze_pack(b, fp)
        assert "plant_generators" not in entry
        (b_th,), hdr = thaw_pack(fp, expected_sha256=entry["sha256"])
        assert "plant_generators" not in hdr
        assert compute_batch_sha256([b_th]) == compute_batch_sha256([b])
        assert len(b_th.mech_groups) == len(b.mech_groups) == 1
        assert torch.equal(b_th.mech_groups[0].chan, b.mech_groups[0].chan)

    # 2. All 60/60 compositional configs (5 families × z=(2,3,4) × (line,ring,star,islands))
    comp_count = 0
    for fi, fam in enumerate(COMPOSITIONAL_MECH_FAMILIES):
        for zi, z in enumerate(COMPOSITIONAL_TRAIN_Z):
            for ti, topo in enumerate(COMPOSITIONAL_TRAIN_TOPOLOGIES):
                b = build_compositional_batch(1, fam, n_zones=z, topology=topo, seed=500 + comp_count, nseg=2, fast_train=True)
                fp = tmp_path / f"comp_{fam}_{topo}_{z}z.npz"
                entry = freeze_pack(b, fp)
                pname = f"comp_{fam}_{topo}_{z}z"
                assert "plant_generators" in entry and pname in entry["plant_generators"]
                desc = entry["plant_generators"][pname]
                assert desc["generator"] == COMPOSITIONAL_GENERATOR_ID
                assert desc["generator_version"] == "1.0"
                assert desc["family"] == fam
                assert desc["n_zones"] == z
                assert desc["topology"] == topo
                assert "wiring" in desc and "edges" in desc["wiring"] and "canonical_signature" in desc["wiring"]
                assert isinstance(desc["clock_version"], str) and len(desc["clock_version"]) > 0
                assert desc["conservation_spec"]["family"] == fam
                assert isinstance(desc["plant_fingerprint"], str) and len(desc["plant_fingerprint"]) == 64

                # Thaw with ZERO plant_registry!
                (b_th,), hdr = thaw_pack(fp, expected_sha256=entry["sha256"])
                assert "plant_generators" in hdr and pname in hdr["plant_generators"]
                assert hdr["plant_generators"][pname]["plant_fingerprint"] == desc["plant_fingerprint"]
                assert compute_batch_sha256([b_th]) == compute_batch_sha256([b])
                assert len(b_th.mech_groups) == len(b.mech_groups) == 1
                assert torch.equal(b_th.mech_groups[0].chan, b.mech_groups[0].chan)
                comp_count += 1
    assert comp_count == 60

    # 3. Also verify pack_v1 backend (use_mech_builder=False), OOD z=5 tree, and direct build_mech([plant])
    p_tree5 = build_compositional_plant("quality_inv", 5, "tree")
    b_tree5 = build_mech(1, seed=777, plants=[p_tree5], dims="compact", nseg=2, fast_train=True, include_contrib=False)
    assert "compositional_mech" not in b_tree5.meta  # descriptor comes strictly from plant.meta!
    for use_mb in (True, False):
        fp_t = tmp_path / f"tree5_mb_{int(use_mb)}.npz"
        ent_t = freeze_pack(b_tree5, fp_t, use_mech_builder=use_mb)
        assert "comp_quality_inv_tree_5z" in ent_t["plant_generators"]
        (b_t_th,), hdr_t = thaw_pack(fp_t, expected_sha256=ent_t["sha256"])
        assert "comp_quality_inv_tree_5z" in hdr_t["plant_generators"]
        assert compute_batch_sha256([b_t_th]) == compute_batch_sha256([b_tree5])
        assert torch.equal(b_t_th.mech_groups[0].chan, b_tree5.mech_groups[0].chan)


def _make_unknown_external_plant(name: str = "ext_custom_tank_558") -> Plant:
    P = Plant(name, dt=10.0, time_unit=60.0, substeps=2)
    u = P.mv("u_valve", 0.0, 1.0, 0.1, 0.5)
    x = P.state("level", 0.5, lo=0.0, hi=1.0, scale=0.2)
    P.der(x, 0.8 * u - 0.8 * x)
    P.out("level", x, range=(0.0, 1.0), band=0.05, track=True, target=(0.2, 0.8))
    return P


def test_558_item5_strict_rejection_of_unknown_and_tampered_packs(tmp_path: Path) -> None:
    """Unknown external plants, tampered SHA-256 fingerprints, and forged descriptors MUST fail loudly."""
    # 1. Unknown external plant without compositional descriptor -> raises KeyError by default, succeeds with plant_registry
    p_ext = _make_unknown_external_plant("ext_custom_tank_558")
    b_ext = build_mech(1, seed=11, plants=[p_ext], dims="compact", nseg=2, fast_train=True, include_contrib=False)
    for use_mb in (True, False):
        fp_ext = tmp_path / f"ext_mb_{int(use_mb)}.npz"
        ent = freeze_pack(b_ext, fp_ext, use_mech_builder=use_mb)
        assert "plant_generators" not in ent
        with pytest.raises(KeyError, match="Unknown mechanistic plant"):
            thaw_pack(fp_ext)
        (b_ok,), _ = thaw_pack(fp_ext, plant_registry={"ext_custom_tank_558": _make_unknown_external_plant})
        assert compute_batch_sha256([b_ok]) == compute_batch_sha256([b_ext])

    # 2. Tampered plant_fingerprint in pack manifest -> raises ValueError loudly in BOTH backends
    b_comp = build_compositional_batch(1, "thermal", n_zones=2, topology="line", seed=21, nseg=2, fast_train=True)
    pname = "comp_thermal_line_2z"
    for use_mb, hdr_key in ((True, "__header__"), (False, "__head__")):
        fp_good = tmp_path / f"comp_good_{int(use_mb)}.npz"
        freeze_pack(b_comp, fp_good, use_mech_builder=use_mb)

        # (a) Tamper SHA-256 plant_fingerprint
        fp_bad_fp = tmp_path / f"comp_bad_fp_{int(use_mb)}.npz"
        with np.load(fp_good, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        hdr = json.loads(arrs[hdr_key].tobytes().decode("utf-8"))
        orig_fp = hdr["plant_generators"][pname]["plant_fingerprint"]
        hdr["plant_generators"][pname]["plant_fingerprint"] = ("0" if orig_fp[0] != "0" else "1") + orig_fp[1:]
        arrs[hdr_key] = np.frombuffer(json.dumps(hdr, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(fp_bad_fp, **arrs)
        with pytest.raises(ValueError, match="plant_fingerprint SHA-256 mismatch"):
            thaw_pack(fp_bad_fp)

        # (b) Unsupported family/n_zones in generator descriptor
        fp_bad_fam = tmp_path / f"comp_bad_fam_{int(use_mb)}.npz"
        hdr2 = json.loads(arrs[hdr_key].tobytes().decode("utf-8"))
        hdr2["plant_generators"][pname]["plant_fingerprint"] = orig_fp
        hdr2["plant_generators"][pname]["family"] = "unsupported_family"
        arrs[hdr_key] = np.frombuffer(json.dumps(hdr2, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(fp_bad_fam, **arrs)
        with pytest.raises(ValueError, match="Unsupported compositional family"):
            thaw_pack(fp_bad_fam)

    # 3. Forged plant claiming to be comp_thermal_line_2z with altered equations -> MUST fail loudly (never substitute!)
    p_forged = _make_unknown_external_plant("comp_thermal_line_2z")
    p_forged.meta = {
        "compositional_mech": {
            "family": "thermal",
            "n_zones": 2,
            "topology": "line",
            "plant_name": "comp_thermal_line_2z",
        }
    }
    b_forged = build_mech(1, seed=31, plants=[p_forged], dims="compact", nseg=2, fast_train=True, include_contrib=False)
    fp_forged = tmp_path / "forged.npz"
    freeze_pack(b_forged, fp_forged)
    with pytest.raises(ValueError, match="plant_fingerprint SHA-256 mismatch"):
        thaw_pack(fp_forged)


# ---------------------------------------------------------------- Frozen benchmark zero-drift verification
def test_558_zero_frozen_benchmark_hash_drift() -> None:
    """Default linear & mechanistic suites and excstr MUST have bit-exact deterministic canonical SHA-256."""
    expected = {
        "synth-12x5": "62e4b9ea279c52313d3ccb493cfd343bd8cb3ea43f5e89c7e7b1542037716d14",
        "shift-12x5": "42d77fd9e4bd0d5af860300b0e1450ed92baa827d4a75462872aa326b62ef594",
        "fault-12x5": "5ea2045c29f78841c0ee51b256fa2278f9b521ca31ec3d4e210178492698a039",
        "unpaired-12x5": "62e4b9ea279c52313d3ccb493cfd343bd8cb3ea43f5e89c7e7b1542037716d14",
        "mech-heldout": "b7b9c4a1d543aa7538b0818655d8c0e0e7fd7376486b12d46ab254aaa25a1702",
        "mech-industrial": "ea77f3a58cce69a9bc269cbb1c3fcd783fad934f770fa2b7f6be5ab9402a2c63",
    }
    for name, exp_sha in expected.items():
        bs = build_suite_batches(name, n_units=4, n_windows=1)
        got = compute_batch_sha256(bs)
        assert got == exp_sha, f"Frozen benchmark hash drift on {name}: expected {exp_sha}, got {got}"

    b_ex = build_mech(8, seed=0, plants=["excstr"], permute_slots=False)
    assert compute_batch_sha256([b_ex]) == "73024db61d1a97e6e17286293464d6ec15e4cb17a496f40943c90be745426651"


def test_issue_554_hflash_arena_reuses_hflash_viol_when_preserve_track_limits_true() -> None:
    """#554 Item 3: HflashCompositionalArena & HflashPretrainArena reuse Hflash `out.viol` when
    `preserve_track_limits=True` (100% match with Hflash `q.viol > 0` + positive cost delta), while
    keeping `preserve_track_limits=False` bit-for-bit identical."""
    from aio.m4.core import M4Config
    from aio.m4.hflash_arena import HflashCompositionalArena, HflashPretrainArena

    cfg = M4Config(size="tiny", window=32, patch=8, refresh=8, fast=5, deadband=0.10, archive=0)
    e_base = HflashCompositionalArena(
        cfg, b=4, comp_family="header", n_zones=4, topology="line", seed=42, device="cpu",
        steps=64, history="cold_start", permute_slots=False, quiet=True, preserve_track_limits=False,
    )
    e_opt = HflashCompositionalArena(
        cfg, b=4, comp_family="header", n_zones=4, topology="line", seed=42, device="cpu",
        steps=64, history="cold_start", permute_slots=False, quiet=True, preserve_track_limits=True,
    )
    assert e_base.preserve_track_limits is False and e_base._batch.meta.get("preserve_track_limits") is False
    assert e_opt.preserve_track_limits is True and e_opt._batch.meta.get("preserve_track_limits") is True

    # Push P_hdr above declared operating bound hi=6.4 (below trip_hi=8.0)
    e_base._state.mx[:, 0] = 6.75
    e_opt._state.mx[:, 0] = 6.75
    act = torch.zeros(4, e_opt.m)
    mnames = e_opt._batch.public_spec(units="physical", episode=0).mv_names
    act[:, mnames.index("u_hdr")] = 1.0
    for z_k in range(1, 5):
        act[:, mnames.index(f"u_in_{z_k}")] = -0.6

    hflash_hits = 0
    matched_hits = 0
    base_any_viol = 0
    base_cost_tot = 0.0
    opt_cost_tot = 0.0
    opt_max_viol_peak = 0.0
    for _ in range(16):
        st_pre = e_opt._state.clone()
        k_pre = e_opt._sim_k
        _, q_out = step(e_opt._batch, st_pre, act, k_pre, guard_mode=e_opt.guard_mode, calm=True, unpermute=True)
        alive_pre = ~e_opt.dead
        hit = (q_out.viol > 0.0).any(dim=1) & alive_pre
        c_base, _ = e_base.step(act)
        c_opt, _ = e_opt.step(act)
        hflash_hits += int(hit.sum().item())
        matched_hits += int((hit & e_opt.last_any_viol).sum().item())
        base_any_viol += int(e_base.last_any_viol.sum().item())
        base_cost_tot += float(c_base.sum().item())
        opt_cost_tot += float(c_opt.sum().item())
        opt_max_viol_peak = max(opt_max_viol_peak, float(e_opt.last_max_viol.max().item()))
        # Base (preserve_track_limits=False) must have exact zero violation when P_hdr is only above declared 6.4
        assert float(e_base.last_max_viol.max().item()) == 0.0

    assert hflash_hits > 0
    assert matched_hits == hflash_hits, f"Expected 100% Hflash q.viol match, got {matched_hits}/{hflash_hits}"
    assert base_any_viol == 0
    assert opt_max_viol_peak > 0.0
    assert opt_cost_tot - base_cost_tot > 0.0

    # Also verify HflashPretrainArena accepts & forwards preserve_track_limits cleanly
    e_pre = HflashPretrainArena(
        cfg, b=2, plant_name="qtank", seed=17, device="cpu", steps=16,
        history="cold_start", permute_slots=False, quiet=True, preserve_track_limits=True,
    )
    assert e_pre.preserve_track_limits is True
    assert e_pre._batch.meta.get("preserve_track_limits") is True
    c_p, m_p = e_pre.step(torch.zeros(2, e_pre.m))
    assert torch.isfinite(c_p).all() and torch.isfinite(m_p).all()

