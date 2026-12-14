"""Regression tests for #288 (CapSpec pack roundtrip & SHA-256) and #289 (dev_eval_id binding)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from aio import dev_val as dv_mod
from aio.dev_val import (
    DEV_VAL_SPECS,
    DevValCache,
    _build_dev_track_batch,
    _compute_ref_digest,
    bind_dev_val_cache,
    dev_eval_id,
    evaluate_dev_validation,
    load_dev_tracks_into_cache,
    rescore_dev_candidates,
)
from aio.m2_train import _resume_dev_selection_state
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.control.baselines import Hold
from hflash.control.oracle import compute_batch_sha256
from hflash.core.types import CapSpec
from hflash.plants.mech_builder import freeze_mech, thaw_mech


def _run_hold_260(batch):
    s = hflash.reset(batch)
    score = torch.zeros(batch.n, dtype=torch.float64)
    when = torch.full((batch.n,), -1, dtype=torch.long)
    step_losses = []
    for k in range(260):
        s, out = hflash.step(batch, s, torch.zeros_like(s.u), k)
        stop = s.tripped | s.fail
        when = torch.where(stop & (when < 0), torch.full_like(when, k), when)
        step_loss = torch.where(stop, torch.full_like(out.loss, 500.0), out.loss).double()
        score += step_loss
        step_losses.append(step_loss.clone())
    return int(stop.sum().item()), when.tolist(), float(score.mean().item() / 260.0), torch.stack(step_losses)


def test_288_exact_reproducer_freeze_thaw_and_sha256(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    b = hflash.build(
        n=8,
        dims=(12, 5, 2, 2),
        family="constraint_conflict_cascade",
        seed=4242,
        device="cpu",
        faults=0.0,
    )
    assert b.cap is not None
    assert int(b.cap.active.sum().item()) == 8

    fp = tmp_path / "case_288.npz"
    info = freeze_pack(b, fp)
    (thawed,), meta = thaw_pack(fp, expected_sha256=info["sha256"])

    assert thawed.cap is not None
    assert int(thawed.cap.active.sum().item()) == 8
    for field in ("active", "k0", "dur", "cap_lo", "cap_hi", "expose_obs", "narrow_lim"):
        assert torch.equal(getattr(thawed.cap, field), getattr(b.cap, field)), f"CapSpec.{field} mismatch"

    h_orig = compute_batch_sha256([b])
    h_thawed = compute_batch_sha256([thawed])
    h_omit = compute_batch_sha256([b.with_cap(None)])

    # Legacy non-cap hash stays bit-identical to pre-#288 contract
    assert h_omit == "e19c00124e9ef9b55afd15b9713d68757b620e84939c8ceeacab97f4c11a4f6a"
    assert h_orig == h_thawed
    assert h_orig != h_omit

    stops_o, when_o, loss_o, sl_o = _run_hold_260(b)
    stops_t, when_t, loss_t, sl_t = _run_hold_260(thawed)
    stops_n, when_n, loss_n, _ = _run_hold_260(b.with_cap(None))

    assert stops_o == 7
    assert when_o == [65, 22, 135, 123, 172, 183, 147, -1]
    assert abs(loss_o - 268.139748) < 1e-4

    assert stops_t == stops_o
    assert when_t == when_o
    assert abs(loss_t - loss_o) < 1e-9
    assert torch.equal(sl_t, sl_o)

    assert stops_n == 4
    assert abs(loss_n - 166.820052) < 1e-4


def test_288_cap_sha256_sensitivity_and_variants(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    b = hflash.build(
        n=4,
        dims=(12, 5, 2, 2),
        family="constraint_conflict_cascade",
        seed=4343,
        device="cpu",
        faults=0.0,
    )
    assert b.cap is not None
    base_h = compute_batch_sha256([b])

    # Mutating any single CapSpec field (including visibility flags) must change SHA-256
    cap = b.cap
    mutations = [
        CapSpec(cap.active.clone(), cap.k0 + 1, cap.dur.clone(), cap.cap_lo.clone(), cap.cap_hi.clone(), cap.expose_obs.clone(), cap.narrow_lim.clone()),
        CapSpec(cap.active.clone(), cap.k0.clone(), cap.dur + 1, cap.cap_lo.clone(), cap.cap_hi.clone(), cap.expose_obs.clone(), cap.narrow_lim.clone()),
        CapSpec(cap.active.clone(), cap.k0.clone(), cap.dur.clone(), cap.cap_lo + 0.01, cap.cap_hi.clone(), cap.expose_obs.clone(), cap.narrow_lim.clone()),
        CapSpec(cap.active.clone(), cap.k0.clone(), cap.dur.clone(), cap.cap_lo.clone(), cap.cap_hi - 0.01, cap.expose_obs.clone(), cap.narrow_lim.clone()),
        CapSpec(cap.active.clone(), cap.k0.clone(), cap.dur.clone(), cap.cap_lo.clone(), cap.cap_hi.clone(), ~cap.expose_obs, cap.narrow_lim.clone()),
        CapSpec(cap.active.clone(), cap.k0.clone(), cap.dur.clone(), cap.cap_lo.clone(), cap.cap_hi.clone(), cap.expose_obs.clone(), ~cap.narrow_lim),
    ]
    for i, mcap in enumerate(mutations):
        assert compute_batch_sha256([b.with_cap(mcap)]) != base_h, f"Mutation {i} did not change SHA-256"

    # Single-unit, multi-window, announced vs unannounced roundtrip check
    b1 = hflash.build(n=1, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4444, device="cpu", faults=0.0)
    b2 = b.with_cap(
        CapSpec(
            cap.active.clone(),
            cap.k0.clone(),
            cap.dur.clone(),
            cap.cap_lo.clone(),
            cap.cap_hi.clone(),
            torch.tensor([False, True, False, True], dtype=torch.bool),
            torch.tensor([False, False, True, True], dtype=torch.bool),
        )
    )
    fp_multi = tmp_path / "multi_288.npz"
    info_m = freeze_pack([b1, b2], fp_multi)
    thawed_list, _ = thaw_pack(fp_multi, expected_sha256=info_m["sha256"])
    assert len(thawed_list) == 2
    assert compute_batch_sha256(thawed_list) == compute_batch_sha256([b1, b2])

    for orig_w, thaw_w in zip((b1, b2), thawed_list):
        s_o, s_t = hflash.reset(orig_w), hflash.reset(thaw_w)
        for k in range(90):
            obs_o = hflash.observe(orig_w, s_o, k)
            obs_t = hflash.observe(thaw_w, s_t, k)
            assert set(obs_o.keys()) == set(obs_t.keys())
            for ok in obs_o:
                vo, vt = obs_o[ok], obs_t[ok]
                if isinstance(vo, torch.Tensor):
                    assert torch.equal(vo, vt), f"Public obs mismatch on {ok} at k={k}"
            s_o, out_o = hflash.step(orig_w, s_o, torch.zeros_like(s_o.u), k)
            s_t, out_t = hflash.step(thaw_w, s_t, torch.zeros_like(s_t.u), k)
            assert torch.equal(out_o.loss, out_t.loss)
            assert torch.equal(s_o.ua, s_t.ua)
            assert torch.equal(s_o.mv_sat, s_t.mv_sat)
            assert torch.equal(s_o.tripped, s_t.tripped)


def test_288_corrupt_cap_pack_and_mech_roundtrip(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    b = hflash.build(n=2, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4545, device="cpu", faults=0.0)
    fp = tmp_path / "good.npz"
    freeze_pack(b, fp)

    # 1. Missing CapSpec field must raise ValueError
    fp_missing = tmp_path / "missing_cap.npz"
    with zipfile.ZipFile(fp, "r") as zin, zipfile.ZipFile(fp_missing, "w") as zout:
        for item in zin.infolist():
            if item.filename == "w0/cap/narrow_lim.npy":
                continue
            zout.writestr(item, zin.read(item.filename))
    with pytest.raises(ValueError, match="Corrupt/incomplete CapSpec"):
        thaw_pack(fp_missing)

    # 2. Shape mismatch in CapSpec field must raise ValueError
    fp_badshape = tmp_path / "badshape_cap.npz"
    with np.load(fp, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["w0/cap/k0"] = arrs["w0/cap/k0"][:, :2]
    np.savez(fp_badshape, **arrs)
    with pytest.raises(ValueError, match="shape mismatch"):
        thaw_pack(fp_badshape)

    # 3. Mech freeze_mech / thaw_mech roundtrip with CapSpec attached
    bm = hflash.build_mech(4, seed=4646, plants=("mixing_tank_cascade",), dims="12x5", device="cpu", fast_train=True)
    m_cap = CapSpec(
        active=torch.tensor([[True, False, False, False, False]] * bm.n, dtype=torch.bool),
        k0=torch.full((bm.n, bm.dims[1]), 40, dtype=torch.long),
        dur=torch.full((bm.n, bm.dims[1]), 60, dtype=torch.long),
        cap_lo=torch.full((bm.n, bm.dims[1]), -0.25, dtype=torch.float32),
        cap_hi=torch.full((bm.n, bm.dims[1]), 0.25, dtype=torch.float32),
        expose_obs=torch.tensor([True, False, True, False], dtype=torch.bool),
        narrow_lim=torch.tensor([False, True, False, True], dtype=torch.bool),
    )
    bm_cap = bm.with_cap(m_cap)
    fp_mech = tmp_path / "mech_cap.npz"
    freeze_mech([bm_cap], fp_mech)
    bm_thawed = thaw_mech(fp_mech, device="cpu")
    assert len(bm_thawed) == 1
    assert bm_thawed[0].cap is not None
    assert compute_batch_sha256(bm_thawed) == compute_batch_sha256([bm_cap])
    assert compute_batch_sha256(bm_thawed) != compute_batch_sha256([bm])


def test_289_dev_eval_id_binds_distribution_batches_and_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    specs = DEV_VAL_SPECS[:1]
    base_cfg_id = dev_eval_id(steps=80, specs=specs, unit_scale=0.25, sim_device="cpu", eval_device="cpu", amp=False)

    # 1. Distribution change with identical specs/seed MUST change dev_eval_id
    mutated_mix = dict(dv_mod.UNIVERSAL_M2_MIXTURE)
    mutated_mix["standard_v2"] = round(float(mutated_mix["standard_v2"]) - 0.02, 6)
    mutated_mix["safety_trip_unstable"] = round(float(mutated_mix["safety_trip_unstable"]) + 0.02, 6)
    monkeypatch.setattr(dv_mod, "UNIVERSAL_M2_MIXTURE", mutated_mix)
    changed_mix_id = dev_eval_id(steps=80, specs=specs, unit_scale=0.25, sim_device="cpu", eval_device="cpu", amp=False)
    monkeypatch.undo()
    assert changed_mix_id != base_cfg_id

    # 2. rescore_dev_candidates binds materialized batch_digests & ref_digests (differs from config-only ID)
    cache = DevValCache(steps=80)
    rec = rescore_dev_candidates(
        [("hold", Hold)],
        torch.device("cpu"),
        steps=80,
        cache=cache,
        specs=specs,
        unit_scale=0.25,
        sim_device="cpu",
        amp=False,
        verbose=False,
    )
    assert rec["dev_config_id"] == base_cfg_id
    assert rec["best_dev_id"] != rec["dev_config_id"]
    assert rec["best_dev_id"] == cache.bound_dev_id
    assert rec["candidates"][0]["audit"]["best_dev_id"] == rec["best_dev_id"]
    assert set(rec["batch_digests"].keys()) == {specs[0]["name"]}
    assert set(rec["ref_digests"].keys()) == {specs[0]["name"]}

    # 3. evaluate_dev_validation with amp=True vs amp=False matches bind_dev_val_cache
    bound_amp, _, _ = bind_dev_val_cache(cache, torch.device("cpu"), steps=80, specs=specs, unit_scale=0.25, sim_device="cpu", amp=True)
    assert bound_amp != rec["best_dev_id"]
    evaluate_dev_validation(Hold, torch.device("cpu"), steps=80, cache=cache, specs=specs, unit_scale=0.25, sim_device="cpu", amp=True, verbose=False)
    assert cache.last_audit["best_dev_id"] == bound_amp

    # 4. Same batch serialized via freeze_pack/thaw_pack and loaded into fresh cache yields IDENTICAL bound_dev_id
    orig_batch = cache.tracks[specs[0]["name"]].batch_cpu
    fp = tmp_path / "dev_track.npz"
    info = freeze_pack(orig_batch, fp)
    (thawed_batch,), _ = thaw_pack(fp, expected_sha256=info["sha256"])
    cache_reloaded = DevValCache(steps=80)
    reloaded_id, b_digs, r_digs = load_dev_tracks_into_cache(
        cache_reloaded,
        {specs[0]["name"]: thawed_batch},
        torch.device("cpu"),
        steps=80,
        specs=specs,
        unit_scale=0.25,
        sim_device="cpu",
        amp=False,
    )
    assert reloaded_id == rec["best_dev_id"]
    assert b_digs == rec["batch_digests"]
    assert r_digs == rec["ref_digests"]

    # 5. Changing CapSpec OR changing Hold/Oracle reference losses MUST change bound_dev_id
    nmv = orig_batch.dims[1]
    alt_cap = CapSpec(
        active=torch.ones((orig_batch.n, nmv), dtype=torch.bool),
        k0=torch.full((orig_batch.n, nmv), 20, dtype=torch.long),
        dur=torch.full((orig_batch.n, nmv), 30, dtype=torch.long),
        cap_lo=torch.full((orig_batch.n, nmv), -0.3, dtype=torch.float32),
        cap_hi=torch.full((orig_batch.n, nmv), 0.3, dtype=torch.float32),
        expose_obs=torch.ones((orig_batch.n,), dtype=torch.bool),
        narrow_lim=torch.zeros((orig_batch.n,), dtype=torch.bool),
    )
    cache_cap = DevValCache(steps=80)
    cap_id, _, _ = load_dev_tracks_into_cache(
        cache_cap,
        {specs[0]["name"]: orig_batch.with_cap(alt_cap)},
        torch.device("cpu"),
        steps=80,
        specs=specs,
        unit_scale=0.25,
        sim_device="cpu",
        amp=False,
    )
    assert cap_id != rec["best_dev_id"]

    tr = cache_reloaded.tracks[specs[0]["name"]]
    alt_ref_dig = _compute_ref_digest(tr.hold_losses + 1.0, tr.oracle_losses, tr.tau_floor)
    assert alt_ref_dig != tr.ref_sha256
    alt_ref_id = dev_eval_id(
        steps=80,
        specs=specs,
        unit_scale=0.25,
        sim_device="cpu",
        eval_device="cpu",
        amp=False,
        batch_digests=b_digs,
        ref_digests={specs[0]["name"]: alt_ref_dig},
    )
    assert alt_ref_id != rec["best_dev_id"]

    # 6. _resume_dev_selection_state rejects unbound config_id history and archives it
    legacy_meta = {
        "iter": 42,
        "best_dev": 55.0,
        "best_dev_id": base_cfg_id,  # old unbound config ID!
        "dev_protocol": dv_mod.DEV_VAL_PROTOCOL,
    }
    best_dev, archived, _ = _resume_dev_selection_state(
        legacy_meta,
        best_dev_id=rec["best_dev_id"],
        reset_best=False,
        start_iter=42,
        out_dir=tmp_path,
        select_by="dev",
        dev_val_every=10,
        dev_val_steps=80,
        policy_template=torch.nn.Linear(1, 1),
        device=torch.device("cpu"),
        amp=False,
        eval_ema=False,
        sim_device="cpu",
        dev_val_cache=cache_reloaded,
        run_name="test-289",
        rescore_legacy_candidates=False,
        specs=specs,
        unit_scale=0.25,
        verbose=False,
    )
    assert best_dev == -1e9
    assert len(archived) == 1
    assert archived[0]["best_dev_id"] == base_cfg_id
