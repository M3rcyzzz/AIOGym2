"""Regression & architecture tests for Issues #523 (multi-window unit continuation) & #522 (declarative compose & catalog)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from hflash.bench import suites as S
from hflash.bench.loss import window_loss
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PublicRunner
from hflash.compose import (
    ScenarioSpec,
    SuiteRecipe,
    SupplyCapEvent,
    TaskSpec,
    attach_supply_cap,
    catalog_snapshot,
    compile_batch,
)
from hflash.core.step import observe, reset, step
from hflash.plants import mech_builder as MB
from hflash.plants import prior as PR


class _ZeroHold:
    def reset(self, spec) -> None:
        pass

    def act(self, obs) -> torch.Tensor:
        return torch.zeros_like(obs["mv_pos"])


# ==============================================================================
# Issue #523: select_units -> next_window identity, subsets, duplicates, freeze
# ==============================================================================
def test_523_reverse_order_before_vs_after_next_window_exact_zero_diff():
    """Exact #523 reproducer: 4 standard_v2 units, 2x720 Hold windows, reversed order."""
    order = [3, 2, 1, 0]
    a = PR.build(4, seed=41, family="standard_v2", dims=(12, 5, 2, 2), device="cpu", permute_slots=True)
    a2 = PR.next_window(a)

    b = PR.build(4, seed=41, family="standard_v2", dims=(12, 5, 2, 2), device="cpu", permute_slots=True).select_units(order)
    b2 = PR.next_window(b)

    c = a.select_units(order)
    c2 = a2.select_units(order)

    assert b.continuable and b2.continuable
    assert torch.equal(b2.P, c2.P)
    assert torch.equal(b2.T, c2.T)
    assert torch.equal(b2.row_perm, c2.row_perm)
    assert torch.equal(b2.mv_perm, c2.mv_perm)
    assert torch.equal(b2.k_first, c2.k_first)
    assert torch.equal(b2.seed, c2.seed)

    raw = PublicRunner().run([a, a2], _ZeroHold(), steps=720)
    pre = PublicRunner().run([b, b2], _ZeroHold(), steps=720)
    post = PublicRunner().run([c, c2], _ZeroHold(), steps=720)

    pre_diff = (pre.window_losses[:, order] - raw.window_losses).abs().amax(1).tolist()
    post_diff = (post.window_losses[:, order] - raw.window_losses).abs().amax(1).tolist()
    assert pre_diff == [0.0, 0.0], f"Expected exact 0.0 diff before next_window, got {pre_diff}"
    assert post_diff == [0.0, 0.0], f"Expected exact 0.0 diff after next_window, got {post_diff}"


def test_523_single_unit_linear_mixture_mech_and_cross_group():
    """Single-unit slices from linear, mixture, single-plant mech, and heterogeneous mech all continue cleanly."""
    # 1. Mixture select_units([2]) -> next_window must stay n=1 (not 4!)
    mix = PR.build(
        4,
        seed=41,
        dims=(12, 5, 2, 2),
        device="cpu",
        mixture={"standard_v2": 0.5, "long_delay_rhp": 0.5},
        permute_slots=True,
    )
    mix2 = PR.next_window(mix)
    one_mix = mix.select_units([2])
    one_mix2 = PR.next_window(one_mix)
    assert one_mix.n == 1 and one_mix2.n == 1
    ref_mix2 = mix2.select_units([2])
    assert torch.equal(one_mix2.P, ref_mix2.P)
    assert torch.equal(one_mix2.T, ref_mix2.T)
    assert torch.equal(one_mix2.family_id, ref_mix2.family_id)

    # 2. Single-family standard_v2 select_units([2]) -> next_window
    std = PR.build(4, seed=41, family="standard_v2", dims=(12, 5, 2, 2), device="cpu", permute_slots=True)
    std2 = PR.next_window(std)
    one_std2 = PR.next_window(std.select_units([2]))
    assert one_std2.n == 1
    assert torch.equal(one_std2.P, std2.select_units([2]).P)
    assert torch.equal(one_std2.T, std2.select_units([2]).T)

    # 3. Mechanistic qtank 4 compact -> select_units([2]) -> next_mech_window & PR.next_window
    q = MB.build_mech(4, seed=41, plants=("qtank",), dims="compact", device="cpu", include_contrib=False)
    q2 = MB.next_mech_window(q)
    q_one = q.select_units([2])
    q_one2_a = MB.next_mech_window(q_one)
    q_one2_b = PR.next_window(q_one)
    q_ref2 = q2.select_units([2])
    assert q_one2_a.n == 1 and q_one2_b.n == 1
    assert torch.equal(q_one2_a.P, q_ref2.P) and torch.equal(q_one2_b.P, q_ref2.P)
    assert torch.equal(q_one2_a.T, q_ref2.T) and torch.equal(q_one2_b.T, q_ref2.T)

    # 4. Heterogeneous cross-group mechanistic subset [3, 0]
    het = MB.build_mech(4, seed=17, plants=("qtank", "ph"), dims=(4, 2, 0, 0), device="cpu", include_contrib=False)
    het2 = MB.next_mech_window(het)
    het_sub = het.select_units([3, 0])
    het_sub2 = MB.next_mech_window(het_sub)
    het_ref2 = het2.select_units([3, 0])
    assert het_sub2.n == 2
    assert torch.equal(het_sub2.P, het_ref2.P)
    assert torch.equal(het_sub2.T, het_ref2.T)
    r_pre = PublicRunner().run([het_sub, het_sub2], _ZeroHold(), steps=64)
    r_post = PublicRunner().run([het.select_units([3, 0]), het_ref2], _ZeroHold(), steps=64)
    assert float((r_pre.window_losses - r_post.window_losses).abs().max()) == 0.0


def test_523_duplicates_chained_select_three_windows_and_concat():
    """Duplicate indices, chained select_units across 3 windows, and concat of sliced batches all stay bit-exact."""
    a0 = PR.build(4, seed=73, family="standard_v2", dims=(4, 2, 1, 1), device="cpu", permute_slots=True)
    a1 = PR.next_window(a0)
    a2 = PR.next_window(a1)

    # Duplicate indices [2, 2, 0] over 3 windows
    dup0 = a0.select_units([2, 2, 0])
    dup1 = PR.next_window(dup0)
    dup2 = PR.next_window(dup1)
    assert dup0.n == dup1.n == dup2.n == 3
    assert torch.equal(dup1.P, a1.select_units([2, 2, 0]).P)
    assert torch.equal(dup2.P, a2.select_units([2, 2, 0]).P)
    assert torch.equal(dup2.T, a2.select_units([2, 2, 0]).T)

    # Chained select_units before AND after window boundary
    ch0 = a0.select_units([3, 1, 2, 0]).select_units([2, 0])  # original [2, 3]
    ch1 = PR.next_window(ch0).select_units([1])  # original [3]
    ch2 = PR.next_window(ch1)
    assert ch2.n == 1
    assert torch.equal(ch2.P, a2.select_units([3]).P)
    assert torch.equal(ch2.T, a2.select_units([3]).T)

    # Concat of sliced batches continues seamlessly
    b0 = PR.build(3, seed=99, family="long_delay_rhp", dims=(4, 2, 1, 1), device="cpu", permute_slots=True)
    b1 = PR.next_window(b0)
    cat0 = PR.concat_batches([a0.select_units([0, 2]), b0.select_units([1])])
    assert cat0.continuable
    cat1 = PR.next_window(cat0)
    ref1 = PR.concat_batches([a1.select_units([0, 2]), b1.select_units([1])])
    assert cat1.n == 3
    assert torch.equal(cat1.P, ref1.P)
    assert torch.equal(cat1.T, ref1.T)


def test_523_frozen_and_thawed_batches_reject_continuation_and_validate_family_map(tmp_path: Path):
    """Frozen/thawed batches declare continuable=False, reject next_window, and validate family_map_version."""
    a = PR.build(4, seed=41, family="standard_v2", dims=(4, 2, 1, 1), device="cpu")
    assert a.continuable is True

    # freeze_at -> replay only
    fa = a.freeze_at(10)
    assert fa.continuable is False
    assert fa.meta.get("frozen_replay_only") is True
    with pytest.raises(ValueError, match="continuable=False"):
        PR.next_window(fa)

    # freeze_pack / thaw_pack (linear) -> replay only + family_map_version header
    p_lin = tmp_path / "lin.npz"
    freeze_pack([a], p_lin, suite_name="diag-lin")
    thawed_lin, head = thaw_pack(p_lin)
    assert head["family_map_version"] == PR.FAMILY_MAP_VERSION
    assert head["family_id_map"] == PR.LEGACY_FAMILY_ID_MAP
    assert thawed_lin[0].continuable is False
    assert thawed_lin[0].meta.get("frozen_replay_only") is True
    with pytest.raises(ValueError, match="continuable=False"):
        PR.next_window(thawed_lin[0])

    # Tampered pack with unknown family_id must be rejected on thaw_pack
    p_bad_fid = tmp_path / "bad_fid.npz"
    with np.load(p_lin, allow_pickle=False) as z:
        arrs = {k: z[k].copy() for k in z.files}
    arrs["w0/family_id"] = np.full_like(arrs["w0/family_id"], 999)
    np.savez_compressed(p_bad_fid, **arrs)
    with pytest.raises(ValueError, match="unknown family_id"):
        thaw_pack(p_bad_fid)

    # Tampered pack with unsupported family_map_version must be rejected
    p_bad_ver = tmp_path / "bad_ver.npz"
    with np.load(p_lin, allow_pickle=False) as z:
        arrs2 = {k: z[k].copy() for k in z.files}
    h2 = json.loads(bytes(arrs2["__head__"]).decode("utf-8"))
    h2["family_map_version"] = "v999"
    arrs2["__head__"] = np.frombuffer(json.dumps(h2).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(p_bad_ver, **arrs2)
    with pytest.raises(ValueError, match="Unsupported pack family_map_version"):
        thaw_pack(p_bad_ver)

    # Mechanistic freeze_mech / thaw_mech -> replay only
    q = MB.build_mech(2, seed=41, plants=("qtank",), dims=(4, 2, 0, 0), device="cpu", include_contrib=False)
    assert q.continuable is True
    p_mech = tmp_path / "mech.npz"
    MB.freeze_mech([q], p_mech)
    thawed_m = MB.thaw_mech(p_mech)
    assert thawed_m[0].continuable is False
    assert thawed_m[0].meta.get("frozen_replay_only") is True
    with pytest.raises(ValueError, match="continuable=False"):
        MB.next_mech_window(thawed_m[0])
    with pytest.raises(ValueError, match="continuable=False"):
        PR.next_window(thawed_m[0])


# ==============================================================================
# Issue #522: 4D SuiteSpec parity, opt-in leaderboard, reusable supply cap, catalog
# ==============================================================================
def test_522_suite_spec_4d_dims_parity_and_default_diagnostic():
    """Exact #522 reproducer: build_suite_batches preserves full 4D dims & new SuiteSpecs default diagnostic."""
    lb_before = S.leaderboard_suites()
    assert len(lb_before) == 9
    assert "unpaired-12x5" not in lb_before

    for dims in ((12, 5, 2, 2), (12, 5, 1, 1), (12, 5, 3, 3), (1, 1, 0, 0)):
        spec = S.SuiteSpec(
            name="local-diagnostic",
            track="synth",
            description="toy",
            dims=dims,
            n_units=4,
            n_windows=1,
            seed=41,
            prior_family="standard_v2",
        )
        # Default counts_in_overall MUST be False so adding a suite never pollutes leaderboard_suites()
        assert spec.counts_in_overall is False
        S.SUITES[spec.name] = spec
        try:
            assert S.leaderboard_suites() == lb_before
            direct = PR.build(4, seed=spec.seed, dims=dims, family=spec.prior_family, device="cpu", permute_slots=spec.permuted)
            via_suite = S.build_suite_batches(spec.name)[0]
            assert direct.dims[:4] == dims
            assert via_suite.dims[:4] == direct.dims[:4]
            assert torch.equal(via_suite.P, direct.P)
            assert torch.equal(via_suite.T, direct.T)
        finally:
            S.SUITES.pop(spec.name, None)


def test_522_reusable_supply_cap_abc_control_linear_and_mech(tmp_path: Path):
    """Exact #522 A/B/C experiment: one attach_supply_cap works on 1x1 linear & qtank with 0.0 physics diff B->C."""

    @torch.no_grad()
    def _run(q, length: int):
        st = reset(q)
        frames = 0
        log = []
        for k in range(length):
            o = observe(q, st, k)
            if "mv_ach_known" in o:
                frames += int(((o["mv_ach_known"] > 0).any(1) & ~(st.fail | st.tripped)).sum())
            a = torch.where(torch.arange(q.nmv) % 2 == 0, 0.030, -0.015) * [0, 1, -1, 0][(k // 11) % 4]
            st, out = step(q, st, a.expand(q.n, -1).contiguous(), k, guard_mode="adaptive")
            log.append((st.u.clone(), st.xv.clone(), o["cv_value"].clone(), out.loss.clone(), out.fail.clone(), out.trip.clone()))
        u, x, y, l, f, t = map(torch.stack, zip(*log))
        return frames, (u, x, y, window_loss(l, f, t, q.k_first))

    cases = [
        (
            PR.build(4, seed=41, dims=(1, 1, 0, 0), family="standard_v2", device="cpu", permute_slots=True),
            128,
            512,
        ),
        (
            MB.build_mech(2, seed=41, plants=("qtank",), dims=(4, 2, 0, 0), device="cpu", include_contrib=False),
            96,
            192,
        ),
    ]
    for base_b, T_steps, expected_readable_c in cases:
        b_hidden = attach_supply_cap(base_b, visible=False)
        b_visible = attach_supply_cap(base_b, visible=True)

        # Must refuse silent overwrite of an existing CapSpec
        with pytest.raises(ValueError, match="overwrite"):
            attach_supply_cap(b_hidden, visible=True)

        frames_a, res_a = _run(base_b, T_steps)
        frames_b, res_b = _run(b_hidden, T_steps)
        frames_c, res_c = _run(b_visible, T_steps)

        assert (frames_a, frames_b, frames_c) == (0, 0, expected_readable_c)

        # A -> B: identical commands u (0.0), real physical effect on achieved position xv and loss J
        ab_diffs = [float((x - y).abs().max()) for x, y in zip(res_a, res_b)]
        assert ab_diffs[0] == 0.0
        assert ab_diffs[1] > 0.05
        assert ab_diffs[3] > 1.0

        # B -> C: toggling readback visibility MUST have EXACT 0.0 physics diff under identical commands!
        bc_diffs = [float((x - y).abs().max()) for x, y in zip(res_b, res_c)]
        assert bc_diffs == [0.0, 0.0, 0.0, 0.0], f"Visibility toggle altered physics: {bc_diffs}"

        # Freeze / thaw roundtrip preserves supply cap with exact 0.0 diff
        p_cap = tmp_path / f"cap_{T_steps}.npz"
        freeze_pack([b_visible], p_cap)
        thawed, _ = thaw_pack(p_cap)
        frames_th, res_th = _run(thawed[0], T_steps)
        assert frames_th == expected_readable_c
        th_diffs = [float((x - y).abs().max()) for x, y in zip(res_c, res_th)]
        assert th_diffs == [0.0, 0.0, 0.0, 0.0]


def test_522_compile_batch_manifest_and_catalog_snapshot():
    """compile_batch validates upfront, records logical vs storage dims, and catalog_snapshot matches live registries."""
    lb_before = S.leaderboard_suites()

    # 1. Fail loud when task requests expose_supply_cap on obs_version='v1' (lacks mv_feedback)
    bad_recipe = SuiteRecipe(
        name="bad-v1-cap",
        kind="prior",
        dims=(1, 1, 0, 0),
        n_units=2,
        seed=41,
        family="standard_v2",
        scenario=ScenarioSpec(supply_cap=SupplyCapEvent()),
        task=TaskSpec(obs_version="v1", expose_supply_cap=True),
    )
    with pytest.raises(ValueError, match="mv_feedback"):
        compile_batch(bad_recipe)

    # 2. Valid 1x1 supply-cap SP-handoff diagnostic recipe: zero side effects on leaderboard_suites()
    ok_recipe = SuiteRecipe(
        name="diag-1x1-supply-cap",
        kind="prior",
        dims=(1, 1, 0, 0),
        n_units=4,
        seed=41,
        family="standard_v2",
        scenario=ScenarioSpec(supply_cap=SupplyCapEvent(start_offset=3, dur=10, cap_hi_ratio=0.7)),
        task=TaskSpec(obs_version="v3", expose_supply_cap=True, n_windows=2),
    )
    batches, manifest = compile_batch(ok_recipe)
    assert len(batches) == 2
    assert S.leaderboard_suites() == lb_before
    assert manifest["counts_in_overall"] is False
    assert manifest["family_map_version"] == PR.FAMILY_MAP_VERSION
    assert manifest["resolved"]["logical_dims"] == [1, 1, 0, 0]
    assert manifest["resolved"]["storage_dims"] == [1, 1, 0, 0]
    assert manifest["resolved"]["dims_padded"] is False
    assert manifest["realized"]["continuable"] == [True, True]
    assert manifest["realized"]["attached_events"][0]["type"] == "supply_cap"

    # 3. Unequal (nd, nq) records both logical_dims and padded storage_dims
    pad_recipe = SuiteRecipe(
        name="diag-pad-nd-nq",
        kind="prior",
        dims=(12, 5, 1, 2),
        n_units=2,
        seed=41,
        family="standard_v2",
    )
    pad_batches, pad_manifest = compile_batch(pad_recipe)
    assert pad_batches[0].dims[:4] == (12, 5, 2, 2)
    assert pad_manifest["resolved"]["logical_dims"] == [12, 5, 1, 2]
    assert pad_manifest["resolved"]["storage_dims"] == [12, 5, 2, 2]
    assert pad_manifest["resolved"]["dims_padded"] is True

    # 4. Single-source-of-truth catalog_snapshot()
    cat = catalog_snapshot()
    assert cat["mech_plants"]["total"] == 54
    assert cat["mech_plants"]["train_count"] == 34
    assert cat["mech_plants"]["eval_count"] == 20
    assert cat["linear_families"]["count"] == 14
    assert cat["linear_families"]["family_map_version"] == "v1"
    assert cat["mixtures"]["universal_v3"]["active_count"] == 13
    assert "constraint_conflict_cascade" in cat["mixtures"]["universal_v3"]["unused_families"]
    assert cat["bench_suites"]["registered_count"] == 10
    assert cat["bench_suites"]["leaderboard_count"] == 9
    assert cat["bench_suites"]["default_counts_in_overall"] is False
    assert set(cat["obs_profiles"].keys()) == {"v1", "v2", "v3"}
    assert hflash.attach_supply_cap is attach_supply_cap
    assert hflash.catalog_snapshot is catalog_snapshot
    assert hflash.compile_batch is compile_batch


# ==============================================================================
# Issue #526: external custom plant_registry parity across both freeze/thaw backends
# ==============================================================================
def _build_room_heat_demo(gain: float = 8.0):
    from hflash.engine.solver import Plant

    p = Plant("room_heat_demo", dt=10.0, substeps=2)
    u = p.mv("heater_fraction", 0.0, 1.0, 0.12, 0.5)
    tau = p.param("inertia_s", 120.0, 100.0, 150.0)
    temp = p.state("room_C", 22.0, lo=5.0, hi=45.0)
    p.der(temp, (18.0 + gain * u - temp) / tau)
    p.out("room_C", temp, range=(16.0, 30.0), band=0.30, track=True, lo=17.0, hi=29.0, target=(20.0, 24.0))
    return p


class _RoomScript:
    def reset(self, spec) -> None:
        self.k = 0

    def act(self, obs) -> torch.Tensor:
        sign = [0.0, 1.0, 0.0, -1.0][(self.k // 9) % 4]
        self.k += 1
        return torch.full_like(obs["mv_pos"], 0.05 * sign)


def test_526_external_plant_freeze_thaw_both_backends_and_subprocess_replay(tmp_path: Path):
    """Exact #526 reproducer: custom 1x1 plant works identically across both backends + fresh subprocess."""
    import os
    import subprocess
    import sys
    from hflash.plants.registry import REGISTRY, _PLANT_CACHE

    p = _build_room_heat_demo()
    b = MB.build_mech(2, seed=41, plants=[p], dims=(1, 1, 0, 0), device="cpu")
    runner = PublicRunner()
    ref = runner.run(b, _RoomScript(), steps=120)

    # Single-plant wrapper compatibility check
    env = hflash.make(b.select_units([0]), units="physical", horizon=120, device="cpu")
    o0, _ = env.reset()
    assert env.observation_space.contains(o0)

    # Collect reference 120-step public obs + achieved trajectories
    def _trace(batch):
        st = reset(batch)
        ctrl = _RoomScript()
        ctrl.reset(batch.public_spec())
        ys, us, xvs = [], [], []
        for k in range(120):
            obs = observe(batch, st, k)
            ys.append(obs["cv_value"].clone())
            us.append(obs["mv_pos"].clone())
            act = ctrl.act(obs)
            st, _ = step(batch, st, act, k, guard_mode="adaptive")
            xvs.append(st.xv.clone())
        return torch.stack(ys), torch.stack(us), torch.stack(xvs)

    ref_y, ref_u, ref_xv = _trace(b)

    records: dict[str, tuple[Path, str]] = {}
    for use_mb, exp_kind, exp_backend in (
        (True, "mechanistic_builder", "mech_builder"),
        (False, "mechanistic", "pack_v1"),
    ):
        pack_p = tmp_path / f"room_{exp_backend}.npz"
        rec = freeze_pack(b, pack_p, suite_name="isolated-room", use_mech_builder=use_mb)
        assert rec["kind"] == exp_kind
        assert rec["backend"] == exp_backend
        records[exp_backend] = (pack_p, rec["sha256"])

        # Missing external factory must fail loudly naming 'room_heat_demo'
        with pytest.raises(KeyError, match="room_heat_demo"):
            thaw_pack(pack_p, expected_sha256=rec["sha256"])

        # Name ambiguity with built-in REGISTRY must fail loudly unless allow_registry_override=True
        with pytest.raises(ValueError, match="qtank"):
            thaw_pack(
                pack_p,
                expected_sha256=rec["sha256"],
                plant_registry={"room_heat_demo": _build_room_heat_demo, "qtank": _build_room_heat_demo},
            )

        # Modified plant equations must fail table SHA-1 fingerprint verification (never silently skipped!)
        with pytest.raises(ValueError, match="SHA-1 mismatch"):
            thaw_pack(
                pack_p,
                expected_sha256=rec["sha256"],
                plant_registry={"room_heat_demo": lambda: _build_room_heat_demo(gain=9.5)},
            )

        # Valid external factory: called ONCE, never leaks into global REGISTRY/_PLANT_CACHE, exact 0.0 replay
        calls: list[str] = []

        def _load():
            calls.append("room_heat_demo")
            return _build_room_heat_demo()

        bs, hdr = thaw_pack(pack_p, expected_sha256=rec["sha256"], plant_registry={"room_heat_demo": _load})
        assert len(calls) == 1
        assert hdr["backend"] == exp_backend
        assert "room_heat_demo" not in REGISTRY
        assert "room_heat_demo" not in _PLANT_CACHE
        assert bs[0].row_names == b.row_names and bs[0].mv_names == b.mv_names
        assert torch.equal(bs[0].mech_groups[0].x0, b.mech_groups[0].x0)
        cand = runner.run(bs, _RoomScript(), steps=120)
        assert float((cand.unit_losses - ref.unit_losses).abs().max()) == 0.0
        assert torch.equal(cand.first_event_step, ref.first_event_step)
        cy, cu, cxv = _trace(bs[0])
        assert torch.equal(cy, ref_y) and torch.equal(cu, ref_u) and torch.equal(cxv, ref_xv)

    # Contrib license gate check: include_contrib=False rejects contrib_suite plant naming 'tep'
    from hflash.plants.registry import resolve_plants

    with pytest.raises(KeyError, match="tep"):
        resolve_plants(["tep"], include_contrib=False)

    # Fresh subprocess verification reading BOTH packs from disk with clean REGISTRY
    repo_root = Path(__file__).resolve().parents[1]
    records_lit = {k: [str(v[0]), v[1]] for k, v in records.items()}
    sub_code = f"""
import json, torch
from hflash.engine.solver import Plant
from hflash.bench.pack import thaw_pack
from hflash.bench.runner import PublicRunner
from hflash.plants.registry import REGISTRY

def room():
    p = Plant("room_heat_demo", dt=10.0, substeps=2)
    u = p.mv("heater_fraction", 0.0, 1.0, 0.12, 0.5)
    tau = p.param("inertia_s", 120.0, 100.0, 150.0)
    temp = p.state("room_C", 22.0, lo=5.0, hi=45.0)
    p.der(temp, (18.0 + 8.0 * u - temp) / tau)
    p.out("room_C", temp, range=(16.0, 30.0), band=0.30, track=True, lo=17.0, hi=29.0, target=(20.0, 24.0))
    return p

class Script:
    def reset(self, spec): self.k = 0
    def act(self, obs):
        sign = [0.0, 1.0, 0.0, -1.0][(self.k // 9) % 4]
        self.k += 1
        return torch.full_like(obs["mv_pos"], 0.05 * sign)

torch.set_num_threads(1)
out = {{}}
for backend, (path_s, sha) in {records_lit!r}.items():
    calls = []
    def fac():
        calls.append(1)
        return room()
    bs, hdr = thaw_pack(path_s, expected_sha256=sha, plant_registry={{"room_heat_demo": fac}})
    assert "room_heat_demo" not in REGISTRY
    res = PublicRunner().run(bs, Script(), steps=120)
    out[backend] = {{
        "calls": len(calls),
        "losses": res.unit_losses.tolist(),
        "first_event": res.first_event_step.tolist(),
    }}
print(json.dumps(out))
"""
    env_sub = dict(os.environ)
    env_sub["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run([sys.executable, "-c", sub_code], env=env_sub, capture_output=True, text=True, check=True)
    sub_res = json.loads(proc.stdout.strip().splitlines()[-1])
    for backend in ("mech_builder", "pack_v1"):
        assert sub_res[backend]["calls"] == 1
        assert sub_res[backend]["losses"] == ref.unit_losses.tolist()
        assert sub_res[backend]["first_event"] == ref.first_event_step.tolist()


def test_526_freeze_pack_no_silent_backend_fallback(tmp_path: Path, monkeypatch):
    """Unexpected failure in mech_builder.freeze_mech must propagate instead of silently switching formats."""
    q = MB.build_mech(2, seed=41, plants=("qtank",), dims=(4, 2, 0, 0), device="cpu", include_contrib=False)

    def _boom(*args, **kwargs):
        raise RuntimeError("injected freeze_mech failure")

    monkeypatch.setattr(MB, "freeze_mech", _boom)
    with pytest.raises(RuntimeError, match="injected freeze_mech failure"):
        freeze_pack([q], tmp_path / "fail.npz", use_mech_builder=True)


# ==============================================================================
# Issue #528: logical (nd, nq) capacity bounds vs visibility-only blind control
# ==============================================================================
def test_528_logical_disturbance_bounds_and_visibility_control():
    """Exact #528 reproducer: logical (nd, nq) caps physical active channels before equal-width storage."""
    baseline = None
    for nd, nq in [(2, 2), (0, 2), (1, 2), (2, 0), (2, 1)]:
        batches, m = compile_batch(SuiteRecipe("asym", "prior", (12, 5, nd, nq), 16, seed=41, family="standard_v2"))
        b = batches[0]
        o = observe(b, reset(b), 0)
        dv = (o["cv_is_dv"] > 0) & (o["cv_mask"] > 0)
        visible = dv & (o["cv_known"] > 0)
        act = b.c["dact"] > 0
        act_dv = act[:, : b.nd]
        act_nq = act[:, b.nd :]
        over_nd = int((act_dv.sum(1) > nd).sum())
        over_nq = int((act_nq.sum(1) > nq).sum())
        assert over_nd == 0, f"Declared nd={nd} violated on {over_nd} units"
        assert over_nq == 0, f"Declared nq={nq} violated on {over_nq} units"
        assert m["resolved"]["logical_dims"] == [12, 5, nd, nq]
        assert m["resolved"]["storage_dims"] == [12, 5, max(nd, nq), max(nd, nq)]

        if nd == 0:
            assert int(act_dv.sum()) == 0
            assert int(dv.sum()) == 0
            assert int(visible.sum()) == 0
            assert int(act_nq.sum()) > 0
        if nq == 0:
            assert int(act_nq.sum()) == 0
            assert int(act_dv.sum()) > 0
        if baseline is None:
            baseline = b
        else:
            assert not torch.equal(act, baseline.c["dact"] > 0), f"({nd},{nq}) duplicated (2,2) dact!"

    # step_load_shock with nq=0 must NEVER write gain into inactive unmeasured load columns
    b_sls = PR.build(8, seed=41, dims=(12, 5, 2, 0), family="step_load_shock", device="cpu")
    assert int((b_sls.c["dact"][:, b_sls.nd :] > 0).sum()) == 0
    K0 = b_sls.params(torch.zeros(b_sls.n, dtype=torch.long))["K"]
    assert float(K0[:, :, b_sls.nmv + b_sls.nd :].abs().max()) == 0.0

    # Visibility-only control (blind=False vs blind=True on identical (12,5,2,2)): 0.0 physics diff!
    b_vis = PR.build(8, seed=41, dims=(12, 5, 2, 2), family="standard_v2", blind=False, device="cpu")
    b_bld = PR.build(8, seed=41, dims=(12, 5, 2, 2), family="standard_v2", blind=True, device="cpu")
    assert torch.equal(b_vis.P, b_bld.P)
    assert torch.equal(b_vis.T, b_bld.T)
    assert torch.equal(b_vis.c["dact"], b_bld.c["dact"])
    o_vis = observe(b_vis, reset(b_vis), 0)
    o_bld = observe(b_bld, reset(b_bld), 0)
    assert int(((o_vis["cv_is_dv"] > 0) & (o_vis["cv_mask"] > 0)).sum()) > 0
    assert int(((o_bld["cv_is_dv"] > 0) & (o_bld["cv_mask"] > 0)).sum()) == 0
    r_vis = PublicRunner().run(b_vis, _ZeroHold(), steps=64)
    r_bld = PublicRunner().run(b_bld, _ZeroHold(), steps=64)
    assert float((r_vis.unit_losses - r_bld.unit_losses).abs().max()) == 0.0
    assert torch.equal(r_vis.final_state.yt, r_bld.final_state.yt)
    assert torch.equal(r_vis.final_state.u, r_bld.final_state.u)


# ==============================================================================
# Issue #527: CompiledTask enforces TaskSpec across runner, VecEnv, SingleEnv, freeze/load
# ==============================================================================
def test_527_compiled_task_end_to_end_v1_v3_envs_freeze_and_guards(tmp_path: Path):
    """Exact #527 4-line contract across v1 & v3, conflict rejection, multi-window guard, mech & legacy packs."""
    from hflash.compose import CompiledTask, compile_task, load_task

    def _view(obs):
        val = lambda k: int(torch.count_nonzero(obs[k])) if k in obs else None  # noqa: E731
        return dict(keys=len(obs), pairs=val("pairing"), directions=val("gain_sign"), known=val("mv_ach_known"))

    class _AuditHold:
        def reset(self, spec):
            self.calls = 0
            self.units = spec.units
            self.paired = spec.paired

        def act(self, obs):
            if self.calls == 0:
                self.observed = _view(obs)
            self.calls += 1
            return torch.zeros_like(obs["mv_pos"])

    for obs_ver, exp_keys in (("v1", 26), ("v3", 34)):
        task = TaskSpec(obs_version=obs_ver, unpaired=True, units="physical", horizon=96)
        recipe = SuiteRecipe(
            "local-demo",
            "prior",
            (12, 5, 1, 1),
            8,
            seed=1,
            family="constraint_conflict_cascade",
            task=task,
        )
        job = compile_task(recipe)
        assert isinstance(job, CompiledTask)

        # 1. job.run(controller)
        ctl = _AuditHold()
        score = job.run(ctl)
        assert ctl.units == "physical"
        assert ctl.paired is False
        assert ctl.calls == 96
        assert ctl.observed["keys"] == exp_keys
        assert ctl.observed["pairs"] == 0 and ctl.observed["directions"] == 0
        if obs_ver == "v1":
            assert ctl.observed["known"] is None
        else:
            assert ctl.observed["known"] is not None
        assert score.task_audit["obs_version"] == obs_ver
        assert score.task_audit["units"] == "physical"
        assert score.task_audit["unpaired"] is True
        assert score.task_audit["steps_per_window"] == 96
        assert len(score.task_audit["valid_steps_per_unit"]) == 8

        # 2. job.make_vec() & job.make() inherit exact task without copying params
        env = job.make_vec(tensors=True)
        o_vec, _ = env.reset()
        assert env.units == "physical" and env.horizon == 96 and env.unpaired is True and env.obs_version == obs_ver
        assert _view(o_vec) == ctl.observed

        s_env = job.make(unit=0)
        o_s, _ = s_env.reset()
        assert s_env.units == "physical" and s_env.horizon == 96 and s_env.unpaired is True and s_env.obs_version == obs_ver
        assert len(o_s) == exp_keys
        assert int(np.count_nonzero(o_s["pairing"])) == 0 and int(np.count_nonzero(o_s["gain_sign"])) == 0

        # Bare make_vec(unpaired_batch) must NEVER leak pairing either
        bare_env = hflash.make_vec(job.batches[0], tensors=True)
        bare_obs, _ = bare_env.reset()
        assert bare_env.unpaired is True
        assert int(torch.count_nonzero(bare_obs["pairing"])) == 0
        assert int(torch.count_nonzero(bare_obs["gain_sign"])) == 0

        # 3. load_task(job.freeze(path)).run(controller) -> exact 0.0 diff!
        frozen_p = job.freeze(tmp_path / f"task_{obs_ver}.npz")
        reloaded = load_task(frozen_p)
        assert reloaded.legacy_bare_pack is False
        assert reloaded.unknown_fields == ()
        assert reloaded.task == task
        ctl2 = _AuditHold()
        same = reloaded.run(ctl2)
        assert ctl2.units == "physical" and ctl2.calls == 96 and ctl2.observed == ctl.observed
        assert float((same.unit_losses - score.unit_losses).abs().max()) == 0.0
        assert torch.equal(same.first_event_step, score.first_event_step)

    # 4. Conflicting consumer overrides MUST raise ValueError (never silently widen permissions/horizon)
    v1_job = compile_task(
        SuiteRecipe(
            "guard-demo",
            "prior",
            (4, 2, 1, 1),
            4,
            seed=7,
            family="standard_v2",
            task=TaskSpec(obs_version="v1", unpaired=True, units="physical", horizon=96),
        )
    )
    with pytest.raises(ValueError, match="Conflicting task override"):
        v1_job.run(_AuditHold(), steps=720)
    with pytest.raises(ValueError, match="Conflicting task override"):
        v1_job.make_vec(unpaired=False)
    with pytest.raises(ValueError, match="Conflicting task override"):
        v1_job.make_vec(obs_version="v3")
    with pytest.raises(ValueError, match="Conflicting task override"):
        v1_job.make(units="normalized")

    # Explicit unscored experimental variant works cleanly
    exp_job = v1_job.with_experiment_task(TaskSpec(obs_version="v3", unpaired=False, units="normalized", horizon=64))
    assert exp_job.manifest["counts_in_overall"] is False
    assert exp_job.task.obs_version == "v3" and exp_job.task.horizon == 64

    # 5. Multi-window truncated horizon guard: n_windows=2 with horizon=96 MUST be rejected!
    with pytest.raises(ValueError, match="horizon == 720"):
        compile_task(
            SuiteRecipe(
                "bad-mw",
                "prior",
                (4, 2, 1, 1),
                2,
                seed=7,
                family="standard_v2",
                task=TaskSpec(horizon=96, n_windows=2),
            )
        )
    b_w0 = PR.build(2, seed=7, dims=(4, 2, 1, 1), family="standard_v2")
    b_w1 = PR.next_window(b_w0)
    with pytest.raises(ValueError, match="steps == 720"):
        PublicRunner(strict_window_horizon=True).run([b_w0, b_w1], _ZeroHold(), steps=96)
    trunc_res = PublicRunner().run([b_w0, b_w1], _ZeroHold(), steps=16)
    assert trunc_res.task_audit["truncated_multi_window"] is True
    trunc_env = hflash.make_vec(b_w0, horizon=96)
    trunc_env.reset()
    with pytest.raises(ValueError, match="horizon == 720"):
        trunc_env.resume_next_window()

    # Valid 2-window (horizon=720) CompiledTask runs and roundtrips freeze -> load_task with 0.0 diff
    mw_job = compile_task(
        SuiteRecipe(
            "ok-mw",
            "prior",
            (4, 2, 1, 1),
            2,
            seed=7,
            family="standard_v2",
            task=TaskSpec(obs_version="v1", unpaired=True, units="physical", horizon=720, n_windows=2),
        )
    )
    mw_res = mw_job.run(_ZeroHold())
    mw_re = load_task(mw_job.freeze(tmp_path / "ok_mw.npz")).run(_ZeroHold())
    assert mw_res.window_losses.shape == (2, 2)
    assert float((mw_res.window_losses - mw_re.window_losses).abs().max()) == 0.0

    # 6. Mechanistic CompiledTask roundtrips through mech_builder backend preserving task_contract
    mech_job = compile_task(
        SuiteRecipe(
            "mech-demo",
            "mech",
            (4, 2, 0, 0),
            2,
            seed=41,
            plants=("qtank",),
            task=TaskSpec(obs_version="v1", unpaired=True, units="physical", horizon=64),
        )
    )
    mech_res = mech_job.run(_ZeroHold())
    mech_p = mech_job.freeze(tmp_path / "mech_task.npz", use_mech_builder=True)
    mech_loaded = load_task(mech_p)
    assert mech_loaded.legacy_bare_pack is False
    assert mech_loaded.task == mech_job.task
    mech_re = mech_loaded.run(_ZeroHold())
    assert float((mech_res.unit_losses - mech_re.unit_losses).abs().max()) == 0.0

    # 7. Legacy bare pack without task_contract loads with explicit unknown_fields disclosure
    bare_p = tmp_path / "legacy_bare.npz"
    freeze_pack([b_w0], bare_p, suite_name="legacy-bare")
    leg = load_task(bare_p)
    assert leg.legacy_bare_pack is True
    assert "horizon" in leg.unknown_fields and "obs_version" in leg.unknown_fields and "units" in leg.unknown_fields
    assert hflash.compile_task is compile_task and hflash.load_task is load_task


# ==============================================================================
# Issue #530 (+ #521 follow-up): live family-agnostic mechanism summary & strict funnel
# ==============================================================================
def test_530_supply_cap_mechanism_summary_select_units_and_mask_validation():
    """Exact #530 + #521 follow-up reproducers: attached events counted live, select_units updates n, (B,1) rejected."""
    from hflash.plants.prior import summarize_mechanism_funnel, summarize_step_mechanism_funnel

    # 1. Exact #530 reproducer: standard_v2 + SupplyCapEvent (4 units, 128 steps)
    ws, manifest = compile_batch(
        SuiteRecipe(
            "supply",
            "prior",
            (1, 1, 0, 0),
            4,
            seed=41,
            family="standard_v2",
            scenario=ScenarioSpec(supply_cap=SupplyCapEvent()),
            task=TaskSpec(horizon=128, expose_supply_cap=True),
        )
    )
    b = ws[0]
    st = reset(b)
    hit = torch.zeros(b.n, dtype=torch.bool)
    step_act = torch.zeros(128, b.n, dtype=torch.bool)
    step_trig = torch.zeros(128, b.n, dtype=torch.bool)
    for k in range(128):
        live = ~(st.fail | st.tripped)
        a = torch.full((4, 1), [0.0, 0.03, -0.03, 0.0][(k // 11) % 4])
        st, _ = step(b, st, a, k)
        act_k = b.cap.active_at(k).any(1)
        trig_k = live & (b.cap.active_at(k) & (st.mv_sat != 0)).any(1)
        step_act[k] = act_k
        step_trig[k] = trig_k
        hit |= trig_k & (k >= b.k_first)

    assert int(manifest["realized"]["attached_events"][0]["active_units"]) == 4
    assert int(hit.sum()) == 4
    cap_ms = manifest["realized"]["mechanism_summary"]["mechanisms"]["inner_loop_cap"]
    assert cap_ms["scheduled"] == 4
    assert cap_ms["in_horizon"] == 4
    assert cap_ms["from_attached_scenario"] == 4
    assert cap_ms["from_constraint_conflict_family"] == 0
    assert cap_ms["by_family"] == {"standard_v2": 4}

    funnel = summarize_mechanism_funnel(b, triggered_mask=hit, scored_mask=hit, horizon=128)
    f_cap = funnel["funnel_inner_loop_cap"]
    assert f_cap["mechanism_present"] == 4
    assert f_cap["in_horizon"] == 4
    assert f_cap["triggered"] == 4
    assert f_cap["scored"] == 4

    step_f = summarize_step_mechanism_funnel(b, step_active=step_act, step_triggered=step_trig)
    assert step_f["funnel_inner_loop_cap"]["triggered"] == 4
    assert step_f["funnel_inner_loop_cap"]["scored"] == 4
    assert step_f["step_counts_inner_loop_cap"]["triggered_scored_unit_steps"] >= 4

    # 2. #521 follow-up: select_units([idx]) updates live unit count (NOT stale parent 8), and (8,1) mask rejected!
    b8 = PR.build(8, seed=1, dims=(12, 5, 1, 1), family="constraint_conflict_cascade", device="cpu")
    has_idx = int(b8.cap.active.any(1).nonzero()[0].item())
    no_idx = int((~b8.cap.active.any(1)).nonzero()[0].item())
    q_has = summarize_mechanism_funnel(b8.select_units([has_idx]))
    q_no = summarize_mechanism_funnel(b8.select_units([no_idx]))
    assert q_has["generated_units"] == 1 and q_has["mechanisms"]["inner_loop_cap"]["scheduled"] == 1
    assert q_has["funnel_inner_loop_cap"]["mechanism_present"] == 1
    assert q_has["source_generated_units"] == 8
    assert q_no["generated_units"] == 1 and q_no["mechanisms"]["inner_loop_cap"]["scheduled"] == 0
    assert q_no["funnel_inner_loop_cap"]["mechanism_present"] == 0

    # Broadcastable (8, 1) boolean mask MUST raise ValueError (never silently broadcast to 56!)
    with pytest.raises(ValueError, match="1D per-unit mask"):
        summarize_mechanism_funnel(b8, triggered_mask=torch.ones(8, 1, dtype=torch.bool))

    # Orthogonal composition: attaching b8.cap onto standard_v2 counts all physically scheduled units!
    r8 = PR.build(8, seed=1, dims=(12, 5, 1, 1), family="standard_v2", device="cpu")
    r8 = r8.with_cap(b8.cap)
    q_orth = summarize_mechanism_funnel(r8)
    assert q_orth["funnel_inner_loop_cap"]["mechanism_present"] == int(b8.cap.active.any(1).sum().item())
    assert q_orth["funnel_inner_loop_cap"]["from_constraint_conflict_family"] == 0


# ==============================================================================
# Issue #531: unified WindowScoreAccumulator across Control Room, Arena, and Bench
# ==============================================================================
def test_531_studio_control_room_arena_and_bench_exact_scoring_parity():
    """Exact #531 reproducer: Control Room, Arena, and PublicRunner agree on all 5 cases including 0-scored & early trip."""
    from hflash.studio.session import SessionManager, run_arena

    manager = SessionManager()
    cases = (
        ("standard_v2", 41, 120),
        ("standard_v2", 1, 40),
        ("safety_trip_unstable", 1, 120),
        ("constraint_conflict_cascade", 1, 120),
        ("standard_v2", 2, 120),
    )
    for name, seed, T in cases:
        cfg = dict(target_id=name, seed=seed, units="physical", dims="12x5", include_contrib=False)
        s = manager.create(**cfg, controller_id="hold", horizon=T)
        r = PublicRunner(units="physical").run(s.batch, _ZeroHold(), steps=T)
        for _ in range((T + 59) // 60):
            s.step_many(60)
        x = s.summary_metrics()
        row = run_arena(**cfg, controllers=["hold"], steps=T)["leaderboard"][0]

        # Official CV counts match PublicRunner identically
        assert (s.outside_steps, s.active_cv_steps) == (int(r.unit_outside[0]), int(r.unit_active_cv_steps[0]))
        assert (x["outside_steps"], x["active_cv_steps"]) == (int(r.unit_outside[0]), int(r.unit_active_cv_steps[0]))

        if int(r.unit_active_cv_steps[0]) == 0 and not (bool(r.failed.any()) or bool(r.tripped.any())):
            # Zero scored steps while alive: NEVER fake 100.0%!
            assert x["score_status"] == "no_scored_steps"
            assert row["score_status"] == "no_scored_steps"
            assert x["in_spec_pct"] is None
            assert row["in_spec_pct"] is None
            assert r.in_spec_pct is None
            assert x["mean_loss"] is None
            assert row["mean_loss"] is None
            # Actual executed track still records real steps transparently
            assert x["actual"]["executed_steps"] == T
        else:
            assert x["mean_loss"] == row["mean_loss"] == round(float(r.unit_losses[0]), 4)
            assert x["in_spec_pct"] == row["in_spec_pct"] == round(float(r.in_spec_pct), 2)
            assert x["official"]["scored_steps"] == row["scored_steps"]


# ==============================================================================
# Issue #532: catalog-driven Studio/docs governance, impact diff & physical clock calibration
# ==============================================================================
def test_532_catalog_studio_docs_governance_and_impact_diff():
    """Single-source catalog matches Studio (0 missing summary_zh), tri-lingual docs, and impact diff."""
    import copy
    from hflash.compose import diff_catalog_snapshots, format_impact_report
    from hflash.studio.catalog import build_catalog_payload

    snap = catalog_snapshot()
    studio = build_catalog_payload()
    assert studio["counts"]["plants"] == snap["mech_plants"]["total"] == 54
    assert studio["counts"]["train_mech"] == snap["mech_plants"]["train_count"] == 34
    assert studio["counts"]["eval"] == snap["mech_plants"]["eval_count"] == 20
    assert studio["counts"]["priors"] == snap["linear_families"]["count"] == 14
    assert sorted(p["id"] for p in studio["plants"] if not p.get("summary_zh")) == []

    # Diagnostic-only suite addition must report 0 legacy impact across all pools/tasks/leaderboard
    new_snap = copy.deepcopy(snap)
    new_snap["bench_suites"]["registered"].append("diag-room-1x1")
    new_snap["bench_suites"]["diagnostic_only"].append("diag-room-1x1")
    diff = diff_catalog_snapshots(snap, new_snap)
    assert diff["added_suites"] == ["diag-room-1x1"]
    assert diff["legacy_tasks_affected"] == 0
    assert diff["legacy_model_inputs_affected"] == 0
    assert diff["legacy_train_pools_changed"] == 0
    assert diff["legacy_leaderboard_changed"] == 0
    assert diff["recompute_refs_needed"] == []
    assert diff["refs_reverify_needed"] == []
    report = format_impact_report(diff)
    assert "Legacy tasks affected     : 0" in report
    assert "Recompute refs needed     : none" in report

    # Adding a mechanistic plant into train split MUST accurately flag mech_plants:train pool change (#536)
    train_add_snap = copy.deepcopy(snap)
    train_add_snap["mech_plants"]["train"].append("diag_room_heat")
    train_add_diff = diff_catalog_snapshots(snap, train_add_snap)
    assert train_add_diff["added_plants"] == ["diag_room_heat"]
    assert train_add_diff["legacy_train_pools_changed"] == 1
    assert "mech_plants:train" in train_add_diff["changed_train_pools"]
    assert train_add_diff["legacy_tasks_affected"] == 0
    assert train_add_diff["legacy_leaderboard_changed"] == 0
    assert train_add_diff["recompute_refs_needed"] == []

    # Renumbering a family or changing v1 obs_profile MUST flag legacy_model_inputs_affected > 0
    bad_snap = copy.deepcopy(snap)
    bad_snap["obs_profiles"]["v1"]["keys"].append("extra_key")
    bad_diff = diff_catalog_snapshots(snap, bad_snap)
    assert bad_diff["legacy_model_inputs_affected"] >= 1


def test_532_physical_clock_analytical_calibration():
    """Exact #532 comment check: fixed internal step dt/substeps=5s gives 0.0 delta across dt=5,10,30,60s."""
    import math
    from hflash.engine.solver import Mech, Plant

    def _run_clock(dt: int, substeps: int) -> list[tuple[float, float]]:
        p = Plant("thermal_clock", dt=float(dt), substeps=substeps)
        u = p.mv("heater", 0.0, 1.0, 1.0, 0.5)
        tau = p.param("tau_s", 120.0, 100.0, 150.0)
        x = p.state("temp_C", 22.0, lo=5.0, hi=45.0)
        p.der(x, (18.0 + 8.0 * u - x) / tau)
        p.out("temp_C", x, range=(16.0, 30.0), band=0.30, track=True, lo=17.0, hi=29.0, target=(20.0, 24.0))
        engine = Mech([p], n=1, dtype=torch.float64, device="cpu")
        z, _, pars = p.nominal()
        true_val = 22.0
        checkpoints: list[tuple[float, float]] = []
        for t in range(0, 1200, dt):
            a = [0.50, 0.85, 0.25, 0.65][t // 300]
            w = torch.tensor([[a]], dtype=torch.float64)
            z = engine.advance(z, w, pars, guard_mode="fixed")
            target = 18.0 + 8.0 * a
            true_val = target + (true_val - target) * math.exp(-dt / 120.0)
            if (t + dt) % 60 == 0:
                checkpoints.append((float(z[0, 0]), true_val))
        return checkpoints

    ref = _run_clock(10, 2)
    ref_err = max(abs(y - z) for y, z in ref)
    assert ref_err < 0.004  # ~0.003099 C

    # Constant 5s internal step (dt/substeps == 5s) must match 10s/2 trajectory to machine precision!
    for dt, sub in ((5, 1), (30, 6), (60, 12)):
        out = _run_clock(dt, sub)
        delta_vs_ref = max(abs(a[0] - b[0]) for a, b in zip(ref, out))
        assert delta_vs_ref < 1e-12, f"(dt={dt}, sub={sub}) drifted from 5s internal step by {delta_vs_ref}"

    # Fixed substeps=2 with larger dt shows expected discretization error growth (10s < 30s < 60s)
    err30 = max(abs(y - z) for y, z in _run_clock(30, 2))
    err60 = max(abs(y - z) for y, z in _run_clock(60, 2))
    assert ref_err < err30 < err60


# ==============================================================================
# Issue #534: with_experiment_task information-rights binding & multi-window VecEnv cursor
# ==============================================================================
def test_534_with_experiment_task_information_rights_and_immutability(tmp_path: Path):
    """Exact #534 4-arm table: derived experiment task matches fresh compile, preserves parent, rejects build-only edits."""
    from dataclasses import replace
    from hflash.compose import compile_task, load_task

    base = SuiteRecipe(
        "local-receipt",
        "prior",
        (12, 5, 2, 2),
        8,
        seed=41,
        family="standard_v2",
        scenario=ScenarioSpec(supply_cap=SupplyCapEvent()),
        task=TaskSpec(expose_supply_cap=True, blind=False, horizon=120, obs_version="v3"),
    )

    class _FeedbackDiag:
        def reset(self, spec):
            self.logs = []

        def act(self, o):
            self.logs.append((int(o["mv_ach_known"].sum()), int((o["cv_is_dv"] * o["cv_known"]).sum())))
            return 0.04 * o["mv_ach_known"] * o["mv_mask"]

    parent = compile_task(base)
    c_p0 = _FeedbackDiag()
    r_p0 = parent.run(c_p0)
    assert c_p0.logs[0] == (28, 11)

    for show_cap, blind in ((True, False), (False, False), (True, True), (False, True)):
        new_t = replace(base.task, expose_supply_cap=show_cap, blind=blind)
        variant = parent.with_experiment_task(new_t)
        fresh = compile_task(replace(base, task=new_t))

        # Both Hold (fixed action) and feedback-sensitive controller match fresh compile identically
        assert float((variant.run(_ZeroHold()).unit_losses - fresh.run(_ZeroHold()).unit_losses).abs().max()) == 0.0
        cv, cf = _FeedbackDiag(), _FeedbackDiag()
        rv, rf = variant.run(cv), fresh.run(cf)
        ov = variant.make_vec(tensors=True).reset()[0]
        of = fresh.make_vec(tensors=True).reset()[0]
        exp_pair = (28 if show_cap else 0, 0 if blind else 11)
        assert cv.logs[0] == cf.logs[0] == exp_pair
        assert (int(ov["mv_ach_known"].sum()), int((ov["cv_is_dv"] * ov["cv_known"]).sum())) == exp_pair
        assert (int(of["mv_ach_known"].sum()), int((of["cv_is_dv"] * of["cv_known"]).sum())) == exp_pair
        assert float((rv.unit_losses - rf.unit_losses).abs().max()) == 0.0
        assert variant.manifest["counts_in_overall"] is False
        assert variant.manifest["realized"]["public_dv_rows"] == (0 if blind else 11)
        assert variant.manifest["realized"]["mechanism_summary"]["mechanisms"]["inner_loop_cap"]["exposed_obs"] == (
            8 if show_cap else 0
        )

    # Chained derivation + freeze/load_task roundtrip on (False, True)
    v_off = parent.with_experiment_task(replace(base.task, expose_supply_cap=False, blind=True))
    v_back = v_off.with_experiment_task(replace(base.task, expose_supply_cap=True, blind=False))
    assert v_back.make_vec(tensors=True).reset()[0]["mv_ach_known"].sum().item() == 28
    reloaded = load_task(v_off.freeze(tmp_path / "derived_off.npz"))
    c_re = _FeedbackDiag()
    r_re = reloaded.run(c_re)
    assert c_re.logs[0] == (0, 0)
    assert float((r_re.unit_losses - v_off.run(_FeedbackDiag()).unit_losses).abs().max()) == 0.0

    # Parent task MUST remain 100% untouched
    c_p1 = _FeedbackDiag()
    r_p1 = parent.run(c_p1)
    assert c_p1.logs[0] == (28, 11)
    assert float((r_p1.unit_losses - r_p0.unit_losses).abs().max()) == 0.0

    # Build-only fields (permute_slots, n_windows, nseg) MUST be rejected loudly
    for bad_kw in ({"permute_slots": False}, {"n_windows": 2, "horizon": 720}, {"nseg": 3}):
        with pytest.raises(ValueError, match="build-time"):
            parent.with_experiment_task(replace(base.task, **bad_kw))

    # Cannot fabricate expose_supply_cap=True on a task without an attached CapSpec
    no_cap_job = compile_task(SuiteRecipe("plain", "prior", (4, 2, 1, 1), 2, seed=7, family="standard_v2"))
    with pytest.raises(ValueError, match="without an attached CapSpec"):
        no_cap_job.with_experiment_task(replace(no_cap_job.task, expose_supply_cap=True))


def test_534_compiled_two_window_vec_env_native_and_frozen_replay(tmp_path: Path):
    """Exact #534 comment reproducer: 2-window compiled task matches PublicRunner across native & frozen VecEnv."""
    from hflash.compose import compile_task, load_task

    class _RecordHold:
        def reset(self, spec):
            self.calls = 0
            self.x = {}

        def act(self, o):
            if self.calls in (0, 719, 720, 721, 900, 1439):
                self.x[self.calls] = {k: v.clone() for k, v in o.items()}
            self.calls += 1
            return torch.zeros_like(o["mv_pos"])

    def _exercise(job):
        ctl = _RecordHold()
        r = job.run(ctl)
        e = job.make_vec(tensors=True)
        o, _ = e.reset()

        # Unfinished resume at k=0 MUST be rejected on compiled sequence
        with pytest.raises(ValueError, match="before completing"):
            e.resume_next_window()

        for i in range(2):
            if i == 1:
                o, w_info = e.resume_next_window()
                assert w_info["window"] == 1
                assert w_info["windows_total"] == 2
                assert w_info["truncated_transition"] is False
            ls, fs, ts = [], [], []
            for k in range(720):
                v = ctl.x.get(k + i * 720)
                if v is not None:
                    diff = [key for key in v if not torch.equal(o[key], v[key])]
                    assert diff == [], f"Window {i} step {k} obs mismatch vs PublicRunner: {diff}"
                o, _, _, _, info = e.step(torch.zeros_like(o["mv_pos"]))
                ls.append(info["loss"])
                fs.append(info["fail"])
                ts.append(info["trip"])
            assert e.batch.cap is not None, f"Window {i} lost SupplyCapEvent at runtime!"
            loss = window_loss(torch.stack(ls), torch.stack(fs), torch.stack(ts), e.batch.k_first)
            assert float((r.window_losses[i] - loss).abs().max()) == 0.0

        # Exhausted 2/2 compiled sequence MUST refuse a 3rd window
        with pytest.raises(ValueError, match="exhausted"):
            e.resume_next_window()

    j = compile_task(
        SuiteRecipe(
            "room-toy",
            "prior",
            (1, 1, 0, 0),
            4,
            seed=41,
            family="standard_v2",
            scenario=ScenarioSpec(supply_cap=SupplyCapEvent()),
            task=TaskSpec(n_windows=2, horizon=720, expose_supply_cap=True),
        )
    )
    _exercise(j)
    _exercise(load_task(j.freeze(tmp_path / "sample.npz")))

    # Explicit single-window make_vec(window=0) refuses advancing past window 0
    e_single = j.make_vec(window=0, tensors=True)
    e_single.reset()
    with pytest.raises(ValueError, match="exhausted"):
        e_single.resume_next_window(allow_truncated=True)


# ==============================================================================
# Issue #536: semantic catalog diff, split moves, field ownership, shared refs & unknowns
# ==============================================================================
def test_536_semantic_catalog_diff_table_shared_refs_unknowns_and_consumers():
    """Exact #536 reproducer table + field ownership + shared ref reverify vs rebuild + unknown legacy fields."""
    from copy import deepcopy
    from hflash.compose import CATALOG_FIELD_OWNERSHIP, diff_catalog_snapshots, format_impact_report

    base = catalog_snapshot()
    assert base["schema"] == "hflash-catalog-snapshot/2.0"
    assert "scoring" in base and "specs" in base["mech_plants"]
    assert CATALOG_FIELD_OWNERSHIP["suite_fields"]["description"] == "display_only"

    release_checklist = {
        "release_required": (
            "synth-12x5",
            "synth-24x10",
            "synth-48x20",
            "shift-12x5",
            "fault-12x5",
            "mech-heldout",
            "mech-industrial",
            "unpaired-12x5",
        )
    }

    # 1. Identical snapshot -> exact zero impact
    d_same = diff_catalog_snapshots(base, deepcopy(base), consumer_suites=release_checklist)
    assert d_same["overall_verdict"] == "zero_impact"
    assert d_same["legacy_tasks_affected"] == 0
    assert d_same["legacy_model_inputs_affected"] == 0
    assert d_same["legacy_train_pools_changed"] == 0
    assert d_same["legacy_leaderboard_changed"] == 0
    assert d_same["recompute_refs_needed"] == []
    assert d_same["refs_reverify_needed"] == []
    assert d_same["unknown_assessments"] == []

    # 2. Swap 1 train and 1 eval plant (identical counts) -> MUST detect move, train pool, and affected suites!
    q_swap = deepcopy(base)
    a, b = q_swap["mech_plants"]["train"], q_swap["mech_plants"]["eval"]
    a[0], b[0] = b[0], a[0]
    a.sort()
    b.sort()
    d_swap = diff_catalog_snapshots(base, q_swap, consumer_suites=release_checklist)
    assert d_swap["overall_verdict"] == "impact_detected"
    assert len(d_swap["moved_plants"]) == 2
    assert d_swap["legacy_train_pools_changed"] >= 1
    assert "mech_plants:train" in d_swap["changed_train_pools"]
    assert d_swap["legacy_tasks_affected"] >= 2
    assert d_swap["legacy_leaderboard_changed"] >= 2
    assert d_swap["refs_rebuild_needed"] == []
    assert set(d_swap["refs_reverify_needed"]) >= {"mech-dev", "mech-industrial"}
    assert "mech-industrial" in d_swap["consumer_impacts"]["release_required"]

    # 3. Modify non-leaderboard suite (unpaired-12x5 steps_per_window += 1) -> MUST detect task & release impact!
    q_unp = deepcopy(base)
    q_unp["bench_suites"]["specs"]["unpaired-12x5"]["steps_per_window"] += 1
    d_unp = diff_catalog_snapshots(base, q_unp, consumer_suites=release_checklist)
    assert d_unp["overall_verdict"] == "impact_detected"
    assert d_unp["legacy_tasks_affected"] == 1
    assert d_unp["legacy_leaderboard_changed"] == 0
    assert d_unp["refs_rebuild_needed"] == []
    assert d_unp["refs_reverify_needed"] == ["unpaired-12x5"]
    assert d_unp["ref_actions"]["unpaired-12x5"]["compatible_with_shared_ref"] is False
    assert d_unp["consumer_impacts"]["diagnostic"] == ["unpaired-12x5"]
    assert d_unp["consumer_impacts"]["release_required"] == ["unpaired-12x5"]
    assert "task_clock_and_horizon" in d_unp["retest_scopes"]

    # 4. Modify leaderboard suite (synth-12x5 steps_per_window += 1) -> rebuild synth-12x5 + reverify unpaired-12x5!
    q_s12 = deepcopy(base)
    q_s12["bench_suites"]["specs"]["synth-12x5"]["steps_per_window"] += 1
    d_s12 = diff_catalog_snapshots(base, q_s12, consumer_suites=release_checklist)
    assert d_s12["legacy_tasks_affected"] == 1
    assert d_s12["legacy_leaderboard_changed"] == 1
    assert d_s12["recompute_refs_needed"] == ["synth-12x5"]
    assert d_s12["refs_rebuild_needed"] == ["synth-12x5"]
    assert d_s12["refs_reverify_needed"] == ["unpaired-12x5"]
    assert set(d_s12["consumer_impacts"]["release_required"]) == {"synth-12x5", "unpaired-12x5"}

    # 5. Display-only edit (append trailing space to synth-12x5 description) -> ZERO retest, ZERO ref rebuild!
    q_desc = deepcopy(base)
    q_desc["bench_suites"]["specs"]["synth-12x5"]["description"] += " "
    d_desc = diff_catalog_snapshots(base, q_desc, consumer_suites=release_checklist)
    assert d_desc["overall_verdict"] == "display_only"
    assert d_desc["legacy_tasks_affected"] == 0
    assert d_desc["legacy_model_inputs_affected"] == 0
    assert d_desc["legacy_train_pools_changed"] == 0
    assert d_desc["legacy_leaderboard_changed"] == 0
    assert d_desc["recompute_refs_needed"] == []
    assert d_desc["refs_reverify_needed"] == []
    assert d_desc["retest_scopes"] == []
    assert len(d_desc["display_only_changes"]) == 1
    assert d_desc["display_only_changes"][0]["field"] == "description"

    # 6. Swap first two v1 observation columns -> flags model input schema impact
    q_obs = deepcopy(base)
    keys = q_obs["obs_profiles"]["v1"]["keys"]
    keys[0], keys[1] = keys[1], keys[0]
    d_obs = diff_catalog_snapshots(base, q_obs, consumer_suites=release_checklist)
    assert d_obs["legacy_model_inputs_affected"] == 1
    assert "obs_schema_and_units" in d_obs["retest_scopes"]

    # 7. Logical disturbance dims (nd, nq) edit reports logical_dims separately from geometry_ports
    q_dq = deepcopy(base)
    q_dq["bench_suites"]["specs"]["synth-12x5"]["dims"] = [12, 5, 3, 2]
    d_dq = diff_catalog_snapshots(base, q_dq)
    assert "logical_disturbance_dims" in d_dq["retest_scopes"]
    assert "geometry_and_ports" not in d_dq["retest_scopes"]

    # 8. Legacy/incomplete baseline snapshot missing v2.0 sections MUST report unknown ("无法判断"), NEVER zero_impact!
    legacy_v1 = deepcopy(base)
    legacy_v1["schema"] = "hflash-catalog-snapshot/1.0"
    legacy_v1.pop("scoring")
    legacy_v1["mech_plants"].pop("specs")
    d_leg = diff_catalog_snapshots(legacy_v1, base)
    assert d_leg["has_unknown_assessments"] is True
    assert d_leg["overall_verdict"] == "unknown"
    assert d_leg["assessment_status"]["scoring"] == "unknown"
    assert d_leg["assessment_status"]["plant_specs"] == "unknown"
    rep_leg = format_impact_report(d_leg, markdown=True)
    assert "unknown (无法判断)" in rep_leg

    # Missing core obs_profiles section -> legacy_model_inputs_affected is None (NOT 0!)
    broken_old = deepcopy(base)
    broken_old.pop("obs_profiles")
    d_broken = diff_catalog_snapshots(broken_old, base)
    assert d_broken["legacy_model_inputs_affected"] is None
    assert "Legacy model inputs diff  : unknown (无法判断)" in format_impact_report(d_broken)

    # 9. Solver/equation file edit with identical catalog -> targeted trajectory replay advisory without blanket ref rebuild
    d_solver = diff_catalog_snapshots(base, deepcopy(base), changed_files=["hflash/engine/solver.py"])
    assert d_solver["recompute_refs_needed"] == []
    assert d_solver["trajectory_replay_advisory"]["required"] is True
    assert "hflash/engine/solver.py" in d_solver["trajectory_replay_advisory"]["changed_runtime_files"]


# ==============================================================================
# Issue #538: exhaustive recipe field routing, pre-branch rejection & reusable SlewDegradeEvent
# ==============================================================================
def test_538_recipe_field_routing_rejection_and_reusable_slew_degrade(tmp_path: Path):
    """Exact #538 checks: reject unsupported backend fields pre-branch, exhaustive field declarations, reusable SlewDegradeEvent."""
    from dataclasses import replace
    from hflash.compose import (
        RECIPE_FIELD_DECLARATIONS,
        SlewDegradeEvent,
        attach_slew_degrade,
        compile_task,
        load_task,
        summarize_event_realization,
        validate_recipe_field_declarations,
    )
    from hflash.core.types import FAULT_SLEW_DEGRADE

    # 1. Exhaustive dataclass-field routing guard must pass cleanly
    validate_recipe_field_declarations()
    assert set(RECIPE_FIELD_DECLARATIONS) == {"SuiteRecipe", "ScenarioSpec", "TaskSpec"}

    # 2. Exact #538 reproducer: actuator_fault_prob=1.0 on 'prior' MUST raise ValueError naming field & backend!
    prior_base = SuiteRecipe("demo", "prior", (1, 1, 0, 0), 4, seed=41, family="standard_v2", task=TaskSpec(permute_slots=False))
    mech_base = SuiteRecipe("demo", "mech", (4, 2, 0, 0), 4, seed=41, plants=("qtank",), stratified=False, task=TaskSpec(permute_slots=False))

    # Default actuator_fault_prob=0.0 compiles identically on both backends
    (bp0,), mp0 = compile_batch(replace(prior_base, scenario=ScenarioSpec(actuator_fault_prob=0.0)))
    assert bp0.faults is None
    assert mp0["field_dispositions"]["scenario.actuator_fault_prob"]["disposition"] == "not_applicable_default"
    assert mp0["realized"]["fault_summary"]["has_fault_spec"] is False

    # Non-default actuator_fault_prob=1.0 on 'prior' MUST reject (never silently produce empty FaultSpec or substitute faults_prob!)
    with pytest.raises(ValueError, match=r"scenario\.actuator_fault_prob.*prior"):
        compile_batch(replace(prior_base, scenario=ScenarioSpec(actuator_fault_prob=1.0)))

    # Non-default valve_cfg on 'prior' and non-default require_mechanisms on 'mech' MUST also reject!
    with pytest.raises(ValueError, match=r"scenario\.valve_cfg.*prior"):
        compile_batch(replace(prior_base, scenario=ScenarioSpec(valve_cfg={"stick": 0.5})))
    with pytest.raises(ValueError, match=r"scenario\.require_mechanisms.*mech"):
        compile_batch(replace(mech_base, scenario=ScenarioSpec(require_mechanisms=True)))
    with pytest.raises(ValueError, match=r"family.*mech"):
        compile_batch(replace(mech_base, family="standard_v2"))

    # Mechanistic actuator_fault_prob=1.0 remains intact (4/4 scheduled, unchanged sampler behavior!)
    (bm0,), _ = compile_batch(replace(mech_base, scenario=ScenarioSpec(actuator_fault_prob=0.0)))
    (bm1,), mm1 = compile_batch(replace(mech_base, scenario=ScenarioSpec(actuator_fault_prob=1.0)))
    assert bm0.faults is None
    assert bm1.faults is not None
    hit_m = int((bm1.faults.active & (bm1.faults.kind == FAULT_SLEW_DEGRADE) & bm1.faults.mv_mask.any(-1)).any(-1).sum())
    assert hit_m == 4
    assert mm1["field_dispositions"]["scenario.actuator_fault_prob"]["consumed"] is True
    assert mm1["realized"]["fault_summary"]["slew_degrade_mv_units"] == 4

    # 3. Reusable shared event #2: SlewDegradeEvent works identically on BOTH 'prior' (1x1) and 'mech' (qtank)!
    ev = SlewDegradeEvent(start_offset=3, dur=12, scale=0.25, mv_selector="first_active")
    for base_r, exp_n in ((prior_base, 4), (mech_base, 4)):
        r_clean = replace(base_r, task=replace(base_r.task, horizon=128))
        r_slow = replace(r_clean, scenario=ScenarioSpec(slew_degrade=ev))
        (bc,), _ = compile_batch(r_clean)
        (bs,), ms = compile_batch(r_slow)
        assert bs.faults is not None
        assert ms["realized"]["fault_summary"]["slew_degrade_mv_units"] == exp_n
        assert ms["realized"]["fault_summary"]["shared_events_attached"] == 1
        assert ms["realized"]["attached_events"][-1]["source"] == "shared_event:slew_degrade"

        # 4. Separate "scheduled/attached" vs "physical outcome changed":
        #    (a) Zero-action Hold: scheduled=4/4, yet u & xv are IDENTICAL to clean (0/4 outcome changed!)
        st_c0, st_s0 = reset(bc), reset(bs)
        diff_zero = torch.zeros(exp_n, dtype=torch.bool)
        for k in range(128):
            a0 = torch.zeros(exp_n, bc.nmv)
            st_c0, _ = step(bc, st_c0, a0, k)
            st_s0, _ = step(bs, st_s0, a0, k)
            diff_zero |= ((st_c0.xv - st_s0.xv).abs().amax(dim=-1) > 1e-6) | ((st_c0.u - st_s0.u).abs().amax(dim=-1) > 1e-6)
        assert int(diff_zero.sum()) == 0
        real_zero = summarize_event_realization(bs, event_kind="slew_degrade", horizon=128, outcome_changed_mask=diff_zero)
        assert real_zero["scheduled_units"] == exp_n and real_zero["outcome_changed_units"] == 0

        #    (b) Alternating +/-1 step requests every 2 ticks: measurable xv/u delta with zero fail/trip!
        st_c1, st_s1 = reset(bc), reset(bs)
        diff_act = torch.zeros(exp_n, dtype=torch.bool)
        trig_act = torch.zeros(exp_n, dtype=torch.bool)
        for k in range(128):
            sign = 1.0 if ((k // 2) % 2 == 0) else -1.0
            a = torch.full((exp_n, bc.nmv), sign)
            on_k = (bs.faults.active & (k >= bs.faults.k0) & (k < bs.faults.k0 + bs.faults.dur)).any(dim=1)
            trig_act |= on_k & ~(st_s1.fail | st_s1.tripped)
            st_c1, _ = step(bc, st_c1, a, k)
            st_s1, _ = step(bs, st_s1, a, k)
            diff_act |= ((st_c1.xv - st_s1.xv).abs().amax(dim=-1) > 1e-6) | ((st_c1.u - st_s1.u).abs().amax(dim=-1) > 1e-6)
        assert not bool(st_s1.fail.any()) and not bool(st_s1.tripped.any())
        assert int(diff_act.sum()) >= 1
        real_act = summarize_event_realization(
            bs, event_kind="slew_degrade", horizon=128, triggered_mask=trig_act, outcome_changed_mask=diff_act
        )
        assert real_act["status"] == "physical_outcome_changed"
        assert real_act["scheduled_units"] == exp_n and real_act["triggered_units"] == exp_n
        assert real_act["outcome_changed_units"] == int(diff_act.sum())

        # Roundtrip freeze -> load_task preserves shared SlewDegradeEvent bit-identically
        job = compile_task(r_slow)
        reloaded = load_task(job.freeze(tmp_path / f"slew_{base_r.kind}.npz"))
        assert reloaded.batches[0].faults is not None
        assert torch.equal(reloaded.batches[0].faults.param, bs.faults.param)

    # 5. Explicit overlap composition ('combine' preserves both sources; 'reject' raises ValueError!)
    with pytest.raises(ValueError, match="Refusing to attach slew_degrade"):
        attach_slew_degrade(bm1, start_offset=3, dur=12, scale=0.25, on_overlap="reject")
    combined = attach_slew_degrade(bm1, start_offset=3, dur=12, scale=0.25, on_overlap="combine")
    assert combined.faults is not None
    assert combined.faults.n_slots == bm1.faults.n_slots + 1
    assert combined.meta["attached_events"][-1]["prior_fault_slots"] == bm1.faults.n_slots
    assert combined.meta["attached_events"][-1]["on_overlap"] == "combine"






