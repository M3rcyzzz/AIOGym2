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

