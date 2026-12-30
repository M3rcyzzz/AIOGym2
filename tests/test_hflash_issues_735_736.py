"""Regression & conformance tests for GitHub Issues #735 and #736.

Covers:
  - Issue #735: Explicit opt-in policy-visible `wiring_role_id` across `observe`, `PublicSpec`,
    `ProcessBatch.public_spec`, `PublicRunner`, and `aio/bench_v2.py`:
      * Exact #735 repro on `dev-wired-normal-12x5` (default 58-key parity without `wiring_role_id`,
        opt-in 59-key `{direct_actuator: 21, built_in_sp: 17, outer_pi_sp: 24}` matching `observe_wired`,
        and `expose_role_to_policy.zero_()` -> 62 `unknown`),
      * Non-identity 1D and 2D `mv_perm` alignment matching `mv_mask` / `mv_write_point_pos`,
      * Zero leakage (hidden roles masked to `ROLE_UNKNOWN`, detached clones, hidden `SimState`
        scrambling invariance, zero `ProcessBatch`/`SimState`/`CompiledWiring` refs on `PublicSpec`),
      * Unwired fallback (`wiring_spec is None` -> all `ROLE_UNKNOWN`),
      * `PublicRunner` (reset + resume) and `aio/bench_v2.py` (`_rollout_wired_cascade_v2`,
        `_rollout_siso_group`) opt-in plumbing with 100% bit-exact defaults.
  - Issue #736: Per-unit horizon isolation for `StaticMPC`:
      * `effective_unit_horizons` exact match to `effective_horizon(b.select_units([i]), ...)`
        across linear, wired, mechanistic, mixed linear+mech, and single-unit warped batches,
      * Exact #736 repro (`dev-wired-normal-12x5`, unit 11, CPU, 1 thread, physical, 720 steps):
        default `horizon_mode="batch"` matches legacy (`one`: h=60/J=143.452542, `b`: h=152/J=38.348362);
        opt-in `horizon_mode="per_unit"` gives unit-isolation invariance (`b` unit 11 matches `one`
        solo with h=60, exact 5-slot act0, J=143.452542, safe=100%),
      * All-16-unit solo-vs-batch invariance on both `dev-wired-normal-12x5` and `dev-linear-12x5`,
      * Bucket lifecycle (`reset`, `resume`, `restart`, `solver_audit`, `PublicSpec` role slicing,
        zero forbidden refs, dtype preservation, invalid `horizon_mode` validation),
      * `scripts/build_dev_bench_refs.py` metadata recording (`static_mpc_horizon_mode`,
        `static_mpc_batch_mode`, per-unit `static_mpc_horizon`) without touching frozen JSON refs.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch

import hflash
from aio.bench_v2 import (
    _rollout_siso_group,
    _rollout_wired_cascade_v2,
    build_siso_1x1_units,
    build_wired_cascade_12x5_batch,
)
from aio.m4.dev_diag_720 import build_dev_diag_batch
from hflash.bench.audit import PUBLIC_STATE_FIELDS, _build_audit_linear_batch, _build_audit_mech_batch, _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import effective_horizon, effective_unit_horizons
from hflash.core.step import observe, reset
from hflash.core.types import SimState
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec, apply_permutation
from hflash.wiring import (
    ROLE_BUILT_IN_SP,
    ROLE_DIRECT_ACTUATOR,
    ROLE_NAMES,
    ROLE_OUTER_PI_SP,
    ROLE_UNKNOWN,
    ChannelWiringSpec,
    compile_wiring_recipe,
    observe_wired,
    policy_visible_wiring_role_id,
)


def _count_live_roles(role_id: torch.Tensor, mv_mask: torch.Tensor) -> dict[str, int]:
    live = mv_mask > 0.5
    return {role: int(((role_id == j) & live).sum().item()) for j, role in enumerate(ROLE_NAMES)}


# ==============================================================================
# Issue #735: Policy-Visible `wiring_role_id`
# ==============================================================================
def test_735_exact_repro_dev_wired_normal_12x5_and_unwired_fallback() -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5")
    s = reset(b)

    o_default = observe(b, s, 0, units="physical", obs_version="v3")
    o_optin = observe(b, s, 0, units="physical", obs_version="v3", include_wiring_role=True)
    w = observe_wired(b, s, 0, units="physical", obs_version="v3")
    spec_default = b.public_spec(units="physical")
    spec_optin = b.public_spec(units="physical", include_wiring_role=True)

    # Default path stays 100% bit-exact (58 keys, no wiring_role_id, PublicSpec untouched)
    assert len(o_default) == 58
    assert "wiring_role_id" not in o_default
    assert spec_default.mv_wiring_role_id is None

    # Opt-in path exposes exact policy-visible permuted int64 role tensor matching observe_wired
    assert len(o_optin) == 59
    assert "wiring_role_id" in o_optin
    assert o_optin["wiring_role_id"].dtype == torch.int64
    assert tuple(o_optin["wiring_role_id"].shape) == (16, 5)
    assert torch.equal(o_optin["wiring_role_id"], w["wiring_role_id"])
    assert spec_optin.mv_wiring_role_id is not None
    assert spec_optin.mv_wiring_role_id.dtype == torch.int64
    assert torch.equal(spec_optin.mv_wiring_role_id, w["wiring_role_id"])
    for k in o_default:
        assert torch.equal(o_default[k], o_optin[k])

    expected_exposed = {"direct_actuator": 21, "built_in_sp": 17, "outer_pi_sp": 24, "unknown": 0}
    assert _count_live_roles(o_optin["wiring_role_id"], o_optin["mv_mask"]) == expected_exposed
    assert _count_live_roles(spec_optin.mv_wiring_role_id, o_optin["mv_mask"]) == expected_exposed

    # Masking expose_role_to_policy on local diagnostic copy leaves default obs unchanged and maps opt-in to 62 unknown
    assert b.wiring_spec is not None
    b.wiring_spec.expose_role_to_policy.zero_()
    o_default_after = observe(b, s, 0, units="physical", obs_version="v3")
    o_optin_after = observe(b, s, 0, units="physical", obs_version="v3", include_wiring_role=True)
    w_after = observe_wired(b, s, 0, units="physical", obs_version="v3")
    spec_optin_after = b.public_spec(units="physical", include_wiring_role=True)

    assert o_default_after.keys() == o_default.keys()
    assert [k for k in o_default if not torch.equal(o_default[k], o_default_after[k])] == []

    expected_masked = {"direct_actuator": 0, "built_in_sp": 0, "outer_pi_sp": 0, "unknown": 62}
    assert _count_live_roles(o_optin_after["wiring_role_id"], o_optin_after["mv_mask"]) == expected_masked
    assert torch.equal(o_optin_after["wiring_role_id"], w_after["wiring_role_id"])
    assert spec_optin_after.mv_wiring_role_id is not None
    assert torch.equal(spec_optin_after.mv_wiring_role_id, w_after["wiring_role_id"])

    # Unwired batch (wiring_spec is None) returns all ROLE_UNKNOWN when include_wiring_role=True
    b_unw = _build_audit_linear_batch(n=3, ncv=4, nmv=3, seed=73501)
    s_unw = reset(b_unw)
    o_unw_def = observe(b_unw, s_unw, 0, obs_version="v3")
    o_unw_opt = observe(b_unw, s_unw, 0, obs_version="v3", include_wiring_role=True)
    sp_unw_opt = b_unw.public_spec(include_wiring_role=True)
    assert "wiring_role_id" not in o_unw_def
    assert "wiring_role_id" in o_unw_opt
    assert o_unw_opt["wiring_role_id"].dtype == torch.int64
    assert torch.equal(o_unw_opt["wiring_role_id"], torch.full((3, 3), ROLE_UNKNOWN, dtype=torch.long))
    assert sp_unw_opt.mv_wiring_role_id is not None
    assert torch.equal(sp_unw_opt.mv_wiring_role_id, o_unw_opt["wiring_role_id"])


def test_735_non_identity_mv_perm_alignment_1d_and_2d() -> None:
    base = _build_audit_linear_batch(n=2, ncv=4, nmv=4, nd=0, nq=0, nseg=1, seed=73502)
    # Disable canonical slot 3 on unit 0 so mv_mask itself differs across slots too
    base.c["mvm"][0, 3] = 0.0

    # Unit 0: [direct (exp=T), built_in (exp=T), outer_pi (exp=T), unknown (exp=T)]
    # Unit 1: [outer_pi (exp=F -> unknown), direct (exp=T), built_in (exp=F -> unknown), outer_pi (exp=T)]
    unit_specs = [
        [
            ChannelWiringSpec(mv_idx=0, physical_device_id="D0", write_tag="T0", write_unit="%", role="direct_actuator", write_offset=10.0, write_scale=1.0, expose_role_to_policy=True),
            ChannelWiringSpec(mv_idx=1, physical_device_id="D1", write_tag="T1", write_unit="%", role="built_in_sp", write_offset=20.0, write_scale=1.0, expose_role_to_policy=True),
            ChannelWiringSpec(mv_idx=2, physical_device_id="D2", write_tag="T2", write_unit="C", role="outer_pi_sp", inner_pv_idx=0, kp=0.5, ti=10.0, write_offset=30.0, write_scale=1.0, expose_role_to_policy=True),
            ChannelWiringSpec(mv_idx=3, physical_device_id="D3", write_tag="T3", write_unit="%", role="unknown", write_offset=40.0, write_scale=1.0, expose_role_to_policy=True),
        ],
        [
            ChannelWiringSpec(mv_idx=0, physical_device_id="D0", write_tag="T0", write_unit="C", role="outer_pi_sp", inner_pv_idx=0, kp=0.5, ti=10.0, write_offset=100.0, write_scale=1.0, expose_role_to_policy=False),
            ChannelWiringSpec(mv_idx=1, physical_device_id="D1", write_tag="T1", write_unit="%", role="direct_actuator", write_offset=200.0, write_scale=1.0, expose_role_to_policy=True),
            ChannelWiringSpec(mv_idx=2, physical_device_id="D2", write_tag="T2", write_unit="%", role="built_in_sp", write_offset=300.0, write_scale=1.0, expose_role_to_policy=False),
            ChannelWiringSpec(mv_idx=3, physical_device_id="D3", write_tag="T3", write_unit="C", role="outer_pi_sp", inner_pv_idx=1, kp=0.5, ti=10.0, write_offset=400.0, write_scale=1.0, expose_role_to_policy=True),
        ],
    ]
    bi = {(0, 1): "explicit_inner_pi", (1, 2): "explicit_inner_pi"}
    b_unperm = compile_wiring_recipe(base, unit_specs, builtin_regulators=bi)
    expected_canon = torch.tensor(
        [
            [ROLE_DIRECT_ACTUATOR, ROLE_BUILT_IN_SP, ROLE_OUTER_PI_SP, ROLE_UNKNOWN],
            [ROLE_UNKNOWN, ROLE_DIRECT_ACTUATOR, ROLE_UNKNOWN, ROLE_OUTER_PI_SP],
        ],
        dtype=torch.long,
    )
    assert torch.equal(b_unperm.wiring_spec.policy_visible_role_id(), expected_canon)

    # Check BOTH 1D shared permutation AND 2D per-unit permutation
    perm_1d = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    perm_2d = torch.tensor([[2, 3, 0, 1], [3, 1, 2, 0]], dtype=torch.long)

    s_unperm = reset(b_unperm, calm=True)
    o_unperm = observe(b_unperm, s_unperm, 0, units="physical", include_wiring_role=True)

    for label, mp in (("1d", perm_1d), ("2d", perm_2d)):
        b_p = b_unperm.with_wiring(b_unperm.wiring_spec.clone())
        b_p.mv_perm = mp.clone()
        s_p = reset(b_p, calm=True)
        o_p = observe(b_p, s_p, 0, units="physical", include_wiring_role=True)
        w_p = observe_wired(b_p, s_p, 0, units="physical")
        sp_p = b_p.public_spec(units="physical", include_wiring_role=True)

        assert torch.equal(o_p["wiring_role_id"], w_p["wiring_role_id"]), label
        assert sp_p.mv_wiring_role_id is not None
        assert torch.equal(sp_p.mv_wiring_role_id, o_p["wiring_role_id"]), label

        # Explicit slot-by-slot alignment against mv_mask and mv_write_point_pos
        for u_i in range(2):
            for pub_j in range(4):
                canon_j = int(mp[pub_j].item()) if mp.ndim == 1 else int(mp[u_i, pub_j].item())
                assert int(o_p["wiring_role_id"][u_i, pub_j].item()) == int(expected_canon[u_i, canon_j].item())
                assert float(o_p["mv_mask"][u_i, pub_j].item()) == float(b_unperm.c["mvm"][u_i, canon_j].item())
                assert float(o_p["mv_write_point_pos"][u_i, pub_j].item()) == pytest.approx(
                    float(o_unperm["mv_write_point_pos"][u_i, canon_j].item()), abs=1e-6
                )

        # apply_permutation helper also permutes wiring_role_id identically
        o_manual_perm = apply_permutation(o_unperm, mv_perm=mp)
        assert torch.equal(o_manual_perm["wiring_role_id"], o_p["wiring_role_id"])


def test_735_zero_leakage_mutability_isolation_and_hidden_state_invariance() -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5")
    assert b.wiring_spec is not None
    # Hide half the channels
    b.wiring_spec.expose_role_to_policy[:, ::2] = False
    s = reset(b)

    o_before = observe(b, s, 0, units="physical", include_wiring_role=True)
    sp_before = b.public_spec(units="physical", include_wiring_role=True)
    assert sp_before.mv_wiring_role_id is not None

    # PublicSpec never holds ProcessBatch, SimState, or CompiledWiring
    assert _contains_forbidden_ref(sp_before) is None
    assert not any(type(v).__name__ == "CompiledWiring" for v in vars(sp_before).values())

    # Mutating returned tensors cannot mutate internal wiring_spec
    orig_role_id = b.wiring_spec.role_id.clone()
    o_before["wiring_role_id"].fill_(99)
    sp_before.mv_wiring_role_id.fill_(88)
    assert torch.equal(b.wiring_spec.role_id, orig_role_id)

    # Hidden channels ALWAYS stay ROLE_UNKNOWN even if underlying raw role_id or PID kp/ti change
    o_ref = observe(b, s, 0, units="physical", include_wiring_role=True)
    b_mut = b.with_wiring(b.wiring_spec.clone())
    assert b_mut.wiring_spec is not None
    hidden_mask = ~b_mut.wiring_spec.expose_role_to_policy
    b_mut.wiring_spec.role_id = torch.where(
        hidden_mask, torch.full_like(b_mut.wiring_spec.role_id, ROLE_OUTER_PI_SP), b_mut.wiring_spec.role_id
    )
    b_mut.wiring_spec.kp = b_mut.wiring_spec.kp * 3.5 + 1.25
    b_mut.wiring_spec.ti = b_mut.wiring_spec.ti * 2.0 + 5.0
    o_mut = observe(b_mut, s, 0, units="physical", include_wiring_role=True)
    sp_mut = b_mut.public_spec(units="physical", include_wiring_role=True)
    assert torch.equal(o_ref["wiring_role_id"], o_mut["wiring_role_id"])
    assert sp_mut.mv_wiring_role_id is not None
    assert torch.equal(o_ref["wiring_role_id"], sp_mut.mv_wiring_role_id)

    # Hidden SimState scrambling invariance with include_wiring_role=True (Gate 3 parity)
    b_lin = _build_audit_linear_batch(n=3, ncv=4, nmv=2, seed=73503)
    st_ref = reset(b_lin)
    gen = torch.Generator(device="cpu").manual_seed(735)
    scr_fields: dict[str, Any] = {}
    for f in dataclasses.fields(SimState):
        val = getattr(st_ref, f.name)
        if val is None or f.name in PUBLIC_STATE_FIELDS:
            scr_fields[f.name] = val.clone() if isinstance(val, torch.Tensor) else val
        elif val.dtype == torch.bool:
            scr_fields[f.name] = ~val
        elif val.is_floating_point():
            scr_fields[f.name] = val + torch.randn(val.shape, generator=gen, dtype=val.dtype) * 2.5
        else:
            scr_fields[f.name] = val + 5
    st_scr = SimState(**scr_fields)
    oa = observe(b_lin, st_ref, 0, units="physical", include_wiring_role=True)
    ob = observe(b_lin, st_scr, 0, units="physical", include_wiring_role=True)
    assert oa.keys() == ob.keys() and all(torch.equal(oa[k], ob[k]) for k in oa)

    # PublicSpec equality / hash contracts
    sp_a = b.public_spec(units="physical")
    sp_b = b.public_spec(units="physical")
    assert sp_a == sp_b and hash(sp_a) == hash(sp_b)
    sp_r1 = b.public_spec(units="physical", include_wiring_role=True)
    sp_r2 = b.public_spec(units="physical", include_wiring_role=True)
    assert sp_r1 == sp_r2 and sp_r1 != sp_a
    with pytest.raises(TypeError):
        hash(sp_r1)


def test_735_public_runner_and_bench_v2_plumbing() -> None:
    class _RoleSpyController:
        PRIVILEGED = False

        def __init__(self) -> None:
            self.reset_specs: list[PublicSpec] = []
            self.resume_specs: list[PublicSpec] = []
            self.obs_has_role: list[bool] = []
            self.obs_roles: list[torch.Tensor] = []

        def reset(self, spec: PublicSpec) -> None:
            self.reset_specs.append(spec)

        def resume(self, spec: PublicSpec) -> None:
            self.resume_specs.append(spec)

        def act(self, obs: dict[str, Any]) -> torch.Tensor:
            has_r = "wiring_role_id" in obs
            self.obs_has_role.append(has_r)
            if has_r:
                self.obs_roles.append(obs["wiring_role_id"].clone())
            return torch.zeros_like(obs["mv_pos"])

    # 1. PublicRunner default vs opt-in on dev-wired-normal-12x5 (2-window reset + resume)
    b = build_dev_diag_batch("dev-wired-normal-12x5").select_units([0, 3, 11])
    exp_roles = policy_visible_wiring_role_id(b)

    spy_def = _RoleSpyController()
    r_def = PublicRunner(units="physical").run([b, b], spy_def, steps=6)
    assert r_def.task_audit is not None and r_def.task_audit["include_wiring_role"] is False
    assert spy_def.reset_specs[0].mv_wiring_role_id is None
    assert spy_def.resume_specs[0].mv_wiring_role_id is None
    assert all(not x for x in spy_def.obs_has_role)

    spy_opt = _RoleSpyController()
    r_opt = PublicRunner(units="physical", include_wiring_role=True).run([b, b], spy_opt, steps=6)
    assert r_opt.task_audit is not None and r_opt.task_audit["include_wiring_role"] is True
    assert spy_opt.reset_specs[0].mv_wiring_role_id is not None
    assert spy_opt.resume_specs[0].mv_wiring_role_id is not None
    assert torch.equal(spy_opt.reset_specs[0].mv_wiring_role_id, exp_roles)
    assert torch.equal(spy_opt.resume_specs[0].mv_wiring_role_id, exp_roles)
    assert len(spy_opt.obs_roles) == 12 and all(torch.equal(r, exp_roles) for r in spy_opt.obs_roles)
    assert torch.equal(r_def.unit_losses, r_opt.unit_losses)

    # 2. aio/bench_v2.py::_rollout_wired_cascade_v2 default vs opt-in
    wb, _ = build_wired_cascade_12x5_batch(n_units=4, steps=16, device="cpu")
    exp_wb_roles = policy_visible_wiring_role_id(wb)

    spy_v2_def = _RoleSpyController()
    res_v2_def = _rollout_wired_cascade_v2(wb, spy_v2_def, mode="public", steps=8)
    assert spy_v2_def.reset_specs[0].mv_wiring_role_id is None
    assert all(not x for x in spy_v2_def.obs_has_role)

    spy_v2_opt = _RoleSpyController()
    res_v2_opt = _rollout_wired_cascade_v2(wb, spy_v2_opt, mode="public", steps=8, include_wiring_role=True)
    assert spy_v2_opt.reset_specs[0].mv_wiring_role_id is not None
    assert torch.equal(spy_v2_opt.reset_specs[0].mv_wiring_role_id, exp_wb_roles)
    assert len(spy_v2_opt.obs_roles) == 8 and all(torch.equal(r, exp_wb_roles) for r in spy_v2_opt.obs_roles)
    assert res_v2_def["losses"] == res_v2_opt["losses"]

    # 3. aio/bench_v2.py::_rollout_siso_group wired category opt-in
    siso_groups, _ = build_siso_1x1_units(steps=16, n_per_cat=1, device="cpu")
    wired_siso_grp = next(g for g in siso_groups if g.batch.wiring_spec is not None)
    spy_siso_def = _RoleSpyController()
    l_s_def, _ = _rollout_siso_group(wired_siso_grp, spy_siso_def, mode="public", steps=6)
    assert spy_siso_def.reset_specs[0].mv_wiring_role_id is None
    assert all(not x for x in spy_siso_def.obs_has_role)

    spy_siso_opt = _RoleSpyController()
    l_s_opt, _ = _rollout_siso_group(
        wired_siso_grp, spy_siso_opt, mode="public", steps=6, include_wiring_role=True
    )
    assert spy_siso_opt.reset_specs[0].mv_wiring_role_id is not None
    assert torch.equal(spy_siso_opt.reset_specs[0].mv_wiring_role_id, policy_visible_wiring_role_id(wired_siso_grp.batch))
    assert len(spy_siso_opt.obs_roles) == 6
    assert l_s_def == l_s_opt


# ==============================================================================
# Issue #736: Per-Unit Horizon Isolation for StaticMPC
# ==============================================================================
def test_736_effective_unit_horizons_matches_solo_across_batch_types() -> None:
    # 1. dev-wired-normal-12x5 exact expected vector
    b_w = build_dev_diag_batch("dev-wired-normal-12x5")
    uh_w = effective_unit_horizons(b_w, 60)
    assert uh_w == [88, 108, 60, 60, 101, 120, 152, 106, 60, 152, 116, 60, 60, 108, 72, 60]
    assert uh_w == [effective_horizon(b_w.select_units([i]), 60) for i in range(b_w.n)]

    # 2. dev-linear-12x5
    b_l = build_dev_diag_batch("dev-linear-12x5")
    uh_l = effective_unit_horizons(b_l, 60)
    assert uh_l == [effective_horizon(b_l.select_units([i]), 60) for i in range(b_l.n)]
    assert len(set(uh_l)) > 1

    # 3. Single-unit warp isolation: one warped peer must NOT double dead-time horizon for non-warped unit
    b_warp = _build_audit_linear_batch(n=2, ncv=2, nmv=2, nd=0, nq=0, nseg=1, dmax=128, seed=73601)
    # Give both units identical dead time 30, but only unit 1 has warp > 0
    dead_a, dead_b, dead_s = b_warp.lay["dead"]
    b_warp.P[:, :, dead_a:dead_b] = 30.0
    b_warp.c["warp"] = torch.tensor([0.0, 1.0], dtype=b_warp.dtype)
    assert effective_horizon(b_warp, 60) == 84  # batch-wide phi_min=0.5 -> ceil(30/0.5)+24 = 84
    assert effective_unit_horizons(b_warp, 60) == [60, 84]
    assert effective_unit_horizons(b_warp, 60) == [effective_horizon(b_warp.select_units([i]), 60) for i in range(2)]

    # 4. Mechanistic batch AND mixed linear + mechanistic batch
    b_mech = _build_audit_mech_batch("qtank", n=2)
    b_mech.mech_groups[0].din[0] = 5
    b_mech.mech_groups[0].din[1] = 50
    b_mech.dmax = 128
    assert effective_unit_horizons(b_mech, 40) == [effective_horizon(b_mech.select_units([i]), 40) for i in range(2)]
    assert effective_unit_horizons(b_mech, 40) == [40, 74]

    b_lin_pad = _build_audit_linear_batch(n=1, ncv=b_mech.ncv, nmv=b_mech.nmv, nd=0, nq=0, nseg=1, dmax=128, seed=73602)
    b_lin_pad.start["mx"] = torch.zeros(1, 1, dtype=b_lin_pad.dtype)
    da, db, _ = b_lin_pad.lay["dead"]
    b_lin_pad.P[:, :, da:db] = 45.0
    b_mixed = PR.concat_batches([b_mech, b_lin_pad])
    assert effective_unit_horizons(b_mixed, 40) == [effective_horizon(b_mixed.select_units([i]), 40) for i in range(3)]
    assert effective_unit_horizons(b_mixed, 40) == [40, 74, 69]


def test_736_exact_repro_unit11_720_steps_and_backward_parity() -> None:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b = build_dev_diag_batch("dev-wired-normal-12x5")
        one = b.select_units([11])
        kw = dict(steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx")

        # 1. Legacy default horizon_mode="batch" stays 100% bit-exact
        ctl_one_def = StaticMPC.from_batch(one, horizon=60, auto_horizon=True, **kw)
        ctl_batch_def = StaticMPC.from_batch(b, horizon=60, auto_horizon=True, **kw)
        assert ctl_one_def.horizon == 60
        assert ctl_one_def.horizon_mode == "batch"
        assert ctl_one_def.unit_horizons == (60,)
        assert ctl_batch_def.horizon == 152
        assert ctl_batch_def.horizon_mode == "batch"
        assert ctl_batch_def.unit_horizons == (152,) * 16

        ctl_one_def.reset(one.public_spec(units="physical"))
        a0_one = ctl_one_def.act(observe(one, reset(one), 0, units="physical"))[0]
        ctl_batch_def.reset(b.public_spec(units="physical"))
        a0_batch_def = ctl_batch_def.act(observe(b, reset(b), 0, units="physical"))[11]
        assert float(a0_one[0]) == pytest.approx(0.234569, abs=1e-5)
        assert float(a0_batch_def[0]) == pytest.approx(-0.049000, abs=1e-5)

        r_one_def = PublicRunner(units="physical").run([one], ctl_one_def, steps=720)
        r_batch_def = PublicRunner(units="physical").run([b], ctl_batch_def, steps=720)
        assert float(r_one_def.unit_losses[0]) == pytest.approx(143.452542, abs=1e-4)
        assert r_one_def.safe_pct == 100.0
        assert float(r_batch_def.unit_losses[11]) == pytest.approx(38.348362, abs=1e-4)
        assert r_batch_def.safe_pct == 100.0

        # 2. New horizon_mode="per_unit" achieves exact unit-isolation invariance for unit 11!
        ctl_batch_pu = StaticMPC.from_batch(b, horizon=60, auto_horizon=True, horizon_mode="per_unit", **kw)
        assert ctl_batch_pu.horizon_mode == "per_unit"
        assert ctl_batch_pu.unit_horizons == (88, 108, 60, 60, 101, 120, 152, 106, 60, 152, 116, 60, 60, 108, 72, 60)
        assert ctl_batch_pu.unit_horizons[11] == 60
        assert ctl_batch_pu.horizon == 152
        assert _contains_forbidden_ref(ctl_batch_pu) is None

        ctl_batch_pu.reset(b.public_spec(units="physical"))
        a0_batch_pu = ctl_batch_pu.act(observe(b, reset(b), 0, units="physical"))[11]
        assert torch.equal(a0_batch_pu, a0_one)

        r_batch_pu = PublicRunner(units="physical").run([b], ctl_batch_pu, steps=720)
        assert float(r_batch_pu.unit_losses[11]) == pytest.approx(float(r_one_def.unit_losses[0]), abs=1e-9)
        assert float(r_batch_pu.unit_losses[11]) == pytest.approx(143.452542, abs=1e-4)
        assert r_batch_pu.safe_pct == 100.0

        # Hold remains invariant across solo & batch
        r_hold_one = PublicRunner(units="physical").run([one], Hold(), steps=720)
        r_hold_batch = PublicRunner(units="physical").run([b], Hold(), steps=720)
        assert float(r_hold_one.unit_losses[0]) == pytest.approx(39.225353, abs=1e-4)
        assert float(r_hold_batch.unit_losses[11]) == pytest.approx(float(r_hold_one.unit_losses[0]), abs=1e-9)
    finally:
        torch.set_num_threads(prev_threads)


@pytest.mark.parametrize("suite_name", ["dev-wired-normal-12x5", "dev-linear-12x5"])
def test_736_all_16_units_solo_vs_per_unit_batch_invariance(suite_name: str) -> None:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b = build_dev_diag_batch(suite_name)
        kw = dict(steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx")
        steps = 80

        ctl_pu = StaticMPC.from_batch(b, horizon=60, auto_horizon=True, horizon_mode="per_unit", **kw)
        assert ctl_pu.horizon_mode == "per_unit"
        assert list(ctl_pu.unit_horizons) == effective_unit_horizons(b, 60)

        # Check tick-0 action bit-exactness across all 16 units
        ctl_pu.reset(b.public_spec(units="physical"))
        a0_all = ctl_pu.act(observe(b, reset(b), 0, units="physical"))

        r_all = PublicRunner(units="physical").run([b], ctl_pu, steps=steps)
        assert r_all.solver_audit is not None
        assert r_all.solver_audit["unit_steps"] == b.n * steps
        assert len(r_all.solver_audit["per_unit_unconverged"]) == b.n

        for u in range(b.n):
            one = b.select_units([u])
            ctl_1 = StaticMPC.from_batch(one, horizon=60, auto_horizon=True, horizon_mode="per_unit", **kw)
            assert ctl_1.unit_horizons == (ctl_pu.unit_horizons[u],)
            ctl_1.reset(one.public_spec(units="physical"))
            a0_1 = ctl_1.act(observe(one, reset(one), 0, units="physical"))[0]
            assert torch.equal(a0_all[u], a0_1), f"{suite_name} unit {u} tick-0 mismatch"

            r_1 = PublicRunner(units="physical").run([one], ctl_1, steps=steps)
            assert float(r_all.unit_losses[u]) == pytest.approx(float(r_1.unit_losses[0]), rel=1e-5, abs=1e-4), (
                f"{suite_name} unit {u}: batch={float(r_all.unit_losses[u])} vs solo={float(r_1.unit_losses[0])}"
            )
    finally:
        torch.set_num_threads(prev_threads)


def test_736_bucket_lifecycle_reset_resume_restart_spec_slicing_and_validation() -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5").select_units([0, 1, 11, 6])
    # Distinct horizons: [88, 108, 60, 152] -> 4 buckets
    ctl = StaticMPC.from_batch(b, horizon=60, auto_horizon=True, horizon_mode="per_unit")
    assert ctl.unit_horizons == (88, 108, 60, 152)
    assert ctl._buckets is not None and len(ctl._buckets) == 4

    # Validation on bad horizon_mode
    with pytest.raises(ValueError, match="horizon_mode"):
        StaticMPC.from_batch(b, horizon=60, horizon_mode="unknown")  # type: ignore[arg-type]

    # auto_horizon=False with horizon_mode="per_unit" uses single-bucket fast path cleanly
    ctl_fixed = StaticMPC.from_batch(b, horizon=48, auto_horizon=False, horizon_mode="per_unit")
    assert ctl_fixed.horizon == 48
    assert ctl_fixed.horizon_mode == "per_unit"
    assert ctl_fixed.unit_horizons == (48, 48, 48, 48)
    assert ctl_fixed._buckets is None

    # PublicSpec slicing with include_wiring_role=True across buckets + reset + resume + restart
    spec_role = b.public_spec(units="physical", include_wiring_role=True)
    assert spec_role.mv_wiring_role_id is not None
    ctl.reset(spec_role)
    for idxs, _, sub_ctl in ctl._buckets:
        assert sub_ctl._spec is not None and sub_ctl._spec.mv_wiring_role_id is not None
        assert torch.equal(sub_ctl._spec.mv_wiring_role_id, spec_role.mv_wiring_role_id[idxs])

    # Run 2 windows through PublicRunner with include_wiring_role=True (exercises reset, resume, act, solver_audit)
    res_2w = PublicRunner(units="physical", include_wiring_role=True).run([b, b], ctl, steps=12)
    assert res_2w.window_losses.shape == (2, 4)
    assert torch.isfinite(res_2w.unit_losses).all()

    # Exercise restart on a subset of units across different buckets
    ctl.restart(torch.tensor([True, False, True, False]))
    obs0 = observe(b, reset(b), 0, units="physical", include_wiring_role=True)
    act_after_restart = ctl.act(obs0)
    assert act_after_restart.shape == (4, b.nmv)
    assert act_after_restart.dtype == obs0["mv_pos"].dtype
    assert act_after_restart.device == obs0["mv_pos"].device
    assert torch.isfinite(act_after_restart).all()

    # Preserve float64 dtype through multi-bucket dispatch
    b64 = b.to(dtype=torch.float64)
    ctl64 = StaticMPC.from_batch(b64, horizon=60, auto_horizon=True, horizon_mode="per_unit")
    ctl64.reset(b64.public_spec(units="physical"))
    a64 = ctl64.act(observe(b64, reset(b64), 0, units="physical"))
    assert a64.dtype == torch.float64 and a64.shape == (4, b64.nmv)


def test_736_build_dev_bench_refs_records_horizon_metadata() -> None:
    import scripts.build_dev_bench_refs as ref_builder

    b = build_dev_diag_batch("dev-wired-normal-12x5").select_units([11, 6])
    expected_hs = effective_unit_horizons(b, 60)
    assert expected_hs == [60, 152]

    ctx_key = "test_736_unit_meta"
    ref_builder._SHARED_CTX[ctx_key] = dict(batch=b, unpaired=False)
    try:
        results: dict[tuple[int, str], dict[str, Any]] = {}
        for u in range(b.n):
            for cand in ("hold", "static_mpc"):
                rec = ref_builder._run_unit_job((ctx_key, u, cand, 8))
                results[(u, cand)] = rec
        assert results[(0, "static_mpc")]["static_mpc_horizon"] == 60
        assert results[(1, "static_mpc")]["static_mpc_horizon"] == 152
        assert results[(0, "static_mpc")]["static_mpc_horizon_mode"] == "per_unit"

        entry = ref_builder._assemble_single_suite_ref(
            suite_name="dev-wired-normal-12x5-test",
            batch=b,
            steps=8,
            cands=["hold", "static_mpc"],
            results=results,
        )
        assert entry["static_mpc_horizon_mode"] == "per_unit"
        assert entry["static_mpc_batch_mode"] == "per_unit_select"
        assert entry["static_mpc_horizon"] == [60, 152]
    finally:
        ref_builder._SHARED_CTX.pop(ctx_key, None)


def test_735_736_hflash_conform_all_7_gates_pass() -> None:
    gates = hflash.conform(steps=16)
    assert len(gates) == 7
    assert all(g.passed for g in gates), [(g.name, g.passed, g.detail) for g in gates]
