"""Regression & unit tests for Issue #737: wired engineering-unit consistency in `apply_affine_unit_transform`.

Verifies:
  1. Exact `#737` repro on `dev-wired-normal-12x5`:
       - `mv_actual` vs `mv_achieved` on `mv_ach_known`: 50/50 -> 50/50
       - `mv_write_point_sp_readback` vs `mv_write_point_pos` on `mv_sp_readback_known`: 33/33 -> 33/33
       - `mv_sp_readback` vs `mv_achieved` on `mv_sp_readback_known`: 33/33 -> 33/33
     plus zero-mask preservation on unknown SP readback slots and inactive MV slots,
     and support for `observe_wired`, `obs_version="v1"`, NumPy arrays, and 1D unbatched slices.
  2. Multi-step non-zero lag / delayed readback (`k > 0`, `sp != readback`):
       - Exact physical difference scaling (`mv_scale` for same-dim actuator/built-in SP,
         `cv_scale` for outer-PI SP PV-unit write points)
       - Exact cross-tick continuity for `mv_prev_sp_readback` and `mv_prev_achieved`
       - Exact round-trip invertibility (`x -> y -> x`).
  3. Exact 58-key equivalence against `hflash.core.step._apply_phys_map_to_obs` and
     `hflash.wiring.compute_wired_public_obs_fields` on a permuted mixed mechanistic plant
     (`header6`) with distinct CV/PV vs downstream-valve `phys_map`, plus CV-only transforms
     and explicit `outer_sp_scale`/`outer_sp_offset`/`outer_sp_mask` overrides.
  4. All wiring roles (`direct_actuator`, `built_in_sp`, `outer_pi_sp`, `unknown` with
     `actuator_pos` readback) and unwired batches (with/without `rb_mode`).
  5. Exact wired gauge invariance of `extract_m6_clean_v2_step_features`, `extract_m6_step_features`
     (`m2_legacy`), and multi-step `AIOM6PublicController` on `dev-wired-normal-12x5`.
  6. Unwired Probe A bit-exact preservation (`scripts/eval_invariance_adaptation.py`).
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m6 import (
    AIOM6PublicController,
    M6Config,
    M6Policy,
    extract_m6_clean_v2_step_features,
    extract_m6_step_features,
)
from aio.m6.gauge_aug import apply_affine_unit_transform
from hflash.bench.audit import _build_audit_linear_batch
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    ROLE_OUTER_PI_SP,
    ChannelWiringSpec,
    compile_wiring_recipe,
    observe_wired,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order
from scripts.eval_invariance_adaptation import evaluate_invariance_adaptation


def _perm_mv(t: torch.Tensor, mv_perm: torch.Tensor | None) -> torch.Tensor:
    if mv_perm is None:
        return t
    mp = mv_perm.to(device=t.device, dtype=torch.long)
    return t.index_select(-1, mp) if mp.ndim == 1 else torch.gather(t, -1, mp)


# ==============================================================================
# 1. Exact Issue #737 Repro on `dev-wired-normal-12x5`
# ==============================================================================
def test_issue_737_exact_repro_dev_wired_normal_12x5() -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5")
    st0 = reset(b)
    x = observe(b, st0, 0, units="physical", obs_version="v3")
    y = apply_affine_unit_transform(
        x, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0
    )

    expected_counts = (
        ("mv_actual", "mv_achieved", "mv_ach_known", 50),
        ("mv_write_point_sp_readback", "mv_write_point_pos", "mv_sp_readback_known", 33),
        ("mv_sp_readback", "mv_achieved", "mv_sp_readback_known", 33),
    )
    for a, c, mask, exp_n in expected_counts:
        live = (x[mask] > 0.5) & (x["mv_mask"] > 0.5)
        assert int(live.sum().item()) == exp_n
        eq_before = int(torch.isclose(x[a][live].double(), x[c][live].double(), atol=1e-5).sum().item())
        eq_after = int(torch.isclose(y[a][live].double(), y[c][live].double(), atol=1e-5).sum().item())
        assert eq_before == exp_n, f"Pre-transform mismatch on {a} vs {c}: {eq_before}/{exp_n}"
        assert eq_after == exp_n, f"Post-transform mismatch on {a} vs {c}: {eq_after}/{exp_n}"

    # Spot-check exact affine values across all three roles:
    # - Direct actuator (unit 0, slot 0): downstream valve units (10*v + 20)
    v_dir = float(x["mv_achieved"][0, 0].double().item())
    assert float(y["mv_actual"][0, 0].item()) == pytest.approx(10.0 * v_dir + 20.0, abs=1e-6)
    assert float(y["mv_achieved"][0, 0].item()) == pytest.approx(10.0 * v_dir + 20.0, abs=1e-6)
    assert float(y["mv_pos"][0, 0].item()) == pytest.approx(10.0 * v_dir + 20.0, abs=1e-6)
    # - Built-in SP (unit 1, slot 0): MV / native-SP units (10*v + 20)
    v_bi = float(x["mv_sp_readback"][1, 0].double().item())
    for k in ("mv_achieved", "mv_actual", "mv_sp_readback", "mv_write_point_pos", "mv_write_point_sp_readback"):
        assert float(y[k][1, 0].item()) == pytest.approx(10.0 * v_bi + 20.0, abs=1e-6)
    # - Outer-PI SP known (unit 2, slot 0): SP & write-point in PV/CV units (1.8*v + 273.15),
    #   downstream valve `mv_pos` in valve units (10*u + 20)!
    v_op_sp = float(x["mv_sp_readback"][2, 0].double().item())
    v_op_u = float(x["mv_pos"][2, 0].double().item())
    for k in ("mv_achieved", "mv_actual", "mv_sp_readback", "mv_write_point_pos", "mv_write_point_sp_readback"):
        assert float(y[k][2, 0].item()) == pytest.approx(1.8 * v_op_sp + 273.15, abs=1e-6)
    assert float(y["mv_pos"][2, 0].item()) == pytest.approx(10.0 * v_op_u + 20.0, abs=1e-6)
    # - Outer-PI SP readback-absent (unit 3, slot 4: rb_mode=none, ach_known=0, sp_rb_known=0):
    #   fallback `mv_achieved`/`mv_actual` == `mv_pos` in valve units; `mv_write_point_pos` in PV units;
    #   `mv_sp_readback` & `mv_write_point_sp_readback` stay strictly 0.0!
    v_op_m_u = float(x["mv_pos"][3, 4].double().item())
    v_op_m_wp = float(x["mv_write_point_pos"][3, 4].double().item())
    assert float(y["mv_pos"][3, 4].item()) == pytest.approx(10.0 * v_op_m_u + 20.0, abs=1e-6)
    assert float(y["mv_achieved"][3, 4].item()) == pytest.approx(10.0 * v_op_m_u + 20.0, abs=1e-6)
    assert float(y["mv_actual"][3, 4].item()) == pytest.approx(10.0 * v_op_m_u + 20.0, abs=1e-6)
    assert float(y["mv_write_point_pos"][3, 4].item()) == pytest.approx(1.8 * v_op_m_wp + 273.15, abs=1e-6)
    assert float(y["mv_sp_readback"][3, 4].item()) == 0.0
    assert float(y["mv_write_point_sp_readback"][3, 4].item()) == 0.0

    # Strictly preserve 0.0 on all unknown SP readback slots, all k=0 prev SP slots, and all inactive MV slots
    unk_sp = x["mv_sp_readback_known"] <= 0.5
    assert bool((y["mv_sp_readback"][unk_sp] == 0.0).all().item())
    assert bool((y["mv_write_point_sp_readback"][unk_sp] == 0.0).all().item())
    assert bool((y["mv_prev_sp_readback"] == 0.0).all().item())
    inact = x["mv_mask"] <= 0.5
    for k in (
        "mv_pos",
        "mv_prev_pos",
        "mv_lo",
        "mv_hi",
        "mv_slew",
        "mv_slew_nom",
        "mv_achieved",
        "mv_prev_achieved",
        "mv_actual",
        "mv_sp_readback",
        "mv_prev_sp_readback",
        "mv_write_point_pos",
        "mv_write_point_prev_pos",
        "mv_write_point_lo",
        "mv_write_point_hi",
        "mv_write_point_slew",
        "mv_write_point_slew_nom",
        "mv_write_point_achieved",
        "mv_write_point_prev_achieved",
        "mv_write_point_sp_readback",
    ):
        assert bool((y[k][inact] == 0.0).all().item()), f"Inactive slot corrupted on {k}"

    # Verify observe_wired, obs_version='v1' (mv_actual without mv_achieved), NumPy & 1D unbatched slices
    xw = observe_wired(b, st0, 0, units="physical", obs_version="v3")
    yw = apply_affine_unit_transform(xw, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    assert torch.equal(yw["mv_actual"], yw["mv_achieved"])
    assert torch.equal(yw["mv_write_point_sp_readback"], y["mv_write_point_sp_readback"])

    xv1 = observe(b, st0, 0, units="physical", obs_version="v1")
    assert "mv_achieved" not in xv1 and "mv_actual" in xv1
    yv1 = apply_affine_unit_transform(xv1, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    assert torch.allclose(yv1["mv_actual"].double(), y["mv_actual"].double(), atol=1e-5)

    x_np_1d = {k: (v[2].cpu().numpy() if isinstance(v, torch.Tensor) and v.ndim >= 1 else v) for k, v in x.items()}
    y_np_1d = apply_affine_unit_transform(x_np_1d, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    for k in ("mv_actual", "mv_achieved", "mv_sp_readback", "mv_write_point_pos", "mv_write_point_sp_readback"):
        assert np.allclose(y_np_1d[k], y[k][2].cpu().numpy(), atol=1e-11), f"NumPy 1D mismatch on {k}"


# ==============================================================================
# 2. Delayed Readback (`k > 0`, `sp != readback`), `mv_prev_sp_readback`, Round-Trip
# ==============================================================================
def test_delayed_readback_physical_difference_and_prev_sp_continuity() -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5")
    st = reset(b, calm=True)
    a_cv, b_cv = 1.8, 273.15
    a_mv, b_mv = 10.0, 20.0

    w = b.wiring_spec
    assert w is not None
    role_p = _perm_mv(w.role_id, b.mv_perm)
    pv_p = _perm_mv(w.inner_pv_idx, b.mv_perm)

    prev_y: dict[str, torch.Tensor] | None = None
    nonzero_act_diffs = 0
    nonzero_bi_sp_diffs = 0
    nonzero_op_sp_diffs = 0

    for k in range(6):
        x = observe(b, st, k, units="physical", obs_version="v3")
        x64 = {kk: (vv.double() if isinstance(vv, torch.Tensor) and vv.is_floating_point() else vv) for kk, vv in x.items()}
        y64 = apply_affine_unit_transform(x64, cv_scale=a_cv, cv_offset=b_cv, mv_scale=a_mv, mv_offset=b_mv)

        # Exact alias parity on ALL slots
        assert torch.equal(y64["mv_actual"], y64["mv_achieved"])
        spk = (x["mv_sp_readback_known"] > 0.5) & (x["mv_mask"] > 0.5)
        assert torch.allclose(y64["mv_sp_readback"][spk], y64["mv_achieved"][spk], atol=1e-11)

        # Cross-tick prev readback continuity
        if prev_y is not None:
            pspk = (x["mv_prev_sp_readback_known"] > 0.5) & (x["mv_mask"] > 0.5)
            assert int(pspk.sum().item()) > 0
            assert torch.allclose(y64["mv_prev_sp_readback"][pspk], prev_y["mv_sp_readback"][pspk], atol=1e-11)
            assert bool((y64["mv_prev_sp_readback"][~pspk] == 0.0).all().item())
            pak = (x["mv_prev_ach_known"] > 0.5) & (x["mv_mask"] > 0.5)
            assert torch.allclose(y64["mv_prev_achieved"][pak], prev_y["mv_achieved"][pak], atol=1e-11)

        # Exact physical difference scaling where SP != readback or pos != achieved
        sd = (x["mv_ach_same_dim"] > 0.5) & (x["mv_mask"] > 0.5)
        ak = (x["mv_ach_known"] > 0.5) & (x["mv_mask"] > 0.5)
        same_ak = sd & ak
        diff_act_x = x64["mv_pos"][same_ak] - x64["mv_achieved"][same_ak]
        diff_act_y = y64["mv_pos"][same_ak] - y64["mv_achieved"][same_ak]
        nonzero_act_diffs += int((diff_act_x.abs() > 1e-4).sum().item())
        assert torch.allclose(diff_act_y, a_mv * diff_act_x, atol=1e-10)

        # Built-in SP: (wp_pos - wp_sp_rb) scales by mv_scale
        bi_spk = sd & spk
        diff_bi_x = x64["mv_write_point_pos"][bi_spk] - x64["mv_write_point_sp_readback"][bi_spk]
        diff_bi_y = y64["mv_write_point_pos"][bi_spk] - y64["mv_write_point_sp_readback"][bi_spk]
        nonzero_bi_sp_diffs += int((diff_bi_x.abs() > 1e-4).sum().item())
        assert torch.allclose(diff_bi_y, a_mv * diff_bi_x, atol=1e-10)

        # Outer-PI SP: (wp_pos - wp_sp_rb) and (wp_pos - inner_pv) scale by cv_scale
        op_spk = (~sd) & spk
        diff_op_x = x64["mv_write_point_pos"][op_spk] - x64["mv_write_point_sp_readback"][op_spk]
        diff_op_y = y64["mv_write_point_pos"][op_spk] - y64["mv_write_point_sp_readback"][op_spk]
        nonzero_op_sp_diffs += int((diff_op_x.abs() > 1e-4).sum().item())
        assert torch.allclose(diff_op_y, a_cv * diff_op_x, atol=1e-10)

        # Inner-loop tracking error (outer_pi_sp write_point_pos - inner PV cv_value) scales by exact cv_scale
        rp = b.row_perm
        for u in range(b.n):
            inv_rp = (
                {int(c): pub for pub, c in enumerate((rp[u] if rp.ndim == 2 else rp).tolist())}
                if rp is not None
                else None
            )
            for j in range(b.nmv):
                if float(x["mv_mask"][u, j].item()) > 0.5 and int(role_p[u, j].item()) == ROLE_OUTER_PI_SP:
                    pv_c = int(pv_p[u, j].item())
                    pv_pub = inv_rp[pv_c] if inv_rp is not None else pv_c
                    if float(x["cv_known"][u, pv_pub].item()) > 0.5:
                        err_x = float((x64["mv_write_point_pos"][u, j] - x64["cv_value"][u, pv_pub]).item())
                        err_y = float((y64["mv_write_point_pos"][u, j] - y64["cv_value"][u, pv_pub]).item())
                        assert err_y == pytest.approx(a_cv * err_x, abs=1e-10)

        # Exact round-trip invertibility on every tensor key
        x_rt = apply_affine_unit_transform(
            y64,
            cv_scale=1.0 / a_cv,
            cv_offset=-b_cv / a_cv,
            mv_scale=1.0 / a_mv,
            mv_offset=-b_mv / a_mv,
        )
        for key, val in x64.items():
            if isinstance(val, torch.Tensor):
                assert torch.allclose(x_rt[key].double(), val.double(), atol=1e-10), f"Round-trip mismatch on {key} at k={k}"

        prev_y = y64
        act = torch.full((b.n, b.nmv), 0.25 if (k % 2 == 0) else -0.20, dtype=b.dtype)
        st, _ = step(b, st, act, k, calm=True, unpermute=True)

    # Confirm the test actually exercised non-zero delayed / lagged differences on all branches
    assert nonzero_act_diffs > 0
    assert nonzero_bi_sp_diffs > 0
    assert nonzero_op_sp_diffs > 0


# ==============================================================================
# 3. Exact 58-Key Equivalence with `hflash._apply_phys_map_to_obs` on Outer-PI SP
# ==============================================================================
def test_outer_pi_sp_exact_equivalence_with_hflash_phys_map() -> None:
    header_plant = build_compositional_plant("header", 6, "ring")
    b_hdr_raw = build_mech(
        2,
        plants=[header_plant],
        seed=7711,
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=True,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=True,
    )
    wo = compile_work_order(
        b_hdr_raw,
        WorkOrderRecipe(
            wiring_modes=("mixed",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0, 1),
            auth_event_prob=0.0,
            plan_steps=32,
        ),
        seed=7712,
        calm_reset=True,
    )
    b0 = wo.batch
    assert b0.wiring_spec is not None and b0.meta.get("phys_map") is not None

    for a_cv, b_cv, a_mv, b_mv in (
        (1.8, 273.15, 10.0, 20.0),
        (1.8, 273.15, 1.0, 0.0),  # CV-only (default mv_scale/offset): outer_pi_sp MUST still transform!
    ):
        b1 = b0.select_units(torch.arange(b0.n, dtype=torch.long))
        pm0 = b0.meta["phys_map"]
        b1.meta = dict(b1.meta)
        b1.meta["phys_map"] = {
            "cv_scale": pm0["cv_scale"] * a_cv,
            "cv_offset": pm0["cv_offset"] * a_cv + b_cv,
            "mv_scale": pm0["mv_scale"] * a_mv,
            "mv_offset": pm0["mv_offset"] * a_mv + b_mv,
        }
        w0 = b0.wiring_spec
        is_outer = w0.role_id == ROLE_OUTER_PI_SP
        sc_w = torch.where(is_outer, torch.full_like(w0.write_scale, a_cv), torch.full_like(w0.write_scale, a_mv))
        off_w = torch.where(is_outer, torch.full_like(w0.write_offset, b_cv), torch.full_like(w0.write_offset, b_mv))
        w1 = copy.copy(w0)
        w1.write_scale = w0.write_scale * sc_w
        w1.write_offset = w0.write_offset * sc_w + off_w
        w1.sp_lo = torch.where(w0.has_sp_lo, w0.sp_lo * sc_w + off_w, w0.sp_lo)
        w1.sp_hi = torch.where(w0.has_sp_hi, w0.sp_hi * sc_w + off_w, w0.sp_hi)
        b1.wiring_spec = w1

        st0 = wo.initial_state.clone()
        st1 = wo.initial_state.clone()
        for k in range(6):
            obs0 = observe(b0, st0, k, units="physical", obs_version="v3")
            obs1_gt = observe(b1, st1, k, units="physical", obs_version="v3")
            obs1_aug = apply_affine_unit_transform(
                obs0, cv_scale=a_cv, cv_offset=b_cv, mv_scale=a_mv, mv_offset=b_mv
            )
            assert set(obs1_gt.keys()) == set(obs1_aug.keys())
            for key, v_gt in obs1_gt.items():
                v_aug = obs1_aug[key]
                if isinstance(v_gt, torch.Tensor):
                    assert torch.allclose(v_aug.double(), v_gt.double(), rtol=1e-5, atol=1e-3), (
                        f"Mismatch vs hflash phys_map on {key} at k={k} ({a_cv},{b_cv},{a_mv},{b_mv})"
                    )
            act = torch.full((b0.n, b0.nmv), 0.15 if (k % 2 == 0) else -0.10, dtype=b0.dtype)
            st0, _ = step(b0, st0, act, k, calm=True, unpermute=True)
            st1, _ = step(b1, st1, act, k, calm=True, unpermute=True)

    # Explicit outer_sp_scale / outer_sp_offset / outer_sp_mask override
    obs0 = observe(b0, wo.initial_state, 0, units="physical", obs_version="v3")
    outer_pub = _perm_mv(b0.wiring_spec.role_id == ROLE_OUTER_PI_SP, b0.mv_perm)
    obs_custom = apply_affine_unit_transform(
        obs0,
        cv_scale=1.8,
        cv_offset=273.15,
        mv_scale=10.0,
        mv_offset=20.0,
        outer_sp_scale=3.0,
        outer_sp_offset=50.0,
        outer_sp_mask=outer_pub,
    )
    sp_live = outer_pub & (obs0["mv_sp_readback_known"] > 0.5)
    assert int(sp_live.sum().item()) > 0
    assert torch.allclose(
        obs_custom["mv_write_point_pos"][outer_pub],
        obs0["mv_write_point_pos"][outer_pub].double() * 3.0 + 50.0,
        atol=1e-10,
    )
    assert torch.allclose(
        obs_custom["mv_sp_readback"][sp_live],
        obs0["mv_sp_readback"][sp_live].double() * 3.0 + 50.0,
        atol=1e-10,
    )
    assert torch.allclose(obs_custom["mv_achieved"][sp_live], obs_custom["mv_sp_readback"][sp_live], atol=1e-10)
    assert torch.allclose(obs_custom["mv_actual"], obs_custom["mv_achieved"], atol=1e-10)


# ==============================================================================
# 4. All Roles (`direct`, `built_in_sp`, `outer_pi_sp`, `unknown`) & Unwired
# ==============================================================================
def test_unknown_role_and_unwired_batches_unit_consistency() -> None:
    # A) Role `unknown` with `actuator_pos` readback has same_dim=0, ach_known=1, sp_rb_known=0:
    #    MUST transform with downstream valve (mv_scale, mv_offset), NOT outer-PI PV units!
    b_raw = _build_audit_linear_batch(n=2, ncv=2, nmv=2, nd=0, nq=0, nseg=1, seed=7371)
    b_unk = compile_wiring_recipe(
        b_raw,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="v_unk",
                write_tag="v0.CMD",
                write_unit="%",
                role="unknown",
                readback_source="actuator_pos",
            ),
            ChannelWiringSpec(
                mv_idx=1,
                physical_device_id="p_sp",
                write_tag="p1.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=1,
                kp=0.3,
                ti=20.0,
                readback_source="sp_readback",
            ),
        ],
    )
    st_u = reset(b_unk, calm=True)
    obs_u = observe(b_unk, st_u, 0, units="physical", obs_version="v3")
    y_u = apply_affine_unit_transform(obs_u, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    # Channel 0 (unknown + actuator_pos): downstream valve units (10*v + 20)
    assert torch.allclose(y_u["mv_achieved"][:, 0], obs_u["mv_achieved"][:, 0].double() * 10.0 + 20.0, atol=1e-10)
    assert torch.allclose(y_u["mv_write_point_pos"][:, 0], obs_u["mv_write_point_pos"][:, 0].double() * 10.0 + 20.0, atol=1e-10)
    assert bool((y_u["mv_sp_readback"][:, 0] == 0.0).all().item())
    # Channel 1 (outer_pi_sp + sp_readback): PV units (1.8*v + 273.15) on SP/write-point, valve units on mv_pos
    assert torch.allclose(y_u["mv_pos"][:, 1], obs_u["mv_pos"][:, 1].double() * 10.0 + 20.0, atol=1e-10)
    assert torch.allclose(y_u["mv_achieved"][:, 1], obs_u["mv_achieved"][:, 1].double() * 1.8 + 273.15, atol=1e-10)
    assert torch.allclose(y_u["mv_sp_readback"][:, 1], y_u["mv_achieved"][:, 1], atol=1e-10)
    assert torch.allclose(y_u["mv_write_point_sp_readback"][:, 1], y_u["mv_write_point_pos"][:, 1], atol=1e-10)

    # B) Unwired batch with independent `rb_mode` (like Probe A) vs plain unwired batch
    b_unw = PR.build(2, seed=7372, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0, permute_slots=True)
    b_unw.c["rb_mode"] = torch.zeros((2, 3), dtype=torch.long)
    b_unw.c["rb_delay"] = torch.ones((2, 3), dtype=torch.long)
    obs_unw = observe(b_unw, reset(b_unw, calm=True), 0, units="physical", obs_version="v3")
    y_unw = apply_affine_unit_transform(obs_unw, cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0)
    assert torch.equal(y_unw["mv_actual"], y_unw["mv_achieved"])
    assert y_unw["mv_pos"].dtype == torch.float64

    # Pure scale on unwired keeps fp32; CV-only on unwired leaves MV tensors untouched
    y_unw_sc = apply_affine_unit_transform(obs_unw, cv_scale=10.0, cv_offset=0.0, mv_scale=4.0, mv_offset=0.0)
    assert y_unw_sc["mv_pos"].dtype == torch.float32
    assert torch.equal(y_unw_sc["mv_actual"], y_unw_sc["mv_achieved"])
    y_unw_cv = apply_affine_unit_transform(obs_unw, cv_scale=1.8, cv_offset=273.15, mv_scale=1.0, mv_offset=0.0)
    assert y_unw_cv["mv_pos"] is obs_unw["mv_pos"]
    assert y_unw_cv["mv_actual"] is obs_unw["mv_actual"]


# ==============================================================================
# 5. Wired `clean_v2` & `m2_legacy` Feature & Controller Gauge Invariance
# ==============================================================================
@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
@pytest.mark.parametrize("mv_scale,mv_offset", [(10.0, 20.0), (1.0, 0.0)])
def test_wired_clean_v2_and_m2_legacy_gauge_invariance(
    obs_version: str, action_space: str, mv_scale: float, mv_offset: float
) -> None:
    b = build_dev_diag_batch("dev-wired-normal-12x5")
    torch.manual_seed(737)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        temp_window=16,
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
        selective_graph=(obs_version == "clean_v2"),
    )
    pol = M6Policy(cfg).eval()
    ctl_a = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_b = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_a.reset(b.public_spec(units="physical", unpaired=False))
    ctl_b.reset(b.public_spec(units="physical", unpaired=False))

    st_a = reset(b, calm=True)
    st_b = st_a.clone()
    tr_a = None
    tr_b = None
    for k in range(6):
        oa = observe(b, st_a, k, units="physical", obs_version="v3")
        ob_raw = observe(b, st_b, k, units="physical", obs_version="v3")
        ob64 = {kk: (vv.double() if isinstance(vv, torch.Tensor) and vv.is_floating_point() else vv) for kk, vv in ob_raw.items()}
        ob = apply_affine_unit_transform(
            ob64, cv_scale=1.8, cv_offset=273.15, mv_scale=mv_scale, mv_offset=mv_offset
        )

        # Direct feature extractor parity (clean_v2 / m2_legacy)
        if obs_version == "clean_v2":
            cv_a, mv_a, pr_a, cm_a, mm_a, s_a, d_a, tr_a = extract_m6_clean_v2_step_features(
                oa, tr_a, units="physical", action_space=action_space, dtype=torch.float32
            )
            cv_b, mv_b, pr_b, cm_b, mm_b, s_b, d_b, tr_b = extract_m6_clean_v2_step_features(
                ob, tr_b, units="physical", action_space=action_space, dtype=torch.float32
            )
        else:
            cv_a, mv_a, pr_a, cm_a, mm_a, s_a, d_a, tr_a = extract_m6_step_features(
                oa, tr_a, units="physical", obs_version="m2_legacy", action_space=action_space, dtype=torch.float32
            )
            cv_b, mv_b, pr_b, cm_b, mm_b, s_b, d_b, tr_b = extract_m6_step_features(
                ob, tr_b, units="physical", obs_version="m2_legacy", action_space=action_space, dtype=torch.float32
            )
        assert float((cv_b - cv_a).abs().max().item()) < 1e-5, f"CV feature drift at k={k}"
        assert float((mv_b - mv_a).abs().max().item()) < 1e-5, f"MV feature drift at k={k}"
        assert torch.equal(pr_a, pr_b) and torch.equal(cm_a, cm_b) and torch.equal(mm_a, mm_b)
        assert torch.equal(s_a, s_b) and torch.equal(d_a, d_b)

        # Full closed-loop controller parity
        act_a = ctl_a.act(oa)
        act_b = ctl_b.act(ob).to(act_a.dtype)
        assert float((act_b - act_a).abs().max().item()) < 1e-5, f"Action drift at k={k}"
        st_a, _ = step(b, st_a, act_a, k, calm=True, unpermute=True)
        st_b, _ = step(b, st_b, act_b, k, calm=True, unpermute=True)


# ==============================================================================
# 6. Unwired Probe A Bit-Exact Preservation
# ==============================================================================
def test_unwired_probe_a_bit_exact_preserved() -> None:
    rep_h = evaluate_invariance_adaptation(Hold(), steps=24, n_units=1, pre_steps=16, device="cpu")
    aff_h = rep_h["probe_a_invariance"]["variants"]["unit_affine"]
    assert aff_h["bench_score"] == pytest.approx(0.0, abs=1e-6)
    assert aff_h["abs_score_drift"] == pytest.approx(0.0, abs=1e-6)
    assert aff_h["du_phys_rel_diff_pct"] == pytest.approx(0.0, abs=1e-6)

    for obs_version, action_space in (("m2_legacy", "slew_v1"), ("clean_v2", "box_v2")):
        torch.manual_seed(705)
        cfg = M6Config(
            size="custom",
            d_ch=64,
            d_edge=32,
            n_layers=2,
            n_heads=2,
            d_ff=128,
            max_lag=16,
            temp_window=16,
            obs_version=obs_version,
            action_space=action_space,
            edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
            selective_graph=(obs_version == "clean_v2"),
        )
        pol = M6Policy(cfg).eval()
        rep = evaluate_invariance_adaptation(pol, steps=24, n_units=1, pre_steps=16, device="cpu")
        aff = rep["probe_a_invariance"]["variants"]["unit_affine"]
        assert aff["abs_score_drift"] < 1e-4, f"Probe A unit_affine score drift on {obs_version}: {aff}"
        assert aff["du_phys_rel_diff_pct"] < 1e-3, f"Probe A unit_affine du drift on {obs_version}: {aff}"
