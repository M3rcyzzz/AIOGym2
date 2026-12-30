"""Regression & conformance tests for GitHub Issue #742.

Issue #742: Distinguishing display range vs real operator-declared hard process limits on
tracked (and zone) CVs via opt-in `include_cv_limit_semantics: bool = False`.

Covers:
  - 100% bit-exact backward compatibility by default across `observe`, `observe_wired`,
    `PublicRunner`, `PrivilegedRunner`, and `obs_version` in {"v1", "v2", "v3"}.
  - Exact Issue #742 repro (`standard_v2`, seed=924300000, k=414, i=19, j=3, plus full 720-tick
    Hold audit verifying 48,673 tracked row-ticks / 2,594 legacy display-range crossings -> 0
    crossings with `cv_lo_is_process_limit == 1` or `cv_hi_is_process_limit == 1` and `viol == 0`).
  - One-sided & two-sided zone CVs (`boundary_park`), measured DV rows, and inactive/blind slots.
  - Mechanistic plants with `preserve_track_limits=False` vs `preserve_track_limits=True` covering
    all four tracked-CV limit combinations (two-sided, upper-only, lower-only, display-only),
    plus zone CVs, non-identity 2D `row_perm`, `freeze_pack`/`thaw_pack`, and exact parity with
    `linear_kernel.py` `viol` enforcement.
  - Protocol helpers (`build_obs` Torch & NumPy, `apply_permutation` 1D & 2D) and unit/gauge
    transform invariance (`apply_affine_unit_transform`, `apply_gauge_to_obs`).
  - Zero leakage & strict causality (Gate-3 hidden `SimState` scrambling + future-segment mutation).
  - `PublicRunner` (single & multi-window resume), `PrivilegedRunner`, and wired composition
    (`include_wiring_role=True` + `include_cv_limit_semantics=True`).
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m6.gauge_aug import apply_affine_unit_transform, apply_gauge_to_obs, make_constant_gauge
from hflash.bench.audit import PUBLIC_STATE_FIELDS, _build_audit_linear_batch
from hflash.bench.pack import freeze_pack, thaw_pack
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.core.step import observe, reset, step
from hflash.core.types import SimState
from hflash.plants.compositional_mech import _build_header_buffer_net
from hflash.plants.mech_builder import build_mech
from hflash.plants.prior import build, next_window
from hflash.protocol.obs import apply_permutation, build_obs
from hflash.wiring import observe_wired


def test_742_exact_repro_standard_v2_k414_and_720_steps() -> None:
    """Exact #742 repro: default parity + opt-in identifies display range vs hard limits across 720 ticks."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b = build(32, seed=924300000, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=False)
        s = reset(b, cold_start_prev_u="current")

        tot_trk_active = 0
        cross_legacy_trk = 0
        cross_legacy_units: set[int] = set()
        cross_proc_trk = 0
        cross_proc_all = 0
        saw_k414 = False

        for k in range(720):
            o_def = observe(b, s, k, units="physical")
            o_opt = observe(b, s, k, units="physical", include_cv_limit_semantics=True)

            # Bit-exact backward compatibility by default
            assert "cv_lo_is_process_limit" not in o_def
            assert "cv_hi_is_process_limit" not in o_def
            assert len(o_def) == 34
            assert len(o_opt) == 36
            assert set(o_opt.keys()) == set(o_def.keys()) | {
                "cv_lo_is_process_limit",
                "cv_hi_is_process_limit",
            }
            assert o_opt["cv_lo_is_process_limit"].dtype == torch.float32
            assert o_opt["cv_hi_is_process_limit"].dtype == torch.float32
            assert tuple(o_opt["cv_lo_is_process_limit"].shape) == (32, 12)
            assert tuple(o_opt["cv_hi_is_process_limit"].shape) == (32, 12)
            for key in o_def:
                assert torch.equal(o_def[key], o_opt[key]), f"Key {key} drifted at k={k}"

            # Tracked CVs in standard_v2 have no hard process limits; zone CVs match cv_*_active;
            # DV and inactive slots are always 0.0.
            trk = o_opt["cv_is_tracked"] > 0.5
            zon = o_opt["cv_is_zone"] > 0.5
            dvr = o_opt["cv_is_dv"] > 0.5
            inactive = o_opt["cv_mask"] <= 0.5
            lo_proc = o_opt["cv_lo_is_process_limit"]
            hi_proc = o_opt["cv_hi_is_process_limit"]
            assert bool((lo_proc[trk] == 0.0).all().item())
            assert bool((hi_proc[trk] == 0.0).all().item())
            assert torch.equal(lo_proc[zon], o_opt["cv_lo_active"][zon])
            assert torch.equal(hi_proc[zon], o_opt["cv_hi_active"][zon])
            assert bool((lo_proc[dvr | inactive] == 0.0).all().item())
            assert bool((hi_proc[dvr | inactive] == 0.0).all().item())

            s_next, r = step(b, s, torch.zeros_like(s.u), k)

            if k == 414:
                i, j = 19, 3
                saw_k414 = True
                assert float(o_def["cv_is_tracked"][i, j]) == 1.0
                assert float(o_def["cv_lo_active"][i, j]) == 1.0
                assert float(o_def["cv_hi_active"][i, j]) == 1.0
                assert float(o_def["cv_lo"][i, j]) == pytest.approx(-0.044925, abs=1e-5)
                assert float(o_def["cv_hi"][i, j]) == pytest.approx(1.084048, abs=1e-5)
                assert float(o_def["cv_value"][i, j]) == pytest.approx(-0.563237, abs=1e-5)
                assert float(o_def["cv_tol"][i, j]) == pytest.approx(0.024394, abs=1e-5)
                assert float(s_next.yt[i, j]) == pytest.approx(-0.644682, abs=1e-5)
                assert float(r.viol[i, j]) == 0.0
                assert float(s_next.lo[i, :, j].max()) == -1e6
                assert float(s_next.hi[i, :, j].min()) == 1e6
                # Opt-in cleanly distinguishes display range from real process limit
                assert float(o_opt["cv_lo_is_process_limit"][i, j]) == 0.0
                assert float(o_opt["cv_hi_is_process_limit"][i, j]) == 0.0

            alive = ~(s_next.fail | s_next.tripped)
            scored = (k >= b.k_first) & alive
            lo_act = o_opt["cv_lo_active"] > 0.5
            hi_act = o_opt["cv_hi_active"] > 0.5
            lo_p = lo_proc > 0.5
            hi_p = hi_proc > 0.5
            tol = o_opt["cv_tol"]
            yt = s_next.yt
            cross_lo = yt < (o_opt["cv_lo"] - 0.01 * tol)
            cross_hi = yt > (o_opt["cv_hi"] + 0.01 * tol)

            m_leg = scored[:, None] & trk & lo_act & hi_act
            tot_trk_active += int(m_leg.sum().item())
            m_leg_cross = m_leg & (cross_lo | cross_hi) & (r.viol == 0)
            cross_legacy_trk += int(m_leg_cross.sum().item())
            for u_i in m_leg_cross.any(dim=1).nonzero(as_tuple=False).flatten().tolist():
                cross_legacy_units.add(u_i)

            m_proc_trk = scored[:, None] & trk & ((lo_p & cross_lo) | (hi_p & cross_hi)) & (r.viol == 0)
            cross_proc_trk += int(m_proc_trk.sum().item())

            m_proc_all = scored[:, None] & ((lo_p & cross_lo) | (hi_p & cross_hi)) & (r.viol == 0)
            cross_proc_all += int(m_proc_all.sum().item())

            s = s_next

        assert saw_k414
        assert tot_trk_active == 48673
        assert cross_legacy_trk == 2594
        assert len(cross_legacy_units) == 4
        assert cross_proc_trk == 0
        assert cross_proc_all == 0
    finally:
        torch.set_num_threads(prev_threads)


def test_742_one_sided_and_two_sided_zone_cv_limits_with_perm_and_blind() -> None:
    """One-sided & two-sided zone limits in `boundary_park` map identically under row_perm and blind."""
    for permute_slots in (False, True):
        for blind in (False, True):
            b = build(
                16,
                seed=74201,
                dims=(12, 5, 2, 2),
                family="boundary_park",
                permute_slots=permute_slots,
                blind=blind,
            )
            s = reset(b)
            saw_one_sided_lo = False
            saw_one_sided_hi = False
            saw_two_sided_zone = False
            for units in ("normalized", "physical"):
                o = observe(b, s, 0, units=units, include_cv_limit_semantics=True)
                t0 = b.task(b.seg_at(0), 0)
                prc = (b.c["prc"] > 0) & ((b.c["trk"] > 0) | (b.c["zon"] > 0))
                rowm = b.c["rowm"] * (1.0 - b.c["dvr"]) if blind else b.c["rowm"]
                exp_lo = (prc & (t0["lo"] > -5e5) & (rowm > 0.5)).to(o["cv_value"].dtype)
                exp_hi = (prc & (t0["hi"] < 5e5) & (rowm > 0.5)).to(o["cv_value"].dtype)
                if b.row_perm is not None:
                    exp_lo = torch.gather(exp_lo, 1, b.row_perm)
                    exp_hi = torch.gather(exp_hi, 1, b.row_perm)

                assert torch.equal(o["cv_lo_is_process_limit"], exp_lo)
                assert torch.equal(o["cv_hi_is_process_limit"], exp_hi)

                trk = o["cv_is_tracked"] > 0.5
                zon = o["cv_is_zone"] > 0.5
                dvr = o["cv_is_dv"] > 0.5
                inactive = o["cv_mask"] <= 0.5
                assert bool((o["cv_lo_is_process_limit"][trk] == 0.0).all().item())
                assert bool((o["cv_hi_is_process_limit"][trk] == 0.0).all().item())
                assert torch.equal(o["cv_lo_is_process_limit"][zon], o["cv_lo_active"][zon])
                assert torch.equal(o["cv_hi_is_process_limit"][zon], o["cv_hi_active"][zon])
                assert bool((o["cv_lo_is_process_limit"][dvr | inactive] == 0.0).all().item())
                assert bool((o["cv_hi_is_process_limit"][dvr | inactive] == 0.0).all().item())

                lo_z = o["cv_lo_is_process_limit"][zon] > 0.5
                hi_z = o["cv_hi_is_process_limit"][zon] > 0.5
                if bool((lo_z & ~hi_z).any().item()):
                    saw_one_sided_lo = True
                if bool((~lo_z & hi_z).any().item()):
                    saw_one_sided_hi = True
                if bool((lo_z & hi_z).any().item()):
                    saw_two_sided_zone = True

            assert saw_one_sided_lo or saw_one_sided_hi, "Expected one-sided zone CVs in boundary_park"
            assert saw_two_sided_zone or (saw_one_sided_lo and saw_one_sided_hi)


def test_742_mechanistic_preserve_track_limits_one_sided_two_sided_perm_and_viol(tmp_path: Path) -> None:
    """Mechanistic plant with all 4 tracked-CV limit modes, non-identity row_perm, thaw, and exact viol parity."""
    # Customize header_buffer_net(4, "line") (9 MVs -> 9 tracked CVs + 1 measured DV `P_feed`)
    # so tracked CVs cover all 4 combinations:
    #   P_hdr   (tracked): two-sided  lo=1.4,  hi=6.4   -> (1, 1)
    #   L_tk_1  (tracked): upper-only lo=-inf, hi=80.0  -> (0, 1)
    #   L_tk_2  (tracked): lower-only lo=20.0, hi=+inf  -> (1, 0)
    #   L_tk_3  (tracked): neither    lo=-inf, hi=+inf  -> (0, 0)
    #   L_tk_4  (tracked): two-sided  lo=20.0, hi=80.0  -> (1, 1)
    #   F_out_1 (tracked): upper-only lo=-inf, hi=3.8   -> (0, 1)
    #   F_out_2 (tracked): lower-only lo=0.35, hi=+inf  -> (1, 0)
    #   F_out_3 (tracked): neither    lo=-inf, hi=+inf  -> (0, 0)
    #   F_out_4 (tracked): two-sided  lo=0.35, hi=3.8   -> (1, 1)
    p = _build_header_buffer_net(4, "line")
    expected_trk_sem: dict[str, tuple[float, float, float, float]] = {
        # name: (exp_lo_proc, exp_hi_proc, exp_phys_cv_lo, exp_phys_cv_hi)
        "P_hdr": (1.0, 1.0, 1.4, 6.4),
        "L_tk_1": (0.0, 1.0, 8.0, 80.0),
        "L_tk_2": (1.0, 0.0, 20.0, 92.0),
        "L_tk_3": (0.0, 0.0, 8.0, 92.0),
        "L_tk_4": (1.0, 1.0, 20.0, 80.0),
        "F_out_1": (0.0, 1.0, 0.2, 3.8),
        "F_out_2": (1.0, 0.0, 0.35, 4.5),
        "F_out_3": (0.0, 0.0, 0.2, 4.5),
        "F_out_4": (1.0, 1.0, 0.35, 3.8),
    }
    for o in p.ys:
        nm = o["name"]
        if nm == "L_tk_1":
            o["lo"], o["hi"] = -math.inf, 80.0
        elif nm == "L_tk_2":
            o["lo"], o["hi"] = 20.0, math.inf
        elif nm == "L_tk_3":
            o["lo"], o["hi"] = -math.inf, math.inf
        elif nm == "F_out_1":
            o["lo"], o["hi"] = -math.inf, 3.8
        elif nm == "F_out_2":
            o["lo"], o["hi"] = 0.35, math.inf
        elif nm == "F_out_3":
            o["lo"], o["hi"] = -math.inf, math.inf

    # 1. preserve_track_limits=False: ALL tracked CVs report (0, 0) and display ranges.
    b_no_ptl = build_mech(
        3,
        seed=742,
        plants=[p],
        dims="compact",
        permute_slots=False,
        include_contrib=False,
        fast_train=True,
        preserve_track_limits=False,
    )
    st_no = reset(b_no_ptl, calm=True)
    o_no_def = observe(b_no_ptl, st_no, 0, units="physical")
    o_no_opt = observe(b_no_ptl, st_no, 0, units="physical", include_cv_limit_semantics=True)
    assert "cv_lo_is_process_limit" not in o_no_def
    for ep in range(3):
        sp = b_no_ptl.public_spec(units="physical", episode=ep)
        for name in expected_trk_sem:
            idx = sp.row_names.index(name)
            assert float(o_no_opt["cv_is_tracked"][ep, idx]) == 1.0
            assert float(o_no_opt["cv_lo_active"][ep, idx]) == 1.0
            assert float(o_no_opt["cv_hi_active"][ep, idx]) == 1.0
            assert float(o_no_opt["cv_lo_is_process_limit"][ep, idx]) == 0.0
            assert float(o_no_opt["cv_hi_is_process_limit"][ep, idx]) == 0.0
        if "P_feed" in sp.row_names:
            idx_dv = sp.row_names.index("P_feed")
            assert float(o_no_opt["cv_is_dv"][ep, idx_dv]) == 1.0
            assert float(o_no_opt["cv_lo_is_process_limit"][ep, idx_dv]) == 0.0
            assert float(o_no_opt["cv_hi_is_process_limit"][ep, idx_dv]) == 0.0

    # 2. preserve_track_limits=True with BOTH permute_slots=False and non-identity 2D row_perm (permute_slots=True)
    for permute_slots in (False, True):
        b_ptl = build_mech(
            3,
            seed=742,
            plants=[p],
            dims="compact",
            permute_slots=permute_slots,
            include_contrib=False,
            fast_train=True,
            preserve_track_limits=True,
        )
        if permute_slots:
            assert b_ptl.row_perm is not None and b_ptl.row_perm.ndim == 2
            ident = torch.arange(b_ptl.ncv)[None, :].expand_as(b_ptl.row_perm)
            assert not torch.equal(b_ptl.row_perm, ident), "Expected non-identity 2D row_perm"

        st_ptl = reset(b_ptl, calm=True)
        o_phys = observe(b_ptl, st_ptl, 0, units="physical", include_cv_limit_semantics=True)
        o_norm = observe(b_ptl, st_ptl, 0, units="normalized", include_cv_limit_semantics=True)
        # Unitless masks must be identical in physical and normalized units!
        assert torch.equal(o_phys["cv_lo_is_process_limit"], o_norm["cv_lo_is_process_limit"])
        assert torch.equal(o_phys["cv_hi_is_process_limit"], o_norm["cv_hi_is_process_limit"])

        for ep in range(3):
            sp = b_ptl.public_spec(units="physical", episode=ep)
            for name, (lo_p, hi_p, phys_lo, phys_hi) in expected_trk_sem.items():
                idx = sp.row_names.index(name)
                assert float(o_phys["cv_is_tracked"][ep, idx]) == 1.0
                # Legacy cv_lo_active / cv_hi_active stay 1.0 for backward compatibility
                assert float(o_phys["cv_lo_active"][ep, idx]) == 1.0
                assert float(o_phys["cv_hi_active"][ep, idx]) == 1.0
                # Opt-in semantics match exact per-side real limits vs display range
                assert float(o_phys["cv_lo_is_process_limit"][ep, idx]) == lo_p, f"{name} lo (perm={permute_slots})"
                assert float(o_phys["cv_hi_is_process_limit"][ep, idx]) == hi_p, f"{name} hi (perm={permute_slots})"
                # Real process limit side carries true limit; display-only side carries display range
                assert float(o_phys["cv_lo"][ep, idx]) == pytest.approx(phys_lo, abs=1e-4)
                assert float(o_phys["cv_hi"][ep, idx]) == pytest.approx(phys_hi, abs=1e-4)
            if "P_feed" in sp.row_names:
                idx_dv = sp.row_names.index("P_feed")
                assert float(o_phys["cv_is_dv"][ep, idx_dv]) == 1.0
                assert float(o_phys["cv_lo_is_process_limit"][ep, idx_dv]) == 0.0
                assert float(o_phys["cv_hi_is_process_limit"][ep, idx_dv]) == 0.0

        # Also verify freeze_pack / thaw_pack preserves cv_*_is_process_limit bit-for-bit
        if permute_slots:
            fp = tmp_path / "mech_ptl_perm.npz"
            freeze_pack(b_ptl, fp)
            (b_th,), _ = thaw_pack(fp, plant_registry={p.name: p})
            o_th = observe(b_th, reset(b_th, calm=True), 0, units="physical", include_cv_limit_semantics=True)
            assert torch.equal(o_th["cv_lo_is_process_limit"], o_phys["cv_lo_is_process_limit"])
            assert torch.equal(o_th["cv_hi_is_process_limit"], o_phys["cv_hi_is_process_limit"])

    # 3. Verify exact alignment with linear_kernel.py `viol` enforcement on tracked CVs:
    #    Push P_hdr > 6.4 (enforced hi -> viol > 0), L_tk_1 < 15.0 (display-only lo -> viol == 0),
    #    L_tk_2 > 85.0 (display-only hi -> viol == 0), L_tk_2 < 15.0 (enforced lo -> viol > 0),
    #    L_tk_1 > 85.0 (enforced hi -> viol > 0), L_tk_3 > 85.0 & < 15.0 (display-only both -> viol == 0).
    b_unp = build_mech(
        2,
        seed=742,
        plants=[p],
        dims="compact",
        permute_slots=False,
        include_contrib=False,
        fast_train=True,
        preserve_track_limits=True,
    )
    st_v = reset(b_unp, calm=True)
    # State order of _build_header_buffer_net(4, "line"): [P_hdr, L_tk_1, L_tk_2, L_tk_3, L_tk_4]
    # Ep 0: push P_hdr=6.75 (>6.4 real hi), L_tk_1=12.0 (<20 but lo is display-only!), L_tk_2=86.0 (>80 but hi is display-only!), L_tk_3=86.0 (display-only!)
    st_v.mx[0, 0] = 6.75
    st_v.mx[0, 1] = 12.0
    st_v.mx[0, 2] = 86.0
    st_v.mx[0, 3] = 86.0
    # Ep 1: push L_tk_1=86.0 (>80 real hi!), L_tk_2=14.0 (<20 real lo!), L_tk_3=12.0 (display-only!)
    st_v.mx[1, 0] = 4.0
    st_v.mx[1, 1] = 86.0
    st_v.mx[1, 2] = 14.0
    st_v.mx[1, 3] = 12.0

    o_v = observe(b_unp, st_v, 0, units="physical", include_cv_limit_semantics=True)
    _, out_v = step(b_unp, st_v, torch.zeros_like(st_v.u), 0, calm=True)

    sp0 = b_unp.public_spec(units="physical", episode=0)
    sp1 = b_unp.public_spec(units="physical", episode=1)

    # Ep 0 checks
    r_p0 = sp0.row_names.index("P_hdr")
    r_10 = sp0.row_names.index("L_tk_1")
    r_20 = sp0.row_names.index("L_tk_2")
    r_30 = sp0.row_names.index("L_tk_3")
    assert float(o_v["cv_hi_is_process_limit"][0, r_p0]) == 1.0 and float(out_v.viol[0, r_p0]) > 0.0
    assert float(o_v["cv_lo_is_process_limit"][0, r_10]) == 0.0 and float(out_v.viol[0, r_10]) == 0.0
    assert float(o_v["cv_hi_is_process_limit"][0, r_20]) == 0.0 and float(out_v.viol[0, r_20]) == 0.0
    assert float(o_v["cv_hi_is_process_limit"][0, r_30]) == 0.0 and float(out_v.viol[0, r_30]) == 0.0

    # Ep 1 checks
    r_11 = sp1.row_names.index("L_tk_1")
    r_21 = sp1.row_names.index("L_tk_2")
    r_31 = sp1.row_names.index("L_tk_3")
    assert float(o_v["cv_hi_is_process_limit"][1, r_11]) == 1.0 and float(out_v.viol[1, r_11]) > 0.0
    assert float(o_v["cv_lo_is_process_limit"][1, r_21]) == 1.0 and float(out_v.viol[1, r_21]) > 0.0
    assert float(o_v["cv_lo_is_process_limit"][1, r_31]) == 0.0 and float(out_v.viol[1, r_31]) == 0.0


def test_742_protocol_versions_permutation_numpy_and_gauge_aug_invariance() -> None:
    """Verify obs_version v1/v2/v3, NumPy & Torch build_obs, 1D/2D apply_permutation, and gauge_aug invariance."""
    b = _build_audit_linear_batch(n=4, nseg=2, seed=9001)
    s = reset(b)

    for ver, base_n in (("v1", 26), ("v2", 28), ("v3", 34)):
        o_def = observe(b, s, 0, obs_version=ver)
        o_opt = observe(b, s, 0, obs_version=ver, include_cv_limit_semantics=True)
        assert len(o_def) == base_n
        assert "cv_lo_is_process_limit" not in o_def and "cv_hi_is_process_limit" not in o_def
        assert len(o_opt) == base_n + 2
        assert "cv_lo_is_process_limit" in o_opt and "cv_hi_is_process_limit" in o_opt
        for k in o_def:
            assert torch.equal(o_def[k], o_opt[k])

    # Explicit 1D & 2D apply_permutation on Torch and NumPy observations + cv_mask <= 0.5 zeroing
    B, ncv, nmv = 2, 4, 2
    y_np = np.zeros((B, ncv), dtype=np.float32)
    u_np = np.zeros((B, nmv), dtype=np.float32)
    mask_np = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]], dtype=np.float32)
    lo_p_np = np.array([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    hi_p_np = np.array([[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]], dtype=np.float32)

    obs_np = build_obs(
        y=y_np,
        prev_y=y_np,
        target=y_np,
        prev_target=y_np,
        lo=y_np,
        hi=y_np + 1.0,
        scale=np.ones_like(y_np),
        cv_mask=mask_np,
        cv_is_tracked=mask_np,
        cv_is_zone=np.zeros_like(y_np),
        cv_is_dv=np.zeros_like(y_np),
        cv_known=mask_np,
        cv_age=np.zeros_like(y_np),
        cv_priority=mask_np,
        cv_lo_is_process_limit=lo_p_np,
        cv_hi_is_process_limit=hi_p_np,
        u=u_np,
        prev_u=u_np,
        u_lo=u_np,
        u_hi=u_np + 1.0,
        slew=np.full_like(u_np, 0.1),
        mv_mask=np.ones_like(u_np),
        pairing=np.ones((B, ncv, nmv), dtype=np.float32),
        gain_sign=np.ones_like(u_np),
        dt=np.ones((B,), dtype=np.float32),
        units="physical",
    )
    # Masked slots (cv_mask <= 0.5) must be forced to 0.0 even when raw input was 1.0
    assert np.array_equal(obs_np["cv_lo_is_process_limit"], np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float32))
    assert np.array_equal(obs_np["cv_hi_is_process_limit"], np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32))

    p1d = np.array([2, 0, 3, 1], dtype=np.int64)
    p2d = np.array([[2, 0, 3, 1], [3, 1, 0, 2]], dtype=np.int64)
    obs_np_1d = apply_permutation(obs_np, row_perm=p1d)
    obs_np_2d = apply_permutation(obs_np, row_perm=p2d)
    assert np.array_equal(obs_np_1d["cv_lo_is_process_limit"], obs_np["cv_lo_is_process_limit"][:, p1d])
    assert np.array_equal(obs_np_1d["cv_hi_is_process_limit"], obs_np["cv_hi_is_process_limit"][:, p1d])
    assert np.array_equal(
        obs_np_2d["cv_lo_is_process_limit"],
        np.take_along_axis(obs_np["cv_lo_is_process_limit"], p2d, axis=-1),
    )
    assert np.array_equal(
        obs_np_2d["cv_hi_is_process_limit"],
        np.take_along_axis(obs_np["cv_hi_is_process_limit"], p2d, axis=-1),
    )

    # Same 1D/2D check for PyTorch tensors + affine unit transform & gauge_aug passthrough invariance
    obs_pt = observe(b, s, 0, units="physical", include_cv_limit_semantics=True)
    r1d_t = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    r2d_t = torch.tensor([[3, 1, 0, 2], [2, 3, 1, 0], [1, 0, 3, 2], [0, 2, 1, 3]], dtype=torch.long)
    pt_1d = apply_permutation(obs_pt, row_perm=r1d_t)
    pt_2d = apply_permutation(obs_pt, row_perm=r2d_t)
    assert torch.equal(pt_1d["cv_lo_is_process_limit"], obs_pt["cv_lo_is_process_limit"].index_select(-1, r1d_t))
    assert torch.equal(pt_1d["cv_hi_is_process_limit"], obs_pt["cv_hi_is_process_limit"].index_select(-1, r1d_t))
    assert torch.equal(pt_2d["cv_lo_is_process_limit"], torch.gather(obs_pt["cv_lo_is_process_limit"], -1, r2d_t))
    assert torch.equal(pt_2d["cv_hi_is_process_limit"], torch.gather(obs_pt["cv_hi_is_process_limit"], -1, r2d_t))

    obs_aff = apply_affine_unit_transform(
        obs_pt,
        cv_scale=1.8,
        cv_offset=273.15,
        mv_scale=2.5,
        mv_offset=-12.0,
    )
    assert torch.equal(obs_aff["cv_lo_is_process_limit"], obs_pt["cv_lo_is_process_limit"])
    assert torch.equal(obs_aff["cv_hi_is_process_limit"], obs_pt["cv_hi_is_process_limit"])

    g = make_constant_gauge(b.n, b.ncv, b.nmv, k_band=2.5, k_slew=0.5)
    obs_g = apply_gauge_to_obs(obs_pt, g)
    assert torch.equal(obs_g["cv_lo_is_process_limit"], obs_pt["cv_lo_is_process_limit"])
    assert torch.equal(obs_g["cv_hi_is_process_limit"], obs_pt["cv_hi_is_process_limit"])


def test_742_zero_hidden_state_leakage_and_future_causality() -> None:
    """Gate-3 hidden SimState scrambling (including state.lo/hi/rhist) and future-segment mutation never affect obs."""
    b = _build_audit_linear_batch(n=4, nseg=2, seed=9001)
    st_ref = reset(b)
    for k in range(4):
        st_ref, _ = step(b, st_ref, torch.zeros_like(st_ref.u), k)

    # 1. Scramble ALL hidden SimState fields (specifically including `lo`, `hi`, `rhist`, `thist`, `v`, `xv`)
    gen = torch.Generator(device="cpu").manual_seed(742)
    scr_fields: dict[str, torch.Tensor] = {}
    for f in dataclasses.fields(SimState):
        val = getattr(st_ref, f.name)
        if val is None or f.name in PUBLIC_STATE_FIELDS:
            scr_fields[f.name] = val.clone() if isinstance(val, torch.Tensor) else val
        elif val.dtype == torch.bool:
            scr_fields[f.name] = ~val
        elif val.is_floating_point():
            scr_fields[f.name] = val + torch.randn(val.shape, generator=gen, dtype=val.dtype).to(val.device) * 1e7
        else:
            scr_fields[f.name] = val + 7
    st_scr = SimState(**scr_fields)

    for units in ("normalized", "physical"):
        oa = observe(b, st_ref, 4, units=units, include_cv_limit_semantics=True)
        ob = observe(b, st_scr, 4, units=units, include_cv_limit_semantics=True)
        assert set(oa.keys()) == set(ob.keys())
        for key in oa:
            assert torch.equal(oa[key], ob[key]), f"Hidden state leaked into {key} ({units})"

    # 2. Mutate future segment (seg=1, active at k >= seg_k[:, 1] == 8) lo/hi wildly -> tick 0 obs must stay bit-exact!
    b_fut = b.select_units(list(range(b.n)))
    lo_a, lo_b, _ = b_fut.tlay["lo"]
    hi_a, hi_b, _ = b_fut.tlay["hi"]
    b_fut.T[:, 1, lo_a:lo_b] = 0.25
    b_fut.T[:, 1, hi_a:hi_b] = 0.75
    st0 = reset(b)
    o_base0 = observe(b, st0, 0, units="physical", include_cv_limit_semantics=True)
    o_fut0 = observe(b_fut, st0, 0, units="physical", include_cv_limit_semantics=True)
    for key in o_base0:
        assert torch.equal(o_base0[key], o_fut0[key]), f"Future segment leaked into tick-0 {key}"
    # And once k enters seg=1 (k=8), b_fut reflects the newly active segment's hard process limits!
    o_fut8 = observe(b_fut, st0, 8, units="physical", include_cv_limit_semantics=True)
    assert bool((o_fut8["cv_lo_is_process_limit"][b_fut.c["prc"] > 0] == 1.0).all().item())
    assert bool((o_fut8["cv_hi_is_process_limit"][b_fut.c["prc"] > 0] == 1.0).all().item())


def test_742_runners_and_wired_composition() -> None:
    """PublicRunner, PrivilegedRunner, multi-window resume, and wired composition with include_wiring_role."""
    b0 = build(4, seed=74210, dims=(12, 5, 2, 2), family="boundary_park", permute_slots=True)
    b1 = next_window(b0)

    class _RecorderPublic:
        PRIVILEGED = False

        def __init__(self) -> None:
            self.seen_has_sem: list[bool] = []
            self.last_obs: dict[str, torch.Tensor] | None = None

        def reset(self, spec) -> None:
            self.spec = spec

        def resume(self, spec) -> None:
            self.spec = spec

        def act(self, obs) -> torch.Tensor:
            has_sem = ("cv_lo_is_process_limit" in obs) and ("cv_hi_is_process_limit" in obs)
            self.seen_has_sem.append(has_sem)
            self.last_obs = obs
            return torch.zeros_like(obs["mv_pos"])

    class _RecorderPriv:
        def __init__(self) -> None:
            self.seen_has_sem: list[bool] = []

        def reset(self, batch) -> None:
            pass

        def resume(self, batch) -> None:
            pass

        def act(self, batch, state, k, obs) -> torch.Tensor:
            self.seen_has_sem.append(
                ("cv_lo_is_process_limit" in obs) and ("cv_hi_is_process_limit" in obs)
            )
            return torch.zeros_like(obs["mv_pos"])

    c_def = _RecorderPublic()
    c_opt = _RecorderPublic()
    r_def = PublicRunner(units="physical").run([b0, b1], c_def, steps=6)
    r_opt = PublicRunner(units="physical", include_cv_limit_semantics=True).run([b0, b1], c_opt, steps=6)

    assert r_def.task_audit is not None and r_def.task_audit["include_cv_limit_semantics"] is False
    assert r_opt.task_audit is not None and r_opt.task_audit["include_cv_limit_semantics"] is True
    assert len(c_def.seen_has_sem) == 12 and not any(c_def.seen_has_sem)
    assert len(c_opt.seen_has_sem) == 12 and all(c_opt.seen_has_sem)
    assert torch.equal(r_def.window_losses, r_opt.window_losses)
    assert torch.equal(r_def.unit_losses, r_opt.unit_losses)

    p_def = _RecorderPriv()
    p_opt = _RecorderPriv()
    rp_def = PrivilegedRunner(units="normalized").run([b0], p_def, steps=4)
    rp_opt = PrivilegedRunner(units="normalized", include_cv_limit_semantics=True).run([b0], p_opt, steps=4)
    assert rp_def.task_audit is not None and rp_def.task_audit["include_cv_limit_semantics"] is False
    assert rp_opt.task_audit is not None and rp_opt.task_audit["include_cv_limit_semantics"] is True
    assert not any(p_def.seen_has_sem) and all(p_opt.seen_has_sem)
    assert torch.equal(rp_def.unit_losses, rp_opt.unit_losses)

    # Wired batch: clean composition of include_wiring_role + include_cv_limit_semantics + observe_wired
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    sw = reset(bw)
    ow_def = observe(bw, sw, 0, units="physical", obs_version="v3")
    ow_sem = observe(bw, sw, 0, units="physical", obs_version="v3", include_cv_limit_semantics=True)
    ow_both = observe(
        bw,
        sw,
        0,
        units="physical",
        obs_version="v3",
        include_wiring_role=True,
        include_cv_limit_semantics=True,
    )
    ow_tel_def = observe_wired(bw, sw, 0, units="physical", obs_version="v3")
    ow_tel_sem = observe_wired(bw, sw, 0, units="physical", obs_version="v3", include_cv_limit_semantics=True)

    assert len(ow_def) == 58
    assert len(ow_sem) == 60
    assert len(ow_both) == 61
    assert "cv_lo_is_process_limit" not in ow_tel_def
    assert "cv_lo_is_process_limit" in ow_tel_sem and "cv_hi_is_process_limit" in ow_tel_sem
    assert torch.equal(ow_both["wiring_role_id"], ow_tel_sem["wiring_role_id"])
    assert torch.equal(ow_both["cv_lo_is_process_limit"], ow_tel_sem["cv_lo_is_process_limit"])
    assert torch.equal(ow_both["cv_hi_is_process_limit"], ow_tel_sem["cv_hi_is_process_limit"])
    for key in ow_def:
        assert torch.equal(ow_def[key], ow_sem[key])
        assert torch.equal(ow_def[key], ow_both[key])
