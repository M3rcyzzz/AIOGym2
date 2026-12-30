"""Focused tests for Issue #739: Analyzer Cold-Start `held` Sample Consistency.

Verifies:
  1. Exact #739 repro (`standard_v2`, `12x5`, `B=64`, `seed=3750291..3750297`, `permute_slots=True`,
     `cold_start_prev_u="current"`, zero action on tick 0):
       * Default `cold_start_held_sample="noiseless"` reproduces legacy `16, 6, 6` on seed
         `3750291` and `134, 62, 62` across seeds `3750291..3750297` (100% bit-exact default).
       * Opt-in `cold_start_held_sample="observed"` gives `held=16, changed=0` on seed
         `3750291` and `held=134, changed=0` across all 7 seeds in both physical & normalized units.
  2. Exact cold-start & first-publish analyzer lifecycle across both `tick0=False` (`t_1 > 1`,
     including quantized rows) and `tick0=True` (`t_1 = 1`) rows:
       * `cv_value` stays bit-identical to tick-0 `y0` on every un-refreshed tick `1 <= t < t_2`
         (including at the first sampling tick `t_1` where `age` steps up to `an_T` and `pend`
         captures `ym(t_1)`).
       * First post-reset lab result `ym(t_1)` publishes at `t_2 = t_1 + an_T` when `cv_age`
         drops from `2 * an_T - 1` to `an_T` (`_fresh_mask == True`), and `t >= t_2` matches
         legacy `"noiseless"` bit-for-bit for identical actions.
  3. `calm=True` bit-exact parity and mechanistic (`build_mech` + `phys_map`) coverage.
  4. Preservation of modeled spikes, `FAULT_BAD`, `FAULT_FREEZE`, `FAULT_DRIFT`, and
     `FAULT_DROPOUT` (both flagged and silent) on analyzer rows.
  5. `resume()`, `PublicRunner`, `PrivilegedRunner`, `_run_stay`, `compute_public_work_order_audit`,
     `task_audit["cold_start_held_sample"]`, and `ValueError` validation.
  6. `hflash.conform()` 7/7 gates pass.
"""
from __future__ import annotations

from dataclasses import fields
import pytest
import torch

import hflash
from hflash.bench.audit import compute_public_work_order_audit
from hflash.bench.runner import PrivilegedRunner, PublicRunner, _run_stay
from hflash.control.baselines import Hold, _fresh_mask
from hflash.core.step import observe, reset, resume, step
from hflash.core.types import FaultSpec
from hflash.plants import build_mech, next_window, prior


def _repro_counts(
    b: hflash.ProcessBatch,
    *,
    units: str,
    cold_start_held_sample: str,
) -> tuple[int, int, int, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    st0 = reset(b, cold_start_prev_u="current", cold_start_held_sample=cold_start_held_sample)  # type: ignore[arg-type]
    x = observe(b, st0, 0, units=units)  # type: ignore[arg-type]
    clean = observe(
        b,
        reset(b, calm=True, cold_start_prev_u="current", cold_start_held_sample=cold_start_held_sample),  # type: ignore[arg-type]
        0,
        units=units,  # type: ignore[arg-type]
    )
    st1, _ = step(b, st0, torch.zeros_like(x["mv_pos"]), 0)
    z = observe(b, st1, 1, units=units)  # type: ignore[arg-type]
    held = (x["cv_known"] > 0.5) & (z["cv_known"] > 0.5) & ~_fresh_mask(z["cv_known"], z["cv_age"], x["cv_age"])
    delta = (z["cv_value"] - x["cv_value"]).abs() / x["cv_tol"].clamp_min(1e-6)
    changed = held & (delta > 1e-5)
    eq_clean = changed & (z["cv_value"] == clean["cv_value"])
    return int(held.sum().item()), int(changed.sum().item()), int(eq_clean.sum().item()), x, z, clean, held


def test_739_exact_repro_seed_3750291_and_7_seeds_physical_and_normalized() -> None:
    batches = [
        prior.build(64, seed=seed, dims="12x5", family="standard_v2", permute_slots=True)
        for seed in range(3750291, 3750298)
    ]

    # Default omitted arg must be bit-identical to explicit "noiseless" across every SimState field
    st_default = reset(batches[0], cold_start_prev_u="current")
    st_legacy = reset(batches[0], cold_start_prev_u="current", cold_start_held_sample="noiseless")
    for fld in fields(st_default):
        v_def = getattr(st_default, fld.name)
        v_leg = getattr(st_legacy, fld.name)
        if isinstance(v_def, torch.Tensor):
            assert torch.equal(v_def, v_leg), f"Default mismatch on SimState.{fld.name}"
        else:
            assert v_def == v_leg

    for units in ("physical", "normalized"):
        leg_tot_h = leg_tot_c = leg_tot_eq = 0
        obs_tot_h = obs_tot_c = obs_tot_eq = 0

        for idx, b in enumerate(batches):
            lh, lc, le, lx, lz, lclean, _ = _repro_counts(
                b, units=units, cold_start_held_sample="noiseless"
            )
            oh, oc, oe, ox, oz, oclean, oheld = _repro_counts(
                b, units=units, cold_start_held_sample="observed"
            )
            leg_tot_h += lh
            leg_tot_c += lc
            leg_tot_eq += le
            obs_tot_h += oh
            obs_tot_c += oc
            obs_tot_eq += oe

            # Under "observed", every un-refreshed slot matches tick-0 bit-for-bit
            assert oc == 0 and oe == 0
            assert torch.equal(oz["cv_value"][oheld], ox["cv_value"][oheld])
            assert oh == lh

            if idx == 0:  # seed 3750291
                assert (lh, lc, le) == (16, 6, 6)
                assert (oh, oc, oe) == (16, 0, 0)
                if units == "physical":
                    assert float(lx["cv_value"][34, 0]) == pytest.approx(0.38529843, abs=1e-6)
                    assert float(lz["cv_value"][34, 0]) == pytest.approx(0.38423333, abs=1e-6)
                    assert float(lclean["cv_value"][34, 0]) == pytest.approx(0.38423333, abs=1e-6)
                    assert float(lz["cv_prev"][34, 0]) == pytest.approx(0.38529843, abs=1e-6)
                    assert float(lx["cv_age"][34, 0]) == 0.0
                    assert float(lz["cv_age"][34, 0]) == 60.0

                    assert torch.equal(oz["cv_value"][34, 0], ox["cv_value"][34, 0])
                    assert float(oz["cv_value"][34, 0]) == pytest.approx(0.38529843, abs=1e-6)
                    assert float(oz["cv_age"][34, 0]) == 60.0
                else:
                    assert float(lx["cv_age"][34, 0]) == 0.0
                    assert float(lz["cv_age"][34, 0]) == 1.0
                    assert float(oz["cv_age"][34, 0]) == 1.0
                    assert torch.equal(oz["cv_value"][34, 0], ox["cv_value"][34, 0])
                    assert not torch.equal(lz["cv_value"][34, 0], lx["cv_value"][34, 0])

        assert (leg_tot_h, leg_tot_c, leg_tot_eq) == (134, 62, 62)
        assert (obs_tot_h, obs_tot_c, obs_tot_eq) == (134, 0, 0)


def test_739_first_publish_lifecycle_tick0_false_tick0_true_and_quant() -> None:
    """Verify exact cold-start -> t_1 (sampling) -> t_2 = t_1 + an_T (first publish) -> steady convergence."""
    # Seed 3750291 has quantized tick0=False slot (unit 34, raw row 4: an_T=9, nw>0, q>0).
    # Seed 3750292 has tick0=True slot (unit 19, raw row 6: an_T=8, nw>0).
    cases = [
        (3750291, 34, 4, False),
        (3750292, 19, 6, True),
    ]
    for seed, u_idx, r_raw, expect_tick0 in cases:
        b = prior.build(64, seed=seed, dims="12x5", family="standard_v2", permute_slots=False).select_units([u_idx])
        # Disable random spikes/bad so we test pure analyzer publish lifecycle deterministically
        b.c["spike"].zero_()
        b.c["bad"].zero_()

        an_T = int(round(float(b.c["an_T"][0, r_raw].item())))
        an_ph = int(round(float(b.c["an_ph"][0, r_raw].item())))
        nw = float(b.c["nw"][0, r_raw].item())
        assert an_T >= 3 and nw > 0.0

        # Compute first scheduled tick t_1 in {1..an_T} where (t_1 + an_ph) % an_T == 0
        t1 = next(t for t in range(1, an_T + 1) if (t + an_ph) % an_T == 0)
        t2 = t1 + an_T
        assert (t1 == 1) is expect_tick0

        st_obs = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")
        st_leg = reset(b, cold_start_prev_u="current", cold_start_held_sample="noiseless")
        zero_a = torch.zeros_like(st_obs.u)
        non_an_mask = b.c["an_T"][0] <= 0

        obs0 = observe(b, st_obs, 0, units="normalized")
        y0_norm = obs0["cv_value"][0, r_raw].clone()
        prev_age = obs0["cv_age"].clone()
        captured_pend_at_t1: torch.Tensor | None = None

        for k in range(t2 + 5):
            t_next = k + 1
            st_obs, out_obs = step(b, st_obs, zero_a, k)
            st_leg, out_leg = step(b, st_leg, zero_a, k)

            # Non-analyzer rows and physical truth/loss are always bit-exact identical
            assert torch.equal(st_obs.y[0, non_an_mask], st_leg.y[0, non_an_mask])
            assert torch.equal(st_obs.yt, st_leg.yt)
            assert torch.equal(out_obs.loss, out_leg.loss)

            o_obs = observe(b, st_obs, t_next, units="normalized")
            fresh = _fresh_mask(o_obs["cv_known"], o_obs["cv_age"], prev_age)
            prev_age = o_obs["cv_age"].clone()

            if t_next < t1:
                assert not bool(fresh[0, r_raw])
                assert float(o_obs["cv_age"][0, r_raw]) == float(t_next)
                assert torch.equal(o_obs["cv_value"][0, r_raw], y0_norm)
            elif t_next == t1:
                # First sampling tick: pre-handover pend (= y0) holds seamlessly while age steps up to an_T
                # and the first live post-reset sample enters pend.
                assert not bool(fresh[0, r_raw])
                assert float(o_obs["cv_age"][0, r_raw]) == float(an_T)
                assert torch.equal(o_obs["cv_value"][0, r_raw], y0_norm)
                assert torch.equal(st_obs.pend[0, r_raw], st_leg.pend[0, r_raw])
                captured_pend_at_t1 = st_obs.pend[0, r_raw].clone()
            elif t_next < t2:
                assert not bool(fresh[0, r_raw])
                assert float(o_obs["cv_age"][0, r_raw]) == float(an_T + (t_next - t1))
                assert torch.equal(o_obs["cv_value"][0, r_raw], y0_norm)
            elif t_next == t2:
                # First post-reset lab result publish: age drops from 2*an_T - 1 to an_T, _fresh_mask flips True,
                # and cv_value publishes the exact noisy/quantized sample captured at t_1.
                assert bool(fresh[0, r_raw])
                assert float(o_obs["cv_age"][0, r_raw]) == float(an_T)
                assert captured_pend_at_t1 is not None
                assert torch.equal(st_obs.held[0, r_raw], captured_pend_at_t1)
                assert torch.equal(st_obs.y[0, r_raw], captured_pend_at_t1)
                # Analyzer row r_raw converged bit-for-bit with legacy mode from t_2 onward
                assert torch.equal(st_obs.held[0, r_raw], st_leg.held[0, r_raw])
                assert torch.equal(st_obs.pend[0, r_raw], st_leg.pend[0, r_raw])
                assert torch.equal(st_obs.age[0, r_raw], st_leg.age[0, r_raw])
                assert torch.equal(st_obs.y[0, r_raw], st_leg.y[0, r_raw])
            else:
                assert torch.equal(st_obs.held[0, r_raw], st_leg.held[0, r_raw])
                assert torch.equal(st_obs.pend[0, r_raw], st_leg.pend[0, r_raw])
                assert torch.equal(st_obs.age[0, r_raw], st_leg.age[0, r_raw])
                assert torch.equal(st_obs.y[0, r_raw], st_leg.y[0, r_raw])


def test_739_calm_mode_parity_and_mechanistic_plants() -> None:
    # 1. calm=True: "observed" and "noiseless" are bit-for-bit identical on linear batches
    b_lin = prior.build(8, seed=3750291, dims="12x5", family="standard_v2", permute_slots=True)
    st_c_leg = reset(b_lin, calm=True, cold_start_held_sample="noiseless")
    st_c_obs = reset(b_lin, calm=True, cold_start_held_sample="observed")
    for fld in fields(st_c_leg):
        v1 = getattr(st_c_leg, fld.name)
        v2 = getattr(st_c_obs, fld.name)
        if isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v2), f"calm=True mismatch on SimState.{fld.name}"

    # 2. Mechanistic batch (with phys_map engineering units): verify both calm=True parity and
    #    calm=False analyzer hold consistency in normalized & physical coordinates.
    b_mech = build_mech(4, seed=42, plants=("qtank",), permute_slots=True, fast_train=True)
    assert b_mech.meta.get("phys_map") is not None
    # Force an active analyzer with white noise on raw row 0 (and disable random spikes/bad)
    b_mech.c["an_T"][:, 0] = 5.0
    b_mech.c["an_ph"][:, 0] = 1.0  # t1 = 4, t2 = 9
    b_mech.c["nw"][:, 0] = 0.02
    b_mech.c["spike"].zero_()
    b_mech.c["bad"].zero_()

    # calm=True parity on mechanistic batch
    sm_c_leg = reset(b_mech, calm=True, cold_start_held_sample="noiseless")
    sm_c_obs = reset(b_mech, calm=True, cold_start_held_sample="observed")
    assert torch.equal(sm_c_leg.held, sm_c_obs.held)
    assert torch.equal(sm_c_leg.pend, sm_c_obs.pend)

    # calm=False: legacy jumps on k=0->1, observed holds bit-exact in both physical and normalized units
    for units in ("normalized", "physical"):
        st_m_leg = reset(b_mech, cold_start_prev_u="current", cold_start_held_sample="noiseless")
        st_m_obs = reset(b_mech, cold_start_prev_u="current", cold_start_held_sample="observed")
        x_leg = observe(b_mech, st_m_leg, 0, units=units)
        x_obs = observe(b_mech, st_m_obs, 0, units=units)
        assert torch.equal(x_leg["cv_value"], x_obs["cv_value"])
        zero_a = torch.zeros_like(x_obs["mv_pos"])

        st_m_leg1, _ = step(b_mech, st_m_leg, zero_a, 0)
        st_m_obs1, _ = step(b_mech, st_m_obs, zero_a, 0)
        z_leg = observe(b_mech, st_m_leg1, 1, units=units)
        z_obs = observe(b_mech, st_m_obs1, 1, units=units)

        held_mask = (x_obs["cv_known"] > 0.5) & (z_obs["cv_known"] > 0.5) & ~_fresh_mask(
            z_obs["cv_known"], z_obs["cv_age"], x_obs["cv_age"]
        )
        assert int(held_mask.sum().item()) >= 4
        # Legacy jumps on the noisy analyzer rows
        assert not torch.equal(z_leg["cv_value"][held_mask], x_leg["cv_value"][held_mask])
        # Observed holds bit-for-bit even after phys_map affine transform
        assert torch.equal(z_obs["cv_value"][held_mask], x_obs["cv_value"][held_mask])


def test_739_preserves_spikes_bad_freeze_drift_and_dropouts() -> None:
    """Modeled sensor spikes and FaultSpec faults on analyzer rows must remain completely active."""
    base = prior.build(1, seed=3750291, dims="12x5", family="standard_v2", permute_slots=False)
    r = 0
    base.c["an_T"][0, r] = 4.0
    base.c["an_ph"][0, r] = 1.0  # t1 = 3, t2 = 7
    base.c["nw"][0, r] = 0.05
    base.c["spike"].zero_()
    base.c["bad"].zero_()
    zero_a = torch.zeros(1, base.nmv, dtype=base.dtype, device=base.device)

    # 1. Stochastic spike on k=0 fires on top of y0 without corrupting held/pend
    b_sp = base.select_units([0])
    b_sp.c["spike"][0, r] = 1.0
    st = reset(b_sp, cold_start_held_sample="observed")
    y0 = st.y[0, r].clone()
    st1, _ = step(b_sp, st, zero_a, 0)
    sband = float(b_sp.c["sband"][0, r].item())
    assert float((st1.y[0, r] - y0).abs().item()) >= 2.99 * sband
    assert torch.equal(st1.held[0, r], y0)
    # Turn spike off on k=1 -> reading returns cleanly to held == y0
    b_sp.c["spike"][0, r] = 0.0
    st2, _ = step(b_sp, st1, zero_a, 1)
    assert torch.equal(st2.y[0, r], y0)

    # 2. FAULT_BAD on k=0..2: sets cv_known=0 while holding last=y0, recovers cleanly
    f_bad = FaultSpec.from_single(batch_size=1, ncv=base.ncv, nmv=base.nmv, kind="bad", k0=0, dur=2, row_idx=r)
    b_bad = base.with_faults(f_bad)
    st = reset(b_bad, cold_start_held_sample="observed")
    y0 = st.y[0, r].clone()
    st1, _ = step(b_bad, st, zero_a, 0)
    o1 = observe(b_bad, st1, 1, units="normalized")
    assert float(o1["cv_known"][0, r]) == 0.0
    assert torch.equal(st1.last[0, r], y0)
    st2, _ = step(b_bad, st1, zero_a, 1)
    assert float(observe(b_bad, st2, 2, units="normalized")["cv_known"][0, r]) == 0.0
    st3, _ = step(b_bad, st2, zero_a, 2)
    o3 = observe(b_bad, st3, 3, units="normalized")
    assert float(o3["cv_known"][0, r]) == 1.0
    assert torch.equal(st3.y[0, r], y0)

    # 3. FAULT_FREEZE spanning first publish tick t_2=7: keeps y frozen at y0 while held updates internally
    f_frz = FaultSpec.from_single(batch_size=1, ncv=base.ncv, nmv=base.nmv, kind="freeze", k0=0, dur=10, row_idx=r)
    b_frz = base.with_faults(f_frz)
    st = reset(b_frz, cold_start_held_sample="observed")
    y0 = st.y[0, r].clone()
    for k in range(8):
        st, _ = step(b_frz, st, zero_a, k)
        assert torch.equal(st.y[0, r], y0)
    assert not torch.equal(st.held[0, r], y0)  # internal analyzer published at t_2=7, freeze still held output

    # 4. FAULT_DRIFT starting at k=0: adds linear drift cleanly on top of y0
    f_drf = FaultSpec.from_single(
        batch_size=1, ncv=base.ncv, nmv=base.nmv, kind="drift", k0=0, dur=4, row_idx=r, param=0.4
    )
    b_drf = base.with_faults(f_drf)
    st = reset(b_drf, cold_start_held_sample="observed")
    y0 = st.y[0, r].clone()
    st1, _ = step(b_drf, st, zero_a, 0)
    assert float(st1.y[0, r] - y0) == pytest.approx(0.1, abs=1e-5)
    assert torch.equal(st1.last[0, r], y0)  # un-drifted last preserved

    # 5. FAULT_DROPOUT (flagged=True and flagged=False) on k=0..7
    for flagged in (True, False):
        f_drp = FaultSpec.from_single(
            batch_size=1,
            ncv=base.ncv,
            nmv=base.nmv,
            kind="dropout",
            k0=0,
            dur=8,
            row_idx=r,
            param=1.0,
            flagged=flagged,
        )
        b_drp = base.with_faults(f_drp)
        st = reset(b_drp, cold_start_held_sample="observed")
        y0 = st.y[0, r].clone()
        for k in range(8):
            st, _ = step(b_drp, st, zero_a, k)
            o_k = observe(b_drp, st, k + 1, units="normalized")
            assert float(o_k["cv_known"][0, r]) == (0.0 if flagged else 1.0)
            assert torch.equal(st.y[0, r], y0)


def test_739_resume_runners_audit_and_validation() -> None:
    b0 = prior.build(64, seed=3750291, dims="12x5", family="standard_v2", permute_slots=True)
    b1 = next_window(b0)

    # 1. `resume()` carries live state for healthy units and forwards `cold_start_held_sample` for failed units
    st_live = reset(b0, cold_start_prev_u="current", cold_start_held_sample="observed")
    st_live, _ = step(b0, st_live, torch.zeros_like(st_live.u), 0)
    st_live.fail[34] = True
    st_res_obs = resume(b1, st_live, cold_start_prev_u="current", cold_start_held_sample="observed")
    st_b1_obs = reset(b1, cold_start_prev_u="current", cold_start_held_sample="observed")
    # Failed unit 34 cleanly resets using "observed" semantics (held == pend == y)
    assert torch.equal(st_res_obs.held[34], st_b1_obs.y[34])
    assert torch.equal(st_res_obs.pend[34], st_b1_obs.y[34])
    assert torch.equal(st_res_obs.y[34], st_b1_obs.y[34])
    # Non-failed unit 26 carries its live state untouched
    assert torch.equal(st_res_obs.held[26], st_live.held[26])
    assert torch.equal(st_res_obs.age[26], st_live.age[26])

    # 2. `PublicRunner`: records task_audit["cold_start_held_sample"] and feeds consistent held readings
    class _HoldSpy:
        def __init__(self) -> None:
            self.obs_hist: list[dict[str, torch.Tensor]] = []

        def reset(self, spec) -> None:
            self.obs_hist.clear()

        def act(self, obs) -> torch.Tensor:
            self.obs_hist.append(
                {
                    "cv_value": obs["cv_value"].clone(),
                    "cv_known": obs["cv_known"].clone(),
                    "cv_age": obs["cv_age"].clone(),
                    "cv_tol": obs["cv_tol"].clone(),
                }
            )
            return torch.zeros_like(obs["mv_pos"])

    spy_def = _HoldSpy()
    spy_obs = _HoldSpy()
    res_def = PublicRunner(units="physical", cold_start_prev_u="current").run([b0], spy_def, steps=4)
    res_obs = PublicRunner(
        units="physical",
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    ).run([b0], spy_obs, steps=4)

    assert res_def.task_audit is not None and res_def.task_audit["cold_start_held_sample"] == "noiseless"
    assert res_obs.task_audit is not None and res_obs.task_audit["cold_start_held_sample"] == "observed"
    assert torch.equal(res_def.unit_losses, res_obs.unit_losses)

    # Verify the spy controller saw 16 held / 6 changed under default vs 16 held / 0 changed under observed
    for spy, expected_changed in ((spy_def, 6), (spy_obs, 0)):
        o0, o1 = spy.obs_hist[0], spy.obs_hist[1]
        h_mask = (o0["cv_known"] > 0.5) & (o1["cv_known"] > 0.5) & ~_fresh_mask(
            o1["cv_known"], o1["cv_age"], o0["cv_age"]
        )
        delta = (o1["cv_value"] - o0["cv_value"]).abs() / o0["cv_tol"].clamp_min(1e-6)
        assert int(h_mask.sum().item()) == 16
        assert int((h_mask & (delta > 1e-5)).sum().item()) == expected_changed
        if expected_changed == 0:
            assert torch.equal(o1["cv_value"][h_mask], o0["cv_value"][h_mask])

    # 3. `PrivilegedRunner` & `compute_public_work_order_audit` forward and record cleanly
    class _PrivHold:
        PRIVILEGED = True

        def reset(self, batch) -> None:
            pass

        def act(self, batch, state, k, obs) -> torch.Tensor:
            return torch.zeros_like(obs["mv_pos"])

    pres = PrivilegedRunner(
        units="physical",
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    ).run([b0], _PrivHold(), steps=4)
    assert pres.privileged is True
    assert pres.task_audit is not None and pres.task_audit["cold_start_held_sample"] == "observed"
    assert torch.equal(pres.unit_losses, res_obs.unit_losses)

    wo = compute_public_work_order_audit(
        [b0.select_units([0, 34])],
        ctl=Hold(),
        steps=8,
        cold_start_prev_u="current",
        cold_start_held_sample="observed",
    )
    assert "official_mean_loss" in wo

    # 4. Invalid `cold_start_held_sample` raises ValueError across all entry points
    with pytest.raises(ValueError, match="cold_start_held_sample"):
        reset(b0, cold_start_held_sample="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_held_sample"):
        resume(b0, st_live, cold_start_held_sample="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_held_sample"):
        PublicRunner(cold_start_held_sample="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_held_sample"):
        PrivilegedRunner(cold_start_held_sample="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_held_sample"):
        _run_stay([b0], Hold(), privileged=False, steps=2, cold_start_held_sample="bad_mode")  # type: ignore[arg-type]


def test_739_hflash_conform_all_7_gates_pass() -> None:
    gates = hflash.conform()
    assert len(gates) == 7
    assert all(g.passed for g in gates), [g for g in gates if not g.passed]
