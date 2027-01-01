"""Regression tests for HFlash Issues #800, #802, #804, and #805.

Covers:
  - #805: `hflash.protocol.obs.build_obs` preserves float64 MV precision when CV inputs
    are float32 in NumPy (matching Torch bit-for-bit in both physical & normalized modes,
    optional MV fields, permutations, unpaired masking, and `stamp_frame_ids=True`).
  - #804: Composite sensor faults (`drift` + `freeze` + silent/flagged `dropout` / `bad`)
    keep `st.last` un-drifted while frozen so unfreezing never stacks pre-freeze drift with
    active drift and leaves zero residual drift once drift ends.
  - #802: Opt-in `cold_start_quantize=True` in `reset()` (forwarded through `resume()`,
    `PublicRunner`, `PrivilegedRunner`, and `compute_public_work_order_audit`) applies
    the exact same `c["quant"]` grid as `step_linear` at tick 0 (for both `calm=False` and
    `calm=True`, and composing cleanly with `cold_start_held_sample="observed"`), while the
    legacy default `cold_start_quantize=False` preserves 100% bit-exact locked benchmarks.
  - #800: `QualityInventoryNet` pre-history assay buffer and initial delivered assay come
    from independent equilibrium pre-history samples (`t < 0`) matching the exact periodic
    arrival schedule `(t + lab_phase) % lab_period == 0`, so single-tick noise perturbations
    at `t = 0, 1, ...` never affect readings declared sampled before `t`.
"""
from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hflash.bench.audit import compute_public_work_order_audit, conform
from hflash.bench.runner import PrivilegedRunner, PublicRunner
from hflash.control.baselines import Hold, _fresh_mask
from hflash.core.step import observe, reset, resume, step
from hflash.core.types import FaultSpec
from hflash.plants import build_mech, next_window, prior
from hflash.plants.compositional.networks import QualityInventoryNet
from hflash.protocol.obs import build_obs


# ==============================================================================
# Issue #805: NumPy/Torch mixed-precision parity in build_obs
# ==============================================================================
@pytest.mark.parametrize("units", ["physical", "normalized"])
@pytest.mark.parametrize("cv_dtype", [np.float32, np.float64])
def test_805_build_obs_mixed_cv_f32_mv_f64_numpy_matches_torch_exact(units: str, cv_dtype) -> None:
    """Exact #805 repro: float32 CV + float64 MV preserves full MV movement, width, and slew."""
    one = np.ones(1, dtype=cv_dtype)
    zero = np.zeros_like(one)
    h = 2.0**-20
    mv = np.ones(2, dtype=np.float64)
    lo = 128.0 * mv
    hi = lo + np.array([4.0 * h, 1.0], dtype=np.float64)
    prev = (lo + hi) * 0.5
    np_fields = dict(
        y=zero,
        prev_y=zero,
        target=zero,
        prev_target=zero,
        lo=-one,
        hi=one,
        scale=one,
        cv_mask=one,
        cv_is_tracked=one,
        cv_is_zone=zero,
        cv_is_dv=zero,
        cv_known=one,
        cv_age=zero,
        cv_priority=one,
        u=prev + h,
        prev_u=prev,
        u_lo=lo,
        u_hi=hi,
        slew=mv * h,
        mv_mask=mv,
        pairing=mv[None, :],
        gain_sign=mv,
        dt=np.ones(1, dtype=np.float64),
        mv_achieved=prev + h,
        mv_prev_achieved=prev,
        mv_sat=np.zeros(2, dtype=np.float64),
        mv_confirmed=mv,
        mv_ach_known=mv,
        mv_prev_ach_known=mv,
        mv_lim_conflict=np.zeros(2, dtype=np.float64),
    )
    th_fields = {k: torch.from_numpy(v) for k, v in np_fields.items()}

    obs_np = build_obs(units=units, stamp_frame_ids=True, **np_fields)
    obs_th = build_obs(units=units, stamp_frame_ids=True, **th_fields)

    assert set(obs_np.keys()) == set(obs_th.keys())

    # MV fields must keep float64 precision even when CV is float32
    for key in (
        "mv_lo",
        "mv_hi",
        "mv_pos",
        "mv_prev_pos",
        "mv_slew",
        "mv_slew_nom",
        "mv_mask",
        "mv_achieved",
        "mv_prev_achieved",
        "mv_sat",
        "mv_confirmed",
        "mv_ach_known",
        "mv_prev_ach_known",
        "mv_lim_conflict",
        "dt",
    ):
        assert obs_np[key].dtype == np.float64, f"{units}/{cv_dtype}: {key} downgraded to {obs_np[key].dtype}"
        assert np.array_equal(obs_np[key], obs_th[key].numpy()), f"Bit mismatch on {key}"

    # CV fields preserve submitted CV dtype (except physical cv_age = cv_age * dt_f64 -> float64, matching Torch)
    assert obs_np["cv_value"].dtype == np.dtype(cv_dtype)
    assert obs_np["cv_frame_id"].dtype == np.int64
    assert obs_np["mv_frame_id"].dtype == np.int64

    # Every single key matches Torch bit-for-bit in both dtype and value
    for key in obs_np:
        th_arr = obs_th[key].numpy()
        assert obs_np[key].dtype == th_arr.dtype, f"{units}/{cv_dtype}: dtype mismatch on {key}: {obs_np[key].dtype} vs {th_arr.dtype}"
        assert np.array_equal(obs_np[key], th_arr), f"{units}/{cv_dtype}: value mismatch on {key}"

    # Effective single-step displacement in nominal steps must be exact [1.0, 1.0]
    inc = (obs_np["mv_pos"] - obs_np["mv_prev_pos"]) / obs_np["mv_slew_nom"]
    assert np.allclose(inc, [1.0, 1.0], atol=0.0, rtol=0.0)
    if units == "normalized":
        assert obs_np["mv_pos"][0] == 0.5
        assert obs_np["mv_slew"][0] == 0.5
        assert obs_np["mv_slew_nom"][0] == 0.5
    else:
        assert obs_np["mv_hi"][0] - obs_np["mv_lo"][0] == 4.0 * h


def test_805_build_obs_homogeneous_f32_reverse_mixed_and_permutations() -> None:
    """Homogeneous float32 stays float32; float64 CV + float32 MV and permutations match Torch."""
    # 1. Homogeneous float32 stays float32 across all keys
    one32 = np.ones((2, 3), dtype=np.float32)
    zero32 = np.zeros_like(one32)
    mv32 = np.ones((2, 2), dtype=np.float32)
    obs32 = build_obs(
        y=zero32,
        prev_y=zero32,
        target=zero32,
        prev_target=zero32,
        lo=-one32,
        hi=one32,
        scale=one32,
        cv_mask=one32,
        cv_is_tracked=one32,
        cv_is_zone=zero32,
        cv_is_dv=zero32,
        cv_known=one32,
        cv_age=zero32,
        cv_priority=one32,
        u=0.5 * mv32,
        prev_u=0.5 * mv32,
        u_lo=np.zeros_like(mv32),
        u_hi=mv32,
        slew=0.1 * mv32,
        mv_mask=mv32,
        pairing=np.ones((2, 3, 2), dtype=np.float32),
        gain_sign=mv32,
        dt=np.ones(2, dtype=np.float32),
        units="physical",
    )
    for key, arr in obs32.items():
        if key == "mv_wp_dir_provenance":
            assert arr.dtype == np.int64, f"Provenance key {key} expected int64, got {arr.dtype}"
            continue
        assert arr.dtype == np.float32, f"Homogeneous float32 key {key} changed to {arr.dtype}"

    # 2. Reverse mixed (CV float64 + MV float32) + permutation + unpaired matches Torch
    one64 = np.ones((2, 3), dtype=np.float64)
    zero64 = np.zeros_like(one64)
    rev_np = dict(
        y=zero64 + 1e-12,
        prev_y=zero64,
        target=zero64,
        prev_target=zero64,
        lo=-one64,
        hi=one64,
        scale=one64,
        cv_mask=one64,
        cv_is_tracked=one64,
        cv_is_zone=zero64,
        cv_is_dv=zero64,
        cv_known=one64,
        cv_age=zero64,
        cv_priority=one64,
        u=0.5 * mv32,
        prev_u=0.25 * mv32,
        u_lo=np.zeros_like(mv32),
        u_hi=mv32,
        slew=0.1 * mv32,
        mv_mask=mv32,
        pairing=np.ones((2, 3, 2), dtype=np.float32),
        gain_sign=mv32,
        dt=np.ones(2, dtype=np.float32),
    )
    rev_th = {k: torch.from_numpy(v) for k, v in rev_np.items()}
    rperm = np.array([2, 0, 1], dtype=np.int64)
    mperm = np.array([1, 0], dtype=np.int64)
    o_np = build_obs(units="normalized", row_perm=rperm, mv_perm=mperm, unpaired=True, **rev_np)
    o_th = build_obs(
        units="normalized",
        row_perm=torch.from_numpy(rperm),
        mv_perm=torch.from_numpy(mperm),
        unpaired=True,
        **rev_th,
    )
    assert o_np["cv_value"].dtype == np.float64
    assert o_np["mv_pos"].dtype == np.float32
    for key in o_np:
        assert o_np[key].dtype == o_th[key].numpy().dtype
        assert np.array_equal(o_np[key], o_th[key].numpy())


# ==============================================================================
# Issue #804: Composite drift + freeze + dropout / bad sensor fault isolation
# ==============================================================================
def test_804_composite_drift_freeze_silent_dropout_no_stacking_or_residual() -> None:
    """Exact #804 repro: unfreezing into silent dropout applies only active drift, zero residual after."""
    p = prior.build(1, seed=541091, dims=(1, 1, 1, 0), family="standard_v2", permute_slots=False)

    def make_fault(kind: str, k0: int, dur: int, param: float, active: bool = True, flagged: bool = False) -> FaultSpec:
        return FaultSpec.from_single(
            batch_size=1,
            ncv=p.ncv,
            nmv=p.nmv,
            row_idx=0,
            kind=kind,
            k0=k0,
            dur=dur,
            param=param,
            active=active,
            flagged=flagged,
        )

    def rollout_delta(freeze: bool, drop: bool, *, drop_k0: int = 2, drop_dur: int = 5, flagged: bool = False):
        def _run(amp: float):
            b = p.with_faults(
                FaultSpec.combine(
                    [
                        make_fault("drift", 0, 5, amp, active=True),
                        make_fault("freeze", 2, 2, 0.0, active=freeze),
                        make_fault("dropout", drop_k0, drop_dur, 1.0, active=drop, flagged=flagged),
                    ]
                )
            )
            st = reset(b)
            vals, knowns = [], []
            for k in range(8):
                st, _ = step(b, st, torch.zeros_like(st.u), k)
                o = observe(b, st, k + 1, units="physical")
                vals.append(float(o["cv_value"][0, 0].item()))
                knowns.append(float(o["cv_known"][0, 0].item()))
            return torch.tensor(vals, dtype=torch.float64), knowns

        v_drift, k_drift = _run(0.5)
        v_zero, _ = _run(0.0)
        return (v_drift - v_zero).tolist(), k_drift

    # 1. Drift + silent dropout (no freeze)
    d_drop, known = rollout_delta(freeze=False, drop=True)
    assert known == [1.0] * 8
    assert d_drop == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0], abs=1e-5)

    # 2. Exact #804 case: drift + freeze + silent dropout
    # Previously produced [0.1, 0.2, 0.2, 0.2, 0.7, 0.2, 0.2, 0.0]!
    d_combo, known = rollout_delta(freeze=True, drop=True)
    assert known == [1.0] * 8
    assert d_combo == pytest.approx([0.1, 0.2, 0.2, 0.2, 0.5, 0.0, 0.0, 0.0], abs=1e-5)

    # 3. Drift + freeze (no dropout)
    d_frz, known = rollout_delta(freeze=True, drop=False)
    assert known == [1.0] * 8
    assert d_frz == pytest.approx([0.1, 0.2, 0.2, 0.2, 0.5, 0.0, 0.0, 0.0], abs=1e-5)

    # 4. Dropout starting strictly AFTER freeze ends (k=4..6) must also see un-drifted pre-freeze `last`
    d_after, known = rollout_delta(freeze=True, drop=True, drop_k0=4, drop_dur=3)
    assert known == [1.0] * 8
    assert d_after == pytest.approx([0.1, 0.2, 0.2, 0.2, 0.5, 0.0, 0.0, 0.0], abs=1e-5)


def test_804_composite_drift_freeze_with_bad_and_flagged_dropout() -> None:
    """Internal `st.y` also avoids drift stacking when freeze overlaps with FAULT_BAD or flagged dropout."""
    p = prior.build(1, seed=541091, dims=(1, 1, 1, 0), family="standard_v2", permute_slots=False)

    for hold_kind in ("bad", "flagged_dropout"):
        def _run(amp: float) -> tuple[torch.Tensor, list[float]]:
            f_hold = (
                FaultSpec.from_single(batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="bad", k0=2, dur=5)
                if hold_kind == "bad"
                else FaultSpec.from_single(
                    batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="dropout", k0=2, dur=5, param=1.0, flagged=True
                )
            )
            b = p.with_faults(
                FaultSpec.combine(
                    [
                        FaultSpec.from_single(batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="drift", k0=0, dur=5, param=amp),
                        FaultSpec.from_single(batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="freeze", k0=2, dur=2),
                        f_hold,
                    ]
                )
            )
            st = reset(b, calm=True)
            ys, knowns = [], []
            for k in range(8):
                st, _ = step(b, st, torch.zeros_like(st.u), k, calm=True)
                o = observe(b, st, k + 1, units="physical")
                ys.append(float(st.y[0, 0].item()))
                knowns.append(float(o["cv_known"][0, 0].item()))
            return torch.tensor(ys, dtype=torch.float64), knowns

        y_d, known = _run(0.5)
        y_0, _ = _run(0.0)
        assert known == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        assert (y_d - y_0).tolist() == pytest.approx([0.1, 0.2, 0.2, 0.2, 0.5, 0.0, 0.0, 0.0], abs=1e-5)


def test_804_freeze_without_drift_then_silent_dropout_preserves_frozen_reading() -> None:
    """When frozen without drift while process moves, post-freeze dropout holds pre-freeze `last` (no hidden ym leak)."""
    p = prior.build(1, seed=541091, dims=(1, 1, 1, 0), family="standard_v2", permute_slots=False)
    b = p.with_faults(
        FaultSpec.combine(
            [
                FaultSpec.from_single(batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="freeze", k0=2, dur=2),
                FaultSpec.from_single(
                    batch_size=1, ncv=p.ncv, nmv=p.nmv, row_idx=0, kind="dropout", k0=4, dur=2, param=1.0, flagged=False
                ),
            ]
        )
    )
    st = reset(b, calm=True)
    act = torch.ones_like(st.u)
    ys = []
    for k in range(6):
        st, _ = step(b, st, act, k, calm=True)
        ys.append(float(st.y[0, 0].item()))
    # k=1 reading is frozen through k=2,3 and held identically during k=4,5 dropout
    assert ys[2] == pytest.approx(ys[1], abs=1e-6)
    assert ys[3] == pytest.approx(ys[1], abs=1e-6)
    assert ys[4] == pytest.approx(ys[1], abs=1e-6)
    assert ys[5] == pytest.approx(ys[1], abs=1e-6)


# ==============================================================================
# Issue #802: Opt-in tick-0 sensor quantization in reset() + bit-exact default
# ==============================================================================
def test_802_exact_repro_cold_start_quantize_true_and_legacy_default() -> None:
    """Exact #802 repro: `cold_start_quantize=True` quantizes all 40 quantized CVs from tick 0 (calm=False & True)."""
    b = prior.build(32, seed=793151883, dims="24x10", family="standard_v2", permute_slots=True)
    q_grid = b.c["quant"].clone()

    # Default omitted arg is 100% bit-identical to explicit cold_start_quantize=False
    st_def = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed")
    st_leg = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed", cold_start_quantize=False)
    for fld in fields(st_def):
        v1, v2 = getattr(st_def, fld.name), getattr(st_leg, fld.name)
        if isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v2), f"Default mismatch on SimState.{fld.name}"
        else:
            assert v1 == v2

    def read(q: torch.Tensor | None, quiet: bool, cs_quant: bool):
        if q is not None:
            b.c["quant"].copy_(q)
        else:
            b.c["quant"].zero_()
        st = reset(
            b,
            calm=quiet,
            cold_start_prev_u="current",
            cold_start_held_sample="observed",
            cold_start_quantize=cs_quant,
        )
        reads, valid = [], []
        for k in range(4):
            o = observe(b, st, k, units="physical")
            reads.append(o["cv_value"])
            valid.append(
                (o["cv_known"] > 0)
                & (o["cv_age"] == 0)
                & ((o["cv_is_tracked"] > 0) | (o["cv_is_zone"] > 0))
            )
            st, _ = step(b, st, torch.zeros_like(o["mv_pos"]), k)
        return torch.stack(reads), torch.stack(valid).all(0)

    for quiet in (False, True):
        # Legacy default preserves exact [0, 40, 40, 40] archived behavior
        x0, s0 = read(None, quiet, False)
        y0, t0 = read(q_grid, quiet, False)
        chg_leg = x0[:, s0 & t0] != y0[:, s0 & t0]
        assert int((s0 & t0).sum().item()) == 586
        assert chg_leg.sum(1).tolist() == [0, 40, 40, 40]

        # Opt-in cold_start_quantize=True quantizes tick 0 identically to ticks 1..3: [40, 40, 40, 40]
        x1, s1 = read(None, quiet, True)
        y1, t1 = read(q_grid, quiet, True)
        chg_q = x1[:, s1 & t1] != y1[:, s1 & t1]
        assert chg_q.sum(1).tolist() == [40, 40, 40, 40]
        # Every tick-0 reading on a quantized row lies strictly on the q grid, so 0->1 delta is an integer multiple of q
        b.c["quant"].copy_(q_grid)
        st_q = reset(b, calm=quiet, cold_start_prev_u="current", cold_start_held_sample="observed", cold_start_quantize=True)
        q_pos = q_grid > 0
        expected_q = torch.round(st_q.y[q_pos] / q_grid[q_pos]) * q_grid[q_pos]
        assert torch.allclose(st_q.y[q_pos], expected_q, atol=1e-6)
        # True process output `yt` and sensor-lagged state `ys` remain unquantized
        st_unq = reset(b, calm=quiet, cold_start_prev_u="current", cold_start_held_sample="observed", cold_start_quantize=False)
        assert torch.equal(st_q.yt, st_unq.yt)
        assert torch.equal(st_q.ys, st_unq.ys)


def test_802_quantize_with_observed_analyzer_hold_resume_runners_and_validation() -> None:
    """`cold_start_quantize=True` composes cleanly with `cold_start_held_sample='observed'`, `resume`, runners, and audit."""
    # Seed 3750291 unit 34 raw row 4 has both an_T > 0 and quant > 0!
    b = prior.build(64, seed=3750291, dims="12x5", family="standard_v2", permute_slots=False).select_units([34])
    b.c["spike"].zero_()
    b.c["bad"].zero_()
    q_val = float(b.c["quant"][0, 4].item())
    assert q_val > 0.0 and float(b.c["an_T"][0, 4].item()) >= 3.0

    st0 = reset(b, cold_start_prev_u="current", cold_start_held_sample="observed", cold_start_quantize=True)
    o0 = observe(b, st0, 0, units="physical")
    y0_r4 = float(o0["cv_value"][0, 4].item())
    assert abs(y0_r4 - round(y0_r4 / q_val) * q_val) < 1e-6

    # Un-refreshed tick 1 holds the exact quantized tick-0 reading bit-for-bit
    st1, _ = step(b, st0, torch.zeros_like(o0["mv_pos"]), 0)
    o1 = observe(b, st1, 1, units="physical")
    assert not bool(_fresh_mask(o1["cv_known"], o1["cv_age"], o0["cv_age"])[0, 4])
    assert torch.equal(o1["cv_value"][0, 4], o0["cv_value"][0, 4])

    # resume() forwards cold_start_quantize on failed/tripped units
    b2 = next_window(b)
    st_fail = st1.replace(fail=torch.tensor([True]))
    st_res = resume(b2, st_fail, cold_start_quantize=True)
    q_pos2 = b2.c["quant"] > 0
    assert torch.allclose(
        st_res.y[q_pos2],
        torch.round(st_res.y[q_pos2] / b2.c["quant"][q_pos2]) * b2.c["quant"][q_pos2],
        atol=1e-6,
    )

    # PublicRunner, PrivilegedRunner, and compute_public_work_order_audit forward & record cold_start_quantize
    b_small = prior.build(4, seed=12345, dims="12x5", family="standard_v2")
    res_pub = PublicRunner(units="physical", cold_start_quantize=True).run(b_small, Hold(), steps=6)
    assert res_pub.task_audit["cold_start_quantize"] is True
    res_def = PublicRunner(units="physical").run(b_small, Hold(), steps=6)
    assert res_def.task_audit["cold_start_quantize"] is False
    # Hold loss depends on true state `yt`, so Hold unit losses are identical
    assert torch.equal(res_pub.unit_losses, res_def.unit_losses)

    class _PrivHold:
        def reset(self, batch):
            pass

        def act(self, batch, state, k, obs):
            return torch.zeros_like(state.u)

    res_priv = PrivilegedRunner(units="physical", cold_start_quantize=True).run(b_small, _PrivHold(), steps=6)
    assert res_priv.task_audit["cold_start_quantize"] is True

    wo = compute_public_work_order_audit(b_small, Hold(), steps=6, cold_start_quantize=True)
    assert "official_mean_loss" in wo

    # Validation rejects non-bool values
    with pytest.raises(ValueError, match="cold_start_quantize"):
        reset(b_small, cold_start_quantize="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_quantize"):
        resume(b_small, st0, cold_start_quantize=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_quantize"):
        PublicRunner(cold_start_quantize="true")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cold_start_quantize"):
        PrivilegedRunner(cold_start_quantize=0)  # type: ignore[arg-type]

    # Mechanistic batch with quant > 0 also respects cold_start_quantize=True
    bm = build_mech(2, seed=42, plants=("qtank",), fast_train=True)
    bm.c["quant"][:, 0] = 0.05
    sm = reset(bm, calm=False, cold_start_quantize=True)
    assert torch.allclose(sm.y[:, 0], torch.round(sm.y[:, 0] / 0.05) * 0.05, atol=1e-6)


def test_802_hflash_conform_passes_all_7_gates() -> None:
    """All 7 automated HFlash conformance gates pass after #800/#802/#804/#805 fixes."""
    gates = conform(steps=16)
    assert len(gates) == 7
    for g in gates:
        assert g.passed, f"Conformance gate failed: {g.name} -> {g.detail}"


# ==============================================================================
# Issue #800: QualityInventoryNet strictly causal pre-history assay buffer
# ==============================================================================
def test_800_quality_inv_single_tick_noise_intervention_strictly_causal() -> None:
    """Exact #800 repro: perturbing noise at tick t NEVER changes readings with declared origin < t or > t."""
    args = dict(cfg=SimpleNamespace(window=80, archive=0), b=8, z=3, seed=948341, device="cpu", steps=100, prior="none")

    class Offset(QualityInventoryNet):
        change = 0

        def _record(self, req, t):
            if t == self.change:
                self.noise[:, t, self.n :] += 0.01
            return super()._record(req, t)

    base = QualityInventoryNet(**args)
    v = base.hist[:, :, 3:6]
    origin = torch.arange(81)[None, :, None] - (v[..., 2] / base.dt[:, None, None]).round().long()

    # Every tick-0 published assay must be strictly pre-history (origin < 0) and match -(lab_phase + lab_lag)
    expected_origin0 = -(base.lab_phase + base.lab_lag)
    assert (origin[:, 0] < 0).all()
    assert torch.equal(origin[:, 0], expected_origin0)
    assert (v[:, 0, :, 1] > 0.5).all()

    for tick in (0, 1, 2, 5, 10):
        Offset.change = tick
        pert = Offset(**args)
        u = pert.hist[:, :, 3:6]
        assert torch.equal(v[..., 2], u[..., 2])  # identical sample timestamps
        changed = (u[..., 0] - v[..., 0]).abs() > 0.005

        # Zero channels change at tick 0 when noise at tick >= 0 is perturbed
        assert int(changed[:, 0].sum().item()) == 0, f"tick={tick} leaked into hist[:, 0]"
        # Zero readings declared sampled BEFORE `tick` change (previously 103 for tick=0!)
        assert int((changed & (origin < tick)).sum().item()) == 0, f"tick={tick} leaked into pre-sample origin < {tick}"
        # Zero readings declared sampled AFTER `tick` change
        assert int((changed & (origin > tick)).sum().item()) == 0, f"tick={tick} leaked into future origin > {tick}"
        # Every changed reading has exact declared sample origin == tick
        assert int(changed.sum().item()) == int((changed & (origin == tick)).sum().item())
        # Takeover frame unaffected by early pre-history noise
        assert int(changed[:, -1].sum().item()) == 0

    # Specifically verify tick=0 sample DOES appear later when legitimately scheduled at origin == 0
    Offset.change = 0
    pert0 = Offset(**args)
    changed0 = (pert0.hist[:, :, 3:6, 0] - v[..., 0]).abs() > 0.005
    assert int((changed0 & (origin == 0)).sum().item()) == 17


def test_800_quality_inv_exact_periodic_origin_spacing_inflight_distinct_and_fork() -> None:
    """Consecutive arrivals advance origin by exact `lab_period`, in-flight t=-1 sample is distinct, and fork works."""
    env = QualityInventoryNet(
        cfg=SimpleNamespace(window=40, archive=1),
        b=16,
        z=3,
        seed=202601,
        device="cpu",
        steps=24,
        prior="full",
    )
    assert env.archive is not None
    # Reconstruct full prehistory tape (archive seg 0 + hist)
    q_hist = env.archive[:, 0, :, env.n : env.c]  # (B, 41, z, F_REC)
    ages = (q_hist[..., 2] / env.dt[:, None, None]).round().long()
    origins = torch.arange(q_hist.shape[1])[None, :, None] - ages
    vals = q_hist[..., 0]

    inflight_checked = 0
    for bi in range(env.b):
        for j in range(env.n):
            per = int(env.lab_period[bi, j].item())
            ph = int(env.lab_phase[bi, j].item())
            lag = int(env.lab_lag[bi, j].item())
            prev_orig = int(origins[bi, 0, j].item())
            assert prev_orig == -(ph + lag)
            for t in range(1, q_hist.shape[1]):
                cur_orig = int(origins[bi, t, j].item())
                if (t + ph) % per == 0:
                    # Arrival: origin jumps by EXACTLY lab_period, age resets to lab_lag
                    assert int(ages[bi, t, j].item()) == lag
                    assert cur_orig - prev_orig == per
                    if t == 1 and lag == 2:
                        # Still-in-flight t = -1 sample arrived at t = 1; distinct from t = 0 initial assay!
                        assert cur_orig == -1
                        assert not torch.equal(vals[bi, 1, j], vals[bi, 0, j])
                        inflight_checked += 1
                    prev_orig = cur_orig
                else:
                    # Stale hold: value identical and origin unchanged
                    assert cur_orig == prev_orig
                    assert torch.equal(vals[bi, t, j], vals[bi, t - 1, j])
    assert inflight_checked > 0, "Expected at least one channel with in-flight t=-1 sample arriving at t=1"

    # fork() works cleanly with the new `_lab_init_y` tensor attribute
    env.fork(2)
    assert env._lab_init_y.shape == (32, 3)
    cost, metrics = env.step(torch.zeros(32, env.m))
    assert torch.isfinite(cost).all() and torch.isfinite(metrics).all()
