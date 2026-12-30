"""Tests for `hflash.plants.long_delay_handover` (long dead-time, RHP, and PID-confounded handover)."""
from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
import subprocess
import sys

import pytest
import torch

import hflash
from hflash.bench.audit import PUBLIC_STATE_FIELDS
from hflash.bench.runner import PublicRunner
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import effective_horizon, step_responses
from hflash.core.types import DMAX, L_FAIL, ProcessBatch, SimState
from hflash.plants import (
    INCUMBENT_REGIMES,
    SHOCK_KINDS,
    compute_paired_lag0_correlations,
    make_long_delay_pid_handover_batch,
)
from hflash.protocol.obs import OBS_KEYS_V3, PublicSpec, permute_action

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_hflash.py"


def _assert_sim_state_equal(s1: SimState, s2: SimState) -> None:
    for f in dataclasses.fields(SimState):
        v1 = getattr(s1, f.name)
        v2 = getattr(s2, f.name)
        if v1 is None or v2 is None:
            assert v1 is None and v2 is None, f"SimState.{f.name} None mismatch"
        elif isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v2), f"SimState.{f.name} not bit-equal"


def test_exact_bit_determinism_and_seed_isolation():
    """Repeated calls with identical args are bit-for-bit identical and independent of global RNG."""
    torch.manual_seed(11111)
    b1, s1, tr1, m1 = make_long_delay_pid_handover_batch(
        seed=2026, n_units=8, n_cv=12, n_mv=5, delay_range=(12, 48), rhp_prob=0.45, prehistory_ticks=64
    )
    # Perturb global PyTorch RNG heavily before second call
    torch.manual_seed(99999)
    _ = torch.randn(256)
    b2, s2, tr2, m2 = make_long_delay_pid_handover_batch(
        seed=2026, n_units=8, n_cv=12, n_mv=5, delay_range=(12, 48), rhp_prob=0.45, prehistory_ticks=64
    )

    assert torch.equal(b1.P, b2.P)
    assert torch.equal(b1.T, b2.T)
    assert torch.equal(b1.seg_k, b2.seg_k)
    assert torch.equal(b1.kinds, b2.kinds)
    assert b1.seed == b2.seed
    assert set(b1.c.keys()) == set(b2.c.keys())
    for k in b1.c:
        assert torch.equal(b1.c[k], b2.c[k]), f"batch.c[{k!r}] mismatch"
    for k in b1.start:
        assert torch.equal(b1.start[k], b2.start[k]), f"batch.start[{k!r}] mismatch"

    _assert_sim_state_equal(s1, s2)

    for k in ("u", "y", "y_true", "target", "du", "dy", "action", "action_canon", "action_public", "loss"):
        assert torch.equal(tr1[k], tr2[k]), f"prehistory_trace[{k!r}] mismatch"
    assert tr1["incumbent_regime"] == tr2["incumbent_regime"]
    assert m1["trace_coord_spec"] == m2["trace_coord_spec"]
    assert set(tr1["obs"].keys()) == set(tr2["obs"].keys())
    for ok in tr1["obs"]:
        assert torch.equal(tr1["obs"][ok], tr2["obs"][ok]), f"prehistory_trace['obs'][{ok!r}] mismatch"

    for mk in (
        "paired_dead_time",
        "dead_time_matrix",
        "gain_matrix",
        "gain_sign",
        "is_rhp_pair",
        "rhp_beta",
        "incumbent_kp",
        "incumbent_ki",
        "incumbent_kd",
        "post_handover_shock_tick",
        "lag0_corr_du_dy",
        "causal_inversion_mask",
    ):
        assert torch.equal(m1[mk], m2[mk]), f"meta[{mk!r}] mismatch"

    # Post-handover stepping determinism from handover state
    gen = torch.Generator(device="cpu").manual_seed(77)
    st_a, st_b = s1.clone(), s2.clone()
    for k in range(20):
        act = 2.0 * torch.rand((8, 5), generator=gen) - 1.0
        st_a, out_a = hflash.step(b1, st_a, act, k)
        st_b, out_b = hflash.step(b2, st_b, act, k)
        assert torch.equal(out_a.loss, out_b.loss)
        assert torch.equal(st_a.y, st_b.y)

    # Distinct seed produces distinct realization
    b3, s3, tr3, m3 = make_long_delay_pid_handover_batch(
        seed=2027, n_units=8, n_cv=12, n_mv=5, delay_range=(12, 48), rhp_prob=0.45, prehistory_ticks=64
    )
    assert not torch.equal(m1["gain_matrix"], m3["gain_matrix"])
    assert not torch.equal(tr1["y"], tr3["y"])


def test_dead_time_distribution_and_rhp_inverse_kick():
    """Dead-times span [12, 48] accurately and RHP plants show true opposite-sign initial kick."""
    batch, st_ho, _, meta = make_long_delay_pid_handover_batch(
        seed=404, n_units=32, n_cv=1, n_mv=1, delay_range=(12, 48), rhp_prob=0.45, prehistory_ticks=48
    )
    assert not st_ho.fail.any()
    assert not st_ho.tripped.any()

    dd = meta["paired_dead_time"][:, 0]
    assert float(dd.min().item()) >= 12.0
    assert float(dd.max().item()) <= 48.0
    # Verify all 4 sub-bands across [12, 48] are populated
    for lo_b, hi_b in ((12, 20), (21, 29), (30, 38), (39, 48)):
        cnt = int(((dd >= lo_b) & (dd <= hi_b)).sum().item())
        assert cnt >= 4, f"Expected >=4 units in dead-time sub-band [{lo_b}, {hi_b}], got {cnt}"

    # Verify both FOPDT (order 1) and SOPDT (order 2) exist alongside RHP
    orders = meta["plant_order"][:, 0]
    is_rhp = meta["is_rhp_pair"][:, 0]
    n_rhp = int(is_rhp.sum().item())
    assert 6 <= n_rhp <= 26, f"Expected ~45% RHP units out of 32, got {n_rhp}"
    assert int((orders == 1).sum().item()) >= 1
    assert int((orders == 2).sum().item()) >= n_rhp

    # Empirically measure open-loop step response through hflash.step() on frozen calm plant
    b_probe = batch.freeze_at(0)
    b_probe.c["ou_s"] = torch.zeros_like(b_probe.c["ou_s"])
    b_probe.c["od_s"] = torch.zeros_like(b_probe.c["od_s"])
    b_probe.c["per_amp"] = torch.zeros_like(b_probe.c["per_amp"])

    st_base = hflash.reset(b_probe, calm=True)
    st_step = hflash.reset(b_probe, calm=True)
    a_zero = torch.zeros((32, 1), dtype=batch.dtype)
    a_one = torch.ones((32, 1), dtype=batch.dtype)

    y_base_seq, y_step_seq = [], []
    for k in range(120):
        st_base, _ = hflash.step(b_probe, st_base, a_zero, k, calm=True)
        st_step, _ = hflash.step(b_probe, st_step, a_one if k == 0 else a_zero, k, calm=True)
        y_base_seq.append(st_base.yt[:, 0])
        y_step_seq.append(st_step.yt[:, 0])

    delta_y = torch.stack(y_step_seq, dim=1) - torch.stack(y_base_seq, dim=1)  # (32, 120)
    gs = meta["gain_sign"][:, 0]
    signed_resp = delta_y * gs[:, None]

    for i in range(32):
        d_i = int(dd[i].item())
        # Exact transport dead-time: zero response strictly before d_i, nonzero right at d_i
        pre_max = float(signed_resp[i, :d_i].abs().max().item())
        at_d = float(signed_resp[i, d_i].abs().item())
        assert pre_max < 1e-6, f"Unit {i} leaked response before dead_time={d_i}: max={pre_max}"
        assert at_d > 1e-5, f"Unit {i} showed no response at dead_time={d_i}: val={at_d}"

        post = signed_resp[i, d_i:]
        final_val = float(signed_resp[i, -1].item())
        # True delayed physical causality: steady-state response ALWAYS matches gain_sign
        assert final_val > 1e-3, f"Unit {i} failed true DC gain causality: final_signed={final_val}"

        if bool(is_rhp[i].item()):
            # Genuine RHP inverse response: initial opposite-sign trough >= 5% of final gain
            trough = float(post.min().item())
            assert trough < -0.05 * final_val, (
                f"RHP unit {i} (beta={meta['rhp_beta'][i, 0].item():.2f}) lacked inverse kick: "
                f"trough={trough:.4f}, final={final_val:.4f}"
            )
        else:
            # Non-RHP FOPDT/SOPDT has no opposite-sign initial kick
            assert float(post.min().item()) >= -1e-5, (
                f"Non-RHP unit {i} showed unexpected inverse kick: min={post.min().item():.4f}"
            )


def test_closed_loop_incumbent_regimes_and_lag0_causal_inversion():
    """All 4 incumbent regimes produce realistic closed-loop causal inversion while staying finite & causal."""
    # 1. Mixed mode balances all 4 regimes evenly and exceeds >50% causal inversion cleanly
    batch, st, tr, meta = make_long_delay_pid_handover_batch(
        seed=888, n_units=32, n_cv=12, n_mv=5, delay_range=(12, 48), prehistory_ticks=96, incumbent_mode="mixed_pi_pid"
    )
    assert not st.fail.any() and not st.tripped.any()
    counts = {reg: tr["incumbent_regime"].count(reg) for reg in INCUMBENT_REGIMES}
    assert all(c == 8 for c in counts.values()), f"Expected balanced 8/regime, got {counts}"

    # Verify trace-to-handover exact continuity
    assert torch.equal(tr["u"][:, -1], st.u)
    assert torch.equal(tr["y"][:, -1], st.y)
    assert torch.equal(tr["u"][:, -2], st.prev_u)
    assert torch.equal(tr["y"][:, -2], st.prev_y)
    assert torch.isfinite(tr["u"]).all() and torch.isfinite(tr["y"]).all() and torch.isfinite(tr["loss"]).all()

    # Verify independent recomputation of lag-0 correlation matches meta and exceeds 50%
    recomp = compute_paired_lag0_correlations(tr["u"], tr["y"], meta["gain_sign"])
    assert torch.allclose(recomp["corr_du_dy"], meta["lag0_corr_du_dy"], atol=1e-6)
    assert meta["causal_inversion_rate"] > 0.75, f"Expected >75% lag-0 causal inversion, got {meta['causal_inversion_rate']:.2%}"
    assert meta["causal_inversion_loop_rate"] > 0.75
    mean_signed_prev = float((meta["lag0_corr_du_dy_prev"] * meta["gain_sign"]).mean().item())
    mean_signed_lev = float((meta["level_corr_u_y"] * meta["gain_sign"]).mean().item())
    assert mean_signed_prev < -0.35, f"Expected negative reaction correlation, got {mean_signed_prev}"
    assert mean_signed_lev < -0.30, f"Expected negative level correlation under feedback, got {mean_signed_lev}"

    # 2. Individual regime checks + physical behavioral differentiation
    regime_du_std: dict[str, float] = {}
    for reg in INCUMBENT_REGIMES:
        _, st_r, tr_r, m_r = make_long_delay_pid_handover_batch(
            seed=909, n_units=16, n_cv=12, n_mv=5, prehistory_ticks=96, incumbent_mode=reg
        )
        assert not st_r.fail.any() and not st_r.tripped.any()
        assert all(nm == reg for nm in m_r["incumbent_regimes"])
        assert m_r["causal_inversion_rate"] > 0.50, (
            f"Regime {reg!r} causal_inversion_rate={m_r['causal_inversion_rate']:.2%} <= 50%"
        )
        regime_du_std[reg] = float(tr_r["du"].std().item())
        if reg in ("well_tuned_pi", "sluggish_pi"):
            assert float(m_r["incumbent_kd"].abs().max().item()) == 0.0
        elif reg == "detuned_oscillatory_pid":
            assert bool((m_r["incumbent_kd"] > 0.0).all().item())
        elif reg == "step_plus_load_confounded":
            max_dsp = float((tr_r["target"][:, 1:, :5] - tr_r["target"][:, :-1, :5]).abs().max().item())
            assert max_dsp > 0.02, f"Expected prehistory setpoint step in {reg!r}, got max_dsp={max_dsp}"

    assert regime_du_std["detuned_oscillatory_pid"] > 2.5 * regime_du_std["sluggish_pi"]


@pytest.mark.parametrize(
    "n_cv,n_mv,n_units",
    [
        (1, 1, 16),
        (4, 3, 12),
        (12, 5, 12),
        (24, 10, 8),
        (48, 20, 4),
        (48, 48, 2),
    ],
)
def test_multi_scale_compatibility(n_cv: int, n_mv: int, n_units: int):
    """Generator and HFlash stepping work cleanly from 1x1 through 48x20 and 48x48."""
    t_pre = 48 if n_mv >= 20 else 64
    batch, st, tr, meta = make_long_delay_pid_handover_batch(
        seed=500 + n_cv * 10 + n_mv,
        n_units=n_units,
        n_cv=n_cv,
        n_mv=n_mv,
        delay_range=(12, 48),
        rhp_prob=0.45,
        prehistory_ticks=t_pre,
    )
    assert batch.n == n_units and batch.ncv == n_cv and batch.nmv == n_mv
    assert tr["u"].shape == (n_units, t_pre + 1, n_mv)
    assert tr["y"].shape == (n_units, t_pre + 1, n_cv)
    assert tr["du"].shape == (n_units, t_pre, n_mv)
    assert tr["dy"].shape == (n_units, t_pre, n_cv)
    assert tr["action"].shape == (n_units, t_pre, n_mv)
    assert set(OBS_KEYS_V3).issubset(set(tr["obs"].keys()))
    assert tr["obs"]["cv_value"].shape == (n_units, t_pre, n_cv)
    assert tr["obs"]["mv_pos"].shape == (n_units, t_pre, n_mv)

    dd = meta["paired_dead_time"]
    assert float(dd.min().item()) >= 12.0 and float(dd.max().item()) <= 48.0
    assert meta["causal_inversion_rate"] > 0.50
    assert not st.fail.any() and not st.tripped.any()

    # Step 16 ticks post-handover (crossing sudden shock window) with both normalized & physical observe
    st_cur = st.clone()
    for k in range(16):
        obs_n = hflash.observe(batch, st_cur, k, units="normalized")
        obs_p = hflash.observe(batch, st_cur, k, units="physical")
        for o_dict in (obs_n, obs_p):
            for v in o_dict.values():
                assert torch.isfinite(v).all()
        st_cur, out = hflash.step(batch, st_cur, torch.zeros((n_units, n_mv), dtype=batch.dtype), k)
        assert torch.isfinite(out.loss).all()
        assert torch.isfinite(out.cost).all()
        assert not out.fail.any() and not out.trip.any()


def test_post_handover_shock_static_mpc_and_edge_options():
    """Post-handover sudden shocks excite the plant, StaticMPC beats Hold, and edge options work."""
    batch, st_ho, _, meta = make_long_delay_pid_handover_batch(
        seed=314, n_units=12, n_cv=12, n_mv=5, delay_range=(12, 48), prehistory_ticks=96
    )
    k_shock = meta["post_handover_shock_tick"]
    assert int(k_shock.min().item()) >= 6 and int(k_shock.max().item()) <= 20
    assert set(meta["post_handover_shock_kind"]).issubset(set(SHOCK_KINDS))
    assert len(set(meta["post_handover_shock_kind"])) == len(SHOCK_KINDS)

    # Compare Hold vs StaticMPC from exact handover state across 140 post-handover ticks
    h_dmc = effective_horizon(batch, 60)
    nom = step_responses(batch, seg=0, k=0, horizon=h_dmc, apply_public_perm=True).to_nominal_model()
    mpc = StaticMPC(nom, horizon=h_dmc)
    hold = Hold()
    spec = batch.public_spec()
    mpc.reset(spec)
    hold.reset(spec)

    st_h, st_m = st_ho.clone(), st_ho.clone()
    l_h, l_m = [], []
    for k in range(140):
        st_h, oh = hflash.step(batch, st_h, hold.act(hflash.observe(batch, st_h, k)), k)
        st_m, om = hflash.step(batch, st_m, mpc.act(hflash.observe(batch, st_m, k)), k)
        l_h.append(oh.loss)
        l_m.append(om.loss)
    assert not st_h.fail.any() and not st_m.fail.any()
    assert float(torch.stack(l_m).mean().item()) < float(torch.stack(l_h).mean().item())

    # Edge options: prehistory_ticks=0, n_units=1, permute_slots=True, float64
    b0, s0, tr0, _ = make_long_delay_pid_handover_batch(
        seed=1, n_units=1, n_cv=4, n_mv=3, prehistory_ticks=0, permute_slots=True, dtype=torch.float64
    )
    assert tr0["u"].shape == (1, 1, 3) and tr0["du"].shape == (1, 0, 3)
    assert tr0["obs"]["cv_value"].shape == (1, 0, 4)
    ob0 = hflash.observe(b0, s0, 0)
    assert ob0["cv_value"].dtype == torch.float64
    s1, out1 = hflash.step(b0, s0, torch.zeros((1, 3), dtype=torch.float64), 0)
    assert torch.isfinite(out1.loss).all() and not s1.fail.any()


def test_physical_sanity_invariants_and_conform_7_of_7():
    """Verify L_FAIL=500 on NaN, zero hidden state in obs, and full 7/7 hflash.conform() PASS."""
    batch, st_ho, _, _ = make_long_delay_pid_handover_batch(
        seed=707, n_units=4, n_cv=12, n_mv=5, delay_range=(12, 48), prehistory_ticks=64
    )

    # 1. Zero hidden state leakage in observe() on live handover SimState
    gen = torch.Generator(device="cpu").manual_seed(123)
    scr_fields = {}
    for f in dataclasses.fields(SimState):
        val = getattr(st_ho, f.name)
        if f.name in PUBLIC_STATE_FIELDS or not isinstance(val, torch.Tensor):
            scr_fields[f.name] = val.clone() if isinstance(val, torch.Tensor) else val
        elif val.dtype == torch.bool:
            scr_fields[f.name] = ~val
        elif val.is_floating_point():
            scr_fields[f.name] = val + torch.randn(val.shape, generator=gen, dtype=val.dtype) * 4.5
        else:
            scr_fields[f.name] = val + 9
    st_scr = SimState(**scr_fields)
    for units in ("normalized", "physical"):
        o_clean = hflash.observe(batch, st_ho, 0, units=units)
        o_scr = hflash.observe(batch, st_scr, 0, units=units)
        assert set(o_clean.keys()) == set(o_scr.keys())
        for k in o_clean:
            assert torch.equal(o_clean[k], o_scr[k]), f"Hidden state leaked into obs[{k!r}] ({units})"

    # 2. NaN / Inf action immediately latches fail and charges L_FAIL = 500 without poisoning unit 3
    a_bad = torch.zeros((4, 5), dtype=batch.dtype)
    a_bad[0, 0] = float("nan")
    a_bad[1, 1] = float("inf")
    a_bad[2, 2] = float("-inf")
    st_after, out_bad = hflash.step(batch, st_ho.clone(), a_bad, 0)
    assert out_bad.fail.tolist() == [True, True, True, False]
    assert st_after.fail.tolist() == [True, True, True, False]
    for idx in (0, 1, 2):
        assert abs(float(out_bad.loss[idx].item()) - L_FAIL) < 1e-6
    assert float(out_bad.loss[3].item()) < L_FAIL and torch.isfinite(out_bad.loss).all()

    # 3. Full 7/7 hflash.conform() on BOTH our generated long-delay batch AND default audit batch
    gates_custom = hflash.conform(steps=16, linear_batch=batch)
    assert len(gates_custom) == 7
    failed_custom = [(g.name, g.detail) for g in gates_custom if not g.passed]
    assert not failed_custom, f"Custom long-delay conform failed: {failed_custom}"

    gates_default = hflash.conform(steps=16)
    assert len(gates_default) == 7
    failed_default = [(g.name, g.detail) for g in gates_default if not g.passed]
    assert not failed_default, f"Default conform failed: {failed_default}"


def test_zero_aio_imports_forbidden_terms_and_export_hflash(tmp_path: pathlib.Path):
    """Verify zero `aio` imports, zero forbidden terminology, and clean `export_hflash.py` execution."""
    bad_word = "a" + "p" + "c"
    bad_rx = re.compile(bad_word, re.IGNORECASE)
    files_to_check = [
        REPO_ROOT / "hflash" / "plants" / "long_delay_handover.py",
        REPO_ROOT / "hflash" / "plants" / "__init__.py",
        pathlib.Path(__file__).resolve(),
    ]
    for path in files_to_check:
        src = path.read_text(encoding="utf-8")
        assert bad_rx.search(src) is None, f"Forbidden 3-letter terminology found in {path}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "aio" and not alias.name.startswith("aio."), (
                        f"Disallowed aio import in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "aio" and not mod.startswith("aio."), (
                    f"Disallowed aio from-import in {path}: {mod}"
                )

    if EXPORT_SCRIPT.exists():
        export_dir = tmp_path / "Hflash"
        proc = subprocess.run(
            [sys.executable, str(EXPORT_SCRIPT), "--out", str(export_dir), "--overwrite"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Exported standalone Hflash repository" in proc.stdout
        assert (export_dir / "hflash" / "plants" / "long_delay_handover.py").exists()
        assert (export_dir / "tests_hflash" / "test_long_delay_handover.py").exists()


def test_input_validation():
    """Invalid dimensions, delay bounds, probabilities, and incumbent modes fail loudly."""
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 0, 4, 2)
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 2, 3)
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 4, 2, delay_range=(30, 12))
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 4, 2, delay_range=(12, DMAX + 1))
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 4, 2, rhp_prob=1.5)
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 4, 2, prehistory_ticks=-1)
    with pytest.raises(ValueError):
        make_long_delay_pid_handover_batch(0, 4, 4, 2, incumbent_mode="unknown_mode")


def test_issue_779_prehistory_trace_action_public_and_coord_spec():
    """Regression test for #779: action_public matches public obs MV order (0/5760 errors) while preserving action/action_canon."""
    expected_coord_spec = {
        "u": "canonical_normalized",
        "y": "canonical_normalized",
        "y_true": "canonical_normalized",
        "target": "canonical_normalized",
        "du": "canonical_normalized",
        "dy": "canonical_normalized",
        "action": "canonical_normalized",
        "action_canon": "canonical_normalized",
        "action_public": "public_obs_slot_order",
        "obs": "public_obs_slot_order",
    }

    for shuffle in (False, True):
        b, st, tr, meta = make_long_delay_pid_handover_batch(
            314, 12, 12, 5, prehistory_ticks=96, permute_slots=shuffle
        )
        assert meta["trace_coord_spec"] == expected_coord_spec
        assert torch.equal(tr["action"], tr["action_canon"])
        assert tr["action"].data_ptr() != tr["action_canon"].data_ptr()

        expected_pub = torch.stack(
            [permute_action(a, b.mv_perm) for a in tr["action_canon"].transpose(0, 1)], dim=1
        )
        assert torch.equal(tr["action_public"], expected_pub)

        o = tr["obs"]
        u_pub = torch.cat((o["mv_pos"], hflash.observe(b, st, 0)["mv_pos"][:, None]), dim=1)
        du_pub = o.get("mv_slew_nom", o["mv_slew"])
        err_pub = (torch.clip(u_pub[:, :-1] + du_pub * tr["action_public"], o["mv_lo"], o["mv_hi"]) - u_pub[:, 1:]).abs()
        assert int((err_pub > 1e-6).sum().item()) == 0
        assert err_pub.numel() == 12 * 96 * 5
        assert float(err_pub.max().item()) < 1e-6

        if shuffle:
            # Canonical `action` is preserved for backwards compatibility and differs from `action_public` under permutation
            assert not torch.equal(tr["action"], tr["action_public"])
        else:
            assert torch.equal(tr["action"], tr["action_public"])

    # prehistory_ticks=0 preserves exact empty shapes, dtype, and device
    b0, _, tr0, meta0 = make_long_delay_pid_handover_batch(
        7, 2, 4, 3, prehistory_ticks=0, permute_slots=True, dtype=torch.float64
    )
    assert meta0["trace_coord_spec"] == expected_coord_spec
    for k in ("action", "action_canon", "action_public"):
        assert tr0[k].shape == (2, 0, 3) and tr0[k].dtype == torch.float64 and tr0[k].device == b0.device

    doc = make_long_delay_pid_handover_batch.__doc__ or ""
    for token in ("action_public", "action_canon", "trace_coord_spec", "initial_state=state"):
        assert token in doc, f"Expected {token!r} documented in make_long_delay_pid_handover_batch.__doc__"


def test_issue_780_public_runner_initial_state_handover_and_isolation():
    """Regression test for #780: PublicRunner(..., initial_state=ho) continues bit-identically from handover with zero leakage."""
    b, ho, _, _ = make_long_delay_pid_handover_batch(
        314, 12, 12, 5, prehistory_ticks=96, permute_slots=True
    )
    ho_snap = ho.clone()

    r_cold = PublicRunner().run(b, Hold(), steps=140)
    r_ho = PublicRunner().run(b, Hold(), steps=140, initial_state=ho)

    # Caller's handover SimState must NEVER be mutated
    _assert_sim_state_equal(ho, ho_snap)
    assert r_ho.task_audit is not None and r_ho.task_audit["custom_initial_state"] is True
    assert r_cold.task_audit is not None and r_cold.task_audit["custom_initial_state"] is False

    # Manual stepping from ho.clone() vs cold reset(b) must match bit-for-bit
    st_ho_manual = ho.clone()
    ho_losses = []
    for k in range(140):
        st_ho_manual, out = hflash.step(b, st_ho_manual, torch.zeros_like(st_ho_manual.u), k)
        ho_losses.append(out.loss.to(torch.float64))
    manual_ho_unit_losses = torch.stack(ho_losses, dim=0).mean(dim=0)

    assert r_ho.final_state is not None
    _assert_sim_state_equal(r_ho.final_state, st_ho_manual)
    assert float((r_ho.final_state.y - st_ho_manual.y).abs().max().item()) == 0.0
    assert torch.allclose(r_ho.unit_losses, manual_ho_unit_losses, atol=1e-12, rtol=0.0)
    assert abs(float(r_ho.unit_losses.mean().item()) - 12.39381) < 1e-4
    assert abs(float(r_cold.unit_losses.mean().item()) - 8.98562) < 1e-4
    assert float((r_ho.final_state.y - r_cold.final_state.y).abs().max().item()) > 0.4

    # Hard zero-leakage check: controller only receives PublicSpec and Obs (NEVER SimState or ProcessBatch)
    seen_reset_args: list[object] = []
    seen_first_obs: list[dict[str, torch.Tensor]] = []

    class _IsolationSpyHold:
        PRIVILEGED = False

        def reset(self, spec):
            assert isinstance(spec, PublicSpec)
            assert not isinstance(spec, (ProcessBatch, SimState))
            seen_reset_args.append(spec)

        def act(self, obs):
            assert isinstance(obs, dict)
            assert not isinstance(obs, (ProcessBatch, SimState))
            for val in obs.values():
                assert not isinstance(val, (ProcessBatch, SimState))
            if not seen_first_obs:
                seen_first_obs.append({k: v.clone() for k, v in obs.items()})
            return torch.zeros_like(obs["mv_pos"])

    r_spy = PublicRunner().run(b, _IsolationSpyHold(), steps=10, initial_state=ho)
    assert len(seen_reset_args) == 1 and len(seen_first_obs) == 1
    expected_obs0 = hflash.observe(b, ho, 0)
    assert set(seen_first_obs[0].keys()) == set(expected_obs0.keys())
    for k in expected_obs0:
        assert torch.equal(seen_first_obs[0][k], expected_obs0[k])
    assert r_spy.privileged is False

    # StaticMPC evaluated via PublicRunner with initial_state beats Hold on the true handover trajectory
    h_dmc = effective_horizon(b, 60)
    nom = step_responses(b, seg=0, k=0, horizon=h_dmc, apply_public_perm=True).to_nominal_model()
    r_mpc = PublicRunner().run(b, StaticMPC(nom, horizon=h_dmc), steps=140, initial_state=ho)
    assert r_mpc.safe_pct == 100.0
    assert float(r_mpc.unit_losses.mean().item()) < float(r_ho.unit_losses.mean().item())
