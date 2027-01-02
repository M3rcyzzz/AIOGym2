"""Rigorous verification tests for Cascade Actual-Write-Point Closed-Loop Volterra Linearizer & Per-Port Trust Gate."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_env import (
    AdaptiveCausalOracleM2,
    _BlockDiagonalDMCSolver,
    _fast_dmc_solve,
    _find_bipartite_components,
    _make_dmc_solver,
    _slice_sim_state_m2,
    _update_dmc_solver_rows,
)
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket, sample_search_ticket
from aio.m6.trainer import M6TrainConfig, M6Trainer
from aio.wired_linear import (
    calm_free_response_wired_linear,
    compute_wired_port_trust_mask,
    linearize_wired_closed_loop_volterra,
)
from hflash.control.dmc import DMCSolver, _permute_mv, step_responses
from hflash.control.oracle import _calm_free_response_exact_steps
from hflash.core.step import observe, reset, step, step_pure
from hflash.core.types import CapSpec, FAULT_SLEW_DEGRADE, FAULT_STICK, FaultSpec, L_FAIL
from hflash.plants import prior as PR
from hflash.wiring import (
    ChannelWiringSpec,
    ZERO_DELTA_HOLD_LAST_SENT,
    compile_wiring_recipe,
    init_wiring_state,
)
from hflash.work_order import WorkOrderRecipe, compile_work_order


def _make_smooth_linear_wired_batch(
    *,
    seed: int = 920_720_888,
    dtype: torch.dtype = torch.float64,
    permute_slots: bool = True,
    delay_outer: tuple[int, int] = (1, 2),
    delay_direct: int = 1,
    sign_flip_kp: bool = False,
) -> tuple[Any, Any]:
    """Construct an equilibrated smooth linear wired batch with `kp > 0`, `kp < 0`, `delay >= 1`, and `direct_actuator`."""
    base = PR.build(
        2,
        seed=seed,
        dims=(6, 3, 0, 0),
        family="standard_v2",
        faults=0.0,
        permute_slots=permute_slots,
        stock_p=0.0,
        dtype=dtype,
    )
    # Remove stiction, warp, valve/output nonlinearities, and integrating modes for exact FD verification
    base.c["mvm"][:] = 1.0
    base.c["warp"][:] = 0.0
    base.c["integ"][:] = 0.0
    base.P[:, :, base.lay["fs"][0] : base.lay["fs"][1]] = 0.0
    base.P[:, :, base.lay["fd"][0] : base.lay["fd"][1]] = 0.0
    base.P[:, :, base.lay["gam"][0] : base.lay["gam"][1]] = 1.0
    base.P[:, :, base.lay["wa"][0] : base.lay["wa"][1]] = 0.0
    if "mv_gain" in base.lay:
        base.P[:, :, base.lay["mv_gain"][0] : base.lay["mv_gain"][1]] = 1.0
    if "curve_kind" in base.c:
        base.c["curve_kind"][:] = 0
    # Ensure opposite-sign diagonal gains on (pv=0, mv=0) vs (pv=1, mv=1) and strong cross-coupling from direct mv=2
    k0_lo = base.lay["K"][0]
    for u in range(2):
        # Row 0 driven positively by mv 0 and mv 2; Row 1 driven negatively by mv 1 and mv 2; Row 2 driven by mv 2
        base.P[u, :, k0_lo + 0 * 3 + 0] = 1.1
        base.P[u, :, k0_lo + 0 * 3 + 2] = 0.55
        base.P[u, :, k0_lo + 1 * 3 + 1] = -1.2
        base.P[u, :, k0_lo + 1 * 3 + 2] = -0.45
        base.P[u, :, k0_lo + 2 * 3 + 2] = 0.9
        base.start["u"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)
        base.start["un"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)
        base.start["ue"][u] = torch.tensor([0.5, 0.5, 0.5], dtype=dtype)

    # Settle unwired plant to exact steady state before attaching bumpless wiring
    st_eq = reset(base, calm=True)
    za = torch.zeros(base.n, base.nmv, dtype=dtype)
    for _ in range(140):
        st_eq, _ = step_pure(base, st_eq, za, 0, guard_mode="fixed", calm=True, unpermute=False)

    specs = []
    for u in range(2):
        kp0 = -0.22 if sign_flip_kp else 0.22   # positive gain plant -> kp > 0 stable, kp < 0 unstable
        kp1 = 0.20 if sign_flip_kp else -0.20   # negative gain plant -> kp < 0 stable, kp > 0 unstable
        specs.append(
            [
                ChannelWiringSpec(
                    mv_idx=0, physical_device_id=f"u{u}:m0", write_tag="sp0", write_unit="u",
                    role="outer_pi_sp", inner_pv_idx=0, kp=kp0, ti=16.0, delay_ticks=delay_outer[0],
                    sp_lo=-5.0, sp_hi=5.0,
                ),
                ChannelWiringSpec(
                    mv_idx=1, physical_device_id=f"u{u}:m1", write_tag="sp1", write_unit="u",
                    role="outer_pi_sp", inner_pv_idx=1, kp=kp1, ti=18.0, delay_ticks=delay_outer[1],
                    sp_lo=-5.0, sp_hi=5.0,
                ),
                ChannelWiringSpec(
                    mv_idx=2, physical_device_id=f"u{u}:m2", write_tag="mv2", write_unit="u",
                    role="direct_actuator", delay_ticks=delay_direct,
                ),
            ]
        )
    wb = compile_wiring_recipe(base, specs)
    st = st_eq.replace(wiring_state=init_wiring_state(wb, st_eq))
    return wb, st


def test_volterra_closed_loop_matches_finite_difference_hflash() -> None:
    """Volterra `S_cl` matches finite-difference `hflash_step` rollout across `kp > 0`, `kp < 0`, `delay >= 1`, and MIMO direct coupling."""
    for dtype, eps_a, tol in ((torch.float64, 1e-4, 1e-6), (torch.float32, 1e-2, 5e-3)):
        wb, st = _make_smooth_linear_wired_batch(dtype=dtype, permute_slots=True, delay_outer=(1, 2), delay_direct=1)
        fz = wb.freeze_at(0)
        L = 56
        sr_ol = step_responses(fz, seg=0, k=0, horizon=L, state=st, apply_public_perm=False)
        sr_cl, tr_pub, pi_pub = linearize_wired_closed_loop_volterra(fz, st, 0, sr_ol, apply_public_perm=False)

        assert bool(tr_pub.all().item()), "All smooth equilibrated ports should be trusted"
        assert int(pi_pub.sum().item()) == 4, "2 outer_pi_sp ports x 2 units should have pi_lin=True"

        # Baseline zero-move calm rollout
        za = torch.zeros(fz.n, fz.nmv, dtype=dtype)
        st0 = st.clone()
        y0 = [st0.yt.clone()]
        for t in range(L):
            st0, _ = step_pure(fz, st0, za, t, guard_mode="fixed", calm=True, unpermute=False)
            y0.append(st0.yt.clone())
        Y0 = torch.stack(y0, dim=1)

        slew = fz.c["slew"]
        max_cl_err = 0.0
        max_ol_err = 0.0
        for m in range(fz.nmv):
            stp = st.clone()
            ap = torch.zeros_like(za)
            ap[:, m] = eps_a
            yp = [stp.yt.clone()]
            for t in range(L):
                stp, _ = step_pure(fz, stp, ap if t == 0 else za, t, guard_mode="fixed", calm=True, unpermute=False)
                yp.append(stp.yt.clone())
            Yp = torch.stack(yp, dim=1)
            S_fd = ((Yp - Y0) / (eps_a * slew[:, None, m : m + 1])).squeeze(-1)
            max_cl_err = max(max_cl_err, float((S_fd - sr_cl.S[:, :, :, m]).abs().max().item()))
            max_ol_err = max(max_ol_err, float((S_fd - sr_ol.S[:, :, :, m]).abs().max().item()))

        assert max_cl_err < tol, f"dtype={dtype}: max|FD - Y_cl|={max_cl_err:.2e} exceeded tol={tol}"
        assert max_ol_err > 0.25, "Open-loop step response should strongly disagree with closed-loop FD"

        # Verify apply_public_perm auto-detection works for BOTH apply_public_perm=True and False
        sr_ol_perm = step_responses(fz, seg=0, k=0, horizon=L, state=st, apply_public_perm=True)
        sr_cl_perm, _, _ = linearize_wired_closed_loop_volterra(fz, st, 0, sr_ol_perm)
        sr_cl_exp_perm, _, _ = linearize_wired_closed_loop_volterra(fz, st, 0, sr_ol_perm, apply_public_perm=True)
        assert torch.allclose(sr_cl_perm.S_pub, sr_cl_exp_perm.S_pub, atol=1e-6)


def test_volterra_builtin_sp_and_unwired_passthrough() -> None:
    """`built_in_sp` (`delay=0`) and unwired batches pass through `sr_ol` bit-identically."""
    base = PR.build(2, seed=920_720_777, dims=(6, 3, 0, 0), family="standard_v2", faults=0.0, permute_slots=True)
    st_unw = reset(base, calm=True)
    sr_unw = step_responses(base, seg=0, k=0, horizon=32, state=st_unw, apply_public_perm=False)
    sr_out, tr_u, pi_u = linearize_wired_closed_loop_volterra(base, st_unw, 0, sr_unw, apply_public_perm=False)
    assert sr_out is sr_unw
    assert torch.equal(tr_u, _permute_mv(base.c["mvm"] > 0.5, base.mv_perm, dim=1))
    assert not bool(pi_u.any().item())

    # built_in_sp with delay_ticks=0 passes through unchanged
    mvm = base.c["mvm"] > 0.5
    bi_map = {(u, j): "explicit_inner_pi" for u in range(2) for j in range(3) if bool(mvm[u, j])}
    specs = [
        [
            ChannelWiringSpec(
                mv_idx=j, physical_device_id=f"u{u}:m{j}", write_tag=f"bi{j}", write_unit="u",
                role="built_in_sp", delay_ticks=0,
            )
            for j in range(3) if bool(mvm[u, j])
        ]
        for u in range(2)
    ]
    wb = compile_wiring_recipe(base, specs, builtin_regulators=bi_map)
    st_b = reset(wb, calm=True)
    st_b.xv = st_b.u.clone()
    sr_b = step_responses(wb, seg=0, k=0, horizon=32, state=st_b, apply_public_perm=False)
    sr_b_cl, tr_b, pi_b = linearize_wired_closed_loop_volterra(wb, st_b, 0, sr_b, apply_public_perm=False)
    assert torch.equal(sr_b_cl.S, sr_b.S)
    assert torch.equal(sr_b_cl.S_pub, sr_b.S_pub)
    assert not bool(pi_b.any().item())
    assert torch.equal(tr_b, _permute_mv(mvm, wb.mv_perm, dim=1))


def test_wired_port_trust_gate_conditions() -> None:
    """Every untrusted condition (unconfirmed, manual, ~auth, stick, slip, cap_sat, rail, slew, stiction, unstable Y_cl) sets trusted=False."""
    wb, st = _make_smooth_linear_wired_batch(dtype=torch.float32, permute_slots=False, delay_outer=(0, 0), delay_direct=0)
    # Healthy baseline
    tr0, pi0, dp0 = compute_wired_port_trust_mask(wb, st, 0)
    assert tr0[0].tolist() == [True, True, True]
    assert pi0[0].tolist() == [True, True, False]
    assert dp0[0].tolist() == [True, True, True]

    # 1. Unconfirmed port -> trusted=False, while pi_lin stays True (inner PI still runs in background!)
    wb_u = wb.clone() if hasattr(wb, "clone") else wb.select_units([0, 1])
    wb_u.wiring_spec.in_flight_policy_id[0, 0] = 2  # IN_FLIGHT_UNCONFIRMED
    tr, pi, _ = compute_wired_port_trust_mask(wb_u, st, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0]), bool(tr[0, 1]), bool(tr[0, 2])) == (False, True, True, True)

    # 2. local_manual -> trusted=False AND pi_lin=False
    st_m = st.clone()
    st_m.wiring_state.local_manual[0, 0] = True
    tr, pi, _ = compute_wired_port_trust_mask(wb, st_m, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0])) == (False, False)

    # 3. ~remote_auth: inner_auto keeps pi_lin=True (trusted=False); field_local_manual sets pi_lin=False (trusted=False)
    st_a = st.clone()
    st_a.wiring_state.remote_auth[0, 0] = False
    st_a.wiring_state.remote_auth[0, 1] = False
    wb_fb = wb.select_units([0, 1])
    wb_fb.wiring_spec.fallback_id[0, 0] = 0  # FALLBACK_INNER_AUTO
    wb_fb.wiring_spec.fallback_id[0, 1] = 1  # FALLBACK_FIELD_LOCAL_MANUAL
    tr, pi, _ = compute_wired_port_trust_mask(wb_fb, st_a, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0])) == (False, True)
    assert (bool(tr[0, 1]), bool(pi[0, 1])) == (False, False)

    # 4. last_ack_ok=False & pending_timed_out=True -> trusted=False
    st_ack = st.clone()
    st_ack.wiring_state.last_ack_ok[0, 2] = False
    st_ack.wiring_state.pending_timed_out[0, 1] = True
    tr, _, _ = compute_wired_port_trust_mask(wb, st_ack, 0)
    assert tr[0].tolist() == [True, False, False]

    # 5. dispatch_ok: period_ticks=2 and single_in_flight with pending_count > 0
    wb_dp = wb.select_units([0, 1])
    wb_dp.wiring_spec.period_ticks[0, 2] = 2
    wb_dp.wiring_spec.in_flight_policy_id[0, 0] = 0  # IN_FLIGHT_SINGLE
    st_dp = st.clone()
    st_dp.wiring_state.pending_count[0, 0] = 1
    _, _, dp_k0 = compute_wired_port_trust_mask(wb_dp, st_dp, 0)
    _, _, dp_k1 = compute_wired_port_trust_mask(wb_dp, st_dp, 1)
    assert dp_k0[0].tolist() == [False, True, True]
    assert dp_k1[0].tolist() == [False, True, False]

    # 6. FAULT_STICK & stem slip & cap saturation -> trusted=False
    f_mv = torch.zeros((2, 1, 3), dtype=torch.bool); f_mv[0, 0, 2] = True
    f_row = torch.zeros((2, 1, 6), dtype=torch.bool)
    fspec = FaultSpec(
        active=torch.tensor([[True], [False]]), kind=torch.tensor([[FAULT_STICK], [FAULT_STICK]]),
        k0=torch.zeros((2, 1), dtype=torch.long), dur=torch.full((2, 1), 100, dtype=torch.long),
        row_mask=f_row, mv_mask=f_mv, param=torch.zeros((2, 1)), flagged=torch.ones((2, 1), dtype=torch.bool),
    )
    wb_stk = wb.select_units([0, 1]).with_faults(fspec)
    tr, _, _ = compute_wired_port_trust_mask(wb_stk, st, 5)
    assert tr[0].tolist() == [True, True, False]

    st_slip = st.clone()
    st_slip.xv[0, 2] = st_slip.u[0, 2] - 2.0 * wb.c["slew"][0, 2]
    tr, _, _ = compute_wired_port_trust_mask(wb, st_slip, 0)
    assert tr[0].tolist() == [True, True, False]

    cap_act = torch.zeros((2, 3), dtype=torch.bool); cap_act[0, 2] = True
    cspec = CapSpec(
        active=cap_act, k0=torch.zeros((2, 3), dtype=torch.long), dur=torch.full((2, 3), 100, dtype=torch.long),
        cap_lo=torch.zeros((2, 3)), cap_hi=torch.full((2, 3), 0.5),
        expose_obs=torch.ones((2,), dtype=torch.bool), narrow_lim=torch.ones((2,), dtype=torch.bool),
    )
    wb_cap = wb.select_units([0, 1]).with_cap(cspec)
    st_cap = st.clone()
    st_cap.mv_sat[0, 2] = 1.0
    tr, _, _ = compute_wired_port_trust_mask(wb_cap, st_cap, 0)
    assert tr[0].tolist() == [True, True, False]

    # 7. Rail-saturated, slew-saturated, and stiction-deadband inner PI -> pi_lin=False, trusted=False
    st_rail = st.clone()
    st_rail.wiring_state.integrator[0, 0] = 0.9995
    tr, pi, _ = compute_wired_port_trust_mask(wb, st_rail, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0])) == (False, False)

    st_slew = st.clone()
    st_slew.wiring_state.effective_sp[0, 0] = st_slew.yt[0, 0] + 1.0  # large err -> |u_pi0 - u| / sl_eff >= 0.95
    tr, pi, _ = compute_wired_port_trust_mask(wb, st_slew, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0])) == (False, False)

    wb_fric = wb.select_units([0, 1])
    wb_fric.P[:, :, wb_fric.lay["fs"][0] : wb_fric.lay["fs"][1]] = 0.05  # |kp| * wp_slew_nom << 2 * fs
    tr, pi, _ = compute_wired_port_trust_mask(wb_fric, st, 0)
    assert (bool(tr[0, 0]), bool(pi[0, 0])) == (False, False)

    # 8. Unstable / gain-reversed inner PI (`|Y_cl| >= 50.0` or non-finite) -> pi_lin=False, trusted=False
    wb_bad, st_bad = _make_smooth_linear_wired_batch(dtype=torch.float32, permute_slots=False, delay_outer=(0, 0), delay_direct=0, sign_flip_kp=True)
    wb_bad.wiring_spec.kp[:, 0] = -4.0
    wb_bad.wiring_spec.ti[:, 0] = 2.0
    sr_ol_bad = step_responses(wb_bad, seg=0, k=0, horizon=64, state=st_bad, apply_public_perm=False)
    sr_cl_bad, tr_bad, pi_bad = linearize_wired_closed_loop_volterra(wb_bad, st_bad, 0, sr_ol_bad, apply_public_perm=False)
    assert (bool(tr_bad[0, 0]), bool(pi_bad[0, 0])) == (False, False), "Gain-reversed unstable inner PI MUST be rejected!"
    assert torch.isfinite(sr_cl_bad.S).all(), "Sanitized S_cl MUST remain finite even when inner PI is unstable"

    # Synthetic Y_cl >= 50.0 passed directly to compute_wired_port_trust_mask
    Y_big = torch.zeros((2, 16, 6, 3))
    Y_big[0, 10, 0, 0] = 55.0
    tr_y, pi_y, _ = compute_wired_port_trust_mask(wb, st, 0, Y_cl=Y_big)
    assert (bool(tr_y[0, 0]), bool(pi_y[0, 0])) == (False, False)


def test_slice_sim_state_m2_preserves_wiring_state() -> None:
    """`_slice_sim_state_m2` cleanly preserves and slices `wiring_state`."""
    b = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=64, device="cpu")
    st = reset(b, calm=True)
    idx = torch.tensor([3, 11], dtype=torch.long)
    st_sub = _slice_sim_state_m2(st, idx)
    assert st_sub.wiring_state is not None
    assert st_sub.wiring_state.batch_size == 2
    assert torch.equal(st_sub.wiring_state.effective_sp, st.wiring_state.effective_sp[idx])


def _rollout_oracle_unit(bu: Any, *, wired_closed_loop: Optional[bool], steps: int = 384) -> tuple[float, bool]:
    st = reset(bu, calm=False)
    ora = None
    if wired_closed_loop is not None:
        ora = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True, wired_closed_loop=wired_closed_loop)
        ora.reset(bu)
    s_sign = torch.ones((bu.n, bu.nmv), dtype=torch.float32)
    stopped = (st.fail | st.tripped).clone()
    losses = torch.zeros((steps, bu.n), dtype=torch.float64)
    for k in range(steps):
        obs = observe(bu, st, k, units="normalized", unpaired=False)
        if ora is None:
            a_exec = torch.zeros((bu.n, bu.nmv), dtype=bu.dtype)
        else:
            a_raw, _ = ora.query(bu, st, k, s_sign, obs["mv_mask"].float())
            _, a_clip = compute_public_write_auth_and_clip(obs, a_raw, device=bu.device, unbatched=False, use_fp64=True)
            a_exec = (a_clip * (~stopped)[:, None].float()).to(bu.dtype)
        st, out = step(bu, st, a_exec, k, guard_mode="adaptive", calm=False, unpermute=True)
        stopped = stopped | out.fail | out.trip | (~torch.isfinite(out.loss))
        lk = out.loss.double().nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        losses[k] = torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk)
    kf = max(0, min(int(bu.k_first[0].item()), steps - 1))
    return float(losses[kf:, 0].mean().item()), bool((~stopped[0]).item())


def test_closed_loop_dev_three_broken_units_no_blowup() -> None:
    """`AdaptiveCausalOracleM2(wired_closed_loop=True)` eliminates blowup on `dev-wired-normal-12x5[3],[11]` and `dev-fault-12x5[6]`."""
    b_wn = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=384, device="cpu")
    b_ft = build_dev_diag_batch("dev-fault-12x5", n_scale=1.0, steps=384, device="cpu")
    cases = [
        ("dev-wired-normal-12x5[3]", b_wn.select_units([3])),
        ("dev-wired-normal-12x5[11]", b_wn.select_units([11])),
        ("dev-fault-12x5[6]", b_ft.select_units([6])),
    ]
    for name, bu in cases:
        loss_hold, safe_h = _rollout_oracle_unit(bu, wired_closed_loop=None, steps=384)
        loss_leg, safe_l = _rollout_oracle_unit(bu, wired_closed_loop=False, steps=384)
        loss_cl, safe_c = _rollout_oracle_unit(bu, wired_closed_loop=True, steps=384)
        assert safe_c, f"{name}: closed-loop oracle MUST remain 100% safe"
        assert loss_cl < loss_leg, f"{name}: closed-loop oracle ({loss_cl:.2f}) MUST beat legacy ({loss_leg:.2f})"
        if loss_leg > loss_hold:
            # Units where legacy open-loop blows up worse than Hold (wired[3], fault[6]) must drop >25%
            assert loss_cl < loss_leg * 0.75, f"{name}: expected strong loss reduction vs legacy ({loss_cl:.2f} vs {loss_leg:.2f})"
        else:
            # Post-W13 SIMC inner-PI stability already prevents legacy blowup on wired[11] (36.20 < Hold 53.35)
            assert loss_cl < loss_hold * 0.70, f"{name}: expected strong loss reduction vs Hold ({loss_cl:.2f} vs {loss_hold:.2f})"
        assert loss_cl < loss_hold, f"{name}: closed-loop oracle ({loss_cl:.2f}) MUST beat Hold ({loss_hold:.2f})"


def test_m6_trainer_wired_closed_loop_aux_and_oracle_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `M6Trainer` uses closed-loop `aux_oracle` (`trusted_pub` in `mm_aux`, zero QP solves) and opt-in `wired_closed_loop_oracle`."""
    from aio.m2_net import AIOM2Net
    import aio.m6.trainer as m6_tr
    from scripts.train_m6 import build_arg_parser as m6_ap, build_m6_train_config_from_args
    from scripts.train_m6_priv_teacher import build_arg_parser as priv_ap

    # 1. CLI flags parse cleanly and preserve defaults
    cfg_def = build_m6_train_config_from_args(m6_ap().parse_args([]))
    assert cfg_def.wired_closed_loop_aux is True and cfg_def.wired_closed_loop_oracle is False
    cfg_ov = build_m6_train_config_from_args(m6_ap().parse_args(["--no-wired-closed-loop-aux", "--wired-closed-loop-oracle"]))
    assert cfg_ov.wired_closed_loop_aux is False and cfg_ov.wired_closed_loop_oracle is True
    assert priv_ap().parse_args([]).wired_closed_loop_oracle is False
    assert priv_ap().parse_args(["--wired-closed-loop-oracle"]).wired_closed_loop_oracle is True

    # 2. Non-oracle Phase 1 (`omniplan`) with `aux_coef=0.25` uses `aux_oracle(wired_closed_loop=True)`, zero QP solves,
    #    and trusts healthy `outer_pi_sp` ports in `aux_trusted_mask` instead of masking all `outer_pi_sp` ports out!
    def _build_mixed_wired(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        wb, st = _make_smooth_linear_wired_batch(seed=tkt.env_seed, dtype=torch.float32, permute_slots=True, delay_outer=(0, 1), delay_direct=0)
        return wb.to(device=device), st.to(device=device), {"wired": True}

    tkt = SearchTicket(
        0, "hflash_linear", 0, "standard_v2", "12x5", (6, 3, 0, 0), None, None, None,
        "full", 0, "zero", False, True, 2, 920_720_901, 920_720_902, 920_720_903,
    )
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    seen_flags: list[bool] = []

    class _SpyAuxOracle(orig_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_flags.append(bool(kwargs.get("wired_closed_loop", False)))
            super().__init__(*args, **kwargs)

        def query(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Non-oracle aux_oracle MUST NEVER call query()!")

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpyAuxOracle)
    torch.manual_seed(7001)
    tiny_omni = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()
    cfg_omni = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "omni_wcl"), seed=7002, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="omniplan", phase1_teacher_ckpt="<mem>", aux_coef=0.25,
        phase1_iters=1, phase1_batch_size=2, episode_steps=8, max_prehistory=0, updates_per_iter=1,
        update_micro_batch=2, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_omni = M6Trainer(cfg_omni, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_mixed_wired, phase1_teacher_policy=tiny_omni)
    traj_o, _ = tr_omni.phase1_collect(1, p_student=0.0)
    assert seen_flags == [True], "aux_oracle MUST be instantiated with wired_closed_loop=True by default"
    assert "aux_trusted_mask" in traj_o
    opi_o = traj_o["outer_pi_bm"][:, None, :].expand_as(traj_o["aux_trusted_mask"])
    assert bool(traj_o["aux_trusted_mask"][opi_o].any().item()), "Healthy outer_pi_sp ports MUST be trusted for closed-loop aux!"
    tr_omni.recent_ring.append(traj_o)
    us_o = tr_omni.phase1_update(lr_now=1e-4)
    assert us_o["loss_aux"] > 0.0 and torch.isfinite(torch.tensor(us_o["loss_aux"]))

    # 3. Opt-in `wired_closed_loop_oracle=True` with `phase1_teacher="oracle"` unlocks trusted `outer_pi_sp` ports
    #    once Art. 3 identifiability holds (`k_sim >= BLIND_START=40`), while keeping them masked for `k_sim < 40`!
    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", orig_cls)
    tkt_post40 = SearchTicket(
        0, "hflash_linear", 0, "standard_v2", "12x5", (6, 3, 0, 0), None, None, None,
        "full", 40, "zero", False, True, 2, 920_720_901, 920_720_902, 920_720_903,
    )
    cfg_ora = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "ora_wcl"), seed=7003, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="oracle", aux_coef=0.25, wired_closed_loop_oracle=True,
        phase1_iters=1, phase1_batch_size=2, episode_steps=8, max_prehistory=40, updates_per_iter=1,
        update_micro_batch=2, oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_ora = M6Trainer(cfg_ora, ticket_sampler=lambda _i, _c: tkt_post40, batch_builder=_build_mixed_wired)
    traj_r, _ = tr_ora.phase1_collect(1, p_student=0.0)
    opi_r = traj_r["outer_pi_bm"][:, None, :].expand_as(traj_r["action_mask"])
    assert bool(traj_r["action_mask"][opi_r].any().item()), "Opt-in wired_closed_loop_oracle=True MUST unlock trusted outer_pi_sp action labels post-BLIND_START!"
    tr_ora.recent_ring.append(traj_r)
    us_r = tr_ora.phase1_update(lr_now=1e-4)
    assert us_r["loss_total"] > 0.0 and torch.isfinite(torch.tensor(us_r["loss_total"]))


def test_calm_free_response_wired_linear_exact_parity() -> None:
    """`calm_free_response_wired_linear` matches `_calm_free_response_exact_steps` across FP64/FP32, in-flight queues, curve kinds, and ZERO_DELTA_HOLD_LAST_SENT fallback."""
    # 1. Smooth linear wired batch with active non-grouped in-flight packets (FP64 & FP32)
    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
        wb, st = _make_smooth_linear_wired_batch(dtype=dtype, permute_slots=True, delay_outer=(1, 2), delay_direct=1)
        st_cur = st.clone()
        for k in range(3):
            a = torch.tensor([[0.15, -0.10, 0.12], [-0.08, 0.14, -0.11]], dtype=dtype)
            st_cur, _ = step_pure(wb, st_cur, a, k, guard_mode="fixed", calm=False, unpermute=False)
        assert bool(st_cur.wiring_state.in_flight.valid.any().item()), "Expected active in-flight packets for inline flush test"
        fz = wb.freeze_at(3)
        y_ex = _calm_free_response_exact_steps(fz, st_cur, 3, 40)
        y_fa = calm_free_response_wired_linear(fz, st_cur, 3, 40)
        err = float((y_ex - y_fa).abs().max().item())
        assert err < tol, f"dtype={dtype}: calm_free_response_wired_linear err={err:.3e} >= tol={tol}"

        # Per-row fallback when ZERO_DELTA_HOLD_LAST_SENT has last_sent_target != effective target on unit 0 only
        wb_zdp = wb.select_units([0, 1])
        wb_zdp.wiring_spec.zero_delta_policy_id[:, 0] = ZERO_DELTA_HOLD_LAST_SENT
        st_zdp = st_cur.clone()
        st_zdp.wiring_state.last_sent_target[0, 0] = st_zdp.wiring_state.effective_sp[0, 0] + 0.25
        fz_zdp = wb_zdp.freeze_at(3)
        y_ex_z = _calm_free_response_exact_steps(fz_zdp, st_zdp, 3, 24)
        y_fa_z = calm_free_response_wired_linear(fz_zdp, st_zdp, 3, 24)
        err_z = float((y_ex_z - y_fa_z).abs().max().item())
        assert err_z < tol, f"dtype={dtype} ZDP partial fallback err={err_z:.3e} >= tol={tol}"

    # 2. Wired independent_stitch batch covering all 4 curve_kinds {0,1,2,3}, stiction, warp, and outer_pi_sp
    cfg = M6TrainConfig(size="flagship", out_dir="/tmp/m6_test_calm", seed=6101, device="cpu", phase1_teacher="oracle", wired_closed_loop_oracle=True)
    t11_wo = replace(sample_search_ticket(11, cfg.to_phase1_ticket_config()), use_work_order=True)
    b_st, st_st, _ = build_batch_for_search_ticket(t11_wo, steps=48, device="cpu")
    b6 = b_st.select_units(list(range(6)))
    st6 = st_st.select_units(list(range(6)))
    g = torch.Generator().manual_seed(1234)
    for k in range(4):
        a = 0.08 * torch.randn((b6.n, b6.nmv), generator=g, dtype=b6.dtype)
        st6, _ = step(b6, st6, a, k, guard_mode="adaptive_fast", calm=False, unpermute=True)
    fz6 = b6.freeze_at(4)
    y_ex6 = _calm_free_response_exact_steps(fz6, st6, 4, 32)
    y_fa6 = calm_free_response_wired_linear(fz6, st6, 4, 32)
    err6 = float((y_ex6 - y_fa6).abs().max().item())
    assert err6 < 1e-4, f"stitch_24x24 wired calm parity err={err6:.3e} >= 1e-4"


def test_block_diagonal_and_fast_dmc_solver_parity() -> None:
    """`_BlockDiagonalDMCSolver` + `_fast_dmc_solve` + partial-row `_update_dmc_solver_rows` match dense `DMCSolver` including Huber linear-tail zones."""
    torch.manual_seed(4242)
    B, P, C, M = 4, 48, 6, 5
    # Construct exact 2-component block-diagonal step response: block 0 = CVs [0,1,2] x MVs [0,1], block 1 = CVs [3,4,5] x MVs [2,3,4]
    S = torch.zeros((B, P + 1, C, M), dtype=torch.float64)
    t_ax = torch.linspace(0.0, 1.0, P + 1, dtype=torch.float64)[None, :, None, None]
    G0 = torch.randn((B, 3, 2), dtype=torch.float64) * 0.8 + 0.5
    G1 = torch.randn((B, 3, 3), dtype=torch.float64) * 0.7 - 0.3
    S[:, :, 0:3, 0:2] = (1.0 - torch.exp(-3.0 * t_ax)) * G0[:, None, :, :]
    S[:, :, 3:6, 2:5] = (1.0 - torch.exp(-2.5 * t_ax)) * G1[:, None, :, :]

    comps = _find_bipartite_components(S)
    assert comps == [([0, 1, 2], [0, 1]), ([3, 4, 5], [2, 3, 4])]

    # Same move grid MT across [36, 48, 40, 48], but different zone-lag counts nz(36) < nz(48)!
    hvec = torch.tensor([36, 48, 40, 48], dtype=torch.long)
    integ = torch.zeros((B, C), dtype=torch.bool)
    zwr = torch.full((B, C), 4.0, dtype=torch.float64)
    ms = torch.full((B,), 0.45, dtype=torch.float64)

    slv_dense = DMCSolver(
        S, horizon=P, horizon_vec=hvec, move_suppression=ms, zone_backoff=0.2,
        use_steady_layer=True, integ=integ, zone_weight_ratio=zwr, fast_cuda_f32=False,
    )
    slv_blk = _make_dmc_solver(
        S, horizon=P, horizon_vec=hvec, move_suppression=ms, zone_backoff=0.2,
        use_steady_layer=True, integ=integ, zone_weight_ratio=zwr, fast_cuda_f32=False, decompose_blocks=True,
    )
    assert isinstance(slv_blk, _BlockDiagonalDMCSolver)

    # Mix of tracked CVs and deep-violation Huber linear-tail zone CVs (|z_viol| >> huber)
    yf = torch.randn((B, P, C), dtype=torch.float64) * 0.5
    yf[:, :, 2] += 12.0   # severe upper zone violation -> linear Huber tail
    yf[:, :, 5] -= 10.0   # severe lower zone violation -> linear Huber tail
    y_tgt = torch.zeros((B, C), dtype=torch.float64)
    trk = torch.tensor([[True, True, False, True, True, False]] * B)
    zon = ~trk
    pri = torch.ones((B, C), dtype=torch.float64)
    cm = torch.ones((B, C), dtype=torch.float64)
    z_lo = torch.full((B, C), -1.0, dtype=torch.float64)
    z_hi = torch.full((B, C), 1.0, dtype=torch.float64)
    u_lo = torch.full((B, M), -4.0, dtype=torch.float64)
    u_hi = torch.full((B, M), 4.0, dtype=torch.float64)
    mm = torch.ones((B, M), dtype=torch.float64)

    a_ref = slv_dense.solve(
        yf, y_target=y_tgt, cv_is_tracked=trk, cv_is_zone=zon, cv_priority=pri,
        cv_mask=cm, z_lo=z_lo, z_hi=z_hi, u_lo_rel=u_lo, u_hi_rel=u_hi, mv_mask=mm, full_plan=False,
    )
    a_fast_dense = _fast_dmc_solve(
        slv_dense, yf, y_target=y_tgt, cv_is_tracked=trk, cv_is_zone=zon, cv_priority=pri,
        cv_mask=cm, z_lo=z_lo, z_hi=z_hi, u_lo_rel=u_lo, u_hi_rel=u_hi, mv_mask=mm, full_plan=False,
    )
    a_blk = slv_blk.solve(
        yf, y_target=y_tgt, cv_is_tracked=trk, cv_is_zone=zon, cv_priority=pri,
        cv_mask=cm, z_lo=z_lo, z_hi=z_hi, u_lo_rel=u_lo, u_hi_rel=u_hi, mv_mask=mm, full_plan=False,
    )
    assert float((a_ref - a_fast_dense).abs().max().item()) < 5e-3, f"fast_dmc_solve vs DMCSolver diff={float((a_ref - a_fast_dense).abs().max()):.3e}"
    assert float((a_fast_dense - a_blk).abs().max().item()) < 1e-6, f"block-diagonal vs dense diff={float((a_fast_dense - a_blk).abs().max()):.3e}"

    # Verify partial-row update when updated subset has smaller max(horizon_vec) (nz_src < nz_dst padding regression!)
    sub_idx = torch.tensor([0, 2], dtype=torch.long)  # hvec=[36, 40] < global max 48
    S_new = S.clone()
    S_new[sub_idx] *= 1.15
    assert slv_blk.can_update_rows(S_new[sub_idx])
    slv_blk.update_rows(sub_idx, S_new[sub_idx], integ[sub_idx], zwr[sub_idx])
    _update_dmc_solver_rows(slv_dense, sub_idx, S_new[sub_idx], integ[sub_idx], zwr[sub_idx])
    slv_fresh = _make_dmc_solver(
        S_new, horizon=P, horizon_vec=hvec, move_suppression=ms, zone_backoff=0.2,
        use_steady_layer=True, integ=integ, zone_weight_ratio=zwr, fast_cuda_f32=False, decompose_blocks=True,
    )
    a_upd = slv_blk.solve(
        yf, y_target=y_tgt, cv_is_tracked=trk, cv_is_zone=zon, cv_priority=pri,
        cv_mask=cm, z_lo=z_lo, z_hi=z_hi, u_lo_rel=u_lo, u_hi_rel=u_hi, mv_mask=mm, full_plan=True,
    )
    a_fr = slv_fresh.solve(
        yf, y_target=y_tgt, cv_is_tracked=trk, cv_is_zone=zon, cv_priority=pri,
        cv_mask=cm, z_lo=z_lo, z_hi=z_hi, u_lo_rel=u_lo, u_hi_rel=u_hi, mv_mask=mm, full_plan=True,
    )
    assert float((a_upd - a_fr).abs().max().item()) < 1e-6, "Partial-row updated block solver must match fresh rebuild"


def test_replan_schedule_and_cli_student_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--oracle-replan-every-stu`, `--oracle-stu-dev-tol`, per-unit `set_replan_schedule`, and mixed `p_student` wiring in `M6Trainer`."""
    from aio.m2_net import AIOM2Net
    import aio.m6.trainer as m6_tr
    from scripts.train_m6 import build_arg_parser as m6_ap, build_m6_train_config_from_args

    cfg_def = build_m6_train_config_from_args(m6_ap().parse_args([]))
    assert cfg_def.oracle_replan_every == 2
    assert cfg_def.oracle_replan_every_stu == 1
    assert abs(cfg_def.oracle_stu_dev_tol - 0.35) < 1e-9

    cfg_ov = build_m6_train_config_from_args(m6_ap().parse_args(["--oracle-replan-every-stu", "2", "--oracle-stu-dev-tol", "0.25"]))
    assert cfg_ov.oracle_replan_every_stu == 2
    assert abs(cfg_ov.oracle_stu_dev_tol - 0.25) < 1e-9

    # Verify M6Trainer wires mixed student/oracle schedule when 0 < p_student < 1
    def _build_wired4(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        wb2, st2 = _make_smooth_linear_wired_batch(seed=tkt.env_seed, dtype=torch.float32, permute_slots=False, delay_outer=(0, 1), delay_direct=0)
        idx4 = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        return wb2.select_units(idx4).to(device=device), _slice_sim_state_m2(st2, idx4).to(device=device), {"wired": True}

    tkt = SearchTicket(
        0, "hflash_linear", 0, "standard_v2", "12x5", (6, 3, 0, 0), None, None, None,
        "full", 0, "zero", False, True, 4, 920_720_901, 920_720_902, 920_720_903,
    )
    orig_cls = m6_tr.AdaptiveCausalOracleM2
    seen_schedules: list[tuple[int, list[int], float]] = []

    class _SpySchedOracle(orig_cls):
        def set_replan_schedule(self, replan_every_vec: Any, *, student_mask: Any = None, stu_dev_replan_tol: float = 0.0) -> None:
            seen_schedules.append((self.replan_every, replan_every_vec.detach().cpu().tolist(), float(stu_dev_replan_tol)))
            super().set_replan_schedule(replan_every_vec, student_mask=student_mask, stu_dev_replan_tol=stu_dev_replan_tol)

    monkeypatch.setattr(m6_tr, "AdaptiveCausalOracleM2", _SpySchedOracle)
    cfg = M6TrainConfig(
        size="small", out_dir=str(tmp_path / "stu_sched"), seed=7010, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="oracle", wired_closed_loop_oracle=True,
        oracle_replan_every=4, oracle_replan_every_stu=2, oracle_stu_dev_tol=0.25,
        phase1_iters=1, phase1_batch_size=4, episode_steps=8, max_prehistory=0, updates_per_iter=1,
        update_micro_batch=4, oracle_horizon=24, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr = M6Trainer(cfg, ticket_sampler=lambda _i, _c: tkt, batch_builder=_build_wired4)
    # Force exact 2 student units + 2 oracle units via deterministic p_student=0.5
    traj, _ = tr.phase1_collect(1, p_student=0.5)
    assert len(seen_schedules) == 1
    base_r, r_vec, tol_s = seen_schedules[0]
    assert base_r == 4 and abs(tol_s - 0.25) < 1e-9
    assert set(r_vec) <= {2, 4} and (2 in r_vec) and (4 in r_vec)
    assert torch.isfinite(traj["oracle_a_can"]).all()


def test_get_calm_step_fns_multi_shape_compile_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA compile helper must raise Dynamo cache limits and never use fullgraph=True (prevents FailOnRecompileLimitHit across multi-shape training)."""
    import aio.wired_linear as wl

    monkeypatch.setattr(wl, "_COMPILED_CALM_STEPS", None)
    seen_kwargs: list[dict[str, Any]] = []

    def _fake_compile(fn: Any, **kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    fns = wl._get_calm_step_fns(True)
    assert len(fns) == 2 and len(seen_kwargs) == 2
    for kw in seen_kwargs:
        assert kw.get("dynamic") is True
        assert kw.get("fullgraph") is False
    dyn_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    if dyn_cfg is not None and hasattr(dyn_cfg, "cache_size_limit"):
        assert int(dyn_cfg.cache_size_limit) >= 128
    monkeypatch.setattr(wl, "_COMPILED_CALM_STEPS", None)


def test_m61c_dagger_soft_compression_untrusted_outer_pi_hold_and_l_rail(tmp_path: Path) -> None:
    """Verify Fix A:
      1. DAgger soft-compression caps student-rolled oracle targets via 0.55*tanh(a/0.55) while
         leaving p_student=0.0 Oracle-rolled units 100% untouched.
      2. wired_closed_loop_oracle=True keeps untrusted outer_pi_sp ports IN action_mask with exact
         0.0 Hold supervision AND soft-caps trusted outer_pi_sp targets via 0.35*tanh(a/0.35).
      3. phase1_update l_rail penalizes |mu| > 1.65 (zero for |mu| <= 1.65, active at |mu| = 2.2).
    """
    # 1. Build a smooth wired batch with large CV error so Oracle commands full rail moves (~±1.0),
    #    with MV 0 = trusted outer_pi_sp, MV 1 = untrusted outer_pi_sp (stiction-deadband inner PI:
    #    write-authorized auth=True yet ~fric_ok => tr_step=False), and MV 2 = direct_actuator.
    def _build_large_err_wired(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        wb, st = _make_smooth_linear_wired_batch(
            seed=tkt.env_seed, dtype=torch.float32, permute_slots=False, delay_outer=(0, 0), delay_direct=0
        )
        # Put MV 1 (outer_pi_sp) in inner-PI stiction deadband -> auth=True yet tr_step=False throughout!
        wb.P[:, :, wb.lay["fs"][0] + 1] = 0.05
        # Apply a large setpoint error on CVs 0, 1, 2 so Oracle wants strong moves on MV 0 and MV 2
        st = st.clone()
        st.yt[:, 0] = st.yt[:, 0] - 3.0
        st.yt[:, 1] = st.yt[:, 1] + 3.0
        st.yt[:, 2] = st.yt[:, 2] - 3.0
        return wb.to(device=device), st.to(device=device), {"wired": True}

    tkt_post40 = SearchTicket(
        0, "hflash_linear", 0, "standard_v2", "12x5", (6, 3, 0, 0), None, None, None,
        "full", 40, "zero", False, True, 2, 920_720_901, 920_720_902, 920_720_903,
    )

    def _make_tr(sub: str, *, wcl_ora: bool) -> M6Trainer:
        cfg = M6TrainConfig(
            size="small", out_dir=str(tmp_path / sub), seed=7101, device="cpu", bf16=False, grad_ckpt=False,
            stage="phase1", phase1_teacher="oracle", aux_coef=0.0, wired_closed_loop_oracle=wcl_ora,
            exec_noise_std=0.0, exec_noise_prob=0.0,
            phase1_iters=1, phase1_batch_size=2, episode_steps=8, max_prehistory=40, updates_per_iter=1,
            update_micro_batch=2, oracle_horizon=32, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
        )
        return M6Trainer(cfg, ticket_sampler=lambda _i, _c: tkt_post40, batch_builder=_build_large_err_wired)

    # A. Non-WCL oracle: p_student=0.0 leaves direct MV 2 untouched (>0.75); p_student=1.0 compresses strictly <= 0.55!
    tr_nw = _make_tr("nw", wcl_ora=False)
    traj_orc, _ = tr_nw.phase1_collect(1, p_student=0.0)
    traj_stu, _ = tr_nw.phase1_collect(1, p_student=1.0)
    assert float(traj_orc["oracle_a_can"][:, :, 2].abs().max().item()) > 0.75, "Oracle-rolled unit must stay uncompressed"
    assert float(traj_stu["oracle_a_can"][:, :, 2].abs().max().item()) <= 0.55 + 1e-6, "Student-rolled DAgger target must be <= 0.55"
    assert float(traj_stu["oracle_a_can"][:, :, 2].abs().max().item()) > 0.30, "Compressed target must retain strong proportional recovery"

    # B. WCL oracle (wired_closed_loop_oracle=True):
    #    - MV 1 (untrusted outer_pi_sp): IN action_mask with exact 0.0 Hold target!
    #    - MV 0 (trusted outer_pi_sp): IN action_mask with target soft-capped <= 0.35!
    #    - MV 2 (direct): untouched on p_student=0.0 (>0.75), compressed <= 0.55 on p_student=1.0!
    tr_wcl = _make_tr("wcl", wcl_ora=True)
    traj_w0, _ = tr_wcl.phase1_collect(1, p_student=0.0)
    traj_w1, _ = tr_wcl.phase1_collect(1, p_student=1.0)
    for tag, trj in (("p_stu=0", traj_w0), ("p_stu=1", traj_w1)):
        assert bool(trj["outer_pi_bm"][:, 0].all().item()) and bool(trj["outer_pi_bm"][:, 1].all().item())
        assert not bool(trj["outer_pi_bm"][:, 2].any().item())
        # Untrusted outer_pi_sp (MV 1) MUST be in action_mask with exact 0.0 target!
        assert bool(trj["action_mask"][:, :, 1].all().item()), f"[{tag}] untrusted outer_pi_sp MUST stay in action_mask"
        assert float(trj["oracle_a_can"][:, :, 1].abs().max().item()) == 0.0, f"[{tag}] untrusted outer_pi_sp target MUST be 0.0"
        # Trusted outer_pi_sp (MV 0) MUST be in action_mask and soft-capped <= 0.35!
        assert bool(trj["action_mask"][:, :, 0].any().item()), f"[{tag}] trusted outer_pi_sp MUST be in action_mask"
        assert float(trj["oracle_a_can"][:, :, 0].abs().max().item()) <= 0.35 + 1e-6, f"[{tag}] trusted outer_pi_sp target must be <= 0.35"
        assert float(trj["oracle_a_can"][:, :, 0].abs().max().item()) > 0.05, f"[{tag}] trusted outer_pi_sp target must stay active"
    assert float(traj_w0["oracle_a_can"][:, :, 2].abs().max().item()) > 0.75
    assert float(traj_w1["oracle_a_can"][:, :, 2].abs().max().item()) <= 0.55 + 1e-6

    # B2. Pre-BLIND_START (pre=0, k_sim=0..7, prior_mode="full"): untrusted outer_pi_sp (MV 1) ALREADY
    #     gets explicit 0.0 Hold supervision, while trusted outer_pi_sp (MV 0, unknown sign) never leaks
    #     non-zero targets before BLIND_START (any active tick on MV 0 is transient untrusted slew-sat Hold=0.0)!
    tkt_pre0 = replace(tkt_post40, prehistory_steps=0)
    tr_wcl_pre0 = M6Trainer(
        replace(tr_wcl.cfg, out_dir=str(tmp_path / "wcl_pre0"), max_prehistory=0),
        ticket_sampler=lambda _i, _c: tkt_pre0, batch_builder=_build_large_err_wired,
    )
    traj_pre0, _ = tr_wcl_pre0.phase1_collect(1, p_student=0.0)
    assert bool(traj_pre0["action_mask"][:, :, 1].all().item())
    assert float(traj_pre0["oracle_a_can"][:, :, 1].abs().max().item()) == 0.0
    mv0_pre0_m = traj_pre0["action_mask"][:, :, 0]
    if bool(mv0_pre0_m.any().item()):
        assert float(traj_pre0["oracle_a_can"][:, :, 0][mv0_pre0_m].abs().max().item()) == 0.0

    # C. Tighter l_rail (threshold 1.65, coef 1e-2) in phase1_update:
    #    Force constant policy mu_phys via mu_head bias (zero weights, single-slot MVs) and match
    #    oracle_a_can = tanh(mu) so l_pi == 0 exactly and loss_total == l_rail!
    import math
    tr_rail = _make_tr("rail", wcl_ora=False)
    with torch.no_grad():
        tr_rail.policy.mu_head[3].weight.zero_()
    base_traj = {
        **traj_orc,
        "dual_mv": torch.zeros_like(traj_orc["dual_mv"]),
        "action_mask": torch.ones_like(traj_orc["action_mask"]),
        "dir_known": torch.ones_like(traj_orc["dir_known"]),
    }

    def _eval_l_rail_at(mu_val: float) -> tuple[float, float]:
        with torch.no_grad():
            tr_rail.policy.mu_head[3].bias.fill_(mu_val)
        ora_match = torch.full_like(base_traj["oracle_a_can"], math.tanh(mu_val))
        tr_rail.recent_ring.clear()
        tr_rail.recent_ring.append({**base_traj, "oracle_a_can": ora_match})
        upd = tr_rail.phase1_update(lr_now=0.0)
        return float(upd["loss_total"]), float(upd["loss_pi"])

    tot_15, pi_15 = _eval_l_rail_at(1.50)
    tot_22, pi_22 = _eval_l_rail_at(2.20)
    assert pi_15 < 1e-6 and tot_15 < 1e-6, f"Expected zero l_rail at |mu|=1.50 <= 1.65, got {tot_15:.6f}"
    expected_22 = 1e-2 * (2.20 - 1.65) ** 2
    assert pi_22 < 1e-6
    assert tot_22 == pytest.approx(expected_22, rel=1e-2), f"Expected l_rail={expected_22:.6f} at |mu|=2.20, got {tot_22:.6f}"
