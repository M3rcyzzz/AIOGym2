"""Rigorous verification tests for Cascade Actual-Write-Point Closed-Loop Volterra Linearizer & Per-Port Trust Gate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_env import AdaptiveCausalOracleM2, _slice_sim_state_m2
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m5_search.engine import SearchTicket
from aio.m6.trainer import M6TrainConfig, M6Trainer
from aio.wired_linear import compute_wired_port_trust_mask, linearize_wired_closed_loop_volterra
from hflash.control.dmc import _permute_mv, step_responses
from hflash.core.step import observe, reset, step, step_pure
from hflash.core.types import CapSpec, FAULT_SLEW_DEGRADE, FAULT_STICK, FaultSpec, L_FAIL
from hflash.plants import prior as PR
from hflash.wiring import (
    ChannelWiringSpec,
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
        assert loss_cl < loss_leg * 0.75, f"{name}: expected strong loss reduction vs legacy ({loss_cl:.2f} vs {loss_leg:.2f})"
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
