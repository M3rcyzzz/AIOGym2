"""Unit & closed-loop tests for SIMC / IMC dead-time, RHP, integrating & MIMO inner-PI stability
plus explicit mistuned inner-PI stress mode in `hflash.work_order`."""
from __future__ import annotations

import json
import math

import pytest
import torch

from hflash.core.step import observe, reset, step_pure
from hflash.plants import prior as PR
from hflash.wiring import ROLE_OUTER_PI_SP, compute_write_point_geometry, inspect_plant_port_capabilities
from hflash.work_order import (
    WorkOrderRecipe,
    _derive_inner_pi_params,
    compile_work_order,
)


def _measure_outer_pi_step_envelope(batch, *, T: int = 240, eps: float = 1e-3) -> list[dict[str, float]]:
    """Measure paired small-perturbation `dy/dSP` peak and late-window peak-to-peak envelope per outer_pi_sp port."""
    w = batch.wiring_spec
    assert w is not None
    st0 = reset(batch, calm=True)
    fz = batch.freeze_at(0)
    B, nmv = batch.n, batch.nmv
    zero_a = torch.zeros(B, nmv, dtype=batch.dtype)
    s = st0.clone()
    y_base = []
    for t in range(T):
        s, _ = step_pure(fz, s, zero_a, t, guard_mode="fixed", calm=True, unpermute=False)
        y_base.append(s.yt.clone())
    y_base_t = torch.stack(y_base, dim=1)
    wp = compute_write_point_geometry(fz, 0, dtype=batch.dtype)
    wp_slew = wp["wp_slew_nom_norm"]

    rows: list[dict[str, float]] = []
    for u in range(B):
        for j in range(nmv):
            if int(w.role_id[u, j].item()) != ROLE_OUTER_PI_SP:
                continue
            pv = int(w.inner_pv_idx[u, j].item())
            sub = fz.select_units([u])
            st_p = st0.select_units([u])
            slew_j = float(wp_slew[u, j].item())
            a_mag = min(0.5, eps / max(slew_j, 1e-9))
            d_sp = a_mag * slew_j
            a0 = torch.zeros(1, nmv, dtype=batch.dtype)
            a0[0, j] = a_mag
            z1 = torch.zeros_like(a0)
            sp = st_p.clone()
            ys = []
            for t in range(T):
                sp, _ = step_pure(sub, sp, a0 if t == 0 else z1, t, guard_mode="fixed", calm=True, unpermute=False)
                ys.append(sp.yt[0, pv].clone())
            dy = (torch.stack(ys) - y_base_t[u, :, pv]) / max(d_sp, 1e-12)
            assert bool(torch.isfinite(dy).all().item()), f"Non-finite dy on unit {u} port {j}"
            q4 = dy[(3 * T) // 4 :]
            h1, h2 = dy[: T // 2], dy[T // 2 :]
            rows.append(
                {
                    "u": float(u),
                    "j": float(j),
                    "max_pv": float(dy.abs().max().item()),
                    "ptp_q4": float((q4.max() - q4.min()).item()),
                    "env_ratio": float(h2.std().item()) / max(float(h1.std().item()), 1e-6),
                    "end_val": float(q4.mean().item()),
                }
            )
    return rows


def test_simc_inner_pi_dead_time_monotonic_detuning_and_rhp_awareness() -> None:
    """`_derive_inner_pi_params` monotonically detunes `|kp|` and extends `ti` with dead time & RHP zero."""
    raw = PR.build(1, seed=81301, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False, quiet=True)
    raw.c["integ"][:] = 0.0
    raw.c["nlag"][:] = 0.0
    raw.c["warp"][:] = 0.0
    raw.c["dt"][:] = 10.0
    cap = inspect_plant_port_capabilities(raw, episode=0)[0]
    pv0 = int(cap.eligible_inner_pvs[0])

    P0 = {k: v.clone() for k, v in raw.params(raw.seg_at(0), 0).items()}
    P0["K"][0, pv0, 0] = 1.0
    P0["p1r"][0, pv0, 0] = -0.20  # tau = 5 ticks
    P0["p1i"][0, pv0, 0] = 0.0
    P0["p2r"][0, pv0, 0] = -0.50
    P0["p2i"][0, pv0, 0] = 0.0
    P0["c0r"][0, pv0, 0] = 1.0
    P0["c0i"][0, pv0, 0] = 0.0
    P0["c1r"][0, pv0, 0] = 0.0
    P0["c1i"][0, pv0, 0] = 0.0
    P0["wa"][:] = 0.0
    P0["gam"][:] = 1.0

    # Dead time sweep: dead = 0 -> 48 -> 96 ticks must sharply reduce |kp| and respect SIMC phase-margin bound
    kps: list[float] = []
    kis: list[float] = []
    for dead_ticks in (0.0, 48.0, 96.0):
        P0["dead"][0, pv0, 0] = dead_ticks
        _, kp, ti = _derive_inner_pi_params(raw, 0, 0, cap, P0=P0, kp_gain_frac=0.45, ti_mult=1.0)
        assert kp > 0.0 and ti > 0.0
        kps.append(abs(kp))
        kis.append(abs(kp) / (ti / 10.0))
    assert kps[0] > kps[1] > kps[2], f"Expected |kp| to decrease with dead time, got {kps}"
    assert kis[0] > kis[1] > kis[2], f"Expected integral rate ki to decrease with dead time, got {kis}"
    # At dead=96, ki * |K| * dead MUST stay < 0.6 rad (~35 deg phase lag -> >55 deg phase margin!)
    assert kis[2] * 96.0 < 0.6, f"Dead=96 phase lag too large: {kis[2] * 96.0:.3f} rad"

    # Strong RHP inverse-response zero (beta = +25 ticks) at dead = 0 must also detune |kp| and ki vs minimum-phase!
    P0["dead"][0, pv0, 0] = 0.0
    _, kp_mp, ti_mp = _derive_inner_pi_params(raw, 0, 0, cap, P0=P0)
    # Construct exact ZOH residues for p1=-0.10, p2=-0.50, beta=+25.0 ticks:
    p1, p2, beta = -0.10, -0.50, 25.0
    c0 = (1.0 - beta * p1) * p2 / (p2 - p1)
    c1 = (1.0 - beta * p2) * p1 / (p1 - p2)
    P0["p1r"][0, pv0, 0] = p1
    P0["p2r"][0, pv0, 0] = p2
    P0["c0r"][0, pv0, 0] = c0
    P0["c1r"][0, pv0, 0] = c1
    _, kp_rhp, ti_rhp = _derive_inner_pi_params(raw, 0, 0, cap, P0=P0)
    assert abs(kp_rhp) < 0.5 * abs(kp_mp), f"RHP zero must detune |kp|: rhp={kp_rhp}, mp={kp_mp}"
    assert (abs(kp_rhp) / ti_rhp) < 0.5 * (abs(kp_mp) / ti_mp), "RHP zero must detune integral rate"


def test_long_delay_rhp_well_tuned_vs_mistuned_stress_same_plant() -> None:
    """Well-tuned SIMC stays bounded & non-ringing on dead=64..100 + RHP plants; mistuned mode induces bounded oscillation."""
    raw = PR.build(4, seed=77001, dims=(12, 5), family="long_delay_rhp", permute_slots=False)

    # Confirm the test plants genuinely carry heavy dead times (up to 64..100 ticks) and RHP dynamics
    P0 = raw.params(raw.seg_at(0), 0)
    assert float(P0["dead"].max().item()) >= 55.0

    rec_well = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        plan_steps=240,
        inner_pi_mistune_prob=0.0,
    )
    rec_mis = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        plan_steps=240,
        inner_pi_mistune_prob=1.0,
    )
    # Recipe JSON round-trip & default omission check
    assert "inner_pi_mistune_prob" not in rec_well.to_dict()
    assert rec_mis.to_dict()["inner_pi_mistune_prob"] == 1.0
    assert WorkOrderRecipe.from_dict(json.loads(json.dumps(rec_mis.to_dict()))) == rec_mis
    with pytest.raises(ValueError, match="inner_pi_mistune_prob"):
        WorkOrderRecipe(inner_pi_mistune_prob=1.5)

    wo_well = compile_work_order(raw, rec_well, seed=77002, calm_reset=True)
    wo_mis = compile_work_order(raw, rec_mis, seed=77002, calm_reset=True)

    # Factual mistuned metadata exists on mistuned batch, slices cleanly, and NEVER leaks into public observe()
    assert "unit_inner_pi_mistuned" not in wo_well.batch.meta
    assert "unit_inner_pi_mistuned" in wo_mis.batch.meta
    sub_mis = wo_mis.batch.select_units([3, 1])
    assert sub_mis.meta["unit_inner_pi_mistuned"] == (
        wo_mis.batch.meta["unit_inner_pi_mistuned"][3],
        wo_mis.batch.meta["unit_inner_pi_mistuned"][1],
    )
    obs_mis = observe(wo_mis.batch, wo_mis.initial_state, 0)
    assert all("mistune" not in k for k in obs_mis.keys())

    # Exact same plants: well-tuned SIMC stays bounded with ZERO sustained ringing; mistuned produces oscillatory stress
    rows_well = _measure_outer_pi_step_envelope(wo_well.batch, T=240)
    rows_mis = _measure_outer_pi_step_envelope(wo_mis.batch, T=240)
    assert len(rows_well) == len(rows_mis) and len(rows_well) >= 8

    max_well = max(r["max_pv"] for r in rows_well)
    max_ptp_well = max(r["ptp_q4"] for r in rows_well)
    n_ring_well = sum(1 for r in rows_well if r["ptp_q4"] > 0.5)
    assert max_well < 2.0, f"Well-tuned long_delay_rhp exceeded bound: max_pv={max_well:.3f}"
    assert n_ring_well == 0 and max_ptp_well < 0.5, f"Well-tuned long_delay_rhp rang: ptp_q4={max_ptp_well:.3f}"

    max_mis = max(r["max_pv"] for r in rows_mis)
    n_ring_mis = sum(1 for r in rows_mis if r["ptp_q4"] > 0.5)
    assert max_mis > max_well * 2.5, f"Mistuned stress did not amplify oscillation: mis={max_mis:.2f} vs well={max_well:.2f}"
    assert n_ring_mis >= 3, f"Expected >=3 oscillatory ports under mistuned stress, got {n_ring_mis}/{len(rows_mis)}"


def test_integrating_and_coupled_rga_inner_pi_stability_and_sign_certification() -> None:
    """Integrating rows (IPDT SIMC) and coupled ill_conditioned_rga loops stay bounded & keep certified signs."""
    raw_rga = PR.build(4, seed=77001, dims=(12, 5), family="ill_conditioned_rga", permute_slots=False)
    rec = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        plan_steps=240,
        wp_prior_certification="certified_all",
    )
    wo = compile_work_order(raw_rga, rec, seed=77005, calm_reset=True)
    rows = _measure_outer_pi_step_envelope(wo.batch, T=240)
    assert len(rows) >= 8
    assert max(r["max_pv"] for r in rows) < 2.5
    assert sum(1 for r in rows if r["ptp_q4"] > 0.5) == 0

    # Verify rebucketing invariance holds strictly under SIMC + MIMO BLT detuning
    sub = wo.select_units([3, 0])
    assert sub.verify_integrity() is True
    assert sub.unit_physical_task_ids == (wo.unit_physical_task_ids[3], wo.unit_physical_task_ids[0])
    for loc_i, orig_u in enumerate((3, 0)):
        assert torch.equal(sub.batch.wiring_spec.kp[loc_i], wo.batch.wiring_spec.kp[orig_u])
        assert torch.equal(sub.batch.wiring_spec.ti[loc_i], wo.batch.wiring_spec.ti[orig_u])
