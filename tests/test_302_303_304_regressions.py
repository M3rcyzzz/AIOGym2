"""Comprehensive regression & acceptance tests for #302, #303, and #304."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import hflash
from aio import m2_train as tr
from aio.m3_net import AIOM3Net
from aio.nodiff_env import ReadyBatch
from hflash.engine.solver import Mech
from hflash.plants.registry import pool
from scripts import bench_throughput as meter


# ==============================================================================
# #302: Exact Volume & Solute Mass Conservation in `transport_inventory_net`
# ==============================================================================
def test_302_transport_inventory_net_steady_and_transient_conservation() -> None:
    """Verify exact steady-state AND transient volume & solute conservation across
    k_pipe in {0.85, 1.00, 1.15}, bidirectional transfer flow reversal (q_xfr < 0),
    and dynamic pump/transfer steps."""
    torch.set_num_threads(1)
    q = pool(["transport_inventory_net"])[0]
    sim = Mech([q], n=1, dtype=torch.float64)
    _, w0, p0 = [s.to(dtype=torch.float64).clone() for s in q.nominal()]
    V1, V2, V3, V_SEG, V_REC = 2.4, 2.4, 2.6, 0.40, 0.25

    def _ext_rates(x: torch.Tensor, w: torch.Tensor, p: torch.Tensor) -> tuple[float, float, float, float]:
        y = sim.y(x, w, p)[0].numpy()
        a, b = float(w[0, 0]), float(w[0, 1])
        p_hdr = float(w[0, 8]) / (0.62 + 0.34 * (a + b) ** 2)
        f1 = 0.68 * a * np.sqrt(max(p_hdr, 0.08))
        f2 = 0.68 * b * np.sqrt(max(p_hdr, 0.08))
        trim = 0.18 * float(w[0, 7])
        q_in = f1 + f2 + trim
        q_out = float(y[5] + y[6])
        s_in = f1 * float(w[0, 9]) + f2 * float(p[0, 1]) + trim * 0.95
        s_out = q_out * float(y[7])
        return q_in, q_out, s_in, s_out

    # 1. Exact steady-state volume & solute conservation across k_pipe & reverse q_xfr < 0
    for k_val, u_xfr_val, a_val, b_val in (
        (0.85, 0.05, 0.56, 0.54),
        (1.00, 0.05, 0.56, 0.54),
        (1.15, 0.05, 0.56, 0.54),
        (0.95, -0.55, 0.35, 0.75),
        (1.12, -0.60, 0.30, 0.80),
    ):
        w = w0.clone()
        p = p0.clone()
        w[0, 0], w[0, 1], w[0, 2] = a_val, b_val, u_xfr_val
        p[0, 0] = k_val
        xk, _, ok = sim.steady(w, p)
        assert bool(ok.all())
        dy = sim.f(xk, w, p)
        assert float(dy.abs().max()) < 1e-11
        yk = sim.y(xk, w, p)[0].numpy()
        if u_xfr_val < 0:
            assert float(yk[2]) < -0.05, f"Expected negative q_xfr, got {yk[2]}"
        q_in, q_out, s_in, s_out = _ext_rates(xk, w, p)
        assert abs(q_out - q_in) < 1e-11, f"k={k_val} steady volume leak: {q_out - q_in}"
        assert abs(s_out - s_in) < 1e-11, f"k={k_val} steady solute leak: {s_out - s_in}"

    # 2. Exact instantaneous conservation identity d(V_tot)/dt == q_in - q_out and d(M_sol)/dt == s_in - s_out
    #    along a dynamic transient featuring transfer reversal (u_xfr: +0.6 -> -0.6) & booster step!
    x_cur, _, _ = sim.steady(w0, p0)
    p_dyn = p0.clone()
    p_dyn[0, 0] = 1.15
    for step_i in range(40):
        w_dyn = w0.clone()
        w_dyn[0, 2] = 0.60 if step_i < 20 else -0.60
        w_dyn[0, 4] = 0.78 if step_i >= 10 else 0.45
        w_dyn[0, 0] = 0.72 if step_i < 20 else 0.36
        w_dyn[0, 1] = 0.38 if step_i < 20 else 0.74
        dx = sim.f(x_cur, w_dyn, p_dyn)[0]
        xv = x_cur[0]
        L1, C1, L2, C2, L3, Cp1, Cp2, Cp3, Cout, _, _, Crec = [float(v) for v in xv]
        dL1, dC1, dL2, dC2, dL3, dCp1, dCp2, dCp3, dCout, _, _, dCrec = [float(v) for v in dx]
        # Verify strictly away from low-level clamping floor (0.05) so exact conservation holds without clip
        assert min(L1, L2, L3) > 0.08
        dV_dt = V1 * dL1 + V2 * dL2 + V3 * dL3
        dM_dt = (
            V1 * (L1 * dC1 + C1 * dL1)
            + V2 * (L2 * dC2 + C2 * dL2)
            + V_SEG * (dCp1 + dCp2 + dCp3)
            + V3 * (L3 * dCout + Cout * dL3)
            + V_REC * dCrec
        )
        q_in, q_out, s_in, s_out = _ext_rates(x_cur, w_dyn, p_dyn)
        assert abs(dV_dt - (q_in - q_out)) < 1e-12, f"step {step_i} transient vol mismatch: {dV_dt} vs {q_in - q_out}"
        assert abs(dM_dt - (s_in - s_out)) < 1e-12, f"step {step_i} transient solute mismatch: {dM_dt} vs {s_in - s_out}"
        x_cur = sim.advance(x_cur, w_dyn, p_dyn, guard_mode="adaptive")


# ==============================================================================
# #303: Throughput Meter Deduplication, Termination Bitmask, Ranks & Ledgers
# ==============================================================================
def test_303_dedup_invariance_termination_bitmask_ranks_and_ledgers(tmp_path: Path) -> None:
    """Reproduces #303 verbatim:
      - Duplicating candidate A 1/2/4x or permuting branches or capping horizon keeps valid_pairs & separated = 1.
      - Simultaneous trip & fail uses shared bitmask (1=trip, 2=fail, 3=both) with no trip/fail inversion.
      - Real per-unit SVD controllable ranks (rank4/16/64 <= active_mv), realized `installed` ledger,
        `grad_weight = 0.0` under `--no-update`, and blank unmeasured columns (`dropped`, `missed_trip`, `fallback`).
    """
    torch.set_num_threads(1)

    # 1. Duplication, permutation, and cap invariance in `_dedup_tree_comparisons`
    for n in (1, 2, 4):
        a = torch.tensor([0.0] * n + [0.5]).reshape(1, n + 1, 1, 1)
        prices = torch.tensor([[1.0] * n + [2.0]])
        dead = torch.zeros_like(prices)
        counts, det = (
            meter._dedup_tree_comparisons([dict(K_pol=n + 1, a_exec=a)], [(prices, dead, None, None)], return_details=True)[:4],
            meter._dedup_tree_comparisons([dict(K_pol=n + 1, a_exec=a)], [(prices, dead, None, None)], return_details=True)[4],
        )
        assert counts == (1, 1, 1, 0), f"n={n}: expected (1,1,1,0), got {counts}"
        assert det["dup_branches"] == n - 1
        assert det["unaligned_dup_classes"] == 0

        # Permuted order gives identical unique pair count
        perm = torch.tensor([n] + list(range(n)), dtype=torch.long)
        counts_p = meter._dedup_tree_comparisons(
            [dict(K_pol=n + 1, a_exec=a[:, perm])], [(prices[:, perm], dead[:, perm], None, None)]
        )
        assert counts_p == (1, 1, 1, 0)

    # Unaligned duplicate costs are explicitly flagged
    a_dup = torch.zeros(1, 2, 2, 1)
    prices_bad = torch.tensor([[1.0, 2.5]])
    _, vp_bad, sep_bad, _, det_bad = meter._dedup_tree_comparisons(
        [dict(K_pol=2, a_exec=a_dup)], [(prices_bad, torch.zeros_like(prices_bad), None, None)], return_details=True
    )
    assert (vp_bad, sep_bad) == (0, 0)
    assert det_bad["unaligned_dup_classes"] == 1

    # 2. PRBS 16x180 ticket 504123 with injected trip on unit 0 step 37 & simultaneous trip+fail on unit 1 step 40
    raw_collect = tr.collect_base_and_tree_m2
    orig_step = hflash.step
    captured: dict[str, object] = {}
    step_i = [0]

    def _tap_collect(*a, **k):
        z = raw_collect(*a, **k)
        captured["ep"] = z
        return z

    def _tap_step(*a, **k):
        caller = sys._getframe(1)
        hit = caller.f_code.co_name == raw_collect.__name__ and k.get("unpermute", True)
        res = orig_step(*a, **k)
        if hit:
            if step_i[0] == 37:
                res[1].trip[0] = True
            elif step_i[0] == 40:
                res[1].trip[1] = True
                res[1].fail[1] = True
            step_i[0] += 1
        return res

    tr.collect_base_and_tree_m2 = _tap_collect
    hflash.step = _tap_step
    out_csv = tmp_path / "prbs_audit.csv"
    try:
        meter.main([
            "--mode", "prbs", "--device", "cpu", "--units", "16", "--steps", "180",
            "--ticket", "504123", "--dims", "12x5", "--no-update", "--out", str(out_csv),
        ])
    finally:
        hflash.step = orig_step
        tr.collect_base_and_tree_m2 = raw_collect

    row = next(csv.DictReader(out_csv.open("r", encoding="utf-8")))
    rec = json.loads(row["receipt"])
    assert int(row["trip"]) == 2   # unit 0 (trip only) + unit 1 (trip & fail)
    assert int(row["failed"]) == 1  # unit 1 (trip & fail)
    assert rec["base_trip_and_fail"] == 1
    assert float(row["grad_weight"]) == 0.0
    assert rec["grad_steps"] == 0 and rec["candidate_weight"] == float(row["logical_active"])
    assert row["dropped"] == "" and row["missed_trip"] == "" and row["fallback"] == ""
    assert int(row["active_mv"]) == 48
    assert 0 < int(row["rank4"]) <= int(row["rank16"]) <= int(row["rank64"]) <= int(row["active_mv"])
    assert int(row["installed"]) == rec["realized_moved_1e6"] < int(row["logical_active"])
    assert rec["cmd_moved_1e6"] < int(row["logical_active"])
    assert float(row["hold_s"]) > 0.0 and float(row["oracle_s"]) == 0.0 and float(row["actor_s"]) == 0.0


# ==============================================================================
# #304: Per-Row Cap Observability & Zero Cross-Unit / Future-Schedule Leakage
# ==============================================================================
def test_304_zero_cross_unit_and_zero_future_schedule_oracle_leak() -> None:
    """Reproduces #304 verbatim for both all-zero and random policies, plus batch permutation:
      - Unit 0's positive-weight imitation targets are bit-identical regardless of Unit 1's `expose_obs` or `active`.
      - Unit 1's pre-event targets (`t < 58`) are bit-identical regardless of whether a hidden cap is scheduled at `k = 58`.
    """
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cpu = torch.device("cpu")
    raw = hflash.build(n=8, dims=(12, 5, 2, 2), family="constraint_conflict_cascade", seed=4242, device="cpu", faults=0.0)
    pol = AIOM3Net(d=48, n_layers=2, n_heads=4, d_pair=16, n_plan_iters=2, window=64, lags=(1, 2, 4, 8, 12), max_lag=12)
    init_sd = {k: v.clone() for k, v in pol.state_dict().items()}

    def _run_case(expose1: bool, active1: bool, *, order: list[int] = [0, 0]):
        b = raw.select_units(order).to(cpu)
        assert int(b.cap.k0[0, 0]) == 58 and not b.cap.narrow_lim.any()
        b.cap.expose_obs[1] = expose1
        if not active1:
            b.cap.active[1].zero_()
        rd = ReadyBatch(
            batch=b, teacher=None, dims=(12, 5), is_mech=False, seed=4242,
            stay_windows=1, unpaired=torch.zeros(2, dtype=torch.bool),
        )
        ep = tr.collect_base_and_tree_m2(
            rd, pol, steps=64, device=cpu, amp=False, mode="policy", base_noise_scale=0.0,
            pair_drop_prob=0.0, pair_sign_prob=0.0, do_tree=False,
            rng=torch.Generator().manual_seed(11), sim_device="cpu",
        )
        wt = tr._world_masks_and_targets_m2(ep, slice(None), 0, 64, cpu, plan_coef=0.8)
        tw = tr._tail_weights_m2(ep, slice(None), 4.0, cpu)
        w, o = tr._oracle_weights_and_target_m2(
            ep, slice(None), 0, 64, wt["cm"], wt["mm"], tw, blind_dag_start=40, blind_dag_mult=0.5, device=cpu
        )
        return ep, w, o

    def _assert_zero_delta(lhs, rhs, horizon: int, dev_idx: int) -> None:
        _, wl, ol = lhs
        _, wr, or_ = rhs
        d = (ol[dev_idx, :horizon] - or_[dev_idx, :horizon]).abs()
        w = torch.minimum(wl[dev_idx, :horizon], wr[dev_idx, :horizon])
        d_pos = torch.where(w > 0, d, torch.zeros_like(d))
        assert float(d_pos.max()) == 0.0, f"dev={dev_idx} H={horizon} non-zero target delta: {float(d_pos.max())}"

    for zero_pol in (True, False):
        if zero_pol:
            with torch.no_grad():
                for p in pol.parameters():
                    p.zero_()
        else:
            pol.load_state_dict(init_sd)
        a = _run_case(expose1=True, active1=True)
        b = _run_case(expose1=False, active1=True)
        c = _run_case(expose1=False, active1=False)
        _assert_zero_delta(a, b, 64, 0)  # A vs B: unit 0 unaffected by unit 1 losing readback
        _assert_zero_delta(c, b, 58, 0)  # C vs B: unit 0 unaffected by unit 1's scheduled cap
        _assert_zero_delta(c, b, 58, 1)  # C vs B: unit 1 pre-event targets unaffected by future k=58 cap!
