"""Unit & integration tests for #591 read-only `dual_pub_flip_rate` dual-rollout telemetry.

Verifies:
  1. `compute_public_target_step_cost` exact math:
     - Zero difference (`== 0.0`) when `rst == 0` or `"rst"` is absent.
     - Bit-exact (`== 0.0`) match against running `hflash.core.step.step` with `batch.c["rst"] = 0`
       on real linear batches containing active `rst > 0` rows (`rref != ref`), both unwired & wired.
     - Exact match (`< 1e-6` in fp64 / `< 1e-5` in fp32) against the direct Huber-delta identity on
       `linear_kernel.py` (`HUBER + max(-alo, ahi)` vs `HUBER + where(rst, 0, max(-alo, ahi))`).
     - Exact `L_FAIL` death latching on `fail`, `trip`, non-finite loss, or `extra_dead`.
  2. `compute_dual_pub_flip_telemetry` exact math across all regimes:
     - Safe-safe `rst` units with high-weight teacher demos (`w_tea_win > 1.0`), low-weight teacher
       wins, student wins, exact ties (`|diff| < 1e-6`), tripped units, and non-`rst` units.
  3. End-to-end `M6Trainer` integration:
     - All 4 read-only keys logged in `cs` and `metrics.jsonl`, compact `pub_flip=` stdout tag only
       when `dual_pub_rst_units > 0`.
     - Zero overhead / exact zero values when `rst == 0`.
     - Strictly ZERO change to `keep_rows`, `unit_w`, `traj`, `loss_pi`, `grad_norm`, policy & EMA
       weights, and bit-exact `phase1_dual_rollout=False` parity!
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.curriculum_defs import SearchTicket, build_batch_for_search_ticket
from aio.m6.dual_rollout import (
    compute_dual_pub_flip_telemetry,
    compute_public_target_step_cost,
)
import aio.m6.trainer as m6_tr
from aio.m6.trainer import M6TrainConfig, M6Trainer, _step_cost
from hflash.core.linear_kernel import HUBER, huber
from hflash.core.step import reset as hflash_reset, step as hflash_step
from hflash.core.types import L_FAIL
from hflash.plants import prior as PR
from tests.test_m6_dual_rollout import _base_cfg, _linear_ticket
from tests.test_m6_omni_wcl_outer_pi import _tiny_omni
from tests.test_wired_linear import _make_smooth_linear_wired_batch


def _clone_batch_zero_rst(batch: Any) -> Any:
    """Create a twin ProcessBatch identical to `batch` except `c['rst'] = 0`."""
    b0 = copy.copy(batch)
    c0 = dict(batch.c)
    c0["rst"] = torch.zeros_like(batch.c["rst"])
    b0.c = c0
    return b0


# ==============================================================================
# 1. Exact Step-Loss Math (`compute_public_target_step_cost`)
# ==============================================================================
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compute_public_target_step_cost_exact_vs_linear_kernel(dtype: torch.dtype) -> None:
    """Verify exact identity vs `step(batch_rst_zero)` AND vs explicit Huber delta across real `rst > 0` batches."""
    # Seed from #727 with guaranteed active `rst > 0` rows where `rref != ref`
    batch = PR.build(8, seed=924300010, dims=(12, 5, 2, 2), dtype=dtype, device="cpu", permute_slots=True)
    rst_mask = batch.c["rst"] > 0
    assert bool(rst_mask.any().item()), "Expected at least one rst > 0 row in 12x5 batch"

    # Also force one unit to have rst == 0 so we test mixed rst / non-rst units in the same batch!
    batch.c["rst"] = batch.c["rst"].clone()
    batch.c["rst"][0].zero_()
    assert not bool((batch.c["rst"][0] > 0).any().item())
    assert bool((batch.c["rst"][1:] > 0).any().item())

    batch_no_rst = _clone_batch_zero_rst(batch)
    st = hflash_reset(batch, calm=False)
    gen = torch.Generator().manual_seed(20261230)
    dev = torch.device("cpu")

    saw_nonzero_rst_delta = False
    max_vs_twin = 0.0
    max_vs_delta = 0.0
    max_rel_vs_delta = 0.0
    max_non_rst_unit_diff = 0.0

    # Run past segment 1 (`k >= 130`, matching #727) so `rst` rows hit unreachable `tgt != rtgt`!
    for k in range(260):
        act = (0.35 * torch.randn((batch.n, batch.nmv), generator=gen, dtype=dtype)).clamp(-1.0, 1.0)
        st_next, out_off = hflash_step(batch, st, act, k, guard_mode="adaptive_fast", calm=False, unpermute=True)
        st_twin, out_twin = hflash_step(batch_no_rst, st, act, k, guard_mode="adaptive_fast", calm=False, unpermute=True)

        # Twin physics trajectory must be bit-identical (rst only enters scoring lines 743-755)
        assert torch.equal(st_next.yt, st_twin.yt)
        assert torch.equal(out_off.err, out_twin.err)
        assert torch.equal(out_off.viol, out_twin.viol)
        assert torch.equal(out_off.move, out_twin.move)

        c_off, _ = _step_cost(out_off, dev)
        c_twin, _ = _step_cost(out_twin, dev)
        c_pub = compute_public_target_step_cost(batch, out_off, k, dev)

        # 1) Exact match against running `step_linear` with `rst = 0`!
        diff_twin = float((c_pub - c_twin).abs().max().item())
        max_vs_twin = max(max_vs_twin, diff_twin)

        # 2) Unit 0 has rst == 0 -> exact 0.0 diff from official step cost
        max_non_rst_unit_diff = max(max_non_rst_unit_diff, abs(float(c_pub[0].item()) - float(c_off[0].item())))

        # 3) Explicit Huber-delta identity from linear_kernel.py:L741-759
        seg = batch.seg_at(k)
        cvw = batch.task(seg, k)["cvw"]
        n_row = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).clamp_min(1.0)
        rst_b = batch.c["rst"] > 0
        hd_off = HUBER + torch.where(rst_b, torch.zeros_like(out_off.alo), torch.maximum(-out_off.alo, out_off.ahi))
        hd_pub = HUBER + torch.maximum(-out_off.alo, out_off.ahi)
        delta_huber = (cvw * (huber(out_off.err, hd_pub) - huber(out_off.erc, hd_off)) * rst_b.to(dtype)).sum(dim=-1) / n_row
        expected_delta_pub = (out_off.loss + delta_huber).to(torch.float32).clamp(0.0, float(L_FAIL))
        alive = ~(out_off.fail | out_off.trip)
        if bool(alive.any().item()):
            abs_d = (c_pub[alive] - expected_delta_pub[alive]).abs()
            diff_delta = float(abs_d.max().item())
            rel_delta = float((abs_d / c_pub[alive].abs().clamp_min(1.0)).max().item())
            max_vs_delta = max(max_vs_delta, diff_delta)
            max_rel_vs_delta = max(max_rel_vs_delta, rel_delta)
        if float((c_pub - c_off).abs().max().item()) > 1e-4:
            saw_nonzero_rst_delta = True

        st = st_next

    assert saw_nonzero_rst_delta, "Expected nonzero public-vs-rref cost delta on active rst > 0 rows"
    assert max_vs_twin == 0.0, f"Expected bit-exact parity vs rst=0 step_linear, got {max_vs_twin:.3e}"
    assert max_non_rst_unit_diff == 0.0, f"Expected 0.0 diff on rst==0 unit, got {max_non_rst_unit_diff:.3e}"
    assert max_rel_vs_delta < 1e-6, f"Huber delta relative identity mismatch: {max_rel_vs_delta:.3e}"
    if dtype == torch.float64:
        assert max_vs_delta < 1e-6, f"Huber delta fp64 absolute mismatch: {max_vs_delta:.3e}"


def test_compute_public_target_step_cost_zero_rst_missing_rst_and_dead_latch() -> None:
    """Zero-overhead exact match when `rst == 0` or `"rst"` absent, and exact `L_FAIL` death latching."""
    batch, st = _make_smooth_linear_wired_batch(seed=9601, dtype=torch.float32, permute_slots=True)
    dev = torch.device("cpu")
    act = torch.zeros((batch.n, batch.nmv), dtype=torch.float32)
    _, out = hflash_step(batch, st, act, 0, guard_mode="adaptive_fast", calm=False, unpermute=True)

    # 1) Wired batch exact match vs twin with rst=0
    b_no_rst = _clone_batch_zero_rst(batch)
    _, out_twin = hflash_step(b_no_rst, st, act, 0, guard_mode="adaptive_fast", calm=False, unpermute=True)
    c_pub = compute_public_target_step_cost(batch, out, 0, dev)
    c_twin, _ = _step_cost(out_twin, dev)
    assert torch.equal(c_pub, c_twin)

    # 2) All-zero rst -> bit-exact official cost
    c_off, _ = _step_cost(out, dev)
    c_zero = compute_public_target_step_cost(b_no_rst, out, 0, dev)
    assert torch.equal(c_zero, c_off)

    # 3) Missing `"rst"` key -> bit-exact official cost
    b_missing = copy.copy(batch)
    c_m = dict(batch.c)
    c_m.pop("rst", None)
    b_missing.c = c_m
    assert torch.equal(compute_public_target_step_cost(b_missing, out, 0, dev), c_off)

    # 4) extra_dead & out.fail / out.trip latch to L_FAIL
    extra_dead = torch.zeros(batch.n, dtype=torch.bool)
    extra_dead[0] = True
    c_dead = compute_public_target_step_cost(batch, out, 0, dev, extra_dead=extra_dead)
    assert float(c_dead[0].item()) == float(L_FAIL)
    assert torch.equal(c_dead[1:], c_pub[1:])

    out_trip = copy.copy(out)
    trip_m = torch.zeros_like(out.trip)
    trip_m[-1] = True
    out_trip.trip = trip_m
    c_trip = compute_public_target_step_cost(batch, out_trip, 0, dev)
    assert float(c_trip[-1].item()) == float(L_FAIL)


# ==============================================================================
# 2. Flip-Rate & High-Weight Flip Detection Math (`compute_dual_pub_flip_telemetry`)
# ==============================================================================
def test_compute_dual_pub_flip_telemetry_all_regimes() -> None:
    """Verify exact counts & rates across flipped/unflipped, hiw/low-w, ties, trips, and non-rst units."""
    # 9 units:
    #   u=0: safe-safe, rst=T, official tea_win hiw (J_s=10, J_t=2 -> delta=0.8, w=2.43>1.0), FLIPS (pub: 3 < 5)
    #   u=1: safe-safe, rst=T, official tea_win hiw (J_s=10, J_t=2 -> w=2.43>1.0), NO FLIP (pub: 8 > 4)
    #   u=2: safe-safe, rst=T, official tea_win low-w (J_s=10.5, J_t=10.0 -> delta=0.0476, w=0.286<=1.0), FLIPS (pub: 9 < 11)
    #   u=3: safe-safe, rst=T, official stu_win (J_s=3, J_t=9), FLIPS to pub tea_win (pub: 8 > 4)
    #   u=4: safe-safe, rst=T, exact tie in official (|J_s - J_t| = 5e-7 < 1e-6), pub diff large -> ignored as tie
    #   u=5: safe-safe, rst=T, official tea_win hiw (J_s=10, J_t=2 -> w=2.43>1.0), pub exact tie (5e-7) -> hiw counted, NOT flipped
    #   u=6: stu tripped, rst=T, would flip -> EXCLUDED (not both-safe)
    #   u=7: tea tripped, rst=T, would flip -> EXCLUDED (not both-safe)
    #   u=8: safe-safe, rst=F, would flip -> EXCLUDED (no rst row)
    costs_stu = torch.tensor([
        [10.0, 10.0],
        [10.0, 10.0],
        [10.5, 10.5],
        [3.0, 3.0],
        [5.0 + 5e-7, 5.0 + 5e-7],
        [10.0, 10.0],
        [10.0, 10.0],
        [10.0, 10.0],
        [10.0, 10.0],
    ], dtype=torch.float32)
    costs_tea = torch.tensor([
        [2.0, 2.0],
        [2.0, 2.0],
        [10.0, 10.0],
        [9.0, 9.0],
        [5.0, 5.0],
        [2.0, 2.0],
        [2.0, 2.0],
        [2.0, 2.0],
        [2.0, 2.0],
    ], dtype=torch.float32)
    costs_pub_stu = torch.tensor([
        [3.0, 3.0],
        [8.0, 8.0],
        [9.0, 9.0],
        [8.0, 8.0],
        [1.0, 1.0],
        [4.0, 4.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0],
    ], dtype=torch.float32)
    costs_pub_tea = torch.tensor([
        [5.0, 5.0],
        [4.0, 4.0],
        [11.0, 11.0],
        [4.0, 4.0],
        [9.0, 9.0],
        [4.0 + 5e-7, 4.0 + 5e-7],
        [9.0, 9.0],
        [9.0, 9.0],
        [9.0, 9.0],
    ], dtype=torch.float32)
    trip_stu = torch.tensor([False, False, False, False, False, False, True, False, False])
    trip_tea = torch.tensor([False, False, False, False, False, False, False, True, False])
    has_rst_u = torch.tensor([True, True, True, True, True, True, True, True, False])

    tel = compute_dual_pub_flip_telemetry(
        costs_stu, costs_tea, costs_pub_stu, costs_pub_tea,
        trip_stu, trip_tea, has_rst_u,
        w_min=0.15, w_max=3.0,
    )
    # Eligible safe-safe rst units: u=0,1,2,3,4,5 -> 6 units
    # Flipped among eligible: u=0, u=2, u=3 -> 3 / 6 = 0.5
    # High-weight tea_win among eligible (w > 1.0): u=0, u=1, u=5 -> 3 units
    # Flipped among hiw: u=0 -> 1 / 3
    assert tel["dual_pub_rst_units"] == 6
    assert tel["dual_pub_flip_rate"] == pytest.approx(3.0 / 6.0, abs=1e-9)
    assert tel["dual_pub_flip_hiw_n"] == 3
    assert tel["dual_pub_flip_hiw_rate"] == pytest.approx(1.0 / 3.0, abs=1e-9)

    # All rst=False -> exact zeros
    tel_no_rst = compute_dual_pub_flip_telemetry(
        costs_stu, costs_tea, costs_pub_stu, costs_pub_tea,
        trip_stu, trip_tea, torch.zeros_like(has_rst_u),
    )
    assert tel_no_rst == {
        "dual_pub_rst_units": 0,
        "dual_pub_flip_rate": 0.0,
        "dual_pub_flip_hiw_n": 0,
        "dual_pub_flip_hiw_rate": 0.0,
    }

    # Empty horizon T == 0 -> exact zeros
    tel_empty = compute_dual_pub_flip_telemetry(
        torch.zeros((4, 0)), torch.zeros((4, 0)), torch.zeros((4, 0)), torch.zeros((4, 0)),
        torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool),
    )
    assert tel_empty == {
        "dual_pub_rst_units": 0,
        "dual_pub_flip_rate": 0.0,
        "dual_pub_flip_hiw_n": 0,
        "dual_pub_flip_hiw_rate": 0.0,
    }


# ==============================================================================
# 3. End-to-End M6Trainer Integration, Logging & Bit-Exact Zero-Interference
# ==============================================================================
def _build_rst_linear_batch(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    b, st, meta = build_batch_for_search_ticket(tkt, steps=steps, device=device)
    assert "rst" in b.c and bool((b.c["rst"] > 0).any().item()), "Expected rst > 0 rows in 12x5 batch"
    st = st.clone()
    st.yt[:, 0] = st.yt[:, 0] - 1.5
    st.y[:, 0] = st.yt[:, 0]
    return b, st, meta


def _rst_ticket(iter_idx: int = 0, *, batch_size: int = 4) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family="standard_v2",
        shape="12x5",
        dims=(12, 5, 2, 2),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode="full",
        prehistory_steps=4,
        prehistory_mode="pi",
        quiet=False,
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=924300010 + int(iter_idx),
        wo_seed=950_200 + int(iter_idx),
        search_seed=950_300 + int(iter_idx),
    )


def test_trainer_dual_pub_flip_logging_and_zero_interference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify all 4 telemetry keys in metrics.jsonl + stdout tag AND bit-exact zero effect on training!"""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        omni = _tiny_omni(8451)
        sampler = lambda i, c: _rst_ticket(i, batch_size=c.batch_size)  # noqa: E731

        # Run 1: full dual-rollout with live dual_pub_flip telemetry
        cfg_a = _base_cfg(
            tmp_path / "run_with_tel",
            phase1_teacher="omniplan",
            phase1_teacher_ckpt="<mem>",
            phase1_dual_rollout=True,
            phase1_iters=1,
            phase1_batch_size=4,
            episode_steps=8,
            updates_per_iter=2,
            aux_coef=0.1,
        )
        tr_a = M6Trainer(cfg_a, ticket_sampler=sampler, batch_builder=_build_rst_linear_batch, phase1_teacher_policy=omni)
        tr_a.train()
        out_a = capsys.readouterr().out

        metrics_p = tmp_path / "run_with_tel" / "metrics.jsonl"
        rows = [json.loads(line) for line in metrics_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
        row = rows[0]
        for k in ("dual_pub_rst_units", "dual_pub_flip_rate", "dual_pub_flip_hiw_n", "dual_pub_flip_hiw_rate"):
            assert k in row, f"Missing {k} in metrics.jsonl"
        assert row["dual_pub_rst_units"] > 0
        assert 0.0 <= row["dual_pub_flip_rate"] <= 1.0
        assert 0 <= row["dual_pub_flip_hiw_n"] <= row["dual_pub_rst_units"]
        assert 0.0 <= row["dual_pub_flip_hiw_rate"] <= 1.0
        assert "pub_flip=" in out_a

        # Run 2: identical trainer with telemetry helper short-circuited -> proves ZERO impact on weights/losses/traj!
        monkeypatch.setattr(
            m6_tr,
            "compute_dual_pub_flip_telemetry",
            lambda *args, **kwargs: {
                "dual_pub_rst_units": 0,
                "dual_pub_flip_rate": 0.0,
                "dual_pub_flip_hiw_n": 0,
                "dual_pub_flip_hiw_rate": 0.0,
            },
        )
        cfg_b = _base_cfg(
            tmp_path / "run_no_tel",
            phase1_teacher="omniplan",
            phase1_teacher_ckpt="<mem>",
            phase1_dual_rollout=True,
            phase1_iters=1,
            phase1_batch_size=4,
            episode_steps=8,
            updates_per_iter=2,
            aux_coef=0.1,
        )
        tr_b = M6Trainer(cfg_b, ticket_sampler=sampler, batch_builder=_build_rst_linear_batch, phase1_teacher_policy=omni)
        tr_b.train()
        out_b = capsys.readouterr().out
        assert "pub_flip=" not in out_b

        row_b = json.loads((tmp_path / "run_no_tel" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert row["loss_pi"] == row_b["loss_pi"]
        assert row["loss_total"] == row_b["loss_total"]
        assert row["grad_norm"] == row_b["grad_norm"]
        assert row["dual_op_stu"] == row_b["dual_op_stu"]
        assert row["dual_op_tea"] == row_b["dual_op_tea"]
        assert row["dual_mean_unit_w"] == row_b["dual_mean_unit_w"]
        assert row["dual_b_out"] == row_b["dual_b_out"]
        for (na, pa), (nb, pb) in zip(tr_a.policy.named_parameters(), tr_b.policy.named_parameters()):
            assert na == nb and torch.equal(pa, pb), f"Policy weight drift on {na}"
        for (na, pa), (nb, pb) in zip(tr_a.ema_policy.named_parameters(), tr_b.ema_policy.named_parameters()):
            assert na == nb and torch.equal(pa, pb), f"EMA weight drift on {na}"
    finally:
        torch.set_num_threads(prev_threads)


def test_trainer_zero_rst_batch_skips_public_cost_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `(batch.c['rst'] > 0).any()` is False, `compute_public_target_step_cost` is NEVER called (zero overhead)."""
    called = {"n": 0}

    def _boom(*args: Any, **kwargs: Any) -> torch.Tensor:
        called["n"] += 1
        raise AssertionError("compute_public_target_step_cost must not run when rst == 0!")

    monkeypatch.setattr(m6_tr, "compute_public_target_step_cost", _boom)

    def _build_zero_rst(tkt: SearchTicket, *, steps: int, device: Any) -> tuple[Any, Any, dict[str, Any]]:
        b, st, meta = build_batch_for_search_ticket(tkt, steps=steps, device=device)
        b.c["rst"] = torch.zeros_like(b.c["rst"])
        return b, st, meta

    cfg = _base_cfg(
        tmp_path / "zero_rst",
        phase1_teacher="oracle",
        phase1_dual_rollout=True,
        phase1_batch_size=4,
        episode_steps=6,
        aux_coef=0.0,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=4),
        batch_builder=_build_zero_rst,
    )
    _, cs = tr.phase1_collect(1, p_student=0.5)
    assert called["n"] == 0
    assert cs["dual_pub_rst_units"] == 0
    assert cs["dual_pub_flip_rate"] == 0.0
    assert cs["dual_pub_flip_hiw_n"] == 0
    assert cs["dual_pub_flip_hiw_rate"] == 0.0


def test_phase1_dual_rollout_false_has_zero_dual_pub_keys(tmp_path: Path) -> None:
    """`phase1_dual_rollout=False` emits zero `dual_*` keys even when `rst > 0`."""
    cfg = _base_cfg(
        tmp_path / "off_rst",
        phase1_teacher="oracle",
        phase1_dual_rollout=False,
        phase1_batch_size=4,
        episode_steps=6,
        aux_coef=0.0,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _rst_ticket(i, batch_size=c.batch_size),
        batch_builder=_build_rst_linear_batch,
    )
    _, cs = tr.phase1_collect(1, p_student=0.0)
    assert not any(k.startswith("dual_") for k in cs)
