"""Regression tests for Swarm W39 — GitHub Issues #867 and #868.

Covers:
  1. Issue #867 part 1 (`FAULT_SLEW_DEGRADE`):
     - On `direct_actuator` and `built_in_sp` (and across `no_send` / `hold_last_sent`),
       `ws.drive_cmd` (`mv_write_point_pos`) and `ws.effective_sp` sync to `_step_unwired`'s
       post-slew `next_st_base.u`, eliminating hidden `wp - u` windup and post-zero-action
       phantom creep while keeping physical valve lag (`st.ua` / `st.xv`) and `outer_pi_sp`
       inner-PI regulation intact.
     - Exact frozen-pack reproducer on `dev-fault-12x5` Unit 7, `pub_mv=0`, `k=361..372`.
  2. Issue #867 part 2 (dynamic `[u_lo, u_hi]` tightening):
     - Under zero action (`Hold` / `no_send`), dynamic tightening of `u_hi` or `u_lo`
       keeps `mv_write_point_pos` synced with `mv_pos` inside `[mv_write_point_lo, mv_write_point_hi]`
       (and prevents phantom jump-back if bounds later widen again).
     - Exact frozen-pack reproducer on `dev-wired-normal-12x5` Unit 7, `pub_mv=4`, `k=30..31`.
  3. Issue #868 (`k = 0` misaligned cold start):
     - When `st.u != st.xv` at `k = 0` (`mv_ach_known == 1`, `mv_prev_ach_known == 0`),
       `mv_write_point_achieved - mv_write_point_prev_achieved == 0.0` exactly in both
       `physical` and `normalized` units across `direct_actuator`, `built_in_sp`, and
       `outer_pi_sp`, while preserving exact `k > 0` cross-tick continuity and real movement
       deltas on `k >= 1`.
     - Exact frozen-pack reproducer on `dev-wired-normal-12x5` `u=4, j=3`.
"""
from __future__ import annotations

import pytest
import torch

from aio.m4.dev_diag_720 import DEV_PACKS_DIR, build_dev_diag_batch
from hflash.bench.pack import thaw_pack
from hflash.core.step import observe, reset, step
from hflash.core.types import FaultSpec
from hflash.plants import prior
from hflash.wiring import (
    ChannelWiringSpec,
    ReadbackSpec,
    compile_wiring_recipe,
)


# ---------------------------------------------------------------------------
# Issue #867 Part 1: FAULT_SLEW_DEGRADE zero windup & zero post-zero creep
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("role", ["direct_actuator", "built_in_sp"])
@pytest.mark.parametrize("zdp", ["no_send", "hold_last_sent"])
def test_867_slew_degrade_zero_windup_and_zero_post_hold_creep_synthetic(
    role: str,
    zdp: str,
) -> None:
    """Under FAULT_SLEW_DEGRADE, wp_pos tracks post-slew next_u_p with zero windup or creep,
    while physical valve lag (st.ua -> st.xv) remains active."""
    torch.set_num_threads(1)
    raw = prior.build(1, seed=86701, dims=(2, 1, 0, 0), family="standard_v2", nseg=1, permute_slots=False)
    # Ensure non-trivial positioner lag aa > 0 so we verify physical valve lag stays intact
    raw.c["aa"] = torch.full_like(raw.c["aa"], 0.6)
    raw.c["slew"] = torch.full_like(raw.c["slew"], 0.12)
    raw.start["u"] = torch.full_like(raw.start["u"], 0.30)
    raw.start["un"] = torch.full_like(raw.start["un"], 0.30)

    fault = FaultSpec.from_single(
        batch_size=1,
        ncv=raw.ncv,
        nmv=raw.nmv,
        mv_idx=0,
        kind="slew_degrade",
        k0=1,
        dur=20,
        param=0.25,
        active=True,
    )
    rb_src = "sp_readback" if role == "built_in_sp" else "actuator_pos"
    b = compile_wiring_recipe(
        raw.with_faults(fault),
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="V0",
                write_tag="V0.CMD",
                write_unit="%",
                role=role,  # type: ignore[arg-type]
                delay_ticks=0,
                readback_source=rb_src,  # type: ignore[arg-type]
                zero_delta_policy=zdp,  # type: ignore[arg-type]
                write_offset=0.0,
                write_scale=100.0,
            )
        ],
    )
    st = reset(b, calm=True)
    sl_deg = 0.12 * 0.25

    # k=1..5: push action = +1.0 under 0.25x slew_degrade
    st, _ = step(b, st, torch.zeros((1, 1), dtype=b.dtype), 0, calm=True)
    for k in range(1, 6):
        u_before = float(st.u[0, 0].item())
        st, _ = step(b, st, torch.ones((1, 1), dtype=b.dtype), k, calm=True)
        obs = observe(b, st, k + 1, units="physical")
        u_after = float(obs["mv_pos"][0, 0].item())
        wp_after = float(obs["mv_write_point_pos"][0, 0].item()) / 100.0
        assert (u_after - u_before) == pytest.approx(sl_deg, abs=1e-6)
        assert wp_after == pytest.approx(u_after, abs=1e-6)
        assert st.wiring_state is not None
        assert float(st.wiring_state.effective_sp[0, 0].item()) == pytest.approx(u_after, abs=1e-6)
        if role == "built_in_sp":
            assert float(obs["mv_write_point_sp_readback"][0, 0].item()) == pytest.approx(
                float(obs["mv_write_point_pos"][0, 0].item()), abs=1e-5
            )
        # Physical actuator lag (st.ua / st.xv) MUST remain lagged behind commanded st.u
        assert float(st.ua[0, 0].item()) < u_after - 1e-3

    # k=6..14: withdraw command (action = 0.0) -> ZERO phantom creep on u and wp_pos!
    u_frozen = float(st.u[0, 0].item())
    for k in range(6, 15):
        st, _ = step(b, st, torch.zeros((1, 1), dtype=b.dtype), k, calm=True)
        obs = observe(b, st, k + 1, units="physical")
        assert float(obs["mv_pos"][0, 0].item()) == pytest.approx(u_frozen, abs=1e-7)
        assert float(obs["mv_write_point_pos"][0, 0].item()) / 100.0 == pytest.approx(u_frozen, abs=1e-7)
    # Physical valve positioner st.ua catches up naturally toward held u_frozen
    assert float(st.ua[0, 0].item()) > u_frozen - 5e-3


def test_867_slew_degrade_dev_fault_12x5_unit7_exact_reproducer() -> None:
    """Exact #867 part-1 reproducer on dev-fault-12x5 Unit 7, pub_mv=0, k=361..372."""
    torch.set_num_threads(1)
    batches, _ = thaw_pack(
        DEV_PACKS_DIR / "full_720" / "dev-fault-12x5.npz",
        device="cpu",
        include_contrib=False,
    )
    b = batches[0]
    st = reset(b, calm=False)
    prev_wp = prev_u = None
    for k in range(373):
        obs = observe(b, st, k, units="physical", unpaired=False)
        act = torch.zeros((b.n, b.nmv), dtype=b.dtype)
        if 361 <= k <= 365:
            act[7, 0] = 1.0
        wp = float(obs["mv_write_point_pos"][7, 0].item())
        u = float(obs["mv_pos"][7, 0].item())
        if 361 <= k <= 372 and prev_wp is not None and prev_u is not None:
            # Zero windup gap between write-point and commanded drive across entire window
            assert abs(wp - u) < 1e-6, f"tick {k}: wp={wp} diverged from u={u}"
            # After k=365's step is observed at k=366, k=367..372 MUST have zero creep!
            if k >= 367:
                assert abs(u - prev_u) < 1e-7, f"tick {k}: phantom creep d_u={u - prev_u}"
                assert abs(wp - prev_wp) < 1e-7, f"tick {k}: phantom creep d_wp={wp - prev_wp}"
        prev_wp, prev_u = wp, u
        st, _ = step(b, st, act, k, guard_mode="adaptive", calm=False, unpermute=True)


def test_867_outer_pi_sp_retains_independent_sp_under_slew_degrade() -> None:
    """Confirm #867 leaves outer_pi_sp's independent inner PI setpoint untouched."""
    torch.set_num_threads(1)
    raw = prior.build(1, seed=86703, dims=(2, 1, 0, 0), family="standard_v2", nseg=1, permute_slots=False)
    b = compile_wiring_recipe(
        raw,
        [
            ChannelWiringSpec(
                mv_idx=0,
                physical_device_id="PUMP_SP",
                write_tag="FIC.SP",
                write_unit="t/h",
                role="outer_pi_sp",
                inner_pv_idx=0,
                kp=0.4 * float(raw.c["psign"][0, 0].item()),
                ti=20.0,
                delay_ticks=0,
                readback_source="sp_readback",
                write_offset=0.0,
                write_scale=100.0,
                sp_lo=0.0,
                sp_hi=100.0,
            )
        ],
    )
    st = reset(b, calm=True)
    obs0 = observe(b, st, 0, units="physical")
    sp0 = float(obs0["mv_write_point_pos"][0, 0].item())
    slew0 = float(obs0["mv_write_point_slew_nom"][0, 0].item())
    st, _ = step(b, st, torch.full((1, 1), 0.5, dtype=b.dtype), 0, calm=True)
    obs1 = observe(b, st, 1, units="physical")
    # Outer PI SP moves strictly by 0.5 * wp_slew_nom while inner PI independently drives mv_pos
    assert float(obs1["mv_write_point_pos"][0, 0].item()) == pytest.approx(sp0 + 0.5 * slew0, abs=1e-4)
    assert st.wiring_state is not None
    assert float(st.wiring_state.drive_cmd[0, 0].item()) == pytest.approx(float(st.u[0, 0].item()), abs=1e-6)


# ---------------------------------------------------------------------------
# Issue #867 Part 2: Dynamic [u_lo, u_hi] tightening keeps wp_pos in bounds
# ---------------------------------------------------------------------------
def test_867_dynamic_limit_tightening_and_rewidening_synthetic() -> None:
    """Dynamic tightening of u_hi (MV 0) and u_lo (MV 1) under zero action clamps both mv_pos
    and mv_write_point_pos into [wp_lo, wp_hi] with zero jump-back when limits later widen."""
    torch.set_num_threads(1)
    raw = prior.build(1, seed=86711, dims=(2, 2, 0, 0), family="standard_v2", nseg=3, permute_slots=False)
    # Schedule segments: seg 0 (k=0..1) wide [0.05, 0.95]; seg 1 (k=2..4) tight; seg 2 (k=5..7) wide again
    raw.seg_k = torch.tensor([[0, 2, 5]], dtype=torch.long)
    raw.ramp = torch.ones((1, 3), dtype=raw.dtype)
    raw.c["slew"] = torch.full((1, 2), 0.15, dtype=raw.dtype)
    raw.start["u"] = torch.tensor([[0.60, 0.40]], dtype=raw.dtype)
    raw.start["un"] = torch.tensor([[0.60, 0.40]], dtype=raw.dtype)
    ulo_a, ulo_b, _ = raw.tlay["ulo"]
    uhi_a, uhi_b, _ = raw.tlay["uhi"]
    raw.T[0, 0, ulo_a:ulo_b] = torch.tensor([0.05, 0.05], dtype=raw.dtype)
    raw.T[0, 0, uhi_a:uhi_b] = torch.tensor([0.95, 0.95], dtype=raw.dtype)
    raw.T[0, 1, ulo_a:ulo_b] = torch.tensor([0.05, 0.48], dtype=raw.dtype)  # tightens MV 1 lo above 0.40
    raw.T[0, 1, uhi_a:uhi_b] = torch.tensor([0.52, 0.95], dtype=raw.dtype)  # tightens MV 0 hi below 0.60
    raw.T[0, 2, ulo_a:ulo_b] = torch.tensor([0.05, 0.05], dtype=raw.dtype)  # re-widens both
    raw.T[0, 2, uhi_a:uhi_b] = torch.tensor([0.95, 0.95], dtype=raw.dtype)

    b = compile_wiring_recipe(
        raw,
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="V0", write_tag="V0.CMD", write_unit="%",
                role="direct_actuator", delay_ticks=1, write_scale=100.0,
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="V1", write_tag="V1.SP", write_unit="%",
                role="built_in_sp", delay_ticks=1, readback_source="sp_readback", write_scale=100.0,
            ),
        ],
    )
    st = reset(b, calm=True)
    z = torch.zeros((1, 2), dtype=b.dtype)
    for k in range(8):
        st, _ = step(b, st, z, k, calm=True)
        o = observe(b, st, k + 1, units="physical")
        if k >= 2:
            # Post-tightening tick k=2->3 (observed at k=3) and all subsequent ticks:
            # mv_write_point_pos strictly obeys [mv_write_point_lo, mv_write_point_hi] & matches mv_pos
            assert float(o["mv_write_point_pos"][0, 0].item()) <= float(o["mv_write_point_hi"][0, 0].item()) + 1e-5
            assert float(o["mv_write_point_pos"][0, 1].item()) >= float(o["mv_write_point_lo"][0, 1].item()) - 1e-5
            assert float(o["mv_write_point_pos"][0, 0].item()) == pytest.approx(52.0, abs=1e-4)
            assert float(o["mv_write_point_pos"][0, 1].item()) == pytest.approx(48.0, abs=1e-4)
            assert float(o["mv_pos"][0, 0].item()) == pytest.approx(0.52, abs=1e-5)
            assert float(o["mv_pos"][0, 1].item()) == pytest.approx(0.48, abs=1e-5)
            # built_in_sp SP readback stays consistent with clamped write-point
            assert float(o["mv_write_point_sp_readback"][0, 1].item()) == pytest.approx(48.0, abs=1e-4)


def test_867_dynamic_limit_tightening_dev_wired_normal_unit7_exact_reproducer() -> None:
    """Exact #867 part-2 reproducer on dev-wired-normal-12x5 Unit 7, pub_mv=4, k=30..31."""
    torch.set_num_threads(1)
    bw = build_dev_diag_batch("dev-wired-normal-12x5", steps=720, device="cpu", use_frozen_pack=True)
    stw = reset(bw, calm=False)
    z = torch.zeros((bw.n, bw.nmv), dtype=bw.dtype)
    for k in range(32):
        obs = observe(bw, stw, k, units="physical", unpaired=False)
        if k == 31:
            mv_pos = float(obs["mv_pos"][7, 4].item())
            wp_pos = float(obs["mv_write_point_pos"][7, 4].item())
            wp_hi = float(obs["mv_write_point_hi"][7, 4].item())
            wp_lo = float(obs["mv_write_point_lo"][7, 4].item())
            assert wp_pos <= wp_hi + 1e-6
            assert wp_pos >= wp_lo - 1e-6
            assert wp_pos == pytest.approx(mv_pos, abs=1e-6)
            assert wp_pos == pytest.approx(0.535940, abs=1e-5)
        stw, _ = step(bw, stw, z, k, guard_mode="adaptive", calm=False, unpermute=True)


# ---------------------------------------------------------------------------
# Issue #868: k = 0 misaligned cold start has exact 0.0 wp_achieved delta
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("units", ["physical", "normalized"])
def test_868_cold_start_misaligned_wp_achieved_delta_zero_and_k_gt_0_preserved(
    units: str,
) -> None:
    """Misaligned cold start (st.u != st.xv) produces exact 0.0 wp_achieved delta at k=0 across
    direct_actuator, built_in_sp, and outer_pi_sp, while preserving exact k > 0 continuity & delta."""
    torch.set_num_threads(1)
    raw = prior.build(1, seed=86801, dims=(4, 4, 0, 0), family="standard_v2", nseg=1, permute_slots=False)
    # Create explicit cold-start misalignment st.u != st.xv (= st.un) on every MV
    raw.start["u"] = torch.tensor([[0.22, 0.28, 0.35, 0.40]], dtype=raw.dtype)
    raw.start["un"] = torch.tensor([[0.38, 0.46, 0.52, 0.58]], dtype=raw.dtype)
    raw.c["aa"] = torch.zeros_like(raw.c["aa"])
    raw.P[:, :, raw.lay["fs"][0] : raw.lay["fs"][1]] = 0.0
    raw.P[:, :, raw.lay["fd"][0] : raw.lay["fd"][1]] = 0.0

    b = compile_wiring_recipe(
        raw,
        [
            ChannelWiringSpec(
                mv_idx=0, physical_device_id="D0", write_tag="D0.CMD", write_unit="%",
                role="direct_actuator", readback_source="actuator_pos", write_scale=100.0,
            ),
            ChannelWiringSpec(
                mv_idx=1, physical_device_id="D1", write_tag="D1.SP", write_unit="%",
                role="built_in_sp", readback_source="actuator_pos", write_scale=100.0,
            ),
            ChannelWiringSpec(
                mv_idx=2, physical_device_id="D2", write_tag="D2.SP", write_unit="t/h",
                role="outer_pi_sp", inner_pv_idx=2, kp=0.3 * float(raw.c["psign"][0, 2].item()),
                ti=20.0, readback_source="sp_readback", write_scale=60.0,
            ),
            ChannelWiringSpec(
                mv_idx=3, physical_device_id="D3", write_tag="D3.SP", write_unit="t/h",
                role="outer_pi_sp", inner_pv_idx=3, kp=0.3 * float(raw.c["psign"][0, 3].item()),
                ti=20.0, readback_source="actuator_pos", write_scale=60.0,
            ),
        ],
        readback_spec=ReadbackSpec.normal(1, 4, device=raw.device),
    )

    for cold_prev in ("equilibrium", "current"):
        st = reset(b, calm=True, cold_start_prev_u=cold_prev)  # type: ignore[arg-type]
        obs0 = observe(b, st, 0, units=units, unpaired=False)
        # At k = 0: ALL 4 channels have exact 0.0 write-point achieved delta!
        wp_delta_0 = obs0["mv_write_point_achieved"] - obs0["mv_write_point_prev_achieved"]
        assert torch.equal(wp_delta_0, torch.zeros_like(wp_delta_0)), (
            f"units={units}, cold_prev={cold_prev}: non-zero k=0 wp_achieved delta {wp_delta_0}"
        )
        # #789 preserved: outer_pi_sp + actuator_pos (mv 3) still falls back to wp_pos
        assert torch.equal(obs0["mv_write_point_achieved"][:, 3], obs0["mv_write_point_pos"][:, 3])
        assert torch.equal(obs0["mv_write_point_prev_achieved"][:, 3], obs0["mv_write_point_prev_pos"][:, 3])

        # Step k = 0 -> 1 -> 2 with non-zero action: verify exact cross-tick continuity and non-zero k>=1 delta
        obs_prev = obs0
        for k in range(3):
            st, _ = step(b, st, torch.full((1, 4), 0.5, dtype=b.dtype), k, calm=True)
            obs_cur = observe(b, st, k + 1, units=units, unpaired=False)
            assert torch.equal(obs_prev["mv_write_point_achieved"], obs_cur["mv_write_point_prev_achieved"])
            # Real achieved delta on direct_actuator (0) and built_in_sp (1) is non-zero at k >= 1
            if k == 0:
                delta_1 = (obs_cur["mv_write_point_achieved"] - obs_cur["mv_write_point_prev_achieved"]).abs()
                assert float(delta_1[0, 0].item()) > 1e-4
                assert float(delta_1[0, 1].item()) > 1e-4
                assert float(delta_1[0, 2].item()) > 1e-4
            obs_prev = obs_cur


def test_868_dev_wired_normal_u4_j3_exact_reproducer() -> None:
    """Exact #868 reproducer on dev-wired-normal-12x5 u=4, j=3 (both physical & normalized)."""
    torch.set_num_threads(1)
    batch = build_dev_diag_batch("dev-wired-normal-12x5", steps=720, device="cpu", use_frozen_pack=True)
    st = reset(batch, calm=False)
    for units in ("physical", "normalized"):
        obs0 = observe(batch, st, 0, units=units, unpaired=False)
        u, j = 4, 3
        assert float(obs0["mv_ach_known"][u, j].item()) == 1.0
        assert float(obs0["mv_prev_ach_known"][u, j].item()) == 0.0
        assert float((obs0["mv_achieved"][u, j] - obs0["mv_prev_achieved"][u, j]).item()) == 0.0
        assert float(
            (obs0["mv_write_point_achieved"][u, j] - obs0["mv_write_point_prev_achieved"][u, j]).item()
        ) == 0.0
        # Check EVERY active channel across all 16 units at k=0 has zero wp_achieved delta!
        active = obs0["mv_mask"] > 0.5
        all_wp_delta = (obs0["mv_write_point_achieved"] - obs0["mv_write_point_prev_achieved"])[active]
        assert float(all_wp_delta.abs().max().item()) == 0.0
