"""Unit & physics regression tests for Hflash unified WritePointPrior certification,
single-channel incumbent/Hold delegation, and opt-in `pipelined_delta_base` lane-split fix.

Strictly standalone `hflash` tests (zero `aio` imports).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import hflash
from hflash.bench import (
    ChannelDelegationController,
    PublicRunner,
    TakeoverCoverageAccumulator,
    compute_takeover_coverage_summary,
    conform,
    evaluate_with_delegation,
    freeze_pack,
    resolve_public_issuable_mv_mask,
    thaw_pack,
)
from hflash.bench.audit import _obs_equal, _scramble_sim_state_tensors
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.oracle import compute_batch_sha256, compute_wired_batch_sha256
from hflash.core.linear_kernel import CURVE_GAIN_REVERSAL
from hflash.core.step import observe, reset, step
from hflash.core.types import ProcessBatch
from hflash.plants import prior
from hflash.protocol.obs import OBS_KEYS_V3, resolve_obs_wp_dir_known
from hflash.wiring import (
    PIPELINED_DELTA_BASE_EFFECTIVE,
    PIPELINED_DELTA_BASE_LAST_SENT_WHEN_PENDING,
    PRIOR_PROV_BARE_ACTUATOR,
    PRIOR_PROV_CERTIFIED_ROLE_HIDDEN,
    PRIOR_PROV_OUTER_PI_CERTIFIED,
    PRIOR_PROV_OUTER_PI_UNVERIFIED,
    PRIOR_PROV_PLANT_NATIVE_SP,
    PRIOR_PROV_UNKNOWN,
    WIRING_ENV_VERSION_UNWIRED,
    WIRING_ENV_VERSION_V1,
    WIRING_ENV_VERSION_V2_PIPELINED_LAST_SENT,
    ChannelWiringSpec,
    CompiledWiring,
    build_non_self_cascade_wiring,
    certify_channel_write_point_prior,
    certify_write_point_prior,
    compile_wiring_recipe,
    concat_wired_batches,
    derive_write_point_prior,
    inspect_batch_write_point_priors,
    observe_wired,
    wiring_env_version,
)
from hflash.work_order import WorkOrderRecipe, clone_paired_work_order, compile_work_order


def _make_cascade_tank_batch(
    *,
    k_level_feed: float = 1.0,
    k_flow_feed: float = 1.0,
    k_level_disch: float = -1.0,
    k_flow_disch: float = 1.0,
) -> ProcessBatch:
    """Build a clean, deterministic 4-CV x 2-MV cascade tank batch (calm, zero delay, exact gains).

    Rows:
      - CV 0: Tank Level A (primary CV for MV 0, feed valve)
      - CV 1: Tank Level B (primary CV for MV 1, discharge valve)
      - CV 2: Feed Flow F0 (inner PV for MV 0)
      - CV 3: Discharge Flow F1 (inner PV for MV 1)
    """
    base = prior.build(1, seed=9101, dims=(4, 2, 0, 0), family="standard_v2", quiet=True, permute_slots=False)
    P = base.P.clone()
    c = {k: v.clone() for k, v in base.c.items()}
    start = {k: v.clone() for k, v in base.start.items()}

    # Zero out delays, friction, stiction, noise, and output nonlinearity for clean algebraic + live proof
    c["trk"] = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=base.dtype)
    c["zon"] = torch.zeros_like(c["trk"])
    c["dvr"] = torch.zeros_like(c["trk"])
    c["prc"] = c["trk"].clone()
    c["rowm"] = c["trk"].clone()
    c["mvm"] = torch.ones((1, 2), dtype=base.dtype)
    c["integ"] = torch.zeros_like(c["trk"])
    c["nlag"] = torch.zeros_like(c["trk"])
    c["aa"] = torch.zeros((1, 2), dtype=base.dtype)
    c["nw"] = torch.zeros_like(c["trk"])
    c["od_s"] = torch.zeros_like(c["trk"])
    c["slew"] = torch.full((1, 2), 0.15, dtype=base.dtype)
    c["dt"] = torch.full((1,), 5.0, dtype=base.dtype)

    # Link MV 0 -> CV 0 (Level A), MV 1 -> CV 1 (Level B)
    link = torch.zeros((1, 4, 2), dtype=base.dtype)
    link[0, 0, 0] = 1.0
    link[0, 1, 1] = 1.0
    c["link"] = link
    c["psign"] = torch.tensor(
        [[1.0 if k_level_feed > 0 else -1.0, 1.0 if k_level_disch > 0 else -1.0]],
        dtype=base.dtype,
    )

    K_mat = torch.zeros((1, 4, 2), dtype=base.dtype)
    K_mat[0, 0, 0] = k_level_feed
    K_mat[0, 1, 1] = k_level_disch
    K_mat[0, 2, 0] = k_flow_feed
    K_mat[0, 3, 1] = k_flow_disch

    a_k, b_k, _ = base.lay["K"]
    for s_i in range(base.nseg):
        P[:, s_i, a_k:b_k] = K_mat.flatten(1)
        for zf in ("dead", "fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i", "c1r"):
            a_f, b_f, _ = base.lay[zf]
            P[:, s_i, a_f:b_f] = 0.0
        a_c0, b_c0, _ = base.lay["c0r"]
        P[:, s_i, a_c0:b_c0] = 1.0
        a_p1, b_p1, _ = base.lay["p1r"]
        P[:, s_i, a_p1:b_p1] = -0.5  # fast first-order lag tau = 2 ticks
        a_g, b_g, _ = base.lay["gam"]
        P[:, s_i, a_g:b_g] = 1.0

    # Set exact steady-state equilibrium at u = 0.50 -> v = 0.50
    un0 = torch.full((1, 2), 0.50, dtype=base.dtype)
    start["u"] = un0.clone()
    start["un"] = un0.clone()
    from hflash.core.linear_kernel import valve_flow

    ue0 = valve_flow(un0, torch.ones((1, 2), dtype=base.dtype), c["mvm"])
    start["ue"] = ue0.clone()
    start["v"] = torch.full((1, 4), 0.50, dtype=base.dtype)
    bias0 = 0.50 - (K_mat * ue0[:, None, :]).sum(dim=-1)
    c["bias"] = bias0
    if "bias" in base.lay:
        a_b, b_b, _ = base.lay["bias"]
        for s_i in range(base.nseg):
            P[:, s_i, a_b:b_b] = bias0

    return ProcessBatch(
        n=1,
        dims=(4, 2, 0, 0),
        P=P,
        lay=base.lay,
        T=base.T.clone(),
        tlay=base.tlay,
        c=c,
        start=start,
        seg_k=base.seg_k.clone(),
        kinds=base.kinds.clone(),
        ramp=base.ramp.clone(),
        hold_k=base.hold_k.clone(),
        k_first=base.k_first.clone(),
        settled_k=base.settled_k.clone(),
        dmax=base.dmax,
        seed=base.seed,
        row_names=("level_feed_tank", "level_disch_tank", "flow_feed", "flow_disch"),
        mv_names=("valve_feed", "valve_disch"),
    )


# ---------------------------------------------------------------------------
# 1. Feed-vs-Discharge Counterexample: Write-Point Direction != Inner PID Action
# ---------------------------------------------------------------------------
def test_feed_vs_discharge_counterexample_write_point_sign_ne_pid_action_sign() -> None:
    """Prove algebraically AND via live `step_wired` simulation that write-point -> primary CV
    steady-state direction is STRICTLY distinct from BOTH inner-loop PID direct/reverse action
    AND bare-actuator `psign`.
    """
    # ---- Part A: Feed Flow vs Discharge Flow (BOTH inner flow PIDs direct-acting kp > 0!)
    batch_raw = _make_cascade_tank_batch(
        k_level_feed=+1.0,
        k_flow_feed=+1.0,
        k_level_disch=-1.0,  # opening discharge valve LOWERS tank level!
        k_flow_disch=+1.0,   # opening discharge valve RAISES discharge flow!
    )
    ch_feed_raw = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="FIC_FEED",
        write_tag="FIC_FEED.SP",
        write_unit="m3/h",
        role="outer_pi_sp",
        inner_pv_idx=2,  # flow_feed
        kp=+0.50,        # direct-acting flow PI
        ti=10.0,
        readback_source="sp_readback",
        write_offset=0.0,
        write_scale=100.0,
        sp_lo=0.0,
        sp_hi=100.0,
    )
    ch_disch_raw = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="FIC_DISCH",
        write_tag="FIC_DISCH.SP",
        write_unit="m3/h",
        role="outer_pi_sp",
        inner_pv_idx=3,  # flow_disch
        kp=+0.50,        # ALSO direct-acting flow PI!
        ti=10.0,
        readback_source="sp_readback",
        write_offset=0.0,
        write_scale=100.0,
        sp_lo=0.0,
        sp_hi=100.0,
    )

    ch_feed, pr_feed = certify_channel_write_point_prior(batch_raw, 0, 0, ch_feed_raw, disclose=True)
    ch_disch, pr_disch = certify_channel_write_point_prior(batch_raw, 0, 1, ch_disch_raw, disclose=True)

    # BOTH inner flow PIDs are direct-acting (+1.0), yet their write-point -> tank-level directions are OPPOSITE!
    assert pr_feed.inner_pid_action_sign == +1.0
    assert pr_disch.inner_pid_action_sign == +1.0
    assert pr_feed.inner_loop_stabilizing is True
    assert pr_disch.inner_loop_stabilizing is True
    assert pr_feed.write_point_sign == +1.0
    assert pr_disch.write_point_sign == -1.0
    assert pr_disch.write_point_sign != pr_disch.inner_pid_action_sign
    assert ch_feed.prior_direction_certified is True and ch_feed.certified_gain_sign == +1.0
    assert ch_disch.prior_direction_certified is True and ch_disch.certified_gain_sign == -1.0

    # Verify live physics: stepping BOTH flow SPs UP (+0.5 slew on tick 0, then hold) drives
    # level_feed_tank UP (ΔL0 > 0) and level_disch_tank DOWN (ΔL1 < 0)!
    b_wired = compile_wiring_recipe(batch_raw, [[ch_feed, ch_disch]])
    st = reset(b_wired, calm=True)
    obs0 = observe(b_wired, st, 0, include_wp_dir_prior=True)
    assert obs0["gain_sign"][0].tolist() == [+1.0, -1.0]
    assert obs0["mv_wp_dir_known"][0].tolist() == [1.0, 1.0]
    assert obs0["mv_wp_dir_provenance"][0].tolist() == [
        PRIOR_PROV_OUTER_PI_CERTIFIED,
        PRIOR_PROV_OUTER_PI_CERTIFIED,
    ]
    y0 = st.yt[0].clone()
    st, _ = step(b_wired, st, torch.tensor([[+0.5, +0.5]], dtype=b_wired.dtype), 0, calm=True)
    for k in range(1, 40):
        st, _ = step(b_wired, st, torch.zeros((1, 2), dtype=b_wired.dtype), k, calm=True)
    dy = st.yt[0] - y0
    assert float(dy[2].item()) > 0.05  # feed flow rose to track higher SP
    assert float(dy[3].item()) > 0.05  # discharge flow ALSO rose to track higher SP
    assert float(dy[0].item()) > 0.05  # feed tank level ROSE (+1)
    assert float(dy[1].item()) < -0.05  # discharge tank level FELL (-1)

    # ---- Part B: Air-to-Close (reverse-acting) Discharge Valve (K_flow=-1, kp=-0.5, K_level=+1)
    # Here bare_actuator_sign = +1.0, inner_pid_action_sign = -1.0, yet TRUE write_point_sign = -1.0 != bare_actuator_sign!
    batch_atc = _make_cascade_tank_batch(
        k_level_feed=-1.0,   # cooling valve on self-wrapped loop (Case C below)
        k_flow_feed=-1.0,
        k_level_disch=+1.0,  # ATC valve: raising u closes discharge valve -> level RISES
        k_flow_disch=-1.0,   # ATC valve: raising u closes discharge valve -> flow FALLS
    )
    ch_cool_self = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="TIC_COOL",
        write_tag="TIC_COOL.SP",
        write_unit="C",
        role="outer_pi_sp",
        inner_pv_idx=0,  # self-wrapped around primary CV 0 (K_prim = -1.0)!
        kp=-0.50,        # reverse-acting inner PI
        ti=10.0,
        readback_source="sp_readback",
    )
    ch_atc_disch = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="FIC_DISCH_ATC",
        write_tag="FIC_DISCH_ATC.SP",
        write_unit="m3/h",
        role="outer_pi_sp",
        inner_pv_idx=3,  # flow_disch (K_in = -1.0)
        kp=-0.50,        # reverse-acting inner PI
        ti=10.0,
        readback_source="sp_readback",
    )
    ch_cool_c, pr_cool = certify_channel_write_point_prior(batch_atc, 0, 0, ch_cool_self, disclose=True)
    ch_atc_c, pr_atc = certify_channel_write_point_prior(batch_atc, 0, 1, ch_atc_disch, disclose=True)

    # Self-wrapped cooling loop: bare=-1, pid_action=-1, TRUE write_point_sign = +1 (differs from BOTH!)
    assert pr_cool.bare_actuator_sign == -1.0
    assert pr_cool.inner_pid_action_sign == -1.0
    assert pr_cool.write_point_sign == +1.0
    # ATC discharge loop: bare=+1, pid_action=-1, TRUE write_point_sign = -1 (differs from bare!)
    assert pr_atc.bare_actuator_sign == +1.0
    assert pr_atc.inner_pid_action_sign == -1.0
    assert pr_atc.write_point_sign == -1.0

    # Live simulation confirms BOTH signs!
    b_atc_w = compile_wiring_recipe(batch_atc, [[ch_cool_c, ch_atc_c]])
    st2 = reset(b_atc_w, calm=True)
    y2_0 = st2.yt[0].clone()
    st2, _ = step(b_atc_w, st2, torch.tensor([[+0.5, +0.5]], dtype=b_atc_w.dtype), 0, calm=True)
    for k in range(1, 40):
        st2, _ = step(b_atc_w, st2, torch.zeros((1, 2), dtype=b_atc_w.dtype), k, calm=True)
    dy2 = st2.yt[0] - y2_0
    assert float(dy2[0].item()) > 0.05   # raising cooling TIC.SP RAISED temperature (+1)
    assert float(dy2[1].item()) < -0.05  # raising ATC discharge FIC.SP LOWERED level (-1)

    # ---- Part C: Destabilizing wrong-sign inner PI (kp * K_in < 0) refuses certification
    ch_bad_pi = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="BAD_PI",
        write_tag="BAD_PI.SP",
        write_unit="m3/h",
        role="outer_pi_sp",
        inner_pv_idx=2,
        kp=-0.50,  # WRONG SIGN for K_flow_feed = +1.0!
        ti=10.0,
    )
    ch_bad_out, pr_bad = certify_channel_write_point_prior(batch_raw, 0, 0, ch_bad_pi, disclose=True)
    assert pr_bad.inner_loop_stabilizing is False
    assert pr_bad.write_point_sign == 0.0
    assert ch_bad_out.prior_direction_certified is False
    assert ch_bad_out.certified_gain_sign is None


# ---------------------------------------------------------------------------
# 2. Public Disclosure Contract: Legacy Parity, Permutation, Unpaired, Role-Hiding, Gate 3
# ---------------------------------------------------------------------------
def test_wp_dir_disclosure_legacy_parity_permutation_unpaired_and_role_hiding() -> None:
    # A. Unwired batch: default include_wp_dir_prior=False keeps exact 34-key OBS_KEYS_V3
    b_unw = prior.build(2, seed=9201, dims=(12, 5), family="standard_v2", permute_slots=True)
    st_unw = reset(b_unw, calm=True)
    o_leg = observe(b_unw, st_unw, 0, obs_version="v3")
    assert set(o_leg.keys()) == set(OBS_KEYS_V3)
    assert "mv_wp_dir_known" not in o_leg
    assert "mv_wp_dir_provenance" not in o_leg

    # Opt-in include_wp_dir_prior=True exposes exact aligned mv_wp_dir_known & mv_wp_dir_provenance
    o_wp = observe(b_unw, st_unw, 0, obs_version="v3", include_wp_dir_prior=True)
    assert "mv_wp_dir_known" in o_wp and "mv_wp_dir_provenance" in o_wp
    expected_known = (o_wp["gain_sign"].abs() > 0.5) & (o_wp["mv_mask"] > 0.5)
    assert torch.equal(o_wp["mv_wp_dir_known"], expected_known.to(o_wp["mv_pos"].dtype))
    assert torch.equal(resolve_obs_wp_dir_known(o_leg), o_wp["mv_wp_dir_known"])
    assert torch.equal(resolve_obs_wp_dir_known(o_wp), o_wp["mv_wp_dir_known"])
    # NumPy parity for resolve_obs_wp_dir_known
    o_wp_np = {k: v.detach().cpu().numpy() for k, v in o_wp.items()}
    assert np.array_equal(resolve_obs_wp_dir_known(o_wp_np), o_wp["mv_wp_dir_known"].numpy())

    # Unpaired masking strictly zeroes mv_wp_dir_known and sets provenance to PRIOR_PROV_UNKNOWN
    o_unp = observe(b_unw, st_unw, 0, obs_version="v3", unpaired=True, include_wp_dir_prior=True)
    assert bool((o_unp["mv_wp_dir_known"] == 0.0).all().item())
    assert bool((o_unp["mv_wp_dir_provenance"] == PRIOR_PROV_UNKNOWN).all().item())

    # B. Non-monotone CURVE_GAIN_REVERSAL fold -> mv_wp_dir_known == 0.0
    b_rev = _make_cascade_tank_batch()
    b_rev.c["curve_kind"] = torch.tensor([[CURVE_GAIN_REVERSAL, 0, 0, 0]], dtype=torch.long)
    b_rev.c["psign"][0, 0] = 0.0
    pr_rev = inspect_batch_write_point_priors(b_rev, episode=0)[0]
    assert pr_rev[0].write_point_sign == 0.0 and pr_rev[0].certified is False
    assert pr_rev[1].write_point_sign == -1.0 and pr_rev[1].certified is True
    o_rev = observe(b_rev, reset(b_rev, calm=True), 0, include_wp_dir_prior=True)
    assert o_rev["mv_wp_dir_known"][0].tolist() == [0.0, 1.0]
    assert o_rev["mv_wp_dir_provenance"][0].tolist() == [PRIOR_PROV_UNKNOWN, PRIOR_PROV_BARE_ACTUATOR]

    # C. Wired batch with expose_role_to_policy=False NEVER leaks hidden role in mv_wp_dir_provenance!
    b_base = _make_cascade_tank_batch()
    ch0_hidden_cert, _ = certify_channel_write_point_prior(
        b_base,
        0,
        0,
        ChannelWiringSpec(
            mv_idx=0,
            physical_device_id="DEV0",
            write_tag="DEV0.SP",
            write_unit="m3/h",
            role="outer_pi_sp",
            inner_pv_idx=2,
            kp=0.5,
            ti=10.0,
            expose_role_to_policy=False,
        ),
        disclose=True,
    )
    ch1_hidden_uncert = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="DEV1",
        write_tag="DEV1.SP",
        write_unit="m3/h",
        role="outer_pi_sp",
        inner_pv_idx=3,
        kp=0.5,
        ti=10.0,
        expose_role_to_policy=False,
        prior_direction_certified=False,
    )
    # Apply non-trivial MV permutation [1, 0] to verify exact slot permutation of all new fields!
    b_base.mv_perm = torch.tensor([1, 0], dtype=torch.long)
    b_w_hid = compile_wiring_recipe(b_base, [[ch0_hidden_cert, ch1_hidden_uncert]])
    st_wh = reset(b_w_hid, calm=True)
    o_wh = observe(b_w_hid, st_wh, 0, include_wiring_role=True, include_wp_dir_prior=True)
    # Public slot 0 = canonical MV 1 (uncertified, hidden); public slot 1 = canonical MV 0 (certified, hidden)
    assert o_wh["gain_sign"][0].tolist() == [0.0, 1.0]
    assert o_wh["mv_wp_dir_known"][0].tolist() == [0.0, 1.0]
    assert o_wh["mv_wp_dir_provenance"][0].tolist() == [PRIOR_PROV_UNKNOWN, PRIOR_PROV_CERTIFIED_ROLE_HIDDEN]

    # Gate-3 hidden-state scrambling invariance with include_wp_dir_prior=True
    gen = torch.Generator(device="cpu").manual_seed(9202)
    st_scr, _, _ = _scramble_sim_state_tensors(st_wh, gen, scramble_wiring=True)
    o_wh_scr = observe(b_w_hid, st_scr, 0, include_wiring_role=True, include_wp_dir_prior=True)
    assert _obs_equal(o_wh, o_wh_scr)

    # observe_wired includes mv_wp_dir_known & mv_wp_dir_provenance by default
    ow = observe_wired(b_w_hid, st_wh, 0)
    assert torch.equal(ow["mv_wp_dir_known"], o_wh["mv_wp_dir_known"])
    assert torch.equal(ow["mv_wp_dir_provenance"], o_wh["mv_wp_dir_provenance"])

    # Explicitly withholding direction on a direct_actuator channel via prior_direction_disclosed=False
    ch_undisclosed = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="V_UNDISC",
        write_tag="V_UNDISC.CMD",
        write_unit="%",
        role="direct_actuator",
        prior_direction_disclosed=False,
    )
    ch_vis = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="V_VIS",
        write_tag="V_VIS.CMD",
        write_unit="%",
        role="direct_actuator",
    )
    b_undisc = compile_wiring_recipe(_make_cascade_tank_batch(), [[ch_undisclosed, ch_vis]])
    o_und = observe(b_undisc, reset(b_undisc, calm=True), 0, include_wp_dir_prior=True)
    assert o_und["gain_sign"][0].tolist() == [0.0, -1.0]
    assert o_und["mv_wp_dir_known"][0].tolist() == [0.0, 1.0]
    assert o_und["mv_wp_dir_provenance"][0].tolist() == [PRIOR_PROV_UNKNOWN, PRIOR_PROV_BARE_ACTUATOR]


# ---------------------------------------------------------------------------
# 3. WorkOrder Certification Modes, VOI Pairing & Frozen Pack SHA-256 Parity
# ---------------------------------------------------------------------------
def test_work_order_certification_modes_voi_pairing_and_pack_sha256_parity(tmp_path: Path) -> None:
    raw = prior.build(6, seed=9301, dims=(12, 5), family="standard_v2", permute_slots=False)

    # A. Default recipe omits opt-in fields in to_dict() for 100% legacy SHA-256 parity
    rec_def = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(1,),
        in_flight_policies=("ordered_pipelined",),
        readback_modes=("normal",),
        plan_steps=24,
        fixed_nseg=max(1, int(raw.nseg)),
    )
    d_def = rec_def.to_dict()
    assert "wp_prior_certification" not in d_def
    assert "pipelined_delta_base" not in d_def
    assert WorkOrderRecipe.from_dict(d_def) == rec_def

    wo_unc = compile_work_order(raw, rec_def, seed=9302, calm_reset=True)
    o_unc = observe(wo_unc.batch, wo_unc.initial_state, 0, include_wp_dir_prior=True)
    mvm_b = wo_unc.batch.c["mvm"] > 0.5
    assert bool((o_unc["mv_wp_dir_known"][mvm_b] == 0.0).all().item())
    assert bool((o_unc["gain_sign"][mvm_b] == 0.0).all().item())
    assert bool((o_unc["mv_wp_dir_provenance"][mvm_b] == PRIOR_PROV_OUTER_PI_UNVERIFIED).all().item())

    # B. certified_all certifies every certifiable outer_pi_sp channel (self-wrapped -> +1.0!)
    rec_all = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(1,),
        in_flight_policies=("ordered_pipelined",),
        readback_modes=("normal",),
        plan_steps=24,
        fixed_nseg=max(1, int(raw.nseg)),
        wp_prior_certification="certified_all",
    )
    assert rec_all.to_dict()["wp_prior_certification"] == "certified_all"
    assert WorkOrderRecipe.from_dict(rec_all.to_dict()) == rec_all
    wo_all = compile_work_order(raw, rec_all, seed=9302, calm_reset=True)
    o_all = observe(wo_all.batch, wo_all.initial_state, 0, include_wp_dir_prior=True)
    assert bool((o_all["mv_wp_dir_known"][mvm_b] == 1.0).all().item())
    assert bool((o_all["gain_sign"][mvm_b].abs() == 1.0).all().item())
    assert bool((o_all["mv_wp_dir_provenance"][mvm_b] == PRIOR_PROV_OUTER_PI_CERTIFIED).all().item())

    # C. Exact VOI paired clone: physical_task_id IDENTICAL, controller_view_id DISTINCT!
    wo_paired_cert = clone_paired_work_order(wo_unc, wp_prior_certification="certified_all", calm_reset=True)
    assert wo_paired_cert.physical_task_id == wo_unc.physical_task_id
    assert wo_paired_cert.unit_physical_task_ids == wo_unc.unit_physical_task_ids
    assert wo_paired_cert.controller_view_id != wo_unc.controller_view_id
    assert wo_paired_cert.work_order_id != wo_unc.work_order_id
    o_pc = observe(wo_paired_cert.batch, wo_paired_cert.initial_state, 0, include_wp_dir_prior=True)
    assert bool((o_pc["mv_wp_dir_known"][mvm_b] == 1.0).all().item())

    # D. certified_partial: mix of certified & uncertified channels, strictly rebucketing-invariant!
    rec_part = WorkOrderRecipe(
        split="dev",
        wiring_modes=("all_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        in_flight_policies=("ordered_pipelined",),
        readback_modes=("normal",),
        plan_steps=24,
        fixed_nseg=max(1, int(raw.nseg)),
        wp_prior_certification="certified_partial",
        wp_prior_certified_prob=0.5,
    )
    wo_part = compile_work_order(raw, rec_part, seed=9305, calm_reset=True)
    o_part = observe(wo_part.batch, wo_part.initial_state, 0, include_wp_dir_prior=True)
    n_known = int((o_part["mv_wp_dir_known"][mvm_b] > 0.5).sum().item())
    n_tot = int(mvm_b.sum().item())
    assert 0 < n_known < n_tot, f"Expected partial certification, got {n_known}/{n_tot}"
    # Verify unit-level rebucketing invariance
    sub = wo_part.select_units([4, 1])
    assert sub.unit_controller_view_ids == (wo_part.unit_controller_view_ids[4], wo_part.unit_controller_view_ids[1])

    # E. Pack freeze/thaw roundtrip & legacy pack omission of default pipelined_delta_base_id
    w_pack_def = wo_unc.batch.wiring_spec.to_pack_dict()
    assert "pipelined_delta_base_id" not in w_pack_def["tensors"]
    assert "pipelined_delta_base" not in w_pack_def["meta"]["channel_specs"][0][0]
    assert "prior_direction_disclosed" not in w_pack_def["meta"]["channel_specs"][0][0]

    wo_pipe_fix = clone_paired_work_order(wo_unc, pipelined_delta_base="last_sent_when_pending", calm_reset=True)
    assert wiring_env_version(raw) == WIRING_ENV_VERSION_UNWIRED
    assert wo_unc.env_version == WIRING_ENV_VERSION_V1
    assert wo_pipe_fix.env_version == WIRING_ENV_VERSION_V2_PIPELINED_LAST_SENT
    assert wo_pipe_fix.work_order_id != wo_unc.work_order_id
    assert compute_wired_batch_sha256([wo_pipe_fix.batch]) != compute_wired_batch_sha256([wo_unc.batch])
    assert compute_batch_sha256([wo_pipe_fix.batch], version="auto") != compute_batch_sha256(
        [wo_unc.batch], version="auto"
    )
    w_pack_fix = wo_pipe_fix.batch.wiring_spec.to_pack_dict()
    assert "pipelined_delta_base_id" in w_pack_fix["tensors"]

    p_fix = tmp_path / "wired_pipe_fix.npz"
    freeze_pack([wo_pipe_fix.batch], p_fix, suite_name="pipe-fix-test")
    thawed, _ = thaw_pack(p_fix)
    assert thawed[0].wiring_spec is not None
    assert thawed[0].wiring_spec.env_version == WIRING_ENV_VERSION_V2_PIPELINED_LAST_SENT
    assert torch.equal(
        thawed[0].wiring_spec.pipelined_delta_base_id,
        wo_pipe_fix.batch.wiring_spec.pipelined_delta_base_id,
    )
    assert compute_wired_batch_sha256([thawed[0]]) == compute_wired_batch_sha256([wo_pipe_fix.batch])
    assert compute_batch_sha256([thawed[0]], version="auto") == compute_batch_sha256(
        [wo_pipe_fix.batch], version="auto"
    )


# ---------------------------------------------------------------------------
# 4. Single-Channel Incumbent / Hold Delegation & Whole-Plant Takeover Coverage
# ---------------------------------------------------------------------------
class _ConstDeltaPublicController:
    """Simple public controller commanding a fixed delta on every active MV."""

    PRIVILEGED = False

    def __init__(self, val: float = 0.25) -> None:
        self.val = float(val)

    def reset(self, spec: Any) -> None:
        self._spec = spec

    def act(self, obs: dict[str, Any]) -> torch.Tensor:
        return torch.full_like(obs["mv_pos"], self.val) * obs["mv_mask"]


class _PrivDummy:
    PRIVILEGED = True

    def reset(self, batch: Any) -> None:
        pass

    def act(self, obs: Any) -> torch.Tensor:
        return torch.zeros_like(obs["mv_pos"])


def test_single_channel_delegation_and_takeover_coverage_contract() -> None:
    # Build 3-unit wired batch:
    #   Unit 0: all_direct (2/2 known -> FULL takeover = 100%)
    #   Unit 1: mixed_direct_sp uncertified (1/2 known -> PARTIAL takeover = 50%)
    #   Unit 2: all_sp uncertified (0/2 known -> ZERO takeover = 0%)
    raw3 = prior.build(3, seed=9401, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False)
    for u_i in range(3):
        raw3.c["mvm"][u_i, :] = 1.0
        raw3.c["psign"][u_i, :] = torch.tensor([1.0, -1.0], dtype=raw3.dtype)

    def _compile_u(u_i: int, mode: str) -> ProcessBatch:
        sub = raw3.select_units([u_i])
        rec = WorkOrderRecipe(
            split="dev",
            wiring_modes=(mode,),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            in_flight_policies=("ordered_pipelined",),
            readback_modes=("normal",),
            plan_steps=20,
            fixed_nseg=max(1, int(sub.nseg)),
        )
        return compile_work_order(sub, rec, seed=9402 + u_i, calm_reset=True).batch

    b_cat = concat_wired_batches([_compile_u(0, "all_direct"), _compile_u(1, "mixed_direct_sp"), _compile_u(2, "all_sp")])

    # 1. Default Hold delegation on unknown-direction channels via evaluate_with_delegation
    primary = _ConstDeltaPublicController(0.30)
    res, summary = evaluate_with_delegation(b_cat, primary, steps=16, calm=True, include_wp_dir_prior=True)
    assert res.delegation_audit == summary
    assert summary["n_units"] == 3
    assert summary["unit_takeover_status"] == ["full", "partial", "zero"]
    assert summary["takeover_unit_full_pct"] == pytest.approx(100.0 / 3.0, abs=1e-6)
    assert summary["takeover_unit_partial_pct"] == pytest.approx(100.0 / 3.0, abs=1e-6)
    assert summary["takeover_unit_zero_pct"] == pytest.approx(100.0 / 3.0, abs=1e-6)
    assert (
        summary["takeover_unit_full_pct"]
        + summary["takeover_unit_partial_pct"]
        + summary["takeover_unit_zero_pct"]
    ) == pytest.approx(100.0, abs=1e-9)
    # 2/2 + 1/2 + 0/2 = 3/6 writable MVs controlled by AIO -> exact 50.0%
    assert summary["takeover_mv_coverage_pct"] == pytest.approx(50.0, abs=1e-6)
    assert summary["delegated_hold_wp_mv_pct"] == pytest.approx(50.0, abs=1e-6)
    # All 3 delegated channels are outer_pi_sp (inner PI keeps regulating), 0 direct_actuator delegated
    assert summary["delegated_inner_reg_hold_mv_pct"] == pytest.approx(50.0, abs=1e-6)
    assert summary["delegated_direct_hold_wp_mv_pct"] == pytest.approx(0.0, abs=1e-6)
    assert summary["delegation_fallback_mode"] == "hold_wp"
    # Honest whole-plant cost MUST equal mean official unit_losses across ALL 3 units (zero cherry-picking!)
    assert summary["whole_plant_cost"] == pytest.approx(float(res.unit_losses.mean().item()), abs=1e-9)

    # Delegating direct_actuator explicitly reports delegated_direct_hold_wp_mv_pct (NOT inner-reg!)
    res_dir_del, sum_dir_del = evaluate_with_delegation(
        b_cat.select_units([0]),
        primary,
        delegate_unknown_dir=False,
        static_takeover_mask=torch.tensor([[True, False]]),
        steps=8,
        calm=True,
    )
    assert sum_dir_del["takeover_mv_coverage_pct"] == pytest.approx(50.0, abs=1e-6)
    assert sum_dir_del["delegated_direct_hold_wp_mv_pct"] == pytest.approx(50.0, abs=1e-6)
    assert sum_dir_del["delegated_inner_reg_hold_mv_pct"] == pytest.approx(0.0, abs=1e-6)
    assert sum_dir_del["delegation_fallback_mode"] == "hold_wp"
    assert sum_dir_del["whole_plant_cost"] == pytest.approx(float(res_dir_del.unit_losses.mean().item()), abs=1e-9)

    # Unit 2 (100% delegated to Hold) must match standalone Hold bit-for-bit!
    res_hold = PublicRunner(calm=True).run(b_cat, Hold(), steps=16)
    assert float(res.unit_losses[2].item()) == pytest.approx(float(res_hold.unit_losses[2].item()), abs=1e-12)
    # Unit 0 (100% taken over) moved away from Hold
    assert not torch.equal(res.final_state.u[0], res_hold.final_state.u[0])
    assert torch.equal(res.final_state.u[2], res_hold.final_state.u[2])

    # 2. Custom PublicController incumbent on delegated channels (runs incumbent on ~takeover_mask)
    inc = _ConstDeltaPublicController(-0.20)
    res_inc, sum_inc = evaluate_with_delegation(b_cat, primary, incumbent=inc, steps=10, calm=True)
    assert sum_inc["takeover_mv_coverage_pct"] == pytest.approx(50.0, abs=1e-6)
    assert sum_inc["delegation_fallback_mode"] == "controller:_ConstDeltaPublicController"
    assert sum_inc["whole_plant_cost"] == pytest.approx(float(res_inc.unit_losses.mean().item()), abs=1e-9)
    # Unit 2 now ran incumbent (-0.20) instead of Hold (0.0)
    assert not torch.equal(res_inc.final_state.u[2], res_hold.final_state.u[2])

    # 3. Dynamic per-tick policy takeover_mask_fn (delegates for k < 5, takes over for k >= 5)
    tick_box = {"k": 0}

    def _dyn_mask(obs: dict[str, Any]) -> torch.Tensor:
        k_now = tick_box["k"]
        tick_box["k"] += 1
        return torch.full_like(obs["mv_pos"], k_now >= 5, dtype=torch.bool)

    res_dyn, sum_dyn = evaluate_with_delegation(
        b_cat.select_units([0]),
        primary,
        delegate_unknown_dir=False,
        takeover_mask_fn=_dyn_mask,
        steps=10,
        calm=True,
    )
    assert sum_dyn["takeover_mv_coverage_pct"] == pytest.approx(50.0, abs=1e-6)
    assert sum_dyn["unit_takeover_status"] == ["partial"]
    assert sum_dyn["whole_plant_cost"] == pytest.approx(float(res_dyn.unit_losses.mean().item()), abs=1e-9)

    # 4. Stateless helper matches accumulator identically & privileged controllers are rejected
    stat_sum = compute_takeover_coverage_summary(
        torch.tensor([[True, True], [True, False], [False, False]]),
        torch.ones((3, 2), dtype=torch.bool),
        unit_losses=torch.tensor([10.0, 20.0, 30.0]),
    )
    assert stat_sum["takeover_mv_coverage_pct"] == pytest.approx(50.0)
    assert stat_sum["whole_plant_cost"] == pytest.approx(20.0)

    with pytest.raises(PermissionError):
        ChannelDelegationController(_PrivDummy())
    with pytest.raises(PermissionError):
        ChannelDelegationController(primary, incumbent=_PrivDummy())


# ---------------------------------------------------------------------------
# 5. Opt-In `pipelined_delta_base="last_sent_when_pending"` Eliminates ordD1 Ping-Pong
# ---------------------------------------------------------------------------
def test_pipelined_delta_base_eliminates_ordD1_lane_split_with_zero_legacy_and_hold_diff() -> None:
    torch.set_num_threads(1)
    p = prior.build(2, seed=9501, dims=(12, 5), family="standard_v2", permute_slots=True)

    def _make_batch(pdb: str, policy: str, period: int, delay: int) -> ProcessBatch:
        rec = WorkOrderRecipe(
            split="dev",
            wiring_modes=("all_direct",),
            period_ticks_choices=(period,),
            delay_ticks_choices=(delay,),
            in_flight_policies=(policy,),  # type: ignore[arg-type]
            zero_delta_policy="no_send",
            pipelined_delta_base=pdb,  # type: ignore[arg-type]
            readback_modes=("normal",),
            plan_steps=40,
            fixed_nseg=max(1, int(p.nseg)),
        )
        return compile_work_order(p, rec, seed=9502, calm_reset=True).batch

    # A. ordD1 (period=1, delay=1, ordered_pipelined, no_send):
    # Alternating +0.75, -0.75, +0.75, -0.75 splits into diverging even/odd integrators under "effective",
    # while "last_sent_when_pending" bounds EVERY consecutive jump <= 0.75 * wp_slew!
    b_eff = _make_batch("effective", "ordered_pipelined", 1, 1)
    b_fix = _make_batch("last_sent_when_pending", "ordered_pipelined", 1, 1)

    def _measure_pingpong(b_cur: ProcessBatch) -> tuple[float, float]:
        st = reset(b_cur, calm=True, cold_start_prev_u="current")
        peak_ratio = 0.0
        total_wp_tv = 0.0
        for k in range(20):
            o = observe(b_cur, st, k, units="physical", obs_version="v3")
            wp_slew = o["mv_write_point_slew"][0, 3].item()
            if wp_slew > 1e-12:
                dw = abs(float(o["mv_write_point_pos"][0, 3].item()) - float(o["mv_write_point_prev_pos"][0, 3].item()))
                peak_ratio = max(peak_ratio, dw / wp_slew)
                total_wp_tv += dw / wp_slew
            a = torch.zeros_like(o["mv_write_point_pos"])
            if k < 16:
                a[0, 3] = 0.75 if (k % 2 == 0) else -0.75
            st, _ = step(b_cur, st, a, k, calm=True)
        return peak_ratio, total_wp_tv

    peak_eff, tv_eff = _measure_pingpong(b_eff)
    peak_fix, tv_fix = _measure_pingpong(b_fix)
    assert peak_eff > 4.0, f"Expected unbounded lane-split divergence under legacy 'effective', got {peak_eff}"
    assert peak_fix <= 0.75 + 1e-4, f"Expected <= 0.75x slew under 'last_sent_when_pending', got {peak_fix}"
    assert tv_fix < tv_eff * 0.25

    # B. Bit-exact 0.000000 diff on Hold even on ordD1!
    res_h_eff = PublicRunner(calm=True).run(b_eff, Hold(), steps=24)
    res_h_fix = PublicRunner(calm=True).run(b_fix, Hold(), steps=24)
    assert torch.equal(res_h_eff.unit_losses, res_h_fix.unit_losses)
    assert torch.equal(res_h_eff.final_state.u, res_h_fix.final_state.u)
    assert torch.equal(res_h_eff.final_state.yt, res_h_fix.final_state.yt)

    # C. Bit-exact 0.000000 diff on ALL non-ordD1 regimes for active controllers!
    for policy, period, delay in (
        ("ordered_pipelined", 1, 0),
        ("single_in_flight", 1, 1),
        ("unconfirmed", 1, 1),
        ("ordered_pipelined", 2, 1),
    ):
        b1 = _make_batch("effective", policy, period, delay)
        b2 = _make_batch("last_sent_when_pending", policy, period, delay)
        ctl1 = _ConstDeltaPublicController(0.35)
        ctl2 = _ConstDeltaPublicController(0.35)
        r1 = PublicRunner(calm=True).run(b1, ctl1, steps=24)
        r2 = PublicRunner(calm=True).run(b2, ctl2, steps=24)
        assert torch.equal(r1.unit_losses, r2.unit_losses), f"Mismatch on {(policy, period, delay)}"
        assert torch.equal(r1.final_state.u, r2.final_state.u)
        assert torch.equal(r1.final_state.yt, r2.final_state.yt)


# ---------------------------------------------------------------------------
# 6. Zero Host-Sync Hot-Path Guard
# ---------------------------------------------------------------------------
def test_zero_host_sync_on_wp_dir_obs_pipelined_step_and_delegation_update(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = prior.build(2, seed=9601, dims=(4, 2, 0, 0), family="standard_v2", permute_slots=False)
    rec = WorkOrderRecipe(
        split="dev",
        wiring_modes=("mixed_direct_sp",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(1,),
        in_flight_policies=("ordered_pipelined",),
        pipelined_delta_base="last_sent_when_pending",
        wp_prior_certification="certified_all",
        readback_modes=("normal",),
        plan_steps=16,
        fixed_nseg=max(1, int(raw.nseg)),
    )
    wo = compile_work_order(raw, rec, seed=9602, calm_reset=True)
    b = wo.batch
    st = wo.initial_state.clone()
    acc = TakeoverCoverageAccumulator(b.n, b.nmv, device=b.device)
    act = torch.full((b.n, b.nmv), 0.2, dtype=b.dtype, device=b.device)

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Unexpected host synchronization on Hflash hot path!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbid)
    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid)

    for k in range(6):
        o = observe(b, st, k, obs_version="v3", include_wiring_role=True, include_wp_dir_prior=True)
        known = resolve_obs_wp_dir_known(o) > 0.5
        acc.update(
            known,
            o["mv_mask"] > 0.5,
            issuable_mask=resolve_public_issuable_mv_mask(o),
            role_id=o["wiring_role_id"],
        )
        st, _ = step(b, st, act, k, calm=True)


# ---------------------------------------------------------------------------
# 7. Coupled Multi-Inner-Loop Counterexamples, Singular Inner Matrix, psign==0,
#    Non-Self Cascade Helper (+1 & -1), and Periodic-Window Issuable Coverage
# ---------------------------------------------------------------------------
def _make_coupled_3cv_2mv_batch(
    k_inner: tuple[tuple[float, float], tuple[float, float]] = ((0.85, 0.18), (0.18, 0.85)),
    k_prim: tuple[float, float] = (0.06, 0.68),
) -> ProcessBatch:
    """Construct the exact 3-CV x 2-MV coupled multi-inner-loop counterexample batch."""
    base = prior.build(1, seed=9701, dims=(3, 2, 0, 0), family="standard_v2", quiet=True, permute_slots=False)
    P = base.P.clone()
    c = {k: v.clone() for k, v in base.c.items()}
    start = {k: v.clone() for k, v in base.start.items()}

    c["trk"] = torch.ones((1, 3), dtype=base.dtype)
    c["zon"] = torch.zeros((1, 3), dtype=base.dtype)
    c["dvr"] = torch.zeros((1, 3), dtype=base.dtype)
    c["prc"] = torch.ones((1, 3), dtype=base.dtype)
    c["rowm"] = torch.ones((1, 3), dtype=base.dtype)
    c["mvm"] = torch.ones((1, 2), dtype=base.dtype)
    c["integ"] = torch.zeros((1, 3), dtype=base.dtype)
    c["nlag"] = torch.zeros((1, 3), dtype=base.dtype)
    c["aa"] = torch.zeros((1, 2), dtype=base.dtype)
    c["nw"] = torch.zeros((1, 3), dtype=base.dtype)
    c["od_s"] = torch.zeros((1, 3), dtype=base.dtype)
    c["slew"] = torch.full((1, 2), 0.15, dtype=base.dtype)
    c["dt"] = torch.full((1,), 5.0, dtype=base.dtype)

    # Channel 0 primary pairing -> CV 2; Channel 1 primary pairing -> CV 1
    c["link"] = torch.zeros((1, 3, 2), dtype=base.dtype)
    c["link"][0, 2, 0] = 1.0
    c["link"][0, 1, 1] = 1.0
    c["psign"] = torch.tensor(
        [
            [
                1.0 if k_prim[0] > 0 else (-1.0 if k_prim[0] < 0 else 0.0),
                1.0 if k_inner[1][1] > 0 else (-1.0 if k_inner[1][1] < 0 else 0.0),
            ]
        ],
        dtype=base.dtype,
    )
    if "curve_kind" in c:
        c["curve_kind"].zero_()

    # Write exact K, fast first-order lag tau = 2 ticks, zero deadtime, zero RHP
    K_mat = torch.zeros((1, 3, 2), dtype=base.dtype)
    K_mat[0, 0, 0] = float(k_inner[0][0])
    K_mat[0, 0, 1] = float(k_inner[0][1])
    K_mat[0, 1, 0] = float(k_inner[1][0])
    K_mat[0, 1, 1] = float(k_inner[1][1])
    K_mat[0, 2, 0] = float(k_prim[0])
    K_mat[0, 2, 1] = float(k_prim[1])

    a_k, b_k, _ = base.lay["K"]
    for s_i in range(base.nseg):
        P[:, s_i, a_k:b_k] = K_mat.flatten(1)
        for zf in ("dead", "fs", "fd", "wa", "p1i", "p2i", "c0i", "c1i", "c1r"):
            a_f, b_f, _ = base.lay[zf]
            P[:, s_i, a_f:b_f] = 0.0
        a_c0, b_c0, _ = base.lay["c0r"]
        P[:, s_i, a_c0:b_c0] = 1.0
        a_p1, b_p1, _ = base.lay["p1r"]
        P[:, s_i, a_p1:b_p1] = -0.5  # fast first-order lag tau = 2 ticks
        a_g, b_g, _ = base.lay["gam"]
        P[:, s_i, a_g:b_g] = 1.0

    # Set exact steady-state equilibrium at u = 0.50 -> v = 0.50
    un0 = torch.full((1, 2), 0.50, dtype=base.dtype)
    start["u"] = un0.clone()
    start["un"] = un0.clone()
    from hflash.core.linear_kernel import valve_flow

    ue0 = valve_flow(un0, torch.ones((1, 2), dtype=base.dtype), c["mvm"])
    start["ue"] = ue0.clone()
    start["v"] = torch.full((1, 3), 0.50, dtype=base.dtype)
    bias0 = 0.50 - (K_mat * ue0[:, None, :]).sum(dim=-1)
    c["bias"] = bias0
    if "bias" in base.lay:
        a_b, b_b, _ = base.lay["bias"]
        for s_i in range(base.nseg):
            P[:, s_i, a_b:b_b] = bias0

    return ProcessBatch(
        n=1,
        dims=(3, 2, 0, 0),
        P=P,
        T=base.T.clone(),
        lay=base.lay,
        tlay=base.tlay,
        s0=base.s0,
        dmax=base.dmax,
        blind=base.blind,
        row_names=("PV_in0", "PV_in1", "CV_prim"),
        mv_names=("MV0", "MV1"),
        c=c,
        seg_k=base.seg_k.clone(),
        kinds=base.kinds.clone(),
        ramp=base.ramp.clone(),
        hold_k=base.hold_k.clone(),
        k_first=base.k_first.clone(),
        settled_k=base.settled_k.clone(),
        tgt_ramp=base.tgt_ramp.clone(),
        start=start,
        seed=base.seed,
        meta=dict(base.meta),
    )


def test_coupled_multi_inner_loop_sign_reversal_singular_matrix_and_psign_zero_guards() -> None:
    # A. Exact coupled 3-CV x 2-MV counterexample:
    #    K_inner = [[0.85, 0.18], [0.18, 0.85]], K_prim = [0.06, 0.68], both PIs kp=0.35, ti=25.
    #    Single-loop product falsely predicts +1, while true closed-loop steady-state slope is -0.10346 -> -1!
    b_cpl = _make_coupled_3cv_2mv_batch()
    ch0 = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="cpl:mv0",
        write_tag="cpl.mv0.sp",
        role="outer_pi_sp",
        inner_pv_idx=0,
        kp=0.35,
        ti=25.0,
        readback_source="sp_readback",
    )
    ch1 = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="cpl:mv1",
        write_tag="cpl.mv1.sp",
        role="outer_pi_sp",
        inner_pv_idx=1,
        kp=0.35,
        ti=25.0,
        readback_source="sp_readback",
    )

    # Default check_mimo_closed_loop=True with unit_channels MUST certify -1.0 (NOT +1.0!)
    ch0_cert, pr0 = certify_channel_write_point_prior(b_cpl, 0, 0, ch0, unit_channels=(ch0, ch1))
    assert pr0.bare_actuator_sign == 1.0
    assert pr0.inner_pid_action_sign == 1.0
    assert pr0.write_point_sign == -1.0
    assert pr0.certified is True
    assert ch0_cert.prior_direction_certified is True
    assert ch0_cert.certified_gain_sign == -1.0

    # Canonical single-authority batch certification `certify_write_point_prior` matches identically
    b_raw_w = compile_wiring_recipe(b_cpl, [[ch0, ch1]])
    assert b_raw_w.wiring_spec is not None
    w_cert, priors_b = certify_write_point_prior(b_cpl, b_raw_w.wiring_spec, disclose_mask=True)
    assert priors_b[0][0].write_point_sign == -1.0
    assert float(w_cert.certified_gain_sign[0, 0].item()) == -1.0
    assert bool(w_cert.write_point_prior_known[0, 0].item()) is True

    # Verify via live 160-tick closed-loop step_wired simulation that raising SP0 drives CV2 NEGATIVE (~ -0.103)!
    b_live = b_cpl.with_wiring(w_cert)
    st_lo = reset(b_live, calm=True, cold_start_prev_u="current")
    st_hi = reset(b_live, calm=True, cold_start_prev_u="current")
    for k in range(160):
        a0 = torch.zeros((1, 2), dtype=b_live.dtype)
        a_step = torch.zeros((1, 2), dtype=b_live.dtype)
        if k == 0:
            a_step[0, 0] = 0.5  # +0.5 * slew = +0.075 step on SP0
        st_lo, _ = step(b_live, st_lo, a0, k, calm=True)
        st_hi, _ = step(b_live, st_hi, a_step, k, calm=True)
    emp_slope = float((st_hi.y[0, 2] - st_lo.y[0, 2]).item()) / 0.075
    assert emp_slope == pytest.approx(-0.10346, abs=0.015), f"Unexpected empirical slope {emp_slope}"
    assert np.sign(emp_slope) == pr0.write_point_sign == -1.0

    # B. Incomplete evidence (omitting unit_channels on a coupled plant) MUST stay unknown (0.0), NEVER guess +1!
    ch0_inc, pr0_inc = certify_channel_write_point_prior(b_cpl, 0, 0, ch0)
    assert pr0_inc.write_point_sign == 0.0
    assert pr0_inc.certified is False
    assert ch0_inc.prior_direction_certified is False
    assert ch0_inc.certified_gain_sign is None

    # C. Singular coupled inner matrix (identical inner rows!) MUST stay unknown (0.0), NEVER fall back to +1!
    b_sing = _make_coupled_3cv_2mv_batch(k_inner=((0.85, 0.18), (0.85, 0.18)), k_prim=(0.06, 0.68))
    ch0_s, pr0_s = certify_channel_write_point_prior(b_sing, 0, 0, ch0, unit_channels=(ch0, ch1))
    assert pr0_s.write_point_sign == 0.0
    assert pr0_s.certified is False
    assert ch0_s.prior_direction_certified is False
    assert ch0_s.certified_gain_sign is None

    # Duplicate inner_pv_idx (both PIs fighting over PV 0) MUST also stay unknown (0.0)!
    ch1_dup = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="cpl:mv1",
        write_tag="cpl.mv1.sp",
        role="outer_pi_sp",
        inner_pv_idx=0,
        kp=0.35,
        ti=25.0,
        readback_source="sp_readback",
    )
    ch0_d, pr0_d = certify_channel_write_point_prior(b_cpl, 0, 0, ch0, unit_channels=(ch0, ch1_dup))
    assert pr0_d.write_point_sign == 0.0
    assert pr0_d.certified is False
    assert ch0_d.prior_direction_certified is False

    # D. psign == 0.0 MUST NEVER certify as +1 (even on inner_pv == primary_cv with kp > 0, or direct_actuator!)
    b_zero_ps = _make_cascade_tank_batch()
    b_zero_ps.c["psign"][0, 0] = 0.0
    ch_self = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="zps:mv0",
        write_tag="zps.mv0.sp",
        role="outer_pi_sp",
        inner_pv_idx=0,  # self-wrapped inner_pv == primary_cv!
        kp=0.40,
        ti=10.0,
        readback_source="sp_readback",
    )
    ch_dir = ChannelWiringSpec(
        mv_idx=1,
        physical_device_id="zps:mv1",
        write_tag="zps.mv1.u",
        role="direct_actuator",
    )
    w_zps, pr_zps = certify_write_point_prior(b_zero_ps, [[ch_self, ch_dir]], disclose_mask=True)
    assert pr_zps[0][0].write_point_sign == 0.0
    assert pr_zps[0][0].certified is False
    assert w_zps[0][0].prior_direction_certified is False
    assert w_zps[0][0].certified_gain_sign is None
    b_zps_w = compile_wiring_recipe(b_zero_ps, w_zps)
    o_zps = observe(b_zps_w, reset(b_zps_w, calm=True), 0, include_wp_dir_prior=True)
    assert float(o_zps["mv_wp_dir_known"][0, 0].item()) == 0.0
    assert float(o_zps["gain_sign"][0, 0].item()) == 0.0

    # E. Real Hflash non-self cascade helper `build_non_self_cascade_wiring` produces BOTH +1 and -1 outer_pi_sp signs!
    b_tank = _make_cascade_tank_batch(k_level_feed=1.0, k_flow_feed=1.0, k_level_disch=-1.0, k_flow_disch=1.0)
    w_casc, pr_casc = build_non_self_cascade_wiring(b_tank, inner_pv_map={0: 2, 1: 3}, disclose_mask=True)
    assert pr_casc[0][0].write_point_sign == 1.0
    assert pr_casc[0][1].write_point_sign == -1.0
    assert pr_casc[0][0].inner_pid_action_sign == 1.0
    assert pr_casc[0][1].inner_pid_action_sign == 1.0
    assert float(w_casc.certified_gain_sign[0, 0].item()) == 1.0
    assert float(w_casc.certified_gain_sign[0, 1].item()) == -1.0
    b_casc = b_tank.with_wiring(w_casc)
    o_casc = observe(b_casc, reset(b_casc, calm=True), 0, include_wp_dir_prior=True)
    assert float(o_casc["gain_sign"][0, 0].item()) == 1.0
    assert float(o_casc["gain_sign"][0, 1].item()) == -1.0
    assert float(o_casc["mv_wp_dir_known"][0, 0].item()) == 1.0
    assert float(o_casc["mv_wp_dir_known"][0, 1].item()) == 1.0


def test_delegation_issuable_opportunity_coverage_periodic_window_counterexample() -> None:
    # Exact 6-tick periodic-window counterexample:
    #   1 direct write-point, period_ticks=3, delay_ticks=0 -> open on ticks 0 and 3 (2/6 issuable opportunities),
    #   mv_write_auth=True on all 6 ticks.
    #   Primary assigned ONLY on the 4 closed ticks (1, 2, 4, 5) and Hold on the 2 open ticks (0, 3):
    #     assigned_mv_coverage_pct == takeover_mv_coverage_pct == 4/6 (66.67%),
    #     issuable_opportunity_coverage_pct == 0/2 (0.0%), and whole_plant_cost == Hold bit-for-bit!
    raw1 = prior.build(1, seed=9801, dims=(2, 1, 0, 0), family="standard_v2", quiet=True, permute_slots=False)
    raw1.c["mvm"][0, 0] = 1.0
    raw1.c["psign"][0, 0] = 1.0
    ch = ChannelWiringSpec(
        mv_idx=0,
        physical_device_id="per3:mv0",
        write_tag="per3.mv0.u",
        role="direct_actuator",
        period_ticks=3,
        delay_ticks=0,
        in_flight_policy="ordered_pipelined",
        zero_delta_policy="no_send",
        readback_source="actuator_pos",
    )
    b_per = compile_wiring_recipe(raw1, [[ch]])
    primary = _ConstDeltaPublicController(0.40)

    # Case 1: Primary ONLY on closed ticks (0/2 issuable opportunities)
    res_closed, sum_closed = evaluate_with_delegation(
        b_per,
        primary,
        delegate_unknown_dir=False,
        takeover_mask_fn=lambda obs: obs["mv_write_window_open"] < 0.5,
        steps=6,
        calm=True,
    )
    res_hold = PublicRunner(calm=True).run(b_per, Hold(), steps=6)
    assert sum_closed["active_writable_mv_ticks"] == 6
    assert sum_closed["aio_controlled_mv_ticks"] == 4
    assert sum_closed["assigned_mv_coverage_pct"] == pytest.approx(100.0 * 4.0 / 6.0, abs=1e-6)
    assert sum_closed["takeover_mv_coverage_pct"] == pytest.approx(100.0 * 4.0 / 6.0, abs=1e-6)
    assert sum_closed["issuable_opportunity_ticks"] == 2
    assert sum_closed["aio_issuable_opportunity_ticks"] == 0
    assert sum_closed["issuable_opportunity_coverage_pct"] == pytest.approx(0.0, abs=1e-9)
    assert sum_closed["whole_plant_cost"] == pytest.approx(float(res_hold.unit_losses.mean().item()), abs=1e-12)
    assert torch.equal(res_closed.final_state.u, res_hold.final_state.u)

    # Case 2: Primary ONLY on open ticks (2/2 = 100% issuable opportunities, 2/6 = 33.33% assigned ticks)
    res_open, sum_open = evaluate_with_delegation(
        b_per,
        primary,
        delegate_unknown_dir=False,
        takeover_mask_fn=lambda obs: obs["mv_write_window_open"] > 0.5,
        steps=6,
        calm=True,
    )
    assert sum_open["assigned_mv_coverage_pct"] == pytest.approx(100.0 * 2.0 / 6.0, abs=1e-6)
    assert sum_open["issuable_opportunity_ticks"] == 2
    assert sum_open["aio_issuable_opportunity_ticks"] == 2
    assert sum_open["issuable_opportunity_coverage_pct"] == pytest.approx(100.0, abs=1e-9)
    assert not torch.equal(res_open.final_state.u, res_hold.final_state.u)
