"""Comprehensive P0 regression tests for Bugs H1, H2, and H3.

Covers:
  1. Bug H1 — `compute_public_write_auth_and_clip` & `AIOM6PublicController.act()`:
       - Exact 1.000x unattenuated execution of interior actions when `mv_slew < mv_slew_nom`
         (both unwired and wired write-point dicts), exact idempotence (`clip(clip(a)) == clip(a)`),
         and exact clipping to achievable box `[mv_lo - mv_pos, mv_hi - mv_pos]` and `±mv_slew` limits.
       - Zero train-vs-deploy mismatch (`final_u_diff == 0.0`, `final_y_diff == 0.0`) on BOTH unwired
         and wired narrow-box rollouts (including `FAULT_SLEW_DEGRADE` near rails) for both `box_v2`
         and `slew_v1` `AIOM6PublicController`.
       - Wired `box_v2` Probe A `slew_nom_5x` invariance (`rel_diff < 1e-4%`, `max_abs < 1e-5`) even
         when `5 * mv_write_point_slew_nom > W_wp` (including `constraint_conflict_cascade`,
         `multi_fault_stress`, and narrow-margin wired plants with prehistory).
       - Scale-invariant wired write-point deadband (`|eff_delta| <= 1e-6 * wp_span`) in
         `compute_public_write_auth_and_clip`: identical `no_send` trigger bit across `1x`, `5x`,
         `0.25x` `mv_write_point_slew_nom` and affine engineering-unit transforms, plus zero
         `packet_sent`/`no_send` flips across all 16 unmodified `dev-wired-normal-12x5` units.
  2. Bug H2 — `gauge_aug._align_k_slew` / `sim_action_to_gauge` / `gauge_action_to_sim`:
       - Exact `(B, M, K)` alignment on square `(B, 5, 5)` `12x5` `a_o_plan` (`mv0` gets `[0.8]*5`,
         NEVER transposed across horizon `K`).
       - Explicit `mv_axis` disambiguation for both `(B, M, K)` (`mv_axis=1`) and `(B, T, M)`
         (`mv_axis=-1` / `mv_axis=2`) when `T == M == 5`, plus round-trip parity and invalid-axis guards.
  3. Bug H3 — `_M6ControlV1Bridge._step_tick` & `AIOM6ControlV1Session`:
       - Exact `max_step` invariance (`1x` vs `5x` `max_step`) for `clean_v2 + box_v2` even when
         external `applied` jumps exceed `1x max_step`, proving `du_next` is preserved and NOT
         overwritten by `max_step`-clamped `(mv_req * mv_slew_nom) / W_mv`.
       - Bit-exact bulk-backfill vs stepwise `suggest()` parity across dynamic `{mid}.limit_low`/
         `{mid}.limit_high`, `{cid}.limit_low`/`{cid}.limit_high`, `write_allowed=False`,
         `mode="manual"`, `write_window_open=False`, `single_in_flight` busy, and missing CV PV,
         for both `box_v2` and `slew_v1`.
       - Exact edge-prior preservation of unsigned `connected=True, direction="unknown"` links
         (`pair_prior = [0.0, 0.0, 1.0]`), signed links (`[±1.0, 1.0, 1.0]`), explicit
         `connected=False` (`[0.0, 0.0, 0.0]`), and causal `known_at` gating (both `clean_v2` and
         `m2_legacy`).
       - Unattenuated narrow-box `slew_v1` (`use_nominal_slew=True`) move scaling in
         `_M6ControlV1Bridge.__call__`.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import torch

from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from aio.m6 import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    M6Config,
    M6Policy,
    extract_m6_step_features,
)
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    _align_k_slew,
    apply_affine_unit_transform,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    make_constant_gauge,
    sim_action_to_gauge,
)
from aio.m6.model import BOX_V2_MAX_DELTA, box_v2_to_slew_action, clip_delta_box_to_bounds
from hflash.core.step import observe, reset, step
from hflash.core.types import FAULT_SLEW_DEGRADE, FaultSpec
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order


def _make_m6_policy(
    *,
    seed: int = 6201,
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    readout_gain: float = 15.0,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        temp_window=16,
        selective_graph=(obs_version == "clean_v2"),
        obs_version=obs_version,
        action_space=action_space,
        edge_gate_mode=("softmax_sink" if obs_version == "clean_v2" else "sigmoid_sq"),
    )
    pol = M6Policy(cfg).eval()
    with torch.no_grad():
        pol.mu_head[3].weight.mul_(readout_gain)
    return pol


# ==============================================================================
# 1. Bug H1 — `compute_public_write_auth_and_clip` & `AIOM6PublicController`
# ==============================================================================
@pytest.mark.parametrize("use_wp", [False, True])
@pytest.mark.parametrize("use_fp64", [True, False])
def test_h1_narrow_box_zero_shrinkage_exact_clip_and_idempotence(use_wp: bool, use_fp64: bool) -> None:
    """Interior actions execute at exact 1.000x magnitude when `mv_slew < mv_slew_nom`; over-rail/slew clips cleanly."""
    # Narrow box: width = 0.10, mv_slew = 0.10 < mv_slew_nom = 0.30 (ratio 1/3).
    # Col 0: pos=0.50 (interior headroom ±0.05), a=+0.10 -> raw_delta=+0.03 -> exact +0.10 (NOT 0.0333!)
    # Col 1: pos=0.50 (interior headroom ±0.05), a=-0.15 -> raw_delta=-0.045 -> exact -0.15
    # Col 2: pos=0.50 (headroom +0.05), a=+0.80 -> raw_delta=+0.24 -> clipped to +0.05 -> +0.05/0.30 = +1/6
    # Col 3: wide box [0.0, 1.0] but rate-limited mv_slew=0.06 < mv_slew_nom=0.30:
    #        a=+0.10 -> raw_delta=+0.03 <= 0.06 -> exact +0.10
    # Col 4: wide box [0.0, 1.0] rate-limited mv_slew=0.06 < mv_slew_nom=0.30:
    #        a=-0.80 -> raw_delta=-0.24 -> clipped to -0.06 -> -0.06/0.30 = -0.20
    mv_pos = torch.tensor([[0.50, 0.50, 0.50, 0.50, 0.50]], dtype=torch.float32)
    mv_lo = torch.tensor([[0.45, 0.45, 0.45, 0.00, 0.00]], dtype=torch.float32)
    mv_hi = torch.tensor([[0.55, 0.55, 0.55, 1.00, 1.00]], dtype=torch.float32)
    mv_slew = torch.tensor([[0.10, 0.10, 0.10, 0.06, 0.06]], dtype=torch.float32)
    mv_slew_nom = torch.tensor([[0.30, 0.30, 0.30, 0.30, 0.30]], dtype=torch.float32)
    mv_mask = torch.ones((1, 5), dtype=torch.float32)

    if use_wp:
        obs: dict[str, Any] = {
            "mv_write_point_pos": mv_pos,
            "mv_write_point_lo": mv_lo,
            "mv_write_point_hi": mv_hi,
            "mv_write_point_slew": mv_slew,
            "mv_write_point_slew_nom": mv_slew_nom,
            "mv_write_auth": torch.ones((1, 5), dtype=torch.float32),
            "mv_mask": mv_mask,
        }
    else:
        obs = {
            "mv_pos": mv_pos,
            "mv_lo": mv_lo,
            "mv_hi": mv_hi,
            "mv_slew": mv_slew,
            "mv_slew_nom": mv_slew_nom,
            "mv_mask": mv_mask,
        }

    a_in = torch.tensor([[0.10, -0.15, 0.80, 0.10, -0.80]], dtype=torch.float32)
    expected = torch.tensor([[0.10, -0.15, 0.05 / 0.30, 0.10, -0.20]], dtype=torch.float32)

    auth1, clip1 = compute_public_write_auth_and_clip(
        obs, a_in, device=torch.device("cpu"), unbatched=False, use_fp64=use_fp64
    )
    assert bool(auth1.all().item())
    assert torch.allclose(clip1, expected, atol=1e-6), f"use_wp={use_wp}: got {clip1}, expected {expected}"

    # Strict idempotence: calling clip twice MUST NOT doubly shrink by (mv_slew / mv_slew_nom)^2!
    auth2, clip2 = compute_public_write_auth_and_clip(
        obs, clip1, device=torch.device("cpu"), unbatched=False, use_fp64=use_fp64
    )
    assert torch.equal(auth1, auth2)
    assert torch.allclose(clip2, clip1, atol=1e-6), f"Double-call shrinkage detected: {clip2} vs {clip1}"


@pytest.mark.parametrize("compact_ms", [False, True])
@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
def test_h1_train_vs_deploy_narrow_box_exact_zero_diff(
    compact_ms: bool, wired: bool, obs_version: str, action_space: str
) -> None:
    """`M6Trainer`-path clipping and `AIOM6PublicController.act()` must match with exact 0.0 `u`/`y` diff."""
    pol = _make_m6_policy(seed=7001, obs_version=obs_version, action_space=action_space, readout_gain=12.0)
    raw = PR.build(2, seed=8801, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", faults=0.0)
    # Force narrow-box regime (`mv_slew < mv_slew_nom`) PLUS hidden slew-degrade fault to expose any unclipped mismatch!
    raw.c["slew"][:] = 1.5
    raw.faults = FaultSpec(
        active=torch.tensor([[True], [False]], dtype=torch.bool),
        kind=torch.tensor([[FAULT_SLEW_DEGRADE], [0]], dtype=torch.long),
        row_mask=torch.zeros((2, 1, 6), dtype=torch.bool),
        mv_mask=torch.ones((2, 1, 3), dtype=torch.bool),
        k0=torch.zeros((2, 1), dtype=torch.long),
        dur=torch.full((2, 1), 20, dtype=torch.long),
        param=torch.tensor([[0.35], [1.0]], dtype=torch.float32),
        flagged=torch.zeros((2, 1), dtype=torch.bool),
    )
    if wired:
        wo = compile_work_order(
            raw,
            WorkOrderRecipe(
                wiring_modes=("all_direct",),
                period_ticks_choices=(1,),
                delay_ticks_choices=(0,),
                auth_event_prob=0.25,
                plan_steps=16,
            ),
            seed=8802,
            calm_reset=True,
        )
        batch = wo.batch
        st_tr = wo.initial_state.clone()
    else:
        batch = raw
        st_tr = reset(batch, calm=True)
    st_dp = st_tr.clone()

    # Confirm narrow-box regime is actually exercised (`mv_slew < mv_slew_nom`).
    o_chk = observe(batch, st_tr, 0, units="normalized")
    sl_k = "mv_write_point_slew" if wired else "mv_slew"
    nom_k = "mv_write_point_slew_nom" if wired else "mv_slew_nom"
    assert bool((o_chk[sl_k] < o_chk[nom_k] - 1e-4).any().item()), "Expected narrow-box mv_slew < mv_slew_nom"

    ctl = AIOM6PublicController(pol, device="cpu", units="normalized", compact_ms=compact_ms)
    ctl.reset(batch.public_spec(units="normalized", unpaired=False))
    obs_tr = None
    pol_st = None
    max_act_diff = 0.0
    for k in range(10):
        o_tr = observe(batch, st_tr, k, units="normalized")
        o_dp = observe(batch, st_dp, k, units="normalized")
        feats = extract_m6_step_features(
            o_tr,
            obs_tr,
            units="normalized",
            use_nominal_slew=True,
            obs_version=obs_version,
            action_space=action_space,
            device="cpu",
        )
        with torch.no_grad():
            out_t = pol.step(*feats[:7], pol_st, inplace_state=True, compact_ms=compact_ms)
        pol_st = out_t["state"]
        if action_space == "box_v2":
            db_t = out_t["delta_box_pub"].clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            a_raw_t = box_v2_to_slew_action(db_t, o_tr, use_nominal_slew=True, device="cpu")
            auth_t, clip_t = compute_public_write_auth_and_clip(
                o_tr, a_raw_t, device=torch.device("cpu"), unbatched=False, use_fp64=True
            )
            du_t = clip_delta_box_to_bounds(db_t, o_tr, auth_t, device="cpu", dtype=feats[7].prev_u.dtype)
            obs_tr = feats[7].with_prev_act(clip_t, prev_du_req_box=du_t)
        else:
            a_raw_t = out_t["a_pub"].clamp(-1.0, 1.0)
            _, clip_t = compute_public_write_auth_and_clip(
                o_tr, a_raw_t, device=torch.device("cpu"), unbatched=False, use_fp64=True
            )
            obs_tr = feats[7].with_prev_act(clip_t)

        a_dp = ctl.act(o_dp)
        assert ctl._episode_compact_ms is compact_ms
        max_act_diff = max(max_act_diff, float((clip_t - a_dp).abs().max().item()))
        st_tr, _ = step(batch, st_tr, clip_t, k, calm=True, unpermute=True)
        st_dp, _ = step(batch, st_dp, a_dp, k, calm=True, unpermute=True)

    final_u_diff = float((st_tr.u - st_dp.u).abs().max().item())
    final_y_diff = float((st_tr.y - st_dp.y).abs().max().item())
    assert max_act_diff == 0.0, f"compact_ms={compact_ms} wired={wired} {action_space}: action diff={max_act_diff:.3e}"
    assert final_u_diff == 0.0, f"compact_ms={compact_ms} wired={wired} {action_space}: final_u_diff={final_u_diff:.3e}"
    assert final_y_diff == 0.0, f"compact_ms={compact_ms} wired={wired} {action_space}: final_y_diff={final_y_diff:.3e}"


@pytest.mark.parametrize("family", ["standard_v2", "constraint_conflict_cascade", "multi_fault_stress"])
def test_h1_wired_box_v2_probe_a_slew_nom_5x_invariance(family: str) -> None:
    """Wired `box_v2` Probe A `slew_nom_5x` drift must stay `< 1e-5` even when `5 * wp_slew_nom > W_wp`."""
    pol = _make_m6_policy(seed=6201, obs_version="clean_v2", action_space="box_v2", readout_gain=25.0)
    raw = PR.build(4, seed=7101, dims=(12, 5, 2, 2), family=family, device="cpu", faults=0.0, permute_slots=True)
    # Guarantee `5 * mv_write_point_slew_nom > W_wp` on active MVs (previously ~37% drift!)
    t0 = raw.task(torch.zeros(4, dtype=torch.long))
    raw.c["slew"] = torch.maximum(raw.c["slew"], 0.30 * (t0["uhi"] - t0["ulo"]).clamp_min(0.1))
    wo = compile_work_order(
        raw,
        WorkOrderRecipe(
            wiring_modes=("all_direct",),
            period_ticks_choices=(1,),
            delay_ticks_choices=(0,),
            auth_event_prob=0.0,
            plan_steps=32,
        ),
        seed=7102,
        calm_reset=True,
    )
    bw = wo.batch
    st_b = wo.initial_state.clone()
    st_5 = st_b.clone()
    o0 = observe(bw, st_b, 0, units="physical")
    g5 = make_constant_gauge(bw.n, bw.ncv, bw.nmv, k_band=1.0, k_slew=5.0, device="cpu")
    o0_5 = apply_gauge_to_obs(o0, g5)
    am = o0["mv_mask"] > 0.5
    assert bool((o0_5["mv_write_point_slew"][am] < o0_5["mv_write_point_slew_nom"][am] * 0.8).any().item())

    ctl_b = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_5 = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_b.reset(bw.public_spec(units="physical", unpaired=False))
    ctl_5.reset(bw.public_spec(units="physical", unpaired=False))

    # Exercise observe_external_step prehistory under 5x gauge before closed-loop handover!
    pre_a = torch.full((bw.n, bw.nmv), 0.12, dtype=bw.dtype)
    for k in range(4):
        ob = observe(bw, st_b, k, units="physical")
        o5k = apply_gauge_to_obs(observe(bw, st_5, k, units="physical"), g5)
        a_pre = pre_a if (k % 2 == 0) else -pre_a
        ctl_b.observe_external_step(ob, a_pre)
        ctl_5.observe_external_step(o5k, sim_action_to_gauge(a_pre, g5))
        st_b, _ = step(bw, st_b, a_pre, k, calm=True, unpermute=True)
        st_5, _ = step(bw, st_5, a_pre, k, calm=True, unpermute=True)

    s_true = o0["mv_write_point_slew_nom"].to(torch.float64)
    du_b_l, du_5_l = [], []
    for ti in range(12):
        k = 4 + ti
        ob = observe(bw, st_b, k, units="physical")
        o5k = apply_gauge_to_obs(observe(bw, st_5, k, units="physical"), g5)
        ab = ctl_b.act(ob)
        a5 = ctl_5.act(o5k)
        a5_sim = gauge_action_to_sim(a5, g5)
        du_b_l.append(ab.to(torch.float64) * s_true)
        du_5_l.append(a5_sim.to(torch.float64) * s_true)
        st_b, _ = step(bw, st_b, ab.to(bw.dtype), k, calm=True, unpermute=True)
        st_5, _ = step(bw, st_5, a5_sim.to(bw.dtype), k, calm=True, unpermute=True)

    du_b_all = torch.stack(du_b_l)
    du_5_all = torch.stack(du_5_l)
    assert float(du_b_all.abs().max().item()) > 1e-4, "Policy produced trivially zero moves"
    max_abs = float((du_5_all - du_b_all).abs().max().item())
    rel_diff = float((du_5_all - du_b_all).abs().mean().item()) / max(float(du_b_all.abs().mean().item()), 1e-12)
    assert max_abs < 1e-5, f"{family}: wired Probe A slew_nom_5x max_abs={max_abs:.3e} >= 1e-5"
    assert rel_diff < 1e-5, f"{family}: wired Probe A slew_nom_5x rel_diff={rel_diff:.3e} >= 1e-5"


@pytest.mark.parametrize("use_fp64", [True, False])
def test_m5_wired_deadband_slew_nom_and_affine_scale_invariance(use_fp64: bool) -> None:
    """Wired write-point deadband (`|eff_delta| <= 1e-6 * wp_span`) is 100% invariant to `k_slew` and affine units."""
    # 5 channels spanning inside/outside deadband and rail chatter:
    #   Col 0: W=10.0, nom_1x=0.50, delta_phys=+0.6e-6*W (+6.0e-6 -> a_1x=1.2e-5) -> INSIDE deadband -> 0.0
    #   Col 1: W=1.0,  nom_1x=0.50, delta_phys=+1.5e-6*W (+1.5e-6 -> a_1x=3.0e-6, a_5x=6.0e-7) -> OUTSIDE -> non-zero!
    #          (Previously flipped `no_send`: a_1x=3.0e-6 > 1e-6 sent while a_5x=6.0e-7 <= 1e-6 snapped to 0.0!)
    #   Col 2: W=1.0,  nom_1x=0.50, delta_phys=-2.0e-6*W (-2.0e-6 -> a_1x=-4.0e-6, a_5x=-8.0e-7) -> OUTSIDE -> non-zero!
    #   Col 3: W=2.0,  nom_1x=0.20, pos=hi-4e-7*W (FP32 rail chatter), push +0.05 -> eff_delta=4e-7*W -> INSIDE -> 0.0
    #   Col 4: W=4.0,  nom_1x=0.25, delta_phys=+0.01*W (+0.04 -> a_1x=0.16, a_0.25x=0.64, a_5x=0.032) -> normal interior move
    wp_lo = torch.tensor([[0.0, 0.0, 0.0, 0.0, -2.0]], dtype=torch.float64)
    wp_hi = torch.tensor([[10.0, 1.0, 1.0, 2.0, 2.0]], dtype=torch.float64)
    wp_span = wp_hi - wp_lo
    wp_pos = torch.tensor([[5.0, 0.5, 0.5, 2.0 - 4e-7 * 2.0, 0.0]], dtype=torch.float64)
    wp_nom_1x = torch.tensor([[0.50, 0.50, 0.50, 0.20, 0.25]], dtype=torch.float64)
    delta_phys_req = torch.tensor(
        [[0.6e-6 * 10.0, 1.5e-6 * 1.0, -2.0e-6 * 1.0, 0.05 * 0.20, 0.01 * 4.0]],
        dtype=torch.float64,
    )
    expected_nonzero = torch.tensor([[False, True, True, False, True]], dtype=torch.bool)
    expected_phys = torch.tensor([[0.0, 1.5e-6, -2.0e-6, 0.0, 0.04]], dtype=torch.float64)

    def _make_wp_obs(k_slew: float, scale: float = 1.0, offset: float = 0.0) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
        lo_t = wp_lo * scale + offset
        hi_t = wp_hi * scale + offset
        pos_t = wp_pos * scale + offset
        nom_t = wp_nom_1x * (k_slew * scale)
        slew_t = torch.minimum(nom_t, hi_t - lo_t)
        a_t = ((delta_phys_req * scale) / nom_t).to(torch.float32)
        dt_obs = torch.float64 if (use_fp64 and offset != 0.0) else torch.float32
        obs_d: dict[str, Any] = {
            "cv_mask": torch.ones((1, 2), dtype=torch.float32),
            "cv_known": torch.ones((1, 2), dtype=torch.float32),
            "mv_pos": pos_t.to(dt_obs),
            "mv_lo": lo_t.to(dt_obs),
            "mv_hi": hi_t.to(dt_obs),
            "mv_slew": slew_t.to(dt_obs),
            "mv_slew_nom": nom_t.to(dt_obs),
            "mv_write_point_pos": pos_t.to(dt_obs),
            "mv_write_point_lo": lo_t.to(dt_obs),
            "mv_write_point_hi": hi_t.to(dt_obs),
            "mv_write_point_slew": slew_t.to(dt_obs),
            "mv_write_point_slew_nom": nom_t.to(dt_obs),
            "mv_write_auth": torch.ones((1, 5), dtype=torch.float32),
            "mv_issue_eligible": torch.ones((1, 5), dtype=torch.float32),
            "mv_mask": torch.ones((1, 5), dtype=torch.float32),
        }
        return obs_d, a_t, nom_t

    obs_1x, a_1x, nom_1x = _make_wp_obs(1.0)
    auth_1x, clip_1x = compute_public_write_auth_and_clip(
        obs_1x, a_1x, device=torch.device("cpu"), unbatched=False, use_fp64=use_fp64
    )
    assert bool(auth_1x.all().item())
    nz_1x = clip_1x != 0.0
    assert torch.equal(nz_1x, expected_nonzero), f"1x no_send mask mismatch: {nz_1x} vs {expected_nonzero}"
    phys_1x = clip_1x.to(torch.float64) * nom_1x
    assert torch.allclose(phys_1x, expected_phys, rtol=1e-5, atol=1e-12)

    # Identical `no_send` bit AND physical delta across k_slew in {0.25, 5.0, 20.0} and affine units!
    for k_slew, sc, off in ((5.0, 1.0, 0.0), (0.25, 1.0, 0.0), (20.0, 1.0, 0.0), (5.0, 12.5, 273.15)):
        obs_k, a_k, nom_k = _make_wp_obs(k_slew)
        if sc != 1.0 or off != 0.0:
            obs_k = apply_affine_unit_transform(
                obs_k, cv_scale=1.0, cv_offset=0.0, mv_scale=sc, mv_offset=off
            )
            nom_k = nom_k * sc
        auth_k, clip_k = compute_public_write_auth_and_clip(
            obs_k, a_k, device=torch.device("cpu"), unbatched=False, use_fp64=use_fp64
        )
        assert torch.equal(auth_k, auth_1x)
        nz_k = clip_k != 0.0
        assert torch.equal(nz_k, expected_nonzero), (
            f"k_slew={k_slew}, sc={sc}, off={off}: no_send bit flipped! got {nz_k}, clip={clip_k}"
        )
        phys_k = (clip_k.to(torch.float64) * nom_k) / sc
        assert torch.allclose(phys_k, expected_phys, rtol=1e-5, atol=1e-12), (
            f"k_slew={k_slew}, sc={sc}, off={off}: phys_k={phys_k} vs expected={expected_phys}"
        )
        assert torch.allclose(phys_k, phys_1x, rtol=1e-5, atol=1e-12)
        assert (wp_span > 0.0).all()


@pytest.mark.parametrize("readout_gain", [0.1, 1.0])
def test_m5_wired_deadband_dev_wired_normal_12x5_all16_slew_nom_5x_invariance(readout_gain: float) -> None:
    """All 16 unmodified `dev-wired-normal-12x5` units stay `slew_nom_5x`-invariant with zero `no_send` flips."""
    pol = _make_m6_policy(seed=6201, obs_version="clean_v2", action_space="box_v2", readout_gain=readout_gain)
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    assert bw.n == 16
    st_b = reset(bw, calm=True)
    st_5 = st_b.clone()
    o0 = observe(bw, st_b, 0, units="physical")
    g5 = make_constant_gauge(bw.n, bw.ncv, bw.nmv, k_band=1.0, k_slew=5.0, device="cpu")

    ctl_b = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_5 = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_b.reset(bw.public_spec(units="physical", unpaired=False))
    ctl_5.reset(bw.public_spec(units="physical", unpaired=False))

    s_true = o0["mv_write_point_slew_nom"].to(torch.float64)
    du_b_l: list[torch.Tensor] = []
    du_5_l: list[torch.Tensor] = []
    deadband_hits = 0

    for k in range(64):
        ob = observe(bw, st_b, k, units="physical")
        o5 = apply_gauge_to_obs(observe(bw, st_5, k, units="physical"), g5)
        ab = ctl_b.act(ob)
        a5 = ctl_5.act(o5)
        a5_sim = gauge_action_to_sim(a5, g5)

        zb = ab == 0.0
        z5 = a5 == 0.0
        assert torch.equal(zb, z5), (
            f"gain={readout_gain} tick={k}: wired deadband flipped no_send between 1x and 5x! "
            f"ab={ab[zb ^ z5].tolist()}, a5={a5[zb ^ z5].tolist()}"
        )
        assert ctl_b.last_raw_action is not None
        raw_nz = (ctl_b.last_raw_action.abs() > 0.0) & (ob["mv_issue_eligible"] > 0.5)
        deadband_hits += int((raw_nz & zb & z5).sum().item())

        du_b_l.append(ab.to(torch.float64) * s_true)
        du_5_l.append(a5_sim.to(torch.float64) * s_true)
        st_b, _ = step(bw, st_b, ab.to(bw.dtype), k, calm=True, unpermute=True)
        st_5, _ = step(bw, st_5, a5_sim.to(bw.dtype), k, calm=True, unpermute=True)

        assert st_b.wiring_state is not None and st_5.wiring_state is not None
        assert torch.equal(st_b.wiring_state.last_packet_sent, st_5.wiring_state.last_packet_sent), (
            f"gain={readout_gain} tick={k}: packet_sent diverged between 1x and 5x!"
        )

    assert deadband_hits > 0, f"gain={readout_gain}: expected non-zero deadband hits to exercise boundary"
    du_b_all = torch.stack(du_b_l)  # (T, 16, 5)
    du_5_all = torch.stack(du_5_l)
    for u in range(bw.n):
        max_abs_u = float((du_5_all[:, u] - du_b_all[:, u]).abs().max().item())
        rel_diff_u = float((du_5_all[:, u] - du_b_all[:, u]).abs().mean().item()) / max(
            float(du_b_all[:, u].abs().mean().item()), 1e-12
        )
        assert max_abs_u < 1e-6, f"gain={readout_gain} u{u}: max_abs={max_abs_u:.3e} >= 1e-6"
        assert rel_diff_u < 1e-4, f"gain={readout_gain} u{u}: rel_diff={rel_diff_u:.3e} >= 1e-4"


# ==============================================================================
# 2. Bug H2 — `gauge_aug._align_k_slew` Axis Alignment on `(B, 5, 5)`
# ==============================================================================
def test_h2_align_k_slew_square_5x5_plan_and_explicit_mv_axis() -> None:
    """`(B, M=5, K=5)` `a_o_plan` (every 12x5 plant!) MUST align `k_slew` along MV axis 1 (exact `[0.8]*5`)."""
    k_slew = torch.tensor(
        [
            [0.8, 1.5, 2.0, 3.0, 4.0],
            [1.2, 0.5, 2.5, 3.5, 0.9],
        ],
        dtype=torch.float32,
    )
    gauge = GaugeAugBatch(
        active_u=torch.tensor([True, True], dtype=torch.bool),
        k_band=torch.ones((2, 12), dtype=torch.float32),
        k_slew=k_slew,
    )

    # 1. Square (B=2, M=5, K=5) `a_o_plan`: default alignment MUST broadcast k_slew as (B, M, 1)!
    a_plan = torch.ones((2, 5, 5), dtype=torch.float32) * 0.4
    aligned = _align_k_slew(a_plan, k_slew)
    assert aligned.shape == (2, 5, 1), f"Expected (2, 5, 1), got {tuple(aligned.shape)}"
    scaled_ones = torch.ones((2, 5, 5), dtype=torch.float32) * aligned
    assert torch.allclose(scaled_ones[0, 0], torch.full((5,), 0.8), atol=1e-7), f"MV0 got {scaled_ones[0, 0].tolist()}"
    assert torch.allclose(scaled_ones[0, 3], torch.full((5,), 3.0), atol=1e-7)
    assert torch.allclose(scaled_ones[1, 1], torch.full((5,), 0.5), atol=1e-7)

    # Round-trip sim_action_to_gauge / gauge_action_to_sim on (B, 5, 5) `a_o_plan` (unclipped interior)
    a_plan_small = torch.tensor(
        [[[0.10, 0.12, 0.14, 0.16, 0.18]] * 5, [[-0.08, 0.06, -0.04, 0.02, 0.05]] * 5], dtype=torch.float32
    )
    a_plan_g = sim_action_to_gauge(a_plan_small, gauge)
    for m_i in range(5):
        assert torch.allclose(a_plan_g[0, m_i], a_plan_small[0, m_i] / k_slew[0, m_i], atol=1e-6)
    assert torch.allclose(gauge_action_to_sim(a_plan_g, gauge), a_plan_small, atol=1e-6)

    # 2. Explicit `mv_axis` disambiguates square (B, T=5, M=5) vs (B, M=5, K=5) with ZERO ambiguity!
    al_plan = _align_k_slew(a_plan, k_slew, mv_axis=1)
    al_seq = _align_k_slew(a_plan, k_slew, mv_axis=-1)
    al_seq2 = _align_k_slew(a_plan, k_slew, mv_axis=2)
    assert al_plan.shape == (2, 5, 1)
    assert al_seq.shape == (2, 1, 5)
    assert torch.equal(al_seq, al_seq2)
    a_seq_g = sim_action_to_gauge(a_plan_small, gauge, mv_axis=-1)
    for t_i in range(5):
        assert torch.allclose(a_seq_g[0, t_i], a_plan_small[0, t_i] / k_slew[0], atol=1e-6)
    assert torch.allclose(gauge_action_to_sim(a_seq_g, gauge, mv_axis=-1), a_plan_small, atol=1e-6)

    # 3. Non-square (B, M=3, K=5), (B, T=12, M=5), (B, T=6, M=5, K=5), and 1D/2D cases
    assert _align_k_slew(torch.zeros((2, 12, 5)), k_slew).shape == (2, 1, 5)
    assert _align_k_slew(torch.zeros((2, 6, 5, 5)), k_slew).shape == (2, 1, 5, 1)
    assert _align_k_slew(torch.zeros((2, 5)), k_slew).shape == (2, 5)
    assert _align_k_slew(torch.zeros((5,)), k_slew[:1]).shape == (5,)
    with pytest.raises(ValueError):
        _align_k_slew(torch.zeros((2, 7, 9)), k_slew)
    with pytest.raises(ValueError):
        _align_k_slew(torch.zeros((2, 12, 5)), k_slew, mv_axis=1)


# ==============================================================================
# 3. Bug H3 — `_M6ControlV1Bridge._step_tick` & `AIOM6ControlV1Session`
# ==============================================================================
def test_h3_control_v1_box_v2_max_step_invariance() -> None:
    """`AIOM6ControlV1Session` (`clean_v2 + box_v2`) must preserve `du_next` and stay 100% invariant to `max_step`."""
    pol = _make_m6_policy(seed=6301, obs_version="clean_v2", action_space="box_v2", readout_gain=20.0)
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    st0 = reset(bw, calm=True)
    obs0 = observe(bw, st0, 0, units="physical")
    pt_1x = build_v1_point_table_from_wiring("site_h3_ms", bw, obs0, episode=0, units="physical")
    pt_5x = copy.deepcopy(pt_1x)
    for mv_s in pt_5x["mv"].values():
        if isinstance(mv_s.get("max_step"), (int, float)):
            mv_s["max_step"] = float(mv_s["max_step"]) * 5.0
        elif isinstance(mv_s.get("max_step"), dict):
            mv_s["max_step"] = {k: float(v) * 5.0 for k, v in mv_s["max_step"].items()}

    sess_1x = AIOM6ControlV1Session(pt_1x, policy=pol, device="cpu", decision_mode="shadow")
    sess_5x = AIOM6ControlV1Session(pt_5x, policy=pol, device="cpu", decision_mode="shadow")

    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0["dt"][0].item())
    st = st0.clone()
    seen_nonzero_du = False
    for k in range(6):
        ok = observe(bw, st, k, units="physical")
        tk = t0 + timedelta(seconds=k * dt_s)
        evs = build_v1_events_from_wiring(bw, ok, st, episode=0, ts=tk, dt_s=dt_s)
        # On tick 1, inject a large applied jump (> 1x max_step, < 5x max_step) so rm[3] saturates at 1x!
        if k == 1:
            for ev in evs:
                if ev["signal"].endswith(".applied"):
                    mid = ev["signal"].split(".")[0]
                    ms_val = pt_1x["mv"][mid]["max_step"]
                    step_f = float(ms_val["up"]) if isinstance(ms_val, dict) else float(ms_val)
                    ev["value"] = float(ev["value"]) + 2.5 * step_f
        sess_1x.ingest(evs)
        sess_5x.ingest(evs)
        d1 = sess_1x.suggest(tk)
        d5 = sess_5x.suggest(tk)
        # Internal tracker `prev_du_req_box` (du_next) AND recurrent hidden state MUST match bit-for-bit!
        du1 = sess_1x._m6_bridge._obs_tracker.prev_du_req_box
        du5 = sess_5x._m6_bridge._obs_tracker.prev_du_req_box
        assert du1 is not None and du5 is not None
        if float(du1.abs().max().item()) > 1e-4:
            seen_nonzero_du = True
        assert torch.equal(du1, du5), f"Tick {k}: max_step broke box_v2 du_next invariance: max diff={(du1 - du5).abs().max().item():.3e}"
        assert torch.equal(sess_1x._m6_bridge._m6_state.gru_h, sess_5x._m6_bridge._m6_state.gru_h)
        # When requested delta fits within 1x max_step, emitted physical deltas match identically too!
        for mid in pt_1x["mv"]:
            m1, m5 = d1["moves"][mid], d5["moves"][mid]
            if m1["status"] == "suggest" and m5["status"] == "suggest":
                ms_val = pt_1x["mv"][mid]["max_step"]
                step1 = float(ms_val["up"]) if isinstance(ms_val, dict) else float(ms_val)
                if abs(float(m5["delta"])) < 0.99 * step1:
                    assert abs(float(m1["delta"]) - float(m5["delta"])) < 1e-8
        st, _ = step(bw, st, torch.zeros((bw.n, bw.nmv), dtype=bw.dtype), k, calm=True, unpermute=True)
    assert seen_nonzero_du, "Expected non-trivial policy box moves across ticks"


@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
def test_h3_control_v1_bulk_backfill_vs_stepwise_bit_exact_parity(obs_version: str, action_space: str) -> None:
    """Bulk-ingested backfill ticks (`live_mvs is None`) must match live stepwise ticks bit-for-bit."""
    pol = _make_m6_policy(seed=6302, obs_version=obs_version, action_space=action_space, readout_gain=20.0)
    bw = build_dev_diag_batch("dev-wired-normal-12x5")
    st0 = reset(bw, calm=True)
    obs0 = observe(bw, st0, 0, units="physical")
    pt = build_v1_point_table_from_wiring("site_h3_bf", bw, obs0, episode=0, units="physical")

    s_step = AIOM6ControlV1Session(pt, policy=pol, device="cpu", decision_mode="shadow")
    s_bulk = AIOM6ControlV1Session(pt, policy=pol, device="cpu", decision_mode="shadow")

    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0["dt"][0].item())
    mids = list(pt["mv"].keys())
    cids = list(pt["cv"].keys())
    mid0, mid1 = mids[0], mids[1]
    cid0 = cids[0]

    all_evs: list[dict[str, Any]] = []
    st = st0.clone()
    dec_step: dict[str, Any] = {}
    n_ticks = 6
    for k in range(n_ticks):
        ok = observe(bw, st, k, units="physical")
        tk = t0 + timedelta(seconds=k * dt_s)
        evs = build_v1_events_from_wiring(bw, ok, st, episode=0, ts=tk, dt_s=dt_s)
        if k == 1:
            # Dynamic MV limit tightening + revoked write_allowed on mid0, closed write_window on mid1
            evs = [
                e for e in evs
                if e["signal"] not in (
                    f"{mid0}.limit_low", f"{mid0}.limit_high", f"{mid0}.write_allowed", f"{mid1}.write_window_open"
                )
            ]
            base0 = float([e["value"] for e in evs if e["signal"] == f"{mid0}.applied"][0])
            evs.extend([
                {"signal": f"{mid0}.limit_low", "value": base0 - 0.4, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": f"{mid0}.limit_high", "value": base0 + 0.4, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": f"{mid0}.write_allowed", "value": False, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": f"{mid1}.write_window_open", "value": False, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            ])
        elif k == 2:
            # Dynamic CV limit shift + restore mid0/mid1 authority, plus bad CV PV test on k=3
            evs = [e for e in evs if e["signal"] not in (f"{cid0}.limit_low", f"{cid0}.limit_high")]
            pv0 = float([e["value"] for e in evs if e["signal"] == f"{cid0}.pv"][0])
            evs.extend([
                {"signal": f"{cid0}.limit_low", "value": pv0 - 15.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": f"{cid0}.limit_high", "value": pv0 + 15.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            ])
        elif k == 3:
            # Temporarily mark cid0 PV bad (triggers cv_invalid on all MVs on tick 3!)
            for e in evs:
                if e["signal"] == f"{cid0}.pv":
                    e["quality"] = "bad"
        all_evs.extend(evs)
        s_step.ingest(evs)
        dec_step = s_step.suggest(tk)
        st, _ = step(bw, st, torch.zeros((bw.n, bw.nmv), dtype=bw.dtype), k, calm=True, unpermute=True)

    t_last = t0 + timedelta(seconds=(n_ticks - 1) * dt_s)
    s_bulk.ingest(all_evs)
    dec_bulk = s_bulk.suggest(t_last)

    # Bit-exact parity across moves, recurrent state, and obs tracker!
    assert torch.equal(s_step._m6_bridge._m6_state.gru_h, s_bulk._m6_bridge._m6_state.gru_h)
    if action_space == "box_v2":
        assert torch.equal(
            s_step._m6_bridge._obs_tracker.prev_du_req_box,
            s_bulk._m6_bridge._obs_tracker.prev_du_req_box,
        )
    for mid in mids:
        assert dec_step["moves"][mid]["status"] == dec_bulk["moves"][mid]["status"]
        assert dec_step["moves"][mid]["delta"] == dec_bulk["moves"][mid]["delta"]
        assert dec_step["moves"][mid]["proposed"] == dec_bulk["moves"][mid]["proposed"]
        assert dec_step["moves"][mid]["move"] == dec_bulk["moves"][mid]["move"]


@pytest.mark.parametrize("obs_version,action_space", [("clean_v2", "box_v2"), ("m2_legacy", "slew_v1")])
def test_h3_control_v1_preserves_unsigned_connected_links_and_causality(obs_version: str, action_space: str) -> None:
    """`connected=True, direction='unknown'` links MUST set `has_prior=1.0` with `pair_clean=0, pair_known=0`."""
    pol = _make_m6_policy(seed=6303, obs_version=obs_version, action_space=action_space, readout_gain=10.0)
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10.0)

    pt = {
        "version": "aio.control/v1",
        "id": "unsigned_link_site",
        "revision": "1",
        "period_s": 10.0,
        "max_age_s": 30.0,
        "ttl_s": 10.0,
        "cv": {
            "cv0": {"range": [0.0, 100.0], "target": 50.0, "limits": {"low": 10.0, "high": 90.0}, "tolerance": 2.0},
            "cv1": {"range": [0.0, 100.0], "target": 50.0, "limits": {"low": 10.0, "high": 90.0}, "tolerance": 2.0},
        },
        "mv": {
            "mv0": {"kind": "direct", "range": [0.0, 100.0], "limits": {"low": 0.0, "high": 100.0}, "max_step": 5.0},
            "mv1": {"kind": "direct", "range": [0.0, 100.0], "limits": {"low": 0.0, "high": 100.0}, "max_step": 5.0},
        },
        "links": [
            {"from": "mv0", "to": "cv0", "connected": True, "direction": "unknown"},
            {"from": "mv1", "to": "cv0", "connected": True, "direction": "positive"},
            {"from": "mv0", "to": "cv1", "connected": False},
            {"from": "mv1", "to": "cv1", "connected": True, "direction": "unknown", "known_at": t1.isoformat()},
        ],
    }

    sess = AIOM6ControlV1Session(pt, policy=pol, device="cpu", decision_mode="shadow")
    priors_seen: list[torch.Tensor] = []
    orig_step = pol.step

    def _capture(*args: Any, **kwargs: Any) -> dict[str, Any]:
        priors_seen.append(args[2].detach().clone())
        return orig_step(*args, **kwargs)

    pol.step = _capture  # type: ignore[method-assign]
    try:
        for tk in (t0, t1):
            sess.ingest([
                {"signal": "cv0.pv", "value": 52.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": "cv1.pv", "value": 48.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": "mv0.applied", "value": 50.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
                {"signal": "mv1.applied", "value": 50.0, "sampled_at": tk.isoformat(), "available_at": tk.isoformat(), "quality": "good"},
            ])
            sess.suggest(tk)
    finally:
        pol.step = orig_step  # type: ignore[method-assign]

    assert len(priors_seen) == 2
    p0, p1 = priors_seen[0][0], priors_seen[1][0]  # (C=2, M=2, 3): [pair_clean, pair_known, has_prior]
    # (cv0, mv0): unsigned connected=True, direction="unknown" -> [0, 0, 1]
    assert torch.equal(p0[0, 0], torch.tensor([0.0, 0.0, 1.0]))
    # (cv0, mv1): signed positive -> [+1, 1, 1]
    assert torch.equal(p0[0, 1], torch.tensor([1.0, 1.0, 1.0]))
    # (cv1, mv0): connected=False -> [0, 0, 0]
    assert torch.equal(p0[1, 0], torch.tensor([0.0, 0.0, 0.0]))
    # (cv1, mv1): known_at == t1 -> NOT leaked at t0 ([0, 0, 0]), visible at t1 ([0, 0, 1])!
    assert torch.equal(p0[1, 1], torch.tensor([0.0, 0.0, 0.0]))
    assert torch.equal(p1[1, 1], torch.tensor([0.0, 0.0, 1.0]))


def test_h3_control_v1_slew_v1_narrow_box_unattenuated() -> None:
    """`slew_v1` (`use_nominal_slew=True`) inside `_M6ControlV1Bridge.__call__` must NOT shrink interior narrow-box moves."""
    pol = _make_m6_policy(seed=6304, obs_version="m2_legacy", action_space="slew_v1", readout_gain=1.0)
    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    # Narrow box width=10.0, max_step=30.0 (nom=30 > width=10), pos=50 in [45, 55] (headroom ±5.0).
    pt = {
        "version": "aio.control/v1",
        "id": "narrow_slew_v1",
        "revision": "1",
        "period_s": 10.0,
        "max_age_s": 30.0,
        "ttl_s": 10.0,
        "cv": {"cv0": {"range": [0.0, 100.0], "target": 50.0, "limits": {"low": 10.0, "high": 90.0}, "tolerance": 2.0}},
        "mv": {"mv0": {"kind": "direct", "range": [0.0, 100.0], "limits": {"low": 45.0, "high": 55.0}, "max_step": 30.0}},
        "links": [{"from": "mv0", "to": "cv0", "connected": True, "direction": "positive"}],
    }
    sess = AIOM6ControlV1Session(pt, policy=pol, device="cpu", decision_mode="shadow")
    # Force deterministic policy output a_pub = +0.10 -> desired delta = 0.10 * 30.0 = +3.0 (fits in headroom +5.0!)
    orig_step = pol.step

    def _fixed_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_step(*args, **kwargs)
        out = dict(out)
        out["a_pub"] = torch.tensor([[0.10]], dtype=torch.float32)
        return out

    pol.step = _fixed_step  # type: ignore[method-assign]
    try:
        sess.ingest([
            {"signal": "cv0.pv", "value": 45.0, "sampled_at": t0.isoformat(), "available_at": t0.isoformat(), "quality": "good"},
            {"signal": "mv0.applied", "value": 50.0, "sampled_at": t0.isoformat(), "available_at": t0.isoformat(), "quality": "good"},
        ])
        dec = sess.suggest(t0)
    finally:
        pol.step = orig_step  # type: ignore[method-assign]
    assert dec["moves"]["mv0"]["status"] == "suggest"
    assert float(dec["moves"]["mv0"]["delta"]) == pytest.approx(3.0, abs=1e-6)
    assert float(dec["moves"]["mv0"]["proposed"]) == pytest.approx(53.0, abs=1e-6)
