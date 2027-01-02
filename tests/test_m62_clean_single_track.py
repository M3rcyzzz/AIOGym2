"""Comprehensive CPU tests for AIO M.6.2 Clean Single-Track Zero-Knob Pure-Graph Architecture.

Verifies every mathematical, invariance, symmetry, scale-invariance, training, and deploy guarantee:
  1. Bit-exact 0.000000% Probe A representation invariance even on an UNTRAINED random-init policy:
       - `unit_affine` (`1.8*y + 273.15`, `10*u + 20`): `du_phys` diff `< 1e-5`
       - `display_span_4x` (`cv_band * 4`): `du_phys` diff `== 0.0` (`< 1e-7`)
       - `slew_nom_5x` (`mv_slew_nom * 5`): BOTH open-box AND saturated moves AND external doublet
         prehistory (`observe_external_step`): `du_phys` diff `== 0.0` (`< 1e-6`)
       - End-to-end `_rollout_episode` verification across all 4 official `PROBE_A_VARIANTS`!
  2. Exact `forward_seq == step` bit-parity (`< 1e-4` in FP32) with `clean_v2 + box_v2 + softmax_sink`,
     including `delta_box_can`, `delta_box_pub`, and truncated prefix warmup!
  3. Exact MV sign-mirror odd symmetry (`< 1e-5`) across BOTH known-sign AND blind dual-slot MVs,
     exercising ALL 20 `clean_v2` MV channels (`u_ach_du_box`, `cmd_vs_real_box_can`, `has_write_point`,
     `mv_write_auth`, `mv_ach_same_dim`, `readback_stale_age`, `open_box`, etc.)!
  4. Exact `box_v2` analytical cubic round-trip `box_v2_to_y(y_to_box_v2(y)) == y` (`< 1e-6`).
  5. `N=48` `softmax_sink` `EdgeGate` scale invariance (coupled weight `w(CV0) > 0.70`, unrelated
     total `< 0.15`, vs `sigmoid_sq` saturation), in BOTH `CoupledGraphBlock` & `GaplessEdgePipeM6`,
     plus exact `0.5 + 0.5 = 1.0` dual-slot mass equivalence.
  6. 1-step smoke tests of BOTH Phase 1 (`--omni-wcl-outer-pi` + Oracle + Aux + `sel_bce`) AND
     Phase 2 (Cloned-Fork-Tree RLOO) in `M6Trainer`, plus `AIOM6PublicController` &
     `AIOM6ControlV1Session` deploy checkpoint save/load, zero-privileged-key guard, CLI flag
     parsing, `M6Config` validation/round-trip, and `monitoring/train_status.py` `m62_` rendering!
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from aio.m2_net import AIOM2Net
from aio.m6.curriculum_defs import SearchTicket
from aio.m6 import (
    AIOM6ControlV1Session,
    AIOM6PublicController,
    BOX_V2_MAX_DELTA,
    CF_M6,
    M6_ADAPTER_VERSION,
    M6_ARCH_VERSION,
    MF_M6,
    MF_M6_V2,
    M6Config,
    M6Policy,
    box_v2_to_slew_action,
    box_v2_to_y,
    compute_selective_edge_bce_loss,
    extract_m6_step_features,
    flip_mv_feat_m6_v2,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
    y_to_box_v2,
)
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from aio.m6.gauge_aug import apply_affine_unit_transform, apply_gauge_to_obs, gauge_action_to_sim, make_constant_gauge, sim_action_to_gauge
from aio.m6.trainer import M6TrainConfig, M6Trainer
from hflash.bench.audit import _contains_forbidden_ref
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order
import monitoring.train_status as ts
from scripts.eval_invariance_adaptation import (
    PROBE_A_VARIANTS,
    _ensure_open_box_and_live_readback,
    _make_balanced_doublet_prehistory,
    _relative_du_diff_pct,
    _rollout_episode,
)
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_omni_wcl_outer_pi import _build_mixed_wired_4u, _wired_ticket


def _make_m62_policy(seed: int = 6201, *, d_ch: int = 64, d_edge: int = 32, n_layers: int = 2, n_heads: int = 2, max_lag: int = 16, temp_window: int = 16) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=2 * d_ch,
        max_lag=max_lag,
        temp_window=temp_window,
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
    )
    pol = M6Policy(cfg).eval()
    # Give mu_head a healthy non-tiny gain so random-init policies produce sizable open & saturated moves
    with torch.no_grad():
        pol.mu_head[3].weight.mul_(12.0)
    return pol


# ==============================================================================
# 0. M6Config Validation, Backward Compatibility & Flagship Param Count
# ==============================================================================
def test_m62_config_defaults_validation_and_param_count() -> None:
    # Legacy defaults remain 100% preserved
    cfg_leg = M6Config(size="small")
    assert cfg_leg.obs_version == "m2_legacy"
    assert cfg_leg.action_space == "slew_v1"
    assert cfg_leg.edge_gate_mode == "sigmoid_sq"
    assert cfg_leg.cf_dim == CF_M6 == 24
    assert cfg_leg.mf_dim == MF_M6 == 16
    assert M6Config.from_dict({"size": "small"}) == cfg_leg

    # M.6.2 config round-trip & dims
    cfg_v2 = M6Config(
        size="flagship",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
    )
    assert cfg_v2.cf_dim == 24
    assert cfg_v2.mf_dim == MF_M6_V2 == 20
    assert M6Config.from_dict(cfg_v2.to_dict()) == cfg_v2

    # Flagship parameter count delta vs M.6.1 is strictly the +4 MV input channels on mv_proj + pipe_mv_norm + mv_pipe_proj
    n_m61 = m6_param_count(M6Config(size="flagship", selective_graph=True))
    n_m62 = m6_param_count(cfg_v2)
    expected_delta = 4 * cfg_v2.d_ch + 4 + 4 * cfg_v2.k_pipe  # mv_proj + pipe_mv_norm + mv_pipe_proj
    assert n_m62 - n_m61 == expected_delta, f"Unexpected param delta {n_m62 - n_m61} != {expected_delta}"

    # Invalid values rejected cleanly
    with pytest.raises(ValueError, match="obs_version"):
        M6Config(size="small", obs_version="v99")
    with pytest.raises(ValueError, match="action_space"):
        M6Config(size="small", action_space="bad_space")
    with pytest.raises(ValueError, match="edge_gate_mode"):
        M6Config(size="small", edge_gate_mode="bad_gate")


# ==============================================================================
# 1. Exact `box_v2` Cubic Round-Trip & Odd Symmetry
# ==============================================================================
def test_m62_box_v2_round_trip_and_monotonicity() -> None:
    y = torch.linspace(-1.0, 1.0, 2001, dtype=torch.float32)
    d = y_to_box_v2(y)
    assert float(d.min().item()) == pytest.approx(-BOX_V2_MAX_DELTA, abs=1e-7)
    assert float(d.max().item()) == pytest.approx(BOX_V2_MAX_DELTA, abs=1e-7)
    # Strictly increasing
    assert bool((d[1:] > d[:-1]).all().item())
    # Exact oddness
    assert float((d + y_to_box_v2(-y)).abs().max().item()) == 0.0
    # Round-trip in FP32 < 1e-6
    y_rec = box_v2_to_y(d)
    err_f32 = float((y_rec - y).abs().max().item())
    assert err_f32 < 1e-6, f"FP32 box_v2 round-trip error = {err_f32:.3e}"
    # Exact oddness of inverse & exact zero
    assert float((box_v2_to_y(d) + box_v2_to_y(-d)).abs().max().item()) == 0.0
    assert float(box_v2_to_y(torch.zeros(1)).item()) == 0.0
    # Near-zero fine resolution & FP64 precision
    y_small = torch.tensor([-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 0.1, 0.5, 0.9999, 1.0], dtype=torch.float64)
    err_f64 = float((box_v2_to_y(y_to_box_v2(y_small)) - y_small).abs().max().item())
    assert err_f64 < 1e-13, f"FP64 box_v2 round-trip error = {err_f64:.3e}"


# ==============================================================================
# 2. Bit-Exact 0.000000% Probe A Representation Invariance (Untrained Random Init)
# ==============================================================================
def test_m62_probe_a_bit_exact_invariance_untrained() -> None:
    pol = _make_m62_policy(seed=6202)
    raw = PR.build(1, seed=992001, dims=(6, 3, 1, 1), family="standard_v2", device="cpu", nseg=2, faults=0.0, permute_slots=True)
    batch = _ensure_open_box_and_live_readback(raw, pre_steps=16, max_slew_mult=5.0)
    pre_actions = _make_balanced_doublet_prehistory(batch, pre_steps=16, amp=0.55, pulse_ticks=3)

    # A. Official Probe A harness across all 4 variants (baseline, unit_affine, display_span_4x, slew_nom_5x)
    results: dict[str, dict[str, Any]] = {}
    for var in PROBE_A_VARIANTS:
        ctl = AIOM6PublicController(pol, device="cpu", units="physical")
        results[var.name] = _rollout_episode(
            batch, ctl, pre_actions_sim=pre_actions, steps=24, mode="public", variant=var
        )

    base = results["baseline"]
    assert float(base["du_phys"].abs().max().item()) > 1e-4, "Untrained policy produced trivially zero moves"

    # 1) display_span_4x: literally bit-exact 0.0 (< 1e-7)
    diff_band = float((results["display_span_4x"]["du_phys"] - base["du_phys"]).abs().max().item())
    pct_band = _relative_du_diff_pct(results["display_span_4x"]["du_phys"], base["du_phys"], base["s_true"])
    assert diff_band < 1e-7 and pct_band < 1e-5, f"display_span_4x diff={diff_band:.3e} ({pct_band:.6f}%)"

    # 2) unit_affine (1.8*y + 273.15, 10*u + 20): < 1e-5
    diff_aff = float((results["unit_affine"]["du_phys"] - base["du_phys"]).abs().max().item())
    pct_aff = _relative_du_diff_pct(results["unit_affine"]["du_phys"], base["du_phys"], base["s_true"])
    assert diff_aff < 1e-5 and pct_aff < 1e-3, f"unit_affine diff={diff_aff:.3e} ({pct_aff:.6f}%)"

    # 3) slew_nom_5x (open-box + external doublet prehistory): < 1e-6
    diff_sl = float((results["slew_nom_5x"]["du_phys"] - base["du_phys"]).abs().max().item())
    pct_sl = _relative_du_diff_pct(results["slew_nom_5x"]["du_phys"], base["du_phys"], base["s_true"])
    assert diff_sl < 1e-6 and pct_sl < 1e-4, f"slew_nom_5x diff={diff_sl:.3e} ({pct_sl:.6f}%)"

    # B. Explicit SATURATED-move slew_nom_5x test: force large mu so |delta_box * W_mv| > s_true on baseline!
    pol_sat = _make_m62_policy(seed=6203)
    with torch.no_grad():
        pol_sat.mu_head[3].bias.fill_(2.5)  # drives a_can ~ 0.99, delta_box ~ 0.49 >> s_true / W_mv!
    ctl_base = AIOM6PublicController(pol_sat, device="cpu", units="physical")
    ctl_5x = AIOM6PublicController(pol_sat, device="cpu", units="physical")
    ctl_base.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_5x.reset(batch.public_spec(units="physical", unpaired=False))

    st_b = reset(batch, calm=True)
    st_5 = st_b.clone()
    gauge_5x = make_constant_gauge(1, batch.ncv, batch.nmv, k_band=1.0, k_slew=5.0, device="cpu")
    s_true = observe(batch, st_b, 0, units="physical")["mv_slew_nom"].to(torch.float64)

    # First run external doublet prehistory
    for k in range(8):
        ob = observe(batch, st_b, k, units="physical")
        o5 = apply_gauge_to_obs(observe(batch, st_5, k, units="physical"), gauge_5x)
        a_pre = pre_actions[k]
        ctl_base.observe_external_step(ob, a_pre)
        ctl_5x.observe_external_step(o5, sim_action_to_gauge(a_pre, gauge_5x))
        st_b, _ = step(batch, st_b, a_pre, k, calm=True, unpermute=True)
        st_5, _ = step(batch, st_5, a_pre, k, calm=True, unpermute=True)

    # Then run 12 closed-loop saturated ticks
    any_saturated = False
    max_sat_du_diff = 0.0
    for ti in range(12):
        k = 8 + ti
        ob = observe(batch, st_b, k, units="physical")
        o5 = apply_gauge_to_obs(observe(batch, st_5, k, units="physical"), gauge_5x)
        # Also test mv_du_cmd / mv_du_real k_slew cancellation when supplied!
        ob_d = dict(ob)
        o5_d = dict(o5)
        ob_d["mv_du_cmd"] = torch.full((1, batch.nmv), 0.4)
        ob_d["mv_du_real"] = torch.full((1, batch.nmv), 0.15)
        o5_d["mv_du_cmd"] = ob_d["mv_du_cmd"] / 5.0
        o5_d["mv_du_real"] = ob_d["mv_du_real"] / 5.0

        ab = ctl_base.act(ob_d)
        a5 = ctl_5x.act(o5_d)
        a5_sim = gauge_action_to_sim(a5, gauge_5x)
        if float(ab.abs().max().item()) >= 0.999:
            any_saturated = True
        du_b = ab.to(torch.float64) * s_true
        du_5 = a5_sim.to(torch.float64) * s_true
        max_sat_du_diff = max(max_sat_du_diff, float((du_b - du_5).abs().max().item()))
        st_b, _ = step(batch, st_b, ab.to(batch.dtype), k, calm=False, unpermute=True)
        st_5, _ = step(batch, st_5, a5_sim.to(batch.dtype), k, calm=False, unpermute=True)

    assert any_saturated, "Expected baseline to hit rate saturation in saturated slew_nom_5x test"
    assert max_sat_du_diff < 1e-6, f"Saturated slew_nom_5x du_phys max diff = {max_sat_du_diff:.3e}"


# ==============================================================================
# 3. Exact `forward_seq == step` Bit-Parity (`clean_v2 + box_v2 + softmax_sink`)
# ==============================================================================
def test_m62_forward_seq_equals_step_bit_parity() -> None:
    pol = _make_m62_policy(seed=6204, d_ch=64, d_edge=32, n_layers=4, n_heads=2, max_lag=16, temp_window=16)
    batch = PR.build(2, seed=6205, dims=(8, 4, 1, 1), family="standard_v2", permute_slots=True)
    st = reset(batch, calm=True)
    tr = None
    seq_lists: list[list[torch.Tensor]] = [[] for _ in range(7)]
    step_mu, step_db = [], []
    pol_st = None
    gen = torch.Generator().manual_seed(6206)

    T_total = 20
    for k in range(T_total):
        obs = observe(batch, st, k, units="physical", unpaired=(k < 10))
        feats = extract_m6_step_features(
            obs, tr, units="physical", obs_version="clean_v2", action_space="box_v2", device="cpu"
        )
        for i in range(7):
            seq_lists[i].append(feats[i])
        with torch.no_grad():
            o_s = pol.step(*feats[:7], pol_st)
        pol_st = o_s["state"]
        step_mu.append(o_s["mu_phys"])
        step_db.append(o_s["delta_box_pub"])
        assert "delta_box_can" in o_s and "delta_box_pub" in o_s
        a_cmd = (0.3 * torch.randn((batch.n, batch.nmv), generator=gen)).clamp(-1.0, 1.0)
        tr = feats[7].with_prev_du_req_box(0.05 * a_cmd)
        st, _ = step(batch, st, a_cmd, k, calm=True, unpermute=True)

    seq_tensors = [torch.stack(xs, dim=1) for xs in seq_lists]
    with torch.no_grad():
        o_full = pol.forward_seq(*seq_tensors, state=None)
        # Also test split-chunk prefix carry (t=0..7 -> state -> t=8..19)
        o_p1 = pol.forward_seq(*(x[:, :8] for x in seq_tensors), state=None)
        o_p2 = pol.forward_seq(*(x[:, 8:] for x in seq_tensors), state=o_p1["state"])

    mu_step = torch.stack(step_mu, dim=1)
    db_step = torch.stack(step_db, dim=1)
    mu_split = torch.cat((o_p1["mu_phys"], o_p2["mu_phys"]), dim=1)
    db_split = torch.cat((o_p1["delta_box_pub"], o_p2["delta_box_pub"]), dim=1)

    assert float((o_full["mu_phys"] - mu_step).abs().max().item()) < 1e-4
    assert float((o_full["delta_box_pub"] - db_step).abs().max().item()) < 1e-4
    assert float((mu_split - mu_step).abs().max().item()) < 1e-4
    assert float((db_split - db_step).abs().max().item()) < 1e-4


# ==============================================================================
# 4. Exact MV Sign-Mirror Odd Symmetry Across ALL 20 MV Channels (Known & Blind)
# ==============================================================================
def _flip_obs_mv_coords(obs: dict[str, Any], flip_mask: torch.Tensor) -> dict[str, Any]:
    """Negate physical MV coordinates on `flip_mask` columns (exact sign-mirror coordinate flip)."""
    out = dict(obs)
    sgn = torch.where(flip_mask, -1.0, 1.0)
    # Negate pos/prev_pos/achieved/sat/du_cmd/du_real and swap+negate lo<->hi
    for k_pos in (
        "mv_pos", "mv_prev_pos", "mv_achieved", "mv_sat", "mv_du_cmd", "mv_du_real",
        "mv_write_point_pos", "mv_write_point_prev_pos", "mv_write_point_achieved",
    ):
        if out.get(k_pos) is not None:
            t = out[k_pos]
            out[k_pos] = t * sgn.to(device=t.device, dtype=t.dtype)
    for k_lo, k_hi in (("mv_lo", "mv_hi"), ("mv_write_point_lo", "mv_write_point_hi")):
        if out.get(k_lo) is not None and out.get(k_hi) is not None:
            lo_t, hi_t = out[k_lo], out[k_hi]
            s_t = flip_mask.to(device=lo_t.device)
            out[k_lo] = torch.where(s_t, -hi_t, lo_t)
            out[k_hi] = torch.where(s_t, -lo_t, hi_t)
    if out.get("gain_sign") is not None:
        g = out["gain_sign"]
        out["gain_sign"] = g * sgn.to(device=g.device, dtype=g.dtype)
    if out.get("pair_sign") is not None:
        ps = out["pair_sign"]
        out["pair_sign"] = ps * sgn[:, None, :].to(device=ps.device, dtype=ps.dtype)
    return out


def test_m62_mv_sign_mirror_odd_symmetry_all_20_channels() -> None:
    # 1. Pure involution check on flip_mv_feat_m6_v2
    x = torch.randn(2, 5, MF_M6_V2)
    assert torch.allclose(flip_mv_feat_m6_v2(flip_mv_feat_m6_v2(x)), x, atol=0.0)

    # 2. Full 2-step rollout exercising ALL 20 MV features (write_point, ach_du, cmd_vs_real, write_auth, stale, sat, open_box)
    # Mix known-sign MVs (j=0, 1) and blind dual-slot MVs (j=2, 3)!
    pol = _make_m62_policy(seed=6207)
    B, C, M = 2, 6, 4
    g = torch.Generator().manual_seed(6208)

    def _synth_obs(step_i: int) -> dict[str, Any]:
        u_lo = torch.tensor([[-10.0, -5.0, 0.0, 5.0], [-2.0, 0.0, 1.0, 10.0]], dtype=torch.float64)
        u_hi = torch.tensor([[30.0, 15.0, 20.0, 5.0], [18.0, 10.0, 11.0, 30.0]], dtype=torch.float64)  # (0,3) is pinned!
        u_pos = u_lo + (0.3 + 0.15 * step_i) * (u_hi - u_lo)
        u_prev = u_lo + (0.2 + 0.10 * step_i) * (u_hi - u_lo)
        u_ach = u_lo + (0.25 + 0.12 * step_i) * (u_hi - u_lo)
        gs = torch.tensor([[1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        pairing = torch.zeros((B, C, M), dtype=torch.float64)
        pairing[:, 0, 0] = 1.0
        pairing[:, 1, 1] = 1.0
        pair_sign = torch.zeros((B, C, M), dtype=torch.float64)
        pair_sign[:, 0, 0] = gs[:, 0]
        pair_sign[:, 1, 1] = gs[:, 1]
        pair_sign[:, 2, 2] = 1.0  # 2D signed prior on blind MV 2!
        return {
            "cv_value": torch.randn((B, C), generator=g, dtype=torch.float64),
            "cv_prev": torch.randn((B, C), generator=g, dtype=torch.float64),
            "cv_target": torch.randn((B, C), generator=g, dtype=torch.float64),
            "cv_prev_target": torch.randn((B, C), generator=g, dtype=torch.float64),
            "cv_lo": torch.full((B, C), -2.0, dtype=torch.float64),
            "cv_hi": torch.full((B, C), 2.0, dtype=torch.float64),
            "cv_tol": torch.full((B, C), 0.1, dtype=torch.float64),
            "cv_mask": torch.ones((B, C), dtype=torch.float64),
            "cv_is_tracked": torch.ones((B, C), dtype=torch.float64),
            "cv_is_zone": torch.zeros((B, C), dtype=torch.float64),
            "cv_is_dv": torch.zeros((B, C), dtype=torch.float64),
            "cv_known": torch.ones((B, C), dtype=torch.float64),
            "cv_age": torch.zeros((B, C), dtype=torch.float64),
            "cv_priority": torch.ones((B, C), dtype=torch.float64),
            "dt": torch.full((B,), 5.0, dtype=torch.float64),
            "mv_pos": u_pos * 0.5,  # deliberately distinct from write_point to prove write_point preference
            "mv_prev_pos": u_prev * 0.5,
            "mv_lo": u_lo * 0.5,
            "mv_hi": u_hi * 0.5,
            "mv_slew": torch.full((B, M), 2.0, dtype=torch.float64),
            "mv_slew_nom": torch.full((B, M), 2.0, dtype=torch.float64),
            "mv_write_point_pos": u_pos,
            "mv_write_point_prev_pos": u_prev,
            "mv_write_point_lo": u_lo,
            "mv_write_point_hi": u_hi,
            "mv_write_point_slew": torch.full((B, M), 2.0, dtype=torch.float64),
            "mv_write_point_slew_nom": torch.full((B, M), 2.0, dtype=torch.float64),
            "mv_write_point_achieved": u_ach,
            "mv_ach_known": torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64),
            "mv_ach_same_dim": torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]], dtype=torch.float64),
            "mv_sat": torch.tensor([[0.4, -0.3, 0.2, 0.0], [-0.5, 0.1, -0.6, 0.3]], dtype=torch.float64),
            "mv_confirmed": torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]], dtype=torch.float64),
            "mv_write_auth": torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0]], dtype=torch.float64),
            "mv_write_window_open": torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64),
            "mv_du_cmd": torch.tensor([[0.35, -0.25, 0.4, 0.1], [-0.2, 0.3, -0.5, 0.25]], dtype=torch.float64),
            "mv_du_real": torch.tensor([[0.20, -0.10, 0.15, 0.05], [-0.1, 0.1, -0.2, 0.10]], dtype=torch.float64),
            "mv_mask": torch.ones((B, M), dtype=torch.float64),
            "pairing": pairing,
            "pair_sign": pair_sign,
            "gain_sign": gs,
        }

    # Flip one known MV (j=0) and one blind dual-slot MV (j=2)
    flip_mask = torch.tensor([[True, False, True, False], [True, False, True, False]], dtype=torch.bool)
    flip_sgn = torch.where(flip_mask, -1.0, 1.0)

    tr_a = tr_b = None
    st_a = st_b = None
    for t_i in range(3):
        obs_a = _synth_obs(t_i)
        obs_b = _flip_obs_mv_coords(obs_a, flip_mask)
        fa = extract_m6_step_features(obs_a, tr_a, units="physical", obs_version="clean_v2", action_space="box_v2")
        fb = extract_m6_step_features(obs_b, tr_b, units="physical", obs_version="clean_v2", action_space="box_v2")
        assert fa[1].shape == (B, M, MF_M6_V2)
        if t_i >= 1:
            # Verify channel 11 (u_ach_du_box), channel 14 (has_write_point), channel 17 (stale_age), channel 19 (cmd_vs_real) are active!
            assert float(fa[1][..., 11].abs().max().item()) > 1e-3
            assert float(fa[1][..., 14].min().item()) == 1.0
            assert float(fa[1][..., 17].max().item()) > 0.5
            assert float(fa[1][..., 19].abs().max().item()) > 1e-3
        with torch.no_grad():
            oa = pol.step(*fa[:7], st_a)
            ob = pol.step(*fb[:7], st_b)
        st_a, st_b = oa["state"], ob["state"]
        # Exact odd symmetry: delta_box_pub(flipped) == flip_sgn * delta_box_pub(orig)!
        err_pub = float((ob["delta_box_pub"] - oa["delta_box_pub"] * flip_sgn).abs().max().item())
        err_a = float((ob["a_pub"] - oa["a_pub"] * flip_sgn).abs().max().item())
        assert err_pub < 1e-5, f"Step {t_i}: delta_box_pub sign-mirror err = {err_pub:.3e}"
        assert err_a < 1e-5, f"Step {t_i}: a_pub sign-mirror err = {err_a:.3e}"
        tr_a = fa[7].with_prev_du_req_box(oa["delta_box_pub"])
        tr_b = fb[7].with_prev_du_req_box(ob["delta_box_pub"])


# ==============================================================================
# 5. N=48 `softmax_sink` EdgeGate Scale Invariance & Dual-Slot Mass Equivalence
# ==============================================================================
def test_m62_softmax_sink_n48_scale_invariance_and_dual_slots() -> None:
    N = 48
    cfg_sm = M6Config(
        size="custom", d_ch=64, d_edge=32, n_layers=1, n_heads=2, d_ff=128, max_lag=8,
        use_temporal=False, selective_graph=True, obs_version="clean_v2", action_space="box_v2",
        edge_gate_mode="softmax_sink",
    )
    cfg_sq = M6Config(
        size="custom", d_ch=64, d_edge=32, n_layers=1, n_heads=2, d_ff=128, max_lag=8,
        use_temporal=False, selective_graph=True, obs_version="clean_v2", action_space="box_v2",
        edge_gate_mode="sigmoid_sq",
    )
    pol_sm = M6Policy(cfg_sm).eval()
    pol_sq = M6Policy(cfg_sq).eval()

    # Verify exact EdgeGate weights on 48x48 with 1 coupled edge (z=+3.0) and 47 unrelated edges (z=-2.5)
    z = torch.full((1, N, N), -2.5, dtype=torch.float32)
    z[:, 0, :] = 3.0  # CV 0 is the 1 coupled CV for every MV
    edge_m = torch.ones((1, N, N), dtype=torch.float32)
    cv_mask = torch.ones((1, N), dtype=torch.float32)

    # softmax_sink (using exact block null parameter)
    null_sm = pol_sm.blocks[0].null_c2m.detach().float()
    log_c = cv_mask.sum(dim=-1, keepdim=True).clamp_min(1.0).log()
    sink = (null_sm + log_c)[..., None, :].expand(1, 1, N)
    w_sm = torch.softmax(torch.cat((z, sink), dim=-2), dim=-2)[:, :-1, :] * edge_m
    w_cv0_sm = float(w_sm[0, 0, 0].item())
    w_unrel_sm = float(w_sm[0, 1:, 0].sum().item())
    assert w_cv0_sm > 0.70, f"softmax_sink w(CV0) = {w_cv0_sm:.4f} <= 0.70"
    assert w_unrel_sm < 0.15, f"softmax_sink w_unrel_total = {w_unrel_sm:.4f} >= 0.15"

    # Contrast against legacy sigmoid_sq saturation on the exact same logits!
    null_sq = pol_sq.blocks[0].null_c2m.detach().float()
    g_sq = torch.sigmoid(z).square() * edge_m
    w_sq = g_sq / (g_sq.sum(dim=-2, keepdim=True) + torch.sigmoid(null_sq).square() + 1e-8)
    assert float(w_sq[0, 1:, 0].sum().item()) > w_unrel_sm
    assert float(w_sq[0, 0, 0].item()) < w_cv0_sm

    # Verify GaplessEdgePipeM6 & CoupledGraphBlock end-to-end forward on 48x48 + dual-slot 0.5+0.5=1.0 equivalence!
    # Put identical logits on 1 known MV (w_slot=1.0) vs 1 blind dual-slot MV (w_slot=0.5, 0.5)
    z_m2c_known = torch.tensor([[[3.0, -2.5]]])   # 2 physical MVs (both known, w=[1, 1])
    ws_known = torch.tensor([[1.0, 1.0]])
    log_m_k = ws_known.sum(dim=-1, keepdim=True).log()
    w_known = torch.softmax(
        torch.cat((z_m2c_known + ws_known.log()[:, None, :], (null_sm + log_m_k)[:, :, None]), dim=-1), dim=-1
    )[..., :-1]

    # Split MV 0 into dual slots (+, -) each with w_slot=0.5 and identical logit +3.0
    z_m2c_dual = torch.tensor([[[3.0, -2.5, 3.0, -1e9]]])
    ws_dual = torch.tensor([[0.5, 1.0, 0.5, 0.0]])
    inv_d = ws_dual[:, None, :] <= 0.0
    log_m_d = ws_dual.sum(dim=-1, keepdim=True).log()
    w_dual = torch.softmax(
        torch.cat(((z_m2c_dual + ws_dual.clamp_min(1e-6).log()[:, None, :]).masked_fill(inv_d, -1e9), (null_sm + log_m_d)[:, :, None]), dim=-1),
        dim=-1,
    )[..., :-1]
    assert abs(float((w_dual[0, 0, 0] + w_dual[0, 0, 2]).item()) - float(w_known[0, 0, 0].item())) < 1e-6
    assert abs(float(w_dual[0, 0, 1].item()) - float(w_known[0, 0, 1].item())) < 1e-6

    # Also verify compute_selective_edge_bce_loss works cleanly with edge_gate_mode="softmax_sink"
    cv_f = torch.randn(1, 4, 8, CF_M6)
    mv_f = torch.randn(1, 4, 4, MF_M6_V2)
    prior = torch.zeros(1, 4, 8, 4, 3)
    cm = torch.ones(1, 4, 8)
    mm = torch.ones(1, 4, 4)
    ss = torch.ones(1, 4, 4)
    dual = torch.tensor([[[False, True, False, True]]] * 1).expand(1, 4, 4)
    out = pol_sm.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual, return_aux=True)
    keff = torch.zeros(1, 4, 8, 4)
    keff[:, :, 0, 0] = 2.0
    keff[:, :, 1, 1] = -1.5
    loss_sel, metrics_sel = compute_selective_edge_bce_loss(
        out["aux"], keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
        t_rel=torch.arange(12, 16), edge_gate_mode="softmax_sink",
    )
    assert torch.isfinite(loss_sel) and float(loss_sel.item()) > 0.0
    assert loss_sel.requires_grad and metrics_sel["sel_bce"] > 0.0

    # Direct module-level 48x48 check on CoupledGraphBlock._spatial_and_ffn and GaplessEdgePipeM6._finish_edge_pipe:
    # Drive z_c2m = +3.0 on CV0 and -2.5 on CV1..47 directly through `sel_c2m.weight` (without prior monopoly) and verify output ratio!
    blk = pol_sm.blocks[0]
    with torch.no_grad():
        s_rms_half = float(cfg_sm.d_edge * 0.5) ** 0.5
        blk.sel_c2m.weight.zero_()
        blk.sel_c2m.weight[0, 1] = 2.75 / s_rms_half
        blk.sel_c2m.bias.fill_(0.25)  # e[...,1]=+1 on CV0 -> z=+3.0; e[...,1]=-1 on CV1..47 -> z=-2.5
        blk.out_proj.weight.zero_()
        blk.ffn_down.weight.zero_()
        blk.msg_m2c_out.weight.zero_()
        blk.v_cv_proj.weight.zero_()
        blk.v_cv_proj.weight[0, 0] = 1.0
        blk.msg_c2m_out.weight.zero_()
        blk.msg_c2m_out.weight[0, 0] = 1.0
        blk.norm_bi.weight.fill_(1.0)
        blk.norm_edge.weight.fill_(1.0)

        # Build 48x48 input where CV0 has signal +1 on dim 0 and CV1..47 have distractor -1 on dim 0
        e_cm = torch.zeros(1, N, N, cfg_sm.d_edge)
        e_cm[..., 0] = 1.0      # RMSNorm(e_cm)[..., 0] == sqrt(d_edge/2) identically across all edges
        e_cm[:, 0, :, 1] = 1.0  # coupled CV0
        e_cm[:, 1:N, :, 1] = -1.0  # 47 unrelated distractor CVs
        hp = torch.zeros(1, N, N)
        cv_m = torch.ones(1, N)
        mm_s = torch.ones(1, N)
        ws = torch.ones(1, N)
        on, klm, inv_c, inv_m, log_n = M6Policy._graph_aux_inputs(cv_m, mm_s, ws, torch.float32)
        x_in = torch.zeros(1, 2 * N, cfg_sm.d_ch)
        x_in[:, 0, 0] = 1.0          # coupled CV0
        x_in[:, 1:N, 0] = -1.0       # 47 unrelated distractor CVs
        x_out = blk._spatial_and_ffn(x_in, e_cm, hp, cv_m, mm_s, ws, on, klm, inv_c, inv_m, log_n)
        # Expected MV output on dim 0 = (w_cv0 - w_unrel_total) * sqrt(d_edge / 2) * sqrt(d_ch)
        scale_norm = float(torch.sqrt(torch.tensor(float(cfg_sm.d_edge) * 0.5 * float(cfg_sm.d_ch))).item())
        mv_val = float(x_out[0, N, 0].item()) / scale_norm
        assert mv_val > (0.70 - 0.15), f"Direct 48x48 CoupledGraphBlock softmax_sink net signal={mv_val:.4f} <= 0.55"

        # Same direct 48x48 test on GaplessEdgePipeM6._finish_edge_pipe
        pipe = pol_sm.edge_pipe
        ema48 = torch.zeros(1, N, N, pipe.c_ema)
        prior48 = torch.zeros(1, N, N, 3)
        prior48[:, 0, :, 2] = 1.0
        m_bins48 = torch.randn(1, N, pipe.d_pipe)
        e_out48, d_cv48, z_pipe48 = pipe._finish_edge_pipe(
            ema48, prior48, m_bins48, cv_m, mm_s, ws, torch.float32, return_sel_logits=True
        )
        assert e_out48.shape == (1, N, N, cfg_sm.d_edge) and torch.isfinite(e_out48).all()
        assert d_cv48.shape == (1, N, cfg_sm.d_ch) and torch.isfinite(d_cv48).all()
        assert z_pipe48 is not None and z_pipe48.shape == (1, N, N)


def test_m62_physical_vs_normalized_restart_1d_and_permutation_equivariance() -> None:
    pol = _make_m62_policy(seed=6219)
    batch = PR.build(3, seed=61, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)

    # 1. Physical vs Normalized exact invariance (< 1e-5) including restart(failed_mask) & clear_context()
    ctl_p = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_n = AIOM6PublicController(pol, device="cpu", units="normalized")
    st_p = reset(batch, calm=True)
    st_n = st_p.clone()
    ctl_p.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_n.reset(batch.public_spec(units="normalized", unpaired=False))
    max_diff = 0.0
    for k in range(8):
        if k == 3:
            ctl_p.restart(torch.tensor([True, False, False]))
            ctl_n.restart(torch.tensor([True, False, False]))
        if k == 6:
            ctl_p.clear_context(keep_plant_memory=True)
            ctl_n.clear_context(keep_plant_memory=True)
        op = observe(batch, st_p, k, units="physical")
        on = observe(batch, st_n, k, units="normalized")
        ap, an = ctl_p.act(op), ctl_n.act(on)
        max_diff = max(max_diff, float((ap - an).abs().max().item()))
        st_p, _ = step(batch, st_p, ap, k, calm=True, unpermute=True)
        st_n, _ = step(batch, st_n, an, k, calm=True, unpermute=True)
    assert max_diff < 1e-5, f"M.6.2 physical vs normalized max diff = {max_diff:.3e}"

    # 2. Unbatched 1-D Obs smoke
    obs_1d = {
        k: (v[0] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == batch.n else v)
        for k, v in observe(batch, reset(batch, calm=True), 0, units="physical").items()
    }
    ctl_1d = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_1d.reset(batch.public_spec(units="physical", unpaired=False))
    a_1d = ctl_1d.act(obs_1d)
    assert a_1d.ndim == 1 and a_1d.shape[0] == batch.nmv and torch.isfinite(a_1d).all()

    # 3. Exact S_C x S_M slot permutation equivariance
    st0 = reset(batch, calm=True)
    obs0 = observe(batch, st0, 0, units="physical")
    C, M = batch.ncv, batch.nmv
    p_c = torch.randperm(C, generator=torch.Generator().manual_seed(6221))
    p_m = torch.randperm(M, generator=torch.Generator().manual_seed(6222))
    obs_perm = dict(obs0)
    for k, v in obs0.items():
        if not isinstance(v, torch.Tensor):
            continue
        if v.ndim == 2 and v.shape[1] == C and k.startswith("cv_"):
            obs_perm[k] = v.index_select(1, p_c)
        elif v.ndim == 2 and v.shape[1] == M and (k.startswith("mv_") or k == "gain_sign"):
            obs_perm[k] = v.index_select(1, p_m)
        elif v.ndim == 3 and v.shape[1] == C and v.shape[2] == M:
            obs_perm[k] = v.index_select(1, p_c).index_select(2, p_m)
    ctl_a = AIOM6PublicController(pol, device="cpu", units="physical")
    ctl_b = AIOM6PublicController(pol, device="cpu", units="physical")
    a_orig = ctl_a.act(obs0)
    a_perm = ctl_b.act(obs_perm)
    err_perm = float((a_perm - a_orig.index_select(1, p_m)).abs().max().item())
    assert err_perm < 1e-5, f"S_C x S_M permutation equivariance err = {err_perm:.3e}"


def test_m62_phase1_oracle_and_phase2_aac_smoke(tmp_path: Path) -> None:
    # 1. Phase 1 Oracle (with 5-step plan `a_fut` + W/s_true `keff`/`sprof` + `sel_bce`)
    p1_dir = tmp_path / "m62_p1_oracle"
    cfg_p1 = M6TrainConfig(
        size="small", selective_graph=True, obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
        out_dir=str(p1_dir), seed=6231, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase1", phase1_teacher="oracle", wired_closed_loop_oracle=True,
        aux_coef=0.20, sel_bce_coef=0.25, phase1_iters=1, phase1_batch_size=4,
        episode_steps=6, max_prehistory=4, updates_per_iter=1, update_micro_batch=4,
        oracle_horizon=24, eval_every=0, full_eval_steps=(), save_every=1, env_workers=0, resume=None,
    )
    tkt_w = _wired_ticket(prehistory_steps=4, prior_mode="full", batch_size=4)
    tr1 = M6Trainer(
        cfg_p1,
        ticket_sampler=lambda i, c: tkt_w,
        batch_builder=lambda tk, steps, device: _build_mixed_wired_4u(tk, steps=steps, device=device),
    )
    traj1, _ = tr1.phase1_collect(step_idx=1, p_student=0.5)
    assert "a_fut" in traj1["aux_targets"] and torch.isfinite(traj1["aux_targets"]["a_fut"]).all()
    assert torch.isfinite(traj1["aux_targets"]["keff"]).all()
    tr1.recent_ring.append(traj1)
    us1 = tr1.phase1_update(lr_now=1e-4)
    assert all(torch.isfinite(torch.tensor(us1[k])) for k in ("loss_total", "loss_pi", "loss_aux", "grad_norm"))
    tr1.save_checkpoint(1)

    # 2. Phase 2 AAC (20-D Privileged Critic + Actor PPO + Aux + sel_bce)
    p2_dir = tmp_path / "m62_p2_aac"
    cfg_p2 = M6TrainConfig(
        size="small", selective_graph=True, obs_version="clean_v2", action_space="box_v2", edge_gate_mode="softmax_sink",
        out_dir=str(p2_dir), seed=6232, device="cpu", bf16=False, grad_ckpt=False,
        stage="phase2", phase2_algo="aac", init_from=str(p1_dir / "actor.pt"),
        phase2_iters=1, phase2_batch_units=2, phase2_horizon=6, phase2_prefix_choices=(4,),
        phase2_critic_warmup=0, phase2_critic_epochs=1, phase2_ppo_epochs=1,
        phase2_critic_d=64, phase2_critic_layers=2, phase2_aux_coef=0.10,
        eval_every=0, full_eval_steps=(), save_every=1, env_workers=0, resume=None,
    )
    tkt_p2 = SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(6, 3, 1, 1), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode="full", prehistory_steps=4, prehistory_mode="policy",
        quiet=False, use_work_order=False, batch_size=2,
        env_seed=6233, wo_seed=6234, search_seed=6235,
    )
    tr2 = M6Trainer(cfg_p2, phase2_ticket_sampler=lambda idx, c: tkt_p2)
    assert tr2.priv_critic is not None and tr2.priv_critic.cfg.mf_dim == MF_M6_V2 == 20
    ro2, _ = tr2.phase2_collect_aac(p2_idx=0)
    us2 = tr2.phase2_update_aac(ro2, lr_now=2e-5, p2_idx=0)
    assert all(torch.isfinite(torch.tensor(us2[k])) for k in ("loss_total", "loss_ppo", "value_loss", "grad_norm"))


# ==============================================================================
# 6. Phase 1 (`--omni-wcl-outer-pi` + Aux + `sel_bce`) & Phase 2 (RLOO) Smoke + Deploy + Monitoring
# ==============================================================================
def test_m62_phase1_omni_wcl_and_phase2_rloo_smoke_and_deploy(tmp_path: Path) -> None:
    # A. CLI flag parsing check
    args = build_arg_parser().parse_args([
        "--size", "small",
        "--selective-graph",
        "--obs-version", "clean_v2",
        "--action-space", "box_v2",
        "--edge-gate-mode", "softmax_sink",
        "--omni-wcl-outer-pi",
        "--phase1-teacher", "omniplan",
        "--phase1-teacher-ckpt", "<mem>",
        "--out", str(tmp_path / "cli_out"),
    ])
    tcfg_cli = build_m6_train_config_from_args(args)
    assert tcfg_cli.obs_version == "clean_v2"
    assert tcfg_cli.action_space == "box_v2"
    assert tcfg_cli.edge_gate_mode == "softmax_sink"
    assert tcfg_cli.selective_graph is True
    assert tcfg_cli.omni_wcl_outer_pi is True
    assert tcfg_cli.to_m6_config().mf_dim == 20

    # B. Phase 1 1-step smoke with `--omni-wcl-outer-pi` + Aux + `sel_bce` + `gauge_invariance_aug=True`
    torch.manual_seed(6210)
    tiny_omni = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()
    p1_dir = tmp_path / "m62_p1_smoke"
    cfg_p1 = M6TrainConfig(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        out_dir=str(p1_dir),
        seed=6211,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        omni_wcl_outer_pi=True,
        gauge_invariance_aug=True,
        gauge_aug_prob=1.0,
        aux_coef=0.20,
        sel_bce_coef=0.25,
        phase1_iters=1,
        phase1_batch_size=4,
        episode_steps=6,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=4,
        oracle_horizon=24,
        eval_every=0,
        full_eval_steps=(),
        save_every=1,
        env_workers=0,
        resume=None,
    )
    tkt_w = _wired_ticket(prehistory_steps=4, prior_mode="full", batch_size=4)
    tr1 = M6Trainer(
        cfg_p1,
        ticket_sampler=lambda i, c: tkt_w,
        batch_builder=lambda tk, steps, device: _build_mixed_wired_4u(tk, steps=steps, device=device),
        phase1_teacher_policy=tiny_omni,
    )
    assert tr1.model_display_name.startswith("AIO M.6.2.") and tr1.model_display_name.endswith(".ZeroKnob")
    traj1, cs1 = tr1.phase1_collect(step_idx=1, p_student=0.5)
    assert traj1["mv_feat"].shape[-1] == MF_M6_V2 == 20
    assert traj1["cv_feat"].shape[-1] == CF_M6 == 24
    assert torch.isfinite(traj1["oracle_a_can"]).all()
    tr1.recent_ring.append(traj1)
    us1 = tr1.phase1_update(lr_now=1e-4)
    assert all(torch.isfinite(torch.tensor(us1[k])) for k in ("loss_total", "loss_pi", "loss_aux", "grad_norm"))
    assert us1["sel_bce"] is not None and us1["sel_bce"] > 0.0
    tr1.save_checkpoint(1)

    # C. Phase 2 Cloned-Fork-Tree RLOO 1-step smoke from Phase 1 actor.pt
    actor_ckpt = p1_dir / "actor.pt"
    assert actor_ckpt.is_file()
    pol_loaded, meta_loaded = load_deploy_checkpoint(actor_ckpt, device="cpu")
    assert pol_loaded.cfg.obs_version == "clean_v2"
    assert pol_loaded.cfg.action_space == "box_v2"
    assert pol_loaded.cfg.edge_gate_mode == "softmax_sink"
    assert meta_loaded["arch"] == M6_ARCH_VERSION
    # Verify zero forbidden training-only keys in deploy checkpoint
    raw_actor = torch.load(actor_ckpt, map_location="cpu", weights_only=True)
    for k in raw_actor["state_dict"]:
        for bad in ("aux", "critic", "oracle", "privileged", "sysid"):
            assert bad not in k.lower(), f"Forbidden key leaked into deploy checkpoint: {k}"

    p2_dir = tmp_path / "m62_p2_rloo_smoke"
    cfg_p2 = M6TrainConfig(
        size="small",
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        out_dir=str(p2_dir),
        seed=6212,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase2",
        phase2_algo="rloo",
        init_from=str(actor_ckpt),
        phase2_iters=1,
        phase2_groups=2,
        phase2_batch_units=2,
        phase2_horizon=6,
        phase2_tail_horizon=2,
        phase2_prefix_choices=(4,),
        phase2_ppo_epochs=1,
        eval_every=0,
        full_eval_steps=(),
        save_every=1,
        env_workers=0,
        resume=None,
    )
    tkt_p2 = SearchTicket(
        iter_idx=0, domain="hflash_linear", domain_draw_idx=0, family="standard_v2",
        shape="12x5", dims=(6, 3, 1, 1), comp_z=None, comp_topology=None, mother_topology=None,
        prior_mode="full", prehistory_steps=4, prehistory_mode="policy",
        quiet=False, use_work_order=False, batch_size=2,
        env_seed=6213, wo_seed=6214, search_seed=6215,
    )
    tr2 = M6Trainer(cfg_p2, phase2_ticket_sampler=lambda idx, c: tkt_p2)
    assert tr2.aux_heads is None and tr2.anchor_policy is not None
    ro2, cs2 = tr2.phase2_collect(p2_idx=0)
    assert ro2["mv_feat"].shape[-1] == MF_M6_V2 == 20
    us2 = tr2.phase2_update(ro2, lr_now=2e-5)
    assert all(torch.isfinite(torch.tensor(us2[k])) for k in ("loss_total", "loss_ppo", "kl_ema", "grad_norm"))
    tr2.save_checkpoint(1)

    # D. Deploy controller & AIOM6ControlV1Session end-to-end smoke + zero-privileged-ref guard
    p2_actor = p2_dir / "actor.pt"
    ctl = AIOM6PublicController.from_checkpoint(p2_actor, device="cpu", units="physical")
    assert ctl.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl) is None

    wo = compile_work_order(
        PR.build(2, seed=6216, dims=(6, 3, 1, 1), family="standard_v2", permute_slots=True),
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.5,
            plan_steps=8,
        ),
        seed=6216,
    )
    batch_v1, st_v1 = wo.batch, wo.initial_state.clone()
    obs0 = observe(batch_v1, st_v1, 0, units="physical")
    pt = build_v1_point_table_from_wiring("m62_test_site", batch_v1, obs0, episode=0, units="physical")
    session = AIOM6ControlV1Session.from_checkpoint(pt, p2_actor, device="cpu", decision_mode="shadow")
    assert session.PRIVILEGED is False
    assert _contains_forbidden_ref(session) is None

    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0["dt"][0].item())
    session.ingest(build_v1_events_from_wiring(batch_v1, obs0, st_v1, episode=0, ts=t0, dt_s=dt_s))
    dec0 = session.suggest(t0)
    assert dec0 == session.suggest(t0)  # idempotent
    assert dec0["adapter_version"] == M6_ADAPTER_VERSION
    assert dec0["input_transform_version"] == M6_ARCH_VERSION
    for m_dec in dec0["moves"].values():
        assert m_dec["status"] in ("suggest", "hold")
        assert abs(float(m_dec["move"])) <= 1.0 + 1e-6

    st1, _ = step(batch_v1, st_v1, torch.zeros((batch_v1.n, batch_v1.nmv), dtype=batch_v1.dtype), 0, calm=True, unpermute=True)
    obs1 = observe(batch_v1, st1, 1, units="physical")
    t1 = t0 + timedelta(seconds=dt_s)
    session.ingest(build_v1_events_from_wiring(batch_v1, obs1, st1, episode=0, ts=t1, dt_s=dt_s))
    dec1 = session.suggest(t1)
    assert len(dec1["moves"]) == len(pt["mv"])

    # Reject poisoned checkpoint with forbidden key
    bad_ckpt = tmp_path / "poisoned.pt"
    bad_raw = torch.load(p2_actor, map_location="cpu", weights_only=True)
    bad_raw["state_dict"]["aux_heads.fake"] = torch.zeros(1)
    torch.save(bad_raw, bad_ckpt)
    with pytest.raises(ValueError, match="forbidden"):
        load_deploy_checkpoint(bad_ckpt)


def test_m62_monitoring_train_status_labels_and_zero_seed_leak() -> None:
    assert ts._is_m6_run("m62_flagship250m_s6201")
    en, zh = ts._parse_m6_label(
        "m62_flagship250m_s6201",
        config={
            "model_name": "AIO M.6.2.250M.ZeroKnob",
            "params": 250_130_000,
            "m6_cfg": {
                "selective_graph": True,
                "obs_version": "clean_v2",
                "action_space": "box_v2",
                "edge_gate_mode": "softmax_sink",
            },
            "train_cfg": {"stage": "phase1", "phase1_teacher": "omniplan", "include_siso": True, "seed": 6201},
        },
    )
    assert en == "AIO M.6.2.250M.ZeroKnob · Phase 1 Distillation + SISO · seed 6201"
    assert zh == "AIO M.6.2.250M.ZeroKnob · 一阶段蒸馏（含 SISO 覆盖） · 种子 6201"
    # Verify seed is strictly trailing so TrainBars.stripTrailingSeed strips it with zero seed leak
    import re
    stripped_en = re.sub(r"\s*·\s*(?:seed|种子)\s*\d+\s*$", "", en, flags=re.I)
    stripped_zh = re.sub(r"\s*·\s*(?:seed|种子)\s*\d+\s*$", "", zh, flags=re.I)
    assert "6201" not in stripped_en and "6201" not in stripped_zh
    for bad in ("m62", "box_v2", "clean_v2", "softmax_sink", "wcl", "omni"):
        assert bad not in stripped_en.lower() and bad not in stripped_zh.lower()

    # Also test name-only detection (`m62_flagship250m_s6202` with no config)
    en2, zh2 = ts._parse_m6_label("m62_flagship250m_s6202")
    assert en2 == "AIO M.6.2.250M.ZeroKnob · seed 6202"
    assert zh2 == "AIO M.6.2.250M.ZeroKnob · 种子 6202"
