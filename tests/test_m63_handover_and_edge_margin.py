"""Comprehensive CPU tests for M.6.3 Generalized Handover & Scale-Invariant Edge Margin.

Covers:
  1. 100% weight-loading & deploy-checkpoint compatibility with existing M.6.2 (`s6206`/`s6208`)
     `state_dict`, plus M3 `_graph_aux_inputs(phys_log_n=True)` dual-slot scale invariance and
     exact `forward_seq == step` parity.
  2. Learned-null `compute_selective_edge_bce_loss` + `sel_bg_frac` true `softmax_sink` telemetry
     fix + zero-scalar-read (`return_metrics=False`) parity.
  3. Scale-invariant `log(N)` margin (`log_n_margin=True`) on synthetic `N=48` toy optimization
     driving `z_diag - z_offmean > log(48) + 2.0` and `diag_mass > 0.85` across `pipe`, `c2m`, `m2c`,
     including learned shifted `null`, mixed coupled/disconnected receivers, and dual-slot invariance.
  4. `aio.m6.handover_curriculum.apply_generalized_prior_mask` across all 5 decoupled modes
     (`full`, `sign_only`, `pair_only`, `partial_both`, `none`): zero leakage, zero mutation,
     exact shape/dtype/device parity with `_mask_obs_by_prior`, and all 4 local prior quadrants.
  5. `aio.m6.handover_curriculum.sample_continuous_mixed_scale_spec` & `build_continuous_mixed_scale_batch`:
     full continuous `N in [2..48]` coverage, coexisting coupled MIMO (`2x2`, `4x3`, `8x4`, `12x5`)
     and independent decoupled `1x1` loops, plus end-to-end HFlash + `M6Policy` rollout with zero NaNs.
  6. `aio.m6.handover_curriculum.build_long_delay_pid_handover_pack`, `sample_long_delay_pid_handover_pack`,
     and `long_delay_pid_prob`: exact bit-determinism, `[10M, 800M)` train seed guard, all 5 prior modes
     across `1x1`, `12x5`, `24x10`, genuine lag-0 causal inversion with leak-free masks & Art. 3
     `ora_eligible` anti-leak flags, strict `0.0` OFF-parity, and end-to-end `M6Policy` prehistory+handover rollout.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest
import torch

from aio.m6.handover_curriculum import (
    CONTINUOUS_COUPLED_BLOCK_SHAPES,
    ContinuousMixedScaleSpec,
    DEFAULT_LONG_DELAY_PID_PROB,
    GENERALIZED_PRIOR_MODES,
    HANDOVER_TRAIN_SEED_MAX,
    HANDOVER_TRAIN_SEED_MIN,
    SubBlockSpec,
    apply_generalized_prior_mask,
    assert_handover_train_seed,
    build_continuous_mixed_scale_batch,
    build_long_delay_pid_handover_pack,
    sample_continuous_mixed_scale_spec,
    sample_long_delay_pid_handover_pack,
    sample_prior_disclosure_mask,
    should_sample_long_delay_pid,
)
from aio.m6.model import (
    CF_M6,
    MF_M6_V2,
    M6Config,
    M6Policy,
    compute_selective_edge_bce_loss,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)
from aio.m6.trainer import _mask_obs_by_prior
from hflash.core.step import observe, step
from hflash.core.types import SimState
from hflash.plants.long_delay_handover import compute_paired_lag0_correlations


def _make_m62_cfg(*, phys_log_n: bool = False, d_ch: int = 64, d_edge: int = 32, n_layers: int = 2, n_heads: int = 2, max_lag: int = 16, use_temporal: bool = True) -> M6Config:
    return M6Config(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=2 * d_ch,
        max_lag=max_lag,
        temp_window=16,
        use_temporal=use_temporal,
        selective_graph=True,
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        phys_log_n=phys_log_n,
    )


def _synth_obs_batch(B: int = 2, C: int = 8, M: int = 6, *, with_pair_sign: bool = True, dtype: torch.dtype = torch.float32, seed: int = 6301) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    u_lo = torch.zeros((B, M), dtype=dtype)
    u_hi = torch.full((B, M), 10.0, dtype=dtype)
    u_pos = u_lo + (0.2 + 0.6 * torch.rand((B, M), generator=g, dtype=dtype)) * (u_hi - u_lo)
    gs = torch.where(torch.randn((B, M), generator=g) >= 0.0, 1.0, -1.0).to(dtype)
    pairing = torch.zeros((B, C, M), dtype=dtype)
    for j in range(M):
        pairing[:, j % C, j] = 1.0
        pairing[:, (j + 1) % C, j] = 1.0
    obs: dict[str, Any] = {
        "cv_value": torch.randn((B, C), generator=g, dtype=dtype),
        "cv_prev": torch.randn((B, C), generator=g, dtype=dtype),
        "cv_target": torch.randn((B, C), generator=g, dtype=dtype),
        "cv_prev_target": torch.randn((B, C), generator=g, dtype=dtype),
        "cv_lo": torch.full((B, C), -2.0, dtype=dtype),
        "cv_hi": torch.full((B, C), 2.0, dtype=dtype),
        "cv_tol": torch.full((B, C), 0.1, dtype=dtype),
        "cv_mask": torch.ones((B, C), dtype=dtype),
        "cv_is_tracked": torch.ones((B, C), dtype=dtype),
        "cv_is_zone": torch.zeros((B, C), dtype=dtype),
        "cv_is_dv": torch.zeros((B, C), dtype=dtype),
        "cv_known": torch.ones((B, C), dtype=dtype),
        "cv_age": torch.zeros((B, C), dtype=dtype),
        "cv_priority": torch.ones((B, C), dtype=dtype),
        "dt": torch.full((B,), 5.0, dtype=dtype),
        "mv_pos": u_pos,
        "mv_prev_pos": u_pos,
        "mv_lo": u_lo,
        "mv_hi": u_hi,
        "mv_slew": torch.full((B, M), 1.0, dtype=dtype),
        "mv_slew_nom": torch.full((B, M), 1.0, dtype=dtype),
        "mv_mask": torch.ones((B, M), dtype=dtype),
        "pairing": pairing,
        "gain_sign": gs,
    }
    if with_pair_sign:
        obs["pair_sign"] = pairing * gs[:, None, :]
    return obs


# ==============================================================================
# 1. 100% M.6.2 Weight Compatibility + M3 `phys_log_n` Dual-Slot Equivalence
# ==============================================================================
def test_m63_m62_checkpoint_weight_compat_and_phys_log_n_m3(tmp_path: Path) -> None:
    torch.manual_seed(6300)
    cfg_m62 = _make_m62_cfg(phys_log_n=False)
    cfg_m63 = _make_m62_cfg(phys_log_n=True)
    assert cfg_m62.phys_log_n is False and cfg_m63.phys_log_n is True
    assert m6_param_count(cfg_m62) == m6_param_count(cfg_m63)

    # Save a legacy M.6.2 deploy checkpoint (explicitly strip `phys_log_n` to emulate s6206/s6208 actor.pt)
    pol_m62 = M6Policy(cfg_m62).eval()
    ckpt_path = tmp_path / "s6208_actor.pt"
    save_deploy_checkpoint(pol_m62, ckpt_path, checkpoint_step=250)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw["config"].pop("phys_log_n", None)
    torch.save(raw, ckpt_path)

    # A. Legacy load defaults to phys_log_n=False -> 100% bit-exact inference parity on blind large-N inputs!
    pol_loaded, meta = load_deploy_checkpoint(ckpt_path, device="cpu")
    assert pol_loaded.cfg.phys_log_n is False
    assert meta["config"]["phys_log_n"] is False

    g = torch.Generator().manual_seed(6302)
    B, T, C, M = 2, 6, 16, 10
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6_V2, generator=g)
    prior = torch.zeros(B, T, C, M, 3)
    cm, mm, ss = torch.ones(B, T, C), torch.ones(B, T, M), torch.ones(B, T, M)
    dual = torch.ones(B, T, M, dtype=torch.bool)
    with torch.no_grad():
        o_orig = pol_m62.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual)
        o_load = pol_loaded.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual)
    assert float((o_orig["mu_phys"] - o_load["mu_phys"]).abs().max().item()) == 0.0

    # B. Exact strict=True weight compatibility loading s6208 state_dict into phys_log_n=True M.6.3 policy!
    pol_m63 = M6Policy(cfg_m63).eval()
    pol_m63.load_state_dict(raw["state_dict"], strict=True)
    assert set(pol_m63.state_dict().keys()) == set(pol_m62.state_dict().keys())

    # C. Exact forward_seq == step parity with phys_log_n=True!
    with torch.no_grad():
        o_seq = pol_m63.forward_seq(cv_f, mv_f, prior, cm, mm, ss, dual)
        st = None
        mu_steps = []
        for t in range(T):
            ot = pol_m63.step(cv_f[:, t], mv_f[:, t], prior[:, t], cm[:, t], mm[:, t], ss[:, t], dual[:, t], st)
            st = ot["state"]
            mu_steps.append(ot["mu_phys"])
    assert float((o_seq["mu_phys"] - torch.stack(mu_steps, dim=1)).abs().max().item()) < 1e-4

    # D. M3 fix verification: at N=24 (C=24, M=24 -> C+M=48 > 16), single-slot vs identical dual-slot
    #    produces IDENTICAL log_n (matching attn_sink's log_n_phys) and IDENTICAL CoupledGraphBlock outputs!
    N = 24
    cm24 = torch.ones(1, N)
    mm_single = torch.cat((torch.ones(1, N), torch.zeros(1, N)), dim=-1)
    ws_single = mm_single.clone()
    mm_dual = torch.ones(1, 2 * N)
    ws_dual = torch.full((1, 2 * N), 0.5)

    _, _, _, _, ln_s_leg = M6Policy._graph_aux_inputs(cm24, mm_single, ws_single, torch.float32, phys_log_n=False)
    _, _, _, _, ln_d_leg = M6Policy._graph_aux_inputs(cm24, mm_dual, ws_dual, torch.float32, phys_log_n=False)
    assert float((ln_d_leg - ln_s_leg).abs().item()) > 0.35, "Expected legacy on.sum() dual-slot drift"

    on_s, klm_s, ic_s, im_s, ln_s_m3 = M6Policy._graph_aux_inputs(cm24, mm_single, ws_single, torch.float32, phys_log_n=True)
    on_d, klm_d, ic_d, im_d, ln_d_m3 = M6Policy._graph_aux_inputs(cm24, mm_dual, ws_dual, torch.float32, phys_log_n=True)
    expected_ln = math.log((N + N) / 16.0)
    assert float(ln_s_m3.item()) == pytest.approx(expected_ln, abs=1e-6)
    assert float(ln_d_m3.item()) == pytest.approx(expected_ln, abs=1e-6)
    assert float((ln_d_m3 - ln_s_m3).abs().item()) == 0.0

    # End-to-end CoupledGraphBlock single-slot vs duplicated dual-slot equivalence WITHOUT overriding log_n!
    blk = pol_m63.blocks[0]
    g2 = torch.Generator().manual_seed(6303)
    x_cv = torch.randn(1, N, cfg_m63.d_ch, generator=g2)
    x_mv = torch.randn(1, N, cfg_m63.d_ch, generator=g2)
    e_mv = torch.randn(1, N, N, cfg_m63.d_edge, generator=g2)
    hp_mv = torch.eye(N).unsqueeze(0)
    with torch.no_grad():
        y_single = blk._spatial_and_ffn(
            torch.cat((x_cv, x_mv, torch.zeros_like(x_mv)), dim=1),
            torch.cat((e_mv, torch.zeros_like(e_mv)), dim=2),
            torch.cat((hp_mv, torch.zeros_like(hp_mv)), dim=2),
            cm24, mm_single, ws_single, on_s, klm_s, ic_s, im_s, ln_s_m3,
        )
        y_dual = blk._spatial_and_ffn(
            torch.cat((x_cv, x_mv, x_mv), dim=1),
            torch.cat((e_mv, e_mv), dim=2),
            torch.cat((hp_mv, hp_mv), dim=2),
            cm24, mm_dual, ws_dual, on_d, klm_d, ic_d, im_d, ln_d_m3,
        )
    assert float((y_single[:, :N] - y_dual[:, :N]).abs().max().item()) < 1e-5
    assert float((y_single[:, N : 2 * N] - y_dual[:, N : 2 * N]).abs().max().item()) < 1e-5
    assert float((y_dual[:, N : 2 * N] - y_dual[:, 2 * N :]).abs().max().item()) < 1e-5


# ==============================================================================
# 2. Learned Null + `sel_bg_frac` Softmax Telemetry + Zero-Sync Parity
# ==============================================================================
def test_m63_learned_null_and_softmax_sel_bg_frac_telemetry() -> None:
    torch.manual_seed(6310)
    cfg = _make_m62_cfg(phys_log_n=True, d_ch=32, d_edge=16, n_layers=2, n_heads=2, max_lag=8, use_temporal=False)
    pol = M6Policy(cfg).train()

    B, T, N = 1, 2, 48
    # Construct known logits: z_diag = +2.0, z_off = -1.5 (exact analytical softmax check!)
    eye_n = torch.eye(N)
    z_base = torch.where(eye_n > 0.5, 2.0, -1.5)
    z_slot = torch.cat((z_base, torch.zeros_like(z_base)), dim=-1)  # (N, 2N)
    z_pipe = z_slot[None, None].expand(B, T, N, 2 * N).clone().requires_grad_(True)
    z_c2m = z_slot[None, None, None].expand(cfg.n_layers, B, T, N, 2 * N).clone().requires_grad_(True)
    z_m2c = z_slot[None, None, None].expand(cfg.n_layers, B, T, N, 2 * N).clone().requires_grad_(True)
    sel_aux = {"sel_logits_pipe": z_pipe, "sel_logits_c2m": z_c2m, "sel_logits_m2c": z_m2c}

    keff = eye_n[None, None].expand(B, T, N, N)
    cm, mm, ss = torch.ones(B, T, N), torch.ones(B, T, N), torch.ones(B, T, N)
    dual = torch.zeros(B, T, N, dtype=torch.bool)
    t_rel = torch.arange(12, 12 + T)

    # Shift the model's learned null parameters AWAY from hardcoded -2.5 (e.g. -0.5 vs -5.0)!
    with torch.no_grad():
        assert pol.edge_pipe.pipe_null is not None
        pol.edge_pipe.pipe_null.fill_(-0.5)
        for blk in pol.blocks:
            assert blk.null_c2m is not None and blk.null_m2c is not None
            blk.null_c2m.fill_(-0.5)
            blk.null_m2c.fill_(-0.5)

    loss_default, m_default = compute_selective_edge_bce_loss(
        sel_aux, keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink", log_n_margin=False,
    )
    loss_learned, m_learned = compute_selective_edge_bce_loss(
        sel_aux, keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink", policy=pol, log_n_margin=False,
    )

    # Analytical softmax_sink background mass at N=48:
    #   bg_mass(null) = 47*exp(-1.5) / (exp(2.0) + 47*exp(-1.5) + 48*exp(null))
    e_pos = math.exp(2.0)
    e_neg_sum = 47.0 * math.exp(-1.5)
    bg_expected_init = e_neg_sum / (e_pos + e_neg_sum + 48.0 * math.exp(-2.5))
    bg_expected_learned = e_neg_sum / (e_pos + e_neg_sum + 48.0 * math.exp(-0.5))
    # Legacy sigmoid^2 would report ~0.680 (completely wrong for softmax_sink!)
    assert m_default["sel_bg_frac"] == pytest.approx(bg_expected_init, abs=1e-5)
    assert m_learned["sel_bg_frac"] == pytest.approx(bg_expected_learned, abs=1e-5)
    assert abs(m_learned["sel_bg_frac"] - m_default["sel_bg_frac"]) > 0.15
    assert m_learned["sel_bg_mass"] == pytest.approx(bg_expected_learned, abs=1e-5)
    assert m_default["sel_margin_nll"] == 0.0

    # Verify null parameters do NOT receive degenerate reward-hacking gradients from sel_bce!
    pol.zero_grad(set_to_none=True)
    loss_margin, m_margin = compute_selective_edge_bce_loss(
        sel_aux, keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink", policy=pol, log_n_margin=True,
    )
    loss_margin.backward()
    assert pol.edge_pipe.pipe_null.grad is None
    assert all(blk.null_c2m.grad is None and blk.null_m2c.grad is None for blk in pol.blocks)  # type: ignore[union-attr]
    assert z_c2m.grad is not None and torch.isfinite(z_c2m.grad).all()

    # Verify return_metrics=False exact parity with return_metrics=True (and zero scalar reads)
    loss_fast, d_fast = compute_selective_edge_bce_loss(
        sel_aux, keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink", policy=pol, log_n_margin=True, return_metrics=False,
    )
    assert float((loss_fast - loss_margin).abs().item()) < 1e-6
    assert float(d_fast["sel_bg_has_t"].item()) == 1.0
    assert float(d_fast["sel_bg_frac_t"].item()) == pytest.approx(m_margin["sel_bg_frac"], abs=1e-6)


# ==============================================================================
# 3. Synthetic N=48 `softmax_sink` `log(N)`-Margin Optimization (`diag_mass > 0.85`)
# ==============================================================================
def test_m63_log_n_margin_n48_toy_optimization_beats_log48_plus_2_and_diag_mass_85() -> None:
    """Verify `log_n_margin=True` on synthetic `N=48` (`hp=0` blind/U1) pushes
    `z_diag - z_offmean > log(48) + 2.0` and `diag_mass > 0.85` across `pipe`, `c2m`, `m2c`."""
    torch.manual_seed(6320)
    N = 48
    B, T = 2, 24
    cfg = _make_m62_cfg(
        phys_log_n=True, d_ch=32, d_edge=16, n_layers=2, n_heads=2, max_lag=8, use_temporal=False
    )
    pol = M6Policy(cfg).train()
    # Set a non-trivial learned null (-2.0) to prove learned null is respected during optimization!
    with torch.no_grad():
        assert pol.edge_pipe.pipe_null is not None
        pol.edge_pipe.pipe_null.fill_(-2.0)
        for blk in pol.blocks:
            assert blk.null_c2m is not None and blk.null_m2c is not None
            blk.null_c2m.fill_(-2.0)
            blk.null_m2c.fill_(-2.0)

    # Synthetic N=48 independent loops, strict hp=0 (U1: gain_sign known, pairing=0!)
    # Each loop i has independent PRBS excitation u_i(t) driving y_i(t) = u_i(t-1).
    g = torch.Generator().manual_seed(6321)
    u_sig = torch.where(torch.randn(B, T, N, generator=g) > 0.0, 1.0, -1.0)
    y_sig = torch.zeros_like(u_sig)
    y_sig[:, 1:] = u_sig[:, :-1]

    cv_f = torch.zeros(B, T, N, CF_M6)
    cv_f[..., 0] = y_sig
    cv_f[..., 1] = y_sig - torch.cat((torch.zeros(B, 1, N), y_sig[:, :-1]), dim=1)
    mv_f = torch.zeros(B, T, N, MF_M6_V2)
    mv_f[..., 0] = u_sig
    mv_f[..., 1] = u_sig - torch.cat((torch.zeros(B, 1, N), u_sig[:, :-1]), dim=1)
    mv_f[..., 8] = 1.0   # sign_can = 1 (U1)
    mv_f[..., 9] = 1.0   # mv_mask = 1
    mv_f[..., 18] = 1.0  # open_box = 1

    cm = torch.ones(B, T, N)
    mm = torch.ones(B, T, N)
    ss = torch.ones(B, T, N)
    dual = torch.zeros(B, T, N, dtype=torch.bool)
    pair_prior = torch.zeros(B, T, N, N, 3)  # STRICT hp = 0 EVERYWHERE!
    keff = torch.eye(N)[None, None].expand(B, T, N, N).clone()
    t_rel = torch.arange(T, dtype=torch.long)

    opt = torch.optim.AdamW(pol.parameters(), lr=1.5e-2, weight_decay=0.0)
    losses: list[float] = []
    bg_hist: list[float] = []
    for _ in range(70):
        opt.zero_grad(set_to_none=True)
        out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, ss, dual, return_aux=True)
        loss, m = compute_selective_edge_bce_loss(
            out["aux"], keff, cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
            has_prior=pair_prior[..., 2], t_rel=t_rel,
            edge_gate_mode="softmax_sink", policy=pol, log_n_margin=True,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        bg_hist.append(float(m["sel_bg_frac"]))

    assert losses[-1] < 0.15 * losses[0], f"N=48 log(N)-margin loss did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert bg_hist[-1] < 0.08, f"N=48 sel_bg_frac stayed too high: {bg_hist[-1]:.4f}"

    # Evaluate exact softmax_sink diagonal mass and logit margin across pipe, c2m, and m2c!
    eye_b = torch.eye(N, dtype=torch.bool)
    off_b = ~eye_b
    log_48 = math.log(float(N))
    with torch.no_grad():
        pol.eval()
        out_f = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, ss, dual, return_aux=True)
        assert pol.edge_pipe.pipe_null is not None
        gate_specs = [
            ("sel_logits_pipe", out_f["aux"]["sel_logits_pipe"][:, 12:, :, :N], float(pol.edge_pipe.pipe_null.item()), -2),
            ("sel_logits_c2m", out_f["aux"]["sel_logits_c2m"][:, :, 12:, :, :N], float(pol.blocks[0].null_c2m.item()), -2),  # type: ignore[union-attr]
            ("sel_logits_m2c", out_f["aux"]["sel_logits_m2c"][:, :, 12:, :, :N], float(pol.blocks[0].null_m2c.item()), -1),  # type: ignore[union-attr]
        ]
        for name, z_act, null_val, rdim in gate_specs:
            z_diag = float(z_act[..., eye_b].mean().item())
            z_offmean = float(z_act[..., off_b].mean().item())
            margin = z_diag - z_offmean
            sink_shape = list(z_act.shape)
            sink_shape[rdim] = 1
            sink = torch.full(sink_shape, null_val + log_48, dtype=torch.float32)
            w_s = torch.softmax(torch.cat((z_act.float(), sink), dim=rdim), dim=rdim)
            w_edges = w_s.narrow(rdim, 0, N)
            diag_mass = float(w_edges[..., eye_b].mean().item())
            assert margin > log_48 + 2.0, (
                f"{name}: margin z_diag({z_diag:.2f}) - z_offmean({z_offmean:.2f}) = {margin:.2f} <= log(48)+2={log_48 + 2.0:.2f}"
            )
            assert diag_mass > 0.85, f"{name}: N=48 diag_mass={diag_mass:.4f} <= 0.85"


def test_m63_log_n_margin_edge_cases_disconnected_dense_and_dual_slots() -> None:
    """Verify `log_n_margin=True` handles disconnected receivers (K=0), dense receivers (N_neg=0),
    mixed K=1/K=3 coupled blocks, shifted null=-1.5, and exact dual-slot (0.5 + 0.5 = 1.0) invariance."""
    B, T, C, M = 1, 2, 12, 12
    # Row/col structure:
    #   - 3x3 coupled block on [0:3, 0:3]
    #   - 7 independent 1x1 loops on [3:10, 3:10]
    #   - 2 completely disconnected CVs/MVs on [10:12, 10:12] (K=0 -> sink_nll!)
    keff = torch.zeros(B, T, C, M)
    keff[:, :, 0:3, 0:3] = 1.0
    for i in range(3, 10):
        keff[:, :, i, i] = 1.0

    cm, mm, ss = torch.ones(B, T, C), torch.ones(B, T, M), torch.ones(B, T, M)
    t_rel = torch.arange(12, 12 + T)
    null_shifted = torch.tensor(-1.5)

    # Compare single-slot (dual=False) vs identical dual-slot (dual=True) losses -> must match exactly!
    z_phys = torch.randn(B, T, C, M, generator=torch.Generator().manual_seed(6330))
    z_single = torch.cat((z_phys, torch.zeros_like(z_phys)), dim=-1).requires_grad_(True)
    z_dual = torch.cat((z_phys, z_phys), dim=-1).requires_grad_(True)

    aux_s = {"sel_logits_pipe": z_single, "sel_logits_c2m": z_single.unsqueeze(0), "sel_logits_m2c": z_single.unsqueeze(0)}
    aux_d = {"sel_logits_pipe": z_dual, "sel_logits_c2m": z_dual.unsqueeze(0), "sel_logits_m2c": z_dual.unsqueeze(0)}

    l_s, m_s = compute_selective_edge_bce_loss(
        aux_s, keff, cv_mask=cm, mv_mask=mm, dual_mv=torch.zeros(B, T, M, dtype=torch.bool), s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink",
        null_pipe=null_shifted, null_c2m=null_shifted.unsqueeze(0), null_m2c=null_shifted.unsqueeze(0),
        log_n_margin=True,
    )
    l_d, m_d = compute_selective_edge_bce_loss(
        aux_d, keff, cv_mask=cm, mv_mask=mm, dual_mv=torch.ones(B, T, M, dtype=torch.bool), s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink",
        null_pipe=null_shifted, null_c2m=null_shifted.unsqueeze(0), null_m2c=null_shifted.unsqueeze(0),
        log_n_margin=True,
    )
    assert torch.isfinite(l_s) and torch.isfinite(l_d)
    assert float((l_s - l_d).abs().item()) < 1e-5, f"Dual-slot invariance broken: {l_s.item():.6f} vs {l_d.item():.6f}"
    assert m_s["sel_bg_frac"] == pytest.approx(m_d["sel_bg_frac"], abs=1e-5)
    l_s.backward()
    l_d.backward()
    assert z_single.grad is not None and torch.isfinite(z_single.grad).all()
    assert z_dual.grad is not None and torch.isfinite(z_dual.grad).all()

    # Dense MIMO case (all entries positive, N_neg = 0): zero NaN!
    keff_dense = torch.ones(B, T, C, M)
    z_d2 = z_single.detach().clone().requires_grad_(True)
    l_dense, m_dense = compute_selective_edge_bce_loss(
        {"sel_logits_pipe": z_d2, "sel_logits_c2m": z_d2.unsqueeze(0), "sel_logits_m2c": z_d2.unsqueeze(0)},
        keff_dense, cv_mask=cm, mv_mask=mm, dual_mv=torch.zeros(B, T, M, dtype=torch.bool), s_sign=ss,
        t_rel=t_rel, edge_gate_mode="softmax_sink", log_n_margin=True,
    )
    assert torch.isfinite(l_dense) and float(l_dense.item()) > 0.0
    assert math.isnan(m_dense["sel_bg_frac"])
    l_dense.backward()
    assert z_d2.grad is not None and torch.isfinite(z_d2.grad).all()


# ==============================================================================
# 4. Generalized Independent Partial-Prior Masking (All 5 Modes, Zero Leakage)
# ==============================================================================
def test_m63_generalized_prior_mask_all_5_modes_zero_leakage_and_parity() -> None:
    B, C, M = 4, 10, 8
    obs_base = _synth_obs_batch(B, C, M, with_pair_sign=True, dtype=torch.float64, seed=6340)
    orig_pairing = obs_base["pairing"].clone()
    orig_gs = obs_base["gain_sign"].clone()
    orig_ps = obs_base["pair_sign"].clone()

    # 1. Exact parity with legacy `_mask_obs_by_prior` on `full` and `none`
    dummy_prior = torch.zeros(B, C, M, 3, dtype=torch.float64)
    obs_full = apply_generalized_prior_mask(obs_base, "full", random.Random(1))
    ref_full = _mask_obs_by_prior(obs_base, dummy_prior, "full")
    assert torch.equal(obs_full["pairing"], ref_full["pairing"])
    assert torch.equal(obs_full["gain_sign"], ref_full["gain_sign"])
    assert torch.equal(obs_full["pair_sign"], ref_full["pair_sign"])

    obs_none = apply_generalized_prior_mask(obs_base, "none", random.Random(2))
    ref_none = _mask_obs_by_prior(obs_base, dummy_prior, "none")
    assert torch.equal(obs_none["pairing"], ref_none["pairing"])
    assert torch.equal(obs_none["gain_sign"], ref_none["gain_sign"])
    assert "pair_sign" not in obs_none and "pair_sign" not in ref_none
    assert obs_none["pairing"].dtype == orig_pairing.dtype and obs_none["gain_sign"].dtype == orig_gs.dtype

    # 2. `sign_only` (U1-family): pairing == 0, pair_sign absent, gain_sign full/partial -> dual_mv=False on known MVs!
    seen_full_u1 = False
    seen_partial_u1 = False
    for seed_i in range(20):
        out_so, m_so = apply_generalized_prior_mask(obs_base, "sign_only", random.Random(100 + seed_i), return_mask=True)
        assert float(out_so["pairing"].abs().max().item()) == 0.0
        assert "pair_sign" not in out_so
        assert out_so["pairing"].shape == orig_pairing.shape and out_so["pairing"].dtype == orig_pairing.dtype
        assert out_so["gain_sign"].shape == orig_gs.shape and out_so["gain_sign"].dtype == orig_gs.dtype
        # Monotonic subset: never flips or invents signs
        kept = out_so["gain_sign"].abs() > 0.5
        assert bool(kept.any().item())
        assert torch.equal(out_so["gain_sign"][kept], orig_gs[kept])
        if bool(kept.all().item()):
            seen_full_u1 = True
        else:
            seen_partial_u1 = True
        # End-to-end check through M6 clean_v2 feature extractor: has_prior == 0, dual_mv == ~kept!
        _, _, pp, _, _, _, dual_mv, _ = extract_m6_step_features(out_so, obs_version="clean_v2", action_space="box_v2")
        assert float(pp[..., 2].abs().max().item()) == 0.0
        assert torch.equal(dual_mv, ~kept)
    assert seen_full_u1 and seen_partial_u1

    # 3. `pair_only`: gain_sign == 0, pair_sign absent (ZERO sign leak!), pairing full/partial -> has_prior > 0, dual_mv == True!
    seen_full_po = False
    seen_partial_po = False
    for seed_i in range(20):
        out_po = apply_generalized_prior_mask(obs_base, "pair_only", random.Random(200 + seed_i))
        assert float(out_po["gain_sign"].abs().max().item()) == 0.0
        assert "pair_sign" not in out_po
        kept_e = out_po["pairing"].abs() > 0.5
        orig_e = orig_pairing.abs() > 0.5
        assert bool(kept_e.any().item())
        assert bool((kept_e <= orig_e).all().item())
        if torch.equal(kept_e, orig_e):
            seen_full_po = True
        else:
            seen_partial_po = True
        # End-to-end check through M6 clean_v2 extractor: ZERO sign leak (`pair_clean == 0`, `dual_mv == True`),
        # while connectivity IS visible (`has_prior == kept_e`)!
        _, mv_f, pp, _, _, _, dual_mv, _ = extract_m6_step_features(out_po, obs_version="clean_v2", action_space="box_v2")
        assert float(pp[..., 0].abs().max().item()) == 0.0, "Sign leaked into pair_clean under pair_only!"
        assert float(pp[..., 1].abs().max().item()) == 0.0, "Sign leaked into pair_known under pair_only!"
        assert torch.equal(pp[..., 2] > 0.5, kept_e)
        assert bool(dual_mv.all().item())
        assert float(mv_f[..., 8].abs().max().item()) == 0.0, "sign_can leaked under pair_only!"
    assert seen_full_po and seen_partial_po

    # 4. `partial_both`: independent Bernoulli masks -> all 4 local quadrants coexist in the SAME plant!
    obs_pb, mask_pb = apply_generalized_prior_mask(obs_base, "partial_both", random.Random(6345), return_mask=True)
    orig_e = orig_pairing.abs() > 0.5
    p_known = obs_pb["pairing"].abs() > 0.5
    s_known_edge = (obs_pb["gain_sign"].abs() > 0.5)[:, None, :].expand_as(orig_e)
    q_both = orig_e & p_known & s_known_edge
    q_sign_only = orig_e & (~p_known) & s_known_edge
    q_pair_only = orig_e & p_known & (~s_known_edge)
    q_neither = orig_e & (~p_known) & (~s_known_edge)
    assert bool(q_both.any().item()), "partial_both missing (sign=1, pair=1) quadrant"
    assert bool(q_sign_only.any().item()), "partial_both missing (sign=1, pair=0) local U1 quadrant"
    assert bool(q_pair_only.any().item()), "partial_both missing (sign=0, pair=1) local pair_only quadrant"
    assert bool(q_neither.any().item()), "partial_both missing (sign=0, pair=0) local blind quadrant"
    # Zero leakage through `pair_sign`: must be non-zero ONLY on `q_both`!
    if "pair_sign" in obs_pb:
        ps_nz = obs_pb["pair_sign"].abs() > 0.5
        assert torch.equal(ps_nz, q_both)

    # 5. Episode-consistent mask reuse + unbatched 1D/2D obs + all RNG types + zero input mutation
    obs_pb_reuse = apply_generalized_prior_mask(obs_base, "partial_both", mask=mask_pb)
    assert torch.equal(obs_pb["pairing"], obs_pb_reuse["pairing"])
    assert torch.equal(obs_pb["gain_sign"], obs_pb_reuse["gain_sign"])

    obs_1d = {k: (v[0] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == B else v) for k, v in obs_base.items()}
    for mode_s in GENERALIZED_PRIOR_MODES:
        for rng_obj in (random.Random(7), np.random.default_rng(7), torch.Generator().manual_seed(7), 7):
            o1 = apply_generalized_prior_mask(obs_1d, mode_s, rng_obj)
            assert o1["pairing"].shape == (C, M)
            assert o1["gain_sign"].shape == (M,)
            assert torch.isfinite(o1["pairing"]).all() and torch.isfinite(o1["gain_sign"]).all()

    # Input `obs_base` was never mutated!
    assert torch.equal(obs_base["pairing"], orig_pairing)
    assert torch.equal(obs_base["gain_sign"], orig_gs)
    assert torch.equal(obs_base["pair_sign"], orig_ps)

    with pytest.raises(ValueError, match="Unsupported prior mode"):
        apply_generalized_prior_mask(obs_base, "invalid_mode", random.Random(0))


# ==============================================================================
# 5. Continuous N=2..48 Mixed Coupled/Decoupled Scale Specs & End-to-End Rollout
# ==============================================================================
def test_m63_continuous_mixed_scale_spec_coverage_and_invariants() -> None:
    rng = random.Random(6350)
    seen_n: set[int] = set()
    seen_coupled_shapes: set[tuple[int, int]] = set()
    seen_modes: set[str] = set()
    seen_pack_kinds: set[str] = set()
    mixed_count = 0

    for _ in range(2000):
        spec = sample_continuous_mixed_scale_spec(rng, max_loops=48)
        assert isinstance(spec, ContinuousMixedScaleSpec)
        assert 2 <= spec.n_loops <= 48
        assert spec.total_cv == spec.n_loops == sum(b.ncv for b in spec.blocks)
        assert spec.total_mv == sum(b.nmv for b in spec.blocks)
        assert 1 <= spec.total_mv <= spec.total_cv
        assert spec.n_independent == sum(1 for b in spec.blocks if b.kind == "independent_1x1")
        assert spec.coupled_shapes == tuple((b.ncv, b.nmv) for b in spec.blocks if b.kind == "coupled_mimo")
        assert spec.prior_mode in GENERALIZED_PRIOR_MODES
        assert 0.0 <= spec.sign_prob <= 1.0 and 0.0 <= spec.pair_prob <= 1.0
        assert 0.0 <= spec.zone_cv_fraction <= 0.25
        for blk in spec.blocks:
            if blk.kind == "independent_1x1":
                assert blk.ncv == 1 and blk.nmv == 1
            else:
                assert blk.ncv >= 2 and blk.nmv >= 2 and blk.nmv <= blk.ncv
        seen_n.add(spec.n_loops)
        seen_coupled_shapes.update(spec.coupled_shapes)
        seen_modes.add(spec.prior_mode)
        seen_pack_kinds.add(spec.pack_kind)
        if spec.pack_kind == "mixed_coupled_and_independent":
            assert len(spec.coupled_shapes) >= 1 and spec.n_independent >= 1
            mixed_count += 1

    # Continuous coverage: EVERY integer N in 2..48 must be hit (not just {4, 8, 12, 24}!)
    assert seen_n == set(range(2, 49)), f"Missing loop scales: {sorted(set(range(2, 49)) - seen_n)}"
    # All canonical coupled shapes including 2x2, 4x3, 8x4, 12x5 must be covered!
    for req_shape in ((2, 2), (4, 3), (8, 4), (12, 5)):
        assert req_shape in seen_coupled_shapes, f"Missing coupled sub-block shape {req_shape}"
    assert seen_coupled_shapes.issubset(set(CONTINUOUS_COUPLED_BLOCK_SHAPES))
    assert seen_modes == set(GENERALIZED_PRIOR_MODES)
    assert "independent_only" in seen_pack_kinds and "mixed_coupled_and_independent" in seen_pack_kinds
    assert mixed_count >= 900

    # Determinism check across numpy & int seeds + JSON dict round-trip sanity
    s1 = sample_continuous_mixed_scale_spec(6351, max_loops=48)
    s2 = sample_continuous_mixed_scale_spec(6351, max_loops=48)
    assert s1 == s2 and s1.to_dict() == s2.to_dict()
    s_np = sample_continuous_mixed_scale_spec(np.random.default_rng(6352), max_loops=30)
    assert 2 <= s_np.n_loops <= 30


def test_m63_continuous_mixed_scale_e2e_hflash_and_policy_rollout() -> None:
    """Build real HFlash mixed coupled+decoupled plants across non-canonical scales (N=7, N=19, N=48),
    apply all 5 generalized prior modes, and run M6Policy.step with exact shapes & zero NaNs."""
    torch.manual_seed(6360)
    pol = M6Policy(_make_m62_cfg(phys_log_n=True, d_ch=32, d_edge=16, n_layers=2, n_heads=2, max_lag=8, use_temporal=False)).eval()

    # Hand-crafted mixed packs exercising odd/prime scales + N=48 mixing 12x5 + 8x4 + 4x3 + 2x2 + 22 independent loops!
    test_specs = [
        ContinuousMixedScaleSpec(
            n_loops=7, total_cv=7, total_mv=6, pack_kind="mixed_coupled_and_independent",
            blocks=(
                SubBlockSpec("coupled_mimo", 4, 3, "constraint_conflict_cascade"),
                SubBlockSpec("independent_1x1", 1, 1, "standard_v2"),
                SubBlockSpec("independent_1x1", 1, 1, "long_delay_rhp"),
                SubBlockSpec("independent_1x1", 1, 1, "boundary_park"),
            ),
            coupled_shapes=((4, 3),), n_independent=3, prior_mode="partial_both",
            sign_prob=0.5, pair_prob=0.5, zone_cv_fraction=0.0,
        ),
        ContinuousMixedScaleSpec(
            n_loops=19, total_cv=19, total_mv=15, pack_kind="mixed_coupled_and_independent",
            blocks=(
                SubBlockSpec("coupled_mimo", 8, 4, "standard_v2"),
                SubBlockSpec("coupled_mimo", 2, 2, "boundary_park"),
                *(SubBlockSpec("independent_1x1", 1, 1, "standard_v2") for _ in range(9)),
            ),
            coupled_shapes=((8, 4), (2, 2)), n_independent=9, prior_mode="sign_only",
            sign_prob=0.7, pair_prob=0.0, zone_cv_fraction=0.15,
        ),
        ContinuousMixedScaleSpec(
            n_loops=48, total_cv=48, total_mv=36, pack_kind="mixed_coupled_and_independent",
            blocks=(
                SubBlockSpec("coupled_mimo", 12, 5, "standard_v2"),
                SubBlockSpec("coupled_mimo", 8, 4, "long_delay_rhp"),
                SubBlockSpec("coupled_mimo", 4, 3, "constraint_conflict_cascade"),
                SubBlockSpec("coupled_mimo", 2, 2, "boundary_park"),
                *(SubBlockSpec("independent_1x1", 1, 1, "standard_v2") for _ in range(22)),
            ),
            coupled_shapes=((12, 5), (8, 4), (4, 3), (2, 2)), n_independent=22, prior_mode="pair_only",
            sign_prob=0.0, pair_prob=0.6, zone_cv_fraction=0.10,
        ),
    ]

    for idx, spec in enumerate(test_specs):
        batch, st, info = build_continuous_mixed_scale_batch(
            spec, batch_size=2, steps=8, prehistory_steps=0, quiet=False, seed=6361 + idx, device="cpu"
        )
        assert batch.ncv == spec.total_cv and batch.nmv == spec.total_mv
        assert info["total_cv"] == spec.total_cv and info["total_mv"] == spec.total_mv

        obs0 = observe(batch, st, 0, units="physical")
        disc_mask = sample_prior_disclosure_mask(obs0, spec.prior_mode, random.Random(6370 + idx))
        tr = None
        pol_st = None
        for k in range(4):
            obs_k = observe(batch, st, k, units="physical")
            obs_masked = apply_generalized_prior_mask(obs_k, spec.prior_mode, mask=disc_mask)
            feats = extract_m6_step_features(
                obs_masked, tr, units="physical", obs_version="clean_v2", action_space="box_v2", device="cpu"
            )
            assert feats[0].shape == (2, spec.total_cv, CF_M6)
            assert feats[1].shape == (2, spec.total_mv, MF_M6_V2)
            assert torch.isfinite(feats[0]).all() and torch.isfinite(feats[1]).all()
            with torch.no_grad():
                out = pol.step(*feats[:7], pol_st)
            pol_st = out["state"]
            assert out["a_pub"].shape == (2, spec.total_mv)
            assert torch.isfinite(out["a_pub"]).all() and torch.isfinite(out["delta_box_pub"]).all()
            tr = feats[7].with_prev_du_req_box(out["delta_box_pub"])
            st, _ = step(batch, st, out["a_pub"].to(batch.dtype), k, calm=False, unpermute=True)


# ==============================================================================
# 6. Long-Deadtime PID-Confounded Handover Curriculum Integration (PR #770 Wire)
# ==============================================================================
def _assert_sim_state_bit_equal(s1: SimState, s2: SimState) -> None:
    for f in dataclasses.fields(SimState):
        v1 = getattr(s1, f.name)
        v2 = getattr(s2, f.name)
        if v1 is None or v2 is None:
            assert v1 is None and v2 is None, f"SimState.{f.name} None mismatch"
        elif isinstance(v1, torch.Tensor):
            assert torch.equal(v1, v2), f"SimState.{f.name} not bit-equal"


def test_m63_long_delay_pid_handover_determinism_and_seed_guard() -> None:
    """Verify bit-exact determinism (isolated from global RNG) and strict `[10M, 800M)` seed guard."""
    assert HANDOVER_TRAIN_SEED_MIN == 10_000_000
    assert HANDOVER_TRAIN_SEED_MAX == 799_999_999
    assert DEFAULT_LONG_DELAY_PID_PROB == 0.0

    # 1. Strict [10_000_000, 799_999_999] inclusive guard enforcement
    assert assert_handover_train_seed(10_000_000) == 10_000_000
    assert assert_handover_train_seed(799_999_999) == 799_999_999
    for bad_seed in (0, -1, 42, 9_999_999, 800_000_000, 1_000_000_000, True, False, 10_000_000.5):
        with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
            build_long_delay_pid_handover_pack(
                bad_seed, 2, 4, 2, prehistory_ticks=16, enforce_train_seed_band=True  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
            sample_long_delay_pid_handover_pack(
                random.Random(7), batch_size=2, n_cv=4, n_mv=2, prehistory_ticks=16,
                seed=bad_seed, enforce_train_seed_band=True,  # type: ignore[arg-type]
            )

    # Boundary train seeds succeed when enforce_train_seed_band=True
    p_lo = build_long_delay_pid_handover_pack(
        10_000_000, 2, 1, 1, prior_mode="full", prehistory_ticks=16, enforce_train_seed_band=True
    )
    p_hi = build_long_delay_pid_handover_pack(
        799_999_999, 2, 1, 1, prior_mode="none", prehistory_ticks=16, enforce_train_seed_band=True
    )
    assert p_lo["env_seed"] == 10_000_000 and p_hi["env_seed"] == 799_999_999

    # Explicit opt-out allows non-train seeds (e.g. diagnostics/eval) while still rejecting bools
    p_diag = build_long_delay_pid_handover_pack(
        42, 2, 1, 1, prior_mode="full", prehistory_ticks=16, enforce_train_seed_band=False
    )
    assert p_diag["env_seed"] == 42
    with pytest.raises(ValueError):
        build_long_delay_pid_handover_pack(True, 2, 1, 1, prehistory_ticks=16, enforce_train_seed_band=False)  # type: ignore[arg-type]

    # 2. Exact bit-determinism independent of global PyTorch/Python/NumPy RNG state
    torch.manual_seed(11111)
    random.seed(11111)
    np.random.seed(11111)
    p1 = build_long_delay_pid_handover_pack(
        12_345_678, 4, 12, 5,
        prior_mode="partial_both",
        delay_range=(12, 48),
        rhp_prob=0.45,
        prehistory_ticks=64,
        incumbent_mode="mixed_pi_pid",
        device="cpu",
        enforce_train_seed_band=True,
    )

    # Heavily perturb all global RNGs between identical calls
    torch.manual_seed(99999)
    _ = torch.randn(1024)
    random.seed(99999)
    _ = [random.random() for _ in range(128)]
    np.random.seed(99999)
    _ = np.random.randn(256)

    p2 = build_long_delay_pid_handover_pack(
        12_345_678, 4, 12, 5,
        prior_mode="partial_both",
        delay_range=(12, 48),
        rhp_prob=0.45,
        prehistory_ticks=64,
        incumbent_mode="mixed_pi_pid",
        device="cpu",
        enforce_train_seed_band=True,
    )

    assert torch.equal(p1["batch"].P, p2["batch"].P)
    assert torch.equal(p1["batch"].T, p2["batch"].T)
    assert torch.equal(p1["batch"].seg_k, p2["batch"].seg_k)
    assert p1["batch"].seed == p2["batch"].seed
    _assert_sim_state_bit_equal(p1["state"], p2["state"])
    assert torch.equal(p1["prior_mask"].sign_mask, p2["prior_mask"].sign_mask)
    assert torch.equal(p1["prior_mask"].pair_mask, p2["prior_mask"].pair_mask)
    assert p1["prior_mask"].sign_prob == p2["prior_mask"].sign_prob
    assert p1["prior_mask"].pair_prob == p2["prior_mask"].pair_prob
    assert torch.equal(p1["gain_sign_known"], p2["gain_sign_known"])
    assert torch.equal(p1["pairing_known"], p2["pairing_known"])
    assert torch.equal(p1["ora_eligible_u"], p2["ora_eligible_u"])
    assert p1["ora_eligible"] == p2["ora_eligible"]

    assert set(p1["obs0"].keys()) == set(p2["obs0"].keys())
    for ok in p1["obs0"]:
        assert torch.equal(p1["obs0"][ok], p2["obs0"][ok]), f"obs0[{ok!r}] mismatch"

    for tk in ("u", "y", "y_true", "target", "du", "dy", "action", "loss"):
        assert torch.equal(p1["prehistory_trace"][tk], p2["prehistory_trace"][tk]), f"trace[{tk!r}] mismatch"
    assert p1["prehistory_trace"]["incumbent_regime"] == p2["prehistory_trace"]["incumbent_regime"]
    assert set(p1["prehistory_trace"]["obs"].keys()) == set(p2["prehistory_trace"]["obs"].keys())
    for ok in p1["prehistory_trace"]["obs"]:
        assert torch.equal(p1["prehistory_trace"]["obs"][ok], p2["prehistory_trace"]["obs"][ok]), (
            f"prehistory_trace['obs'][{ok!r}] mismatch"
        )

    for mk, mv in p1["meta"].items():
        if isinstance(mv, torch.Tensor):
            assert torch.equal(mv, p2["meta"][mk]), f"meta[{mk!r}] mismatch"
        else:
            assert mv == p2["meta"][mk], f"meta[{mk!r}] mismatch"

    # Distinct seed yields distinct realization
    p3 = build_long_delay_pid_handover_pack(
        12_345_679, 4, 12, 5, prior_mode="partial_both", prehistory_ticks=64
    )
    assert not torch.equal(p1["meta"]["gain_matrix"], p3["meta"]["gain_matrix"])
    assert not torch.equal(p1["prehistory_trace"]["y"], p3["prehistory_trace"]["y"])

    # 3. `sample_long_delay_pid_handover_pack` determinism & auto train-seed isolation
    sp1 = sample_long_delay_pid_handover_pack(random.Random(6390), batch_size=2, max_loops=24, prehistory_ticks=32)
    sp2 = sample_long_delay_pid_handover_pack(random.Random(6390), batch_size=2, max_loops=24, prehistory_ticks=32)
    assert HANDOVER_TRAIN_SEED_MIN <= sp1["env_seed"] <= HANDOVER_TRAIN_SEED_MAX
    assert sp1["env_seed"] == sp2["env_seed"]
    assert sp1["total_cv"] == sp2["total_cv"] <= 24
    assert sp1["total_mv"] == sp2["total_mv"]
    assert sp1["prior_mode"] == sp2["prior_mode"] in GENERALIZED_PRIOR_MODES
    assert torch.equal(sp1["prehistory_trace"]["y"], sp2["prehistory_trace"]["y"])


@pytest.mark.parametrize("n_cv,n_mv,batch_size", [(1, 1, 8), (12, 5, 8), (24, 10, 4)])
def test_m63_long_delay_pid_all_5_modes_anti_leak_and_causal_inversion(
    n_cv: int, n_mv: int, batch_size: int
) -> None:
    """Verify all 5 prior modes across `1x1`, `12x5`, `24x10`:
    - Exact 5-mode `(gain_sign, pairing)` masks on BOTH `obs0` and `prehistory_trace['obs']` with ZERO leakage;
    - Exact `gain_sign_known`, `pairing_known`, `ora_eligible_u`, and `ora_eligible` Art. 3 anti-leak flags;
    - Genuine lag-0 causal inversion in `prehistory_trace` while `meta` & masks stay 100% finite.
    """
    t_pre = 64
    base_seed = 20_000_000 + n_cv * 1000 + n_mv * 10

    for m_idx, mode in enumerate(GENERALIZED_PRIOR_MODES):
        pack = build_long_delay_pid_handover_pack(
            base_seed + m_idx,
            batch_size,
            n_cv,
            n_mv,
            prior_mode=mode,
            delay_range=(12, 48),
            rhp_prob=0.45,
            prehistory_ticks=t_pre,
            incumbent_mode="mixed_pi_pid",
            device="cpu",
            enforce_train_seed_band=True,
        )

        # 1. Exact pack contract & shapes
        assert pack["prior_mode"] == mode
        assert pack["domain"] == "hflash_long_delay_pid"
        assert pack["batch"].n == batch_size and pack["batch"].ncv == n_cv and pack["batch"].nmv == n_mv
        assert pack["total_cv"] == n_cv and pack["total_mv"] == n_mv and pack["batch_size"] == batch_size
        assert pack["prehistory_steps"] == t_pre
        assert not pack["state"].fail.any() and not pack["state"].tripped.any()

        gs_known = pack["gain_sign_known"]
        pr_known = pack["pairing_known"]
        ora_u = pack["ora_eligible_u"]
        ora_all = pack["ora_eligible"]
        assert gs_known.shape == (batch_size, n_mv) and gs_known.dtype == torch.bool
        assert pr_known.shape == (batch_size, n_cv, n_mv) and pr_known.dtype == torch.bool
        assert ora_u.shape == (batch_size,) and ora_u.dtype == torch.bool
        assert isinstance(ora_all, bool)
        assert ora_all == bool(ora_u.all().item())
        assert not bool(pack["causal_excited"].any().item())

        # 2. Genuine dead-time range [12, 48] + lag-0 causal inversion in prehistory_trace
        meta = pack["meta"]
        tr = pack["prehistory_trace"]
        dd = meta["paired_dead_time"]
        assert float(dd.min().item()) >= 12.0 and float(dd.max().item()) <= 48.0
        assert tr["u"].shape == (batch_size, t_pre + 1, n_mv)
        assert tr["y"].shape == (batch_size, t_pre + 1, n_cv)
        assert tr["du"].shape == (batch_size, t_pre, n_mv)
        assert tr["dy"].shape == (batch_size, t_pre, n_cv)
        assert tr["obs"]["cv_value"].shape == (batch_size, t_pre, n_cv)
        assert tr["obs"]["mv_pos"].shape == (batch_size, t_pre, n_mv)

        recomp = compute_paired_lag0_correlations(tr["u"], tr["y"], meta["gain_sign"])
        assert torch.allclose(recomp["corr_du_dy"], meta["lag0_corr_du_dy"], atol=1e-6)
        assert meta["causal_inversion_rate"] > 0.50, (
            f"[{n_cv}x{n_mv} {mode}] expected >50% lag-0 causal inversion, got {meta['causal_inversion_rate']:.2%}"
        )
        assert meta["causal_inversion_loop_rate"] > 0.50

        # 3. Finite audit on all obs0, prehistory_trace, and meta values
        for ok, ov in pack["obs0"].items():
            assert torch.isfinite(ov).all(), f"[{n_cv}x{n_mv} {mode}] non-finite obs0[{ok!r}]"
        for tk in ("u", "y", "y_true", "target", "du", "dy", "action", "loss"):
            assert torch.isfinite(tr[tk]).all(), f"[{n_cv}x{n_mv} {mode}] non-finite trace[{tk!r}]"
        for ok, ov in tr["obs"].items():
            assert torch.isfinite(ov).all(), f"[{n_cv}x{n_mv} {mode}] non-finite trace['obs'][{ok!r}]"
        for mk, mv in meta.items():
            if isinstance(mv, torch.Tensor) and mv.is_floating_point():
                assert torch.isfinite(mv).all(), f"[{n_cv}x{n_mv} {mode}] non-finite meta[{mk!r}]"
            elif isinstance(mv, float):
                assert math.isfinite(mv), f"[{n_cv}x{n_mv} {mode}] non-finite float meta[{mk!r}]={mv}"

        # 4. Zero-leakage verification on BOTH obs0 AND every prehistory tick + clean_v2 feature extractor
        obs0 = pack["obs0"]
        pre_obs = tr["obs"]
        true_gs = meta["gain_sign"]
        raw_obs0 = observe(pack["batch"], pack["state"], 0, units="normalized", unpaired=False)
        raw_pair = raw_obs0["pairing"]

        # Hidden entries MUST be strictly zero across obs0 AND all T_pre ticks of prehistory_trace['obs']
        if bool((~gs_known).any().item()):
            assert float(obs0["gain_sign"][~gs_known].abs().max().item()) == 0.0
            assert float(pre_obs["gain_sign"].transpose(1, 2)[~gs_known].abs().max().item()) == 0.0
        if bool(gs_known.any().item()):
            assert torch.equal(obs0["gain_sign"][gs_known], true_gs[gs_known])
        if bool((~pr_known).any().item()):
            assert float(obs0["pairing"][~pr_known].abs().max().item()) == 0.0
            assert float(pre_obs["pairing"].permute(0, 2, 3, 1)[~pr_known].abs().max().item()) == 0.0

        _, mv_f0, pp0, _, _, _, dual_mv0, _ = extract_m6_step_features(
            obs0, obs_version="clean_v2", action_space="box_v2"
        )
        assert torch.equal(dual_mv0, ~gs_known)

        # Anti-leak `ora_eligible` invariants per mode
        unknown_sign_u = (~gs_known).any(dim=-1)
        hidden_pair_u = (~pr_known).any(dim=-2).any(dim=-1) if n_cv > 1 else torch.zeros(batch_size, dtype=torch.bool)
        assert torch.equal(ora_u, (~unknown_sign_u) & (~hidden_pair_u))
        if bool(unknown_sign_u.any().item()):
            assert ora_all is False, f"[{n_cv}x{n_mv} {mode}] ora_eligible MUST be False when any unit has unknown sign!"

        if mode == "full":
            assert bool(gs_known.all().item()) and bool(pr_known.all().item())
            assert bool(ora_u.all().item()) and ora_all is True
            assert torch.equal(obs0["pairing"], raw_pair)
            assert not bool(dual_mv0.any().item())
        elif mode == "sign_only":
            assert bool(gs_known.any(dim=-1).all().item())
            assert not bool(pr_known.any().item())
            assert float(obs0["pairing"].abs().max().item()) == 0.0
            assert float(pre_obs["pairing"].abs().max().item()) == 0.0
            assert "pair_sign" not in obs0 and "pair_sign" not in pre_obs
            assert float(pp0[..., 2].abs().max().item()) == 0.0
            if n_cv == 1:
                assert ora_all is True
            else:
                assert not bool(ora_u.any().item()) and ora_all is False
        elif mode == "pair_only":
            assert not bool(gs_known.any().item())
            assert bool((pr_known & (raw_pair.abs() > 0.5)).any(dim=-1).any(dim=-1).all().item())
            assert float(obs0["gain_sign"].abs().max().item()) == 0.0
            assert float(pre_obs["gain_sign"].abs().max().item()) == 0.0
            assert "pair_sign" not in obs0 and "pair_sign" not in pre_obs
            assert float(pp0[..., 0].abs().max().item()) == 0.0, "Sign leaked into pair_clean under pair_only!"
            assert float(pp0[..., 1].abs().max().item()) == 0.0, "Sign leaked into pair_known under pair_only!"
            assert float(mv_f0[..., 8].abs().max().item()) == 0.0, "sign_can leaked under pair_only!"
            assert bool(dual_mv0.all().item())
            assert not bool(ora_u.any().item()) and ora_all is False
        elif mode == "partial_both":
            assert bool(gs_known.any(dim=-1).all().item())
            assert bool((pr_known & (raw_pair.abs() > 0.5)).any(dim=-1).any(dim=-1).all().item())
            if n_cv > 1:
                # All 4 local quadrants coexist across multi-MV plant pack
                orig_e = raw_pair.abs() > 0.5
                p_k = obs0["pairing"].abs() > 0.5
                s_k_e = gs_known[:, None, :].expand_as(orig_e)
                assert bool((orig_e & p_k & s_k_e).any().item())
                assert bool((orig_e & (~p_k) & s_k_e).any().item())
                assert bool((orig_e & p_k & (~s_k_e)).any().item())
                assert bool((orig_e & (~p_k) & (~s_k_e)).any().item())
                assert ora_all is False
        else:  # none
            assert not bool(gs_known.any().item()) and not bool(pr_known.any().item())
            assert float(obs0["gain_sign"].abs().max().item()) == 0.0
            assert float(obs0["pairing"].abs().max().item()) == 0.0
            assert float(pre_obs["gain_sign"].abs().max().item()) == 0.0
            assert float(pre_obs["pairing"].abs().max().item()) == 0.0
            assert "pair_sign" not in obs0 and "pair_sign" not in pre_obs
            assert float(pp0.abs().max().item()) == 0.0
            assert float(mv_f0[..., 8].abs().max().item()) == 0.0
            assert bool(dual_mv0.all().item())
            assert not bool(ora_u.any().item()) and ora_all is False

    # Explicit mixed-unit check on 1x1 (`sign_prob=0.5`): some units known, some unknown ->
    # `ora_eligible_u == gain_sign_known[:, 0]` and batch-wide `ora_eligible` MUST be False!
    if n_cv == 1 and n_mv == 1:
        p_mix = build_long_delay_pid_handover_pack(
            30_000_001, 12, 1, 1, prior_mode="partial_both", sign_prob=0.5, pair_prob=1.0, prehistory_ticks=32
        )
        known_u = p_mix["gain_sign_known"][:, 0]
        assert bool(known_u.any().item()) and bool((~known_u).any().item())
        assert torch.equal(p_mix["ora_eligible_u"], known_u)
        assert p_mix["ora_eligible"] is False


def test_m63_long_delay_pid_prob_off_parity_routing_and_policy_rollout() -> None:
    """Verify strict `long_delay_pid_prob=0.0` OFF-parity, opt-in routing, and `M6Policy` prehistory+handover rollout."""
    # 1. Exact 0.0 OFF-parity: ZERO RNG consumption & bit-for-bit identical specs + batches
    rng_a = random.Random(6380)
    rng_b = random.Random(6380)
    assert should_sample_long_delay_pid(rng_b, long_delay_pid_prob=0.0) is False
    for _ in range(50):
        sa = sample_continuous_mixed_scale_spec(rng_a, max_loops=48)
        sb = sample_continuous_mixed_scale_spec(rng_b, max_loops=48, long_delay_pid_prob=0.0)
        assert sa == sb
        assert sa.to_dict() == sb.to_dict()
        assert "long_delay_pid" not in sb.to_dict()
        assert sb.long_delay_pid is False
    # Exact RNG state parity after 50 draws!
    assert rng_a.random() == rng_b.random()

    spec_off = ContinuousMixedScaleSpec(
        n_loops=6, total_cv=6, total_mv=5, pack_kind="mixed_coupled_and_independent",
        blocks=(
            SubBlockSpec("coupled_mimo", 4, 3, "standard_v2"),
            SubBlockSpec("independent_1x1", 1, 1, "standard_v2"),
            SubBlockSpec("independent_1x1", 1, 1, "long_delay_rhp"),
        ),
        coupled_shapes=((4, 3),), n_independent=2, prior_mode="partial_both",
        sign_prob=0.5, pair_prob=0.5, zone_cv_fraction=0.0,
    )
    b_ref, s_ref, i_ref = build_continuous_mixed_scale_batch(spec_off, batch_size=2, steps=8, seed=10_000_055)
    b_off, s_off, i_off = build_continuous_mixed_scale_batch(
        spec_off, batch_size=2, steps=8, seed=10_000_055, long_delay_pid_prob=0.0
    )
    assert torch.equal(b_ref.P, b_off.P) and torch.equal(b_ref.T, b_off.T)
    _assert_sim_state_bit_equal(s_ref, s_off)
    assert i_ref == i_off

    # 2. Opt-in `long_delay_pid_prob > 0.0` routing & probability validation
    rng_on = random.Random(6381)
    ld_flags = [sample_continuous_mixed_scale_spec(rng_on, max_loops=24, long_delay_pid_prob=0.5).long_delay_pid for _ in range(100)]
    assert 25 <= sum(ld_flags) <= 75

    spec_on = sample_continuous_mixed_scale_spec(random.Random(6382), max_loops=12, long_delay_pid_prob=1.0)
    assert spec_on.long_delay_pid is True
    assert spec_on.to_dict()["long_delay_pid"] is True

    b_ld, s_ld, i_ld = build_continuous_mixed_scale_batch(
        spec_on,
        batch_size=2,
        steps=32,
        prehistory_steps=48,
        seed=15_000_001,
        enforce_train_seed_band=True,
    )
    assert i_ld["long_delay_pid"] is True
    assert b_ld.ncv == spec_on.total_cv and b_ld.nmv == spec_on.total_mv
    assert i_ld["prehistory_trace"]["du"].shape == (2, 48, spec_on.total_mv)
    assert i_ld["meta"]["causal_inversion_rate"] > 0.50

    for bad_p in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="long_delay_pid_prob"):
            should_sample_long_delay_pid(random.Random(0), long_delay_pid_prob=bad_p)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="long_delay_pid_prob"):
            sample_continuous_mixed_scale_spec(random.Random(0), long_delay_pid_prob=bad_p)  # type: ignore[arg-type]

    # 3. End-to-end M6Policy prehistory ingestion + seamless post-handover rollout (including permute & T_pre=0)
    torch.manual_seed(6385)
    pol = M6Policy(_make_m62_cfg(phys_log_n=True, d_ch=32, d_edge=16, n_layers=2, n_heads=2, max_lag=8, use_temporal=False)).eval()

    for cfg_case in (
        dict(seed=25_000_001, B=2, C=12, M=5, mode="partial_both", pre=32, perm=False),
        dict(seed=25_000_002, B=2, C=4, M=3, mode="none", pre=24, perm=True),
        dict(seed=25_000_003, B=2, C=1, M=1, mode="pair_only", pre=0, perm=False),
    ):
        pack = build_long_delay_pid_handover_pack(
            cfg_case["seed"],
            cfg_case["B"],
            cfg_case["C"],
            cfg_case["M"],
            prior_mode=cfg_case["mode"],
            prehistory_ticks=cfg_case["pre"],
            permute_slots=cfg_case["perm"],
            enforce_train_seed_band=True,
        )
        tr_obs = pack["prehistory_trace"]["obs"]
        obs_tr = None
        pol_st = None
        # Observe real closed-loop incumbent PI/PID prehistory prior to handover
        for t_p in range(cfg_case["pre"]):
            obs_t = {k: v[:, t_p] for k, v in tr_obs.items()}
            feats = extract_m6_step_features(
                obs_t, obs_tr, units="normalized", obs_version="clean_v2", action_space="box_v2", device="cpu"
            )
            with torch.no_grad():
                out_p = pol.step(*feats[:7], pol_st)
            pol_st = out_p["state"]
            obs_tr = feats[7].with_prev_du_req_box(out_p["delta_box_pub"])
            assert torch.isfinite(out_p["a_pub"]).all()

        # Seamless post-handover control stepping from live handover `state` (k = 0..5)
        st_cur = pack["state"].clone()
        batch_cur = pack["batch"]
        for k in range(6):
            obs_k = apply_generalized_prior_mask(
                observe(batch_cur, st_cur, k, units="normalized", unpaired=False),
                pack["prior_mode"],
                mask=pack["prior_mask"],
            )
            if k == 0:
                for ok in pack["obs0"]:
                    assert torch.equal(obs_k[ok], pack["obs0"][ok])
            feats = extract_m6_step_features(
                obs_k, obs_tr, units="normalized", obs_version="clean_v2", action_space="box_v2", device="cpu"
            )
            assert feats[0].shape == (cfg_case["B"], cfg_case["C"], CF_M6)
            assert feats[1].shape == (cfg_case["B"], cfg_case["M"], MF_M6_V2)
            with torch.no_grad():
                out_k = pol.step(*feats[:7], pol_st)
            pol_st = out_k["state"]
            assert out_k["a_pub"].shape == (cfg_case["B"], cfg_case["M"])
            assert torch.isfinite(out_k["a_pub"]).all() and torch.isfinite(out_k["delta_box_pub"]).all()
            obs_tr = feats[7].with_prev_du_req_box(out_k["delta_box_pub"])
            st_cur, step_out = step(batch_cur, st_cur, out_k["a_pub"].to(batch_cur.dtype), k, calm=False, unpermute=True)
            assert torch.isfinite(step_out.loss).all() and not step_out.fail.any()
