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
"""
from __future__ import annotations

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
    GENERALIZED_PRIOR_MODES,
    SubBlockSpec,
    apply_generalized_prior_mask,
    build_continuous_mixed_scale_batch,
    sample_continuous_mixed_scale_spec,
    sample_prior_disclosure_mask,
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
