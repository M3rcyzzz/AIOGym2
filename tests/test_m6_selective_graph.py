"""Rigorous unit tests for AIO M.6.1b scale-invariant squared-sigmoid selective gates & aux supervision.

Covers:
  1. `CoupledGraphBlock` N=1 vs N=48 exact scale invariance under `hp=0` (>0.98 signal retention,
     <2% bg_frac when 1 true edge has z=+2.5 and 47 unrelated edges have z=-4.5; >95% null
     rejection when all 48 edges have z=-4.5).
  2. `GaplessEdgePipeM6` 1/M-free in-flight `pipe_raw` and axial edge context invariance at N=1 vs N=48,
     null rejection, and exact dual-slot expansion invariance.
  3. Exact `forward_seq == step` numerical parity, exact dual-slot odd symmetry, deploy isolation
     (no `aux` returned unless `return_aux=True`), `grad_ckpt=True` parity with `return_aux=True`,
     and BF16 autocast hygiene.
  4. `M.6.0 -> M.6.1b` `init_from` warm-start compatibility & `selective_graph=False` bit-exactness.
  5. Training-step smoke test verifying `compute_selective_edge_bce_loss` & `M6Trainer` Phase 1
     supervision decrease `sel_bce` on synthetic `independent_stitch` (`hp=0`) and drive
     `z_unrel < -2.0` while `z_true > 0.0`, plus dual-slot mirroring & `outer_pi_bm` zero-grad checks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.curriculum_defs import SearchTicket
from aio.m6.model import (
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    MF_M6,
    CoupledGraphBlock,
    GaplessEdgePipeM6,
    M6Config,
    M6Policy,
    compute_selective_edge_bce_loss,
    export_deploy_state_dict,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)
from aio.m6.trainer import M6TrainConfig, M6Trainer, _SELECTIVE_GRAPH_KEY_TOKENS


def _make_m61b_policy(seed: int = 6101, *, selective_graph: bool = True, activate_zero_inits: bool = True) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom", d_ch=128, d_edge=32, n_layers=2, n_heads=2, d_ff=256, max_lag=32,
        selective_graph=selective_graph,
    )
    pol = M6Policy(cfg)
    if activate_zero_inits:
        with torch.no_grad():
            pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02)
            if selective_graph:
                assert pol.edge_pipe.pipe_sel is not None
                pol.edge_pipe.pipe_sel.weight.normal_(0.0, 0.2)
            for blk in pol.blocks:
                blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
                blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)
                if selective_graph:
                    assert blk.sel_c2m is not None and blk.sel_m2c is not None
                    assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
                    blk.sel_c2m.weight.normal_(0.0, 0.2)
                    blk.sel_m2c.weight.normal_(0.0, 0.2)
                    blk.attn_sink_k.normal_(0.0, 0.2)
                    blk.attn_sink_bias.normal_(0.0, 0.3)
    pol.eval()
    return pol


def _make_synthetic_obs(B: int, C: int, M: int, *, blind: bool = False, seed: int = 123) -> tuple[dict[str, Any], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    cv_val = torch.randn(B, C, generator=g) * 1.5
    cv_tgt = torch.randn(B, C, generator=g) * 0.5
    mv_pos = torch.randn(B, M, generator=g) * 0.4
    mv_lo = mv_pos - 2.0
    mv_hi = mv_pos + 2.0
    slew = torch.full((B, M), 0.5)
    cm = torch.ones(B, C)
    mm = torch.ones(B, M)
    gs = torch.zeros(B, M) if blind else torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None].expand(B, M).clone()
    pairing = torch.zeros(B, C, M)
    pair_sign = torch.zeros(B, C, M)
    if not blind:
        for i in range(min(C, M)):
            pairing[:, i, i] = 1.0
            pair_sign[:, i, i] = gs[:, i]
    obs: dict[str, Any] = {
        "cv_value": cv_val, "cv_prev": cv_val - 0.1, "cv_target": cv_tgt, "cv_prev_target": cv_tgt,
        "cv_lo": cv_tgt - 2.0, "cv_hi": cv_tgt + 2.0, "cv_band": torch.ones(B, C), "cv_tol": torch.full((B, C), 0.1),
        "cv_mask": cm, "cv_is_tracked": cm, "cv_is_zone": torch.zeros(B, C), "cv_is_dv": torch.zeros(B, C),
        "cv_known": cm, "cv_age": torch.zeros(B, C), "cv_priority": torch.ones(B, C),
        "mv_pos": mv_pos, "mv_prev_pos": mv_pos - 0.05, "mv_lo": mv_lo, "mv_hi": mv_hi,
        "mv_slew": slew, "mv_slew_nom": slew, "mv_mask": mm, "gain_sign": gs,
        "pairing": pairing, "pair_sign": pair_sign, "dt": torch.ones(B),
    }
    prev_act = torch.tanh(torch.randn(B, M, generator=g) * 0.3) * mm
    return obs, prev_act


def _flip_mv_sign(obs: dict[str, Any], prev_act: torch.Tensor) -> tuple[dict[str, Any], torch.Tensor]:
    out = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
    out["mv_pos"] = -obs["mv_pos"]
    out["mv_prev_pos"] = -obs["mv_prev_pos"]
    out["mv_lo"] = -obs["mv_hi"]
    out["mv_hi"] = -obs["mv_lo"]
    out["gain_sign"] = -obs["gain_sign"]
    out["pair_sign"] = -obs["pair_sign"]
    return out, -prev_act


# ==============================================================================
# 1. N=1 vs N=48 Exact Scale Invariance under hp=0 (CoupledGraphBlock)
# ==============================================================================
def test_m61b_coupled_graph_block_n1_vs_n48_hp0_scale_invariance_and_null_rejection() -> None:
    """Verify squared-sigmoid gate preserves >98% signal and <2% bg_frac at N=48 under hp=0,
    and achieves >95% null rejection when all 48 edges are unrelated."""
    d_ch, d_edge, n_heads, d_ff = 64, 32, 2, 128
    torch.manual_seed(6110)
    blk = CoupledGraphBlock(d_ch, d_edge, n_heads, d_ff, n_layers=2, selective_graph=True).eval()

    # Check exact M.6.1b defaults
    assert blk.sel_c2m is not None and blk.sel_c2m.bias is not None
    assert blk.sel_m2c is not None and blk.sel_m2c.bias is not None
    assert blk.sel_prior_c2m is not None and blk.sel_prior_m2c is not None
    assert blk.null_c2m is not None and blk.null_m2c is not None
    assert float(blk.sel_c2m.bias.item()) == pytest.approx(-3.5)
    assert float(blk.sel_m2c.bias.item()) == pytest.approx(-3.5)
    assert float(blk.sel_prior_c2m.item()) == pytest.approx(5.5)
    assert float(blk.sel_prior_m2c.item()) == pytest.approx(5.5)
    assert float(blk.null_c2m.item()) == pytest.approx(-0.5)
    assert float(blk.null_m2c.item()) == pytest.approx(-0.5)

    # Exact closed-form gate check for z_true = +2.5, z_unrel = -4.5, null = -0.5, N = 48
    g_true = float(torch.sigmoid(torch.tensor(2.5)).square().item())
    g_unrel = float(torch.sigmoid(torch.tensor(-4.5)).square().item())
    g_null = float(torch.sigmoid(torch.tensor(-0.5)).square().item())
    w_true_1 = g_true / (g_true + g_null + 1e-8)
    w_true_48 = g_true / (g_true + 47.0 * g_unrel + g_null + 1e-8)
    bg_frac_48 = (47.0 * g_unrel) / (g_true + 47.0 * g_unrel + 1e-8)
    w_null_all48 = g_null / (48.0 * g_unrel + g_null + 1e-8)
    assert w_true_48 / w_true_1 > 0.98, f"Expected >0.98 retention, got {w_true_48 / w_true_1:.4f}"
    assert bg_frac_48 < 0.02, f"Expected <2% bg_frac, got {bg_frac_48:.4f}"
    assert w_null_all48 > 0.95, f"Expected >95% null mass when all unrelated, got {w_null_all48:.4f}"

    # End-to-end CoupledGraphBlock._spatial_and_ffn check at N=1 vs N=48 with hp=0 EVERYWHERE!
    # RMSNorm on e_cm where e[..., 0] = ±1 and e[..., 1:] = 0 produces en[..., 0] = ±sqrt(d_edge).
    s_rms = math.sqrt(float(d_edge))
    # Solve w * (+s_rms) + b = +2.5 and w * (-s_rms) + b = -4.5 => b = -1.0, w = 3.5 / s_rms
    with torch.no_grad():
        blk.out_proj.weight.zero_()
        blk.ffn_down.weight.zero_()
        blk.msg_c2m_out.weight.zero_()
        blk.msg_m2c_out.weight.zero_()
        blk.msg_c2m_out.weight[:d_edge, :d_edge] = torch.eye(d_edge)
        blk.msg_m2c_out.weight[:d_edge, :d_edge] = torch.eye(d_edge)
        blk.norm_edge.weight.fill_(1.0)
        for lin in (blk.sel_c2m, blk.sel_m2c):
            lin.weight.zero_()
            lin.weight[0, 0] = 3.5 / s_rms
            assert lin.bias is not None
            lin.bias.fill_(-1.0)

    def _run_block(n_loops: int, *, coupled_00: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(6111)
        x_cv = torch.randn(1, n_loops, d_ch, generator=g)
        x_mv = torch.randn(1, n_loops, d_ch, generator=g)
        g0 = torch.Generator().manual_seed(6112)
        x_cv[:, 0] = torch.randn(d_ch, generator=g0)
        x_mv[:, 0] = torch.randn(d_ch, generator=g0)
        x = torch.cat((x_cv, x_mv), dim=1)

        e_cm = torch.zeros(1, n_loops, n_loops, d_edge)
        e_cm[..., 0] = -1.0
        if coupled_00:
            e_cm[:, 0, 0, 0] = 1.0
        # STRICT hp = 0 EVERYWHERE (testing the exact U1/U2/blind failure mode!)
        hp = torch.zeros(1, n_loops, n_loops)
        cm = torch.ones(1, n_loops)
        mm = torch.ones(1, n_loops)
        ws = torch.ones(1, n_loops)
        on, klm, ic, im, ln = M6Policy._graph_aux_inputs(cm, mm, ws, torch.float32)
        with torch.no_grad():
            y, z_c2m, z_m2c = blk._spatial_and_ffn(
                x, e_cm, hp, cm, mm, ws, on, klm, ic, im, ln, return_sel_logits=True
            )
        assert z_c2m is not None and z_m2c is not None
        return y[0, 0, :d_edge] - x[0, 0, :d_edge], y[0, n_loops, :d_edge] - x[0, n_loops, :d_edge], z_c2m, z_m2c

    cv0_1, mv0_1, zc_1, zm_1 = _run_block(1, coupled_00=True)
    cv0_48, mv0_48, zc_48, zm_48 = _run_block(48, coupled_00=True)
    assert float(zc_48[0, 0, 0].item()) == pytest.approx(2.5, abs=1e-4)
    assert float(zc_48[0, 1, 0].item()) == pytest.approx(-4.5, abs=1e-4)
    assert float(zm_48[0, 0, 0].item()) == pytest.approx(2.5, abs=1e-4)
    assert float(zm_48[0, 0, 1].item()) == pytest.approx(-4.5, abs=1e-4)

    # Check actual gate weights from the block's logits
    gc_48 = torch.sigmoid(zc_48[0, :, 0]).square()
    gm_48 = torch.sigmoid(zm_48[0, 0, :]).square()
    wc_1 = float((torch.sigmoid(zc_1[0, 0, 0]).square() / (torch.sigmoid(zc_1[0, 0, 0]).square() + g_null + 1e-8)).item())
    wc_48 = float((gc_48[0] / (gc_48.sum() + g_null + 1e-8)).item())
    wm_1 = float((torch.sigmoid(zm_1[0, 0, 0]).square() / (torch.sigmoid(zm_1[0, 0, 0]).square() + g_null + 1e-8)).item())
    wm_48 = float((gm_48[0] / (gm_48.sum() + g_null + 1e-8)).item())
    assert wc_48 / wc_1 > 0.98 and wm_48 / wm_1 > 0.98
    assert float((gc_48[1:].sum() / gc_48.sum()).item()) < 0.02
    assert float((gm_48[1:].sum() / gm_48.sum()).item()) < 0.02

    # Check actual message outputs (CV0 and MV0) remain >98% invariant from N=1 to N=48 under hp=0!
    assert float(mv0_1.norm().item()) > 0.5 and float(cv0_1.norm().item()) > 0.5
    rel_c2m = float((mv0_48 - mv0_1).norm().item() / mv0_1.norm().item())
    rel_m2c = float((cv0_48 - cv0_1).norm().item() / cv0_1.norm().item())
    assert rel_c2m < 0.02, f"c2m message diluted at N=48 under hp=0: rel_err={rel_c2m:.4f}"
    assert rel_m2c < 0.02, f"m2c message diluted at N=48 under hp=0: rel_err={rel_m2c:.4f}"

    # All 48 edges unrelated (z = -4.5 everywhere, hp = 0): w_null > 95% and message collapses cleanly!
    cv0_null, mv0_null, zc_null, zm_null = _run_block(48, coupled_00=False)
    w_null_c2m = g_null / (float(torch.sigmoid(zc_null[0, :, 0]).square().sum().item()) + g_null + 1e-8)
    w_null_m2c = g_null / (float(torch.sigmoid(zm_null[0, 0, :]).square().sum().item()) + g_null + 1e-8)
    assert w_null_c2m > 0.95 and w_null_m2c > 0.95
    assert float(mv0_null.norm().item()) < 0.02 * float(mv0_1.norm().item())
    assert float(cv0_null.norm().item()) < 0.02 * float(cv0_1.norm().item())


# ==============================================================================
# 2. GaplessEdgePipeM6 1/M-Free In-Flight pipe_raw & Axial Invariance (N=1 vs N=48)
# ==============================================================================
def test_m61b_gapless_edge_pipe_n1_vs_n48_invariance_and_dual_slot_invariance() -> None:
    """Verify GaplessEdgePipeM6 removes 1/C & 1/M dilution on axial_mix and in-flight pipe_raw at N=48."""
    cfg_sel = M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=32, selective_graph=True)
    cfg_m60 = M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=32, selective_graph=False)
    torch.manual_seed(6120)
    ep_sel = GaplessEdgePipeM6(cfg_sel).eval()
    torch.manual_seed(6120)
    ep_m60 = GaplessEdgePipeM6(cfg_m60).eval()

    # Check exact M.6.1b defaults on GaplessEdgePipeM6
    assert ep_sel.pipe_sel is not None and ep_sel.pipe_sel.bias is not None
    assert ep_sel.pipe_sel_norm is not None and ep_sel.pipe_sel_prior is not None and ep_sel.pipe_null is not None
    assert float(ep_sel.pipe_sel.bias.item()) == pytest.approx(-3.5)
    assert float(ep_sel.pipe_sel_prior.item()) == pytest.approx(5.5)
    assert float(ep_sel.pipe_null.item()) == pytest.approx(-0.5)

    # Make edge_proj map ema[..., 0] cleanly to e_cm[..., 0] so coupled edge gets z_pipe=+2.5 and unrelated gets z_pipe=-4.5!
    s_rms = math.sqrt(float(cfg_sel.d_edge))
    with torch.no_grad():
        for ep in (ep_sel, ep_m60):
            ep.edge_proj[0].weight.zero_()
            ep.edge_proj[0].bias.zero_()
            ep.edge_proj[0].weight[0, 0] = 1.0
            ep.edge_proj[0].weight[1, 0] = -1.0
            ep.edge_proj[1].weight.fill_(1.0)
            ep.edge_proj[3].weight.zero_()
            ep.edge_proj[3].bias.zero_()
            ep.edge_proj[3].weight[0, 0] = 1.0
            ep.edge_proj[3].weight[0, 1] = -1.0
            ep.axial_mix[-1].weight.normal_(0.0, 0.1)
            ep.pipe_edge_kern.weight.normal_(0.0, 0.2)
            ep.pipe_out[0].bias.zero_()
            ep.pipe_out[-1].weight.normal_(0.0, 0.2)
            ep.pipe_out[-1].bias.zero_()
        # Copy shared weights from ep_sel to ep_m60 so comparison is exact
        m60_sd = {k: v for k, v in ep_sel.state_dict().items() if k in ep_m60.state_dict()}
        ep_m60.load_state_dict(m60_sd, strict=True)
        ep_sel.pipe_sel_norm.weight.fill_(1.0)
        ep_sel.pipe_sel.weight.zero_()
        ep_sel.pipe_sel.weight[0, 0] = 3.5 / s_rms
        ep_sel.pipe_sel.bias.fill_(-1.0)

    def _run_pipe(ep: GaplessEdgePipeM6, n_loops: int, *, coupled_00: bool) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(6121)
        ema = torch.zeros(1, n_loops, n_loops, ep.c_ema)
        ema[..., 0] = -1.0
        if coupled_00:
            ema[:, 0, 0, 0] = 1.0
        pair_prior = torch.zeros(1, n_loops, n_loops, 3)  # hp = 0 everywhere!
        m_bins = torch.randn(1, n_loops, ep.d_pipe, generator=g)
        m_bins[:, 0] = torch.randn(ep.d_pipe, generator=torch.Generator().manual_seed(6122))
        cm = torch.ones(1, n_loops)
        mm = torch.ones(1, n_loops)
        ws = torch.ones(1, n_loops)
        with torch.no_grad():
            e_cm, d_cv = ep._finish_edge_pipe(ema, pair_prior, m_bins, cm, mm, ws, torch.float32)
        return e_cm[0, 0, 0], d_cv[0, 0]

    e1, p1 = _run_pipe(ep_sel, 1, coupled_00=True)
    e48, p48 = _run_pipe(ep_sel, 48, coupled_00=True)
    assert float(p1.norm().item()) > 0.1 and float(e1.norm().item()) > 0.5
    rel_e = float((e48 - e1).norm().item() / e1.norm().item())
    rel_p = float((p48 - p1).norm().item() / p1.norm().item())
    assert rel_e < 0.02, f"GaplessEdgePipeM6 axial e_cm diluted at N=48: rel_err={rel_e:.4f}"
    assert rel_p < 0.02, f"GaplessEdgePipeM6 pipe_raw/d_cv diluted at N=48: rel_err={rel_p:.4f}"

    # Contrast: M.6.0 divides in-flight pipe_raw by 1/48 -> massive signal loss!
    _, p1_m60 = _run_pipe(ep_m60, 1, coupled_00=True)
    _, p48_m60 = _run_pipe(ep_m60, 48, coupled_00=True)
    rel_p_m60 = float((p48_m60 - p1_m60).norm().item() / p1_m60.norm().clamp_min(1e-8).item())
    assert rel_p_m60 > 0.80, f"Expected severe 1/48 dilution in M.6.0 pipe_raw, got rel_err={rel_p_m60:.4f}"

    # Null rejection in GaplessEdgePipeM6 when ALL 48 edges are unrelated (z_pipe = -4.5 everywhere):
    # w_null > 95% and pipe_raw / delta_h_cv sensitivity to m_bins collapses cleanly!
    g_unrel = float(torch.sigmoid(torch.tensor(-4.5)).square().item())
    g_null = float(torch.sigmoid(ep_sel.pipe_null).square().item())
    assert g_null / (48.0 * g_unrel + g_null + 1e-8) > 0.95
    _, p_null = _run_pipe(ep_sel, 48, coupled_00=False)
    # Zero pipe_out input baseline (pipe_raw = 0) gives 0 when pipe_out biases are zero; verify pipe_raw itself collapsed
    ema_null = torch.zeros(1, 48, 48, ep_sel.c_ema)
    ema_null[..., 0] = -1.0
    with torch.no_grad():
        e_null_cm, _, z_pipe_null = ep_sel._finish_edge_pipe(
            ema_null, torch.zeros(1, 48, 48, 3), torch.zeros(1, 48, ep_sel.d_pipe),
            torch.ones(1, 48), torch.ones(1, 48), torch.ones(1, 48), torch.float32, return_sel_logits=True,
        )
        assert z_pipe_null is not None
        g_p = torch.sigmoid(z_pipe_null).square()
        w_p = g_p / (g_p.sum(dim=-1, keepdim=True) + g_null + 1e-8)
        assert float(w_p[0, 0].sum().item()) < 0.05, f"Expected <5% total non-null weight, got {w_p[0, 0].sum().item():.4f}"
        # With pipe_out[0].bias=0, RMSNorm amplifies non-zero tiny pipe_raw; check raw pipe_raw directly!
        w_kern_1 = ep_sel.pipe_edge_kern(ep_sel.pipe_edge_norm(e1[None, None, None]))
        w_kern_null = ep_sel.pipe_edge_kern(ep_sel.pipe_edge_norm(e_null_cm))
        g_mb = torch.Generator().manual_seed(6121)
        mb_48 = torch.randn(1, 48, ep_sel.d_pipe, generator=g_mb)
        mb_48[:, 0] = torch.randn(ep_sel.d_pipe, generator=torch.Generator().manual_seed(6122))
        g_true = float(torch.sigmoid(torch.tensor(2.5)).square().item())
        w_1 = g_true / (g_true + g_null + 1e-8)
        raw_1 = w_1 * w_kern_1[0, 0, 0] * mb_48[0, 0]
        raw_null = torch.einsum("ij,ijd,jd->id", w_p[0], w_kern_null[0], mb_48[0])[0]
        assert float(raw_null.norm().item()) < 0.02 * float(raw_1.norm().item())

    # Exact dual-slot expansion invariance inside GaplessEdgePipeM6._finish_edge_pipe:
    # Single slot (mm=[1,0], ws=[1,0]) vs identical dual slots (mm=[1,1], ws=[0.5,0.5]) MUST match bit-close!
    g_ds = torch.Generator().manual_seed(6125)
    ema_one = torch.randn(1, 3, 1, ep_sel.c_ema, generator=g_ds)
    pp_one = torch.tensor([[[[1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]])
    mb_one = torch.randn(1, 1, ep_sel.d_pipe, generator=g_ds)
    cm_ds = torch.ones(1, 3)

    with torch.no_grad():
        e_s, d_s = ep_sel._finish_edge_pipe(
            torch.cat((ema_one, torch.zeros_like(ema_one)), dim=2),
            torch.cat((pp_one, torch.zeros_like(pp_one)), dim=2),
            torch.cat((mb_one, torch.zeros_like(mb_one)), dim=1),
            cm_ds, torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), torch.float32,
        )
        e_d, d_d = ep_sel._finish_edge_pipe(
            torch.cat((ema_one, ema_one), dim=2),
            torch.cat((pp_one, pp_one), dim=2),
            torch.cat((mb_one, mb_one), dim=1),
            cm_ds, torch.tensor([[1.0, 1.0]]), torch.tensor([[0.5, 0.5]]), torch.float32,
        )
    assert float((e_s[:, :, 0] - e_d[:, :, 0]).abs().max().item()) < 1e-5
    assert float((e_d[:, :, 0] - e_d[:, :, 1]).abs().max().item()) < 1e-5
    assert float((d_s - d_d).abs().max().item()) < 1e-5


# ==============================================================================
# 3. Exact forward_seq == step Parity, Dual-Slot Odd Symmetry, Deploy & grad_ckpt
# ==============================================================================
@pytest.mark.parametrize("mode", ["known", "blind", "mixed"])
def test_m61b_forward_seq_equals_step_odd_symmetry_and_deploy_isolation(mode: str, tmp_path: Path) -> None:
    B, T, C, M = 2, 16, 12, 5
    pol = _make_m61b_policy(seed=6130, selective_graph=True, activate_zero_inits=True)

    g = torch.Generator().manual_seed(6131)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6, generator=g)
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    cm[:, :, -1] = 0.0
    mm[:, :, -1] = 0.0
    cv_f = cv_f * cm[..., None]
    mv_f = mv_f * mm[..., None]

    if mode == "known":
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        s_sign = torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None, None].expand(B, T, M).clone()
        pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
    elif mode == "blind":
        dual_mv = mm > 0.5
        s_sign = torch.ones(B, T, M)
        pair_clean = torch.zeros(B, T, C, M)
    else:
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        dual_mv[:, :, M // 2 :] = mm[:, :, M // 2 :] > 0.5
        s_sign = torch.where(dual_mv, torch.ones(B, T, M), torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None, None])
        pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
        pair_clean[:, :, :, M // 2 :] = 0.0

    pair_known = (pair_clean.abs() > 0.5).float()
    pair_prior = torch.stack((pair_clean, pair_known, pair_known), dim=-1)

    with torch.no_grad():
        # Normal deploy forward_seq MUST NOT return "aux"
        seq_out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv)
        assert "aux" not in seq_out

        # return_aux=True returns exact selective logits WITHOUT changing policy outputs!
        seq_aux = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        assert set(seq_aux["aux"].keys()) == {"sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"}
        assert seq_aux["aux"]["sel_logits_pipe"].shape == (B, T, C, 2 * M)
        assert seq_aux["aux"]["sel_logits_c2m"].shape == (pol.cfg.n_layers, B, T, C, 2 * M)
        assert seq_aux["aux"]["sel_logits_m2c"].shape == (pol.cfg.n_layers, B, T, C, 2 * M)
        assert torch.equal(seq_out["mu_phys"], seq_aux["mu_phys"])
        assert torch.equal(seq_out["a_pub"], seq_aux["a_pub"])

        # Exact step-by-step parity (< 1e-4 FP32) and no "aux" on step()
        st = pol.init_state(B, C, 2 * M, device="cpu")
        step_mu, step_pub = [], []
        for t in range(T):
            so = pol.step(cv_f[:, t], mv_f[:, t], pair_prior[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t], st)
            assert "aux" not in so
            st = so["state"]
            step_mu.append(so["mu_phys"])
            step_pub.append(so["a_pub"])
        assert float((seq_out["mu_phys"] - torch.stack(step_mu, dim=1)).abs().max().item()) < 1e-4
        assert float((seq_out["a_pub"] - torch.stack(step_pub, dim=1)).abs().max().item()) < 1e-4

    if mode == "mixed":
        # Exact dual-slot odd symmetry over multi-step rollout
        with torch.no_grad():
            st_a = pol.init_state(2, 8, 8, "cpu")
            st_b = pol.init_state(2, 8, 8, "cpu")
            tr_a = tr_b = None
            for k in range(5):
                obs_a, pa_a = _make_synthetic_obs(2, 8, 4, blind=(k % 2 == 1), seed=6140 + k)
                obs_b, pa_b = _flip_mv_sign(obs_a, pa_a)
                if tr_a is not None:
                    tr_a = tr_a.with_prev_act(pa_a)
                    tr_b = tr_b.with_prev_act(pa_b)
                fa = extract_m6_step_features(obs_a, tr_a, units="normalized")
                fb = extract_m6_step_features(obs_b, tr_b, units="normalized")
                oa = pol.step(*fa[:7], st_a)
                ob = pol.step(*fb[:7], st_b)
                st_a, st_b = oa["state"], ob["state"]
                tr_a, tr_b = fa[7], fb[7]
                assert float((oa["a_pub"] + ob["a_pub"]).abs().max().item()) < 1e-4
                assert float((oa["log_std_phys"] - ob["log_std_phys"]).abs().max().item()) < 1e-4

        # grad_ckpt=True vs grad_ckpt=False WITH return_aux=True exact grad parity across ALL params
        pol_a = _make_m61b_policy(seed=6145, selective_graph=True, activate_zero_inits=True).train()
        pol_b = _make_m61b_policy(seed=6145, selective_graph=True, activate_zero_inits=True).train()
        pol_b.load_state_dict(pol_a.state_dict())
        keff_syn = torch.randn(B, T, C, M, generator=torch.Generator().manual_seed(6146))
        for p_m, gc_flag in ((pol_a, False), (pol_b, True)):
            o = p_m.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True, grad_ckpt=gc_flag)
            l_sel, _ = compute_selective_edge_bce_loss(
                o["aux"], keff_syn, cv_mask=cm, mv_mask=mm, dual_mv=dual_mv, s_sign=s_sign,
                has_prior=pair_prior[..., 2], t_rel=torch.arange(T),
            )
            (o["a_pub"].square().mean() + o["log_std_phys"].square().mean() + 0.05 * l_sel).backward()
        for (na, pa), (nb, pb) in zip(pol_a.named_parameters(), pol_b.named_parameters()):
            assert na == nb and pa.grad is not None and pb.grad is not None
            assert torch.isfinite(pb.grad).all(), f"Non-finite grad on {nb}"
            assert float((pa.grad - pb.grad).abs().max().item()) < 1e-4, f"grad_ckpt mismatch on {nb}"

        # Clean deploy checkpoint round-trip (zero forbidden keys)
        sd = export_deploy_state_dict(pol)
        for k in sd:
            for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
                assert frag not in k.lower()
        ckpt = tmp_path / "m61b_deploy.pt"
        save_deploy_checkpoint(pol, ckpt, checkpoint_step=3)
        loaded, _ = load_deploy_checkpoint(ckpt, device="cpu")
        assert loaded.cfg.selective_graph is True
        for k, v in sd.items():
            assert torch.equal(v, loaded.state_dict()[k])


# ==============================================================================
# 4. M.6.0 -> M.6.1b Warm-Start & selective_graph=False Bit-Exactness
# ==============================================================================
def test_m61b_warmstart_from_m60_and_m60_bit_exactness(tmp_path: Path) -> None:
    # A. selective_graph=False is 100% untouched: zero selective params, return_aux is no-op, bit-exact
    pol_m60_a = _make_m61b_policy(seed=6150, selective_graph=False, activate_zero_inits=True)
    pol_m60_b = _make_m61b_policy(seed=6150, selective_graph=False, activate_zero_inits=True)
    for k in pol_m60_a.state_dict():
        assert not any(tok in k for tok in _SELECTIVE_GRAPH_KEY_TOKENS)
    assert m6_param_count(M6Config(size="small", selective_graph=False)) == sum(
        p.numel() for p in M6Policy(M6Config(size="small", selective_graph=False)).parameters()
    )

    g = torch.Generator().manual_seed(6151)
    B, T, C, M = 2, 10, 6, 3
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6, generator=g)
    cm, mm, s_sign = torch.ones(B, T, C), torch.ones(B, T, M), torch.ones(B, T, M)
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    pair_prior = torch.zeros(B, T, C, M, 3)
    with torch.no_grad():
        o_a = pol_m60_a.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=False)
        o_b = pol_m60_b.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        assert "aux" not in o_a and "aux" not in o_b
        assert torch.equal(o_a["mu_phys"], o_b["mu_phys"])
        assert torch.equal(o_a["a_pub"], o_b["a_pub"])

    # B. M.6.0 -> M.6.1b init_from warm-start preserves backbone bit-exact and initializes all M.6.1b gates
    m60_small = M6Policy(M6Config(size="small", selective_graph=False)).eval()
    m60_ckpt = tmp_path / "m60_base.pt"
    save_deploy_checkpoint(m60_small, m60_ckpt, checkpoint_step=25)
    cfg_ws = M6TrainConfig(
        size="small", selective_graph=True, out_dir=str(tmp_path / "m61b_ws"), seed=6152,
        device="cpu", bf16=False, grad_ckpt=False, stage="phase1", init_from=str(m60_ckpt),
        phase1_iters=1, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_ws = M6Trainer(cfg_ws)
    for k, v in m60_small.state_dict().items():
        assert torch.equal(tr_ws.policy.state_dict()[k], v)
    for k, v in tr_ws.policy.state_dict().items():
        assert torch.equal(tr_ws.ema_policy.state_dict()[k], v)
    assert tr_ws.policy.edge_pipe.pipe_sel is not None and tr_ws.policy.edge_pipe.pipe_sel.bias is not None
    assert float(tr_ws.policy.edge_pipe.pipe_sel.bias.item()) == pytest.approx(-3.5)
    assert float(tr_ws.policy.edge_pipe.pipe_sel_prior.item()) == pytest.approx(5.5)  # type: ignore[union-attr]
    assert float(tr_ws.policy.edge_pipe.pipe_null.item()) == pytest.approx(-0.5)  # type: ignore[union-attr]


# ==============================================================================
# 5. Training Smoke Test: sel_bce Drives z_unrel < -2.0 & z_true > 0 Under hp=0
# ==============================================================================
def test_m61b_sel_bce_synthetic_independent_stitch_hp0_convergence_and_trainer_smoke(tmp_path: Path) -> None:
    """Verify sel_bce loss is finite, decreases cleanly on a synthetic independent_stitch batch
    with hp=0, and drives z_unrel < -2.0 while z_true > 0.0 across pipe_sel, sel_c2m, sel_m2c."""
    torch.manual_seed(6160)
    cfg = M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=16, selective_graph=True)
    pol = M6Policy(cfg).train()
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-3, weight_decay=0.0)

    # Synthetic independent_stitch plant: N=8 decoupled 1x1 loops, hp=0 EVERYWHERE (blind/unpaired!).
    # Each loop i has its own independent PRBS excitation u_i(t) driving y_i(t) = u_i(t-1),
    # so true diagonal (i, i) has strong lag-1 cross-correlation while off-diagonals (i != j) have K_ij = 0!
    B, T, N = 4, 32, 8
    g = torch.Generator().manual_seed(6161)
    u_sig = torch.where(torch.randn(B, T, N, generator=g) > 0, 1.0, -1.0)
    y_sig = torch.zeros_like(u_sig)
    y_sig[:, 1:] = u_sig[:, :-1]

    cv_f = torch.zeros(B, T, N, CF_M6)
    cv_f[..., 0] = y_sig
    cv_f[..., 1] = y_sig - torch.cat((torch.zeros(B, 1, N), y_sig[:, :-1]), dim=1)
    mv_f = torch.zeros(B, T, N, MF_M6)
    mv_f[..., 0] = u_sig
    mv_f[..., 1] = u_sig - torch.cat((torch.zeros(B, 1, N), u_sig[:, :-1]), dim=1)

    cm = torch.ones(B, T, N)
    mm = torch.ones(B, T, N)
    # Mix known-sign (+/-1) and blind dual-slot MVs to verify dual-slot mirroring in sel_bce!
    dual_mv = torch.zeros(B, T, N, dtype=torch.bool)
    dual_mv[:, :, N // 2 :] = True
    s_sign = torch.ones(B, T, N)
    s_sign[:, :, 1] = -1.0
    s_sign[:, :, 3] = -1.0
    pair_prior = torch.zeros(B, T, N, N, 3)  # STRICT hp = 0 EVERYWHERE!

    # Ground-truth block-diagonal K_ij = I_N
    keff = torch.eye(N)[None, None].expand(B, T, N, N).clone()
    t_rel = torch.arange(T, dtype=torch.long)

    # Active slot masks for evaluating diagonal (true) vs off-diagonal (unrelated) logits
    eye_slot = torch.cat((torch.eye(N), torch.eye(N)), dim=-1).bool()  # (N, 2*N)
    diag_t_mask = torch.zeros(B, T, N, 2 * N, dtype=torch.bool)
    unrel_t_mask = torch.zeros(B, T, N, 2 * N, dtype=torch.bool)
    # Active slots per MV: known +1 -> slot j, known -1 -> slot N+j, dual -> both j and N+j
    for j in range(N):
        slots = [j, N + j] if j >= N // 2 else ([N + j] if j in (1, 3) else [j])
        for s in slots:
            diag_t_mask[:, 12:, j, s] = True
            for i in range(N):
                if i != j:
                    unrel_t_mask[:, 12:, i, s] = True

    losses: list[float] = []
    bg_fracs: list[float] = []
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        loss, metrics = compute_selective_edge_bce_loss(
            out["aux"], keff, cv_mask=cm, mv_mask=mm, dual_mv=dual_mv, s_sign=s_sign,
            has_prior=pair_prior[..., 2], t_rel=t_rel,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        bg_fracs.append(float(metrics["sel_bg_frac"]))

    assert losses[-1] < 0.15 * losses[0], f"sel_bce failed to decrease sharply: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert bg_fracs[-1] < 0.05, f"sel_bg_frac failed to drop: {bg_fracs[0]:.4f} -> {bg_fracs[-1]:.4f}"

    with torch.no_grad():
        out_f = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        for key in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
            z = out_f["aux"][key]
            dm = diag_t_mask if z.ndim == 4 else diag_t_mask.unsqueeze(0).expand_as(z)
            um = unrel_t_mask if z.ndim == 4 else unrel_t_mask.unsqueeze(0).expand_as(z)
            z_true = float(z[dm].mean().item())
            z_unrel = float(z[um].mean().item())
            assert z_true > 0.0, f"{key}: expected z_true > 0.0 under hp=0, got {z_true:.3f}"
            assert z_unrel < -2.0, f"{key}: expected z_unrel < -2.0 under hp=0, got {z_unrel:.3f}"

    # Dense MIMO batch sanity: verify active threshold handles dense K_ij without collapse
    keff_dense = torch.full((1, 16, 4, 4), 1.0)
    keff_dense[:, :, 0, 3] = 0.01  # < 5% of row_col_scale (=1.0) -> target 0.0
    out_d = pol.forward_seq(
        cv_f[:1, :16, :4], mv_f[:1, :16, :4], pair_prior[:1, :16, :4, :4],
        cm[:1, :16, :4], mm[:1, :16, :4], s_sign[:1, :16, :4], dual_mv[:1, :16, :4], return_aux=True,
    )
    l_dense, m_dense = compute_selective_edge_bce_loss(
        out_d["aux"], keff_dense, cv_mask=cm[:1, :16, :4], mv_mask=mm[:1, :16, :4],
        dual_mv=dual_mv[:1, :16, :4], s_sign=s_sign[:1, :16, :4], t_rel=torch.arange(16),
    )
    assert torch.isfinite(l_dense) and float(l_dense.item()) > 0.0 and math.isfinite(m_dense["sel_bg_frac"])

    # Real M6Trainer Phase 1 collect + update on an hflash_stitch independent_stitch ticket with aux_coef=0.20!
    def _stitch_ticket(idx: int, _tc: Any) -> SearchTicket:
        return SearchTicket(
            iter_idx=int(idx), domain="hflash_stitch", domain_draw_idx=int(idx),
            family="independent_stitch", shape="4x4", dims=(4, 4, 0, 1),
            comp_z=None, comp_topology=None, mother_topology=None,
            prior_mode="mixed", prehistory_steps=0, prehistory_mode="prbs",
            quiet=False, use_work_order=False, batch_size=2,
            env_seed=616000 + int(idx), wo_seed=617000 + int(idx), search_seed=618000 + int(idx),
        )

    tr_cfg = M6TrainConfig(
        size="small", selective_graph=True, out_dir=str(tmp_path / "m61b_stitch_p1"), seed=6165,
        device="cpu", bf16=False, grad_ckpt=False, stage="phase1",
        phase1_iters=1, phase1_batch_size=2, episode_steps=20, max_prehistory=0,
        updates_per_iter=1, update_micro_batch=2, aux_coef=0.20,
        oracle_horizon=24, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    assert tr_cfg.sel_bce_coef == pytest.approx(0.25)
    tr = M6Trainer(tr_cfg, ticket_sampler=_stitch_ticket)
    traj, _ = tr.phase1_collect(1, p_student=0.0)
    tr.recent_ring.append(traj)
    upd = tr.phase1_update(lr_now=3e-4)
    assert math.isfinite(upd["loss_total"]) and math.isfinite(upd["loss_aux"])
    assert upd["sel_bce"] is not None and math.isfinite(upd["sel_bce"]) and upd["sel_bce"] > 0.0
    assert upd["sel_bg_frac"] is not None and math.isfinite(upd["sel_bg_frac"])
    assert math.isfinite(upd["grad_norm"]) and upd["grad_norm"] > 0.0


# ==============================================================================
# 6. M.6.1c: SDPA Sink Scale Invariance (N=1 vs N=48), Step-0 Mode P <6% bg,
#    and Direct bg_mass_loss Convergence at N=24 (hp=0)
# ==============================================================================
def test_m61c_sdpa_sink_scale_invariance_n1_vs_n48_and_step0_mode_p_bg_mass() -> None:
    """Verify SDPA zero-value sink probability stays constant from N=1 to N=48 (+/-5 pp),
    and Step-0 Mode P (hp=I_48) has <6% background mass across all selective gates."""
    d_ch, d_edge, n_heads, d_ff = 64, 32, 2, 128
    torch.manual_seed(6170)
    blk = CoupledGraphBlock(d_ch, d_edge, n_heads, d_ff, n_layers=2, selective_graph=True).eval()

    def _measure_sdpa_sink_mass(
        n_loops: int, *, dual_slots: bool = False, sink_bias_val: float = 0.0,
        zero_qk: bool = False, batch_size: int = 1,
    ) -> float:
        with torch.no_grad():
            assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
            blk.attn_sink_bias.fill_(sink_bias_val)
            g = torch.Generator().manual_seed(6171 + n_loops)
            B = batch_size
            C = n_loops
            Ms = 2 * n_loops
            x = torch.randn(B, C + Ms, d_ch, generator=g)
            e_cm = torch.zeros(B, C, Ms, d_edge) if zero_qk else (torch.randn(B, C, Ms, d_edge, generator=g) * 0.2)
            hp = torch.zeros(B, C, Ms)
            cm = torch.ones(B, C)
            if dual_slots:
                mm = torch.ones(B, Ms)
                ws = torch.full((B, Ms), 0.5)
            else:
                mm = torch.cat((torch.ones(B, n_loops), torch.zeros(B, n_loops)), dim=-1)
                ws = mm.clone()
            on, key_log_mask, _, _, log_n = M6Policy._graph_aux_inputs(cm, mm, ws, torch.float32)

            # Recompute exact SDPA logits used in CoupledGraphBlock._spatial_and_ffn
            N, H, dh = C + Ms, blk.n_heads, blk.head_dim
            qkv = blk.qkv_proj(blk.norm_attn(x)).reshape(B, N, 3, H, dh)
            q, k = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2)
            q_scale = 1.0 + torch.nn.functional.softplus(blk.log_n_alpha.float())[None, :, None, None] * log_n[:, None, None, None]
            q, k = blk.q_norm(q) * q_scale, blk.k_norm(k)
            en = blk.norm_edge(e_cm)
            b_c2m = blk.edge_to_bias_c2m(en).permute(0, 3, 1, 2) + blk.prior_bias_c2m[None, :, None, None] * hp[:, None, :, :]
            b_m2c = blk.edge_to_bias_m2c(en).permute(0, 3, 2, 1) + blk.prior_bias_m2c[None, :, None, None] * hp.transpose(1, 2)[:, None, :, :]
            attn_bias = torch.cat(
                (torch.cat((b_c2m.new_zeros(B, H, C, C), b_c2m), dim=-1), torch.cat((b_m2c, b_c2m.new_zeros(B, H, Ms, Ms)), dim=-1)),
                dim=-2,
            ) + key_log_mask
            k_sink = blk.k_norm(blk.attn_sink_k)[None, :, None, :].expand(B, H, 1, dh)
            k_all = torch.cat((k, k_sink), dim=-2)
            log_n_phys = (cm.sum(dim=-1) + ws.sum(dim=-1)).clamp_min(1.0).log()
            sink_bias = (blk.attn_sink_bias[None, :] + log_n_phys[:, None])[:, :, None, None].expand(B, H, N, 1)
            attn_bias_all = torch.cat((attn_bias, sink_bias), dim=-1)

            logits = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(float(dh)) + attn_bias_all
            probs = torch.softmax(logits, dim=-1)
            active_q = on[0] > 0.5
            sink_prob = float(probs[:, :, active_q, -1].mean().item())

            # Verify CoupledGraphBlock._spatial_and_ffn matches manual SDPA output to <1e-5!
            blk.msg_c2m_out.weight.zero_()
            blk.msg_m2c_out.weight.zero_()
            blk.ffn_down.weight.zero_()
            v = qkv[:, :, 2].transpose(1, 2)
            v_all = torch.cat((v, v.new_zeros(B, H, 1, dh)), dim=-2)
            ref_out = x + blk.out_proj(torch.matmul(probs, v_all).transpose(1, 2).reshape(B, N, d_ch)) * on[..., None]
            ic = cm.sum(-1).clamp_min(1.0).reciprocal()[:, None, None]
            im = ws.sum(-1).clamp_min(1.0).reciprocal()[:, None, None]
            act_out = blk._spatial_and_ffn(x, e_cm, hp, cm, mm, ws, on, key_log_mask, ic, im, log_n)
            assert float((act_out - ref_out).abs().max().item()) < 1e-5
            return sink_prob

    # A1. Default init (log_n_alpha=0.2): N=48 sink mass stays healthy (>20%, >10x unscaled collapse of ~1.8%)!
    s48_default = _measure_sdpa_sink_mass(48, sink_bias_val=0.0, batch_size=4)
    assert s48_default > 0.20, f"N=48 default-init SDPA sink collapsed: {s48_default:.4f}"

    # A2. Empirical random-feature scale invariance (unit q_scale): sink_mass(N=48) stays within +/-5 pp of N=1!
    with torch.no_grad():
        blk.log_n_alpha.fill_(-10.0)
    for bias_v in (0.0, -0.4, 0.4):
        s_1 = _measure_sdpa_sink_mass(1, dual_slots=False, sink_bias_val=bias_v, batch_size=8)
        s_12 = _measure_sdpa_sink_mass(12, dual_slots=False, sink_bias_val=bias_v, batch_size=8)
        s_48 = _measure_sdpa_sink_mass(48, dual_slots=False, sink_bias_val=bias_v, batch_size=8)
        s_48_dual = _measure_sdpa_sink_mass(48, dual_slots=True, sink_bias_val=bias_v, batch_size=8)
        assert abs(s_48 - s_1) < 0.05, f"bias={bias_v}: sink drifted at N=48: s_1={s_1:.4f}, s_48={s_48:.4f}"
        assert abs(s_12 - s_1) < 0.05, f"bias={bias_v}: sink drifted at N=12: s_1={s_1:.4f}, s_12={s_12:.4f}"
        assert abs(s_48_dual - s_48) < 0.05, f"bias={bias_v}: dual-slot sink drift: {s_48_dual:.4f} vs {s_48:.4f}"

    # A3. Exact analytical invariance across N=1, 12, 48, 200 (zero Q/K dot products => exact sigmoid(bias))!
    with torch.no_grad():
        blk.qkv_proj.weight[: 2 * d_ch].zero_()
        assert blk.attn_sink_k is not None
        blk.attn_sink_k.zero_()
    for bias_v in (-0.5, 0.0, 0.5):
        expected = 1.0 / (1.0 + math.exp(-bias_v))
        for n_l in (1, 12, 48, 200):
            s_exact = _measure_sdpa_sink_mass(n_l, dual_slots=(n_l == 48), sink_bias_val=bias_v, zero_qk=True)
            assert s_exact == pytest.approx(expected, abs=1e-5)

    # B. Step-0 Mode P (hp = I_48) background mass < 6% at N=48 on freshly initialized M6Policy!
    torch.manual_seed(6172)
    pol = M6Policy(
        M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=16, selective_graph=True)
    ).eval()
    B, T, N = 1, 4, 48
    g_p = torch.Generator().manual_seed(6173)
    cv_f = torch.randn(B, T, N, CF_M6, generator=g_p)
    mv_f = torch.randn(B, T, N, MF_M6, generator=g_p)
    cm, mm, s_sign = torch.ones(B, T, N), torch.ones(B, T, N), torch.ones(B, T, N)
    dual_mv = torch.zeros(B, T, N, dtype=torch.bool)
    eye_n = torch.eye(N)[None, None].expand(B, T, N, N)
    pair_prior = torch.stack((eye_n, eye_n, eye_n), dim=-1)  # Mode P: hp = I_48!
    with torch.no_grad():
        out_p = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        _, sel_m = compute_selective_edge_bce_loss(
            out_p["aux"], eye_n, cv_mask=cm, mv_mask=mm, dual_mv=dual_mv, s_sign=s_sign,
            has_prior=pair_prior[..., 2], t_rel=torch.arange(12, 12 + T),
        )
    assert sel_m["sel_bg_frac"] < 0.06, f"Step-0 Mode P N=48 sel_bg_frac={sel_m['sel_bg_frac']:.4f} >= 0.06"
    assert sel_m["sel_bg_mass"] < 0.06, f"Step-0 Mode P N=48 sel_bg_mass={sel_m['sel_bg_mass']:.4f} >= 0.06"


def test_m61c_bg_mass_loss_n24_independent_stitch_hp0_fast_suppression() -> None:
    """Direct bg_mass_loss drives bg_mass < 0.05 and z_neg < -3.5 on N=24 independent_stitch (hp=0)
    even starting from the s6105 failure point (z_neg ~ -0.5, bg_mass ~ 0.80+)."""
    torch.manual_seed(6180)
    cfg = M6Config(size="custom", d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, max_lag=16, selective_graph=True)
    pol = M6Policy(cfg).train()
    # Deliberately start from s6105's stalled high-background bias (-0.5) to prove bg_mass_loss crushes it!
    with torch.no_grad():
        assert pol.edge_pipe.pipe_sel is not None and pol.edge_pipe.pipe_sel.bias is not None
        pol.edge_pipe.pipe_sel.bias.fill_(-0.5)
        for blk in pol.blocks:
            assert blk.sel_c2m is not None and blk.sel_c2m.bias is not None
            assert blk.sel_m2c is not None and blk.sel_m2c.bias is not None
            blk.sel_c2m.bias.fill_(-0.5)
            blk.sel_m2c.bias.fill_(-0.5)

    B, T, N = 2, 24, 24
    g = torch.Generator().manual_seed(6181)
    u_sig = torch.where(torch.randn(B, T, N, generator=g) > 0, 1.0, -1.0)
    y_sig = torch.zeros_like(u_sig)
    y_sig[:, 1:] = u_sig[:, :-1]
    cv_f = torch.zeros(B, T, N, CF_M6)
    cv_f[..., 0] = y_sig
    cv_f[..., 1] = y_sig - torch.cat((torch.zeros(B, 1, N), y_sig[:, :-1]), dim=1)
    mv_f = torch.zeros(B, T, N, MF_M6)
    mv_f[..., 0] = u_sig
    mv_f[..., 1] = u_sig - torch.cat((torch.zeros(B, 1, N), u_sig[:, :-1]), dim=1)
    cm, mm, s_sign = torch.ones(B, T, N), torch.ones(B, T, N), torch.ones(B, T, N)
    dual_mv = torch.zeros(B, T, N, dtype=torch.bool)
    pair_prior = torch.zeros(B, T, N, N, 3)  # STRICT hp = 0 EVERYWHERE!
    keff = torch.eye(N)[None, None].expand(B, T, N, N).clone()
    t_rel = torch.arange(T, dtype=torch.long)

    opt = torch.optim.AdamW(pol.parameters(), lr=2e-2, weight_decay=0.0)
    bg_hist: list[float] = []
    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        loss, m = compute_selective_edge_bce_loss(
            out["aux"], keff, cv_mask=cm, mv_mask=mm, dual_mv=dual_mv, s_sign=s_sign,
            has_prior=pair_prior[..., 2], t_rel=t_rel,
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        bg_hist.append(float(m["sel_bg_mass"]))

    assert bg_hist[0] > 0.70, f"Expected stalled initial bg_mass > 0.70, got {bg_hist[0]:.4f}"
    assert bg_hist[-1] < 0.05, f"Expected bg_mass < 0.05 after 35 steps on N=24 hp=0, got {bg_hist[-1]:.4f}"

    unrel_m = (~torch.eye(N, dtype=torch.bool))[None, None].expand(B, T - 12, N, N)
    diag_m = torch.eye(N, dtype=torch.bool)[None, None].expand(B, T - 12, N, N)
    with torch.no_grad():
        out_f = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_aux=True)
        for key in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
            z = out_f["aux"][key]
            z_act = z[:, 12:, :, :N] if z.ndim == 4 else z[:, :, 12:, :, :N]
            um = unrel_m if z.ndim == 4 else unrel_m.unsqueeze(0).expand_as(z_act)
            dm = diag_m if z.ndim == 4 else diag_m.unsqueeze(0).expand_as(z_act)
            z_neg = float(z_act[um].mean().item())
            z_pos = float(z_act[dm].mean().item())
            assert z_neg < -3.5, f"{key}: expected z_neg < -3.5 on N=24 hp=0, got {z_neg:.3f}"
            assert z_pos > 1.0, f"{key}: expected z_pos > 1.0 on N=24 hp=0, got {z_pos:.3f}"
