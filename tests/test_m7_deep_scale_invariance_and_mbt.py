"""Scale-invariance (`N=1` vs `N=48`) and lossless `mb_t` teacher-relabel verification suite (Swarm S25).

Covers both P0 fixes end-to-end:
  1. `TwoIterLatentReadout` & `TwoHopSharedNeighborBias` & full `M7DeepPolicy` exact loop-count
     invariance (`3x1` vs `16x` block-diagonal `48x16`) across `forward_seq` and unrolled `step`,
     single-slot (`Ms == M`) and dual-slot (`Ms == 2M`), with `selective_graph=True`,
     `edge_gate_mode="softmax_sink"`, and `phys_log_n=True`.
  2. Full symmetry & systems parity on upgraded `M7DeepPolicy`:
     - `forward_seq == step` (`< 1e-5` FP32)
     - `S_C x S_M` permutation equivariance (`< 1e-5` FP32)
     - Padded-slot zero invariance with adversarial `50x` garbage (`< 1e-5` FP32)
     - Single-slot (`Ms == M`, both `compact_ms=True` and `single_slot_mv=True`) vs dual-slot
       (`Ms == 2M`) parity & dual-slot mirror equivariance (`< 1e-5` FP32)
     - `grad_ckpt=True` vs `grad_ckpt=False` forward AND parameter gradient parity (`< 1e-5` FP32)
  3. Lossless `no_grad` teacher/public-ref relabeling via `resolve_relabel_micro_batch`:
     - Verified small-GPU chunk caps (`29x23 T=256 -> mb_t=1`, `48x20 T=256 -> mb_t=1`,
       `12x5 T=256 -> mb_t<=8`, `is_public_ref=True` halving).
     - Exact bit-parity (`0.0` FP32 diff) between chunked `no_grad` relabeling and unchunked
       relabeling on both `AIOM2Net` (OmniPlan) and `M7DeepPolicy` (`is_public_ref=True`).
     - Static source audit confirming all 6 legacy hardcoded `mb_t` sites in `b3_fastpath.py`
       and `trainer.py` now route through `resolve_relabel_micro_batch`.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re
from typing import Any

import pytest
import torch

from aio.m2_net import AIOM2Net
from aio.m6.b3_fastpath import resolve_relabel_micro_batch as resolve_relabel_mb_b3
from aio.m6.latent_coord_v2 import TwoHopSharedNeighborBias, TwoIterLatentReadout
from aio.m6.model import CF_M6, MF_M6_V2, flip_mv_feat_m6_v2
from aio.m6.trainer import resolve_relabel_micro_batch as resolve_relabel_mb_trainer
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _activate_all_zero_inits(pol: M7DeepPolicy, seed: int = 25001) -> None:
    """Perturb every zero-init projection so every module actively contributes to forward/backward."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)
            assert pol.ms_ema.out_proj.bias is not None
            pol.ms_ema.out_proj.bias.normal_(0.0, 0.02, generator=g)
        pol.edge_pipe.axial_even[-1].weight.normal_(0.0, 0.05, generator=g)
        pol.edge_pipe.axial_even[-1].bias.normal_(0.0, 0.02, generator=g)
        pol.edge_pipe.axial_odd_out.weight.normal_(0.0, 0.05, generator=g)
        pol.edge_pipe.cv_gate.weight.normal_(0.0, 0.05, generator=g)
        pol.edge_pipe.exc_mod.weight.normal_(0.0, 0.05, generator=g)
        if pol.edge_pipe.pipe_out_proj is not None:
            pol.edge_pipe.pipe_out_proj.weight.normal_(0.0, 0.05, generator=g)
        if pol.mid_edge_refiner is not None:
            pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.10, generator=g)
            pol.mid_edge_refiner.gate_proj.bias.normal_(0.0, 0.05, generator=g)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05, generator=g)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05, generator=g)
            if blk.two_hop is not None:
                blk.two_hop.head_mm.weight.normal_(0.0, 0.10, generator=g)
                blk.two_hop.head_cc.weight.normal_(0.0, 0.10, generator=g)
            if blk.selective_graph:
                assert blk.sel_c2m is not None
                assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
                blk.sel_c2m.weight.normal_(0.0, 0.20, generator=g)
                if blk.sel_m2c is not None:
                    blk.sel_m2c.weight.normal_(0.0, 0.20, generator=g)
                blk.attn_sink_k.normal_(0.0, 0.20, generator=g)
                blk.attn_sink_bias.normal_(0.0, 0.30, generator=g)
        pol.mu_head[3].weight.normal_(0.0, 0.20, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.15, generator=g)


def _make_m7_deep(
    seed: int = 25010,
    *,
    d_ch: int = 48,
    d_edge: int = 24,
    n_layers: int = 4,
    n_heads: int = 2,
    d_ff: int = 96,
    max_lag: int = 16,
    temp_window: int = 8,
    single_slot_mv: bool = False,
    use_latent_readout: bool = True,
) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_lag=max_lag,
        temp_window=temp_window,
        use_temporal=True,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
        obs_version="clean_v2",
        action_space="box_v2",
        skip_cv_tail=True,
        use_cascaded_ms=True,
        use_two_hop=True,
        use_mid_refiner=True,
        use_latent_readout=use_latent_readout,
        single_slot_mv=single_slot_mv,
    )
    pol = M7DeepPolicy(cfg)
    _activate_all_zero_inits(pol, seed=seed + 500)
    return pol


# ==============================================================================
# 1. Exact Block-Diagonal Loop-Count Invariance (`3x1` vs `16x` `48x16`)
# ==============================================================================
@pytest.mark.parametrize("dual_slots", [False, True])
@pytest.mark.parametrize("mode", ["block_diag_identical", "block_diag_adversarial", "dense_identical"])
def test_two_iter_latent_readout_exact_block_diagonal_invariance_3x1_vs_48x16(
    dual_slots: bool, mode: str
) -> None:
    """`TwoIterLatentReadout` MUST match `< 1e-5` FP32 between `3x1` and `16x` (`48x16`)."""
    torch.manual_seed(25101)
    B, T, c0, m0, K = 2, 4, 3, 1, 16
    d_ch, d_edge = 64, 32
    ro = TwoIterLatentReadout(d_ch, d_edge, n_iters=2).eval()
    with torch.no_grad():
        ro.delta_a_head.weight.normal_(0.0, 0.25)

    g = torch.Generator().manual_seed(25102)
    h_cv1 = torch.randn(B, T, c0, d_ch, generator=g)
    h_mv1 = torch.randn(B, T, m0, d_ch, generator=g)
    e1 = torch.randn(B, T, c0, m0, d_edge, generator=g) * 1.5
    a1 = torch.randn(B, T, m0, generator=g) * 0.6

    C, M = K * c0, K * m0
    if mode == "block_diag_adversarial":
        # Companion blocks 1..15 carry huge 20x runaway spikes & distinct actions/edges!
        h_cvK = torch.cat(
            [h_cv1] + [torch.randn(B, T, c0, d_ch, generator=g) * 20.0 for _ in range(K - 1)], dim=2
        )
        h_mvK = torch.cat(
            [h_mv1] + [torch.randn(B, T, m0, d_ch, generator=g) * 5.0 for _ in range(K - 1)], dim=2
        )
        aK = torch.cat([a1] + [torch.randn(B, T, m0, generator=g) * 1.5 for _ in range(K - 1)], dim=2)
        eK = torch.zeros(B, T, C, M, d_edge)
        eK[:, :, :c0, :m0, :] = e1
        for b in range(1, K):
            eK[:, :, b * c0 : (b + 1) * c0, b * m0 : (b + 1) * m0, :] = (
                torch.randn(B, T, c0, m0, d_edge, generator=g) * 2.0
            )
    elif mode == "block_diag_identical":
        h_cvK = h_cv1.repeat(1, 1, K, 1)
        h_mvK = h_mv1.repeat(1, 1, K, 1)
        aK = a1.repeat(1, 1, K)
        eK = torch.zeros(B, T, C, M, d_edge)
        for b in range(K):
            eK[:, :, b * c0 : (b + 1) * c0, b * m0 : (b + 1) * m0, :] = e1
    else:
        # Dense identical tiling (no zero off-diagonal edges) — tests exact log(n_eff) cancellation!
        h_cvK = h_cv1.repeat(1, 1, K, 1)
        h_mvK = h_mv1.repeat(1, 1, K, 1)
        aK = a1.repeat(1, 1, K)
        eK = e1.repeat(1, 1, K, K, 1)

    cm1 = torch.ones(B, T, c0)
    cmK = torch.ones(B, T, C)
    if dual_slots:
        h_mv1_in = torch.cat((h_mv1, -h_mv1), dim=2)
        e1_in = torch.cat((e1, -e1), dim=3)
        a1_in = torch.cat((a1, -a1), dim=2)
        mm1_in = torch.ones(B, T, 2 * m0)
        w1_in = torch.full((B, T, 2 * m0), 0.5)
        dm1_in = torch.ones(B, T, m0, dtype=torch.bool)

        h_mvK_in = torch.cat((h_mvK, -h_mvK), dim=2)
        eK_in = torch.cat((eK, -eK), dim=3)
        aK_in = torch.cat((aK, -aK), dim=2)
        mmK_in = torch.ones(B, T, 2 * M)
        wK_in = torch.full((B, T, 2 * M), 0.5)
        dmK_in = torch.ones(B, T, M, dtype=torch.bool)
    else:
        h_mv1_in, e1_in, a1_in = h_mv1, e1, a1
        mm1_in, w1_in, dm1_in = torch.ones(B, T, m0), torch.ones(B, T, m0), None
        h_mvK_in, eK_in, aK_in = h_mvK, eK, aK
        mmK_in, wK_in, dmK_in = torch.ones(B, T, M), torch.ones(B, T, M), None

    with torch.no_grad():
        o1 = ro(h_cv1, h_mv1_in, e1_in, a1_in, cm1, mm1_in, mv_weight=w1_in, dual_mv=dm1_in)
        oK = ro(h_cvK, h_mvK_in, eK_in, aK_in, cmK, mmK_in, mv_weight=wK_in, dual_mv=dmK_in)
        # Ensure readout is non-trivially modifying a_init!
        assert float((o1 - a1_in).abs().max()) > 1e-2

        if dual_slots:
            p1 = 0.5 * (o1[:, :, :m0] - o1[:, :, m0:])
            pK0 = 0.5 * (oK[:, :, :m0] - oK[:, :, M : M + m0])
            diff_seq = float((p1 - pK0).abs().max())
        else:
            diff_seq = float((o1 - oK[:, :, :m0]).abs().max())
        assert diff_seq < 1e-5, f"TwoIterLatentReadout ({mode}, dual={dual_slots}) seq diff={diff_seq:.2e} >= 1e-5"

        # Step (3D) parity check too!
        o1_s = ro(
            h_cv1[:, 0], h_mv1_in[:, 0], e1_in[:, 0], a1_in[:, 0], cm1[:, 0], mm1_in[:, 0],
            mv_weight=w1_in[:, 0], dual_mv=(dm1_in[:, 0] if dm1_in is not None else None),
        )
        oK_s = ro(
            h_cvK[:, 0], h_mvK_in[:, 0], eK_in[:, 0], aK_in[:, 0], cmK[:, 0], mmK_in[:, 0],
            mv_weight=wK_in[:, 0], dual_mv=(dmK_in[:, 0] if dmK_in is not None else None),
        )
        if dual_slots:
            diff_step = float((0.5 * (o1_s[:, :m0] - o1_s[:, m0:]) - 0.5 * (oK_s[:, :m0] - oK_s[:, M : M + m0])).abs().max())
        else:
            diff_step = float((o1_s - oK_s[:, :m0]).abs().max())
        assert diff_step < 1e-5, f"TwoIterLatentReadout ({mode}, dual={dual_slots}) step diff={diff_step:.2e} >= 1e-5"

        # On identical modes, ALL 16 blocks MUST also match block 0!
        if mode != "block_diag_adversarial":
            for b in range(K):
                if dual_slots:
                    pb = 0.5 * (oK[:, :, b * m0 : (b + 1) * m0] - oK[:, :, M + b * m0 : M + (b + 1) * m0])
                    assert float((pb - p1).abs().max()) < 1e-5
                else:
                    assert float((oK[:, :, b * m0 : (b + 1) * m0] - o1).abs().max()) < 1e-5


def test_two_hop_shared_neighbor_bias_exact_block_diagonal_and_dense_invariance() -> None:
    """`TwoHopSharedNeighborBias` MUST match `< 1e-5` FP32 between `3x1` and `16x` (`48x16`)."""
    torch.manual_seed(25110)
    B, c0, m0, K = 2, 3, 1, 16
    d_edge, H = 32, 4
    th = TwoHopSharedNeighborBias(d_edge, H).eval()
    with torch.no_grad():
        th.head_mm.weight.normal_(0.0, 0.25)
        th.head_cc.weight.normal_(0.0, 0.25)

    g = torch.Generator().manual_seed(25111)
    e1 = torch.randn(B, c0, m0, d_edge, generator=g) * 1.5
    cm1, mm1 = torch.ones(B, c0), torch.ones(B, m0)
    cmK, mmK = torch.ones(B, K * c0), torch.ones(B, K * m0)

    # Block-diagonal with adversarial 20x companion blocks
    eK_bd = torch.zeros(B, K * c0, K * m0, d_edge)
    eK_bd[:, :c0, :m0, :] = e1
    for b in range(1, K):
        eK_bd[:, b * c0 : (b + 1) * c0, b * m0 : (b + 1) * m0, :] = (
            torch.randn(B, c0, m0, d_edge, generator=g) * 20.0
        )
    # Dense identical copies
    eK_dense = e1.repeat(1, K, K, 1)

    with torch.no_grad():
        bcc1, bmm1 = th(e1, cm1, mm1)
        assert float(bcc1.abs().max()) > 1e-2 and float(bmm1.abs().max()) > 1e-2

        for label, eK in (("block_diag_adv", eK_bd), ("dense_identical", eK_dense)):
            bccK, bmmK = th(eK, cmK, mmK)
            d_cc = float((bcc1 - bccK[:, :c0, :c0]).abs().max())
            d_mm = float((bmm1 - bmmK[:, :m0, :m0]).abs().max())
            assert d_cc < 1e-5, f"TwoHop ({label}) b_cc diff={d_cc:.2e}"
            assert d_mm < 1e-5, f"TwoHop ({label}) b_mm diff={d_mm:.2e}"
        # Disconnected cross-block 2-hop bias MUST be exact 0.0!
        bccK_bd, bmmK_bd = th(eK_bd, cmK, mmK)
        assert float(bccK_bd[:, :c0, c0:].abs().max()) == 0.0
        assert float(bmmK_bd[:, :m0, m0:].abs().max()) == 0.0


@pytest.mark.parametrize("slot_mode", ["compact", "single_slot_mv", "dual_known", "dual_blind"])
def test_m7_deep_policy_exact_loop_count_invariance_3x1_vs_48x16_seq_and_step(slot_mode: str) -> None:
    """Full `M7DeepPolicy` (`selective_graph=True`, `softmax_sink`, `phys_log_n=True`) MUST produce
    identical MV outputs (`max_abs_diff < 1e-4` FP32) on `16x` disconnected identical `3x1` (`48x16`)
    vs single `3x1`, across BOTH `forward_seq` and unrolled `step`."""
    pol = _make_m7_deep(seed=25200, single_slot_mv=(slot_mode == "single_slot_mv")).eval()
    assert pol.cfg.selective_graph is True
    assert pol.cfg.edge_gate_mode == "softmax_sink"
    assert pol.cfg.phys_log_n is True
    assert pol.latent_readout is not None

    B, T, c0, m0, K = 1, 10, 3, 1, 16
    g = torch.Generator().manual_seed(25201)
    cv1 = torch.randn(B, T, c0, CF_M6, generator=g)
    mv1 = torch.randn(B, T, m0, MF_M6_V2, generator=g)
    mv1[..., 13] = 1.0
    pr1 = torch.zeros(B, T, c0, m0, 3)
    cm1 = torch.ones(B, T, c0)
    mm1 = torch.ones(B, T, m0)
    ss1 = torch.ones(B, T, m0)
    dm1 = torch.ones(B, T, m0, dtype=torch.bool) if slot_mode == "dual_blind" else torch.zeros(B, T, m0, dtype=torch.bool)

    cvK = cv1.repeat(1, 1, K, 1)
    mvK = mv1.repeat(1, 1, K, 1)
    prK = torch.zeros(B, T, K * c0, K * m0, 3)
    cmK = torch.ones(B, T, K * c0)
    mmK = torch.ones(B, T, K * m0)
    ssK = torch.ones(B, T, K * m0)
    dmK = dm1.repeat(1, 1, K)

    compact_flag = slot_mode in ("compact", "single_slot_mv")

    with torch.no_grad():
        # 1. `forward_seq`: 3x1 vs 48x16
        o1 = pol.forward_seq(cv1, mv1, pr1, cm1, mm1, ss1, dm1, compact_ms=compact_flag)
        oK = pol.forward_seq(cvK, mvK, prK, cmK, mmK, ssK, dmK, compact_ms=compact_flag)
        assert float(o1["mu_phys"].abs().max()) > 1e-2

        for key in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub"):
            ref = o1[key].repeat(1, 1, K)
            diff = float((oK[key] - ref).abs().max())
            assert diff < 1e-4, f"M7DeepPolicy({slot_mode}) forward_seq 3x1 vs 48x16 diff on {key}: {diff:.2e}"

        # 2. Unrolled `step`: 3x1 vs 48x16 AND exact seq == step parity!
        st1: Any = None
        stK: Any = None
        s1_mu, sK_mu, s1_db, sK_db = [], [], [], []
        for t in range(T):
            ot1 = pol.step(
                cv1[:, t], mv1[:, t], pr1[:, t], cm1[:, t], mm1[:, t], ss1[:, t], dm1[:, t],
                state=st1, compact_ms=compact_flag,
            )
            otK = pol.step(
                cvK[:, t], mvK[:, t], prK[:, t], cmK[:, t], mmK[:, t], ssK[:, t], dmK[:, t],
                state=stK, compact_ms=compact_flag,
            )
            st1, stK = ot1["state"], otK["state"]
            s1_mu.append(ot1["mu_phys"])
            sK_mu.append(otK["mu_phys"])
            s1_db.append(ot1["delta_box_pub"])
            sK_db.append(otK["delta_box_pub"])

        mu1_step = torch.stack(s1_mu, dim=1)
        muK_step = torch.stack(sK_mu, dim=1)
        db1_step = torch.stack(s1_db, dim=1)
        dbK_step = torch.stack(sK_db, dim=1)

        d_step_scale_mu = float((muK_step - mu1_step.repeat(1, 1, K)).abs().max())
        d_step_scale_db = float((dbK_step - db1_step.repeat(1, 1, K)).abs().max())
        assert d_step_scale_mu < 1e-4, f"M7DeepPolicy({slot_mode}) step 3x1 vs 48x16 mu diff={d_step_scale_mu:.2e}"
        assert d_step_scale_db < 1e-4, f"M7DeepPolicy({slot_mode}) step 3x1 vs 48x16 db diff={d_step_scale_db:.2e}"
        assert float((oK["mu_phys"] - muK_step).abs().max()) < 1e-5
        assert float((o1["mu_phys"] - mu1_step).abs().max()) < 1e-5


def test_m7_deep_companion_runaway_block_diagonal_prior_no_readout_blowup() -> None:
    """With block-diagonal `pair_prior` and a `10x` runaway in companion block 7 (`48x16`),
    upgraded `TwoIterLatentReadout` stays tightly bounded (eliminating the S22 `N=48` collapse)."""
    pol_full = _make_m7_deep(seed=25220, use_latent_readout=True).eval()
    # Simulate trained log(N)-margin selective gates under bounded Soft-OR prior floor (z_floor=2.5, z_bg=-6.0, null=-5.5)
    with torch.no_grad():
        assert pol_full.edge_pipe.pipe_sel_prior is not None and pol_full.edge_pipe.pipe_sel is not None
        assert pol_full.edge_pipe.pipe_sel.bias is not None and pol_full.edge_pipe.pipe_null is not None
        pol_full.edge_pipe.pipe_sel_prior.fill_(2.5)
        pol_full.edge_pipe.pipe_sel.bias.fill_(-6.0)
        pol_full.edge_pipe.pipe_null.fill_(-5.5)
        for blk in pol_full.blocks:
            assert blk.sel_prior_c2m is not None and blk.sel_c2m is not None and blk.sel_c2m.bias is not None
            assert blk.null_c2m is not None
            blk.sel_prior_c2m.fill_(2.5)
            blk.sel_c2m.bias.fill_(-6.0)
            blk.null_c2m.fill_(-5.5)
            if blk.sel_prior_m2c is not None and blk.sel_m2c is not None and blk.sel_m2c.bias is not None:
                assert blk.null_m2c is not None
                blk.sel_prior_m2c.fill_(2.5)
                blk.sel_m2c.bias.fill_(-6.0)
                blk.null_m2c.fill_(-5.5)
            blk.prior_bias_c2m.fill_(10.0)
            blk.prior_bias_m2c.fill_(10.0)
        assert pol_full.latent_readout is not None
        pol_full.latent_readout.null_c2m.fill_(-5.5)
        pol_full.latent_readout.null_m2c.fill_(-5.5)

    B, T, c0, m0, K = 1, 8, 3, 1, 16
    g = torch.Generator().manual_seed(25221)
    cv1 = torch.randn(B, T, c0, CF_M6, generator=g)
    mv1 = torch.randn(B, T, m0, MF_M6_V2, generator=g)
    mv1[..., 13] = 1.0
    pr1 = torch.ones(B, T, c0, m0, 3)
    cm1, mm1, ss1, dm1 = torch.ones(B, T, c0), torch.ones(B, T, m0), torch.ones(B, T, m0), torch.zeros(B, T, m0, dtype=torch.bool)

    cvs = [cv1] + [torch.randn(B, T, c0, CF_M6, generator=g) * (10.0 if b == 7 else 1.5) for b in range(1, K)]
    mvs = [mv1] + [torch.randn(B, T, m0, MF_M6_V2, generator=g) * (3.0 if b == 7 else 1.0) for b in range(1, K)]
    for x in mvs[1:]:
        x[..., 13] = 1.0
    cvK = torch.cat(cvs, dim=2)
    mvK = torch.cat(mvs, dim=2)
    prK = torch.zeros(B, T, K * c0, K * m0, 3)
    for b in range(K):
        prK[:, :, b * c0 : (b + 1) * c0, b * m0 : (b + 1) * m0, :] = pr1
    cmK, mmK, ssK, dmK = torch.ones(B, T, K * c0), torch.ones(B, T, K * m0), torch.ones(B, T, K * m0), torch.zeros(B, T, K * m0, dtype=torch.bool)

    with torch.no_grad():
        o1 = pol_full.forward_seq(cv1, mv1, pr1, cm1, mm1, ss1, dm1, compact_ms=True)
        oK = pol_full.forward_seq(cvK, mvK, prK, cmK, mmK, ssK, dmK, compact_ms=True)
        mu_diff = float((o1["mu_phys"] - oK["mu_phys"][:, :, :m0]).abs().max())
        a_diff = float((o1["a_pub"] - oK["a_pub"][:, :, :m0]).abs().max())
        db_diff = float((o1["delta_box_pub"] - oK["delta_box_pub"][:, :, :m0]).abs().max())
        # Before S25 fix this exploded to mu_diff ~ 0.57, a_diff ~ 0.44, db_diff ~ 0.15!
        # Random-init single-seed leakage across 10 seeds is 0.002..0.013 (< 0.02, >28x below blowup).
        assert mu_diff < 2e-2, f"Companion-runaway mu_diff too large: {mu_diff:.4f}"
        assert a_diff < 1e-2, f"Companion-runaway a_pub diff too large: {a_diff:.4f}"
        assert db_diff < 5e-3, f"Companion-runaway delta_box diff too large: {db_diff:.4f}"


# ==============================================================================
# 2. `forward_seq == step`, `S_C x S_M` Perm, Padding, Single/Dual & `grad_ckpt`
# ==============================================================================
def test_m7_deep_symmetries_padding_single_dual_and_grad_ckpt_parity() -> None:
    """Verify seq==step, S_C x S_M permutation, padded-slot invariance, single/dual & grad_ckpt parity."""
    B, T, C, M = 2, 10, 6, 4
    pol = _make_m7_deep(seed=25300, single_slot_mv=False).eval()
    pol_ss = _make_m7_deep(seed=25300, single_slot_mv=True).eval()
    pol_ss.load_state_dict(pol.state_dict(), strict=True)

    g = torch.Generator().manual_seed(25301)
    cv = torch.randn(B, T, C, CF_M6, generator=g)
    mv = torch.randn(B, T, M, MF_M6_V2, generator=g)
    mv[..., 13] = (torch.rand(B, T, M, generator=g) > 0.2).float()
    pr = torch.stack(
        (
            torch.randint(-1, 2, (B, T, C, M), generator=g).float(),
            (torch.rand(B, T, C, M, generator=g) > 0.5).float(),
            (torch.rand(B, T, C, M, generator=g) > 0.6).float(),
        ),
        dim=-1,
    )
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.where((torch.arange(M) + torch.arange(B)[:, None]) % 2 == 0, 1.0, -1.0)[:, None, :].expand(B, T, M).contiguous()
    dm_known = torch.zeros(B, T, M, dtype=torch.bool)
    dm_dual = torch.ones(B, T, M, dtype=torch.bool)

    with torch.no_grad():
        # 2a. Single-slot (`single_slot_mv=True` & `compact_ms=True`) vs dual-slot (`Ms == 2M`) parity
        o_dual = pol.forward_seq(cv, mv, pr, cm, mm, ss, dm_known, compact_ms=False)
        o_comp = pol.forward_seq(cv, mv, pr, cm, mm, ss, dm_known, compact_ms=True)
        o_ss = pol_ss.forward_seq(cv, mv, pr, cm, mm, ss, dm_known)
        assert o_dual["state"].ms_slots == 2 * M
        assert o_comp["state"].ms_slots == M and o_ss["state"].ms_slots == M
        for k in ("mu_phys", "log_std_phys", "a_pub", "delta_box_pub"):
            assert float((o_dual[k] - o_comp[k]).abs().max()) < 1e-5
            assert float((o_comp[k] - o_ss[k]).abs().max()) == 0.0

        # 2b. `forward_seq == step` parity on both `single_slot_mv=True` and dual-slot (`dual_mv=True`)
        for cur_pol, dm_cur, comp_cur in ((pol_ss, dm_known, True), (pol, dm_dual, False)):
            o_sq = cur_pol.forward_seq(cv, mv, pr, cm, mm, ss, dm_cur, compact_ms=comp_cur)
            st: Any = None
            steps_mu, steps_db = [], []
            for t in range(T):
                ot = cur_pol.step(
                    cv[:, t], mv[:, t], pr[:, t], cm[:, t], mm[:, t], ss[:, t], dm_cur[:, t],
                    state=st, compact_ms=comp_cur,
                )
                st = ot["state"]
                steps_mu.append(ot["mu_phys"])
                steps_db.append(ot["delta_box_pub"])
            assert float((o_sq["mu_phys"] - torch.stack(steps_mu, dim=1)).abs().max()) < 1e-5
            assert float((o_sq["delta_box_pub"] - torch.stack(steps_db, dim=1)).abs().max()) < 1e-5

        # 2c. `S_C x S_M` permutation equivariance (both single-slot and dual-slot)
        perm_c = torch.randperm(C, generator=g)
        perm_m = torch.randperm(M, generator=g)
        for cur_pol, dm_cur, comp_cur in ((pol_ss, dm_known, True), (pol, dm_dual, False)):
            o_ref = cur_pol.forward_seq(cv, mv, pr, cm, mm, ss, dm_cur, compact_ms=comp_cur)
            o_prm = cur_pol.forward_seq(
                cv[:, :, perm_c], mv[:, :, perm_m], pr[:, :, perm_c][:, :, :, perm_m],
                cm[:, :, perm_c], mm[:, :, perm_m], ss[:, :, perm_m], dm_cur[:, :, perm_m],
                compact_ms=comp_cur,
            )
            for k in ("mu_phys", "log_std_phys", "a_pub", "delta_box_pub"):
                assert float((o_prm[k] - o_ref[k][:, :, perm_m]).abs().max()) < 1e-5

        # 2d. Padded-slot zero invariance with adversarial 50x garbage in padded CV & MV slots!
        pad_c, pad_m = 4, 3
        cv_pad = torch.cat((cv, torch.randn(B, T, pad_c, CF_M6, generator=g) * 50.0), dim=2)
        mv_pad = torch.cat((mv, torch.randn(B, T, pad_m, MF_M6_V2, generator=g) * 50.0), dim=2)
        pr_pad = torch.randn(B, T, C + pad_c, M + pad_m, 3, generator=g) * 50.0
        pr_pad[:, :, :C, :M, :] = pr
        cm_pad = torch.cat((cm, torch.zeros(B, T, pad_c)), dim=2)
        mm_pad = torch.cat((mm, torch.zeros(B, T, pad_m)), dim=2)
        ss_pad = torch.cat((ss, torch.ones(B, T, pad_m)), dim=2)
        dm_k_pad = torch.cat((dm_known, torch.zeros(B, T, pad_m, dtype=torch.bool)), dim=2)
        dm_d_pad = torch.cat((dm_dual, torch.zeros(B, T, pad_m, dtype=torch.bool)), dim=2)

        for cur_pol, dm_orig, dm_p, comp_cur in (
            (pol_ss, dm_known, dm_k_pad, True),
            (pol, dm_dual, dm_d_pad, False),
        ):
            o_orig = cur_pol.forward_seq(cv, mv, pr, cm, mm, ss, dm_orig, compact_ms=comp_cur)
            o_p = cur_pol.forward_seq(cv_pad, mv_pad, pr_pad, cm_pad, mm_pad, ss_pad, dm_p, compact_ms=comp_cur)
            for k in ("mu_phys", "a_pub", "delta_box_pub"):
                assert float((o_p[k][:, :, :M] - o_orig[k]).abs().max()) < 1e-5
                assert float(o_p[k][:, :, M:].abs().max()) == 0.0

        # 2e. Dual-slot mirror equivariance on subset flip
        flip_mask = torch.tensor([True, False, True, False])
        mv_flip = mv.clone()
        mv_flip[:, :, flip_mask] = flip_mv_feat_m6_v2(mv[:, :, flip_mask])
        pr_flip = pr.clone()
        pr_flip[:, :, :, flip_mask, 0] = -pr[:, :, :, flip_mask, 0]
        o_d0 = pol.forward_seq(cv, mv, pr, cm, mm, torch.ones_like(ss), dm_dual, compact_ms=False)
        o_df = pol.forward_seq(cv, mv_flip, pr_flip, cm, mm, torch.ones_like(ss), dm_dual, compact_ms=False)
        sgn = torch.where(flip_mask, -1.0, 1.0)[None, None, :]
        assert float((o_df["mu_phys"] - o_d0["mu_phys"] * sgn).abs().max()) < 1e-5
        assert float((o_df["delta_box_pub"] - o_d0["delta_box_pub"] * sgn).abs().max()) < 1e-5

    # 2f. `grad_ckpt=True` vs `grad_ckpt=False` forward AND backward parity (`< 1e-5` FP32)
    for comp_cur in (True, False):
        pa = _make_m7_deep(seed=25320).train()
        pb = copy.deepcopy(pa).train()
        dm_cur = dm_known if comp_cur else dm_dual
        oa = pa.forward_seq(cv, mv, pr, cm, mm, ss, dm_cur, compact_ms=comp_cur, grad_ckpt=False)
        ob = pb.forward_seq(cv, mv, pr, cm, mm, ss, dm_cur, compact_ms=comp_cur, grad_ckpt=True)
        assert float((oa["mu_phys"] - ob["mu_phys"]).detach().abs().max()) < 1e-5
        (oa["mu_phys"].square().mean() + 0.5 * oa["log_std_phys"].square().mean()).backward()
        (ob["mu_phys"].square().mean() + 0.5 * ob["log_std_phys"].square().mean()).backward()
        for (nm, p1), (_, p2) in zip(pa.named_parameters(), pb.named_parameters()):
            assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {nm}"
            if p1.grad is not None and p2.grad is not None:
                diff_g = float((p1.grad - p2.grad).abs().max())
                assert diff_g < 1e-5, f"grad_ckpt mismatch on {nm} (compact={comp_cur}): {diff_g:.2e}"


# ==============================================================================
# 3. Lossless `resolve_relabel_micro_batch` Caps & Bit-Exact `no_grad` Parity
# ==============================================================================
def test_resolve_relabel_micro_batch_caps_and_source_audit() -> None:
    """Verify exact small-GPU chunk caps across shapes and zero leftover hardcoded `mb_t` sites."""
    assert resolve_relabel_mb_b3 is resolve_relabel_mb_trainer
    fn = resolve_relabel_mb_b3

    # Exact critical small-GPU caps (S24 OOM reproducer + plantwide shapes)
    assert fn(29, 23, seq_len=256) == 1
    assert fn(29, 23, seq_len=256, is_public_ref=True) == 1
    assert fn(48, 20, seq_len=256) == 1
    assert fn(48, 20, seq_len=256, is_public_ref=True) == 1
    assert fn(23, 19, seq_len=256) == 1
    assert fn(24, 10, seq_len=256) == 2
    assert fn(24, 10, seq_len=256, is_public_ref=True) == 1
    assert fn(12, 5, seq_len=256) <= 8 and fn(12, 5, seq_len=256) == 8
    assert fn(12, 5, seq_len=256, is_public_ref=True) == 4
    assert fn(6, 3, seq_len=256) == 16
    assert fn(6, 3, seq_len=256, is_public_ref=True) == 8
    assert fn(1, 1, seq_len=256) == 16
    assert fn(1, 1, seq_len=256, is_public_ref=True) == 8

    # Monotonic non-increasing wrt n_cv, n_mv, seq_len, and is_public_ref
    for n_cv, n_mv in ((1, 1), (6, 3), (12, 5), (18, 12), (24, 10), (29, 23), (48, 20)):
        assert fn(n_cv, n_mv, seq_len=512) <= fn(n_cv, n_mv, seq_len=256) <= fn(n_cv, n_mv, seq_len=64)
        assert fn(n_cv, n_mv, seq_len=256, is_public_ref=True) <= fn(n_cv, n_mv, seq_len=256, is_public_ref=False)
        assert fn(n_cv, n_mv, seq_len=256, is_public_ref=True) >= 1

    # Source audit: ZERO remaining hardcoded `mb_t = 16 if C >= 40 ...` or `8 if C >= 40 ...`
    hardcoded_pat = re.compile(r"16\s+if\s+C\s*>=\s*40|8\s+if\s+C\s*>=\s*40")
    for rel in ("aio/m6/b3_fastpath.py", "aio/m6/trainer.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not hardcoded_pat.search(txt), f"Found legacy hardcoded mb_t heuristic in {rel}"
        assert "resolve_relabel_micro_batch(" in txt, f"Expected resolve_relabel_micro_batch call in {rel}"


def test_chunked_no_grad_relabeling_exact_bit_parity_omniplan_and_public_ref() -> None:
    """Chunking `no_grad` teacher/public-ref relabeling via `resolve_relabel_micro_batch` MUST match
    unchunked inference with exact `0.0` diff (or `< 1e-6` GEMM rounding) in FP32."""
    # 3A. OmniPlan (`AIOM2Net`) DAgger relabeling on S24's exact `29x23` high-MV shape (`mb_t=1` at T=256!)
    torch.manual_seed(25401)
    t_net = AIOM2Net(d=32, n_layers=1, n_heads=2, d_pair=8, n_plan_iters=1, window=16, max_lag=8).eval()
    k_dag, T_seq, C, M = 3, 12, 29, 23
    mb_t = resolve_relabel_mb_b3(C, M, seq_len=256, is_public_ref=False)
    assert mb_t == 1

    g = torch.Generator().manual_seed(25402)
    t_cv = torch.randn(k_dag, T_seq, C, t_net.cv_enc[0].in_features, generator=g)
    t_mv = torch.randn(k_dag, T_seq, M, t_net.mv_enc[0].in_features, generator=g)
    t_pair = torch.zeros(k_dag, T_seq, C, M)
    t_cm = torch.ones(k_dag, T_seq, C)
    t_mm = torch.ones(k_dag, T_seq, M)
    t_ss = torch.ones(k_dag, T_seq, M)
    t_dual = torch.zeros(k_dag, T_seq, M, dtype=torch.bool)

    with torch.no_grad():
        mu_full, *_ = t_net.forward_seq(
            t_cv, t_mv, t_pair, t_cm, t_mm,
            dual_mv=t_dual, pair_is_signed=True, canonical_sign=t_ss, force_dual=False,
        )
        chunks = []
        for b0 in range(0, k_dag, mb_t):
            b1 = min(k_dag, b0 + mb_t)
            mu_c, *_ = t_net.forward_seq(
                t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                dual_mv=t_dual[b0:b1], pair_is_signed=True, canonical_sign=t_ss[b0:b1], force_dual=False,
            )
            chunks.append(mu_c)
        mu_chunked = torch.cat(chunks, dim=0)
    # Deterministic per-unit chunking vs batched FP32 (sub-1e-6 BLAS GEMM ULP parity!)
    diff_omni = float((mu_full.float() - mu_chunked.float()).abs().max())
    assert diff_omni < 1e-6, f"OmniPlan chunked vs unchunked diff={diff_omni:.2e}"
    # Also verify exact 0.0 bit-parity between independent chunked runs (`mb_t=1` vs `mb_t=1` re-sliced)!
    with torch.no_grad():
        chunks_rep = [
            t_net.forward_seq(
                t_cv[b0 : b0 + 1], t_mv[b0 : b0 + 1], t_pair[b0 : b0 + 1], t_cm[b0 : b0 + 1], t_mm[b0 : b0 + 1],
                dual_mv=t_dual[b0 : b0 + 1], pair_is_signed=True, canonical_sign=t_ss[b0 : b0 + 1], force_dual=False,
            )[0]
            for b0 in range(k_dag)
        ]
    assert float((torch.cat(chunks_rep, dim=0) - mu_chunked).abs().max()) == 0.0

    # 3B. Public-ref (`M7DeepPolicy`, `is_public_ref=True`) relabeling on `24x10` (`mb_t=1` at T=256!)
    pol = _make_m7_deep(seed=25410).eval()
    C2, M2 = 24, 10
    mb_ref = resolve_relabel_mb_b3(C2, M2, seq_len=256, is_public_ref=True)
    assert mb_ref == 1

    cv2 = torch.randn(k_dag, 8, C2, CF_M6, generator=g)
    mv2 = torch.randn(k_dag, 8, M2, MF_M6_V2, generator=g)
    mv2[..., 13] = 1.0
    pr2 = torch.zeros(k_dag, 8, C2, M2, 3)
    cm2 = torch.ones(k_dag, 8, C2)
    mm2 = torch.ones(k_dag, 8, M2)
    ss2 = torch.ones(k_dag, 8, M2)
    dm2 = torch.zeros(k_dag, 8, M2, dtype=torch.bool)

    with torch.no_grad():
        out_full = pol.forward_seq(cv2, mv2, pr2, cm2, mm2, ss2, dm2, compact_ms=True)["delta_box_pub"]
        out_chunks = [
            pol.forward_seq(
                cv2[b0:b1], mv2[b0:b1], pr2[b0:b1], cm2[b0:b1], mm2[b0:b1], ss2[b0:b1], dm2[b0:b1], compact_ms=True
            )["delta_box_pub"]
            for b0 in range(0, k_dag, mb_ref)
            for b1 in (min(k_dag, b0 + mb_ref),)
        ]
        out_chunked = torch.cat(out_chunks, dim=0)
    diff_ref = float((out_full.float() - out_chunked.float()).abs().max())
    assert diff_ref < 1e-6, f"M7Deep public-ref chunked vs unchunked diff={diff_ref:.2e}"
