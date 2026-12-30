"""Comprehensive verification suite for `BiCausalNormEdgePipe` & `BiCausalEdgePipeBridge` (M.6.4 / M.7).

Covers all five required verification pillars:
  1. Exact `forward_seq == step` bit-parity (`< 1e-5` FP32) over `T=80` with random non-trivial inputs,
     masks, `confirm_mask`, `excitation_u`, and mid-sequence per-row `reset_rows`, across `(1x1, 12x5, 24x10)`,
     both `Ms=M` (`compact_ms`) and `Ms=2*M`, `selective_graph` (`softmax_sink`/`sigmoid_sq`), `inplace_state`,
     wraparound (`T=160 > max_lag=128`), and `BiCausalEdgePipeBridge` (including exact `0.0` Step-0 warm-start).
  2. Exact per-channel & global mirror-equivariance (`CV` sign flip, `MV` sign flip, joint flip -> `< 1e-5`
     odd/even invariant outputs on `e_cm = [e_odd, e_even]`, `delta_h_cv`, `z_pipe`, and correlations)
     plus `S_C x S_Ms` permutation / `dual_mv` slot-swap equivariance.
  3. Long dead-time (`tau_d = 24, 36, 48`) FOPDT + RHP inverse-response & closed-loop incumbent PI + AR(1)
     (`T=96`) causal-inversion verification: >85-90% sign separability (vs raw `1/width` baseline collapse),
     Haar dipole energy recovery on RHP without bin-mean self-cancellation, and reverse-lag (`0..4`) closed-loop
     vs open-loop separation.
  4. Anti-amnesia quiet-plant verification: 20 ticks of excitation followed by 450 quiet ticks (`du = 0`),
     retaining `> 95%` (`> 98%`) of belief magnitude vs `< 1%` (`0.14%`) for unconditional `0.985^450` decay,
     plus `confirm_mask = 0` stale-readback protection.
  5. Finite gradients (zero NaN/Inf) under `backward()` across FP32, autocast BF16, and pure BF16 (including
     exact-zero inputs), AST + runtime verification of zero `.item()` calls in hot path, zero forbidden
     deploy key fragments, and parameter-budget check on flagship `d_edge=320`.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m6.edge_pipe_v2 import (
    DEFAULT_REV_LAGS,
    BiCausalEdgePipeBridge,
    BiCausalEdgePipeState,
    BiCausalNormEdgePipe,
    build_haar_lag_basis,
    compute_raw_bicausal_corr_seq,
)
from aio.m6.model import FORBIDDEN_DEPLOY_KEY_FRAGMENTS, GaplessEdgePipeM6, M6Config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pipe(
    *,
    d_ch: int = 48,
    d_edge: int = 32,
    mf_dim: int = 20,
    max_lag: int = 64,
    selective_graph: bool = True,
    edge_gate_mode: str = "softmax_sink",
    seed: int = 17,
    activate_zero_inits: bool = True,
) -> BiCausalNormEdgePipe:
    torch.manual_seed(seed)
    pipe = BiCausalNormEdgePipe(
        d_ch=d_ch,
        d_edge=d_edge,
        mf_dim=mf_dim,
        k_per_bin=4,
        k_rev=2,
        k_pipe=4,
        max_lag=max_lag,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
    )
    if activate_zero_inits:
        with torch.no_grad():
            pipe.axial_even[-1].weight.normal_(0.0, 0.05)
            pipe.axial_even[-1].bias.normal_(0.0, 0.02)
            pipe.axial_odd_out.weight.normal_(0.0, 0.05)
            pipe.cv_gate.weight.normal_(0.0, 0.05)
            pipe.exc_mod.weight.normal_(0.0, 0.05)
            if pipe.pipe_out_proj is not None:
                pipe.pipe_out_proj.weight.normal_(0.0, 0.05)
    pipe.eval()
    return pipe


def _make_random_inputs(
    B: int,
    T: int,
    C: int,
    Ms: int,
    *,
    d_ch: int,
    mf_dim: int = 20,
    seed: int = 101,
    sparse_masks: bool = True,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h_cv = torch.randn(B, T, C, d_ch, generator=g, dtype=torch.float32)
    dh_cv = torch.randn(B, T, C, d_ch, generator=g, dtype=torch.float32) * 0.5
    h_mv = torch.randn(B, T, Ms, d_ch, generator=g, dtype=torch.float32)
    dh_mv = torch.randn(B, T, Ms, d_ch, generator=g, dtype=torch.float32) * 0.5
    mv_feat = torch.randn(B, T, Ms, mf_dim, generator=g, dtype=torch.float32)

    cv_mask = torch.ones(B, T, C, dtype=torch.float32)
    mm_slot = torch.ones(B, T, Ms, dtype=torch.float32)
    if sparse_masks:
        if C > 1:
            cv_mask[:, :, -1] = 0.0
        if Ms > 1:
            mm_slot[:, :, -1] = 0.0
        # Add realistic temporary masked ticks inside the sequence
        if T >= 20:
            cv_mask[0, 10:14, 0] = 0.0
            mm_slot[0, 15:18, 0] = 0.0

    w_slot = mm_slot * (0.5 if Ms >= 2 else 1.0)
    pair_clean = torch.randint(-1, 2, (B, T, C, Ms), generator=g).float() * cv_mask[..., :, None] * mm_slot[..., None, :]
    pair_known = (pair_clean.abs() > 0.5).float()
    has_prior = ((pair_clean.abs() > 0.5) | (torch.rand(B, T, C, Ms, generator=g) > 0.7)).float() * cv_mask[..., :, None] * mm_slot[..., None, :]
    pair_prior = torch.stack((pair_clean, pair_known, has_prior), dim=-1)

    confirm_mask = (torch.rand(B, T, Ms, generator=g) > 0.15).float() * mm_slot
    excitation_u = (torch.randn(B, T, Ms, generator=g) * 0.35) * mm_slot

    h_cv = h_cv * cv_mask[..., None]
    dh_cv = dh_cv * cv_mask[..., None]
    h_mv = h_mv * mm_slot[..., None]
    dh_mv = dh_mv * mm_slot[..., None]
    mv_feat = mv_feat * mm_slot[..., None]

    return {
        "h_cv": h_cv.to(dtype),
        "dh_cv": dh_cv.to(dtype),
        "h_mv": h_mv.to(dtype),
        "dh_mv": dh_mv.to(dtype),
        "mv_feat": mv_feat.to(dtype),
        "pair_prior": pair_prior.to(dtype),
        "cv_mask": cv_mask.to(dtype),
        "mm_slot": mm_slot.to(dtype),
        "w_slot": w_slot.to(dtype),
        "confirm_mask": confirm_mask.to(dtype),
        "excitation_u": excitation_u.to(dtype),
    }


# ==============================================================================
# 0. Orthonormal Haar Lag Basis & Parameter Budget Verification
# ==============================================================================
def test_haar_lag_basis_exact_orthonormality_and_rhp_energy_recovery() -> None:
    """Verify `B^T B == I`, box-mean excitation weights sum to 1, and RHP energy recovery on wide bins."""
    pipe = BiCausalNormEdgePipe(d_ch=64, d_edge=32, max_lag=128)
    assert pipe.n_bins == 15
    assert pipe.n_haar == 10  # bins b05..b14 (width >= 4)
    assert pipe.n_fwd_taps == 25
    assert pipe.rev_lags == DEFAULT_REV_LAGS

    B_mat, E_mat, haar_idx = build_haar_lag_basis(pipe.lag_bins, pipe.max_lag, haar_min_width=4)
    gram = B_mat.T @ B_mat
    err_ortho = float((gram - torch.eye(pipe.n_fwd_taps)).abs().max().item())
    assert err_ortho < 1e-6, f"Haar basis not orthonormal: max |B^T B - I| = {err_ortho:.2e}"
    assert float((E_mat.sum(dim=0) - 1.0).abs().max().item()) < 1e-6
    assert (E_mat >= 0.0).all()

    # Exact RHP inverse-response impulse (Swarm O §2.1): negative kick followed by positive recovery
    m = torch.arange(129, dtype=torch.float32)
    sr = 1.0 - 2.2 * torch.exp(-m / 10.0) + 1.2 * torch.exp(-m / 2.5)
    h_imp = sr[1:] - sr[:-1]  # h_imp[0] = -0.18626 at lag tau_d
    for tau_d, bi in ((36, 9), (48, 10)):
        h_lag = torch.zeros(128, dtype=torch.float32)
        h_lag[tau_d - 1 :] = h_imp[: 128 - (tau_d - 1)]
        proj = h_lag @ B_mat  # (25,)
        haar_col = pipe.n_bins + haar_idx.index(bi)
        box_energy = float(proj[bi].abs().item())
        haar_energy = float(proj[haar_col].abs().item())
        # Wide-bin box average cancels >90% while Haar dipole recovers >10x energy with clean polarity!
        assert haar_energy > 10.0 * box_energy, (
            f"tau_d={tau_d}: expected Haar > 10x cancelled box, got haar={haar_energy:.5f} vs box={box_energy:.5f}"
        )


def test_flagship_parameter_budget_and_deploy_cleanliness() -> None:
    """Verify lean parameter budget on flagship (`d_edge=320`) and zero forbidden deploy key fragments."""
    cfg = M6Config(size="flagship", obs_version="clean_v2", action_space="box_v2", selective_graph=True)
    with torch.device("meta"):
        p_old = sum(p.numel() for p in GaplessEdgePipeM6(cfg).parameters())
        pipe = BiCausalNormEdgePipe(cfg)
        p_new = sum(p.numel() for p in pipe.parameters())
        bridge = BiCausalEdgePipeBridge(cfg)
        p_br = sum(p.numel() for p in bridge.parameters())

    delta = p_new - p_old
    assert delta < 400_000, f"BiCausalNormEdgePipe delta vs Gapless too large: {delta:,}"
    assert 200_000 <= p_br <= 450_000, f"BiCausalEdgePipeBridge flagship params out of ~0.35M budget: {p_br:,}"

    for mod in (pipe, bridge):
        for name in list(mod.state_dict().keys()):
            low = name.lower()
            for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
                assert frag not in low, f"Forbidden deploy key fragment {frag!r} found in {name!r}"


# ==============================================================================
# 1. Exact `forward_seq == step` Parity (`< 1e-5` FP32)
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(1, 1), (12, 5), (24, 10)])
@pytest.mark.parametrize("ms_mult", [1, 2])
def test_forward_seq_equals_step_parity_over_t80_with_masks_and_resets(
    shape_cm: tuple[int, int], ms_mult: int
) -> None:
    """Exact `< 1e-5` FP32 parity across `T=80`, `Ms=M` & `Ms=2*M`, `(1x1, 12x5, 24x10)`, and mid-run resets."""
    C, M = shape_cm
    Ms = M * ms_mult
    B, T = 2, 80
    pipe = _make_pipe(
        d_ch=32,
        d_edge=24,
        max_lag=64,
        selective_graph=(ms_mult == 2),
        edge_gate_mode="softmax_sink",
        seed=31 + C + Ms,
    )
    inp = _make_random_inputs(B, T, C, Ms, d_ch=32, seed=200 + C * 13 + Ms)

    with torch.no_grad():
        e_seq, d_seq, st_seq, z_seq, corr_seq = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            state=None,
            confirm_mask=inp["confirm_mask"],
            excitation_u=inp["excitation_u"],
            return_sel_logits=True,
            return_corr=True,
        )
        assert e_seq.shape == (B, T, C, Ms, pipe.d_edge)
        assert d_seq.shape == (B, T, C, pipe.d_ch)

        st = pipe.init_state(B, C, Ms, "cpu")
        e_steps, d_steps, z_steps, rf_steps, rr_steps = [], [], [], [], []
        for t in range(T):
            e_t, d_t, st, z_t, corr_t = pipe.step(
                inp["h_cv"][:, t], inp["dh_cv"][:, t], inp["h_mv"][:, t], inp["dh_mv"][:, t],
                inp["mv_feat"][:, t], inp["pair_prior"][:, t], inp["cv_mask"][:, t],
                inp["mm_slot"][:, t], inp["w_slot"][:, t],
                state=st,
                confirm_mask=inp["confirm_mask"][:, t],
                excitation_u=inp["excitation_u"][:, t],
                return_sel_logits=True,
                return_corr=True,
            )
            e_steps.append(e_t)
            d_steps.append(d_t)
            if z_t is not None:
                z_steps.append(z_t)
            rf_steps.append(corr_t["rho_fwd_slow"])
            rr_steps.append(corr_t["rho_rev_slow"])

        diff_e = float((e_seq - torch.stack(e_steps, dim=1)).abs().max().item())
        diff_d = float((d_seq - torch.stack(d_steps, dim=1)).abs().max().item())
        diff_rf = float((corr_seq["rho_fwd_slow"] - torch.stack(rf_steps, dim=1)).abs().max().item())
        diff_rr = float((corr_seq["rho_rev_slow"] - torch.stack(rr_steps, dim=1)).abs().max().item())
        assert max(diff_e, diff_d, diff_rf, diff_rr) < 1e-5, (
            f"seq==step mismatch ({C}x{M}, Ms={Ms}): e={diff_e:.2e}, d={diff_d:.2e}, rf={diff_rf:.2e}, rr={diff_rr:.2e}"
        )
        if z_seq is not None:
            diff_z = float((z_seq - torch.stack(z_steps, dim=1)).abs().max().item())
            assert diff_z < 1e-5, f"z_pipe seq==step mismatch: {diff_z:.2e}"

        # Chunked continuation + partial per-row reset parity (`row 0` reset at t=40, `row 1` intact)
        t_split = 40
        _, _, st_mid = pipe.forward_seq(
            inp["h_cv"][:, :t_split], inp["dh_cv"][:, :t_split], inp["h_mv"][:, :t_split], inp["dh_mv"][:, :t_split],
            inp["mv_feat"][:, :t_split], inp["pair_prior"][:, :t_split], inp["cv_mask"][:, :t_split],
            inp["mm_slot"][:, :t_split], inp["w_slot"][:, :t_split],
            confirm_mask=inp["confirm_mask"][:, :t_split],
            excitation_u=inp["excitation_u"][:, :t_split],
        )
        st_rst = st_mid.reset_rows(torch.tensor([True, False]))
        assert float(st_rst.fwd_num_s[0].abs().max().item()) == 0.0
        assert torch.equal(st_rst.fwd_num_s[1], st_mid.fwd_num_s[1])

        e_seq2, d_seq2, _ = pipe.forward_seq(
            inp["h_cv"][:, t_split:], inp["dh_cv"][:, t_split:], inp["h_mv"][:, t_split:], inp["dh_mv"][:, t_split:],
            inp["mv_feat"][:, t_split:], inp["pair_prior"][:, t_split:], inp["cv_mask"][:, t_split:],
            inp["mm_slot"][:, t_split:], inp["w_slot"][:, t_split:],
            state=st_rst,
            confirm_mask=inp["confirm_mask"][:, t_split:],
            excitation_u=inp["excitation_u"][:, t_split:],
        )
        st_s = st_rst.clone_expand(1)
        e_s2, d_s2 = [], []
        for t in range(t_split, T):
            et, dt_o, st_s = pipe.step(
                inp["h_cv"][:, t], inp["dh_cv"][:, t], inp["h_mv"][:, t], inp["dh_mv"][:, t],
                inp["mv_feat"][:, t], inp["pair_prior"][:, t], inp["cv_mask"][:, t],
                inp["mm_slot"][:, t], inp["w_slot"][:, t],
                state=st_s,
                confirm_mask=inp["confirm_mask"][:, t],
                excitation_u=inp["excitation_u"][:, t],
                inplace_state=True,
            )
            e_s2.append(et)
            d_s2.append(dt_o)
        assert float((e_seq2 - torch.stack(e_s2, dim=1)).abs().max().item()) < 1e-5
        assert float((d_seq2 - torch.stack(d_s2, dim=1)).abs().max().item()) < 1e-5


def test_wraparound_15bin_sigmoid_sq_and_bridge_parity() -> None:
    """Verify full 15-bin wraparound (`T=160 > max_lag=128`), `sigmoid_sq` gate, auto-derived `excitation_u`, and Bridge."""
    B, T, C, Ms = 2, 160, 4, 4
    pipe = _make_pipe(d_ch=32, d_edge=24, max_lag=128, selective_graph=True, edge_gate_mode="sigmoid_sq", seed=55)
    inp = _make_random_inputs(B, T, C, Ms, d_ch=32, seed=56, sparse_masks=False)

    with torch.no_grad():
        # Auto-derived excitation (excitation_u=None, confirm_mask=None) across wraparound T=160 > 128
        e_full, d_full, st_full = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
        )
        assert st_full.filled == 128 and st_full.rev_filled == 4

        # Two-chunk continuation across wraparound boundary (90 + 70 = 160)
        _, _, st_90 = pipe.forward_seq(
            inp["h_cv"][:, :90], inp["dh_cv"][:, :90], inp["h_mv"][:, :90], inp["dh_mv"][:, :90],
            inp["mv_feat"][:, :90], inp["pair_prior"][:, :90], inp["cv_mask"][:, :90],
            inp["mm_slot"][:, :90], inp["w_slot"][:, :90],
        )
        e_c2, d_c2, _ = pipe.forward_seq(
            inp["h_cv"][:, 90:], inp["dh_cv"][:, 90:], inp["h_mv"][:, 90:], inp["dh_mv"][:, 90:],
            inp["mv_feat"][:, 90:], inp["pair_prior"][:, 90:], inp["cv_mask"][:, 90:],
            inp["mm_slot"][:, 90:], inp["w_slot"][:, 90:], state=st_90,
        )
        assert float((e_c2 - e_full[:, 90:]).abs().max().item()) < 1e-5
        assert float((d_c2 - d_full[:, 90:]).abs().max().item()) < 1e-5

        # Bridge: exact Step-0 zero-init identity, then activate up-projs and verify seq == step parity & equivariance!
        torch.manual_seed(57)
        bridge = BiCausalEdgePipeBridge(d_ch=32, d_edge=24, max_lag=32, d_bottleneck=16, d_edge_bridge=16).eval()
        base_e = torch.randn(B, 24, C, Ms, 24)
        base_d = torch.randn(B, 24, C, 32)
        oe0, od0, _ = bridge.forward_seq(
            inp["h_cv"][:, :24], inp["dh_cv"][:, :24], inp["h_mv"][:, :24], inp["dh_mv"][:, :24],
            inp["mv_feat"][:, :24], inp["pair_prior"][:, :24], inp["cv_mask"][:, :24],
            inp["mm_slot"][:, :24], inp["w_slot"][:, :24],
            base_e_cm=base_e, base_delta_h_cv=base_d,
        )
        assert float((oe0 - base_e).abs().max().item()) == 0.0
        assert float((od0 - base_d).abs().max().item()) == 0.0

        bridge.edge_up_odd.weight.normal_(0.0, 0.05)
        bridge.edge_up_even.weight.normal_(0.0, 0.05)
        bridge.pipe_up.weight.normal_(0.0, 0.05)
        oe_seq, od_seq, _ = bridge.forward_seq(
            inp["h_cv"][:, :24], inp["dh_cv"][:, :24], inp["h_mv"][:, :24], inp["dh_mv"][:, :24],
            inp["mv_feat"][:, :24], inp["pair_prior"][:, :24], inp["cv_mask"][:, :24],
            inp["mm_slot"][:, :24], inp["w_slot"][:, :24],
            base_e_cm=base_e, base_delta_h_cv=base_d,
        )
        stb = bridge.init_state(B, C, Ms, "cpu")
        oe_st, od_st = [], []
        for t in range(24):
            et, dt_o, stb = bridge.step(
                inp["h_cv"][:, t], inp["dh_cv"][:, t], inp["h_mv"][:, t], inp["dh_mv"][:, t],
                inp["mv_feat"][:, t], inp["pair_prior"][:, t], inp["cv_mask"][:, t],
                inp["mm_slot"][:, t], inp["w_slot"][:, t],
                state=stb, base_e_cm=base_e[:, t], base_delta_h_cv=base_d[:, t],
            )
            oe_st.append(et)
            od_st.append(dt_o)
        assert float((oe_seq - torch.stack(oe_st, dim=1)).abs().max().item()) < 1e-5
        assert float((od_seq - torch.stack(od_st, dim=1)).abs().max().item()) < 1e-5

        # Bridge mirror equivariance under CV & MV flips (with zero base residuals)
        de_ref, dh_ref, _ = bridge.forward_seq(
            inp["h_cv"][:, :24], inp["dh_cv"][:, :24], inp["h_mv"][:, :24], inp["dh_mv"][:, :24],
            inp["mv_feat"][:, :24], inp["pair_prior"][:, :24], inp["cv_mask"][:, :24],
            inp["mm_slot"][:, :24], inp["w_slot"][:, :24],
        )
        pp_f = inp["pair_prior"][:, :24].clone()
        pp_f[..., 0] = -pp_f[..., 0]
        de_mv, dh_mv, _ = bridge.forward_seq(
            inp["h_cv"][:, :24], inp["dh_cv"][:, :24], -inp["h_mv"][:, :24], -inp["dh_mv"][:, :24],
            -inp["mv_feat"][:, :24], pp_f, inp["cv_mask"][:, :24],
            inp["mm_slot"][:, :24], inp["w_slot"][:, :24],
        )
        assert float((de_mv[..., : bridge.d_edge_odd] + de_ref[..., : bridge.d_edge_odd]).abs().max().item()) < 1e-5
        assert float((de_mv[..., bridge.d_edge_odd :] - de_ref[..., bridge.d_edge_odd :]).abs().max().item()) < 1e-5
        assert float((dh_mv - dh_ref).abs().max().item()) < 1e-5


# ==============================================================================
# 2. Exact Mirror-Equivariance (`CV` flip, `MV` flip, joint flip, per-channel Z_2)
# ==============================================================================
@pytest.mark.parametrize("selective_graph", [False, True])
def test_exact_mirror_equivariance_cv_mv_joint_and_per_channel(selective_graph: bool) -> None:
    """Verify `< 1e-5` odd/even mirror equivariance under CV flip, MV flip, joint flip, and random per-node flips."""
    B, T, C, Ms = 2, 32, 6, 5
    pipe = _make_pipe(d_ch=32, d_edge=24, max_lag=32, selective_graph=selective_graph, seed=71)
    inp = _make_random_inputs(B, T, C, Ms, d_ch=32, seed=72)
    d_odd = pipe.d_edge_odd

    with torch.no_grad():
        e_ref, d_ref, _, z_ref, corr_ref = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
            return_sel_logits=True, return_corr=True,
        )

        cases = [
            ("cv_flip", -torch.ones(C), torch.ones(Ms)),
            ("mv_flip", torch.ones(C), -torch.ones(Ms)),
            ("joint_flip", -torch.ones(C), -torch.ones(Ms)),
            ("per_channel_z2", torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0]), torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0])),
        ]
        for label, s_c, s_m in cases:
            sc_v = s_c[None, None, :, None]
            sm_v = s_m[None, None, :, None]
            s_edge = s_c[None, None, :, None] * s_m[None, None, None, :]

            pp_flip = inp["pair_prior"].clone()
            pp_flip[..., 0] = pp_flip[..., 0] * s_edge

            e_f, d_f, _, z_f, corr_f = pipe.forward_seq(
                inp["h_cv"] * sc_v,
                inp["dh_cv"] * sc_v,
                inp["h_mv"] * sm_v,
                inp["dh_mv"] * sm_v,
                inp["mv_feat"] * sm_v,
                pp_flip,
                inp["cv_mask"],
                inp["mm_slot"],
                inp["w_slot"],
                confirm_mask=inp["confirm_mask"],
                excitation_u=inp["excitation_u"] * s_m[None, None, :],
                return_sel_logits=True,
                return_corr=True,
            )

            # Signed correlations are strictly ODD in (s_c * s_m)
            for ck in ("rho_fwd_fast", "rho_fwd_slow", "rho_rev_fast", "rho_rev_slow"):
                err_c = float((corr_f[ck] - corr_ref[ck] * s_edge[..., None, None]).abs().max().item())
                assert err_c < 1e-5, f"{label} {ck} equivariance err={err_c:.2e}"

            # e_cm[..., :d_odd] is strictly ODD in (s_c * s_m); e_cm[..., d_odd:] is strictly EVEN!
            err_odd = float((e_f[..., :d_odd] - e_ref[..., :d_odd] * s_edge[..., None]).abs().max().item())
            err_even = float((e_f[..., d_odd:] - e_ref[..., d_odd:]).abs().max().item())
            # delta_h_cv is strictly ODD in s_c and strictly INVARIANT (EVEN) in s_m!
            err_pipe = float((d_f - d_ref * sc_v).abs().max().item())
            assert max(err_odd, err_even, err_pipe) < 1e-5, (
                f"{label} (sel={selective_graph}): odd={err_odd:.2e}, even={err_even:.2e}, pipe={err_pipe:.2e}"
            )
            if z_ref is not None and z_f is not None:
                err_z = float((z_f - z_ref).abs().max().item())
                assert err_z < 1e-5, f"{label} z_pipe even-invariance err={err_z:.2e}"

        # S_C x S_Ms permutation equivariance (covers M6Policy dual_mv [+phys, -phys] slot swap)
        perm_c = torch.tensor([3, 0, 5, 1, 4, 2])
        perm_m = torch.tensor([4, 2, 0, 3, 1])
        e_p, d_p, _ = pipe.forward_seq(
            inp["h_cv"][:, :, perm_c], inp["dh_cv"][:, :, perm_c],
            inp["h_mv"][:, :, perm_m], inp["dh_mv"][:, :, perm_m],
            inp["mv_feat"][:, :, perm_m],
            inp["pair_prior"][:, :, perm_c][:, :, :, perm_m],
            inp["cv_mask"][:, :, perm_c], inp["mm_slot"][:, :, perm_m], inp["w_slot"][:, :, perm_m],
            confirm_mask=inp["confirm_mask"][:, :, perm_m],
            excitation_u=inp["excitation_u"][:, :, perm_m],
        )
        e_ref_p = e_ref[:, :, perm_c][:, :, :, perm_m]
        d_ref_p = d_ref[:, :, perm_c]
        assert float((e_p - e_ref_p).abs().max().item()) < 1e-5
        assert float((d_p - d_ref_p).abs().max().item()) < 1e-5


# ==============================================================================
# 3. Long Dead-Time (`tau_d = 24, 36, 48`) & Closed-Loop PID Causal-Inversion Verification
# ==============================================================================
def _simulate_plant_under_pi_ar1(
    *,
    n_seeds: int,
    T: int,
    tau_d: int,
    rhp: bool,
    closed_loop: bool,
    sigma_e: float = 0.05,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate synthetic FOPDT or RHP inverse-response plant under incumbent PI + AR(1) disturbance."""
    g = torch.Generator().manual_seed(seed)
    gains = torch.where(torch.randint(0, 2, (n_seeds,), generator=g) == 0, -1.0, 1.0)
    m = torch.arange(T + 2, dtype=torch.float32)
    if rhp:
        sr = 1.0 - 2.2 * torch.exp(-m / 10.0) + 1.2 * torch.exp(-m / 2.5)
    else:
        sr = 1.0 - torch.exp(-m / 10.0)

    y = torch.zeros(n_seeds, T + 1)
    d = torch.zeros(n_seeds, T + 1)
    du_hist = torch.zeros(n_seeds, T + 1)
    pi_int = torch.zeros(n_seeds)
    for t in range(1, T + 1):
        d[:, t] = 0.96 * d[:, t - 1] + 0.15 * torch.randn(n_seeds, generator=g)
        y_p = torch.zeros(n_seeds)
        if t >= tau_d:
            max_k = t - tau_d
            sr_k = sr[1 : max_k + 2].flip(0)
            y_p = gains * (du_hist[:, : max_k + 1] * sr_k[None, :]).sum(dim=1)
        y[:, t] = y_p + d[:, t]
        if closed_loop:
            err = -gains * y[:, t]
            pi_int = (0.92 * pi_int + 0.08 * err).clamp(-2.0, 2.0)
            du_t = (0.25 * err + 0.05 * pi_int).clamp(-0.75, 0.75) + sigma_e * torch.randn(n_seeds, generator=g)
        else:
            du_t = 0.25 * torch.randn(n_seeds, generator=g)
        du_hist[:, t] = du_t

    dy = (y[:, 1:] - y[:, :-1]).unsqueeze(-1)  # (B, T, 1)
    du = du_hist[:, 1:].unsqueeze(-1)          # (B, T, 1)
    return dy, du, gains


def test_long_deadtime_fopdt_rhp_and_pid_causal_inversion() -> None:
    """Verify >85-90% sign separability at `tau_d=24,36,48` (`T=96`) vs `1/width` collapse + CL/OL reverse separation."""
    T = 96
    n_seeds = 200
    bin_map = {24: (7, 17), 36: (9, 19), 48: (10, 20)}  # (box_idx, haar_idx)

    # A. FOPDT under incumbent PI + AR(1) at T=96
    fopdt_acc_new, fopdt_acc_old = {}, {}
    for tau_d in (24, 36, 48):
        dy, du, gains = _simulate_plant_under_pi_ar1(
            n_seeds=n_seeds, T=T, tau_d=tau_d, rhp=False, closed_loop=True, seed=300 + tau_d
        )
        out = compute_raw_bicausal_corr_seq(dy, du, max_lag=128)
        rho_f = out["rho_fwd_slow"][:, -1, 0, 0]  # (B, 25)
        raw_m = out["raw_mean_ema"][:, -1, 0, 0]  # (B, 15)
        bi, _ = bin_map[tau_d]

        # Legacy 1/width argmax collapses under PI causal inversion at tau_d=36,48!
        sgn_old = raw_m.gather(1, raw_m.abs().argmax(dim=-1, keepdim=True)).squeeze(1).sign()
        acc_old = float((sgn_old == gains).float().mean().item())
        # BiCausal cosine-normalized 1/sqrt(w) restores strong positive causal peak!
        sgn_new_argmax = rho_f[:, :15].gather(1, rho_f[:, :15].abs().argmax(dim=-1, keepdim=True)).squeeze(1).sign()
        acc_new_argmax = float((sgn_new_argmax == gains).float().mean().item())
        acc_new_true = float((rho_f[:, bi].sign() == gains).float().mean().item())
        fopdt_acc_old[tau_d] = acc_old
        fopdt_acc_new[tau_d] = acc_new_argmax

        assert acc_new_true >= 0.94, f"FOPDT tau_d={tau_d} true-bin sign acc too low: {acc_new_true:.3f}"
        assert acc_new_argmax >= (0.85 if tau_d <= 36 else 0.82), (
            f"FOPDT tau_d={tau_d} argmax acc too low: {acc_new_argmax:.3f}"
        )
        min_gain = 0.15 if tau_d == 24 else 0.35
        assert acc_new_argmax > acc_old + min_gain, (
            f"FOPDT tau_d={tau_d}: expected large gain over 1/w baseline ({acc_new_argmax:.3f} vs {acc_old:.3f})"
        )

    assert fopdt_acc_old[36] < 0.55 and fopdt_acc_old[48] < 0.55, (
        f"Expected raw 1/width baseline collapse at tau_d=36,48, got {fopdt_acc_old}"
    )
    assert sum(fopdt_acc_new.values()) / 3.0 >= 0.90, f"Mean FOPDT argmax acc < 90%: {fopdt_acc_new}"

    # B. RHP inverse-response under incumbent PI + AR(1) (`tau_d=24,36,48`, `T=96`)
    rhp_sep_accs = {}
    for tau_d in (24, 36, 48):
        dy, du, gains = _simulate_plant_under_pi_ar1(
            n_seeds=n_seeds, T=T, tau_d=tau_d, rhp=True, closed_loop=True, seed=500 + tau_d
        )
        out = compute_raw_bicausal_corr_seq(dy, du, max_lag=128)
        rho_f = out["rho_fwd_slow"][:, -1, 0, 0]  # (B, 25)
        raw_m = out["raw_mean_ema"][:, -1, 0, 0]
        bi, hi = bin_map[tau_d]

        sgn_old = raw_m.gather(1, raw_m.abs().argmax(dim=-1, keepdim=True)).squeeze(1).sign()
        acc_old = float((sgn_old == gains).float().mean().item())
        # Combined forward box + Haar dipole linear separability (using true polarity: box=+K, haar=-K on RHP)
        # Evaluated via 2-fold held-out linear probe over the 25 normalized forward+Haar features
        X_tr, y_tr = rho_f[:100], gains[:100]
        X_te, y_te = rho_f[100:], gains[100:]
        w_lin = torch.linalg.lstsq(X_tr, y_tr.unsqueeze(-1), rcond=1e-2).solution.squeeze(-1)
        acc_heldout = float(((X_te @ w_lin).sign() == y_te).float().mean().item())
        rhp_sep_accs[tau_d] = acc_heldout
        assert acc_heldout >= 0.88, f"RHP tau_d={tau_d} held-out fwd+Haar separability too low: {acc_heldout:.3f}"
        assert acc_heldout > acc_old + 0.30, (
            f"RHP tau_d={tau_d}: expected large gain over 1/w ({acc_heldout:.3f} vs {acc_old:.3f})"
        )

    # Open-loop RHP at tau_d=36 directly demonstrates Haar recovery over cancelled bin mean
    dy_ol_rhp, du_ol_rhp, g_ol_rhp = _simulate_plant_under_pi_ar1(
        n_seeds=n_seeds, T=T, tau_d=36, rhp=True, closed_loop=False, seed=601
    )
    out_ol_rhp = compute_raw_bicausal_corr_seq(dy_ol_rhp, du_ol_rhp, max_lag=128)
    rho_ol = out_ol_rhp["rho_fwd_slow"][:, -1, 0, 0]
    acc_ol_box = float((rho_ol[:, 9].sign() == g_ol_rhp).float().mean().item())
    acc_ol_haar = float((rho_ol[:, 19].sign() == -g_ol_rhp).float().mean().item())
    assert acc_ol_haar >= 0.90 and acc_ol_haar > acc_ol_box + 0.25, (
        f"Open-loop RHP tau_d=36: Haar ({acc_ol_haar:.3f}) should dominate cancelled box ({acc_ol_box:.3f})"
    )

    # C. Reverse-lag ring (`y -> u`, lags 0..4) cleanly separates closed-loop PID vs open-loop!
    dy_cl, du_cl, g_cl = _simulate_plant_under_pi_ar1(
        n_seeds=n_seeds, T=T, tau_d=36, rhp=False, closed_loop=True, seed=701
    )
    dy_ol, du_ol, _ = _simulate_plant_under_pi_ar1(
        n_seeds=n_seeds, T=T, tau_d=36, rhp=False, closed_loop=False, seed=702
    )
    rev_cl = compute_raw_bicausal_corr_seq(dy_cl, du_cl, max_lag=128)["rho_rev_slow"][:, -1, 0, 0]  # (B, 5)
    rev_ol = compute_raw_bicausal_corr_seq(dy_ol, du_ol, max_lag=128)["rho_rev_slow"][:, -1, 0, 0]  # (B, 5)

    # Under closed-loop PI, lags 0..4 reverse correlation is coherently opposite to plant gain sign
    cl_signed_rev = float((rev_cl.mean(dim=-1) * g_cl).mean().item())
    cl_dy_score = rev_cl.mean(dim=-1).abs()
    ol_dy_score = rev_ol.mean(dim=-1).abs()
    auroc_dy = float((cl_dy_score[:, None] > ol_dy_score[None, :]).float().mean().item())
    assert cl_signed_rev < -0.20, f"Expected strong negative CL reverse feedback, got {cl_signed_rev:.3f}"
    assert auroc_dy >= 0.92, (
        f"Reverse ring (dy lags 0..4) CL vs OL AUROC too low: {auroc_dy:.3f} "
        f"(CL={cl_dy_score.mean():.3f}, OL={ol_dy_score.mean():.3f})"
    )

    # Level channel (`y` ~ `k_rev_cur(h_cv)`) achieves near-perfect CL vs OL separation at lags 0..1
    rev_y_cl = compute_raw_bicausal_corr_seq(dy_cl.cumsum(dim=1), du_cl, max_lag=128)["rho_rev_slow"][:, -1, 0, 0]
    rev_y_ol = compute_raw_bicausal_corr_seq(dy_ol.cumsum(dim=1), du_ol, max_lag=128)["rho_rev_slow"][:, -1, 0, 0]
    cl_y_score = rev_y_cl[:, :2].mean(dim=-1).abs()
    ol_y_score = rev_y_ol[:, :2].mean(dim=-1).abs()
    auroc_y = float((cl_y_score[:, None] > ol_y_score[None, :]).float().mean().item())
    assert auroc_y >= 0.99, (
        f"Reverse ring (y lags 0..1) CL vs OL AUROC too low: {auroc_y:.3f} "
        f"(CL={cl_y_score.mean():.3f}, OL={ol_y_score.mean():.3f})"
    )


# ==============================================================================
# 4. Anti-Amnesia Quiet-Plant Verification (20 ticks excitation + 450 ticks quiet)
# ==============================================================================
def test_anti_amnesia_quiet_plant_retention_and_confirm_mask_gating() -> None:
    """Verify >95% (>98%) belief retention after 450 quiet ticks vs <1% for unconditional `0.985^450`."""
    B, T_exc, T_quiet = 4, 20, 450
    T_tot = T_exc + T_quiet
    g = torch.Generator().manual_seed(808)

    # Construct a lag-1 correlated excitation burst (t=0..19) followed by 450 completely quiet ticks (du=0, dy=0)
    du = torch.zeros(B, T_tot, 1)
    dy = torch.zeros(B, T_tot, 1)
    u_burst = torch.randn(B, T_exc, 1, generator=g) * 0.5
    du[:, :T_exc] = u_burst
    dy[:, 1 : T_exc + 1] = 0.8 * u_burst  # exact lag-1 response finishing at t = T_exc

    # A. Raw correlation anti-amnesia vs unconditional 0.985^450 baseline
    raw_out = compute_raw_bicausal_corr_seq(dy, du, max_lag=64, slow_gamma=0.985)
    rho_peak = raw_out["rho_fwd_slow"][:, T_exc, 0, 0, 0].abs().mean().item()
    rho_after = raw_out["rho_fwd_slow"][:, -1, 0, 0, 0].abs().mean().item()
    raw_peak = raw_out["raw_mean_ema"][:, T_exc, 0, 0, 0].abs().mean().item()
    raw_after = raw_out["raw_mean_ema"][:, -1, 0, 0, 0].abs().mean().item()

    retention_v2 = rho_after / max(rho_peak, 1e-8)
    retention_legacy = raw_after / max(raw_peak, 1e-8)
    assert retention_v2 > 0.99, f"Expected >99% quiet-plant retention, got {retention_v2*100:.2f}%"
    assert retention_legacy < 0.01, f"Expected <1% legacy unconditional retention, got {retention_legacy*100:.2f}%"

    # B. Full `BiCausalNormEdgePipe` neural module anti-amnesia (both `rho_fwd_slow` and `e_cm` slow belief)
    pipe = _make_pipe(d_ch=32, d_edge=24, max_lag=64, selective_graph=True, seed=809)
    C, Ms = 3, 2
    h_cv = torch.zeros(B, T_tot, C, 32)
    dh_cv = torch.zeros(B, T_tot, C, 32)
    h_mv = torch.zeros(B, T_tot, Ms, 32)
    dh_mv = torch.zeros(B, T_tot, Ms, 32)
    mv_feat = torch.zeros(B, T_tot, Ms, 20)
    exc_u = torch.zeros(B, T_tot, Ms)
    # Inject 20 ticks of active excitation on MV 0 -> CV 0 (lag 1), then 450 quiet ticks (du=0, dh=0)
    h_mv_burst = torch.randn(B, T_exc, Ms, 32, generator=g)
    h_mv[:, :T_exc] = h_mv_burst
    dh_mv[:, :T_exc] = h_mv_burst
    h_mv[:, T_exc:] = h_mv_burst[:, -1:]  # valve holds stationary constant position!
    dh_mv[:, T_exc:] = 0.0                # zero movement during quiet ticks!
    h_cv[:, 1 : T_exc + 1] = torch.randn(B, T_exc, C, 32, generator=g)
    dh_cv[:, 1 : T_exc + 1] = h_cv[:, 1 : T_exc + 1]
    h_cv[:, T_exc + 1 :] = h_cv[:, T_exc : T_exc + 1]
    dh_cv[:, T_exc + 1 :] = 0.0
    exc_u[:, :T_exc] = 0.5

    cv_mask = torch.ones(B, T_tot, C)
    mm_slot = torch.ones(B, T_tot, Ms)
    w_slot = torch.ones(B, T_tot, Ms)
    pair_prior = torch.zeros(B, T_tot, C, Ms, 3)

    with torch.no_grad():
        _, _, _, corr = pipe.forward_seq(
            h_cv, dh_cv, h_mv, dh_mv, mv_feat, pair_prior, cv_mask, mm_slot, w_slot,
            excitation_u=exc_u, return_corr=True,
        )
        # Measure lag-1 bin (b00) slow belief at end of response arrival (t=20) vs 450 quiet ticks later (t=469)
        b0_peak = float(corr["rho_fwd_slow"][:, T_exc, :, :, 0, :].norm().item())
        b0_end = float(corr["rho_fwd_slow"][:, -1, :, :, 0, :].norm().item())
        assert b0_peak > 0.05
        assert (b0_end / b0_peak) > 0.99, f"BiCausalNormEdgePipe b00 retention {b0_end / b0_peak:.4f} <= 0.99"

        # Verify reverse-lag slow belief retention from t=19 (last excitation) to t=469 (450 quiet ticks later)
        rev_peak = float(corr["rho_rev_slow"][:, T_exc - 1].norm().item())
        rev_end = float(corr["rho_rev_slow"][:, -1].norm().item())
        assert rev_peak > 0.05
        assert (rev_end / rev_peak) > 0.999, f"Reverse belief retention {rev_end / rev_peak:.4f} <= 0.999"

        # Verify `confirm_mask = 0` completely freezes slow belief even when `excitation_u > 0` (stale wired readback!)
        st0 = pipe.init_state(B, C, Ms, "cpu")
        _, _, st_warm = pipe.forward_seq(
            h_cv[:, :25], dh_cv[:, :25], h_mv[:, :25], dh_mv[:, :25], mv_feat[:, :25],
            pair_prior[:, :25], cv_mask[:, :25], mm_slot[:, :25], w_slot[:, :25],
            state=st0, excitation_u=exc_u[:, :25],
        )
        # Feed 100 unconfirmed ticks with noisy excitation
        noisy_h = torch.randn(B, 100, Ms, 32, generator=g)
        noisy_exc = torch.ones(B, 100, Ms)
        zero_conf = torch.zeros(B, 100, Ms)
        _, _, st_unconf = pipe.forward_seq(
            torch.randn(B, 100, C, 32, generator=g), torch.randn(B, 100, C, 32, generator=g),
            noisy_h, noisy_h, torch.randn(B, 100, Ms, 20, generator=g),
            torch.zeros(B, 100, C, Ms, 3), torch.ones(B, 100, C), torch.ones(B, 100, Ms), torch.ones(B, 100, Ms),
            state=st_warm, confirm_mask=zero_conf, excitation_u=noisy_exc,
        )
        # Reverse slow state must be 100% frozen when confirm_mask == 0!
        assert torch.allclose(st_unconf.rev_num_s, st_warm.rev_num_s, atol=1e-7)
        assert torch.allclose(st_unconf.rev_w_s, st_warm.rev_w_s, atol=1e-7)


# ==============================================================================
# 5. Finite Gradients (FP32 & BF16, incl. Zero Inputs) & Zero `.item()` Hot Path
# ==============================================================================
@pytest.mark.parametrize("mode", ["fp32", "bf16_autocast", "bf16_autocast_bf16_in", "bf16_pure"])
def test_zero_nan_inf_gradients_fp32_and_bf16(mode: str) -> None:
    """Verify 100% finite gradients under `backward()` across FP32, autocast BF16, pure BF16, and exact-zero inputs."""
    B, T, C, Ms = 2, 24, 6, 4
    pipe = _make_pipe(d_ch=32, d_edge=24, max_lag=32, selective_graph=True, seed=901).train()
    inp = _make_random_inputs(B, T, C, Ms, d_ch=32, seed=902, sparse_masks=True)

    if mode == "bf16_pure":
        pipe = pipe.to(torch.bfloat16)
        inp = {k: v.to(torch.bfloat16) for k, v in inp.items()}
    elif mode == "bf16_autocast_bf16_in":
        inp = {k: v.to(torch.bfloat16) for k, v in inp.items()}

    # Include an exact-zero batch row (row 1 = all zeros) to catch any `sqrt(0)` NaN gradient traps!
    for k in ("h_cv", "dh_cv", "h_mv", "dh_mv", "mv_feat", "excitation_u"):
        inp[k] = inp[k].clone()
        inp[k][1] = 0.0
    inp["h_cv"].requires_grad_(True)
    inp["h_mv"].requires_grad_(True)

    use_ac = mode in ("bf16_autocast", "bf16_autocast_bf16_in")
    if use_ac:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            e_cm, d_cv, _, z_pipe = pipe.forward_seq(
                inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
                inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
                confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
                return_sel_logits=True,
            )
            loss = e_cm.float().square().mean() + d_cv.float().square().mean() + 0.1 * z_pipe.float().square().mean()
    else:
        e_cm, d_cv, _, z_pipe = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
            return_sel_logits=True,
        )
        loss = e_cm.float().square().mean() + d_cv.float().square().mean() + 0.1 * z_pipe.float().square().mean()

    assert torch.isfinite(loss), f"{mode}: non-finite loss {loss}"
    loss.backward()

    assert inp["h_cv"].grad is not None and torch.isfinite(inp["h_cv"].grad).all()
    assert inp["h_mv"].grad is not None and torch.isfinite(inp["h_mv"].grad).all()
    for name, p in pipe.named_parameters():
        assert p.grad is not None, f"{mode}: missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"{mode}: non-finite grad on {name}"

    # Verify BiCausalEdgePipeBridge gradients (FP32 / BF16) with non-zero up-proj weights
    torch.manual_seed(905)
    bridge = BiCausalEdgePipeBridge(d_ch=32, d_edge=24, max_lag=32, d_bottleneck=16, d_edge_bridge=16).train()
    with torch.no_grad():
        bridge.edge_up_odd.weight.normal_(0.0, 0.05)
        bridge.edge_up_even.weight.normal_(0.0, 0.05)
        bridge.pipe_up.weight.normal_(0.0, 0.05)
    if mode == "bf16_pure":
        bridge = bridge.to(torch.bfloat16)
    inp_b = {k: v.detach().clone() for k, v in inp.items()}
    if use_ac:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            eb, db, _ = bridge.forward_seq(
                inp_b["h_cv"], inp_b["dh_cv"], inp_b["h_mv"], inp_b["dh_mv"], inp_b["mv_feat"],
                inp_b["pair_prior"], inp_b["cv_mask"], inp_b["mm_slot"], inp_b["w_slot"],
                confirm_mask=inp_b["confirm_mask"], excitation_u=inp_b["excitation_u"],
            )
            loss_b = eb.float().square().mean() + db.float().square().mean()
    else:
        eb, db, _ = bridge.forward_seq(
            inp_b["h_cv"], inp_b["dh_cv"], inp_b["h_mv"], inp_b["dh_mv"], inp_b["mv_feat"],
            inp_b["pair_prior"], inp_b["cv_mask"], inp_b["mm_slot"], inp_b["w_slot"],
            confirm_mask=inp_b["confirm_mask"], excitation_u=inp_b["excitation_u"],
        )
        loss_b = eb.float().square().mean() + db.float().square().mean()
    assert torch.isfinite(loss_b)
    loss_b.backward()
    for name, p in bridge.named_parameters():
        assert p.grad is not None, f"{mode} bridge: missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"{mode} bridge: non-finite grad on {name}"


def test_zero_item_calls_in_hot_path_ast_and_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero host-device `.item()` syncs anywhere in `aio/m6/edge_pipe_v2.py` (AST + runtime trap)."""
    src = (REPO_ROOT / "aio/m6/edge_pipe_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    item_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item"
    ]
    assert not item_calls, f"Found forbidden `.item()` call(s) in aio/m6/edge_pipe_v2.py at lines {item_calls}"

    # Runtime trap: monkeypatch Tensor.item to raise immediately if invoked during forward_seq or step!
    def _forbid_item(self: Any) -> Any:
        raise AssertionError("Host-device `.item()` sync called inside BiCausalNormEdgePipe hot path!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    pipe = _make_pipe(d_ch=32, d_edge=24, max_lag=32, selective_graph=True, seed=999)
    inp = _make_random_inputs(2, 16, 4, 4, d_ch=32, seed=1000)
    with torch.no_grad():
        _, _, st = pipe.forward_seq(
            inp["h_cv"], inp["dh_cv"], inp["h_mv"], inp["dh_mv"], inp["mv_feat"],
            inp["pair_prior"], inp["cv_mask"], inp["mm_slot"], inp["w_slot"],
            confirm_mask=inp["confirm_mask"], excitation_u=inp["excitation_u"],
        )
        pipe.step(
            inp["h_cv"][:, 0], inp["dh_cv"][:, 0], inp["h_mv"][:, 0], inp["dh_mv"][:, 0],
            inp["mv_feat"][:, 0], inp["pair_prior"][:, 0], inp["cv_mask"][:, 0],
            inp["mm_slot"][:, 0], inp["w_slot"][:, 0],
            state=st, confirm_mask=inp["confirm_mask"][:, 0], excitation_u=inp["excitation_u"][:, 0],
        )
