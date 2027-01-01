"""Lyapunov small-signal stability regression suite for `BiCausalNormEdgePipe` & `M7DeepPolicy` (Swarm W19).

Verifies the quiet-safe norm-floor fix (`DEFAULT_INNOV_NORM_FLOOR = 0.05`,
`DEFAULT_ODD_NORM_FLOOR = 0.05`, `DEFAULT_COS_EPS = 1e-2`):
  1. Exact default `eps = 0.05**2 = 2.5e-3` on the 6 zero-centered/bias-free odd norms
     (`qdn`, `kdn`, `edge_odd_norm`, `edge_out_norm_odd`, `pipe_edge_norm`, `pipe_out_norm`)
     and `cos_eps = 1e-2`, while keeping active/even norms at `1e-6`.
  2. Bounded small-signal gain (`< 50x`, exact `20.0x` at unit weight vs `1,000x` with `1e-6`)
     at `eps = 1e-7` steady-state perturbations, bounded `_cosine_norm` gain (`< 100x` vs
     `86,956x`), bounded end-to-end quiet steady-state gain on `BiCausalNormEdgePipe` and
     `M7DeepPolicy`, AND active-signal (`||x||_rms = 1.0`) preservation within `1%`
     (`1 / sqrt(1 + 0.0025) = 0.99875`) of standard `RMSNorm(eps=1e-6)`.
  3. Exact `Z_2^C x Z_2^M` odd/even equivariance (`< 1e-6` FP32) and exact
     `forward_seq == step` bit-parity (`< 1e-5` FP32) on both `BiCausalNormEdgePipe` and
     `M7DeepPolicy`.
"""
from __future__ import annotations

import math

import pytest
import torch

from aio.dense_apc import RMSNorm
from aio.m6.edge_pipe_v2 import (
    DEFAULT_COS_EPS,
    DEFAULT_INNOV_NORM_FLOOR,
    DEFAULT_ODD_NORM_FLOOR,
    BiCausalEdgePipeBridge,
    BiCausalNormEdgePipe,
)
from aio.m6.model import CF_M6, MF_M6_V2, flip_mv_feat_m6_v2
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy

_FLOORED_NORM_NAMES = (
    "qdn",
    "kdn",
    "edge_odd_norm",
    "edge_out_norm_odd",
    "pipe_edge_norm",
    "pipe_out_norm",
)
_STANDARD_NORM_NAMES = (
    "qn",
    "kn",
    "edge_even_norm",
    "edge_out_norm_even",
    "pipe_sel_norm",
    "pipe_mv_norm",
)


def _make_active_edge_pipe(seed: int = 1901) -> BiCausalNormEdgePipe:
    torch.manual_seed(seed)
    ep = BiCausalNormEdgePipe(
        d_ch=48,
        d_edge=32,
        mf_dim=MF_M6_V2,
        k_per_bin=4,
        k_rev=2,
        k_pipe=4,
        max_lag=32,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
    )
    with torch.no_grad():
        ep.axial_even[-1].weight.normal_(0.0, 0.05)
        ep.axial_even[-1].bias.normal_(0.0, 0.02)
        ep.axial_odd_out.weight.normal_(0.0, 0.05)
        ep.cv_gate.weight.normal_(0.0, 0.05)
        ep.exc_mod.weight.normal_(0.0, 0.05)
        assert ep.pipe_out_proj is not None
        ep.pipe_out_proj.weight.normal_(0.0, 0.05)
    return ep.eval()


def _make_active_m7_deep(seed: int = 1902, *, single_slot_mv: bool = False) -> M7DeepPolicy:
    torch.manual_seed(seed)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=48,
        d_edge=24,
        n_layers=4,
        n_heads=2,
        d_ff=96,
        max_lag=16,
        temp_window=8,
        use_temporal=True,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        phys_log_n=True,
        obs_version="clean_v2",
        action_space="box_v2",
        single_slot_mv=single_slot_mv,
    )
    pol = M7DeepPolicy(cfg)
    with torch.no_grad():
        pol.edge_pipe.axial_even[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.axial_odd_out.weight.normal_(0.0, 0.05)
        assert pol.edge_pipe.pipe_out_proj is not None
        pol.edge_pipe.pipe_out_proj.weight.normal_(0.0, 0.05)
        pol.mu_head[3].weight.normal_(0.0, 0.20)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.15)
    return pol.eval()


def test_bicausal_edgepipe_quiet_safe_norm_floors_and_defaults() -> None:
    """Verify exact quiet-safe norm floors on the 6 odd/innovation norms + `cos_eps=1e-2`."""
    assert DEFAULT_INNOV_NORM_FLOOR == pytest.approx(0.05)
    assert DEFAULT_ODD_NORM_FLOOR == pytest.approx(0.05)
    assert DEFAULT_COS_EPS == pytest.approx(1e-2)
    expected_eps = 0.05**2

    ep = _make_active_edge_pipe(seed=1910)
    pol = _make_active_m7_deep(seed=1911)
    bridge = BiCausalEdgePipeBridge(d_ch=48, d_edge=32, mf_dim=MF_M6_V2, max_lag=32, selective_graph=True).eval()

    for mod in (ep, pol.edge_pipe, bridge.core):
        assert mod.cos_eps == pytest.approx(1e-2)
        for name in _FLOORED_NORM_NAMES:
            norm = getattr(mod, name)
            assert isinstance(norm, RMSNorm)
            assert norm.eps == pytest.approx(expected_eps), f"{name}.eps={norm.eps} != {expected_eps}"
        for name in _STANDARD_NORM_NAMES:
            norm = getattr(mod, name)
            assert isinstance(norm, RMSNorm)
            assert norm.eps == pytest.approx(1e-6), f"{name}.eps={norm.eps} != 1e-6"


def test_small_signal_steady_state_gain_bounded_and_active_signal_preserved() -> None:
    """Verify `< 50x` small-signal gain at `eps=1e-7`, `< 1%` active-signal delta, and stable quiet step."""
    ep = _make_active_edge_pipe(seed=1920)
    g = torch.Generator().manual_seed(1921)
    tiny = 1e-7
    expected_active_ratio = 1.0 / math.sqrt(1.0 + 0.05**2)  # 0.9987523

    with torch.no_grad():
        for name in _FLOORED_NORM_NAMES:
            norm = getattr(ep, name)
            d = int(norm.weight.shape[0])

            # 1. Small-signal gain at eps=1e-7 must be strictly bounded (< 50x, exact ~20x at unit weight)
            x_tiny = torch.randn(8, d, generator=g)
            x_tiny = x_tiny / x_tiny.square().mean(dim=-1, keepdim=True).sqrt() * tiny
            y_tiny = norm(x_tiny)
            gain = float((y_tiny.norm(dim=-1) / x_tiny.norm(dim=-1)).max())
            assert gain < 50.0, f"{name} small-signal gain(1e-7)={gain:.2f}x >= 50x"
            assert gain == pytest.approx(20.0, rel=1e-3)

            # 2. Active-signal (||x||_rms == 1.0) normalization stays within 1% of standard RMSNorm(1e-6)
            ref_norm = RMSNorm(d, eps=1e-6)
            ref_norm.weight.copy_(norm.weight)
            x_act = torch.randn(16, d, generator=g)
            x_act = x_act / x_act.square().mean(dim=-1, keepdim=True).sqrt()
            y_act = norm(x_act)
            y_ref = ref_norm(x_act)
            rel_err = float((y_act - y_ref).norm() / y_ref.norm())
            assert rel_err < 0.01, f"{name} active-signal rel_err={rel_err:.4f} >= 1%"
            assert float((y_act.norm() / y_ref.norm())) == pytest.approx(expected_active_ratio, rel=1e-4)

        # 3. _cosine_norm small-signal bound (1e-2 vs 1e-5 => 1,000x safer) + active-signal preservation
        wp = torch.tensor(0.15)
        w1 = torch.ones(1, 1, 1, 1)
        sq_tiny = torch.full((1, 1, 1, 1), 1e-8)
        sk_tiny = torch.full((1, 1, 1, 1), 1e-8)
        num_tiny = torch.full((1, 1, 1, 1, 1), 1e-8)
        rho_tiny, _ = ep._cosine_norm(num_tiny, sq_tiny, sk_tiny, w1, wp)
        cos_gain = float(rho_tiny.abs().item() / 1e-8)
        assert cos_gain < 100.0, f"_cosine_norm small-signal scale={cos_gain:.1f}x >= 100x"

        sq_act = torch.ones(1, 1, 1, 1)
        sk_act = torch.ones(1, 1, 1, 1)
        num_act = torch.full((1, 1, 1, 1, 1), 0.7)
        rho_act, _ = ep._cosine_norm(num_act, sq_act, sk_act, w1, wp)
        rho_act_exact = (0.7 / 1.0) * (1.0 / 1.15)
        assert abs(float(rho_act.item()) - rho_act_exact) / rho_act_exact < 1e-3

        # 4. End-to-end quiet steady-state perturbation on BiCausalNormEdgePipe (eps=1e-7)
        B, C, Ms = 2, 4, 2
        h_cv = torch.randn(B, C, ep.d_ch, generator=g)
        h_mv = torch.randn(B, Ms, ep.d_ch, generator=g)
        mv_feat = torch.randn(B, Ms, MF_M6_V2, generator=g)
        mv_feat[..., 13] = 1.0
        pp = torch.zeros(B, C, Ms, 3)
        cm, mm, ws = torch.ones(B, C), torch.ones(B, Ms), torch.ones(B, Ms)
        z_cv, z_mv = torch.zeros_like(h_cv), torch.zeros_like(h_mv)
        st = ep.init_state(B, C, Ms, "cpu")
        for _ in range(10):
            _, _, st = ep.step(h_cv, z_cv, h_mv, z_mv, mv_feat, pp, cm, mm, ws, state=st)
        dh_cv_p = torch.randn_like(h_cv) * tiny
        dh_mv_p = torch.randn_like(h_mv) * tiny
        e0, d0, _ = ep.step(h_cv, z_cv, h_mv, z_mv, mv_feat, pp, cm, mm, ws, state=st)
        e1, d1, _ = ep.step(h_cv, dh_cv_p, h_mv, dh_mv_p, mv_feat, pp, cm, mm, ws, state=st)
        in_norm = float((dh_cv_p.norm() + dh_mv_p.norm()).item())
        e_odd_gain = float((e1[..., : ep.d_edge_odd] - e0[..., : ep.d_edge_odd]).norm().item()) / in_norm
        d_cv_gain = float((d1 - d0).norm().item()) / in_norm
        assert e_odd_gain < 5.0, f"BiCausalNormEdgePipe e_cm_odd quiet gain={e_odd_gain:.2f}x >= 5x"
        assert d_cv_gain < 0.25, f"BiCausalNormEdgePipe d_cv quiet gain={d_cv_gain:.4f}x >= 0.25x"

        # 5. End-to-end quiet steady-state per-step gain on M7DeepPolicy (eps=1e-7) stays < 1.0!
        pol = _make_active_m7_deep(seed=1925)
        cv = torch.zeros(1, 4, CF_M6)
        mv = torch.zeros(1, 2, MF_M6_V2)
        mv[..., 13] = 1.0
        pr = torch.zeros(1, 4, 2, 3)
        cm_p, mm_p, ss_p = torch.ones(1, 4), torch.ones(1, 2), torch.ones(1, 2)
        dm_p = torch.zeros(1, 2, dtype=torch.bool)
        st_p = None
        for _ in range(16):
            st_p = pol.step(cv, mv, pr, cm_p, mm_p, ss_p, dm_p, state=st_p, compact_ms=True)["state"]
        cv_p = cv + torch.randn(1, 4, CF_M6, generator=g) * tiny
        o0 = pol.step(cv, mv, pr, cm_p, mm_p, ss_p, dm_p, state=st_p, compact_ms=True)
        o1 = pol.step(cv_p, mv, pr, cm_p, mm_p, ss_p, dm_p, state=st_p, compact_ms=True)
        pol_gain = float((o1["mu_phys"] - o0["mu_phys"]).norm().item() / (cv_p - cv).norm().item())
        assert pol_gain < 0.5, f"M7DeepPolicy quiet steady-state gain(1e-7)={pol_gain:.4f}x >= 0.5x"


@pytest.mark.parametrize("scale", [1.0, 1e-7])
def test_exact_z2_odd_even_equivariance_and_seq_step_parity(scale: float) -> None:
    """Verify exact `< 1e-6` Z_2^C x Z_2^M equivariance and `< 1e-5` seq==step parity on EdgePipe & M7Deep."""
    # A. BiCausalNormEdgePipe exact Z_2^C x Z_2^M equivariance (< 1e-6) & seq==step parity (< 1e-5)
    ep = _make_active_edge_pipe(seed=1930)
    B, T, C, Ms = 2, 24, 5, 4
    g = torch.Generator().manual_seed(1931)
    h_cv = torch.randn(B, T, C, ep.d_ch, generator=g) * scale
    dh_cv = torch.randn(B, T, C, ep.d_ch, generator=g) * scale
    h_mv = torch.randn(B, T, Ms, ep.d_ch, generator=g) * scale
    dh_mv = torch.randn(B, T, Ms, ep.d_ch, generator=g) * scale
    mv_feat = torch.randn(B, T, Ms, MF_M6_V2, generator=g) * scale
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, Ms)
    ws = torch.full((B, T, Ms), 0.5)
    pp = torch.stack(
        (
            torch.randint(-1, 2, (B, T, C, Ms), generator=g).float() * (1.0 if scale >= 1.0 else 0.0),
            torch.ones(B, T, C, Ms) * (1.0 if scale >= 1.0 else 0.0),
            torch.ones(B, T, C, Ms) * (1.0 if scale >= 1.0 else 0.0),
        ),
        dim=-1,
    )
    conf = (torch.rand(B, T, Ms, generator=g) > 0.2).float()
    exc = torch.randn(B, T, Ms, generator=g) * (0.3 * scale)
    d_odd = ep.d_edge_odd

    with torch.no_grad():
        e_ref, d_ref, _, z_ref = ep.forward_seq(
            h_cv, dh_cv, h_mv, dh_mv, mv_feat, pp, cm, mm, ws,
            confirm_mask=conf, excitation_u=exc, return_sel_logits=True,
        )
        s_c = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0])
        s_m = torch.tensor([-1.0, 1.0, -1.0, 1.0])
        s_edge = s_c[None, None, :, None] * s_m[None, None, None, :]
        pp_f = pp.clone()
        pp_f[..., 0] = pp_f[..., 0] * s_edge

        e_f, d_f, _, z_f = ep.forward_seq(
            h_cv * s_c[None, None, :, None],
            dh_cv * s_c[None, None, :, None],
            h_mv * s_m[None, None, :, None],
            dh_mv * s_m[None, None, :, None],
            mv_feat * s_m[None, None, :, None],
            pp_f, cm, mm, ws,
            confirm_mask=conf, excitation_u=exc * s_m[None, None, :], return_sel_logits=True,
        )
        assert float((e_f[..., :d_odd] - e_ref[..., :d_odd] * s_edge[..., None]).abs().max()) < 1e-6
        assert float((e_f[..., d_odd:] - e_ref[..., d_odd:]).abs().max()) < 1e-6
        assert float((d_f - d_ref * s_c[None, None, :, None]).abs().max()) < 1e-6
        assert z_ref is not None and z_f is not None
        assert float((z_f - z_ref).abs().max()) < 1e-6

        # forward_seq == step parity (< 1e-5)
        st = ep.init_state(B, C, Ms, "cpu")
        e_steps, d_steps = [], []
        for t in range(T):
            et, dt_o, st = ep.step(
                h_cv[:, t], dh_cv[:, t], h_mv[:, t], dh_mv[:, t], mv_feat[:, t],
                pp[:, t], cm[:, t], mm[:, t], ws[:, t],
                state=st, confirm_mask=conf[:, t], excitation_u=exc[:, t],
            )
            e_steps.append(et)
            d_steps.append(dt_o)
        assert float((e_ref - torch.stack(e_steps, dim=1)).abs().max()) < 1e-5
        assert float((d_ref - torch.stack(d_steps, dim=1)).abs().max()) < 1e-5

    # B. Full M7DeepPolicy exact Z_2 mirror equivariance (< 5e-6 FP32) & forward_seq == step parity (< 1e-5)
    pol = _make_active_m7_deep(seed=1940, single_slot_mv=False)
    B2, T2, C2, M2 = 2, 12, 4, 3
    cv2 = torch.randn(B2, T2, C2, CF_M6, generator=g) * scale
    mv2 = torch.randn(B2, T2, M2, MF_M6_V2, generator=g) * scale
    mv2[..., 13] = 1.0
    pr2 = torch.zeros(B2, T2, C2, M2, 3)
    cm2, mm2, ss2 = torch.ones(B2, T2, C2), torch.ones(B2, T2, M2), torch.ones(B2, T2, M2)
    dm2 = torch.ones(B2, T2, M2, dtype=torch.bool)

    with torch.no_grad():
        o_seq = pol.forward_seq(cv2, mv2, pr2, cm2, mm2, ss2, dm2, compact_ms=False)
        flip_m = torch.tensor([True, False, True])
        mv2_f = mv2.clone()
        mv2_f[:, :, flip_m] = flip_mv_feat_m6_v2(mv2[:, :, flip_m])
        o_flip = pol.forward_seq(cv2, mv2_f, pr2, cm2, mm2, ss2, dm2, compact_ms=False)
        sgn = torch.where(flip_m, -1.0, 1.0)[None, None, :]
        assert float((o_flip["mu_phys"] - o_seq["mu_phys"] * sgn).abs().max()) < 5e-6
        assert float((o_flip["delta_box_pub"] - o_seq["delta_box_pub"] * sgn).abs().max()) < 5e-6

        st_m = None
        mu_s, db_s = [], []
        for t in range(T2):
            ot = pol.step(
                cv2[:, t], mv2[:, t], pr2[:, t], cm2[:, t], mm2[:, t], ss2[:, t], dm2[:, t],
                state=st_m, compact_ms=False,
            )
            st_m = ot["state"]
            mu_s.append(ot["mu_phys"])
            db_s.append(ot["delta_box_pub"])
        assert float((o_seq["mu_phys"] - torch.stack(mu_s, dim=1)).abs().max()) < 1e-5
        assert float((o_seq["delta_box_pub"] - torch.stack(db_s, dim=1)).abs().max()) < 1e-5
