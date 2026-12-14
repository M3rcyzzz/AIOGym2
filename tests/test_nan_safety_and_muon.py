"""Regression tests for NaN/Inf resilience across collapsed-span MV encoding, M.3 belief engine,
fixed-origin extraction, `train_base_step_m2` non-finite grad skipping, and `MuonAdamW`."""
from __future__ import annotations

import copy
import math

import torch

import hflash
from aio import m2_train as train
from aio.m2_env import OmniPathologyEnvFactory
from aio.m2_net import MF_M3, encode_public_obs_m2
from aio.m3_net import AIOM3Net
from aio.train import MuonAdamW, zeropower_newtonschulz5


def test_encode_public_obs_collapsed_mv_box_stays_finite_in_fp16_and_odd_symmetric() -> None:
    """When a narrowed inner-loop cap collapses `mv_lo == mv_hi` (`span == 0`) while `u != mv_lo`,
    `mv_obs[..., 0]` must remain bounded and finite even after `.half()` (float16 replay storage),
    stay bit-identical for normal in-box valves, and remain odd-symmetric under MV coordinate flip."""
    b = hflash.build(n=2, dims=(4, 2, 1, 1), seed=13, device="cpu")
    st = hflash.reset(b)
    o = hflash.observe(b, st, 0, units="physical")
    # Force unit 0 mv 0 into a collapsed box (mv_lo == mv_hi) with u outside the collapsed box
    o["mv_lo"][0, 0] = 0.25
    o["mv_hi"][0, 0] = 0.25
    o["mv_pos"][0, 0] = 0.30
    o["mv_prev_pos"][0, 0] = 0.29
    # Keep unit 1 mv 1 strictly inside box (and active)
    o["mv_mask"][0, 0] = 1.0
    o["mv_mask"][1, 1] = 1.0
    o["mv_lo"][1, 1] = 0.0
    o["mv_hi"][1, 1] = 1.0
    o["mv_pos"][1, 1] = 0.75

    _, mv_f, _, _, _, _ = encode_public_obs_m2(o, mv_dim=MF_M3)
    assert torch.isfinite(mv_f).all()
    assert torch.isfinite(mv_f.half()).all(), "mv_obs overflowed float16 on collapsed MV box!"
    assert float(mv_f[0, 0, 0].abs().item()) == 4.0
    assert abs(float(mv_f[1, 1, 0].abs().item()) - 0.5) < 1e-6

    # Odd symmetry under flipping MV coordinate & sign
    o_flip = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in o.items()}
    o_flip["mv_pos"] = -o["mv_pos"]
    o_flip["mv_prev_pos"] = -o["mv_prev_pos"]
    o_flip["mv_lo"] = -o["mv_hi"]
    o_flip["mv_hi"] = -o["mv_lo"]
    o_flip["gain_sign"] = -o["gain_sign"]
    _, mv_flip, _, _, _, _ = encode_public_obs_m2(o_flip, mv_dim=MF_M3)
    assert torch.allclose(mv_f[0, 0, 0], mv_flip[0, 0, 0], atol=1e-6)


def test_extract_public_fixed_origin_cv_sanitizes_nan_inf_and_f64_overflow() -> None:
    b = hflash.build(n=2, dims=(4, 2, 1, 1), seed=7, device="cpu")
    st = hflash.reset(b)
    st.y = st.y.double()
    st.y[0, 0] = float("nan")
    st.y[0, 1] = float("inf")
    st.y[1, 0] = 1e100  # finite in float64, overflows to +inf in float32!
    st.y[1, 1] = -1e100
    y_pub, band_pub = train._extract_public_fixed_origin_cv(b, st, 0, device=torch.device("cpu"))
    assert torch.isfinite(y_pub).all()
    assert torch.isfinite(band_pub).all()
    assert (band_pub > 0).all()


def test_m3_belief_engine_and_surprise_gate_no_nan_times_zero_leak() -> None:
    torch.manual_seed(11)
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1, use_belief=True)
    net.train()
    B, T, ncv, nmv = 2, 12, 4, 2
    cv_obs = torch.randn(B, T, ncv, 24) * 0.2
    cv_obs[..., 16] = 1.0  # known
    cv_obs[..., 17] = 0.0  # age 0
    mv_obs = torch.randn(B, T, nmv, 16) * 0.2
    pair = torch.zeros(B, T, ncv, nmv)
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)

    # Inject NaN, +Inf, -Inf into cv_value & cv_band (simulating tripped/diverged unit)
    cv_val = torch.randn(B, T, ncv)
    cv_val[0, 4:, 1] = float("nan")
    cv_val[1, 6:, 2] = float("inf")
    cv_val[1, 8:, 3] = float("-inf")
    cv_band = torch.ones(B, T, ncv)
    cv_band[0, 5, 1] = float("nan")

    out = net.forward_seq(
        cv_obs, mv_obs, pair, cm, mm,
        cv_value=cv_val, cv_band=cv_band,
    )
    mu = out[0]
    assert torch.isfinite(mu).all()
    loss = mu.square().mean()
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient leaked into {name}"

    # Direct CausalSurpriseModuleM3 guard against non-finite dy_obs_pub
    sg = net.surprise_mod
    d_m = int(net.d)
    d_p = int(net.d_pair)
    h_prev = torch.randn(B, T, ncv, d_m, requires_grad=True)
    z_prev = torch.randn(B, T, ncv, nmv, d_p, requires_grad=True)
    mbins = torch.randn(B, T, nmv, int(sg.pipe_w.out_features))
    du = torch.randn(B, T, nmv)
    dy_obs = torch.randn(B, T, ncv)
    dy_obs[0, 3, 1] = float("nan")
    dy_obs[1, 5, 2] = float("inf")
    dh, dy_hat, e_surp = sg._predict_and_encode(h_prev, z_prev, mbins, du, dy_obs, cm, mm, torch.ones(B, T, ncv))
    assert torch.isfinite(dh).all() and torch.isfinite(dy_hat).all() and torch.isfinite(e_surp).all()
    (dh.square().mean() + dy_hat.square().mean()).backward()
    assert torch.isfinite(h_prev.grad).all() and torch.isfinite(z_prev.grad).all()


def test_train_base_step_skips_opt_step_on_nonfinite_grad_preserving_weights() -> None:
    torch.manual_seed(19)
    dev = torch.device("cpu")
    net = AIOM3Net(d=32, n_layers=2, n_heads=4, d_pair=8, n_plan_iters=1, use_belief=True).to(dev)
    ema = copy.deepcopy(net).eval()
    aux = train.AuxWorldHeadsM2(d=32, d_pair_in=8).to(dev)
    opt = train.build_muon_adamw_m2(net, aux, opt_kind="muon", lr=1e-3)

    fac = OmniPathologyEnvFactory(
        base_seed=4242, mech_batch=2, batch_by_size={(4, 2): 2},
        size_weights=[(4, 2, 1.0)], mech_size_weights=[(4, 2, 1.0)],
    )
    ready = fac.build_one(force_mech=False, force_dims=(4, 2))
    ep = train.collect_base_and_tree_m2(
        ready, net, steps=20, device=dev, amp=False, mode="oracle_noisy", do_tree=False,
        sim_device="cpu", rng=torch.Generator().manual_seed(3),
    )

    # First perform one normal finite step so optimizer buffers are populated
    st_ok = train.train_base_step_m2(
        net, ema, aux, opt, ep, chunk_len=16, micro_batch=2,
        oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, device=dev, amp=False,
    )
    assert st_ok["skipped_step"] == 0.0
    assert st_ok["nonfinite_grad"] == 0.0
    assert math.isfinite(st_ok["gn"])

    snap_pol = {k: v.detach().clone() for k, v in net.state_dict().items()}
    snap_aux = {k: v.detach().clone() for k, v in aux.state_dict().items()}

    # Inject a NaN hook on one parameter gradient during backward
    target_param = next(p for p in net.parameters() if p.requires_grad and p.ndim == 2)
    h = target_param.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        st_bad = train.train_base_step_m2(
            net, ema, aux, opt, ep, chunk_len=16, micro_batch=2,
            oracle_coef=1.0, world_coef=0.5, tr_coef=0.0, device=dev, amp=False,
        )
    finally:
        h.remove()

    assert st_bad["skipped_step"] == 1.0
    assert st_bad["nonfinite_grad"] == 1.0
    for k, v in net.state_dict().items():
        assert torch.isfinite(v).all()
        assert torch.equal(v, snap_pol[k]), f"Policy param {k} mutated on non-finite grad!"
    for k, v in aux.state_dict().items():
        assert torch.isfinite(v).all()
        assert torch.equal(v, snap_aux[k]), f"Aux param {k} mutated on non-finite grad!"


def test_zeropower_and_muon_adamw_nonfinite_and_extreme_scale_safety() -> None:
    for g in (
        torch.zeros(8, 16),
        torch.full((8, 16), 1e25),
        torch.full((8, 16), 1e-25),
        torch.full((8, 16), float("nan")),
        torch.full((8, 16), float("inf")),
    ):
        u = zeropower_newtonschulz5(g)
        assert torch.isfinite(u).all()

    p_mu = torch.nn.Parameter(torch.randn(8, 16))
    p_ad = torch.nn.Parameter(torch.randn(8))
    opt = MuonAdamW([
        {"params": [p_mu], "kind": "muon", "lr": 1e-3, "weight_decay": 0.01},
        {"params": [p_ad], "kind": "adamw", "lr": 1e-3, "weight_decay": 0.0},
    ])
    w_mu0 = p_mu.detach().clone()
    w_ad0 = p_ad.detach().clone()
    p_mu.grad = torch.full_like(p_mu, float("nan"))
    p_ad.grad = torch.full_like(p_ad, float("inf"))
    opt.step()
    assert torch.equal(p_mu.detach(), w_mu0)
    assert torch.equal(p_ad.detach(), w_ad0)
    assert p_mu not in opt.state and p_ad not in opt.state
