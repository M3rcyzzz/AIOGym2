from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from aio.m3_net import (
    AIOM3Net,
    SURPRISE_NORM_LEGACY_V1,
    SURPRISE_NORM_V2,
    load_aio_m3_policy,
    migrate_aio_m3_surprise_norm_to_v2,
    resolve_aio_m3_policy_cfg,
    save_aio_m3_ckpt,
    validate_aio_m3_surprise_norm_version,
)
from aio.m2_train import AuxWorldHeadsM2, build_muon_adamw_m2


def _small_m3(norm_version: str = SURPRISE_NORM_V2) -> AIOM3Net:
    return AIOM3Net(
        d=64,
        n_layers=2,
        n_heads=4,
        d_pair=16,
        n_plan_iters=2,
        window=32,
        lags=(1, 2, 4, 8, 16),
        max_lag=16,
        use_belief=True,
        d_belief_node=16,
        d_belief_edge=8,
        surprise_norm_version=norm_version,
    )


def _synth_batch(B: int, T: int, ncv: int, nmv: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    cv_feat = torch.randn(B, T, ncv, 24, generator=g) * 0.5
    cv_feat[..., 1] = torch.randn(B, T, ncv, generator=g) * 0.8
    mv_feat = torch.randn(B, T, nmv, 16, generator=g) * 0.5
    mv_feat[..., 8] = (
        torch.randn(B, 1, nmv, generator=g).expand(B, T, nmv) * 0.35
        + torch.randn(B, T, nmv, generator=g) * 0.1
    )
    pairing = torch.zeros(B, T, ncv, nmv)
    for i in range(min(ncv, nmv)):
        pairing[:, :, i, i] = 1.0
    cm = torch.ones(B, T, ncv)
    mm = torch.ones(B, T, nmv)
    return cv_feat, mv_feat, pairing, cm, mm


def test_surprise_norm_v2_eliminates_nmv_grad_explosion() -> None:
    torch.manual_seed(123)
    net_v1 = _small_m3(SURPRISE_NORM_LEGACY_V1)
    net_v2 = _small_m3(SURPRISE_NORM_V2)
    net_v2.load_state_dict(net_v1.state_dict(), strict=True)

    def _surp_grad_norm(net: AIOM3Net, ncv: int, nmv: int) -> tuple[float, float]:
        net.train()
        net.zero_grad()
        cv, mv, pair, cm, mm = _synth_batch(2, 48, ncv, nmv, seed=7)
        _, _, _, _, _, _, dy0 = net.forward_seq(cv, mv, pair, cm, mm)
        loss = 0.22 * F.smooth_l1_loss(dy0.float(), cv[..., 1].float(), beta=0.20)
        loss.backward()
        pw_gn = float(net.surprise_mod.pipe_w.weight.grad.float().norm().item())
        tot_gn = math.sqrt(sum(float(p.grad.float().pow(2).sum().item()) for p in net.parameters() if p.grad is not None))
        return pw_gn, tot_gn

    pw_v1_small, _ = _surp_grad_norm(net_v1, 4, 2)
    pw_v1_large, tot_v1_large = _surp_grad_norm(net_v1, 48, 20)
    pw_v2_small, _ = _surp_grad_norm(net_v2, 4, 2)
    pw_v2_large, tot_v2_large = _surp_grad_norm(net_v2, 48, 20)

    # Legacy v1 blows up sharply on 48x20; norm_v2 slashes 48x20 pipe_w grad norm by >20x and keeps it << clip budget.
    assert pw_v1_large > 3.0 * pw_v1_small
    assert pw_v2_large < 0.05 * pw_v1_large
    assert tot_v2_large < 0.35 * tot_v1_large
    assert pw_v2_large < 0.5
    assert pw_v2_small < 0.1


def test_surprise_norm_v2_seq_matches_step_and_dual_mv_invariance() -> None:
    torch.manual_seed(42)
    net = _small_m3(SURPRISE_NORM_V2).eval()
    B, T, ncv, nmv = 2, 16, 6, 4
    cv, mv, pair, cm, mm = _synth_batch(B, T, ncv, nmv, seed=11)

    with torch.no_grad():
        mu_seq, _, _, _, _, _, _ = net.forward_seq(cv, mv, pair, cm, mm)
        state = None
        mus_st = []
        for t in range(T):
            mu_t, _, _, _, _, state = net.forward_step(
                cv[:, t], mv[:, t], pair[:, t], cm[:, t], mm[:, t], state
            )
            mus_st.append(mu_t)
        mu_step = torch.stack(mus_st, dim=1)

    assert float((mu_seq - mu_step).abs().max().item()) < 1e-4

    # Dual-MV weight splitting invariance in CausalSurpriseModuleM3:
    # Splitting every MV into 2 mirrored slots with w_m = 0.5 must give identical (delta_h, dy_hat, e_surp).
    sm = net.surprise_mod
    g = torch.Generator().manual_seed(99)
    h_cv = torch.randn(B, T, ncv, net.d, generator=g)
    z_pair = torch.randn(B, T, ncv, nmv, net.d_pair, generator=g)
    m_bins = torch.randn(B, T, nmv, net.pipe_mem.d_pipe, generator=g) * 3.0
    du = torch.randn(B, T, nmv, generator=g)
    dy_obs = torch.randn(B, T, ncv, generator=g)
    has_prev = torch.ones(B, T, ncv)
    has_prev[:, 0] = 0.0

    with torch.no_grad():
        dh1, dy1, es1 = sm._predict_and_encode(h_cv, z_pair, m_bins, du, dy_obs, cm, mm, has_prev, mv_weight=mm)
        z_dup = torch.cat((z_pair, z_pair), dim=3)
        m_dup = torch.cat((m_bins, m_bins), dim=2)
        du_dup = torch.cat((du, du), dim=2)
        mm_dup = torch.cat((mm, mm), dim=2)
        wm_dup = 0.5 * mm_dup
        dh2, dy2, es2 = sm._predict_and_encode(h_cv, z_dup, m_dup, du_dup, dy_obs, cm, mm_dup, has_prev, mv_weight=wm_dup)

    assert float((dh1 - dh2).abs().max().item()) < 1e-5
    assert float((dy1 - dy2).abs().max().item()) < 1e-5
    assert float((es1 - es2).abs().max().item()) < 1e-5

    # Zero-padded inactive MV slot invariance
    with torch.no_grad():
        z_pad = torch.cat((z_pair, torch.randn(B, T, ncv, 2, net.d_pair, generator=g)), dim=3)
        m_pad = torch.cat((m_bins, torch.randn(B, T, 2, net.pipe_mem.d_pipe, generator=g)), dim=2)
        du_pad = torch.cat((du, torch.randn(B, T, 2, generator=g)), dim=2)
        mm_pad = torch.cat((mm, torch.zeros(B, T, 2)), dim=2)
        dh3, dy3, es3 = sm._predict_and_encode(h_cv, z_pad, m_pad, du_pad, dy_obs, cm, mm_pad, has_prev, mv_weight=mm_pad)

    assert float((dh1 - dh3).abs().max().item()) < 1e-5
    assert float((dy1 - dy3).abs().max().item()) < 1e-5
    assert float((es1 - es3).abs().max().item()) < 1e-5


def test_policy_cfg_backward_compat_and_migration(tmp_path: Path) -> None:
    # 1. Legacy checkpoint without surprise_norm_version infers legacy_v1 and keeps legacy config dict unchanged
    net_v1 = _small_m3(SURPRISE_NORM_LEGACY_V1)
    cfg_v1 = net_v1.config()
    assert "surprise_norm_version" not in cfg_v1
    resolved_legacy = resolve_aio_m3_policy_cfg(cfg_v1, from_checkpoint=True)
    assert resolved_legacy["surprise_norm_version"] == SURPRISE_NORM_LEGACY_V1
    resolved_fresh = resolve_aio_m3_policy_cfg(cfg_v1, from_checkpoint=False)
    assert resolved_fresh["surprise_norm_version"] == SURPRISE_NORM_V2

    # 2. Fresh v2 checkpoint explicitly serializes and round-trips norm_v2
    net_v2 = _small_m3(SURPRISE_NORM_V2)
    assert net_v2.config()["surprise_norm_version"] == SURPRISE_NORM_V2
    p_v2 = tmp_path / "m3_v2.pt"
    save_aio_m3_ckpt(str(p_v2), net_v2)
    loaded_v2, _ = load_aio_m3_policy(str(p_v2), device="cpu")
    assert validate_aio_m3_surprise_norm_version(loaded_v2) == SURPRISE_NORM_V2

    # 3. Migration preserves weights, updates policy & EMA to norm_v2, and clears ONLY surprise_mod + pipe_mem.mv_proj opt state
    net_ema = _small_m3(SURPRISE_NORM_LEGACY_V1)
    net_ema.load_state_dict(net_v1.state_dict(), strict=True)
    aux = AuxWorldHeadsM2(d=net_v1.d, d_pair=net_v1.d_pair)
    opt = build_muon_adamw_m2(net_v1, aux, lr=1e-4)

    # Populate optimizer state on every parameter
    cv, mv, pair, cm, mm = _synth_batch(1, 8, 4, 2, seed=5)
    mu, _, _, _, _, _, dy0 = net_v1.forward_seq(cv, mv, pair, cm, mm)
    (mu.square().mean() + dy0.square().mean()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    w_before = net_v1.surprise_mod.pipe_w.weight.detach().clone()
    total_state_before = len(opt.state)
    assert net_v1.surprise_mod.pipe_w.weight in opt.state
    assert net_v1.pipe_mem.mv_proj.weight in opt.state
    assert net_v1.cv_enc[0].weight in opt.state

    rep = migrate_aio_m3_surprise_norm_to_v2(net_v1, policy_ema=net_ema, opt=opt, at_iter=585)
    assert rep["migrated"] is True
    assert rep["from_version"] == SURPRISE_NORM_LEGACY_V1
    assert rep["to_version"] == SURPRISE_NORM_V2
    assert rep["cleared_opt_state_tensors"] > 0
    assert validate_aio_m3_surprise_norm_version(net_v1) == SURPRISE_NORM_V2
    assert validate_aio_m3_surprise_norm_version(net_ema) == SURPRISE_NORM_V2
    assert torch.equal(net_v1.surprise_mod.pipe_w.weight, w_before)
    assert net_v1.surprise_mod.pipe_w.weight not in opt.state
    assert net_v1.pipe_mem.mv_proj.weight not in opt.state
    assert net_v1.cv_enc[0].weight in opt.state
    assert len(opt.state) == total_state_before - rep["cleared_opt_state_tensors"]

    # Idempotent second call
    rep2 = migrate_aio_m3_surprise_norm_to_v2(net_v1, policy_ema=net_ema, opt=opt, at_iter=585)
    assert rep2["migrated"] is False
    assert rep2["method"] == "noop"

    # Mismatched policy vs policy_ema rejected on save
    net_ema.surprise_norm_version = SURPRISE_NORM_LEGACY_V1
    net_ema.surprise_mod.norm_version = SURPRISE_NORM_LEGACY_V1
    with pytest.raises(ValueError, match="surprise_norm_version"):
        save_aio_m3_ckpt(str(tmp_path / "bad.pt"), net_v1, policy_ema=net_ema)
