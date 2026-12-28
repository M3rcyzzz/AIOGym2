"""Comprehensive verification suite for AIO M.6 pure-neural model & deploy controller.

Covers:
  1. `M6_SIZES` exact meta-device parameter counts (`small`, `base`, `large`, `xl`).
  2. Bit-exact `forward_seq` == `step` parity (`atol=1e-4` in FP32) across known-sign & dual-slot
     blind MVs on `12x5` and `24x10`, plus chunked continuation & state manipulation ops.
  3. Exact odd symmetry (`atol=1e-5`), blind zero-error neutrality (`|a_pub| < 1e-6`),
     `S_C x S_M` permutation equivariance, and physical-vs-normalized unit invariance.
  4. Strict deploy export/load round-trip, forbidden-key rejection, AST & runtime zero-leakage audit.
  5. `AIOM6PublicController` + `load_m6_controller` via `hflash.bench.plugin.build_controller` on
     `run_dev_720_diagnostic` (`dev-linear-12x5`, `dev-wired-normal-12x5`, `dev-blind-12x5`) & `PublicRunner`.
  6. `AIOM6ControlV1Session` (`aio.control/v1` `ingest` + `suggest`) end-to-end smoke.
  7. `M6AuxPhysicsHeads` forward & `compute_aux_physics_loss` finite gradients into `M6Policy`.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path

import pytest
import torch

from aio.m4.dev_diag_720 import run_dev_720_diagnostic
from aio.m4.wiring_v1_bridge import build_v1_events_from_wiring, build_v1_point_table_from_wiring
from aio.m6 import (
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6_ADAPTER_VERSION,
    M6_ARCH_VERSION,
    M6_SIZES,
    MF_M6,
    AIOM6ControlV1Session,
    AIOM6PublicController,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    compute_aux_physics_loss,
    export_deploy_state_dict,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)
from aio.m6.model import LOG_STD_INIT_BIAS
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.plugin import build_controller
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.work_order import WorkOrderRecipe, compile_work_order

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fast_policy(seed: int = 7, *, activate_zero_inits: bool = True) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(size="custom", d_ch=128, d_edge=32, n_layers=2, n_heads=2, d_ff=256, max_lag=32)
    pol = M6Policy(cfg)
    if activate_zero_inits:
        with torch.no_grad():
            pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02)
            for blk in pol.blocks:
                blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
                blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)
    pol.eval()
    return pol


# ==============================================================================
# 1. M6_SIZES Parameter Counts on Meta Device
# ==============================================================================
def test_m6_sizes_param_counts_on_meta_device() -> None:
    expected_ranges = {
        "small": (7_000_000, 9_000_000),
        "base": (22_000_000, 28_000_000),
        "large": (35_000_000, 45_000_000),
        "xl": (50_000_000, 58_000_000),
        "flagship": (245_000_000, 255_000_000),
    }
    assert set(M6_SIZES.keys()) == set(expected_ranges.keys())
    for size_name, (lo, hi) in expected_ranges.items():
        cfg = M6Config(size=size_name)
        assert cfg.head_dim == 64
        n_params = m6_param_count(cfg)
        assert lo <= n_params <= hi, f"{size_name}: {n_params:,} outside expected [{lo:,}, {hi:,}]"
        if size_name == "flagship":
            assert round(n_params / 1e6) == 250


def test_m6_flagship_up_readout_init_scale_invariance() -> None:
    """Verify exact 2-layer width-invariant μP readout init (`mu_head` + `log_std_head`) on flagship (`d_ch=1536`)."""
    torch.manual_seed(6001)
    pol = M6Policy(M6Config(size="flagship")).eval()
    d_ch = pol.cfg.d_ch
    assert d_ch == 1536

    # 2-layer mu_head: Linear(d, 256, bias=False) -> RMSNorm(256) -> SiLU -> Linear(256, 1)
    assert isinstance(pol.mu_head, torch.nn.Sequential) and len(pol.mu_head) == 4
    assert tuple(pol.mu_head[0].weight.shape) == (256, d_ch)
    assert pol.mu_head[0].bias is None
    assert tuple(pol.mu_head[3].weight.shape) == (1, 256)
    assert float(pol.mu_head[0].weight.std().item()) == pytest.approx(1.0 / math.sqrt(float(d_ch)), rel=0.10)
    assert float(pol.mu_head[3].weight.std().item()) == pytest.approx(0.02 / math.sqrt(256.0), rel=0.20)
    assert float(pol.mu_head[3].weight.norm().item()) == pytest.approx(0.02, rel=0.20)
    assert float(pol.mu_head[3].bias.abs().max().item()) == 0.0

    # Zero-init axial_mix identity residual, interleaved temporal layers (1,3,5,7), GQA n_kv_heads=6
    assert float(pol.edge_pipe.axial_mix[-1].weight.abs().max().item()) == 0.0
    assert float(pol.edge_pipe.axial_mix[-1].bias.abs().max().item()) == 0.0
    assert pol.cfg.use_temporal is True and pol.cfg.n_temp_layers == 4 and pol.cfg.n_kv_heads == 6
    assert [blk.temp_attn is not None for blk in pol.blocks] == [False, True, False, True, False, True, False, True]

    # Scaled gru_out init & log_std_head init
    expected_gru_out_std = 0.02 / math.sqrt(float(d_ch) / 256.0)
    assert float(pol.gru_out.weight.std().item()) == pytest.approx(expected_gru_out_std, rel=0.10)
    expected_ls_std = 0.02 / math.sqrt(float(d_ch))
    assert float(pol.log_std_head.weight.std().item()) == pytest.approx(expected_ls_std, rel=0.15)
    assert float(pol.log_std_head.bias.item()) == pytest.approx(LOG_STD_INIT_BIAS, abs=1e-6)

    # Non-zero step-1 init for pipe_out, edge_to_bias, and learnable prior_bias
    assert float(pol.edge_pipe.pipe_out[-1].weight.std().item()) > 0.0
    assert float(pol.blocks[0].edge_to_bias_c2m.weight.std().item()) > 0.0
    assert float(pol.blocks[0].prior_bias_c2m.mean().item()) == pytest.approx(0.5, abs=1e-6)

    with torch.no_grad():
        g = torch.Generator().manual_seed(6002)
        h_rand = pol.final_norm(torch.randn(128, d_ch, generator=g))
        mu_rms_direct = float(pol.mu_head(h_rand).pow(2).mean().sqrt().item())
        assert 0.002 < mu_rms_direct < 0.04

        B, C, M = 2, 4, 4
        cv_f = torch.randn(B, C, CF_M6, generator=g)
        mv_f = torch.randn(B, M, MF_M6, generator=g)
        pair_prior = torch.zeros(B, C, M, 3)
        cm, mm = torch.ones(B, C), torch.ones(B, M)
        s_sign = torch.ones(B, M)
        dual_mv = torch.zeros(B, M, dtype=torch.bool)
        out = pol.step(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv)
        mu_rms_step = float(out["mu_phys"].pow(2).mean().sqrt().item())
        assert mu_rms_step <= 0.04
    del pol


def test_m6_grad_ckpt_forward_and_backward_parity() -> None:
    """Verify `forward_seq(..., grad_ckpt=True)` matches `grad_ckpt=False` in outputs & gradients."""
    torch.manual_seed(91)
    cfg = M6Config(size="custom", d_ch=128, d_edge=32, n_layers=3, n_heads=2, d_ff=256, max_lag=32)
    pol_a = M6Policy(cfg).train()
    pol_b = M6Policy(cfg).train()
    pol_b.load_state_dict(pol_a.state_dict())

    B, T, C, M = 2, 12, 6, 3
    g = torch.Generator().manual_seed(92)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6, generator=g)
    cm, mm = torch.ones(B, T, C), torch.ones(B, T, M)
    s_sign = torch.ones(B, T, M)
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    dual_mv[:, :, -1] = True
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[:, :, 0, 0] = torch.tensor([1.0, 1.0, 1.0])

    oa = pol_a.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_features=True, grad_ckpt=False)
    ob = pol_b.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_features=True, grad_ckpt=True)
    assert float((oa["a_pub"] - ob["a_pub"]).abs().max().item()) < 1e-5
    assert float((oa["h_cv"] - ob["h_cv"]).abs().max().item()) < 1e-5

    loss_a = oa["a_pub"].square().mean() + oa["log_std_phys"].square().mean() + 0.1 * oa["e_cm_phys"].square().mean()
    loss_b = ob["a_pub"].square().mean() + ob["log_std_phys"].square().mean() + 0.1 * ob["e_cm_phys"].square().mean()
    loss_a.backward()
    loss_b.backward()
    for (na, pa), (nb, pb) in zip(pol_a.named_parameters(), pol_b.named_parameters()):
        assert na == nb and pa.grad is not None and pb.grad is not None
        assert torch.isfinite(pb.grad).all(), f"Non-finite grad on {nb} with grad_ckpt=True"
        assert float((pa.grad - pb.grad).abs().max().item()) < 1e-4, f"Grad mismatch on {nb}"


# ==============================================================================
# 2. Bit-Exact `forward_seq` == `step` Parity (12x5 & 24x10, Known & Dual Blind)
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(12, 5), (24, 10)])
@pytest.mark.parametrize("mode", ["known", "blind", "mixed"])
def test_m6_bit_exact_forward_seq_equals_step(shape_cm: tuple[int, int], mode: str) -> None:
    C, M = shape_cm
    B, T = 2, 20
    pol = _make_fast_policy(seed=13 + C + M, activate_zero_inits=True)

    g = torch.Generator().manual_seed(101 + C * 7 + M)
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
        dual_mv = (mm > 0.5)
        s_sign = torch.ones(B, T, M)
        pair_clean = torch.zeros(B, T, C, M)
    else:
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        dual_mv[:, :, M // 2 :] = (mm[:, :, M // 2 :] > 0.5)
        s_sign = torch.where(dual_mv, torch.ones(B, T, M), torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None, None])
        pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
        pair_clean[:, :, :, M // 2 :] = 0.0

    pair_known = (pair_clean.abs() > 0.5).float()
    pair_prior = torch.stack((pair_clean, pair_known, pair_known), dim=-1)

    with torch.no_grad():
        seq_out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, state=None, return_features=True)
        assert seq_out["h_cv"].shape == (B, T, C, pol.cfg.d_ch)
        assert seq_out["h_mv_phys"].shape == (B, T, M, pol.cfg.d_ch)
        assert seq_out["e_cm_phys"].shape == (B, T, C, M, pol.cfg.d_edge)

        # Run 1-by-1 `step`
        st = pol.init_state(B, C, 2 * M, device="cpu")
        step_mu, step_ls, step_can, step_pub = [], [], [], []
        for t in range(T):
            so = pol.step(cv_f[:, t], mv_f[:, t], pair_prior[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t], st)
            st = so["state"]
            step_mu.append(so["mu_phys"])
            step_ls.append(so["log_std_phys"])
            step_can.append(so["a_can"])
            step_pub.append(so["a_pub"])

        mu_step = torch.stack(step_mu, dim=1)
        ls_step = torch.stack(step_ls, dim=1)
        can_step = torch.stack(step_can, dim=1)
        pub_step = torch.stack(step_pub, dim=1)

        diff_mu = float((seq_out["mu_phys"] - mu_step).abs().max().item())
        diff_ls = float((seq_out["log_std_phys"] - ls_step).abs().max().item())
        diff_pub = float((seq_out["a_pub"] - pub_step).abs().max().item())
        diff_can = float((seq_out["a_can"] - can_step).abs().max().item())
        assert max(diff_mu, diff_ls, diff_pub, diff_can) < 1e-4, (
            f"seq==step mismatch ({C}x{M}, {mode}): mu={diff_mu:.2e}, ls={diff_ls:.2e}, pub={diff_pub:.2e}"
        )

        # Verify two-chunk `forward_seq` continuation parity + state ops (`clone_expand`, `select`, `reset_rows`)
        t_split = T // 2
        o1 = pol.forward_seq(
            cv_f[:, :t_split], mv_f[:, :t_split], pair_prior[:, :t_split],
            cm[:, :t_split], mm[:, :t_split], s_sign[:, :t_split], dual_mv[:, :t_split],
        )
        o2 = pol.forward_seq(
            cv_f[:, t_split:], mv_f[:, t_split:], pair_prior[:, t_split:],
            cm[:, t_split:], mm[:, t_split:], s_sign[:, t_split:], dual_mv[:, t_split:], state=o1["state"],
        )
        diff_chunk = float((o2["a_pub"] - seq_out["a_pub"][:, t_split:]).abs().max().item())
        assert diff_chunk < 1e-4, f"chunked seq continuation mismatch: {diff_chunk:.2e}"

        # Cloned-fork-tree expansion & select_state & reset_state_rows
        st_exp = M6Policy.clone_expand_state(o1["state"], K=3)
        assert st_exp.gru_h.shape[0] == 3 * B
        st_sel = M6Policy.select_state(st_exp, torch.tensor([0, 3]))
        assert torch.allclose(st_sel.edge_ema, o1["state"].edge_ema)
        st_rst = M6Policy.reset_state_rows(o1["state"], torch.tensor([True, False]))
        assert float(st_rst.gru_h[0].abs().max().item()) == 0.0
        assert not bool(st_rst.has_prev[0].item()) and bool(st_rst.has_prev[1].item())
        assert torch.equal(st_rst.edge_ema[1], o1["state"].edge_ema[1])
        assert st_rst.t_k_ring is not None and st_rst.t_filled is not None
        assert float(st_rst.t_k_ring[0].abs().max().item()) == 0.0
        assert int(st_rst.t_filled[0].item()) == 0 and int(st_rst.t_filled[1].item()) == t_split

        # Continuation parity AFTER per-row reset_state_rows (row 0 reset, row 1 intact)!
        o_rst_seq = pol.forward_seq(
            cv_f[:, t_split:], mv_f[:, t_split:], pair_prior[:, t_split:],
            cm[:, t_split:], mm[:, t_split:], s_sign[:, t_split:], dual_mv[:, t_split:], state=st_rst,
        )
        st_rs = st_rst
        rs_steps = []
        for t in range(t_split, T):
            so = pol.step(cv_f[:, t], mv_f[:, t], pair_prior[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t], st_rs)
            st_rs = so["state"]
            rs_steps.append(so["a_pub"])
        diff_rst = float((o_rst_seq["a_pub"] - torch.stack(rs_steps, dim=1)).abs().max().item())
        assert diff_rst < 1e-4, f"post-reset seq==step mismatch: {diff_rst:.2e}"


def test_m6_full_15bin_wraparound_and_multichunk_ema_parity() -> None:
    """Exercise 15 gapless lag bins + RoPE temporal KV-cache ring wraparound (T=160 > W=128) & multi-chunk."""
    torch.manual_seed(19)
    cfg = M6Config(size="custom", d_ch=128, d_edge=16, n_layers=4, n_heads=2, d_ff=256, max_lag=128, temp_window=128)
    pol = M6Policy(cfg).eval()
    assert pol.edge_pipe.n_bins == 15 and pol.edge_pipe.max_lag == 128
    assert pol.cfg.n_temp_layers == 2 and pol.cfg.temp_window == 128
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)

    B, T, C, M = 1, 160, 4, 2
    g = torch.Generator().manual_seed(202)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6, generator=g)
    cm, mm = torch.ones(B, T, C), torch.ones(B, T, M)
    dual_mv = torch.tensor([[[False, True]]]).expand(B, T, M)
    s_sign = torch.tensor([[[-1.0, 1.0]]]).expand(B, T, M)
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[:, :, 0, 0] = torch.tensor([1.0, 1.0, 1.0])

    with torch.no_grad():
        seq_out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv)
        st = pol.init_state(B, C, 2 * M, "cpu")
        step_pub = []
        for t in range(T):
            so = pol.step(cv_f[:, t], mv_f[:, t], pair_prior[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t], st)
            st = so["state"]
            step_pub.append(so["a_pub"])
        diff = float((seq_out["a_pub"] - torch.stack(step_pub, dim=1)).abs().max().item())
        assert diff < 1e-4, f"15-bin + RoPE T=160 > W=128 wraparound seq==step diff={diff:.3e} >= 1e-4"
        assert st.filled == 128 and st.step_count == T
        assert st.t_filled is not None and int(st.t_filled[0].item()) == 128

        # Multi-chunk forward_seq continuation across wraparound boundary (90 + 70 = 160 > 128)!
        c1 = pol.forward_seq(cv_f[:, :90], mv_f[:, :90], pair_prior[:, :90], cm[:, :90], mm[:, :90], s_sign[:, :90], dual_mv[:, :90])
        c2 = pol.forward_seq(cv_f[:, 90:], mv_f[:, 90:], pair_prior[:, 90:], cm[:, 90:], mm[:, 90:], s_sign[:, 90:], dual_mv[:, 90:], state=c1["state"])
        diff_c = float((c2["a_pub"] - seq_out["a_pub"][:, 90:]).abs().max().item())
        assert diff_c < 1e-4, f"T=160 multi-chunk wraparound seq diff={diff_c:.3e} >= 1e-4"


# ==============================================================================
# 3. Exact Odd Symmetry, Blind Zero-Error Neutrality & Unit/Permutation Invariance
# ==============================================================================
def _make_synthetic_obs(B: int, C: int, M: int, *, blind: bool = False, centered_zero_err: bool = False) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(77 + int(blind) * 13)
    if centered_zero_err:
        y = torch.zeros(B, C)
        py = torch.zeros(B, C)
        tgt = torch.zeros(B, C)
        u = torch.zeros(B, M)
        pu = torch.zeros(B, M)
        pa = torch.zeros(B, M)
    else:
        y = torch.randn(B, C, generator=g) * 1.5
        py = y - torch.randn(B, C, generator=g) * 0.3
        tgt = torch.randn(B, C, generator=g) * 0.5
        u = torch.randn(B, M, generator=g).clamp(-0.7, 0.7)
        pu = (u - torch.randn(B, M, generator=g) * 0.15).clamp(-0.9, 0.9)
        pa = torch.randn(B, M, generator=g).clamp(-0.8, 0.8)

    obs: dict[str, torch.Tensor] = {
        "cv_value": y,
        "cv_prev": py,
        "cv_target": tgt,
        "cv_prev_target": tgt.clone(),
        "cv_lo": tgt - 2.0,
        "cv_hi": tgt + 2.0,
        "cv_band": torch.ones(B, C),
        "cv_tol": torch.full((B, C), 0.25),
        "cv_mask": torch.ones(B, C),
        "cv_is_tracked": torch.ones(B, C),
        "cv_is_zone": torch.zeros(B, C),
        "cv_is_dv": torch.zeros(B, C),
        "cv_known": torch.ones(B, C),
        "cv_age": torch.zeros(B, C),
        "cv_priority": torch.ones(B, C),
        "mv_pos": u,
        "mv_prev_pos": pu,
        "mv_lo": torch.full((B, M), -1.0),
        "mv_hi": torch.full((B, M), 1.0),
        "mv_slew": torch.full((B, M), 0.25),
        "mv_slew_nom": torch.full((B, M), 0.25),
        "mv_mask": torch.ones(B, M),
        "pairing": torch.zeros(B, C, M),
        "pair_sign": torch.zeros(B, C, M),
        "gain_sign": torch.zeros(B, M),
        "dt": torch.ones(B),
    }
    if not blind:
        gs = torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None].expand(B, M).clone()
        gs[:, -1] = 0.0  # include one blind MV alongside known-sign MVs!
        obs["gain_sign"] = gs
        for j in range(M):
            obs["pairing"][:, j, j] = 1.0
            obs["pair_sign"][:, j, j] = 1.0 if (j % 2 == 0) else -1.0
    return obs, pa


def _flip_mv_sign_and_rails(obs: dict[str, torch.Tensor], pa: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Reflect MV coordinates, rail headrooms, achieved/sat readbacks, gain_sign, and pair_sign."""
    out = {k: v.clone() for k, v in obs.items()}
    u_sum = out["mv_lo"] + out["mv_hi"]
    out["mv_pos"] = u_sum - out["mv_pos"]
    out["mv_prev_pos"] = u_sum - out["mv_prev_pos"]
    out["gain_sign"] = -out["gain_sign"]
    if "pair_sign" in out:
        out["pair_sign"] = -out["pair_sign"]
    return out, -pa


def test_m6_exact_odd_symmetry_blind_zero_and_invariances() -> None:
    pol = _make_fast_policy(seed=29, activate_zero_inits=True)
    B, C, M = 2, 8, 4

    with torch.no_grad():
        # A. Exact odd symmetry on mixed known-sign + blind MVs across multi-step rollout!
        st_a = pol.init_state(B, C, 2 * M, "cpu")
        st_b = pol.init_state(B, C, 2 * M, "cpu")
        tr_a = tr_b = None
        max_sym_diff = 0.0
        for k in range(5):
            obs_a, pa_a = _make_synthetic_obs(B, C, M, blind=(k % 2 == 1), centered_zero_err=False)
            obs_b, pa_b = _flip_mv_sign_and_rails(obs_a, pa_a)
            if tr_a is not None:
                tr_a = tr_a.with_prev_act(pa_a)
                tr_b = tr_b.with_prev_act(pa_b)
            fa = extract_m6_step_features(obs_a, tr_a, units="normalized")
            fb = extract_m6_step_features(obs_b, tr_b, units="normalized")
            oa = pol.step(*fa[:7], st_a)
            ob = pol.step(*fb[:7], st_b)
            st_a, st_b = oa["state"], ob["state"]
            tr_a, tr_b = fa[7], fb[7]
            max_sym_diff = max(max_sym_diff, float((oa["a_pub"] + ob["a_pub"]).abs().max().item()))
            assert float((oa["log_std_phys"] - ob["log_std_phys"]).abs().max().item()) < 1e-5
        assert max_sym_diff < 1e-5, f"Odd-symmetry |a_pub + a_pub_flip| = {max_sym_diff:.3e} >= 1e-5"

        # B. Exact blind zero-error neutrality: |a_pub| < 1e-6 (and even with non-zero CV error on centered blind MVs!)
        obs_zero, _ = _make_synthetic_obs(B, C, M, blind=True, centered_zero_err=True)
        fz = extract_m6_step_features(obs_zero, None, units="normalized")
        oz = pol.step(*fz[:7])
        assert float(oz["mu_phys"].abs().max().item()) < 1e-6
        assert float(oz["a_pub"].abs().max().item()) < 1e-6

        obs_nz_cv = {k: v.clone() for k, v in obs_zero.items()}
        obs_nz_cv["cv_value"] = torch.full((B, C), 2.5)
        fnz = extract_m6_step_features(obs_nz_cv, None, units="normalized")
        onz = pol.step(*fnz[:7])
        assert float(onz["a_pub"].abs().max().item()) < 1e-6

        # C. Flipping 2D pair_sign on centered blind MVs with non-zero CV error strictly negates a_pub!
        obs_p = {k: v.clone() for k, v in obs_nz_cv.items()}
        obs_p["pair_sign"][:, 0, 0] = 1.0
        obs_p["pairing"][:, 0, 0] = 1.0
        obs_n = {k: v.clone() for k, v in obs_p.items()}
        obs_n["pair_sign"] = -obs_p["pair_sign"]
        fp = extract_m6_step_features(obs_p, None, units="normalized")
        fn = extract_m6_step_features(obs_n, None, units="normalized")
        op = pol.step(*fp[:7])
        on_ = pol.step(*fn[:7])
        assert float((op["a_pub"] + on_["a_pub"]).abs().max().item()) < 1e-5

        # D. Exact S_C x S_M slot-permutation equivariance
        obs_base, _ = _make_synthetic_obs(B, C, M, blind=False)
        perm_c = torch.tensor([3, 0, 5, 1, 7, 2, 6, 4])
        perm_m = torch.tensor([2, 0, 3, 1])
        obs_perm = dict(obs_base)
        for k in ("cv_value", "cv_prev", "cv_target", "cv_prev_target", "cv_lo", "cv_hi", "cv_band", "cv_tol",
                  "cv_mask", "cv_is_tracked", "cv_is_zone", "cv_is_dv", "cv_known", "cv_age", "cv_priority"):
            obs_perm[k] = obs_base[k][:, perm_c]
        for k in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_slew", "mv_slew_nom", "mv_mask", "gain_sign"):
            obs_perm[k] = obs_base[k][:, perm_m]
        for k in ("pairing", "pair_sign"):
            obs_perm[k] = obs_base[k][:, perm_c][:, :, perm_m]
        f0 = extract_m6_step_features(obs_base, None, units="normalized")
        f1 = extract_m6_step_features(obs_perm, None, units="normalized")
        a0 = pol.step(*f0[:7])["a_pub"]
        a1 = pol.step(*f1[:7])["a_pub"]
        assert float((a0[:, perm_m] - a1).abs().max().item()) < 1e-5


# ==============================================================================
# 4. Deploy Checkpoint Round-Trip, Forbidden-Key Rejection & Zero-Leakage Audit
# ==============================================================================
def test_m6_deploy_checkpoint_and_zero_leakage_audit(tmp_path: Path) -> None:
    # A. AST audit of aio/m6/controller.py: ZERO formulas, ZERO simulator/oracle/aux references
    src = (REPO_ROOT / "aio/m6/controller.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="aio/m6/controller.py")
    forbidden_pkgs = {"scipy", "cvxpy", "osqp", "quadprog", "ecos", "scs", "casadi"}
    forbidden_syms = {"ProcessBatch", "SimState", "OracleNMPC", "ExactLinearNow", "M6AuxPhysicsHeads"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] not in forbidden_pkgs
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden_pkgs
            for a in node.names:
                assert a.name not in forbidden_syms
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_syms
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_syms

    # B. Clean export / save / load round-trip
    pol = _make_fast_policy(seed=41)
    sd = pol.export_deploy_state_dict()
    assert len(sd) > 0
    for k in sd:
        for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
            assert frag not in k.lower()

    ckpt = tmp_path / "m6_deploy.pt"
    pol.save_deploy_checkpoint(ckpt, checkpoint_step=12)
    loaded, meta = load_deploy_checkpoint(ckpt, device="cpu")
    assert meta["arch"] == M6_ARCH_VERSION
    assert meta["checkpoint_step"] == 12
    for k, v in sd.items():
        assert torch.equal(v, loaded.state_dict()[k])

    # C. Reject ANY forbidden train-only key in state_dict or top-level payload
    for bad_frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
        bad_sd = dict(sd)
        bad_sd[f"{bad_frag}_head.weight"] = torch.zeros(1)
        bad_p = tmp_path / f"bad_sd_{bad_frag}.pt"
        torch.save({"config": pol.cfg.to_dict(), "state_dict": bad_sd}, bad_p)
        with pytest.raises(ValueError, match="forbidden training-only key"):
            load_deploy_checkpoint(bad_p, device="cpu")

        bad_top = tmp_path / f"bad_top_{bad_frag}.pt"
        torch.save({"config": pol.cfg.to_dict(), "state_dict": sd, f"{bad_frag}_state": {}}, bad_top)
        with pytest.raises(ValueError, match="forbidden training-only section"):
            load_deploy_checkpoint(bad_top, device="cpu")

    # D. Runtime object-graph isolation on AIOM6PublicController
    ctl = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical")
    assert ctl.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl) is None


# ==============================================================================
# 5. Real DEV-720 Diagnostic (`linear`, `wired-normal`, `blind`), Plugin & PublicRunner
# ==============================================================================
def test_m6_controller_dev_diag_720_plugin_and_public_runner(tmp_path: Path) -> None:
    pol = _make_fast_policy(seed=53)
    ckpt = tmp_path / "m6_plugin.pt"
    save_deploy_checkpoint(pol, ckpt, checkpoint_step=5)

    # A. Load via hflash.bench.plugin.build_controller
    ctl, plugin_meta = build_controller("aio.m6.controller:load_m6_controller", arg=str(ckpt), device="cpu")
    assert isinstance(ctl, AIOM6PublicController)
    assert ctl.PRIVILEGED is False
    assert plugin_meta["privileged"] is False
    assert _contains_forbidden_ref(ctl) is None

    # B. Run real run_dev_720_diagnostic across linear, wired-normal, and blind suites!
    report = run_dev_720_diagnostic(
        ctl,
        controller_meta=plugin_meta,
        suites=("dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"),
        steps=24,
        n_scale=0.25,
        device="cpu",
        units="physical",
        probe_steps=4,
        prehistory_steps=8,
        calm=True,
    )
    assert report["schema"] == "aio-dev-720-diag/1.0"
    assert report["pure_dev_only"] is True
    assert set(report["suites"].keys()) == {"dev-linear-12x5", "dev-wired-normal-12x5", "dev-blind-12x5"}
    for sname in ("dev-linear-12x5", "dev-wired-normal-12x5"):
        lbl = report["suites"][sname]["full_window_label"]
        assert report["suites"][sname]["windows"][lbl]["mean_loss"] is not None
    assert set(report["suites"]["dev-blind-12x5"]["arms"].keys()) == {
        "real_history", "permuted_history", "standalone_archive",
        "no_probe", "equal_budget_uninformative", "allow_probe",
    }
    assert _contains_forbidden_ref(ctl) is None

    # C. PublicRunner physical vs normalized exact invariance (< 1e-5) + restart(failed_mask)
    batch = PR.build(3, seed=61, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    ctl_p = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical")
    ctl_n = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="normalized")
    rp = PublicRunner(units="physical").run(batch, ctl_p, steps=12)
    rn = PublicRunner(units="normalized").run(batch, ctl_n, steps=12)
    assert torch.isfinite(rp.unit_losses).all() and torch.isfinite(rn.unit_losses).all()

    st_p = reset(batch, calm=True)
    st_n = st_p.clone()
    ctl_p.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_n.reset(batch.public_spec(units="normalized", unpaired=False))
    max_unit_diff = 0.0
    for k in range(8):
        if k == 4:
            ctl_p.restart(torch.tensor([True, False, False]))
            ctl_n.restart(torch.tensor([True, False, False]))
        op = observe(batch, st_p, k, units="physical")
        on = observe(batch, st_n, k, units="normalized")
        ap, an = ctl_p.act(op), ctl_n.act(on)
        max_unit_diff = max(max_unit_diff, float((ap - an).abs().max().item()))
        st_p, _ = step(batch, st_p, ap, k, calm=True, unpermute=True)
        st_n, _ = step(batch, st_n, an, k, calm=True, unpermute=True)
    assert max_unit_diff < 1e-5, f"physical vs normalized max diff = {max_unit_diff:.3e}"

    # D. Unbatched 1-D Obs smoke check (single-plant deployment path)
    obs_1d = {k: (v[0] if isinstance(v, torch.Tensor) and v.ndim >= 2 else (v[0] if isinstance(v, torch.Tensor) and v.shape[0] == batch.n else v)) for k, v in observe(batch, reset(batch, calm=True), 0, units="physical").items()}
    ctl_1d = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical")
    ctl_1d.reset(batch.public_spec(units="physical", unpaired=False))
    a_1d = ctl_1d.act(obs_1d)
    assert a_1d.ndim == 1 and a_1d.shape[0] == batch.nmv and torch.isfinite(a_1d).all()


# ==============================================================================
# 6. AIOM6ControlV1Session (`aio.control/v1` ingest + suggest) End-to-End Smoke
# ==============================================================================
def test_m6_control_v1_session_end_to_end_smoke(tmp_path: Path) -> None:
    pol = _make_fast_policy(seed=71)
    ckpt = tmp_path / "m6_v1.pt"
    save_deploy_checkpoint(pol, ckpt)

    wo = compile_work_order(
        PR.build(2, seed=73, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True),
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.5,
            plan_steps=12,
        ),
        seed=73,
    )
    batch = wo.batch
    st = wo.initial_state.clone()
    obs0 = observe(batch, st, 0, units="physical")
    pt = build_v1_point_table_from_wiring("m6_test_site", batch, obs0, episode=0, units="physical")
    session = AIOM6ControlV1Session.from_checkpoint(pt, ckpt, device="cpu", decision_mode="shadow")
    assert session.PRIVILEGED is False
    assert _contains_forbidden_ref(session) is None

    t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    dt_s = float(obs0["dt"][0].item())
    evs0 = build_v1_events_from_wiring(batch, obs0, st, episode=0, ts=t0, dt_s=dt_s)
    session.ingest(evs0)
    dec0 = session.suggest(t0)
    dec0_rep = session.suggest(t0)  # same-tick idempotency
    assert dec0 == dec0_rep
    assert dec0["interface_version"] == "aio.control/v1"
    assert dec0["adapter_version"] == M6_ADAPTER_VERSION
    assert dec0["input_transform_version"] == M6_ARCH_VERSION
    assert len(dec0["moves"]) == len(pt["mv"])
    for m_dec in dec0["moves"].values():
        assert m_dec["status"] in ("suggest", "hold")
        assert abs(float(m_dec["move"])) <= 1.0 + 1e-6

    # Advance plant 1 step and ingest tick 1
    zero_a = torch.zeros((batch.n, batch.nmv), dtype=batch.dtype)
    st1, _ = step(batch, st, zero_a, 0, calm=True, unpermute=True)
    obs1 = observe(batch, st1, 1, units="physical")
    t1 = t0 + timedelta(seconds=dt_s)
    session.ingest(build_v1_events_from_wiring(batch, obs1, st1, episode=0, ts=t1, dt_s=dt_s))
    dec1 = session.suggest(t1)
    assert dec1["interface_version"] == "aio.control/v1"
    session.clear_context()


# ==============================================================================
# 7. M6AuxPhysicsHeads Forward & Loss Finite Gradients
# ==============================================================================
def test_m6_aux_physics_heads_forward_and_loss_gradients() -> None:
    torch.manual_seed(83)
    cfg = M6Config(size="custom", d_ch=128, d_edge=32, n_layers=2, n_heads=2, d_ff=256, max_lag=32)
    pol = M6Policy(cfg)
    aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge)

    B, T, C, M = 2, 18, 6, 3
    cv_f = torch.randn(B, T, C, CF_M6)
    mv_f = torch.randn(B, T, M, MF_M6)
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    s_sign = torch.ones(B, T, M)
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    dual_mv[:, :, -1] = True
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[:, :, 0, 0] = torch.tensor([1.0, 1.0, 1.0])

    out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_features=True)
    # e_cm_phys has clean O(1) RMS from step 0 via edge_out_norm
    e_rms = float(out["e_cm_phys"].pow(2).mean().sqrt().item())
    assert 0.5 < e_rms < 1.5, f"Expected O(1) e_cm_phys RMS, got {e_rms:.3f}"

    # pair_pred MUST depend strictly on e_cm_phys (ZERO (h_cv, h_mv) short-circuit!)
    preds = aux(out["h_cv"], out["h_mv_phys"], out["e_cm_phys"])
    preds_perturbed_nodes = aux(out["h_cv"] + 5.0, out["h_mv_phys"] - 5.0, out["e_cm_phys"])
    assert torch.equal(preds["pair_pred"], preds_perturbed_nodes["pair_pred"]), (
        "M6AuxPhysicsHeads.pair_pred MUST depend strictly on e_cm_phys (zero h_cv/h_mv bypass)"
    )
    assert preds["pair_pred"].shape == (B, T, C, M, 9)
    assert preds["cv_pred"].shape == (B, T, C, 4)
    assert preds["mv_pred"].shape == (B, T, M, 6)
    assert float(preds["pair_pred"][..., 0].abs().max().item()) <= 1.0 + 1e-6
    assert float(preds["mv_pred"][..., :5].abs().max().item()) <= 1.0 + 1e-6

    targets = {
        "keff": torch.randn(B, T, C, M) * 0.8,
        "dead_norm": torch.rand(B, T, C, M),
        "sprof": torch.randn(B, T, C, M, 4),
        "is_rhp": (torch.rand(B, T, C, M) > 0.8).float(),
        "is_frozen": (torch.rand(B, T, C) > 0.85).float(),
        "err_true": torch.randn(B, T, C),
        "in_flight_eff": torch.randn(B, T, C),
        "dist_eff": torch.randn(B, T, C),
        "a_fut": torch.tanh(torch.randn(B, T, M, 5)),
        "is_stuck": (torch.rand(B, T, M) > 0.85).float(),
    }
    masks = {
        "cv_mask": cm,
        "mv_mask": mm,
        "is_unpub": torch.ones(B, T, C, M, dtype=torch.bool),
        "has_linear": torch.ones(B),
    }
    loss, ldict = compute_aux_physics_loss(preds, targets, masks, plan_coef=0.8)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert all(isinstance(v, float) for v in ldict.values())

    # Backprop both policy readout and aux loss to verify finite gradients across all params
    total = loss + out["a_pub"].square().mean() + out["log_std_phys"].square().mean()
    total.backward()
    for name, p in list(pol.named_parameters()) + list(aux.named_parameters()):
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


# ==============================================================================
# 8. V3 Scale-Invariance (12x5 / 24x10 / 48x20) & `use_temporal=False` Toggle
# ==============================================================================
def test_m6_v3_scale_invariance_and_temporal_toggle() -> None:
    import hflash
    from aio.m6.model import _expand_m6_dual_slots

    # Clean `use_temporal=False` toggle for backward-compatible differentiation
    cfg_not = M6Config(size="small", use_temporal=False)
    pol_not = M6Policy(cfg_not).eval()
    assert cfg_not.n_temp_layers == 0 and all(blk.temp_attn is None for blk in pol_not.blocks)
    st_not = pol_not.init_state(2, 4, 4, "cpu")
    assert st_not.t_k_ring is None and st_not.t_v_ring is None and st_not.t_filled is None

    torch.manual_seed(6001)
    pol = M6Policy(M6Config(size="small")).eval()
    stats: dict[str, tuple[float, float, float, float]] = {}
    for shape_str in ("12x5", "24x10", "48x20"):
        b = hflash.build(2, seed=6001, dims=shape_str, family="standard_v2", device="cpu", permute_slots=True)
        st = reset(b, calm=False)
        obs = observe(b, st, 0, units="normalized")
        cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, _ = extract_m6_step_features(obs, None, units="normalized")
        B, C, _ = cv_f.shape
        M = mv_f.shape[1]
        Ms = 2 * M
        with torch.no_grad():
            mv_slot, prior_slot, mm_slot, w_slot = _expand_m6_dual_slots(mv_f, pair_prior, mm, dual_mv, s_sign)
            x0, on = pol._embed_nodes(cv_f, mv_slot, cm, mm_slot)
            ep = pol.edge_pipe
            pm = (cm[..., :, None] * mm_slot[..., None, :])[..., None]
            ema0 = torch.zeros(B, C, Ms, ep.c_ema)
            e_cm0 = ep.edge_proj(torch.cat((ema0, prior_slot), dim=-1)) * pm
            inv_c = cm.sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            inv_m = w_slot.sum(dim=-1).clamp_min(1.0).reciprocal()[..., None, None, None]
            e_cv_ctx = (e_cm0 * cm[..., :, None, None]).sum(dim=-3, keepdim=True) * inv_c
            e_mv_ctx = (e_cm0 * w_slot[..., None, :, None]).sum(dim=-2, keepdim=True) * inv_m
            act_e = pm.squeeze(-1) > 0.5
            s0 = float(e_cm0[act_e].pow(2).mean().item())
            sc = float(e_cv_ctx.expand_as(e_cm0)[act_e].pow(2).mean().item())
            sm = float(e_mv_ctx.expand_as(e_cm0)[act_e].pow(2).mean().item())
            self_share = 100.0 * s0 / max(1e-12, s0 + sc + sm)

            m_bins = torch.randn(B, Ms, ep.d_pipe, generator=torch.Generator().manual_seed(7))
            e_cm, _ = ep._finish_edge_pipe(ema0, prior_slot, m_bins, cm, mm_slot, w_slot, torch.float32)
            w_kern = ep.pipe_edge_kern(ep.pipe_edge_norm(e_cm)) * pm
            pipe_raw = torch.einsum("...ijd,...jd->...id", w_kern, m_bins * w_slot[..., None]) * inv_m[..., 0]
            pipe_rms = float(pipe_raw[cm > 0.5].pow(2).mean().sqrt().item())

            blk = pol.blocks[0]
            _, _, ic, im, _ = pol._graph_aux_inputs(cm, mm_slot, w_slot, torch.float32)
            en = blk.norm_edge(e_cm)
            xb = blk.norm_bi(x0)
            msg_c2m = torch.einsum("ncmd,ncd->nmd", en, blk.v_cv_proj(xb[:, :C]) * cm[..., None]) * ic
            msg_m2c = torch.einsum("ncmd,nmd->ncd", en, blk.v_mv_proj(xb[:, C:]) * w_slot[..., None]) * im
            c2m_rms = float(msg_c2m[mm_slot > 0.5].pow(2).mean().sqrt().item())
            m2c_rms = float(msg_m2c[cm > 0.5].pow(2).mean().sqrt().item())
            stats[shape_str] = (self_share, c2m_rms, m2c_rms, pipe_rms)

    for sh, (ss, _, _, _) in stats.items():
        assert 30.0 <= ss <= 42.0, f"{sh}: self-edge share {ss:.1f}% outside [30%, 42%]"
    for idx, label in ((1, "msg_c2m"), (2, "msg_m2c")):
        vals = [stats[sh][idx] for sh in ("12x5", "24x10", "48x20")]
        assert max(vals) / max(min(vals), 1e-8) < 1.25, f"{label} drifted across sizes: {vals}"
    assert stats["48x20"][3] <= 1.25 * stats["12x5"][3], f"pipe_raw blew up on 48x20: {stats}"


# ==============================================================================
# 9. AIO M.6.1 Selective Null-Slot Cross-Loop Aggregation & SDPA Sink Key
# ==============================================================================
def _make_fast_selective_policy(seed: int = 107, *, activate_zero_inits: bool = True) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom", d_ch=128, d_edge=32, n_layers=2, n_heads=2, d_ff=256, max_lag=32,
        selective_graph=True,
    )
    pol = M6Policy(cfg)
    if activate_zero_inits:
        with torch.no_grad():
            pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
            pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02)
            assert pol.edge_pipe.pipe_sel is not None
            pol.edge_pipe.pipe_sel.weight.normal_(0.0, 0.2)
            for blk in pol.blocks:
                blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
                blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)
                assert blk.sel_c2m is not None and blk.sel_m2c is not None
                assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
                blk.sel_c2m.weight.normal_(0.0, 0.2)
                blk.sel_m2c.weight.normal_(0.0, 0.2)
                blk.attn_sink_k.normal_(0.0, 0.2)
                blk.attn_sink_bias.normal_(0.0, 0.3)
    pol.eval()
    return pol


@pytest.mark.parametrize("shape_cm", [(12, 5), (24, 10)])
@pytest.mark.parametrize("mode", ["known", "blind", "mixed"])
def test_m61_selective_graph_bit_exact_forward_seq_equals_step(shape_cm: tuple[int, int], mode: str) -> None:
    """Verify exact `forward_seq == step` bit-parity (< 1e-4 FP32) & chunked continuation for `selective_graph=True`."""
    C, M = shape_cm
    B, T = 2, 16
    pol = _make_fast_selective_policy(seed=313 + C + M, activate_zero_inits=True)

    g = torch.Generator().manual_seed(401 + C * 7 + M)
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
        dual_mv = (mm > 0.5)
        s_sign = torch.ones(B, T, M)
        pair_clean = torch.zeros(B, T, C, M)
    else:
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
        dual_mv[:, :, M // 2 :] = (mm[:, :, M // 2 :] > 0.5)
        s_sign = torch.where(dual_mv, torch.ones(B, T, M), torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None, None])
        pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
        pair_clean[:, :, :, M // 2 :] = 0.0

    pair_known = (pair_clean.abs() > 0.5).float()
    pair_prior = torch.stack((pair_clean, pair_known, pair_known), dim=-1)

    with torch.no_grad():
        seq_out = pol.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, state=None, return_features=True)
        st = pol.init_state(B, C, 2 * M, device="cpu")
        step_mu, step_ls, step_can, step_pub = [], [], [], []
        for t in range(T):
            so = pol.step(cv_f[:, t], mv_f[:, t], pair_prior[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t], st)
            st = so["state"]
            step_mu.append(so["mu_phys"])
            step_ls.append(so["log_std_phys"])
            step_can.append(so["a_can"])
            step_pub.append(so["a_pub"])

        diff_mu = float((seq_out["mu_phys"] - torch.stack(step_mu, dim=1)).abs().max().item())
        diff_ls = float((seq_out["log_std_phys"] - torch.stack(step_ls, dim=1)).abs().max().item())
        diff_can = float((seq_out["a_can"] - torch.stack(step_can, dim=1)).abs().max().item())
        diff_pub = float((seq_out["a_pub"] - torch.stack(step_pub, dim=1)).abs().max().item())
        assert max(diff_mu, diff_ls, diff_can, diff_pub) < 1e-4, (
            f"M.6.1 seq==step mismatch ({C}x{M}, {mode}): mu={diff_mu:.2e}, ls={diff_ls:.2e}, pub={diff_pub:.2e}"
        )

        # Two-chunk continuation parity
        t_split = T // 2
        o1 = pol.forward_seq(
            cv_f[:, :t_split], mv_f[:, :t_split], pair_prior[:, :t_split],
            cm[:, :t_split], mm[:, :t_split], s_sign[:, :t_split], dual_mv[:, :t_split],
        )
        o2 = pol.forward_seq(
            cv_f[:, t_split:], mv_f[:, t_split:], pair_prior[:, t_split:],
            cm[:, t_split:], mm[:, t_split:], s_sign[:, t_split:], dual_mv[:, t_split:], state=o1["state"],
        )
        assert float((o2["a_pub"] - seq_out["a_pub"][:, t_split:]).abs().max().item()) < 1e-4


def test_m61_selective_graph_odd_symmetry_dual_slot_invariance_and_grad_ckpt() -> None:
    """Verify exact odd symmetry, blind neutrality, permutation equivariance, dual-slot invariance, and grad_ckpt."""
    pol = _make_fast_selective_policy(seed=329, activate_zero_inits=True)
    B, C, M = 2, 8, 4

    with torch.no_grad():
        # A. Exact odd symmetry on mixed known-sign + blind dual-slot MVs across multi-step rollout
        st_a = pol.init_state(B, C, 2 * M, "cpu")
        st_b = pol.init_state(B, C, 2 * M, "cpu")
        tr_a = tr_b = None
        max_sym_diff = 0.0
        for k in range(5):
            obs_a, pa_a = _make_synthetic_obs(B, C, M, blind=(k % 2 == 1), centered_zero_err=False)
            obs_b, pa_b = _flip_mv_sign_and_rails(obs_a, pa_a)
            if tr_a is not None:
                tr_a = tr_a.with_prev_act(pa_a)
                tr_b = tr_b.with_prev_act(pa_b)
            fa = extract_m6_step_features(obs_a, tr_a, units="normalized")
            fb = extract_m6_step_features(obs_b, tr_b, units="normalized")
            oa = pol.step(*fa[:7], st_a)
            ob = pol.step(*fb[:7], st_b)
            st_a, st_b = oa["state"], ob["state"]
            tr_a, tr_b = fa[7], fb[7]
            max_sym_diff = max(max_sym_diff, float((oa["a_pub"] + ob["a_pub"]).abs().max().item()))
            assert float((oa["log_std_phys"] - ob["log_std_phys"]).abs().max().item()) < 1e-4
        assert max_sym_diff < 1e-4, f"M.6.1 odd-symmetry |a_pub + a_pub_flip| = {max_sym_diff:.3e} >= 1e-4"

        # B. Exact blind zero-error neutrality & pair_sign reflection odd symmetry
        obs_zero, _ = _make_synthetic_obs(B, C, M, blind=True, centered_zero_err=True)
        fz = extract_m6_step_features(obs_zero, None, units="normalized")
        oz = pol.step(*fz[:7])
        assert float(oz["mu_phys"].abs().max().item()) < 1e-6
        assert float(oz["a_pub"].abs().max().item()) < 1e-6

        obs_p = {k: v.clone() for k, v in obs_zero.items()}
        obs_p["cv_value"] = torch.full((B, C), 2.5)
        obs_p["pair_sign"][:, 0, 0] = 1.0
        obs_p["pairing"][:, 0, 0] = 1.0
        obs_n = {k: v.clone() for k, v in obs_p.items()}
        obs_n["pair_sign"] = -obs_p["pair_sign"]
        op = pol.step(*extract_m6_step_features(obs_p, None, units="normalized")[:7])
        on_ = pol.step(*extract_m6_step_features(obs_n, None, units="normalized")[:7])
        assert float((op["a_pub"] + on_["a_pub"]).abs().max().item()) < 1e-5

        # C. Exact dual-slot expansion invariance of log(w_slot) in msg_m2c:
        #    Single slot (w_slot=1.0) vs duplicated identical dual slots (w_slot=0.5 + 0.5) MUST yield identical CV outputs!
        blk = pol.blocks[0]
        g = torch.Generator().manual_seed(331)
        x_cv = torch.randn(1, 3, pol.cfg.d_ch, generator=g)
        x_mv_one = torch.randn(1, 1, pol.cfg.d_ch, generator=g)
        e_one = torch.randn(1, 3, 1, pol.cfg.d_edge, generator=g)
        hp_one = torch.tensor([[[1.0], [0.0], [0.0]]])
        cm_1 = torch.ones(1, 3)

        # Known-sign single slot: [active (w=1.0), inactive (w=0.0)]
        x_s = torch.cat((x_cv, x_mv_one, torch.zeros_like(x_mv_one)), dim=1)
        e_s = torch.cat((e_one, torch.zeros_like(e_one)), dim=2)
        hp_s = torch.cat((hp_one, torch.zeros_like(hp_one)), dim=2)
        mm_s, w_s = torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])
        on_s, klm_s, ic_s, im_s, ln_s = pol._graph_aux_inputs(cm_1, mm_s, w_s, torch.float32)
        out_single = blk._spatial_and_ffn(x_s, e_s, hp_s, cm_1, mm_s, w_s, on_s, klm_s, ic_s, im_s, ln_s)

        # Dual-slot identical copy: [active (w=0.5), active (w=0.5)]
        x_d = torch.cat((x_cv, x_mv_one, x_mv_one), dim=1)
        e_d = torch.cat((e_one, e_one), dim=2)
        hp_d = torch.cat((hp_one, hp_one), dim=2)
        mm_d, w_d = torch.tensor([[1.0, 1.0]]), torch.tensor([[0.5, 0.5]])
        on_d, klm_d, ic_d, im_d, _ = pol._graph_aux_inputs(cm_1, mm_d, w_d, torch.float32)
        # Use same log_n to isolate exact softmax & log(w_slot) invariance across both SDPA and msg_m2c!
        out_dual = blk._spatial_and_ffn(x_d, e_d, hp_d, cm_1, mm_d, w_d, on_d, klm_d, ic_d, im_d, ln_s)
        assert float((out_single[:, :3] - out_dual[:, :3]).abs().max().item()) < 1e-5
        assert float((out_single[:, 3] - out_dual[:, 3]).abs().max().item()) < 1e-5
        assert float((out_dual[:, 3] - out_dual[:, 4]).abs().max().item()) < 1e-5

        # D. Exact S_C x S_M permutation equivariance
        obs_base, _ = _make_synthetic_obs(B, C, M, blind=False)
        perm_c = torch.tensor([3, 0, 5, 1, 7, 2, 6, 4])
        perm_m = torch.tensor([2, 0, 3, 1])
        obs_perm = dict(obs_base)
        for k in ("cv_value", "cv_prev", "cv_target", "cv_prev_target", "cv_lo", "cv_hi", "cv_band", "cv_tol",
                  "cv_mask", "cv_is_tracked", "cv_is_zone", "cv_is_dv", "cv_known", "cv_age", "cv_priority"):
            obs_perm[k] = obs_base[k][:, perm_c]
        for k in ("mv_pos", "mv_prev_pos", "mv_lo", "mv_hi", "mv_slew", "mv_slew_nom", "mv_mask", "gain_sign"):
            obs_perm[k] = obs_base[k][:, perm_m]
        for k in ("pairing", "pair_sign"):
            obs_perm[k] = obs_base[k][:, perm_c][:, :, perm_m]
        a0 = pol.step(*extract_m6_step_features(obs_base, None, units="normalized")[:7])["a_pub"]
        a1 = pol.step(*extract_m6_step_features(obs_perm, None, units="normalized")[:7])["a_pub"]
        assert float((a0[:, perm_m] - a1).abs().max().item()) < 1e-5

    # E. grad_ckpt=True forward & backward parity and finite gradients across ALL M.6.1 params
    pol_a = _make_fast_selective_policy(seed=341, activate_zero_inits=True).train()
    pol_b = _make_fast_selective_policy(seed=341, activate_zero_inits=True).train()
    pol_b.load_state_dict(pol_a.state_dict())
    g = torch.Generator().manual_seed(342)
    T = 10
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, MF_M6, generator=g)
    cm, mm = torch.ones(B, T, C), torch.ones(B, T, M)
    s_sign = torch.ones(B, T, M)
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    dual_mv[:, :, -1] = True
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[:, :, 0, 0] = torch.tensor([1.0, 1.0, 1.0])

    oa = pol_a.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_features=True, grad_ckpt=False)
    ob = pol_b.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv, return_features=True, grad_ckpt=True)
    assert float((oa["a_pub"] - ob["a_pub"]).abs().max().item()) < 1e-5
    (oa["a_pub"].square().mean() + oa["log_std_phys"].square().mean()).backward()
    (ob["a_pub"].square().mean() + ob["log_std_phys"].square().mean()).backward()
    m61_param_hits = 0
    for (na, pa), (nb, pb) in zip(pol_a.named_parameters(), pol_b.named_parameters()):
        assert na == nb and pa.grad is not None and pb.grad is not None
        assert torch.isfinite(pb.grad).all(), f"Non-finite grad on {nb}"
        assert float((pa.grad - pb.grad).abs().max().item()) < 1e-4, f"Grad mismatch on {nb}"
        if any(tok in na for tok in (".sel_c2m.", ".sel_m2c.", ".sel_prior_", ".null_", ".attn_sink_", ".pipe_sel", ".pipe_null")):
            m61_param_hits += 1
    assert m61_param_hits == 5 + 10 * pol_a.cfg.n_layers

    # F. CPU bfloat16 autocast forward + backward smoke (verifies k_sink & FP32 selective logits dtype hygiene)
    pol_bf = _make_fast_selective_policy(seed=343, activate_zero_inits=True).train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_bf = pol_bf.forward_seq(cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv)
    assert torch.isfinite(o_bf["a_pub"]).all() and torch.isfinite(o_bf["log_std_phys"]).all()
    (o_bf["a_pub"].square().mean() + o_bf["log_std_phys"].square().mean()).backward()
    for nb, pb in pol_bf.named_parameters():
        assert pb.grad is not None and torch.isfinite(pb.grad).all(), f"BF16 grad issue on {nb}"


def test_m61_selective_graph_scale_invariance_and_null_slot_collapse() -> None:
    """Prove ZERO 1/C dilution from N=1 to N=16 on selective edges AND clean null-slot collapse to 0."""
    from aio.m6.model import CoupledGraphBlock

    torch.manual_seed(6101)
    d_ch, d_edge, n_heads, d_ff = 64, 32, 2, 128
    blk_sel = CoupledGraphBlock(d_ch, d_edge, n_heads, d_ff, n_layers=2, selective_graph=True).eval()
    blk_m60 = CoupledGraphBlock(d_ch, d_edge, n_heads, d_ff, n_layers=2, selective_graph=False).eval()

    # Isolate the bipartite message path by zeroing SDPA & FFN outputs and using identity msg_c2m_out / msg_m2c_out
    with torch.no_grad():
        for blk in (blk_sel, blk_m60):
            blk.out_proj.weight.zero_()
            blk.ffn_down.weight.zero_()
            blk.msg_c2m_out.weight.zero_()
            blk.msg_m2c_out.weight.zero_()
            blk.msg_c2m_out.weight[:d_edge, :d_edge] = torch.eye(d_edge)
            blk.msg_m2c_out.weight[:d_edge, :d_edge] = torch.eye(d_edge)
        # Share identical projections between M.6.1 and M.6.0
        blk_m60.norm_bi.load_state_dict(blk_sel.norm_bi.state_dict())
        blk_m60.norm_edge.load_state_dict(blk_sel.norm_edge.state_dict())
        blk_m60.v_cv_proj.load_state_dict(blk_sel.v_cv_proj.state_dict())
        blk_m60.v_mv_proj.load_state_dict(blk_sel.v_mv_proj.state_dict())

        # Configure sel_c2m & sel_m2c so coupled edges (e[..., 0] = +1) get strong positive logit (~+8)
        # and uncoupled edges (e[..., 0] = -1) get strong negative logit (~-8) while null_c2m = null_m2c = 0.0.
        assert blk_sel.sel_c2m is not None and blk_sel.sel_m2c is not None
        assert blk_sel.sel_prior_c2m is not None and blk_sel.sel_prior_m2c is not None
        assert blk_sel.null_c2m is not None and blk_sel.null_m2c is not None
        blk_sel.sel_c2m.weight.zero_()
        blk_sel.sel_m2c.weight.zero_()
        blk_sel.sel_c2m.weight[0, 0] = 2.5
        blk_sel.sel_m2c.weight[0, 0] = 2.5
        blk_sel.sel_prior_c2m.fill_(0.0)
        blk_sel.sel_prior_m2c.fill_(0.0)
        blk_sel.null_c2m.fill_(-0.5)
        blk_sel.null_m2c.fill_(-0.5)

    def _run_block(blk: CoupledGraphBlock, n_loops: int, *, coupled_00: bool) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(6102)
        C, Ms = n_loops, n_loops
        x_cv = torch.randn(1, C, d_ch, generator=g)
        x_mv = torch.randn(1, Ms, d_ch, generator=g)
        # Keep Loop 0's CV0 and MV0 features identical across N=1 and N=16
        g0 = torch.Generator().manual_seed(6103)
        x_cv[:, 0] = torch.randn(d_ch, generator=g0)
        x_mv[:, 0] = torch.randn(d_ch, generator=g0)
        x = torch.cat((x_cv, x_mv), dim=1)

        # Uncoupled edges have e[..., 0] = -1.0; coupled edge (0, 0) has e[..., 0] = +1.0
        e_cm = torch.zeros(1, C, Ms, d_edge)
        e_cm[..., 0] = -1.0
        e_cm[..., 1] = 0.25
        hp = torch.zeros(1, C, Ms)
        if coupled_00:
            e_cm[:, 0, 0, 0] = 1.0
            hp[:, 0, 0] = 1.0

        cm = torch.ones(1, C)
        mm = torch.ones(1, Ms)
        ws = torch.ones(1, Ms)
        on, klm, ic, im, ln = M6Policy._graph_aux_inputs(cm, mm, ws, torch.float32)
        with torch.no_grad():
            y = blk._spatial_and_ffn(x, e_cm, hp, cm, mm, ws, on, klm, ic, im, ln)
        delta_cv0 = (y[0, 0, :d_edge] - x[0, 0, :d_edge])
        delta_mv0 = (y[0, C, :d_edge] - x[0, C, :d_edge])
        return delta_cv0, delta_mv0

    # 1. Scale invariance: N=1 vs N=16 with coupled (0,0) and 15 uncoupled loops
    cv0_1, mv0_1 = _run_block(blk_sel, n_loops=1, coupled_00=True)
    cv0_16, mv0_16 = _run_block(blk_sel, n_loops=16, coupled_00=True)
    assert float(mv0_1.norm().item()) > 0.5 and float(cv0_1.norm().item()) > 0.5
    rel_err_c2m = float((mv0_16 - mv0_1).norm().item() / mv0_1.norm().clamp_min(1e-8).item())
    rel_err_m2c = float((cv0_16 - cv0_1).norm().item() / cv0_1.norm().clamp_min(1e-8).item())
    assert rel_err_c2m < 0.02, f"M.6.1 msg_c2m diluted at N=16 vs N=1: rel_err={rel_err_c2m:.4f}"
    assert rel_err_m2c < 0.02, f"M.6.1 msg_m2c diluted at N=16 vs N=1: rel_err={rel_err_m2c:.4f}"

    # Contrast: M.6.0 uniform 1/C mean collapses Loop 0 signal and injects background noise!
    _, m60_mv0_1 = _run_block(blk_m60, n_loops=1, coupled_00=True)
    _, m60_mv0_16 = _run_block(blk_m60, n_loops=16, coupled_00=True)
    m60_rel_err = float((m60_mv0_16 - m60_mv0_1).norm().item() / m60_mv0_1.norm().clamp_min(1e-8).item())
    assert m60_rel_err > 0.50, f"Expected M.6.0 1/C dilution at N=16, got rel_err={m60_rel_err:.4f}"

    # 2. Null-slot rejection: when ALL edges are negative-logit, BOTH msg_c2m and msg_m2c collapse cleanly toward 0!
    cv0_null, mv0_null = _run_block(blk_sel, n_loops=16, coupled_00=False)
    assert float(mv0_null.norm().item()) < 0.02 * float(mv0_1.norm().item()), (
        f"Null slot failed to collapse msg_c2m: {mv0_null.norm().item():.4f} vs {mv0_1.norm().item():.4f}"
    )
    assert float(cv0_null.norm().item()) < 0.02 * float(cv0_1.norm().item()), (
        f"Null slot failed to collapse msg_m2c: {cv0_null.norm().item():.4f} vs {cv0_1.norm().item():.4f}"
    )

    # 3. Global SDPA zero-value sink key collapses attention output to ~0 when sink bias dominates!
    blk_sdpa = CoupledGraphBlock(d_ch, d_edge, n_heads, d_ff, n_layers=2, selective_graph=True).eval()
    with torch.no_grad():
        blk_sdpa.msg_c2m_out.weight.zero_()
        blk_sdpa.msg_m2c_out.weight.zero_()
        blk_sdpa.ffn_down.weight.zero_()
        assert blk_sdpa.attn_sink_bias is not None
        g_s = torch.Generator().manual_seed(6109)
        x_s = torch.randn(1, 8, d_ch, generator=g_s)
        e_s = torch.randn(1, 4, 4, d_edge, generator=g_s)
        hp_s = torch.zeros(1, 4, 4)
        cm_s, mm_s, ws_s = torch.ones(1, 4), torch.ones(1, 4), torch.ones(1, 4)
        on_s, klm_s, ic_s, im_s, ln_s = M6Policy._graph_aux_inputs(cm_s, mm_s, ws_s, torch.float32)

        blk_sdpa.attn_sink_bias.fill_(-30.0)
        delta_no_sink = blk_sdpa._spatial_and_ffn(x_s, e_s, hp_s, cm_s, mm_s, ws_s, on_s, klm_s, ic_s, im_s, ln_s) - x_s
        blk_sdpa.attn_sink_bias.fill_(30.0)
        delta_sink = blk_sdpa._spatial_and_ffn(x_s, e_s, hp_s, cm_s, mm_s, ws_s, on_s, klm_s, ic_s, im_s, ln_s) - x_s
        assert float(delta_no_sink.norm().item()) > 0.1
        assert float(delta_sink.norm().item()) < 1e-4 * float(delta_no_sink.norm().item())


def test_m61_backward_compat_and_deploy_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify M.6.0 exact state_dict/config backward compatibility & M.6.1 clean deploy round-trip."""
    # 1. Default M6Config is selective_graph=False; legacy config dict without selective_graph loads False
    cfg_m60 = M6Config(size="small")
    assert cfg_m60.selective_graph is False
    legacy_dict = {k: v for k, v in cfg_m60.to_dict().items() if k != "selective_graph"}
    assert "selective_graph" not in legacy_dict
    assert M6Config.from_dict(legacy_dict) == cfg_m60

    pol_m60 = M6Policy(cfg_m60).eval()
    sd_m60 = pol_m60.state_dict()
    for tok in (".sel_c2m.", ".sel_m2c.", ".sel_prior_", ".null_", ".attn_sink_", ".pipe_sel", ".pipe_null"):
        assert not any(tok in k for k in sd_m60), f"M.6.0 state_dict must NOT contain {tok}"

    # 2. M.6.1 meta-device param count works cleanly across all sizes (tiny +0.007% overhead on flagship)
    n_m60_fl = m6_param_count(M6Config(size="flagship", selective_graph=False))
    n_m61_fl = m6_param_count(M6Config(size="flagship", selective_graph=True))
    # Edge pipe: 2*d_edge + 3; per layer: 2*d_edge + 6 + n_heads*head_dim + n_heads
    assert n_m61_fl - n_m60_fl == (2 * 320 + 3) + 8 * (2 * 320 + 6 + 1536 + 24)

    # 3. Deploy export / save / load round-trip for selective_graph=True with ZERO forbidden keys
    pol_m61 = _make_fast_selective_policy(seed=6111, activate_zero_inits=True)
    sd_m61 = export_deploy_state_dict(pol_m61)
    assert len(sd_m61) == len(pol_m61.state_dict())
    for k in sd_m61:
        for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
            assert frag not in k.lower()

    ckpt = tmp_path / "m61_deploy.pt"
    save_deploy_checkpoint(pol_m61, ckpt, checkpoint_step=7)
    loaded, meta = load_deploy_checkpoint(ckpt, device="cpu")
    assert loaded.cfg.selective_graph is True
    assert meta["config"]["selective_graph"] is True
    assert meta["checkpoint_step"] == 7
    for k, v in sd_m61.items():
        assert torch.equal(v, loaded.state_dict()[k])

    # 4. AIOM6PublicController loads M.6.1 checkpoint cleanly with zero forbidden refs & runs step
    ctl = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical")
    assert ctl.PRIVILEGED is False and ctl.cfg.selective_graph is True
    assert _contains_forbidden_ref(ctl) is None
    batch = PR.build(2, seed=6112, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    ctl.reset(batch.public_spec(units="physical", unpaired=False))
    a0 = ctl.act(observe(batch, reset(batch, calm=True), 0, units="physical"))
    assert a0.shape == (2, 5) and torch.isfinite(a0).all()


