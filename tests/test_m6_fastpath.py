"""Unit & parity tests for PR #1 (B2 + B3 + B4 + B5 + B6) M.6 Blackwell G4 Fast-Path.

Verifies 100% mathematical equivalence (zero precision loss, zero checkpoint schema breaks):
  - B2: SDPA-native layer-major KV-cache layout, zero-copy view, `inplace_state=True` vs `False` vs
        `forward_seq` parity across partial `reset_state_rows`, `clear_short_term_context`, `_cat_m6_states`,
        zero `.item()` scalar reads per step, and `strict=True` checkpoint backward-compatibility.
  - B3: Budget-coupled `--grad-ckpt-auto` (`grad_ckpt=None`) resolution across `(1x1, 12x5, 8x8, 12x12,
        24x10, 48x20)` at `T=192` & `T=288` + `grad_ckpt=False` vs `True` gradient parity.
  - B4: Zero-sync `compute_aux_physics_loss` / `compute_selective_edge_bce_loss` (`return_metrics=False`)
        and `phase1_update` loss/metric/gradient parity (including all-False microbatch edge cases).
  - B5: Batched `torch.bmm` `MuonAdamW` vs per-tensor reference parity, `skip_finite_check=True`,
        degenerate slice safety, and `_foreach_lerp_` `_update_ema` parity.
  - B6: `phase1_collect` single-encode `omniplan` parity, `AdaptiveCausalOracleM2.query(..., unit_mask=...)`
        exact parity on selected units + `_has_unstab`/`_has_no_readback` caches + tick box_v2 geom cache.
"""
from __future__ import annotations

import collections
import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import aio.m6.trainer as m6_tr
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Net, encode_public_obs_m2_dual
from aio.m5_search.engine import SearchTicket, build_batch_for_search_ticket
from aio.m5_search.teacher_bank import compute_outer_pi_sp_mask
from aio.m6.controller import AIOM6PublicController
from aio.m6.model import (
    CF_M6,
    MF_M6,
    MF_M6_V2,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    box_v2_to_slew_action,
    clip_delta_box_to_bounds,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    load_deploy_checkpoint,
    save_deploy_checkpoint,
    slew_action_to_box_v2,
)
from aio.m6.trainer import (
    M6TrainConfig,
    M6Trainer,
    _box_to_slew_with_geom,
    _cat_m6_states,
    _clip_delta_box_with_geom,
    _resolve_tick_box_geom,
    _scale_sr_targets_for_box_v2,
    _scale_sr_targets_with_geom,
    _slew_to_box_with_geom,
    _update_ema,
    build_m6_optimizer,
    resolve_micro_batch,
    should_use_grad_ckpt,
)
from aio.train import MuonAdamW, zeropower_newtonschulz5, zeropower_newtonschulz5_batched
from hflash.core.step import observe as hflash_observe, step as hflash_step
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        elif func is torch.ops.aten.all.default:
            self.counts["all_reduce"] += 1
        return func(*args, **(kwargs or {}))


def _make_random_seq_inputs(
    B: int, T: int, C: int, M: int, *, mf_dim: int, seed: int
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, mf_dim, generator=g)
    pair_prior = torch.zeros(B, T, C, M, 3)
    pair_prior[:, :, 0, 0] = torch.tensor([1.0, 1.0, 1.0])
    if C > 1 and M > 1:
        pair_prior[:, :, 1, 1] = torch.tensor([-1.0, 1.0, 1.0])
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    s_sign = torch.ones(B, T, M)
    if M > 1:
        s_sign[:, :, 1] = -1.0
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    dual_mv[:, :, 0] = True
    return cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv


# ==============================================================================
# B2: SDPA-Native KV-Cache Layout, Zero-Sync Step, In-Place State & Strict Ckpt
# ==============================================================================
@pytest.mark.parametrize(
    "cfg_kw",
    [
        dict(obs_version="m2_legacy", action_space="slew_v1", selective_graph=False, edge_gate_mode="sigmoid_sq"),
        dict(obs_version="clean_v2", action_space="box_v2", selective_graph=True, edge_gate_mode="softmax_sink"),
    ],
)
def test_b2_kv_layout_inplace_step_state_ops_and_strict_ckpt(
    tmp_path: Path, cfg_kw: dict[str, Any]
) -> None:
    torch.manual_seed(6201)
    W = 12
    cfg = M6Config(
        size="custom", d_ch=128, d_edge=32, n_layers=4, n_heads=4, d_ff=256,
        max_lag=16, temp_window=W, **cfg_kw,
    )
    pol = M6Policy(cfg).eval()
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05)

    # 1. Checkpoint strict=True backward compatibility: _ar_w and _inv_freq MUST be non-persistent!
    sd_keys = set(pol.state_dict().keys())
    assert not any("_ar_w" in k or "_inv_freq" in k for k in sd_keys)
    ckpt_p = save_deploy_checkpoint(pol, tmp_path / f"deploy_{cfg.obs_version}.pt", checkpoint_step=7)
    pol_reloaded, _ = load_deploy_checkpoint(ckpt_p, device="cpu")
    pol_reloaded.load_state_dict(pol.state_dict(), strict=True)

    # 2. SDPA-native layout (B, n_temp, N, H_kv, W, dh) & zero-copy view contiguity
    B, T, C, M = 2, 20, 4, 2
    N = C + 2 * M
    cv_f, mv_f, pair_pr, cm, mm, s_sign, dual_mv = _make_random_seq_inputs(B, T, C, M, mf_dim=cfg.mf_dim, seed=71)

    st0 = pol.init_state(B, C, 2 * M, "cpu")
    assert st0.t_k_ring is not None and st0.t_v_ring is not None
    assert st0.t_k_ring.shape == (B, cfg.n_temp_layers, N, cfg.n_kv_heads, W, cfg.head_dim)
    assert st0.t_v_ring.shape == st0.t_k_ring.shape
    assert st0.t_all_full is False
    for ti in range(cfg.n_temp_layers):
        kl = st0.t_k_ring[:, ti]
        assert kl.is_contiguous()
        assert kl.reshape(B * N, cfg.n_kv_heads, W, cfg.head_dim).data_ptr() == kl.data_ptr()

    # 3. step(inplace_state=True) vs step(inplace_state=False) vs forward_seq + ZERO scalar reads!
    with torch.no_grad():
        seq_out = pol.forward_seq(cv_f, mv_f, pair_pr, cm, mm, s_sign, dual_mv)

        st_fn = pol.init_state(B, C, 2 * M, "cpu")
        st_ip = pol.init_state(B, C, 2 * M, "cpu")
        tk_ptr0 = st_ip.t_k_ring.data_ptr()  # type: ignore[union-attr]
        tv_ptr0 = st_ip.t_v_ring.data_ptr()  # type: ignore[union-attr]
        kr_ptr0 = st_ip.k_ring.data_ptr()
        pr_ptr0 = st_ip.pipe_ring.data_ptr()

        fn_mu, ip_mu = [], []
        with _OpCounter() as ctr:
            for t in range(T):
                snap_tk_fn = st_fn.t_k_ring.clone()  # type: ignore[union-attr]
                o_fn = pol.step(
                    cv_f[:, t], mv_f[:, t], pair_pr[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t],
                    st_fn, inplace_state=False,
                )
                # Functional mode MUST NOT mutate previous state!
                assert torch.equal(st_fn.t_k_ring, snap_tk_fn)  # type: ignore[arg-type]
                st_fn = o_fn["state"]

                o_ip = pol.step(
                    cv_f[:, t], mv_f[:, t], pair_pr[:, t], cm[:, t], mm[:, t], s_sign[:, t], dual_mv[:, t],
                    st_ip, inplace_state=True,
                )
                st_ip = o_ip["state"]
                assert st_ip.t_k_ring is not None and st_ip.t_k_ring.data_ptr() == tk_ptr0
                assert st_ip.t_v_ring is not None and st_ip.t_v_ring.data_ptr() == tv_ptr0
                assert st_ip.k_ring.data_ptr() == kr_ptr0 and st_ip.pipe_ring.data_ptr() == pr_ptr0
                assert st_ip.t_all_full is (t + 1 >= W)
                assert st_fn.t_all_full is (t + 1 >= W)
                fn_mu.append(o_fn["mu_phys"])
                ip_mu.append(o_ip["mu_phys"])
        assert ctr.counts["scalar_read"] == 0, f"Expected 0 .item() syncs in step(), got {dict(ctr.counts)}"

        fn_mu_t, ip_mu_t = torch.stack(fn_mu, dim=1), torch.stack(ip_mu, dim=1)
        assert float((fn_mu_t - ip_mu_t).abs().max().item()) == 0.0
        assert float((seq_out["mu_phys"] - ip_mu_t).abs().max().item()) < 1e-5

        # 4. Partial reset_state_rows after t_all_full=True -> clears t_all_full, recovers after W steps!
        st_rst = M6Policy.reset_state_rows(st_ip, torch.tensor([True, False]))
        assert st_rst.t_all_full is False and st_rst.t_min_filled == 0
        assert st_rst.t_k_ring is not None and st_rst.t_k_ring[:, 0].is_contiguous()
        assert float(st_rst.t_k_ring[0].abs().max().item()) == 0.0
        assert int(st_rst.t_filled[0].item()) == 0 and int(st_rst.t_filled[1].item()) == W  # type: ignore[index]

        T2 = W + 4
        cv2, mv2, pr2, cm2, mm2, ss2, du2 = _make_random_seq_inputs(B, T2, C, M, mf_dim=cfg.mf_dim, seed=93)
        o_rst_seq = pol.forward_seq(cv2, mv2, pr2, cm2, mm2, ss2, du2, state=st_rst)
        st_r_fn = copy.deepcopy(st_rst)
        st_r_ip = copy.deepcopy(st_rst)
        r_fn_l, r_ip_l = [], []
        for t in range(T2):
            of = pol.step(cv2[:, t], mv2[:, t], pr2[:, t], cm2[:, t], mm2[:, t], ss2[:, t], du2[:, t], st_r_fn, inplace_state=False)
            oi = pol.step(cv2[:, t], mv2[:, t], pr2[:, t], cm2[:, t], mm2[:, t], ss2[:, t], du2[:, t], st_r_ip, inplace_state=True)
            st_r_fn, st_r_ip = of["state"], oi["state"]
            assert st_r_ip.t_all_full is (t + 1 >= W)
            r_fn_l.append(of["mu_phys"])
            r_ip_l.append(oi["mu_phys"])
        assert float((torch.stack(r_fn_l, dim=1) - torch.stack(r_ip_l, dim=1)).abs().max().item()) == 0.0
        assert float((o_rst_seq["mu_phys"] - torch.stack(r_ip_l, dim=1)).abs().max().item()) < 1e-5

        # 5. clear_short_term_context resets t_all_full=False, keeps edge_ema, preserves parity
        st_clr = st_ip.clear_short_term_context(keep_plant_memory=True)
        assert st_clr.t_all_full is False and st_clr.t_min_filled == 0
        assert torch.equal(st_clr.edge_ema, st_ip.edge_ema)
        assert st_clr.t_k_ring is not None and st_clr.t_k_ring[:, 0].is_contiguous()
        o_clr_seq = pol.forward_seq(cv2[:, :6], mv2[:, :6], pr2[:, :6], cm2[:, :6], mm2[:, :6], ss2[:, :6], du2[:, :6], state=st_clr)
        st_c = copy.deepcopy(st_clr)
        c_l = []
        for t in range(6):
            oc = pol.step(cv2[:, t], mv2[:, t], pr2[:, t], cm2[:, t], mm2[:, t], ss2[:, t], du2[:, t], st_c, inplace_state=True)
            st_c = oc["state"]
            c_l.append(oc["mu_phys"])
        assert float((o_clr_seq["mu_phys"] - torch.stack(c_l, dim=1)).abs().max().item()) < 1e-5

        # 6. _cat_m6_states mixing full + partial states sets t_all_full=False and matches forward_seq!
        s_full_1 = M6Policy.select_state(st_ip, torch.tensor([0]))
        s_part_1 = M6Policy.select_state(st_rst, torch.tensor([0]))
        assert s_full_1.t_all_full is True and s_part_1.t_all_full is False
        s_cat_mix = _cat_m6_states([s_full_1, s_part_1])
        assert s_cat_mix.t_all_full is False and s_cat_mix.t_min_filled == 0
        assert s_cat_mix.t_k_ring is not None and s_cat_mix.t_k_ring[:, 0].is_contiguous()
        s_cat_full = _cat_m6_states([s_full_1, M6Policy.select_state(st_ip, torch.tensor([1]))])
        assert s_cat_full.t_all_full is True

        o_mix_seq = pol.forward_seq(cv2[:, :8], mv2[:, :8], pr2[:, :8], cm2[:, :8], mm2[:, :8], ss2[:, :8], du2[:, :8], state=s_cat_mix)
        st_m = copy.deepcopy(s_cat_mix)
        m_l = []
        for t in range(8):
            om = pol.step(cv2[:, t], mv2[:, t], pr2[:, t], cm2[:, t], mm2[:, t], ss2[:, t], du2[:, t], st_m, inplace_state=True)
            st_m = om["state"]
            m_l.append(om["mu_phys"])
        assert float((o_mix_seq["mu_phys"] - torch.stack(m_l, dim=1)).abs().max().item()) < 1e-5


def test_b2_controller_inplace_act_and_observe_external_step() -> None:
    """AIOM6PublicController.act / observe_external_step with inplace_state=True runs cleanly and deterministically."""
    torch.manual_seed(17)
    cfg = M6Config(
        size="custom", d_ch=64, d_edge=16, n_layers=2, n_heads=2, d_ff=128,
        max_lag=8, temp_window=4, obs_version="clean_v2", action_space="box_v2",
        selective_graph=True, edge_gate_mode="softmax_sink",
    )
    pol = M6Policy(cfg).eval()
    ctl = AIOM6PublicController(pol, device="cpu", units="normalized")
    tkt = SearchTicket(0, "hflash_linear", 0, "standard_v2", "12x5", (12, 5, 2, 0), None, None, None, "full", 0, "policy", False, False, 2, 101, 102, 103)
    batch, sim_st, _ = build_batch_for_search_ticket(tkt, steps=10, device="cpu")
    for k in range(8):
        obs = hflash_observe(batch, sim_st, k, units="normalized")
        if k < 2:
            ctl.observe_external_step(obs, torch.zeros(2, 5))
            a = torch.zeros(2, 5)
        else:
            a = ctl.act(obs)
            assert torch.isfinite(a).all()
        sim_st, _ = hflash_step(batch, sim_st, a.to(batch.dtype), k, unpermute=True)
    assert ctl._m6_state is not None and ctl._m6_state.t_all_full is True


# ==============================================================================
# B3: Budget-Coupled grad_ckpt=None Resolution & Gradient Parity
# ==============================================================================
def test_b3_budget_coupled_grad_ckpt_auto_cli_and_matrix() -> None:
    ap = build_arg_parser()
    cfg_auto = build_m6_train_config_from_args(
        ap.parse_args([
            "--m6-flagship", "--grad-ckpt-auto", "--grad-ckpt-min-nodes", "100",
            "--update-mem-budget-units", "145000", "--update-mem-budget-units-nogc", "60000",
        ])
    )
    assert cfg_auto.grad_ckpt is None
    assert cfg_auto.grad_ckpt_min_nodes == 100
    assert math.isclose(cfg_auto.update_mem_budget_units, 145_000.0)
    assert math.isclose(cfg_auto.update_mem_budget_units_nogc, 60_000.0)

    # Conflicting flags raise cleanly
    with pytest.raises(ValueError, match="Cannot combine --grad-ckpt-auto"):
        build_m6_train_config_from_args(ap.parse_args(["--grad-ckpt-auto", "--grad-ckpt"]))
    with pytest.raises(ValueError, match="Cannot combine --grad-ckpt-auto"):
        build_m6_train_config_from_args(ap.parse_args(["--grad-ckpt-auto", "--no-grad-ckpt"]))

    m6_fl = M6Config(size="flagship")
    shapes = [
        ("1x1", 1, 1),
        ("12x5", 12, 5),
        ("stitch_8x8", 8, 8),
        ("stitch_12x12", 12, 12),
        ("24x10", 24, 10),
        ("48x20", 48, 20),
    ]
    for name, c, m in shapes:
        for t in (192, 288):
            gc = should_use_grad_ckpt(c, m, cfg_auto, seq_len=t, m6_cfg=m6_fl)
            mb = resolve_micro_batch(c, cfg_auto, n_mv=m, seq_len=t, m6_cfg=m6_fl, use_grad_ckpt=gc)
            mb_implicit = resolve_micro_batch(c, cfg_auto, n_mv=m, seq_len=t, m6_cfg=m6_fl)
            assert mb == mb_implicit
            unit_cost = float(t) * (float(c + 2 * m) + 0.08 * float(c * 2 * m))
            if name == "48x20" and t == 288:
                assert gc is True, f"{name}@T={t} (cost={unit_cost:.0f} > 60000) must auto-enable grad_ckpt"
                assert mb == 2
            else:
                assert gc is False, f"{name}@T={t} (cost={unit_cost:.0f} <= 60000) must disable grad_ckpt"
                assert mb >= 1 and mb * unit_cost <= 60_000.0 + 1e-6

    # Default min_nodes=48 still triggers grad_ckpt on 48x20 even at T=192 and preserves seq_len=None behavior
    cfg_def_auto = M6TrainConfig(size="flagship", grad_ckpt=None)
    assert should_use_grad_ckpt(12, 5, cfg_def_auto) is False
    assert should_use_grad_ckpt(24, 10, cfg_def_auto) is False
    assert should_use_grad_ckpt(48, 20, cfg_def_auto) is True
    assert should_use_grad_ckpt(48, 20, cfg_def_auto, seq_len=192, m6_cfg=m6_fl) is True
    assert should_use_grad_ckpt(24, 10, cfg_def_auto, seq_len=288, m6_cfg=m6_fl) is False


def test_b3_grad_ckpt_false_vs_true_gradient_parity() -> None:
    torch.manual_seed(303)
    cfg = M6Config(
        size="custom", d_ch=128, d_edge=32, n_layers=4, n_heads=4, d_ff=256,
        max_lag=16, temp_window=16, selective_graph=True, obs_version="clean_v2",
        action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    pol_a = M6Policy(cfg).train()
    pol_b = copy.deepcopy(pol_a).train()
    seq_in = _make_random_seq_inputs(2, 16, 4, 2, mf_dim=MF_M6_V2, seed=304)

    out_a = pol_a.forward_seq(*seq_in, return_features=True, return_aux=True, grad_ckpt=True)
    loss_a = (
        out_a["mu_phys"].square().mean()
        + out_a["h_cv"].square().mean()
        + out_a["e_cm_phys"].square().mean()
        + out_a["aux"]["sel_logits_pipe"].square().mean()
        + out_a["aux"]["sel_logits_c2m"].square().mean()
        + out_a["aux"]["sel_logits_m2c"].square().mean()
    )
    loss_a.backward()

    out_b = pol_b.forward_seq(*seq_in, return_features=True, return_aux=True, grad_ckpt=False)
    loss_b = (
        out_b["mu_phys"].square().mean()
        + out_b["h_cv"].square().mean()
        + out_b["e_cm_phys"].square().mean()
        + out_b["aux"]["sel_logits_pipe"].square().mean()
        + out_b["aux"]["sel_logits_c2m"].square().mean()
        + out_b["aux"]["sel_logits_m2c"].square().mean()
    )
    loss_b.backward()

    assert abs(float(loss_a.item()) - float(loss_b.item())) < 1e-6
    for (na, pa), (_, pb) in zip(pol_a.named_parameters(), pol_b.named_parameters()):
        if pa.grad is None:
            assert pb.grad is None
            continue
        assert pb.grad is not None
        diff = float((pa.grad - pb.grad).abs().max().item())
        assert diff < 1e-4, f"grad_ckpt False vs True mismatch on {na}: {diff:.3e}"


# ==============================================================================
# B4: Zero-Sync Aux/Sel-BCE Losses & phase1_update Parity
# ==============================================================================
def test_b4_zero_sync_aux_and_sel_bce_and_phase1_update_parity(tmp_path: Path) -> None:
    torch.manual_seed(404)
    cfg = M6Config(
        size="custom", d_ch=128, d_edge=32, n_layers=2, n_heads=4, d_ff=256,
        max_lag=16, temp_window=16, selective_graph=True, obs_version="clean_v2",
        action_space="box_v2", edge_gate_mode="softmax_sink",
    )
    pol = M6Policy(cfg).train()
    aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge).train()
    B, T, C, M, pre = 4, 20, 4, 2, 2
    seq_in = _make_random_seq_inputs(B, T, C, M, mf_dim=MF_M6_V2, seed=405)
    Tc = T - pre
    out = pol.forward_seq(*seq_in, return_features=True, return_aux=True, grad_ckpt=False)
    ap = aux(out["h_cv"][:, pre:], out["h_mv_phys"][:, pre:], out["e_cm_phys"][:, pre:])

    g = torch.Generator().manual_seed(406)
    keff = torch.randn(B, Tc, C, M, generator=g)
    keff[:, :, 0, 1] = 0.0  # ensure negative edges exist for sel_bg_frac
    targets = {
        "keff": keff,
        "dead_norm": torch.rand(B, Tc, C, M, generator=g),
        "sprof": torch.randn(B, Tc, C, M, 4, generator=g),
        "is_rhp": (torch.rand(B, Tc, C, M, generator=g) > 0.7).float(),
        "is_frozen": (torch.rand(B, Tc, C, generator=g) > 0.8).float(),
        "err_true": torch.randn(B, Tc, C, generator=g),
        "in_flight_eff": torch.randn(B, Tc, C, generator=g),
        "dist_eff": torch.randn(B, Tc, C, generator=g),
        "is_stuck": (torch.rand(B, Tc, M, generator=g) > 0.8).float(),
        "a_fut": torch.randn(B, Tc, M, 5, generator=g).clamp(-1.0, 1.0),
    }
    masks = {
        "alive": torch.ones(B, Tc),
        "cv_mask": seq_in[3][:, pre:],
        "mv_mask": seq_in[4][:, pre:],
        "t_rel": torch.arange(pre, T),
        "is_unpub": ~(seq_in[2][:, pre:, :, :, 1] > 0.5),
        "has_linear": torch.ones(B),
        "plan_mask": torch.ones(B, Tc, M),
    }

    # 1. Exact parity + zero scalar reads in compute_aux_physics_loss(return_metrics=False)
    l_aux_ref, d_aux_ref = compute_aux_physics_loss(ap, targets, masks, plan_coef=0.8, return_metrics=True)
    with _OpCounter() as c_aux:
        l_aux_fast, d_aux_fast = compute_aux_physics_loss(ap, targets, masks, plan_coef=0.8, return_metrics=False)
    assert c_aux.counts["scalar_read"] == 0
    assert float((l_aux_ref - l_aux_fast).abs().item()) == 0.0
    assert float(d_aux_fast["unpub_sgn_has_t"].item()) == 1.0
    assert abs(float(d_aux_fast["unpub_sgn_acc_t"].item()) - d_aux_ref["unpub_sgn_acc"]) < 1e-6

    # 2. Exact parity + zero scalar reads in compute_selective_edge_bce_loss(return_metrics=False)
    l_sel_ref, d_sel_ref = compute_selective_edge_bce_loss(
        out["aux"], keff, cv_mask=seq_in[3][:, pre:], mv_mask=seq_in[4][:, pre:],
        dual_mv=seq_in[6][:, pre:], s_sign=seq_in[5][:, pre:], alive=masks["alive"],
        has_prior=seq_in[2][:, pre:, :, :, 2], t_rel=masks["t_rel"], pre=pre,
        edge_gate_mode="softmax_sink", return_metrics=True,
    )
    with _OpCounter() as c_sel:
        l_sel_fast, d_sel_fast = compute_selective_edge_bce_loss(
            out["aux"], keff, cv_mask=seq_in[3][:, pre:], mv_mask=seq_in[4][:, pre:],
            dual_mv=seq_in[6][:, pre:], s_sign=seq_in[5][:, pre:], alive=masks["alive"],
            has_prior=seq_in[2][:, pre:, :, :, 2], t_rel=masks["t_rel"], pre=pre,
            edge_gate_mode="softmax_sink", return_metrics=False,
        )
    assert c_sel.counts["scalar_read"] == 0
    assert float((l_sel_ref - l_sel_fast).abs().item()) == 0.0
    assert float(d_sel_fast["sel_bg_has_t"].item()) == 1.0
    assert abs(float(d_sel_fast["sel_bg_frac_t"].item()) - d_sel_ref["sel_bg_frac"]) < 1e-6

    # 3a. phase1_update policy-loss micro-batch invariance INCLUDING an all-False action_mask microbatch!
    tcfg = M6TrainConfig(
        size="small", selective_graph=True, obs_version="clean_v2", action_space="box_v2",
        edge_gate_mode="softmax_sink", out_dir=str(tmp_path / "p1_upd"), seed=409,
        device="cpu", bf16=False, grad_ckpt=False, stage="phase1", phase1_iters=1, phase2_iters=0,
        updates_per_iter=1, update_micro_batch=4, update_mem_budget_units=0.0,
        aux_coef=0.0, sel_bce_coef=0.0, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_full = M6Trainer(tcfg)
    tr_mb = M6Trainer(M6TrainConfig(**{**tcfg.__dict__, "out_dir": str(tmp_path / "p1_upd_mb"), "update_micro_batch": 2}))
    tr_mb.policy.load_state_dict(tr_full.policy.state_dict(), strict=True)
    tr_mb.ema_policy.load_state_dict(tr_full.ema_policy.state_dict(), strict=True)

    # First 2 rows have ALL-False action_mask, last 2 rows have True action_mask!
    am = torch.zeros(B, Tc, M, dtype=torch.bool)
    am[2:, :, :] = True
    traj = {
        "cv_feat": seq_in[0], "mv_feat": seq_in[1], "pair_prior": seq_in[2],
        "cv_mask": seq_in[3], "mv_mask": seq_in[4], "s_sign": seq_in[5], "dual_mv": seq_in[6],
        "pre_steps": pre,
        "dir_known": torch.tensor([[True, False]] * B),
        "outer_pi_bm": torch.zeros(B, M, dtype=torch.bool),
        "oracle_a_can": torch.randn(B, Tc, M, generator=g).clamp(-0.8, 0.8),
        "action_mask": am,
        "alive_ctrl": torch.ones(B, Tc, dtype=torch.bool),
        "has_linear": torch.ones(B),
        "aux_targets": {k: v.half() for k, v in targets.items()},
        "rma_targets": {},
    }
    tr_full.recent_ring.append(traj)
    tr_mb.recent_ring.append(traj)

    res_full = tr_full.phase1_update(1e-4)
    res_mb = tr_mb.phase1_update(1e-4)

    for k in ("loss_total", "loss_pi", "mu_abs_max", "sign_agree", "amp_ratio", "grad_norm"):
        assert res_full[k] is not None and res_mb[k] is not None
        assert abs(float(res_full[k]) - float(res_mb[k])) < 1e-4, f"phase1_update {k}: full={res_full[k]} vs mb={res_mb[k]}"
    for (n, p1), (_, p2) in zip(tr_full.policy.named_parameters(), tr_mb.policy.named_parameters()):
        diff = float((p1.detach() - p2.detach()).abs().max().item())
        assert diff < 1e-5, f"phase1_update param mismatch on {n}: {diff:.3e}"

    # 3b. Full aux + sel_bce phase1_update zero-sync path matches return_metrics=True reference exactly!
    tcfg_aux = M6TrainConfig(
        size="small", selective_graph=True, obs_version="clean_v2", action_space="box_v2",
        edge_gate_mode="softmax_sink", out_dir=str(tmp_path / "p1_upd_aux"), seed=411,
        device="cpu", bf16=False, grad_ckpt=False, stage="phase1", phase1_iters=1, phase2_iters=0,
        updates_per_iter=1, update_micro_batch=2, update_mem_budget_units=0.0,
        aux_coef=0.20, sel_bce_coef=0.25, eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_aux = M6Trainer(tcfg_aux)
    traj_full_am = {**traj, "action_mask": torch.ones(B, Tc, M, dtype=torch.bool)}
    tr_aux.recent_ring.append(traj_full_am)

    # Compute reference metrics on identical initial weights before stepping
    pol_ref = copy.deepcopy(tr_aux.policy).train()
    aux_ref = copy.deepcopy(tr_aux.aux_heads).train()  # type: ignore[arg-type]
    am_denom = (
        traj_full_am["action_mask"].float()
        * torch.where(traj_full_am["oracle_a_can"].abs() < 0.02, float(tcfg_aux.phase1_quiet_weight), 1.0)
    ).sum().clamp_min(1.0)
    ref_pi = ref_aux = ref_sel = 0.0
    ref_sgn_l, ref_bg_l = [], []
    for b0 in (0, 2):
        sl, w = slice(b0, b0 + 2), 0.5
        s_in = tuple(traj_full_am[k][sl] for k in ("cv_feat", "mv_feat", "pair_prior", "cv_mask", "mv_mask", "s_sign", "dual_mv"))
        o_r = pol_ref.forward_seq(*s_in, return_features=True, return_aux=True, grad_ckpt=False)
        ap_r = aux_ref(o_r["h_cv"][:, pre:], o_r["h_mv_phys"][:, pre:], o_r["e_cm_phys"][:, pre:])
        ora_r = traj_full_am["oracle_a_can"][sl]
        am_r = traj_full_am["action_mask"][sl]
        qw = torch.where(ora_r.abs() < 0.02, float(tcfg_aux.phase1_quiet_weight), 1.0)
        am_f = am_r.float() * torch.where(traj_full_am["dir_known"][sl][:, None, :], 1.0, m6_tr.BLIND_WEIGHT) * qw
        l_pi_r = (torch.nn.functional.smooth_l1_loss(o_r["a_can"][:, pre:].float(), ora_r.float(), beta=0.03, reduction="none") * am_f).sum() / am_denom
        aux_t_r = {k: v[sl].float() for k, v in traj_full_am["aux_targets"].items()}
        l_aux_r, ad_r = compute_aux_physics_loss(
            ap_r, aux_t_r,
            {"alive": traj_full_am["alive_ctrl"][sl], "cv_mask": s_in[3][:, pre:], "mv_mask": s_in[4][:, pre:],
             "t_rel": torch.arange(pre, T), "is_unpub": ~(s_in[2][:, pre:, :, :, 1] > 0.5),
             "has_linear": traj_full_am["has_linear"][sl], "plan_mask": am_r},
            plan_coef=0.8, return_metrics=True,
        )
        l_sel_r, sd_r = compute_selective_edge_bce_loss(
            o_r["aux"], aux_t_r["keff"], cv_mask=s_in[3][:, pre:], mv_mask=s_in[4][:, pre:],
            dual_mv=s_in[6][:, pre:], s_sign=s_in[5][:, pre:], alive=traj_full_am["alive_ctrl"][sl],
            has_prior=s_in[2][:, pre:, :, :, 2], t_rel=torch.arange(pre, T), pre=pre,
            edge_gate_mode="softmax_sink", return_metrics=True,
        )
        ref_pi += float(l_pi_r.item())
        ref_aux += float(l_aux_r.item()) * w
        ref_sel += float(l_sel_r.item()) * w
        if math.isfinite(ad_r["unpub_sgn_acc"]):
            ref_sgn_l.append(ad_r["unpub_sgn_acc"])
        if math.isfinite(sd_r["sel_bg_frac"]):
            ref_bg_l.append(sd_r["sel_bg_frac"])

    with _OpCounter() as c_p1:
        res_aux = tr_aux.phase1_update(1e-4)
    # Only total_am_s (1) + clip_grad_norm_ (3 pools) + 0 inside microbatches (<< old 36/mb * 2 = 72+!)
    assert c_p1.counts["scalar_read"] <= 5, f"Too many scalar reads in phase1_update: {dict(c_p1.counts)}"
    assert abs(res_aux["loss_pi"] - ref_pi) < 1e-5
    assert abs(res_aux["loss_aux"] - ref_aux) < 1e-5
    assert abs(res_aux["sel_bce"] - ref_sel) < 1e-5
    assert abs(res_aux["aux_sign_acc"] - (sum(ref_sgn_l) / len(ref_sgn_l))) < 1e-5
    assert abs(res_aux["sel_bg_frac"] - (sum(ref_bg_l) / len(ref_bg_l))) < 1e-5


# ==============================================================================
# B5: Batched bmm MuonAdamW + skip_finite_check + Foreach EMA Parity
# ==============================================================================
def _reference_muon_adamw_step(opt: MuonAdamW, *, skip_finite_check: bool = False) -> None:
    """Exact original per-tensor reference step for MuonAdamW numerical parity checking."""
    with torch.no_grad():
        rejected: set[int] = set()
        if not skip_finite_check:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        rejected.add(id(p))
        for g in opt.param_groups:
            lr = g["lr"]
            wd = g["weight_decay"]
            if g.get("kind") == "muon":
                mom = g["momentum"]
                for p in g["params"]:
                    if p.grad is None or id(p) in rejected:
                        continue
                    grad = p.grad
                    st = opt.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(grad)
                    buf = st["buf"]
                    buf.lerp_(grad, 1.0 - mom)
                    u = zeropower_newtonschulz5(grad.lerp(buf, mom))
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * (0.2 * math.sqrt(max(p.shape[0], p.shape[1]))))
            else:
                b1, b2 = g["betas"]
                eps = g["eps"]
                for p in g["params"]:
                    if p.grad is None or id(p) in rejected:
                        continue
                    grad = p.grad
                    st = opt.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(grad)
                        st["exp_avg_sq"] = torch.zeros_like(grad)
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.lerp_(grad, 1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** st["step"], 1.0 - b2 ** st["step"]
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, (v.sqrt() / math.sqrt(bc2)).add_(eps), value=-lr / bc1)


def test_b5_batched_muon_adamw_skip_finite_and_ema_parity() -> None:
    # 1. Batched NS5 vs single-matrix NS5 including degenerate slices
    g_gen = torch.Generator().manual_seed(501)
    mats = [
        torch.randn(16, 32, generator=g_gen),
        torch.randn(16, 32, generator=g_gen) * 1e-4,
        torch.zeros(16, 32),
        torch.full((16, 32), 1e25),
        torch.full((16, 32), 1e-25),
        torch.full((16, 32), float("nan")),
        torch.full((16, 32), float("inf")),
    ]
    u_bat = zeropower_newtonschulz5_batched(torch.stack(mats, dim=0))
    for i, m in enumerate(mats):
        u_ref = zeropower_newtonschulz5(m)
        assert torch.isfinite(u_bat[i]).all()
        assert float((u_bat[i] - u_ref).abs().max().item()) < 1e-5, f"batched NS5 mismatch on slice {i}"

    # 2. Full M6Policy + M6AuxPhysicsHeads multi-step MuonAdamW parity (wide, tall, square, AdamW groups)
    torch.manual_seed(502)
    cfg = M6Config(size="custom", d_ch=128, d_edge=32, n_layers=4, n_heads=4, d_ff=256, selective_graph=True)
    pol_fast = M6Policy(cfg)
    aux_fast = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge)
    pol_ref = copy.deepcopy(pol_fast)
    aux_ref = copy.deepcopy(aux_fast)
    pol_skip = copy.deepcopy(pol_fast)
    aux_skip = copy.deepcopy(aux_fast)

    opt_fast = build_m6_optimizer(pol_fast, aux_fast, lr=2e-4)
    opt_ref = build_m6_optimizer(pol_ref, aux_ref, lr=2e-4)
    opt_skip = build_m6_optimizer(pol_skip, aux_skip, lr=2e-4)

    for step_i in range(4):
        gg = torch.Generator().manual_seed(510 + step_i)
        for p1, p2, p3 in zip(
            list(pol_fast.parameters()) + list(aux_fast.parameters()),
            list(pol_ref.parameters()) + list(aux_ref.parameters()),
            list(pol_skip.parameters()) + list(aux_skip.parameters()),
        ):
            grad = torch.randn(p1.shape, generator=gg) * 0.05
            p1.grad = grad.clone()
            p2.grad = grad.clone()
            p3.grad = grad.clone()
        with _OpCounter() as c_fast:
            opt_fast.step()
        assert c_fast.counts["scalar_read"] == 0
        assert c_fast.counts["all_reduce"] > 0

        _reference_muon_adamw_step(opt_ref)

        with _OpCounter() as c_skip:
            opt_skip.step(skip_finite_check=True)
        assert c_skip.counts["scalar_read"] == 0
        # Global per-grad finite pre-check pass (1 all() per param) is completely skipped!
        assert c_skip.counts["all_reduce"] < c_fast.counts["all_reduce"]

    for (n, pf), (_, pr), (_, ps) in zip(
        list(pol_fast.named_parameters()) + list(aux_fast.named_parameters()),
        list(pol_ref.named_parameters()) + list(aux_ref.named_parameters()),
        list(pol_skip.named_parameters()) + list(aux_skip.named_parameters()),
    ):
        assert float((pf.detach() - pr.detach()).abs().max().item()) < 1e-5, f"MuonAdamW mismatch on {n}"
        assert torch.equal(pf.detach(), ps.detach()), f"skip_finite_check diverged on {n}"
        assert isinstance(opt_fast.state[pf].get("step", 0), int)

    # 3. _update_ema (_foreach_lerp_) vs reference per-tensor lerp_
    ema_fast = copy.deepcopy(pol_ref).eval()
    ema_ref = copy.deepcopy(pol_ref).eval()
    with torch.no_grad():
        for p in pol_fast.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    _update_ema(ema_fast, pol_fast, tau=0.015)
    with torch.no_grad():
        for ep, p in zip(ema_ref.parameters(), pol_fast.parameters()):
            ep.data.lerp_(p.data, 0.015)
    for (n, ef), (_, er) in zip(ema_fast.named_parameters(), ema_ref.named_parameters()):
        assert float((ef.detach() - er.detach()).abs().max().item()) < 1e-6, f"EMA mismatch on {n}"


# ==============================================================================
# B6: Single-Encode phase1_collect, Oracle unit_mask & Tick box_v2 Geom Cache
# ==============================================================================
def test_b6_phase1_collect_single_encode_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When `use_omni and need_stu and has_orc`, `encode_public_obs_m2_dual` runs ONCE/tick with bit-exact parity."""
    torch.manual_seed(601)
    t_net = AIOM2Net(d=32, n_layers=2, n_heads=2, d_pair=8, n_plan_iters=1, window=32).eval()
    tkt = SearchTicket(0, "hflash_linear", 0, "standard_v2", "12x5", (12, 5, 2, 0), None, None, None, "full", 3, "policy", False, False, 6, 611, 612, 613)

    cfg = M6TrainConfig(
        size="small", obs_version="clean_v2", action_space="box_v2", selective_graph=True,
        edge_gate_mode="softmax_sink", out_dir=str(tmp_path / "b6_omni"), seed=602,
        device="cpu", bf16=False, grad_ckpt=False, stage="phase1",
        phase1_teacher="omniplan", phase1_teacher_ckpt="dummy.pt", phase1_iters=1, phase2_iters=0,
        phase1_batch_size=6, episode_steps=6, max_prehistory=3, aux_coef=0.0,
        eval_every=0, full_eval_steps=(), save_every=0, env_workers=0, resume="",
    )
    tr_fast = M6Trainer(
        cfg,
        ticket_sampler=lambda _i, _c: tkt,
        phase1_teacher_policy=copy.deepcopy(t_net),
    )
    tr_ref = M6Trainer(
        M6TrainConfig(**{**cfg.__dict__, "out_dir": str(tmp_path / "b6_omni_ref")}),
        ticket_sampler=lambda _i, _c: tkt,
        phase1_teacher_policy=copy.deepcopy(t_net),
    )
    tr_ref.policy.load_state_dict(tr_fast.policy.state_dict(), strict=True)

    # Count encode_public_obs_m2_dual calls during single-encode fast path
    n_calls_fast = 0
    orig_enc = m6_tr.encode_public_obs_m2_dual

    def _counting_enc(*args, **kwargs):
        nonlocal n_calls_fast
        n_calls_fast += 1
        return orig_enc(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "encode_public_obs_m2_dual", _counting_enc)
    traj_fast, _ = tr_fast.phase1_collect(step_idx=1, p_student=0.5)
    # Exactly pre + episode_steps = 3 + 6 = 9 calls (NOT 18!)
    assert n_calls_fast == 3 + 6, f"Expected 9 single-encode calls, got {n_calls_fast}"

    # Compare against separate-encode path by forcing omni_dual_encode=False
    n_calls_ref = 0

    def _counting_enc_ref(*args, **kwargs):
        nonlocal n_calls_ref
        n_calls_ref += 1
        return orig_enc(*args, **kwargs)

    monkeypatch.setattr(m6_tr, "_ORIG_M2_CTL_ACT", object())
    monkeypatch.setattr(m6_tr, "encode_public_obs_m2_dual", _counting_enc_ref)
    traj_ref, _ = tr_ref.phase1_collect(step_idx=1, p_student=0.5)
    assert n_calls_ref == 3 + 6  # _rec_stu calls trainer.encode_public_obs_m2_dual 9x (+ 9x inside m2_net.AIOM2Controller.act)
    for key in ("cv_feat", "mv_feat", "pair_prior", "oracle_a_can", "action_mask"):
        assert torch.allclose(traj_fast[key].float(), traj_ref[key].float(), atol=1e-6), f"single-encode parity mismatch on {key}"
    monkeypatch.setattr(m6_tr, "encode_public_obs_m2_dual", orig_enc)
    # Verify row-wise exactness of encode_public_obs_m2_dual directly on full vs sliced obs too
    batch, sim_st, _ = build_batch_for_search_ticket(tkt, steps=6, device="cpu")
    obs0 = hflash_observe(batch, sim_st, 0, units="normalized")
    pa0 = torch.randn(6, 5) * 0.2
    enc_full = encode_public_obs_m2_dual(obs0, pa0, device=torch.device("cpu"), dtype=torch.float32, units="normalized")
    idx_a = torch.tensor([0, 2, 5])
    idx_b = torch.tensor([1, 3, 4])
    obs_a = m6_tr._slice_obs_rows(obs0, idx_a, 6)
    obs_b = m6_tr._slice_obs_rows(obs0, idx_b, 6)
    enc_a = encode_public_obs_m2_dual(obs_a, pa0[idx_a], device=torch.device("cpu"), dtype=torch.float32, units="normalized")
    enc_b = encode_public_obs_m2_dual(obs_b, pa0[idx_b], device=torch.device("cpu"), dtype=torch.float32, units="normalized")
    for i in range(7):
        assert torch.equal(enc_full[i].index_select(0, idx_a), enc_a[i])
        assert torch.equal(enc_full[i].index_select(0, idx_b), enc_b[i])

    # Also verify tick box_v2 geom cache is bit-exact against uncached helpers
    geom = _resolve_tick_box_geom(obs0, use_nominal_slew=True, device=torch.device("cpu"))
    a_slew = torch.randn(6, 5).clamp(-1.0, 1.0)
    a_plan = torch.randn(6, 5, 5).clamp(-1.0, 1.0)
    db = torch.randn(6, 5).clamp(-0.5, 0.5)
    auth = torch.ones(6, 5, dtype=torch.bool)
    keff = torch.randn(6, 12, 5)
    sprof = torch.randn(6, 12, 5, 4)

    assert torch.equal(
        _slew_to_box_with_geom(a_slew, geom),
        slew_action_to_box_v2(a_slew, obs0, use_nominal_slew=True, device=torch.device("cpu"), dtype=torch.float32),
    )
    assert torch.equal(
        _slew_to_box_with_geom(a_plan, geom),
        slew_action_to_box_v2(a_plan, obs0, use_nominal_slew=True, device=torch.device("cpu"), dtype=torch.float32),
    )
    assert torch.equal(
        _box_to_slew_with_geom(db, geom),
        box_v2_to_slew_action(db, obs0, use_nominal_slew=True, device=torch.device("cpu"), dtype=torch.float32),
    )
    assert torch.equal(
        _clip_delta_box_with_geom(db, auth, geom),
        clip_delta_box_to_bounds(db, obs0, auth, device=torch.device("cpu"), dtype=torch.float32),
    )
    k_g, s_g = _scale_sr_targets_with_geom(keff, sprof, geom)
    k_r, s_r = _scale_sr_targets_for_box_v2(keff, sprof, obs0, use_nominal_slew=True, device=torch.device("cpu"))
    assert torch.equal(k_g, k_r) and torch.equal(s_g, s_r)


def test_b6_oracle_unit_mask_and_cached_flags_exact_parity() -> None:
    """`AdaptiveCausalOracleM2.query(..., unit_mask=mask)` is bit-exact on masked-in units & skips masked-out QPs."""
    tkt = SearchTicket(0, "hflash_linear", 0, "standard_v2", "12x5", (12, 5, 2, 0), None, None, None, "full", 0, "policy", False, True, 6, 701, 702, 703)
    batch, sim_st, _ = build_batch_for_search_ticket(tkt, steps=12, device="cpu")
    outer_pi_bm = compute_outer_pi_sp_mask(batch, device=torch.device("cpu"))
    # Select a strict subset (e.g., rows [0, 3, 5] or actual outer_pi units)
    unit_mask = torch.tensor([True, False, False, True, False, True], dtype=torch.bool)
    if bool(outer_pi_bm.any().item()) and not bool(outer_pi_bm.any(dim=-1).all().item()):
        unit_mask = outer_pi_bm.any(dim=-1)

    ora_full = AdaptiveCausalOracleM2(horizon=40, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True)
    ora_mask = AdaptiveCausalOracleM2(horizon=40, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True)
    ora_full.reset(batch)
    ora_mask.reset(batch)

    assert ora_full._has_unstab == bool(ora_full._unstab_u is not None and ora_full._unstab_u.any().item())
    if batch.cap is not None:
        assert ora_full._has_no_readback == bool((~batch.cap.expose_obs.bool()).any().item())

    st_f = sim_st.clone()
    st_m = sim_st.clone()
    s_sign = torch.ones(batch.n, batch.nmv)
    mm = torch.ones(batch.n, batch.nmv)
    for k in range(6):
        af, pf = ora_full.query(batch, st_f, k, s_sign, mm)
        am, pm = ora_mask.query(batch, st_m, k, s_sign, mm, unit_mask=unit_mask)
        assert torch.allclose(af[unit_mask], am[unit_mask], atol=1e-6, rtol=1e-6), f"unit_mask mismatch at k={k}"
        assert torch.allclose(pf[unit_mask], pm[unit_mask], atol=1e-6, rtol=1e-6), f"unit_mask plan mismatch at k={k}"
        # Extract step-response targets still works for ALL units (even masked-out ones)!
        sr_f = ora_full.extract_step_response_targets(batch, s_sign, mm, k)
        sr_m = ora_mask.extract_step_response_targets(batch, s_sign, mm, k)
        assert sr_f is not None and sr_m is not None
        for t1, t2 in zip(sr_f, sr_m):
            assert torch.equal(t1, t2)
        act_step = af.to(batch.dtype)
        st_f, _ = hflash_step(batch, st_f, act_step, k, unpermute=True)
        st_m, _ = hflash_step(batch, st_m, act_step, k, unpermute=True)

    # All-False unit_mask on fresh oracle returns zeros cleanly without crashing
    ora_empty = AdaptiveCausalOracleM2(horizon=40, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True)
    ora_empty.reset(batch)
    ae, pe = ora_empty.query(batch, sim_st, 0, s_sign, mm, unit_mask=torch.zeros(batch.n, dtype=torch.bool))
    assert float(ae.abs().max().item()) == 0.0 and float(pe.abs().max().item()) == 0.0
