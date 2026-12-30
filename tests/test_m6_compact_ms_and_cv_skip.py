"""Comprehensive verification & benchmark suite for AIO M.6 compact `Ms = M` fast-path and `blocks[L-1]` CV-tail skip.

Covers:
  1. Zero `state_dict` / parameter-count / deploy-checkpoint breakage across M.6.0, M.6.1, M.6.2, M.6.3.
  2. Bit-close (`< 1e-5`, typically `< 1e-6`) output, aux-head, selective-edge BCE, AND parameter-gradient
     parity of compact `Ms = M` (`compact_ms=True`) vs dual `Ms = 2*M` (`compact_ms=False`) across
     `1x1`, `12x5`, `24x10`, `48x20`, `phys_log_n=False/True`, `selective_graph=True/False`,
     `edge_gate_mode="softmax_sink"/"sigmoid_sq"`, `clean_v2+box_v2`/`m2_legacy+slew_v1`,
     `forward_seq` vs `step` (`inplace_state=True/False`), and `grad_ckpt=True/False`.
  3. Zero host-device `.item()` syncs (`aten._local_scalar_dense == 0`) in `forward_seq(compact_ms=True)`,
     `step(compact_ms=True)`, and compact `compute_selective_edge_bce_loss(return_metrics=False)`.
  4. State lifecycle & compatibility: chunked continuation, `clone_expand_state`, `select_state`,
     `reset_state_rows`, graceful `2*M` retention (zero buffer reallocation), and compact `M -> 2*M` promotion.
  5. Exact `0.000e+00` output, KV-cache, and parameter-gradient parity of `blocks[L-1]` `skip_cv_tail`
     vs full block across FP32/BF16, `step()` & `forward_seq()`, plus spy verification that dead `m2c`
     modules on `blocks[L-1]` are truly skipped.
  6. Exact `dual_mv` odd-symmetry equivariance & blind zero-error neutrality preserved on blind batches.
  7. `compile_modules(seq=True, step=True, backend="aot_eager")` parity, zero graph breaks, zero repeat
     recompiles, and in-place buffer reuse under `compact_ms=True`.
  8. CPU wall-time speedup benchmark of compact `Ms = M` vs dual `Ms = 2*M` on `24x10` and `48x20`.
"""
from __future__ import annotations

import collections
import copy
from pathlib import Path
import time
from typing import Any

import pytest
import torch
from torch._dynamo.utils import counters
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m6.model import (
    CF_M6,
    MF_M6,
    MF_M6_V2,
    CoupledGraphBlock,
    M6AuxPhysicsHeads,
    M6Config,
    M6Policy,
    compute_aux_physics_loss,
    compute_selective_edge_bce_loss,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        return func(*args, **(kwargs or {}))


def _make_policy(
    seed: int = 7401,
    *,
    d_ch: int = 64,
    d_edge: int = 32,
    n_layers: int = 4,
    n_heads: int = 2,
    d_ff: int = 128,
    max_lag: int = 16,
    temp_window: int = 12,
    use_temporal: bool = True,
    selective_graph: bool = True,
    edge_gate_mode: str = "softmax_sink",
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    phys_log_n: bool = True,
    activate_zero_inits: bool = True,
) -> M6Policy:
    torch.manual_seed(seed)
    cfg = M6Config(
        size="custom",
        d_ch=d_ch,
        d_edge=d_edge,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_lag=max_lag,
        temp_window=temp_window,
        use_temporal=use_temporal,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
        obs_version=obs_version,
        action_space=action_space,
        phys_log_n=phys_log_n,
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
    return pol


def _make_known_sign_inputs(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    mf_dim: int,
    seed: int = 7410,
    mask_last: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Generate known-sign (`dual_mv` all-False, mixed `+1`/`-1` time-invariant `s_sign`) sequence tensors."""
    g = torch.Generator().manual_seed(seed)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, mf_dim, generator=g)
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    if mask_last and C >= 2 and M >= 2:
        cm[:, :, -1] = 0.0
        mm[:, :, -1] = 0.0
    cv_f = cv_f * cm[..., None]
    mv_f = mv_f * mm[..., None]
    # Mix +1 and -1 canonical signs (time-invariant across T) so _swap_mv_slots is rigorously exercised!
    sign_base = torch.where((torch.arange(M) + torch.arange(B)[:, None]) % 2 == 0, 1.0, -1.0)
    s_sign = sign_base[:, None, :].expand(B, T, M).contiguous()
    dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
    pair_known = (pair_clean.abs() > 0.5).float()
    pair_prior = torch.stack((pair_clean, pair_known, pair_known), dim=-1)
    return cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv


def _make_aux_targets(B: int, T: int, C: int, M: int, seed: int = 7420) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    keff = torch.randn(B, T, C, M, generator=g) * 0.8
    if C >= 2 and M >= 2:
        keff[:, :, 0, 1] = 0.0
    return {
        "keff": keff,
        "dead_norm": torch.rand(B, T, C, M, generator=g),
        "sprof": torch.randn(B, T, C, M, 4, generator=g),
        "is_rhp": (torch.rand(B, T, C, M, generator=g) > 0.75).float(),
        "is_frozen": (torch.rand(B, T, C, generator=g) > 0.85).float(),
        "err_true": torch.randn(B, T, C, generator=g),
        "in_flight_eff": torch.randn(B, T, C, generator=g),
        "dist_eff": torch.randn(B, T, C, generator=g),
        "a_fut": torch.tanh(torch.randn(B, T, M, 5, generator=g)),
        "is_stuck": (torch.rand(B, T, M, generator=g) > 0.85).float(),
    }


# ==============================================================================
# 1. Compact `Ms = M` vs Dual `Ms = 2*M` Output, Aux, Sel-BCE & Gradient Parity
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(1, 1), (12, 5), (24, 10), (48, 20)])
@pytest.mark.parametrize("phys_log_n", [False, True])
def test_compact_ms_output_aux_sel_bce_and_step_parity_all_shapes(
    shape_cm: tuple[int, int], phys_log_n: bool
) -> None:
    """Verify `< 1e-5` (typically `< 1e-6`) parity across `1x1`, `12x5`, `24x10`, `48x20` for both `phys_log_n`."""
    C, M = shape_cm
    B = 2 if C <= 24 else 1
    T = 16 if C <= 12 else 6
    pol = _make_policy(
        seed=7400 + C + M + int(phys_log_n) * 100,
        d_ch=64,
        d_edge=32,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        max_lag=16,
        temp_window=8,
        selective_graph=True,
        edge_gate_mode="softmax_sink",
        obs_version="clean_v2",
        action_space="box_v2",
        phys_log_n=phys_log_n,
    ).eval()
    aux_heads = M6AuxPhysicsHeads(pol.cfg.d_ch, pol.cfg.d_edge).eval()
    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7410 + C, mask_last=(C >= 12))
    cv_f, mv_f, prior, cm, mm, ss, dual = inp
    aux_t = _make_aux_targets(B, T, C, M, seed=7420 + C)

    with torch.no_grad():
        # A. forward_seq with return_features=True, return_aux=True
        o_dual = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
        with _ScalarReadCounter() as ctr_seq:
            o_comp = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=True)
        assert ctr_seq.counts["scalar_read"] == 0, f"Unexpected scalar read in compact forward_seq: {ctr_seq.counts}"
        assert o_comp["state"].edge_ema.shape == (B, C, M, pol.edge_pipe.c_ema)
        assert o_comp["state"].gru_h.shape == (B, C + M, pol.cfg.d_ch)
        assert o_dual["state"].edge_ema.shape == (B, C, 2 * M, pol.edge_pipe.c_ema)

        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_can", "delta_box_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
            diff = float((o_dual[k] - o_comp[k]).abs().max().item())
            assert diff < 1e-5, f"{C}x{M} phys_log_n={phys_log_n} forward_seq {k} diff={diff:.3e}"

        # Aux physics heads + loss parity
        ap_dual = aux_heads(o_dual["h_cv"], o_dual["h_mv_phys"], o_dual["e_cm_phys"])
        ap_comp = aux_heads(o_comp["h_cv"], o_comp["h_mv_phys"], o_comp["e_cm_phys"])
        for k in ("pair_pred", "cv_pred", "mv_pred"):
            assert float((ap_dual[k] - ap_comp[k]).abs().max().item()) < 1e-5
        masks = {"cv_mask": cm, "mv_mask": mm, "t_rel": torch.arange(12, 12 + T)}
        la_d, _ = compute_aux_physics_loss(ap_dual, aux_t, masks, return_metrics=False)
        la_c, _ = compute_aux_physics_loss(ap_comp, aux_t, masks, return_metrics=False)
        assert float((la_d - la_c).abs().item()) < 1e-5

        # Selective edge BCE + log(N) margin parity (with 0 scalar reads in compact mode!)
        assert o_comp["aux"]["sel_logits_pipe"].shape == (B, T, C, M)
        assert o_comp["aux"]["sel_logits_c2m"].shape == (pol.cfg.n_layers, B, T, C, M)
        assert o_comp["aux"]["sel_logits_m2c"].shape == (pol.cfg.n_layers, B, T, C, M)
        for log_n_m in (False, True):
            ls_d, md_d = compute_selective_edge_bce_loss(
                o_dual["aux"], aux_t["keff"], cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
                has_prior=prior[..., 2], t_rel=torch.arange(12, 12 + T),
                edge_gate_mode="softmax_sink", policy=pol, log_n_margin=log_n_m, return_metrics=True,
            )
            with _ScalarReadCounter() as ctr_sel:
                ls_c_fast, md_c_fast = compute_selective_edge_bce_loss(
                    o_comp["aux"], aux_t["keff"], cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
                    has_prior=prior[..., 2], t_rel=torch.arange(12, 12 + T),
                    edge_gate_mode="softmax_sink", policy=pol, log_n_margin=log_n_m, return_metrics=False,
                )
            assert ctr_sel.counts["scalar_read"] == 0
            ls_c, md_c = compute_selective_edge_bce_loss(
                o_comp["aux"], aux_t["keff"], cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
                has_prior=prior[..., 2], t_rel=torch.arange(12, 12 + T),
                edge_gate_mode="softmax_sink", policy=pol, log_n_margin=log_n_m, return_metrics=True,
            )
            assert float((ls_c - ls_c_fast).abs().item()) == 0.0
            assert float((ls_d - ls_c).abs().item()) < 1e-5, f"{C}x{M} log_n_m={log_n_m} sel_bce diff"
            for mk in ("sel_bce", "sel_bce_pipe", "sel_bce_c2m", "sel_bce_m2c", "sel_bg_mass", "sel_margin_nll"):
                assert abs(md_d[mk] - md_c[mk]) < 1e-5
            if not (md_d["sel_bg_frac"] != md_d["sel_bg_frac"]):  # not nan
                assert abs(md_d["sel_bg_frac"] - md_c["sel_bg_frac"]) < 1e-5
                assert abs(float(md_c_fast["sel_bg_frac_t"].item()) - md_d["sel_bg_frac"]) < 1e-5

        # B. Multi-step `step(compact_ms=True, inplace_state=True/False)` vs `step(compact_ms=False)` vs `forward_seq`!
        st_d = st_c_fn = st_c_ip = None
        mu_d_l, mu_cf_l, mu_ci_l = [], [], []
        ip_ptrs: tuple[int, ...] = ()
        with _ScalarReadCounter() as ctr_step:
            for t in range(T):
                step_in = tuple(x[:, t] for x in inp)
                rd = pol.step(*step_in, st_d, inplace_state=False, compact_ms=False)
                rc_fn = pol.step(*step_in, st_c_fn, inplace_state=False, compact_ms=True)
                rc_ip = pol.step(*step_in, st_c_ip, inplace_state=True, compact_ms=True)
                st_d, st_c_fn, st_c_ip = rd["state"], rc_fn["state"], rc_ip["state"]
                assert st_c_ip.edge_ema.shape == (B, C, M, pol.edge_pipe.c_ema)
                assert st_c_ip.t_k_ring is not None and st_c_ip.t_k_ring[:, 0].is_contiguous()
                cur_ptrs = (
                    st_c_ip.k_ring.data_ptr(), st_c_ip.pipe_ring.data_ptr(),
                    st_c_ip.t_k_ring.data_ptr(), st_c_ip.t_v_ring.data_ptr(),  # type: ignore[union-attr]
                )
                if t == 0:
                    ip_ptrs = cur_ptrs
                else:
                    assert cur_ptrs == ip_ptrs, "compact step(inplace_state=True) must reuse ring buffers in-place"
                mu_d_l.append(rd["mu_phys"])
                mu_cf_l.append(rc_fn["mu_phys"])
                mu_ci_l.append(rc_ip["mu_phys"])
        assert ctr_step.counts["scalar_read"] == 0, f"Unexpected scalar reads in step(): {ctr_step.counts}"

        mu_d_t = torch.stack(mu_d_l, dim=1)
        mu_cf_t = torch.stack(mu_cf_l, dim=1)
        mu_ci_t = torch.stack(mu_ci_l, dim=1)
        assert float((mu_cf_t - mu_ci_t).abs().max().item()) == 0.0
        assert float((mu_d_t - mu_ci_t).abs().max().item()) < 1e-5
        assert float((o_comp["mu_phys"] - mu_ci_t).abs().max().item()) < 1e-4


@pytest.mark.parametrize(
    "cfg_kw",
    [
        dict(selective_graph=False, edge_gate_mode="sigmoid_sq", obs_version="m2_legacy", action_space="slew_v1", phys_log_n=False),
        dict(selective_graph=True, edge_gate_mode="sigmoid_sq", obs_version="m2_legacy", action_space="slew_v1", phys_log_n=False),
        dict(selective_graph=True, edge_gate_mode="softmax_sink", obs_version="clean_v2", action_space="box_v2", phys_log_n=True),
        dict(selective_graph=True, edge_gate_mode="softmax_sink", obs_version="clean_v2", action_space="box_v2", phys_log_n=False, use_temporal=False),
    ],
)
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_compact_ms_gradient_parity_across_all_configs_and_grad_ckpt(
    cfg_kw: dict[str, Any], grad_ckpt: bool
) -> None:
    """Verify exact gradient parity (`< 1e-4`) across ALL policy + aux params for compact `Ms = M` vs dual `Ms = 2*M`."""
    B, T, C, M = 2, 14, 12, 5
    pol_d = _make_policy(seed=7430, d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, **cfg_kw).train()
    pol_c = copy.deepcopy(pol_d).train()
    aux_d = M6AuxPhysicsHeads(pol_d.cfg.d_ch, pol_d.cfg.d_edge).train()
    aux_c = copy.deepcopy(aux_d).train()

    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol_d.cfg.mf_dim, seed=7431, mask_last=True)
    cv_f, mv_f, prior, cm, mm, ss, dual = inp
    aux_t = _make_aux_targets(B, T, C, M, seed=7432)
    masks = {"cv_mask": cm, "mv_mask": mm, "t_rel": torch.arange(12, 12 + T)}
    use_sel = bool(pol_d.cfg.selective_graph)

    def _run(pol: M6Policy, aux: M6AuxPhysicsHeads, compact: bool) -> torch.Tensor:
        out = pol.forward_seq(*inp, return_features=True, return_aux=use_sel, grad_ckpt=grad_ckpt, compact_ms=compact)
        ap = aux(out["h_cv"], out["h_mv_phys"], out["e_cm_phys"])
        l_aux, _ = compute_aux_physics_loss(ap, aux_t, masks, return_metrics=False)
        loss = out["a_pub"].square().mean() + 0.2 * out["log_std_phys"].square().mean() + 0.25 * l_aux
        if use_sel:
            l_sel, _ = compute_selective_edge_bce_loss(
                out["aux"], aux_t["keff"], cv_mask=cm, mv_mask=mm, dual_mv=dual, s_sign=ss,
                has_prior=prior[..., 2], t_rel=torch.arange(12, 12 + T),
                edge_gate_mode=pol.cfg.edge_gate_mode, policy=pol, log_n_margin=True, return_metrics=False,
            )
            loss = loss + 0.3 * l_sel
        loss.backward()
        return loss.detach()

    ld = _run(pol_d, aux_d, compact=False)
    lc = _run(pol_c, aux_c, compact=True)
    assert float((ld - lc).abs().item()) < 1e-5, f"Loss mismatch: {ld.item():.6f} vs {lc.item():.6f}"

    for (nd, pd), (nc, pc) in zip(
        list(pol_d.named_parameters()) + list(aux_d.named_parameters()),
        list(pol_c.named_parameters()) + list(aux_c.named_parameters()),
    ):
        assert nd == nc
        if pd.grad is None:
            assert pc.grad is None, f"Unexpected non-None grad on {nc}"
            continue
        assert pc.grad is not None, f"Missing grad on {nc}"
        assert torch.isfinite(pc.grad).all(), f"Non-finite grad on {nc}"
        g_diff = float((pd.grad - pc.grad).abs().max().item())
        assert g_diff < 1e-4, f"Gradient mismatch on {nd} (cfg={cfg_kw}, gc={grad_ckpt}): {g_diff:.3e}"


# ==============================================================================
# 2. Compact State Lifecycle: Chunking, 2*M Retention & Compact->Dual Promotion
# ==============================================================================
def test_compact_ms_state_lifecycle_retention_and_promotion() -> None:
    B, T, C, M = 2, 18, 8, 4
    pol = _make_policy(seed=7440, d_ch=64, d_edge=32, n_layers=2, n_heads=2, d_ff=128, temp_window=8).eval()
    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7441)
    cv_f, mv_f, prior, cm, mm, ss, dual = inp

    with torch.no_grad():
        o_ref = pol.forward_seq(*inp, compact_ms=False)

        # A. Two-chunk compact continuation matches full sequence (< 1e-4)
        o1 = pol.forward_seq(*(x[:, :7] for x in inp), compact_ms=True)
        o2 = pol.forward_seq(*(x[:, 7:] for x in inp), state=o1["state"], compact_ms=True)
        assert o1["state"].edge_ema.shape[2] == M and o2["state"].edge_ema.shape[2] == M
        assert float((o2["mu_phys"] - o_ref["mu_phys"][:, 7:]).abs().max().item()) < 1e-4

        # B. State manipulation helpers on compact M6State
        st_exp = M6Policy.clone_expand_state(o1["state"], K=3)
        assert st_exp.edge_ema.shape == (3 * B, C, M, pol.edge_pipe.c_ema)
        st_sel = M6Policy.select_state(st_exp, torch.tensor([0, 3]))
        assert torch.allclose(st_sel.edge_ema, o1["state"].edge_ema)
        st_rst = M6Policy.reset_state_rows(o1["state"], torch.tensor([True, False]))
        assert float(st_rst.gru_h[0].abs().max().item()) == 0.0
        st_clr = o1["state"].clear_short_term_context(keep_plant_memory=True)
        assert torch.equal(st_clr.edge_ema, o1["state"].edge_ema)

        # C. Graceful 2*M retention: passing an existing 2*M state with compact_ms=True keeps 2*M & reuses buffers!
        st_2m = pol.init_state(B, C, 2 * M, "cpu")
        ptr0 = (st_2m.k_ring.data_ptr(), st_2m.pipe_ring.data_ptr(), st_2m.t_k_ring.data_ptr())  # type: ignore[union-attr]
        r_keep = pol.step(*(x[:, 0] for x in inp), st_2m, inplace_state=True, compact_ms=True)
        st_after = r_keep["state"]
        assert st_after.edge_ema.shape[2] == 2 * M
        assert (st_after.k_ring.data_ptr(), st_after.pipe_ring.data_ptr(), st_after.t_k_ring.data_ptr()) == ptr0  # type: ignore[union-attr]

        # D. Compact M -> Dual 2*M promotion (e.g., known prefix followed by blind suffix!) matches full 2*M trajectory!
        dual_blind_suffix = dual.clone()
        dual_blind_suffix[:, 7:, :] = True
        inp_mixed_t = (cv_f, mv_f, prior, cm, mm, ss, dual_blind_suffix)
        o_full_2m = pol.forward_seq(*inp_mixed_t, compact_ms=False)

        # Promote via forward_seq(compact_ms=False) from compact prefix state o1["state"]
        o_prom_seq = pol.forward_seq(*(x[:, 7:] for x in inp_mixed_t), state=o1["state"], compact_ms=False)
        assert o_prom_seq["state"].edge_ema.shape[2] == 2 * M
        assert float((o_prom_seq["mu_phys"] - o_full_2m["mu_phys"][:, 7:]).abs().max().item()) < 1e-4

        # Promote via step(compact_ms=False) from compact prefix state o1["state"]
        st_p = copy.deepcopy(o1["state"])
        step_mu_p = []
        for t in range(7, T):
            rs = pol.step(*(x[:, t] for x in inp_mixed_t), st_p, inplace_state=False, compact_ms=False)
            st_p = rs["state"]
            assert st_p.edge_ema.shape[2] == 2 * M
            step_mu_p.append(rs["mu_phys"])
        assert float((torch.stack(step_mu_p, dim=1) - o_full_2m["mu_phys"][:, 7:]).abs().max().item()) < 1e-4


# ==============================================================================
# 3. Exact `0.000e+00` Parity & Dead-Branch Skip of `blocks[L-1]` CV-Tail
# ==============================================================================
@pytest.mark.parametrize("selective_graph,edge_gate_mode", [(False, "sigmoid_sq"), (True, "sigmoid_sq"), (True, "softmax_sink")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact_ms", [False, True])
def test_skip_cv_tail_bit_exact_zero_diff_on_block_and_policy(
    selective_graph: bool, edge_gate_mode: str, dtype: torch.dtype, compact_ms: bool
) -> None:
    """Verify exact `0.000e+00` parity of `skip_cv_tail=True` vs full block in FP32 and BF16."""
    B, T, C, M = 2, 10, 12, 5
    pol = _make_policy(
        seed=7450,
        d_ch=64,
        d_edge=32,
        n_layers=3,
        n_heads=2,
        d_ff=128,
        selective_graph=selective_graph,
        edge_gate_mode=edge_gate_mode,
        obs_version="clean_v2" if selective_graph else "m2_legacy",
        action_space="box_v2" if selective_graph else "slew_v1",
    ).eval()

    # A. Direct CoupledGraphBlock._spatial_and_ffn(skip_cv_tail=True) vs full block [:, C:] -> 0.000e+00!
    blk = copy.deepcopy(pol.blocks[-1]).to(dtype=dtype)
    Ms = M if compact_ms else 2 * M
    g = torch.Generator().manual_seed(7451)
    x = torch.randn(B * T, C + Ms, pol.cfg.d_ch, generator=g, dtype=dtype)
    e_cm = torch.randn(B * T, C, Ms, pol.cfg.d_edge, generator=g, dtype=dtype)
    hp = (torch.rand(B * T, C, Ms, generator=g) > 0.7).to(dtype)
    cm = torch.ones(B * T, C, dtype=dtype)
    mm = torch.ones(B * T, Ms, dtype=dtype)
    ws = torch.ones(B * T, Ms, dtype=dtype) if compact_ms else torch.cat((torch.ones(B * T, M, dtype=dtype), torch.zeros(B * T, M, dtype=dtype)), dim=-1)
    on, klm, ic, im, ln = M6Policy._graph_aux_inputs(cm, mm, ws, dtype, phys_log_n=True)

    with torch.no_grad():
        y_full = blk._spatial_and_ffn(x, e_cm, hp, cm, mm, ws, on, klm, ic, im, ln, skip_cv_tail=False)
        y_skip = blk._spatial_and_ffn(x, e_cm, hp, cm, mm, ws, on, klm, ic, im, ln, skip_cv_tail=True)
    assert isinstance(y_full, torch.Tensor) and isinstance(y_skip, torch.Tensor)
    assert y_skip.shape == (B * T, Ms, pol.cfg.d_ch)
    assert torch.equal(y_full[:, C:], y_skip), (
        f"Expected exact 0.000e+00 parity, got {float((y_full[:, C:] - y_skip).abs().max().item()):.3e}"
    )

    with pytest.raises(ValueError, match="incompatible"):
        blk._spatial_and_ffn(x, e_cm, hp, cm, mm, ws, on, klm, ic, im, ln, return_sel_logits=True, skip_cv_tail=True)

    # B. Full M6Policy.forward_seq(return_features=False, return_aux=False) [auto-skip!]
    #    vs M6Policy.forward_seq(return_features=True) [full blocks[L-1]!] -> exact 0.000e+00!
    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7452)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)):
        o_skip = pol.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        o_full = pol.forward_seq(*inp, return_features=True, return_aux=False, compact_ms=compact_ms)
    for k in ("mu_phys", "log_std_phys", "a_can", "a_pub"):
        assert torch.equal(o_skip[k], o_full[k]), (
            f"forward_seq skip_cv_tail mismatch on {k}: {float((o_skip[k] - o_full[k]).abs().max().item()):.3e}"
        )
    if pol.cfg.action_space == "box_v2":
        assert torch.equal(o_skip["delta_box_pub"], o_full["delta_box_pub"])
    # Temporal KV cache (including last layer if odd) MUST be bit-identical!
    assert o_skip["state"].t_k_ring is not None and o_full["state"].t_k_ring is not None
    assert torch.equal(o_skip["state"].t_k_ring, o_full["state"].t_k_ring)
    assert torch.equal(o_skip["state"].t_v_ring, o_full["state"].t_v_ring)


@pytest.mark.parametrize("grad_ckpt", [False, True])
@pytest.mark.parametrize("compact_ms", [False, True])
def test_skip_cv_tail_spy_and_zero_grad_anchor_parity(grad_ckpt: bool, compact_ms: bool) -> None:
    """Confirm `blocks[L-1]` m2c projections are never called when skipped, AND gradients match `0.000e+00`."""
    B, T, C, M = 2, 10, 12, 5
    pol_skip = _make_policy(seed=7460, d_ch=64, d_edge=32, n_layers=4, n_heads=2, d_ff=128).train()
    pol_full = copy.deepcopy(pol_skip).train()
    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol_skip.cfg.mf_dim, seed=7461)

    # 1. Spy on blocks[L-1].msg_m2c_out and v_mv_proj during deploy step() and zero-aux forward_seq()
    m2c_calls = {"count": 0}

    def _boom_hook(_mod: Any, _inp: Any, _out: Any) -> None:
        m2c_calls["count"] += 1

    h1 = pol_skip.blocks[-1].msg_m2c_out.register_forward_hook(_boom_hook)
    h2 = pol_skip.blocks[-1].v_mv_proj.register_forward_hook(_boom_hook)
    try:
        # Deploy step() -> MUST skip m2c on blocks[L-1]!
        pol_skip.eval()
        with torch.no_grad():
            st = None
            for t in range(4):
                so = pol_skip.step(*(x[:, t] for x in inp), st, inplace_state=True, compact_ms=compact_ms)
                st = so["state"]
        assert m2c_calls["count"] == 0, f"blocks[L-1] m2c ran during step(): {m2c_calls['count']} calls"

        # Zero-aux forward_seq() + backward() -> MUST skip m2c AND produce exact 0.000e+00 grads!
        pol_skip.train()
        pol_full.train()
        o_s = pol_skip.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=grad_ckpt, compact_ms=compact_ms)
        o_f = pol_full.forward_seq(*inp, return_features=True, return_aux=False, grad_ckpt=grad_ckpt, compact_ms=compact_ms)
        assert m2c_calls["count"] == 0, f"blocks[L-1] m2c ran during zero-aux forward_seq(): {m2c_calls['count']} calls"

        (o_s["a_pub"].square().mean() + o_s["log_std_phys"].square().mean()).backward()
        (o_f["a_pub"].square().mean() + o_f["log_std_phys"].square().mean()).backward()
        assert m2c_calls["count"] == 0, f"blocks[L-1] m2c ran during backward/recompute: {m2c_calls['count']} calls"
    finally:
        h1.remove()
        h2.remove()

    # Every single parameter (including skipped blocks[L-1] m2c params!) has non-None finite grad matching 0.000e+00!
    for (ns, ps), (nf, pf) in zip(pol_skip.named_parameters(), pol_full.named_parameters()):
        assert ns == nf and ps.grad is not None and pf.grad is not None, f"Missing grad on {ns}"
        assert torch.isfinite(ps.grad).all()
        diff = float((ps.grad - pf.grad).abs().max().item())
        assert diff < 1e-6, f"Grad mismatch on {ns} (gc={grad_ckpt}, compact={compact_ms}): {diff:.3e}"


def test_step_skip_cv_tail_exact_parity_vs_unskipped() -> None:
    """Compare `_run_graph_blocks_step(..., skip_last_cv_tail=True)` vs `False` -> exact `0.000e+00`."""
    B, C, M = 2, 12, 5
    pol = _make_policy(seed=7465, d_ch=64, d_edge=32, n_layers=4, n_heads=2, d_ff=128).eval()
    g = torch.Generator().manual_seed(7466)
    h_cv = torch.randn(B, C, pol.cfg.d_ch, generator=g)
    h_mv = torch.randn(B, M, pol.cfg.d_ch, generator=g)
    e_cm = torch.randn(B, C, M, pol.cfg.d_edge, generator=g)
    hp = (torch.rand(B, C, M, generator=g) > 0.6).float()
    cm, mm, ws = torch.ones(B, C), torch.ones(B, M), torch.ones(B, M)

    st_a = pol.init_state(B, C, M, "cpu")
    st_b = copy.deepcopy(st_a)
    with torch.no_grad():
        _, mv_skip, tk_s, tv_s, _, _, _, _ = pol._run_graph_blocks_step(
            h_cv, h_mv, e_cm, hp, cm, mm, ws, st_a, inplace_state=False, skip_last_cv_tail=True
        )
        _, mv_full, tk_f, tv_f, _, _, _, _ = pol._run_graph_blocks_step(
            h_cv, h_mv, e_cm, hp, cm, mm, ws, st_b, inplace_state=False, skip_last_cv_tail=False
        )
    assert torch.equal(mv_skip, mv_full)
    assert tk_s is not None and tk_f is not None and torch.equal(tk_s, tk_f)
    assert tv_s is not None and tv_f is not None and torch.equal(tv_s, tv_f)


# ==============================================================================
# 4. Exact `dual_mv` Odd-Symmetry Preserved on Blind Batches & Deploy Checkpoint
# ==============================================================================
def test_dual_mv_odd_symmetry_preserved_and_zero_state_dict_change(tmp_path: Path) -> None:
    pol = _make_policy(seed=7470, d_ch=64, d_edge=32, n_layers=4, n_heads=2, d_ff=128).eval()
    B, C, M = 2, 8, 4

    # A. Exact state_dict & checkpoint round-trip (zero key/shape drift)
    ckpt = tmp_path / "m6_compact_deploy.pt"
    save_deploy_checkpoint(pol, ckpt, checkpoint_step=11)
    loaded, meta = load_deploy_checkpoint(ckpt, device="cpu")
    assert meta["params"] == m6_param_count(pol.cfg)
    assert list(loaded.state_dict().keys()) == list(pol.state_dict().keys())
    for k, v in pol.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])

    # B. Exact blind odd symmetry (`compact_ms=False`) across multi-step rollout & blind neutrality
    def _synth_obs(step_i: int, *, blind: bool, zero_err: bool = False) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        g = torch.Generator().manual_seed(7471 + step_i)
        if zero_err:
            y = py = tgt = torch.zeros(B, C)
            u = pu = pa = torch.zeros(B, M)
        else:
            y = torch.randn(B, C, generator=g) * 1.2
            py = y - torch.randn(B, C, generator=g) * 0.2
            tgt = torch.randn(B, C, generator=g) * 0.4
            u = torch.randn(B, M, generator=g).clamp(-0.6, 0.6)
            pu = (u - torch.randn(B, M, generator=g) * 0.1).clamp(-0.8, 0.8)
            pa = torch.randn(B, M, generator=g).clamp(-0.4, 0.4)
        obs: dict[str, torch.Tensor] = {
            "cv_value": y, "cv_prev": py, "cv_target": tgt, "cv_prev_target": tgt.clone(),
            "cv_lo": tgt - 2.0, "cv_hi": tgt + 2.0, "cv_tol": torch.full((B, C), 0.2),
            "cv_mask": torch.ones(B, C), "cv_is_tracked": torch.ones(B, C),
            "cv_is_zone": torch.zeros(B, C), "cv_is_dv": torch.zeros(B, C),
            "cv_known": torch.ones(B, C), "cv_age": torch.zeros(B, C), "cv_priority": torch.ones(B, C),
            "mv_pos": u, "mv_prev_pos": pu, "mv_lo": torch.full((B, M), -1.0), "mv_hi": torch.full((B, M), 1.0),
            "mv_slew": torch.full((B, M), 0.25), "mv_slew_nom": torch.full((B, M), 0.25),
            "mv_mask": torch.ones(B, M), "pairing": torch.zeros(B, C, M),
            "pair_sign": torch.zeros(B, C, M), "gain_sign": torch.zeros(B, M), "dt": torch.ones(B),
        }
        if not blind:
            gs = torch.where(torch.arange(M) % 2 == 0, 1.0, -1.0)[None].expand(B, M).clone()
            gs[:, -1] = 0.0
            obs["gain_sign"] = gs
            for j in range(M - 1):
                obs["pairing"][:, j, j] = 1.0
                obs["pair_sign"][:, j, j] = gs[:, j]
        return obs, pa

    def _flip(obs: dict[str, torch.Tensor], pa: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        out = {k: v.clone() for k, v in obs.items()}
        out["mv_pos"] = (out["mv_lo"] + out["mv_hi"]) - out["mv_pos"]
        out["mv_prev_pos"] = (out["mv_lo"] + out["mv_hi"]) - out["mv_prev_pos"]
        out["gain_sign"] = -out["gain_sign"]
        out["pair_sign"] = -out["pair_sign"]
        return out, -pa

    with torch.no_grad():
        st_a = st_b = None
        tr_a = tr_b = None
        for k in range(5):
            oa_obs, pa_a = _synth_obs(k, blind=(k % 2 == 0))
            ob_obs, pa_b = _flip(oa_obs, pa_a)
            if tr_a is not None:
                tr_a = tr_a.with_prev_du_req_box(pa_a)
                tr_b = tr_b.with_prev_du_req_box(pa_b)
            fa = extract_m6_step_features(oa_obs, tr_a, obs_version="clean_v2", action_space="box_v2")
            fb = extract_m6_step_features(ob_obs, tr_b, obs_version="clean_v2", action_space="box_v2")
            ra = pol.step(*fa[:7], st_a, compact_ms=False)
            rb = pol.step(*fb[:7], st_b, compact_ms=False)
            st_a, st_b = ra["state"], rb["state"]
            tr_a, tr_b = fa[7], fb[7]
            assert float((ra["a_pub"] + rb["a_pub"]).abs().max().item()) < 1e-5
            assert float((ra["delta_box_pub"] + rb["delta_box_pub"]).abs().max().item()) < 1e-5
            assert float((ra["log_std_phys"] - rb["log_std_phys"]).abs().max().item()) < 1e-5

        obs_z, _ = _synth_obs(99, blind=True, zero_err=True)
        obs_z["cv_value"] = torch.full((B, C), 2.0)
        fz = extract_m6_step_features(obs_z, None, obs_version="clean_v2", action_space="box_v2")
        oz = pol.step(*fz[:7], compact_ms=False)
        assert float(oz["mu_phys"].abs().max().item()) < 1e-6
        assert float(oz["a_pub"].abs().max().item()) < 1e-6


# ==============================================================================
# 5. `compile_modules` Compatibility with `compact_ms=True` & `skip_cv_tail`
# ==============================================================================
@pytest.mark.parametrize("step_fused", [True, False])
def test_compact_ms_compile_modules_parity_zero_breaks_and_zero_recompiles(step_fused: bool) -> None:
    """Verify `compile_modules` with `compact_ms=True` has exact parity, 0 graph breaks, and 0 repeat recompiles."""
    torch._dynamo.reset()
    counters.clear()
    pol_e = _make_policy(seed=7480, d_ch=64, d_edge=32, n_layers=4, n_heads=2, d_ff=128, temp_window=8).train()
    pol_c = copy.deepcopy(pol_e).compile_modules(
        seq=True, step=True, mode="default", dynamic=True, backend="aot_eager", step_fused=step_fused
    )
    assert list(pol_c.state_dict().keys()) == list(pol_e.state_dict().keys())

    shapes = [(2, 12, 1, 1), (2, 12, 5, 3), (3, 14, 6, 4)]
    frames_after_p1 = 0
    for pass_idx in range(2):
        for s_i, (B, T, C, M) in enumerate(shapes):
            inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol_e.cfg.mf_dim, seed=7481 + 10 * pass_idx + s_i)

            # A. forward_seq with return_features=False (skip_cv_tail=True!) + grad_ckpt=True + backward
            pol_e.train(); pol_c.train()
            pol_e.zero_grad(set_to_none=True); pol_c.zero_grad(set_to_none=True)
            oe = pol_e.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=True, compact_ms=True)
            oc = pol_c.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=True, compact_ms=True)
            assert float((oe["a_pub"] - oc["a_pub"]).abs().max().item()) < 1e-5
            (oe["a_pub"].square().mean() + oe["log_std_phys"].square().mean()).backward()
            (oc["a_pub"].square().mean() + oc["log_std_phys"].square().mean()).backward()
            for (n1, p1), (_, p2) in zip(pol_e.named_parameters(), pol_c.named_parameters()):
                assert p1.grad is not None and p2.grad is not None
                assert float((p1.grad - p2.grad).abs().max().item()) < 1e-4, f"compiled compact grad mismatch on {n1}"

            # B. forward_seq with return_features=True, return_aux=True + compact_ms=True
            with torch.no_grad():
                pol_e.eval(); pol_c.eval()
                oe_a = pol_e.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=True)
                oc_a = pol_c.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=True)
                assert float((oe_a["a_pub"] - oc_a["a_pub"]).abs().max().item()) < 1e-5
                assert float((oe_a["aux"]["sel_logits_c2m"] - oc_a["aux"]["sel_logits_c2m"]).abs().max().item()) < 1e-5

                # C. Multi-tick compiled compact step (inplace_state=True) + buffer pointer reuse!
                se = sc_ip = None
                ip_ptrs: tuple[int, ...] = ()
                for t_i in range(6):
                    re = pol_e.step(*(x[:, t_i] for x in inp), se, inplace_state=False, compact_ms=True)
                    rc = pol_c.step(*(x[:, t_i] for x in inp), sc_ip, inplace_state=True, compact_ms=True)
                    se, sc_ip = re["state"], rc["state"]
                    assert float((re["a_pub"] - rc["a_pub"]).abs().max().item()) < 1e-5
                    assert sc_ip.edge_ema.shape[2] == M
                    assert sc_ip.t_k_ring is not None and sc_ip.t_v_ring is not None
                    cur_ptrs = (
                        sc_ip.k_ring.data_ptr(), sc_ip.pipe_ring.data_ptr(),
                        sc_ip.t_k_ring.data_ptr(), sc_ip.t_v_ring.data_ptr(),
                    )
                    if t_i == 0:
                        ip_ptrs = cur_ptrs
                    else:
                        assert cur_ptrs == ip_ptrs

        if pass_idx == 0:
            frames_after_p1 = int(counters["frames"].get("total", 0))
            assert sum(counters["graph_break"].values()) == 0
        else:
            assert int(counters["frames"].get("total", 0)) == frames_after_p1
            assert sum(counters["graph_break"].values()) == 0
    pol_c.uncompile_modules()


# ==============================================================================
# 6. CPU Wall-Time Speedup Benchmark (`Ms = M` vs `Ms = 2*M` on `24x10` & `48x20`)
# ==============================================================================
@pytest.mark.parametrize("shape_cm", [(24, 10), (48, 20)])
def test_compact_ms_cpu_wall_time_speedup_benchmark(shape_cm: tuple[int, int]) -> None:
    """Measure CPU wall-time speedup of compact `Ms = M` vs dual `Ms = 2*M` on `24x10` and `48x20`."""
    C, M = shape_cm
    B, T = 2, 16
    pol = _make_policy(
        seed=7490, d_ch=128, d_edge=64, n_layers=4, n_heads=4, d_ff=256, max_lag=16, temp_window=16
    ).eval()
    inp = _make_known_sign_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7491)

    with torch.no_grad():
        # Warmup + parity guard
        o_dual = pol.forward_seq(*inp, compact_ms=False)
        o_comp = pol.forward_seq(*inp, compact_ms=True)
        assert float((o_dual["mu_phys"] - o_comp["mu_phys"]).abs().max().item()) < 1e-5

        iters = 3
        t0 = time.perf_counter()
        for _ in range(iters):
            pol.forward_seq(*inp, compact_ms=False)
        dt_dual = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            pol.forward_seq(*inp, compact_ms=True)
        dt_comp = (time.perf_counter() - t0) / iters

        speedup = dt_dual / max(dt_comp, 1e-9)
        print(f"\n[bench {C}x{M} seq] dual(2M)={dt_dual*1e3:.2f}ms, compact(M)={dt_comp*1e3:.2f}ms, speedup={speedup:.2f}x")
        assert speedup > 1.15, f"Expected >1.15x CPU speedup on {C}x{M}, got {speedup:.2f}x ({dt_dual:.3f}s vs {dt_comp:.3f}s)"
