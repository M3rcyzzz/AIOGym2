"""Equivalence, gradient-parity, and safety tests for W27 wide-square pure-systems speedups."""
from __future__ import annotations

import copy
import torch
import torch.nn.functional as F

from aio.m6.edge_pipe_v2 import BiCausalNormEdgePipe, _causal_gated_scan_core
from aio.m6.latent_coord_v2 import MidEdgeRefiner, TwoHopSharedNeighborBias
from aio.m6.model import M6AuxPhysicsHeads
from aio.m7.deep_policy import M7DeepConfig, M7DeepPolicy
from aio.m7.edge_kernels import (
    c2m_bipartite_msg,
    dual_bipartite_msg,
    sel_logits_dual,
    sel_logits_single,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_causal_gated_scan_bmm_exact_parity_fwd_and_bwd() -> None:
    dev = _device()
    torch.manual_seed(2701)
    B, T, C, Ms, nt, K = 2, 32, 7, 6, 5, 4
    decay = torch.empty(B, T, 1, Ms, nt, 1, device=dev).uniform_(0.45, 1.0)
    inp = torch.randn(B, T, C, Ms, nt, K, device=dev)
    s0 = torch.randn(B, C, Ms, nt, K, device=dev)

    d1 = decay.clone().requires_grad_(True)
    i1 = inp.clone().requires_grad_(True)
    st1 = s0.clone().requires_grad_(True)
    o1, e1 = _causal_gated_scan_core(d1, i1, st1, strict_pos_decay=False)

    d2 = decay.clone().requires_grad_(True)
    i2 = inp.clone().requires_grad_(True)
    st2 = s0.clone().requires_grad_(True)
    o2, e2 = _causal_gated_scan_core(d2, i2, st2, strict_pos_decay=True)

    w = torch.randn_like(o1)
    (o1 * w).sum().backward()
    (o2 * w).sum().backward()

    assert float((o1 - o2).detach().abs().max()) < 5e-6
    assert float((e1 - e2).detach().abs().max()) < 5e-6
    assert float((d1.grad - d2.grad).abs().max()) < 1e-4
    assert float((i1.grad - i2.grad).abs().max()) < 1e-5
    assert float((st1.grad - st2.grad).abs().max()) < 1e-5


def test_edge_kernels_exact_parity_fwd_and_bwd() -> None:
    dev = _device()
    torch.manual_seed(2702)
    N_bt, C, M, D = 8, 6, 9, 96  # Non-power-of-2 D verifies tail masking
    e_u = torch.randn(N_bt, C, M, D, device=dev)
    wc = torch.softmax(torch.randn(N_bt, C, M, device=dev), dim=1)
    wm = torch.softmax(torch.randn(N_bt, C, M, device=dev), dim=2)
    vc = torch.randn(N_bt, C, D, device=dev)
    vm = torch.randn(N_bt, M, D, device=dev)

    # Dual bipartite msg
    args1 = [t.clone().requires_grad_(True) for t in (e_u, wc, wm, vc, vm)]
    oc_ref = torch.einsum("ncm,ncmd,ncd->nmd", args1[1], args1[0], args1[3])
    om_ref = torch.einsum("ncm,ncmd,nmd->ncd", args1[2], args1[0], args1[4])
    gc = torch.randn_like(oc_ref)
    gm = torch.randn_like(om_ref)
    ((oc_ref * gc).sum() + (om_ref * gm).sum()).backward()

    args2 = [t.clone().requires_grad_(True) for t in (e_u, wc, wm, vc, vm)]
    oc_op, om_op = dual_bipartite_msg(*args2)
    ((oc_op * gc).sum() + (om_op * gm).sum()).backward()

    assert float((oc_ref - oc_op).detach().abs().max()) < 1e-5
    assert float((om_ref - om_op).detach().abs().max()) < 1e-5
    for a1, a2 in zip(args1, args2):
        assert float((a1.grad - a2.grad).abs().max()) < 2e-5

    # Single c2m bipartite msg
    s1 = [t.clone().requires_grad_(True) for t in (e_u, wc, vc)]
    oc_s_ref = torch.einsum("ncm,ncmd,ncd->nmd", s1[1], s1[0], s1[2])
    (oc_s_ref * gc).sum().backward()
    s2 = [t.clone().requires_grad_(True) for t in (e_u, wc, vc)]
    oc_s_op = c2m_bipartite_msg(*s2)
    (oc_s_op * gc).sum().backward()
    assert float((oc_s_ref - oc_s_op).detach().abs().max()) < 1e-5
    for a1, a2 in zip(s1, s2):
        assert float((a1.grad - a2.grad).abs().max()) < 2e-5

    # Selective logits dual + single
    w1 = torch.randn(D, device=dev)
    b1 = torch.randn(1, device=dev)
    w2 = torch.randn(D, device=dev)
    b2 = torch.randn(1, device=dev)
    p1 = [t.clone().requires_grad_(True) for t in (e_u, w1, b1, w2, b2)]
    z1_ref = F.linear(p1[0].float(), p1[1].unsqueeze(0), p1[2])[..., 0]
    z2_ref = F.linear(p1[0].float(), p1[3].unsqueeze(0), p1[4])[..., 0]
    gz1 = torch.randn_like(z1_ref)
    gz2 = torch.randn_like(z2_ref)
    ((z1_ref * gz1).sum() + (z2_ref * gz2).sum()).backward()

    p2 = [t.clone().requires_grad_(True) for t in (e_u, w1, b1, w2, b2)]
    z1_op, z2_op = sel_logits_dual(*p2)
    ((z1_op * gz1).sum() + (z2_op * gz2).sum()).backward()

    assert float((z1_ref - z1_op).detach().abs().max()) < 1e-5
    assert float((z2_ref - z2_op).detach().abs().max()) < 1e-5
    for a1, a2 in zip(p1, p2):
        assert float((a1.grad - a2.grad).abs().max()) < 5e-5

    q1 = [t.clone().requires_grad_(True) for t in (e_u, w1, b1)]
    zs_ref = F.linear(q1[0].float(), q1[1].unsqueeze(0), q1[2])[..., 0]
    (zs_ref * gz1).sum().backward()
    q2 = [t.clone().requires_grad_(True) for t in (e_u, w1, b1)]
    zs_op = sel_logits_single(*q2)
    (zs_op * gz1).sum().backward()
    assert float((zs_ref - zs_op).detach().abs().max()) < 1e-5
    for a1, a2 in zip(q1, q2):
        assert float((a1.grad - a2.grad).abs().max()) < 5e-5


def test_two_hop_forward_from_proj_and_factored_mid_refiner_parity() -> None:
    dev = _device()
    torch.manual_seed(2703)
    N_bt, C, M, d_ch, d_edge, H = 6, 5, 7, 64, 32, 4
    th = TwoHopSharedNeighborBias(d_edge, H).to(dev)
    with torch.no_grad():
        th.head_mm.weight.normal_(0.0, 0.1)
        th.head_cc.weight.normal_(0.0, 0.1)
    e = torch.randn(N_bt, C, M, d_edge, device=dev)
    cm = torch.ones(N_bt, C, device=dev)
    mm = torch.ones(N_bt, M, device=dev)
    ws = torch.full((N_bt, M), 0.5, device=dev)

    out_std = th(e, cm, mm, mv_weight=ws)
    en = th.norm_edge(e)
    z_mv = th.proj_mv(en)
    z_cv = th.proj_cv(en)
    out_hf = th.forward_from_proj(z_mv, z_cv, cm, mm, mv_weight=ws, heads_first=True)
    assert float((out_std.b_cc.permute(0, 3, 1, 2) - out_hf.b_cc).detach().abs().max()) < 1e-6
    assert float((out_std.b_mm.permute(0, 3, 1, 2) - out_hf.b_mm).detach().abs().max()) < 1e-6
    assert float((out_hf.b_cc - out_hf.b_cc.transpose(-1, -2)).detach().abs().max()) < 1e-6
    assert float((out_hf.b_mm - out_hf.b_mm.transpose(-1, -2)).detach().abs().max()) < 1e-6

    # Factored MidEdgeRefiner exact parity against direct concatenated math
    mr = MidEdgeRefiner(d_ch, d_edge).to(dev)
    with torch.no_grad():
        mr.gate_proj.weight.normal_(0.0, 0.05)
        mr.gate_proj.bias.normal_(0.0, 0.05)
    hc = torch.randn(N_bt, C, d_ch, device=dev)
    hm = torch.randn(N_bt, M, d_ch, device=dev)
    out_fact = mr(hc, hm, e, cm, mm)

    # Reference unfactored calculation
    pm = (cm[:, :, None] * mm[:, None, :])[..., None]
    qe = mr.qc(mr.nc(hc)) * cm[..., None]
    ke = mr.km(mr.nm(hm)) * mm[..., None]
    en_m = mr.ne(e) * pm
    qe_e = qe.unsqueeze(-2).expand(N_bt, C, M, d_edge)
    ke_e = ke.unsqueeze(-3).expand(N_bt, C, M, d_edge)
    delta_ref = mr.delta_out(torch.tanh(mr.delta_norm(mr.delta_in(torch.cat((ke_e, qe_e * ke_e, en_m), dim=-1)))))
    from aio.dense_apc import symlog

    gate_ref = torch.tanh(
        mr.gate_proj(torch.cat((qe_e, symlog(ke_e.float().square()), symlog(en_m.float().square())), dim=-1))
    )
    out_ref = e + (gate_ref * delta_ref) * pm
    assert float((out_fact - out_ref).detach().abs().max()) < 1e-5


def test_edge_pipe_chunk_size_invariance_and_deepcopy() -> None:
    dev = _device()
    torch.manual_seed(2704)
    ep = BiCausalNormEdgePipe(
        d_ch=64, d_edge=32, mf_dim=18, k_per_bin=2, k_rev=2, k_pipe=4, max_lag=16, selective_graph=True
    ).to(dev)
    B, T, C, Ms = 2, 40, 4, 5
    hc = torch.randn(B, T, C, 64, device=dev)
    dhc = torch.randn_like(hc)
    hm = torch.randn(B, T, Ms, 64, device=dev)
    dhm = torch.randn_like(hm)
    mv_sl = torch.randn(B, T, Ms, 18, device=dev)
    pr_sl = torch.zeros(B, T, C, Ms, 3, device=dev)
    cm = torch.ones(B, T, C, device=dev)
    mm = torch.ones(B, T, Ms, device=dev)
    ws = torch.ones(B, T, Ms, device=dev)

    e64, d64, _, z64 = ep.forward_seq(
        hc, dhc, hm, dhm, mv_sl, pr_sl, cm, mm, ws, None, return_sel_logits=True, grad_ckpt=True, ckpt_time_chunk=64
    )
    e16, d16, _, z16 = ep.forward_seq(
        hc, dhc, hm, dhm, mv_sl, pr_sl, cm, mm, ws, None, return_sel_logits=True, grad_ckpt=True, ckpt_time_chunk=16
    )
    assert float((e64 - e16).detach().abs().max()) < 1e-5
    assert float((d64 - d16).detach().abs().max()) < 1e-5
    assert float((z64 - z16).detach().abs().max()) < 1e-5

    # Deepcopy strips compiled hooks cleanly without altering state_dict keys
    keys_before = list(ep.state_dict().keys())
    ep.set_compile_hooks(seq=True, backend="aot_eager", dynamic=True)
    ep_copy = copy.deepcopy(ep)
    assert ep_copy._compiled_fns == {}
    assert list(ep.state_dict().keys()) == keys_before
    ep.set_compile_hooks(seq=False)


def test_m7_deep_compile_uncompile_and_aux_flattened_parity() -> None:
    dev = _device()
    torch.manual_seed(2705)
    cfg = M7DeepConfig(
        size="small", d_ch=128, d_edge=48, n_layers=4, n_heads=4, d_ff=256,
        max_lag=16, temp_window=16, obs_version="clean_v3", selective_graph=True,
    )
    pol = M7DeepPolicy(cfg).to(dev)
    aux = M6AuxPhysicsHeads(cfg.d_ch, cfg.d_edge).to(dev)
    keys_orig = list(pol.state_dict().keys())

    B, T, C, M = 1, 10, 4, 3
    inp = (
        torch.randn(B, T, C, cfg.cf_dim, device=dev),
        torch.randn(B, T, M, cfg.mf_dim, device=dev),
        torch.zeros(B, T, C, M, 3, device=dev),
        torch.ones(B, T, C, device=dev),
        torch.ones(B, T, M, device=dev),
        torch.ones(B, T, M, device=dev),
        torch.ones(B, T, M, device=dev, dtype=torch.bool),
    )
    with torch.no_grad():
        o_eager = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
        a_eager = aux(o_eager["h_cv"], o_eager["h_mv_phys"], o_eager["e_cm_phys"])

    pol.compile_modules(seq=True, step=False, backend="aot_eager", dynamic=True, allow_b1=True)
    aux.compile_modules(backend="aot_eager", dynamic=True, allow_b1=True)
    assert "seq_chunk_sel" in pol.edge_pipe._compiled_fns
    assert list(pol.state_dict().keys()) == keys_orig

    with torch.no_grad():
        o_comp = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
        a_comp = aux(o_comp["h_cv"], o_comp["h_mv_phys"], o_comp["e_cm_phys"])

    assert float((o_eager["a_can"] - o_comp["a_can"]).abs().max()) < 1e-5
    assert float((a_eager["pair_pred"] - a_comp["pair_pred"]).abs().max()) < 1e-5

    pol.uncompile_modules()
    aux.uncompile_modules()
    assert pol.edge_pipe._compiled_fns == {}
