"""Comprehensive verification suite for M.6.4 zero-init warm-startable `latent_coord_v2` wiring in `M6Policy`.

Verifies:
  1. Zero regression when `use_latent_coord_v2=False` (default): 0 changed `state_dict` keys,
     `ms_cv_state is None` / `ms_mv_state is None`, backwards-compatible `M6Config.from_dict`,
     exact flagship `+5.67M / +2.27%` parameter budget, and deploy checkpoint round-trip hygiene.
  2. Exact Step-0 warm-start equivalence (`max_diff == 0.0` FP32) when loading any standard
     `use_latent_coord_v2=False` `state_dict` into a `use_latent_coord_v2=True` `M6Policy`
     (`strict=False`) across `forward_seq` (with and without features/aux) and multi-tick `step`,
     for both `compact_ms=False` and `compact_ms=True`.
  3. Exact `forward_seq == step` parity (`< 1e-5` FP32) AFTER perturbing all zero-init gates across
     padded masks, `reset_state_rows`, `_cat_m6_states` / `M6Policy.cat_states`, `clone_expand_state`,
     `select_state`, `clear_short_term_context`, `compact_ms=True/False`, and `_expand_compact_state_to_dual`.
  4. Seamless `compact_ms=True` and `skip_cv_tail=True` parity (`0.000e+00` skip parity, spy-verified
     dead `m2c` skip on `blocks[L-1]`, spy-verified single `MidEdgeRefiner` call at `n_layers // 2`,
     plus gradient parity with `grad_ckpt=True/False`).
  5. Exact dual-slot mirror equivariance (mixed blind + known-sign), blind zero-error neutrality,
     and `S_C x S_M` CV/MV permutation equivariance with active non-zero `latent_coord_v2` gates.
  6. Non-zero finite Step-1 gradients flowing into EVERY `latent_coord_v2` parameter under both
     FP32 and BF16 (even under pure policy loss with `skip_cv_tail=True`).
  7. Zero `.item()` host-device syncs (`aten._local_scalar_dense == 0`) in `forward_seq` and `step`,
     plus `compile_modules(seq=True, step=True, backend="aot_eager")` parity, 0 graph breaks,
     and 0 repeat recompiles (`step_fused=True/False`, `use_temporal=True/False`, `compact_ms=True/False`).
"""
from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

import pytest
import torch
from torch._dynamo.utils import counters
from torch.utils._python_dispatch import TorchDispatchMode

from aio.m6.controller import AIOM6PublicController
from aio.m6.latent_coord_v2 import CascadedMSState
from aio.m6.model import (
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    M6Config,
    M6Policy,
    _cat_m6_states,
    export_deploy_state_dict,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)
from hflash.bench.audit import _contains_forbidden_ref


COORD_V2_KEY_PREFIXES: tuple[str, ...] = (
    "ms_ema.",
    "mid_edge_refiner.",
    "latent_readout.",
)


class _ScalarReadCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.counts["scalar_read"] += 1
        return func(*args, **(kwargs or {}))


def _is_coord_v2_key(key: str) -> bool:
    return key.startswith(COORD_V2_KEY_PREFIXES) or ".two_hop_bias." in key


def _make_cfg(
    *,
    use_latent_coord_v2: bool = False,
    d_ch: int = 64,
    d_edge: int = 32,
    n_layers: int = 4,
    n_heads: int = 2,
    d_ff: int = 128,
    max_lag: int = 16,
    temp_window: int = 10,
    use_temporal: bool = True,
    selective_graph: bool = True,
    edge_gate_mode: str = "softmax_sink",
    obs_version: str = "clean_v2",
    action_space: str = "box_v2",
    phys_log_n: bool = True,
) -> M6Config:
    return M6Config(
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
        use_latent_coord_v2=use_latent_coord_v2,
    )


def _activate_base_zero_inits(pol: M6Policy, seed: int = 7501) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05, generator=g)
        pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05, generator=g)
        pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02, generator=g)
        if pol.cfg.selective_graph:
            assert pol.edge_pipe.pipe_sel is not None
            pol.edge_pipe.pipe_sel.weight.normal_(0.0, 0.2, generator=g)
        for blk in pol.blocks:
            blk.edge_to_bias_c2m.weight.normal_(0.0, 0.05, generator=g)
            blk.edge_to_bias_m2c.weight.normal_(0.0, 0.05, generator=g)
            if pol.cfg.selective_graph:
                assert blk.sel_c2m is not None and blk.sel_m2c is not None
                assert blk.attn_sink_k is not None and blk.attn_sink_bias is not None
                blk.sel_c2m.weight.normal_(0.0, 0.2, generator=g)
                blk.sel_m2c.weight.normal_(0.0, 0.2, generator=g)
                blk.attn_sink_k.normal_(0.0, 0.2, generator=g)
                blk.attn_sink_bias.normal_(0.0, 0.3, generator=g)


def _activate_coord_v2_gates(pol: M6Policy, seed: int = 7502) -> None:
    """Perturb all zero-init `latent_coord_v2` output gates so every module contributes non-trivially."""
    assert pol.ms_ema is not None
    assert pol.mid_edge_refiner is not None
    assert pol.latent_readout is not None
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)
        assert pol.ms_ema.out_proj.bias is not None
        pol.ms_ema.out_proj.bias.normal_(0.0, 0.02, generator=g)
        for blk in pol.blocks:
            assert blk.two_hop_bias is not None
            blk.two_hop_bias.head_mm.weight.normal_(0.0, 0.12, generator=g)
            blk.two_hop_bias.head_cc.weight.normal_(0.0, 0.12, generator=g)
        pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.12, generator=g)
        pol.mid_edge_refiner.gate_proj.bias.normal_(0.0, 0.05, generator=g)
        pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.15, generator=g)


def _make_seq_inputs(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    mf_dim: int,
    seed: int = 7510,
    known_only: bool = False,
    mask_last: bool = False,
) -> tuple[torch.Tensor, ...]:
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
    sign_base = torch.where((torch.arange(M) + torch.arange(B)[:, None]) % 2 == 0, 1.0, -1.0)
    if known_only:
        s_sign = sign_base[:, None, :].expand(B, T, M).contiguous()
        dual_mv = torch.zeros(B, T, M, dtype=torch.bool)
    else:
        dual_base = torch.zeros(B, M, dtype=torch.bool)
        if M >= 2:
            dual_base[:, 0] = True
            dual_base[:, -1] = True
        s_sign = torch.where(dual_base, torch.ones_like(sign_base), sign_base)[:, None, :].expand(B, T, M).contiguous()
        dual_mv = dual_base[:, None, :].expand(B, T, M).contiguous()
    pair_clean = torch.randint(-1, 2, (B, T, C, M), generator=g).float() * cm[..., :, None] * mm[..., None, :]
    pair_known = (pair_clean.abs() > 0.5).float()
    pair_prior = torch.stack((pair_clean, pair_known, pair_known), dim=-1)
    return cv_f, mv_f, pair_prior, cm, mm, s_sign, dual_mv


# ==============================================================================
# 1. Config Backwards Compatibility, Flagship Param Budget & Deploy Hygiene
# ==============================================================================
def test_config_compat_flagship_param_budget_and_deploy_checkpoint(tmp_path: Path) -> None:
    # Absent `use_latent_coord_v2` defaults to False for full backwards compatibility
    legacy_dict = {k: v for k, v in M6Config(size="small").to_dict().items() if k != "use_latent_coord_v2"}
    cfg_restored = M6Config.from_dict(legacy_dict)
    assert cfg_restored.use_latent_coord_v2 is False

    # Flagship parameter delta matches +5.67M / +2.27% budget
    cfg_base = M6Config(
        size="flagship", obs_version="clean_v2", action_space="box_v2",
        selective_graph=True, edge_gate_mode="softmax_sink", use_latent_coord_v2=False,
    )
    cfg_v2 = M6Config(
        size="flagship", obs_version="clean_v2", action_space="box_v2",
        selective_graph=True, edge_gate_mode="softmax_sink", use_latent_coord_v2=True,
    )
    n_base = m6_param_count(cfg_base)
    n_v2 = m6_param_count(cfg_v2)
    delta_p = n_v2 - n_base
    pct = 100.0 * delta_p / n_base
    assert delta_p == 5_668_232, f"Unexpected flagship coord_v2 param delta: {delta_p:,}"
    assert 2.20 < pct < 2.35, f"Unexpected flagship param overhead %: {pct:.3f}%"

    # Default `use_latent_coord_v2=False` has ZERO coord_v2 keys and None MS states
    pol_off = M6Policy(_make_cfg(use_latent_coord_v2=False)).eval()
    assert not any(_is_coord_v2_key(k) for k in pol_off.state_dict())
    st_off = pol_off.init_state(2, 6, 4, "cpu")
    assert st_off.ms_cv_state is None and st_off.ms_mv_state is None

    # Deploy checkpoint round-trip & zero forbidden refs for `use_latent_coord_v2=True`
    pol_v2 = M6Policy(_make_cfg(use_latent_coord_v2=True)).eval()
    _activate_coord_v2_gates(pol_v2, seed=7505)
    sd = export_deploy_state_dict(pol_v2)
    assert any(_is_coord_v2_key(k) for k in sd)
    for k in sd:
        for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
            assert frag not in k.lower(), f"Forbidden deploy fragment {frag!r} in {k!r}"

    ckpt = tmp_path / "m64_coord_v2_deploy.pt"
    save_deploy_checkpoint(pol_v2, ckpt, checkpoint_step=42)
    loaded, meta = load_deploy_checkpoint(ckpt, device="cpu")
    assert meta["config"]["use_latent_coord_v2"] is True
    assert loaded.cfg.use_latent_coord_v2 is True
    assert meta["params"] == m6_param_count(pol_v2)
    assert list(loaded.state_dict().keys()) == list(pol_v2.state_dict().keys())
    for k, v in pol_v2.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])

    ctl = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="physical")
    assert ctl.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl) is None


# ==============================================================================
# 2. Exact Step-0 Warm-Start Equivalence (`max_diff == 0.0` FP32)
# ==============================================================================
@pytest.mark.parametrize(
    "cfg_kw",
    [
        dict(selective_graph=True, edge_gate_mode="softmax_sink", obs_version="clean_v2", action_space="box_v2", phys_log_n=True, use_temporal=True),
        dict(selective_graph=False, edge_gate_mode="sigmoid_sq", obs_version="m2_legacy", action_space="slew_v1", phys_log_n=False, use_temporal=True),
        dict(selective_graph=True, edge_gate_mode="sigmoid_sq", obs_version="clean_v2", action_space="box_v2", phys_log_n=False, use_temporal=False),
    ],
)
@pytest.mark.parametrize("compact_ms", [False, True])
def test_step0_exact_warmstart_equivalence_strict_false(cfg_kw: dict[str, Any], compact_ms: bool) -> None:
    """Loading a standard `use_latent_coord_v2=False` state_dict into `use_latent_coord_v2=True` (`strict=False`)
    MUST produce bit-exact `max_diff == 0.0` FP32 across `forward_seq` and `step` for both `compact_ms=False/True`.
    """
    torch.manual_seed(7520 + int(compact_ms))
    pol_base = M6Policy(_make_cfg(use_latent_coord_v2=False, **cfg_kw)).eval()
    _activate_base_zero_inits(pol_base, seed=7521)

    pol_v2 = M6Policy(_make_cfg(use_latent_coord_v2=True, **cfg_kw)).eval()
    missing, unexpected = pol_v2.load_state_dict(pol_base.state_dict(), strict=False)
    assert unexpected == [], f"Unexpected keys during warm-start load: {unexpected}"
    assert len(missing) > 0 and all(_is_coord_v2_key(k) for k in missing), (
        f"Non-coord_v2 missing keys during warm-start: {[k for k in missing if not _is_coord_v2_key(k)]}"
    )

    B, T, C, M = 2, 12, 8, 4
    inp = _make_seq_inputs(
        B, T, C, M, mf_dim=pol_base.cfg.mf_dim, seed=7522, known_only=compact_ms, mask_last=True
    )

    with torch.no_grad():
        # A. forward_seq with skip_cv_tail=True (`return_features=False, return_aux=False`)
        ob_skip = pol_base.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        ov_skip = pol_v2.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub"):
            diff = float((ob_skip[k] - ov_skip[k]).abs().max().item())
            assert diff == 0.0, f"Step-0 warm-start forward_seq(skip) {k} diff={diff:.3e}"
        if pol_base.cfg.action_space == "box_v2":
            assert float((ob_skip["delta_box_pub"] - ov_skip["delta_box_pub"]).abs().max().item()) == 0.0

        # B. forward_seq with return_features=True, return_aux=selective_graph
        use_sel = bool(pol_base.cfg.selective_graph)
        ob_full = pol_base.forward_seq(*inp, return_features=True, return_aux=use_sel, compact_ms=compact_ms)
        ov_full = pol_v2.forward_seq(*inp, return_features=True, return_aux=use_sel, compact_ms=compact_ms)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
            diff = float((ob_full[k] - ov_full[k]).abs().max().item())
            assert diff == 0.0, f"Step-0 warm-start forward_seq(full) {k} diff={diff:.3e}"
        if use_sel:
            for ak in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
                assert float((ob_full["aux"][ak] - ov_full["aux"][ak]).abs().max().item()) == 0.0

        # C. Multi-tick step() (both inplace_state=False and inplace_state=True)
        for inplace in (False, True):
            st_b = st_v = None
            for t in range(T):
                step_in = tuple(x[:, t] for x in inp)
                rb = pol_base.step(*step_in, st_b, inplace_state=inplace, compact_ms=compact_ms)
                rv = pol_v2.step(*step_in, st_v, inplace_state=inplace, compact_ms=compact_ms)
                st_b, st_v = rb["state"], rv["state"]
                for k in ("mu_phys", "log_std_phys", "a_can", "a_pub"):
                    diff = float((rb[k] - rv[k]).abs().max().item())
                    assert diff == 0.0, f"Step-0 warm-start step(t={t}, ip={inplace}) {k} diff={diff:.3e}"
                if pol_base.cfg.action_space == "box_v2":
                    assert float((rb["delta_box_pub"] - rv["delta_box_pub"]).abs().max().item()) == 0.0
            assert st_v is not None and st_v.ms_cv_state is not None and st_v.ms_mv_state is not None


# ==============================================================================
# 3. Active `coord_v2`: `forward_seq == step` Parity (< 1e-5) Across Masks & Resets
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [False, True])
@pytest.mark.parametrize("use_temporal", [True, False])
def test_active_coord_v2_seq_step_parity_resets_masks_and_state_ops(
    compact_ms: bool, use_temporal: bool
) -> None:
    """With perturbed non-zero gates, `forward_seq == step` (< 1e-5 FP32) holds across masks, resets, and state ops."""
    torch.manual_seed(7530 + int(compact_ms) * 10 + int(use_temporal))
    pol_base = M6Policy(_make_cfg(use_latent_coord_v2=False, use_temporal=use_temporal)).eval()
    _activate_base_zero_inits(pol_base, seed=7531)

    pol = M6Policy(_make_cfg(use_latent_coord_v2=True, use_temporal=use_temporal)).eval()
    pol.load_state_dict(pol_base.state_dict(), strict=False)
    _activate_coord_v2_gates(pol, seed=7532)

    B, T, C, M = 3, 20, 10, 5
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7533, known_only=compact_ms, mask_last=True)

    with torch.no_grad():
        # Confirm active gates truly change policy outputs vs base policy (non-trivial!)
        o_base = pol_base.forward_seq(*inp, compact_ms=compact_ms)
        o_seq = pol.forward_seq(*inp, compact_ms=compact_ms)
        assert float((o_seq["mu_phys"] - o_base["mu_phys"]).abs().max().item()) > 1e-3

        # A. Full T=20 unrolled step() (inplace_state=False & True) vs forward_seq()
        st_fn = st_ip = None
        mu_fn, mu_ip = [], []
        for t in range(T):
            step_in = tuple(x[:, t] for x in inp)
            r_fn = pol.step(*step_in, st_fn, inplace_state=False, compact_ms=compact_ms)
            r_ip = pol.step(*step_in, st_ip, inplace_state=True, compact_ms=compact_ms)
            st_fn, st_ip = r_fn["state"], r_ip["state"]
            mu_fn.append(r_fn["mu_phys"])
            mu_ip.append(r_ip["mu_phys"])
        mu_fn_t = torch.stack(mu_fn, dim=1)
        mu_ip_t = torch.stack(mu_ip, dim=1)

        assert float((mu_fn_t - mu_ip_t).abs().max().item()) == 0.0
        seq_step_diff = float((o_seq["mu_phys"] - mu_fn_t).abs().max().item())
        assert seq_step_diff < 1e-5, f"Active coord_v2 seq vs step diff={seq_step_diff:.3e}"
        assert st_fn is not None and o_seq["state"].ms_cv_state is not None and st_fn.ms_cv_state is not None
        assert o_seq["state"].ms_mv_state is not None and st_fn.ms_mv_state is not None
        assert float((o_seq["state"].ms_cv_state.e1 - st_fn.ms_cv_state.e1).abs().max().item()) < 1e-5
        assert float((o_seq["state"].ms_cv_state.e2 - st_fn.ms_cv_state.e2).abs().max().item()) < 1e-5
        assert float((o_seq["state"].ms_mv_state.e1 - st_fn.ms_mv_state.e1).abs().max().item()) < 1e-5
        assert float((o_seq["state"].ms_mv_state.e2 - st_fn.ms_mv_state.e2).abs().max().item()) < 1e-5

        # B. Chunked forward_seq + per-row `reset_state_rows` vs unrolled `step()` across the exact same reset!
        t_split = 9
        o_p1 = pol.forward_seq(*(x[:, :t_split] for x in inp), compact_ms=compact_ms)
        rst_mask = torch.tensor([True, False, True])
        st_rst = M6Policy.reset_state_rows(o_p1["state"], rst_mask)
        assert st_rst.ms_cv_state is not None and st_rst.ms_mv_state is not None
        assert float(st_rst.ms_cv_state.e1[rst_mask].abs().max().item()) == 0.0
        assert float(st_rst.ms_cv_state.e2[rst_mask].abs().max().item()) == 0.0
        assert float(st_rst.ms_mv_state.e1[rst_mask].abs().max().item()) == 0.0
        assert float(st_rst.ms_mv_state.e2[rst_mask].abs().max().item()) == 0.0
        assert torch.equal(st_rst.ms_cv_state.e1[~rst_mask], o_p1["state"].ms_cv_state.e1[~rst_mask])  # type: ignore[union-attr]
        assert torch.equal(st_rst.ms_mv_state.e1[~rst_mask], o_p1["state"].ms_mv_state.e1[~rst_mask])  # type: ignore[union-attr]

        o_p2_seq = pol.forward_seq(*(x[:, t_split:] for x in inp), state=st_rst, compact_ms=compact_ms)
        st_cur = copy.deepcopy(st_rst)
        p2_step = []
        for t in range(t_split, T):
            rs = pol.step(*(x[:, t] for x in inp), st_cur, inplace_state=False, compact_ms=compact_ms)
            st_cur = rs["state"]
            p2_step.append(rs["mu_phys"])
        p2_step_t = torch.stack(p2_step, dim=1)
        rst_diff = float((o_p2_seq["mu_phys"] - p2_step_t).abs().max().item())
        assert rst_diff < 1e-5, f"Post-reset chunked seq vs step diff={rst_diff:.3e}"

        # C. `_cat_m6_states` / `M6Policy.cat_states`, `select_state`, `clone_expand_state`, `detach`, `clear_short_term_context`
        st_d = o_p1["state"].detach()
        assert st_d.ms_cv_state is not None and not st_d.ms_cv_state.e1.requires_grad
        st_exp = M6Policy.clone_expand_state(o_p1["state"], K=2)
        assert st_exp.ms_cv_state is not None and st_exp.ms_cv_state.e1.shape[0] == 2 * B
        st_parts = [M6Policy.select_state(o_p1["state"], torch.tensor([i])) for i in range(B)]
        st_cat = _cat_m6_states(st_parts)
        st_cat_m = M6Policy.cat_states(st_parts)
        assert st_cat.ms_cv_state is not None and st_cat_m.ms_cv_state is not None
        assert st_cat.ms_mv_state is not None and st_cat_m.ms_mv_state is not None
        assert torch.equal(st_cat.ms_cv_state.e1, o_p1["state"].ms_cv_state.e1)  # type: ignore[union-attr]
        assert torch.equal(st_cat.ms_mv_state.e2, o_p1["state"].ms_mv_state.e2)  # type: ignore[union-attr]
        assert torch.equal(st_cat_m.ms_cv_state.e2, st_cat.ms_cv_state.e2)

        o_p2_cat = pol.forward_seq(*(x[:, t_split:] for x in inp), state=st_cat, compact_ms=compact_ms)
        assert float((o_p2_cat["mu_phys"] - o_seq["mu_phys"][:, t_split:]).abs().max().item()) < 1e-5

        st_clr = o_p1["state"].clear_short_term_context(keep_plant_memory=True)
        assert st_clr.ms_cv_state is not None and st_clr.ms_mv_state is not None
        assert float(st_clr.ms_cv_state.e1.abs().max().item()) == 0.0
        assert float(st_clr.ms_mv_state.e2.abs().max().item()) == 0.0
        assert torch.equal(st_clr.edge_ema, o_p1["state"].edge_ema)


def test_active_coord_v2_compact_ms_parity_promotion_and_skip_cv_tail_spy() -> None:
    """Verify `compact_ms=True` == `compact_ms=False` (outputs, grads, `M -> 2M` promotion) and `skip_cv_tail=True`."""
    torch.manual_seed(7540)
    pol_d = M6Policy(_make_cfg(use_latent_coord_v2=True, n_layers=4)).train()
    _activate_base_zero_inits(pol_d, seed=7541)
    _activate_coord_v2_gates(pol_d, seed=7542)
    pol_c = copy.deepcopy(pol_d).train()

    B, T, C, M = 2, 14, 12, 5
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol_d.cfg.mf_dim, seed=7543, known_only=True, mask_last=True)

    # 1. Exact `skip_cv_tail=True` (`return_features=False, return_aux=False`) vs full (`return_features=True, return_aux=True`)
    #    + spy confirming `blocks[L-1]` m2c is skipped & `mid_edge_refiner` runs once at `n_layers // 2`!
    m2c_calls = {"count": 0}
    mid_calls = {"count": 0}
    twohop_calls = {"count": 0}

    h_m2c_1 = pol_c.blocks[-1].msg_m2c_out.register_forward_hook(lambda *_: m2c_calls.__setitem__("count", m2c_calls["count"] + 1))
    h_m2c_2 = pol_c.blocks[-1].v_mv_proj.register_forward_hook(lambda *_: m2c_calls.__setitem__("count", m2c_calls["count"] + 1))
    assert pol_c.mid_edge_refiner is not None
    h_mid = pol_c.mid_edge_refiner.register_forward_hook(lambda *_: mid_calls.__setitem__("count", mid_calls["count"] + 1))
    h_th = [
        blk.two_hop_bias.register_forward_hook(lambda *_: twohop_calls.__setitem__("count", twohop_calls["count"] + 1))  # type: ignore[union-attr]
        for blk in pol_c.blocks
    ]
    try:
        pol_c.eval()
        pol_d.eval()
        with torch.no_grad():
            o_skip = pol_c.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=True)
            assert m2c_calls["count"] == 0, f"blocks[L-1] m2c ran in skip_cv_tail forward_seq: {m2c_calls['count']}"
            assert mid_calls["count"] == 1, f"MidEdgeRefiner must run once, ran {mid_calls['count']}"
            assert twohop_calls["count"] == pol_c.cfg.n_layers

            o_full = pol_c.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=True)
            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub"):
                assert torch.equal(o_skip[k], o_full[k]), (
                    f"skip_cv_tail mismatch on {k}: {float((o_skip[k] - o_full[k]).abs().max().item()):.3e}"
                )

            # Deploy step() also skips blocks[L-1] m2c!
            m2c_calls["count"] = 0
            mid_calls["count"] = 0
            pol_c.step(*(x[:, 0] for x in inp), compact_ms=True)
            assert m2c_calls["count"] == 0, f"blocks[L-1] m2c ran in step(): {m2c_calls['count']}"
            assert mid_calls["count"] == 1

            # Compact `Ms = M` vs Dual `Ms = 2*M` output parity
            o_dual = pol_d.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
                diff = float((o_dual[k] - o_full[k]).abs().max().item())
                assert diff < 1e-5, f"compact vs dual {k} diff={diff:.3e}"

            # Direct CoupledGraphBlock explicit `cv_bias`/`mv_bias` injection matches internal `two_hop_bias` bit-exact!
            blk0 = pol_c.blocks[0]
            assert blk0.two_hop_bias is not None
            g_b = torch.Generator().manual_seed(7549)
            x_b = torch.randn(B, C + M, pol_c.cfg.d_ch, generator=g_b)
            e_b = torch.randn(B, C, M, pol_c.cfg.d_edge, generator=g_b)
            hp_b = (torch.rand(B, C, M, generator=g_b) > 0.5).float()
            cm_b, mm_b = torch.ones(B, C), torch.ones(B, M)
            on_b, klm_b, ic_b, im_b, ln_b = M6Policy._graph_aux_inputs(cm_b, mm_b, mm_b, torch.float32, phys_log_n=True)
            th_b = blk0.two_hop_bias(e_b, cm_b, mm_b, mv_weight=mm_b)
            y_auto = blk0._spatial_and_ffn(x_b, e_b, hp_b, cm_b, mm_b, mm_b, on_b, klm_b, ic_b, im_b, ln_b)
            y_expl = blk0._spatial_and_ffn(
                x_b, e_b, hp_b, cm_b, mm_b, mm_b, on_b, klm_b, ic_b, im_b, ln_b,
                cv_bias=th_b.b_cc.permute(0, 3, 1, 2), mv_bias=th_b.b_mm.permute(0, 3, 1, 2),
            )
            assert isinstance(y_auto, torch.Tensor) and isinstance(y_expl, torch.Tensor)
            assert torch.equal(y_auto, y_expl)

            # Compact `M -> 2*M` mid-episode state promotion (`_expand_compact_state_to_dual`)
            cv_f, mv_f, prior, cm, mm, ss, dual = inp
            dual_blind_suffix = dual.clone()
            dual_blind_suffix[:, 6:, :] = True
            inp_mix = (cv_f, mv_f, prior, cm, mm, ss, dual_blind_suffix)
            o_full_2m = pol_d.forward_seq(*inp_mix, compact_ms=False)
            st_comp_pref = pol_d.forward_seq(*(x[:, :6] for x in inp_mix), compact_ms=True)["state"]
            assert st_comp_pref.ms_mv_state is not None and st_comp_pref.ms_mv_state.e1.shape[1] == M
            o_prom = pol_d.forward_seq(*(x[:, 6:] for x in inp_mix), state=st_comp_pref, compact_ms=False)
            assert o_prom["state"].ms_mv_state is not None and o_prom["state"].ms_mv_state.e1.shape[1] == 2 * M
            prom_diff = float((o_prom["mu_phys"] - o_full_2m["mu_phys"][:, 6:]).abs().max().item())
            assert prom_diff < 1e-5, f"Compact->Dual promotion diff={prom_diff:.3e}"
    finally:
        h_m2c_1.remove()
        h_m2c_2.remove()
        h_mid.remove()
        for h in h_th:
            h.remove()

    # 2. Compact vs Dual gradient parity across ALL params (including all coord_v2 params) with grad_ckpt=True!
    for grad_ckpt in (False, True):
        pol_d.train(); pol_c.train()
        pol_d.zero_grad(set_to_none=True); pol_c.zero_grad(set_to_none=True)
        od = pol_d.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=grad_ckpt, compact_ms=False)
        oc = pol_c.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=grad_ckpt, compact_ms=True)
        (od["a_pub"].square().mean() + 0.1 * od["log_std_phys"].square().mean()).backward()
        (oc["a_pub"].square().mean() + 0.1 * oc["log_std_phys"].square().mean()).backward()
        for (nd, pd), (nc, pc) in zip(pol_d.named_parameters(), pol_c.named_parameters()):
            assert nd == nc and pd.grad is not None and pc.grad is not None
            g_diff = float((pd.grad - pc.grad).abs().max().item())
            assert g_diff < 1e-4, f"Compact vs dual grad mismatch on {nd} (gc={grad_ckpt}): {g_diff:.3e}"


# ==============================================================================
# 4. Dual-Slot Mirror Equivariance & CV/MV Permutation Equivariance (Active Gates)
# ==============================================================================
def test_active_coord_v2_dual_slot_mirror_and_permutation_equivariance() -> None:
    torch.manual_seed(7550)
    pol = M6Policy(_make_cfg(use_latent_coord_v2=True, n_layers=4)).eval()
    _activate_base_zero_inits(pol, seed=7551)
    _activate_coord_v2_gates(pol, seed=7552)

    B, C, M = 2, 12, 5

    def _synth_obs(step_i: int, *, blind: bool, zero_err: bool = False) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        g = torch.Generator().manual_seed(7553 + step_i)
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
            gs[:, -1] = 0.0  # mixed known (+1 / -1) + blind MV in same plant!
            obs["gain_sign"] = gs
            for j in range(M - 1):
                obs["pairing"][:, j, j] = 1.0
                obs["pair_sign"][:, j, j] = gs[:, j]
        return obs, pa

    def _flip_obs(obs: dict[str, torch.Tensor], pa: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        out = {k: v.clone() for k, v in obs.items()}
        out["mv_pos"] = (out["mv_lo"] + out["mv_hi"]) - out["mv_pos"]
        out["mv_prev_pos"] = (out["mv_lo"] + out["mv_hi"]) - out["mv_prev_pos"]
        out["gain_sign"] = -out["gain_sign"]
        out["pair_sign"] = -out["pair_sign"]
        return out, -pa

    with torch.no_grad():
        # A. Multi-step dual-slot mirror equivariance across blind & mixed known/blind plants
        st_a = st_b = None
        tr_a = tr_b = None
        for k in range(6):
            oa_obs, pa_a = _synth_obs(k, blind=(k % 2 == 0))
            ob_obs, pa_b = _flip_obs(oa_obs, pa_a)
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

        # B. Blind zero-error neutrality (symmetric u=0 blind plant -> exact 0.0 action)
        obs_z, _ = _synth_obs(99, blind=True, zero_err=True)
        obs_z["cv_value"] = torch.full((B, C), 2.0)
        fz = extract_m6_step_features(obs_z, None, obs_version="clean_v2", action_space="box_v2")
        oz = pol.step(*fz[:7], compact_ms=False)
        assert float(oz["mu_phys"].abs().max().item()) < 1e-6
        assert float(oz["a_pub"].abs().max().item()) < 1e-6

        # C. Exact CV & MV permutation equivariance for BOTH `compact_ms=False` and `compact_ms=True`
        for compact_ms in (False, True):
            T_p = 8
            inp = _make_seq_inputs(B, T_p, C, M, mf_dim=pol.cfg.mf_dim, seed=7555 + int(compact_ms), known_only=compact_ms, mask_last=True)
            cv_f, mv_f, prior, cm, mm, ss, dual = inp
            perm_c = torch.randperm(C)
            perm_m = torch.randperm(M)
            inp_p = (
                cv_f[:, :, perm_c],
                mv_f[:, :, perm_m],
                prior[:, :, perm_c][:, :, :, perm_m],
                cm[:, :, perm_c],
                mm[:, :, perm_m],
                ss[:, :, perm_m],
                dual[:, :, perm_m],
            )
            o_orig = pol.forward_seq(*inp, compact_ms=compact_ms)
            o_perm = pol.forward_seq(*inp_p, compact_ms=compact_ms)
            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub"):
                diff = float((o_perm[k] - o_orig[k][:, :, perm_m]).abs().max().item())
                assert diff < 1e-5, f"Permutation equivariance mismatch ({k}, compact={compact_ms}): {diff:.3e}"


# ==============================================================================
# 5. Non-Zero Finite Step-1 Gradients Into ALL `latent_coord_v2` Params (FP32 & BF16)
# ==============================================================================
@pytest.mark.parametrize("use_bf16", [False, True])
@pytest.mark.parametrize("compact_ms", [False, True])
def test_step1_nonzero_finite_gradients_all_coord_v2_params_fp32_and_bf16(
    use_bf16: bool, compact_ms: bool
) -> None:
    """Starting from exact zero-init warm-start, verify Step-0 zero-init grads AND Step-1 non-zero finite
    gradients into EVERY `latent_coord_v2` parameter under FP32 & BF16 (with pure policy loss + `skip_cv_tail=True`).
    """
    torch.manual_seed(7560 + int(use_bf16) * 10 + int(compact_ms))
    pol = M6Policy(_make_cfg(use_latent_coord_v2=True, n_layers=4)).train()
    _activate_base_zero_inits(pol, seed=7561)

    B, T, C, M = 2, 10, 6, 4
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7562, known_only=compact_ms)
    target = torch.randn(B, T, M) * 0.5
    opt = torch.optim.SGD(pol.parameters(), lr=0.2)

    zero_init_names = {
        "ms_ema.out_proj.weight",
        "ms_ema.out_proj.bias",
        "mid_edge_refiner.gate_proj.weight",
        "mid_edge_refiner.gate_proj.bias",
        "latent_readout.delta_a_head.weight",
        *(f"blocks.{i}.two_hop_bias.head_mm.weight" for i in range(pol.cfg.n_layers)),
        *(f"blocks.{i}.two_hop_bias.head_cc.weight" for i in range(pol.cfg.n_layers)),
    }

    # Step 0: every zero-init output layer MUST immediately get non-zero finite gradients
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out0 = pol.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        loss0 = (out0["mu_phys"] - target).float().square().mean()
    assert torch.isfinite(loss0)
    loss0.backward()
    named = dict(pol.named_parameters())
    for zname in sorted(zero_init_names):
        p = named[zname]
        assert p.grad is not None, f"Missing Step-0 grad on {zname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite Step-0 grad on {zname}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero Step-0 grad on {zname} (bf16={use_bf16}, compact={compact_ms})"
    opt.step()

    # Step 1: EVERY SINGLE `latent_coord_v2` parameter MUST receive non-zero finite gradients!
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        out1 = pol.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        loss1 = (out1["mu_phys"] - target).float().square().mean()
    assert torch.isfinite(loss1)
    loss1.backward()

    coord_params = [(n, p) for n, p in pol.named_parameters() if _is_coord_v2_key(n)]
    assert len(coord_params) > 30
    dead: list[str] = []
    for n, p in coord_params:
        assert p.grad is not None, f"Missing Step-1 grad on {n} (bf16={use_bf16}, compact={compact_ms})"
        assert torch.isfinite(p.grad).all(), f"Non-finite Step-1 grad on {n} (bf16={use_bf16}, compact={compact_ms})"
        if float(p.grad.abs().max().item()) == 0.0:
            dead.append(n)
    assert not dead, f"Dead zero Step-1 grads (bf16={use_bf16}, compact={compact_ms}): {dead}"


# ==============================================================================
# 6. Zero `.item()` Host-Device Syncs & `compile_modules` Compatibility
# ==============================================================================
@pytest.mark.parametrize("compact_ms", [False, True])
def test_zero_scalar_reads_in_forward_seq_and_step(compact_ms: bool) -> None:
    """Confirm `aten._local_scalar_dense == 0` in `forward_seq()` and multi-tick `step()`."""
    torch.manual_seed(7570)
    pol = M6Policy(_make_cfg(use_latent_coord_v2=True, n_layers=4)).eval()
    _activate_coord_v2_gates(pol, seed=7571)

    B, T, C, M = 2, 12, 8, 4
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=7572, known_only=compact_ms)

    with torch.no_grad():
        with _ScalarReadCounter() as ctr_seq:
            pol.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
            pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=compact_ms)
        assert ctr_seq.counts["scalar_read"] == 0, f"Scalar read in forward_seq: {ctr_seq.counts}"

        for inplace in (False, True):
            st = None
            with _ScalarReadCounter() as ctr_step:
                for t in range(T):
                    r = pol.step(*(x[:, t] for x in inp), st, inplace_state=inplace, compact_ms=compact_ms)
                    st = r["state"]
            assert ctr_step.counts["scalar_read"] == 0, f"Scalar read in step(ip={inplace}): {ctr_step.counts}"


@pytest.mark.parametrize(
    "step_fused,compact_ms,use_temporal",
    [
        (True, False, True),
        (True, True, True),
        (True, True, False),
        (False, False, True),
    ],
)
def test_coord_v2_compile_modules_parity_zero_breaks_and_zero_recompiles(
    step_fused: bool, compact_ms: bool, use_temporal: bool
) -> None:
    """Verify `compile_modules` with `use_latent_coord_v2=True` has exact parity, 0 graph breaks, 0 repeat recompiles."""
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(7580)
    pol_e = M6Policy(_make_cfg(use_latent_coord_v2=True, n_layers=2, use_temporal=use_temporal, temp_window=8)).train()
    _activate_base_zero_inits(pol_e, seed=7581)
    _activate_coord_v2_gates(pol_e, seed=7582)

    pol_c = copy.deepcopy(pol_e).compile_modules(
        seq=True, step=True, mode="default", dynamic=True, backend="aot_eager", step_fused=step_fused
    )
    assert list(pol_c.state_dict().keys()) == list(pol_e.state_dict().keys())

    shapes = [(2, 10, 5, 3), (3, 12, 6, 4)]
    frames_after_p1 = 0
    for pass_idx in range(2):
        for s_i, (B, T, C, M) in enumerate(shapes):
            inp = _make_seq_inputs(
                B, T, C, M, mf_dim=pol_e.cfg.mf_dim, seed=7583 + 10 * pass_idx + s_i, known_only=compact_ms
            )

            # A. forward_seq + grad_ckpt=True + backward
            pol_e.train(); pol_c.train()
            pol_e.zero_grad(set_to_none=True); pol_c.zero_grad(set_to_none=True)
            oe = pol_e.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=True, compact_ms=compact_ms)
            oc = pol_c.forward_seq(*inp, return_features=False, return_aux=False, grad_ckpt=True, compact_ms=compact_ms)
            assert float((oe["a_pub"] - oc["a_pub"]).abs().max().item()) < 1e-5
            (oe["a_pub"].square().mean() + oe["log_std_phys"].square().mean()).backward()
            (oc["a_pub"].square().mean() + oc["log_std_phys"].square().mean()).backward()
            for (n1, p1), (_, p2) in zip(pol_e.named_parameters(), pol_c.named_parameters()):
                assert p1.grad is not None and p2.grad is not None
                assert float((p1.grad - p2.grad).abs().max().item()) < 1e-4, f"compiled grad mismatch on {n1}"

            # B. Multi-tick compiled step (inplace_state=False & True) + buffer pointer reuse!
            pol_e.eval(); pol_c.eval()
            with torch.no_grad():
                se = sc_fn = sc_ip = None
                ip_ptrs: tuple[int, ...] = ()
                for t_i in range(5):
                    step_in = tuple(x[:, t_i] for x in inp)
                    re = pol_e.step(*step_in, se, inplace_state=False, compact_ms=compact_ms)
                    rc_fn = pol_c.step(*step_in, sc_fn, inplace_state=False, compact_ms=compact_ms)
                    rc_ip = pol_c.step(*step_in, sc_ip, inplace_state=True, compact_ms=compact_ms)
                    se, sc_fn, sc_ip = re["state"], rc_fn["state"], rc_ip["state"]
                    assert float((re["a_pub"] - rc_fn["a_pub"]).abs().max().item()) < 1e-5
                    assert float((re["a_pub"] - rc_ip["a_pub"]).abs().max().item()) < 1e-5
                    assert sc_ip.ms_cv_state is not None and sc_ip.ms_mv_state is not None
                    if use_temporal:
                        assert sc_ip.t_k_ring is not None and sc_ip.t_v_ring is not None
                        cur_ptrs = (
                            sc_ip.k_ring.data_ptr(), sc_ip.pipe_ring.data_ptr(),
                            sc_ip.t_k_ring.data_ptr(), sc_ip.t_v_ring.data_ptr(),
                        )
                    else:
                        cur_ptrs = (sc_ip.k_ring.data_ptr(), sc_ip.pipe_ring.data_ptr())
                    if t_i == 0:
                        ip_ptrs = cur_ptrs
                    else:
                        assert cur_ptrs == ip_ptrs

        if pass_idx == 0:
            frames_after_p1 = int(counters["frames"].get("total", 0))
            assert sum(counters["graph_break"].values()) == 0, f"Graph breaks: {dict(counters['graph_break'])}"
        else:
            assert int(counters["frames"].get("total", 0)) == frames_after_p1, (
                f"Repeat pass triggered recompiles: {counters['frames']['total']} vs {frames_after_p1}"
            )
            assert sum(counters["graph_break"].values()) == 0
    pol_c.uncompile_modules()
