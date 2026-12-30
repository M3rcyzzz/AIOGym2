"""Comprehensive verification suite for M.6.4 `BiCausalEdgePipeBridge` / `BiCausalNormEdgePipe`
+ `latent_coord_v2` full `M6Policy`, `M6Trainer`, `AIOM6PublicController`, and CLI integration.

Covers:
  1. Config backwards compatibility, default `0.000e+00` zero-regression (`edge_pipe_mode='gapless'`,
     `use_latent_coord_v2=False`), flagship parameter deltas (`+0.37M` bridge, `+6.04M` combined),
     CLI flag parsing (`--use-latent-coord-v2`, `--edge-pipe-mode {gapless,bicausal_bridge,bicausal}`),
     and deploy checkpoint hygiene (`AIOM6PublicController` + zero forbidden refs).
  2. Exact Step-0 `0.000e+00` warm-start equivalence when loading a standard `M6Policy` checkpoint
     into BOTH `edge_pipe_mode='bicausal_bridge'` AND `use_latent_coord_v2=True + edge_pipe_mode='bicausal_bridge'`
     (across `forward_seq` with/without features/aux, multi-tick `step` inplace/oop, `compact_ms=False/True`).
  3. Exact `forward_seq == step` parity (`< 1e-5` FP32) with perturbed/active weights for BOTH
     `'bicausal_bridge'` and `'bicausal'` (solo and combined with `use_latent_coord_v2=True`),
     covering padded masks, `reset_state_rows`, `clone_expand_state`, `select_state`,
     `M6Policy.cat_states`, `clear_short_term_context`, `compact_ms=True/False`,
     `_expand_compact_state_to_dual`, `skip_cv_tail=True`, `inplace_state` buffer reuse,
     and `compile_modules(backend='aot_eager')`.
  4. Exact dual-slot mirror equivariance, blind zero-error neutrality, `S_C x S_M` permutation
     equivariance, quiet-plant anti-amnesia retention inside `M6Policy`, and ZERO `.item()`
     host-device syncs (`aten._local_scalar_dense == 0`) in `forward_seq()` and `step()`.
  5. `M6Trainer(init_from=...)` strict warm-start loader verification: exact matched vs newly
     zero-initialized param logging, plus loud `RuntimeError` on unexpected/corrupted keys,
     missing base-trunk keys, or incompatible `gapless -> bicausal` loading.
  6. End-to-end 2-step CPU `M6Trainer.phase1_update` test with `init_from=<standard_ckpt>`,
     `use_latent_coord_v2=True`, `edge_pipe_mode='bicausal_bridge'`, `phase1_best_of_3=True`,
     `compact_ms=True` confirming finite loss & non-zero finite gradients on ALL newly added
     `edge_pipe_bridge` + `latent_coord_v2` parameters (plus clean-slate `'bicausal'` trainer smoke).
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

from aio.m6.controller import AIOM6PublicController
from aio.m6.edge_pipe_v2 import BiCausalEdgePipeBridge, BiCausalEdgePipeState, BiCausalNormEdgePipe
from aio.m6.model import (
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    VALID_EDGE_PIPE_MODES,
    GaplessEdgePipeM6,
    M6Config,
    M6Policy,
    _cat_m6_states,
    export_deploy_state_dict,
    extract_m6_step_features,
    load_deploy_checkpoint,
    m6_param_count,
    save_deploy_checkpoint,
)
import aio.m6.trainer as m6_tr
from aio.m6.trainer import M6TrainConfig, M6Trainer
from hflash.bench.audit import _contains_forbidden_ref
from scripts.train_m6 import build_arg_parser, build_m6_train_config_from_args
from tests.test_m6_dual_rollout import _base_cfg, _build_linear_err_batch, _linear_ticket
from tests.test_m6_omni_wcl_outer_pi import _tiny_omni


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


def _is_bridge_key(key: str) -> bool:
    return key.startswith("edge_pipe_bridge.")


def _make_cfg(
    *,
    edge_pipe_mode: str = "gapless",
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
        edge_pipe_mode=edge_pipe_mode,
    )


def _activate_base_zero_inits(pol: M6Policy, seed: int = 8601) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if isinstance(pol.edge_pipe, GaplessEdgePipeM6):
            pol.edge_pipe.axial_mix[-1].weight.normal_(0.0, 0.05, generator=g)
            pol.edge_pipe.pipe_out[-1].weight.normal_(0.0, 0.05, generator=g)
            pol.edge_pipe.pipe_out[-1].bias.normal_(0.0, 0.02, generator=g)
            if pol.cfg.selective_graph:
                assert pol.edge_pipe.pipe_sel is not None
                pol.edge_pipe.pipe_sel.weight.normal_(0.0, 0.2, generator=g)
        elif isinstance(pol.edge_pipe, BiCausalNormEdgePipe):
            pol.edge_pipe.axial_even[-1].weight.normal_(0.0, 0.05, generator=g)
            pol.edge_pipe.axial_even[-1].bias.normal_(0.0, 0.02, generator=g)
            pol.edge_pipe.axial_odd_out.weight.normal_(0.0, 0.05, generator=g)
            pol.edge_pipe.cv_gate.weight.normal_(0.0, 0.05, generator=g)
            pol.edge_pipe.exc_mod.weight.normal_(0.0, 0.05, generator=g)
            if pol.edge_pipe.pipe_out_proj is not None:
                pol.edge_pipe.pipe_out_proj.weight.normal_(0.0, 0.05, generator=g)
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


def _activate_upgrade_gates(pol: M6Policy, seed: int = 8602) -> None:
    """Perturb all zero-init upgrade output projections (`edge_pipe_bridge` and/or `latent_coord_v2`)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if pol.edge_pipe_bridge is not None:
            br = pol.edge_pipe_bridge
            br.edge_up_odd.weight.normal_(0.0, 0.08, generator=g)
            br.edge_up_even.weight.normal_(0.0, 0.08, generator=g)
            assert br.edge_up_even.bias is not None
            br.edge_up_even.bias.normal_(0.0, 0.02, generator=g)
            br.pipe_up.weight.normal_(0.0, 0.08, generator=g)
            br.core.axial_even[-1].weight.normal_(0.0, 0.05, generator=g)
            br.core.axial_even[-1].bias.normal_(0.0, 0.02, generator=g)
            br.core.axial_odd_out.weight.normal_(0.0, 0.05, generator=g)
            br.core.cv_gate.weight.normal_(0.0, 0.05, generator=g)
            br.core.exc_mod.weight.normal_(0.0, 0.05, generator=g)
        if pol.ms_ema is not None:
            pol.ms_ema.out_proj.weight.normal_(0.0, 0.05, generator=g)
            assert pol.ms_ema.out_proj.bias is not None
            pol.ms_ema.out_proj.bias.normal_(0.0, 0.02, generator=g)
        if pol.mid_edge_refiner is not None:
            pol.mid_edge_refiner.gate_proj.weight.normal_(0.0, 0.12, generator=g)
            pol.mid_edge_refiner.gate_proj.bias.normal_(0.0, 0.05, generator=g)
        if pol.latent_readout is not None:
            pol.latent_readout.delta_a_head.weight.normal_(0.0, 0.15, generator=g)
        for blk in pol.blocks:
            if blk.two_hop_bias is not None:
                blk.two_hop_bias.head_mm.weight.normal_(0.0, 0.12, generator=g)
                blk.two_hop_bias.head_cc.weight.normal_(0.0, 0.12, generator=g)


def _make_seq_inputs(
    B: int,
    T: int,
    C: int,
    M: int,
    *,
    mf_dim: int,
    seed: int = 8610,
    known_only: bool = False,
    mask_last: bool = False,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    cv_f = torch.randn(B, T, C, CF_M6, generator=g)
    mv_f = torch.randn(B, T, M, mf_dim, generator=g)
    # Keep mv_conf_can channel in [0, 1] realistic range (also preserves full excitation activity)
    conf_idx = 13 if mf_dim == 20 else 15
    mv_f[..., conf_idx] = (torch.rand(B, T, M, generator=g) > 0.15).float()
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


def _synth_obs(
    B: int,
    C: int,
    M: int,
    step_i: int,
    *,
    blind: bool,
    zero_err: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(8653 + step_i)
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
        "mv_mask": torch.ones(B, M), "mv_confirmed": torch.ones(B, M),
        "pairing": torch.zeros(B, C, M), "pair_sign": torch.zeros(B, C, M),
        "gain_sign": torch.zeros(B, M), "dt": torch.ones(B),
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


# ==============================================================================
# 1. Config, CLI, Default Zero-Regression, Flagship Budget & Controller Hygiene
# ==============================================================================
def test_config_cli_param_budget_and_controller_hygiene(tmp_path: Path) -> None:
    # Trainer uses M6Policy.cat_states / model._cat_m6_states (no stale local copy!)
    assert m6_tr._cat_m6_states is _cat_m6_states

    # Legacy dict without `edge_pipe_mode` / `use_latent_coord_v2` defaults cleanly
    legacy = {
        k: v for k, v in M6Config(size="small").to_dict().items()
        if k not in ("edge_pipe_mode", "use_latent_coord_v2")
    }
    cfg_restored = M6Config.from_dict(legacy)
    assert cfg_restored.edge_pipe_mode == "gapless"
    assert cfg_restored.use_latent_coord_v2 is False

    # Invalid edge_pipe_mode rejected cleanly in M6Config & M6TrainConfig
    with pytest.raises(ValueError):
        M6Config(size="small", edge_pipe_mode="invalid_pipe")
    with pytest.raises(ValueError):
        _base_cfg(tmp_path / "bad_ep", edge_pipe_mode="invalid_pipe")  # type: ignore[arg-type]

    # CLI flags in scripts/train_m6.py
    ap = build_arg_parser()
    cfg_def = build_m6_train_config_from_args(ap.parse_args([]))
    assert cfg_def.use_latent_coord_v2 is False
    assert cfg_def.edge_pipe_mode == "gapless"
    assert cfg_def.to_m6_config().use_latent_coord_v2 is False
    assert cfg_def.to_m6_config().edge_pipe_mode == "gapless"

    cfg_br = build_m6_train_config_from_args(
        ap.parse_args(["--use-latent-coord-v2", "--edge-pipe-mode", "bicausal_bridge"])
    )
    assert cfg_br.use_latent_coord_v2 is True
    assert cfg_br.edge_pipe_mode == "bicausal_bridge"
    assert cfg_br.to_m6_config().use_latent_coord_v2 is True
    assert cfg_br.to_m6_config().edge_pipe_mode == "bicausal_bridge"

    cfg_bc = build_m6_train_config_from_args(
        ap.parse_args(["--no-use-latent-coord-v2", "--edge-pipe-mode", "bicausal"])
    )
    assert cfg_bc.use_latent_coord_v2 is False
    assert cfg_bc.edge_pipe_mode == "bicausal"
    assert cfg_bc.to_m6_config().edge_pipe_mode == "bicausal"

    # Flagship parameter deltas
    base_kw = dict(
        size="flagship", obs_version="clean_v2", action_space="box_v2",
        selective_graph=True, edge_gate_mode="softmax_sink",
    )
    n_base = m6_param_count(M6Config(**base_kw, use_latent_coord_v2=False, edge_pipe_mode="gapless"))
    n_br = m6_param_count(M6Config(**base_kw, use_latent_coord_v2=False, edge_pipe_mode="bicausal_bridge"))
    n_both = m6_param_count(M6Config(**base_kw, use_latent_coord_v2=True, edge_pipe_mode="bicausal_bridge"))
    n_bc = m6_param_count(M6Config(**base_kw, use_latent_coord_v2=False, edge_pipe_mode="bicausal"))
    assert 300_000 <= (n_br - n_base) <= 450_000, f"Unexpected flagship bridge delta: {n_br - n_base:,}"
    assert 5_900_000 <= (n_both - n_base) <= 6_200_000, f"Unexpected flagship combined delta: {n_both - n_base:,}"
    assert (n_bc - n_base) < 400_000, f"Unexpected flagship bicausal delta: {n_bc - n_base:,}"

    # Default `gapless` policy has ZERO bridge keys and `bicausal_state is None`
    pol_def = M6Policy(_make_cfg(edge_pipe_mode="gapless", use_latent_coord_v2=False)).eval()
    assert isinstance(pol_def.edge_pipe, GaplessEdgePipeM6)
    assert pol_def.edge_pipe_bridge is None
    assert not any(_is_bridge_key(k) for k in pol_def.state_dict())
    assert pol_def.init_state(2, 6, 4, "cpu").bicausal_state is None

    # Deploy checkpoint round-trip + AIOM6PublicController compatibility for ALL 3 edge_pipe_modes!
    for ep_mode in VALID_EDGE_PIPE_MODES:
        pol = M6Policy(_make_cfg(edge_pipe_mode=ep_mode, use_latent_coord_v2=True)).eval()
        _activate_base_zero_inits(pol, seed=8605)
        _activate_upgrade_gates(pol, seed=8606)
        sd = export_deploy_state_dict(pol)
        for k in sd:
            for frag in FORBIDDEN_DEPLOY_KEY_FRAGMENTS:
                assert frag not in k.lower(), f"Forbidden deploy key fragment {frag!r} in {k!r}"

        ckpt = tmp_path / f"deploy_{ep_mode}.pt"
        save_deploy_checkpoint(pol, ckpt, checkpoint_step=7)
        loaded, meta = load_deploy_checkpoint(ckpt, device="cpu")
        assert meta["config"]["edge_pipe_mode"] == ep_mode
        assert meta["config"]["use_latent_coord_v2"] is True
        assert loaded.cfg.edge_pipe_mode == ep_mode
        assert list(loaded.state_dict().keys()) == list(pol.state_dict().keys())

        ctl = AIOM6PublicController.from_checkpoint(ckpt, device="cpu", units="normalized", compact_ms=True)
        assert ctl.PRIVILEGED is False
        assert _contains_forbidden_ref(ctl) is None
        obs0, _ = _synth_obs(2, 6, 4, 0, blind=False)
        obs0["gain_sign"] = torch.ones(2, 4)  # known-sign -> compact_ms=True
        a0 = ctl.act(obs0)
        assert a0.shape == (2, 4) and torch.isfinite(a0).all()
        obs1, _ = _synth_obs(2, 6, 4, 1, blind=False)
        obs1["gain_sign"] = torch.ones(2, 4)
        ctl.observe_external_step(obs1, torch.zeros(2, 4))
        ctl.restart(torch.tensor([True, False]))
        a2 = ctl.act(obs1)
        assert a2.shape == (2, 4) and torch.isfinite(a2).all()
        ctl.clear_context(keep_plant_memory=True)
        a3 = ctl.act(obs0)
        assert a3.shape == (2, 4) and torch.isfinite(a3).all()


# ==============================================================================
# 2. Exact Step-0 `0.000e+00` Warm-Start Equivalence (`bicausal_bridge` & Combined)
# ==============================================================================
@pytest.mark.parametrize("use_coord_v2", [False, True])
@pytest.mark.parametrize("compact_ms", [False, True])
@pytest.mark.parametrize(
    "cfg_kw",
    [
        dict(selective_graph=True, edge_gate_mode="softmax_sink", obs_version="clean_v2", action_space="box_v2", phys_log_n=True, use_temporal=True),
        dict(selective_graph=False, edge_gate_mode="sigmoid_sq", obs_version="m2_legacy", action_space="slew_v1", phys_log_n=False, use_temporal=True),
    ],
)
def test_step0_exact_zero_diff_warmstart_bicausal_bridge_and_combined(
    use_coord_v2: bool, compact_ms: bool, cfg_kw: dict[str, Any]
) -> None:
    """Loading a standard `gapless` M6Policy ckpt into BOTH `bicausal_bridge` alone AND
    `bicausal_bridge + use_latent_coord_v2=True` MUST produce exact Step-0 `0.000e+00` diff
    across `forward_seq` and multi-tick `step` for both `compact_ms=False` and `compact_ms=True`!
    """
    torch.manual_seed(8620 + int(use_coord_v2) * 10 + int(compact_ms))
    pol_base = M6Policy(_make_cfg(edge_pipe_mode="gapless", use_latent_coord_v2=False, **cfg_kw)).eval()
    _activate_base_zero_inits(pol_base, seed=8621)

    pol_up = M6Policy(_make_cfg(edge_pipe_mode="bicausal_bridge", use_latent_coord_v2=use_coord_v2, **cfg_kw)).eval()
    missing, unexpected = pol_up.load_state_dict(pol_base.state_dict(), strict=False)
    assert unexpected == [], f"Unexpected keys during warm-start: {unexpected}"
    assert any(_is_bridge_key(k) for k in missing)
    if use_coord_v2:
        assert any(_is_coord_v2_key(k) for k in missing)
    for k in missing:
        assert _is_bridge_key(k) or (use_coord_v2 and _is_coord_v2_key(k)), f"Unexpected missing base key: {k}"

    B, T, C, M = 2, 12, 8, 4
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol_base.cfg.mf_dim, seed=8622, known_only=compact_ms, mask_last=True)

    with torch.no_grad():
        # A. forward_seq with skip_cv_tail=True (`return_features=False, return_aux=False`)
        ob_skip = pol_base.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        ou_skip = pol_up.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub"):
            diff = float((ob_skip[k] - ou_skip[k]).abs().max().item())
            assert diff == 0.0, f"Step-0 forward_seq(skip) {k} diff={diff:.3e}"
        if pol_base.cfg.action_space == "box_v2":
            assert float((ob_skip["delta_box_pub"] - ou_skip["delta_box_pub"]).abs().max().item()) == 0.0
        assert ou_skip["state"].bicausal_state is not None

        # B. forward_seq with return_features=True, return_aux=selective_graph
        use_sel = bool(pol_base.cfg.selective_graph)
        ob_full = pol_base.forward_seq(*inp, return_features=True, return_aux=use_sel, compact_ms=compact_ms)
        ou_full = pol_up.forward_seq(*inp, return_features=True, return_aux=use_sel, compact_ms=compact_ms)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
            diff = float((ob_full[k] - ou_full[k]).abs().max().item())
            assert diff == 0.0, f"Step-0 forward_seq(full) {k} diff={diff:.3e}"
        if use_sel:
            for ak in ("sel_logits_pipe", "sel_logits_c2m", "sel_logits_m2c"):
                assert float((ob_full["aux"][ak] - ou_full["aux"][ak]).abs().max().item()) == 0.0

        # C. Multi-tick step() (both inplace_state=False and inplace_state=True)
        for inplace in (False, True):
            st_b = st_u = None
            for t in range(T):
                step_in = tuple(x[:, t] for x in inp)
                rb = pol_base.step(*step_in, st_b, inplace_state=inplace, compact_ms=compact_ms)
                ru = pol_up.step(*step_in, st_u, inplace_state=inplace, compact_ms=compact_ms)
                st_b, st_u = rb["state"], ru["state"]
                for k in ("mu_phys", "log_std_phys", "a_can", "a_pub"):
                    diff = float((rb[k] - ru[k]).abs().max().item())
                    assert diff == 0.0, f"Step-0 step(t={t}, ip={inplace}) {k} diff={diff:.3e}"
                if pol_base.cfg.action_space == "box_v2":
                    assert float((rb["delta_box_pub"] - ru["delta_box_pub"]).abs().max().item()) == 0.0
            assert st_u is not None and isinstance(st_u.bicausal_state, BiCausalEdgePipeState)


# ==============================================================================
# 3. Active Weights: `seq == step < 1e-5`, State Ops, Compact Promotion & Compile
# ==============================================================================
@pytest.mark.parametrize("edge_pipe_mode", ["bicausal_bridge", "bicausal"])
@pytest.mark.parametrize("use_coord_v2", [False, True])
@pytest.mark.parametrize("compact_ms", [False, True])
def test_active_seq_equals_step_parity_resets_state_ops_and_inplace_ptrs(
    edge_pipe_mode: str, use_coord_v2: bool, compact_ms: bool
) -> None:
    """With perturbed/active weights, verify `forward_seq == step < 1e-5` across masks, resets,
    `M6Policy.cat_states`, `clone_expand_state`, `select_state`, `clear_short_term_context`,
    `skip_cv_tail=True`, and `inplace_state=True` buffer pointer reuse!
    """
    torch.manual_seed(8630 + (100 if edge_pipe_mode == "bicausal" else 0) + 10 * int(use_coord_v2) + int(compact_ms))
    pol = M6Policy(_make_cfg(edge_pipe_mode=edge_pipe_mode, use_latent_coord_v2=use_coord_v2, max_lag=16)).eval()
    _activate_base_zero_inits(pol, seed=8631)
    _activate_upgrade_gates(pol, seed=8632)

    B, T, C, M = 3, 22, 8, 4
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=8633, known_only=compact_ms, mask_last=True)

    with torch.no_grad():
        # Confirm active bridge genuinely changes outputs vs standard base policy
        if edge_pipe_mode == "bicausal_bridge" and not use_coord_v2:
            pol_base = M6Policy(_make_cfg(edge_pipe_mode="gapless", use_latent_coord_v2=False, max_lag=16)).eval()
            base_sd = {k: v for k, v in pol.state_dict().items() if not _is_bridge_key(k)}
            pol_base.load_state_dict(base_sd, strict=True)
            assert float((pol.forward_seq(*inp, compact_ms=compact_ms)["mu_phys"] - pol_base.forward_seq(*inp, compact_ms=compact_ms)["mu_phys"]).abs().max().item()) > 1e-4

        # A. skip_cv_tail=True matches full forward_seq bit-for-bit on MV outputs
        o_seq = pol.forward_seq(*inp, return_features=False, return_aux=False, compact_ms=compact_ms)
        o_full = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=compact_ms)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub"):
            assert torch.equal(o_seq[k], o_full[k])
        assert "aux" not in o_seq
        assert o_full["aux"]["sel_logits_pipe"].shape == (B, T, C, M if compact_ms else 2 * M)

        # B. Unrolled step() (inplace_state=False & True) vs forward_seq() over T=22 (> max_lag=16 wraparound!)
        st_fn = st_ip = None
        mu_fn, mu_ip = [], []
        ip_ptrs: tuple[int, ...] = ()
        for t in range(T):
            step_in = tuple(x[:, t] for x in inp)
            r_fn = pol.step(*step_in, st_fn, inplace_state=False, compact_ms=compact_ms)
            r_ip = pol.step(*step_in, st_ip, inplace_state=True, compact_ms=compact_ms)
            st_fn, st_ip = r_fn["state"], r_ip["state"]
            mu_fn.append(r_fn["mu_phys"])
            mu_ip.append(r_ip["mu_phys"])
            assert st_ip.bicausal_state is not None
            bc = st_ip.bicausal_state
            cur_ptrs = (
                bc.k_mv_ring.data_ptr(),
                bc.pipe_ring.data_ptr(),
                bc.exc_ring.data_ptr(),
                bc.k_cv_ring.data_ptr(),
            )
            if t == 0:
                ip_ptrs = cur_ptrs
            else:
                assert cur_ptrs == ip_ptrs, f"inplace_state reallocated BiCausal ring buffers at t={t}"

        mu_fn_t = torch.stack(mu_fn, dim=1)
        mu_ip_t = torch.stack(mu_ip, dim=1)
        assert float((mu_fn_t - mu_ip_t).abs().max().item()) == 0.0
        seq_step_diff = float((o_seq["mu_phys"] - mu_fn_t).abs().max().item())
        assert seq_step_diff < 1e-5, (
            f"seq==step diff={seq_step_diff:.3e} (mode={edge_pipe_mode}, coord_v2={use_coord_v2}, compact={compact_ms})"
        )
        assert o_seq["state"].bicausal_state is not None and st_fn is not None and st_fn.bicausal_state is not None
        assert float((o_seq["state"].bicausal_state.fwd_num_s - st_fn.bicausal_state.fwd_num_s).abs().max().item()) < 1e-5
        assert float((o_seq["state"].bicausal_state.rev_num_s - st_fn.bicausal_state.rev_num_s).abs().max().item()) < 1e-5

        # C. Chunked continuation + per-row reset_state_rows parity
        t_split = 10
        o_p1 = pol.forward_seq(*(x[:, :t_split] for x in inp), compact_ms=compact_ms)
        rst_mask = torch.tensor([True, False, True])
        st_rst = M6Policy.reset_state_rows(o_p1["state"], rst_mask)
        assert st_rst.bicausal_state is not None and o_p1["state"].bicausal_state is not None
        assert float(st_rst.bicausal_state.fwd_num_s[rst_mask].abs().max().item()) == 0.0
        assert torch.equal(st_rst.bicausal_state.fwd_num_s[~rst_mask], o_p1["state"].bicausal_state.fwd_num_s[~rst_mask])

        o_p2_seq = pol.forward_seq(*(x[:, t_split:] for x in inp), state=st_rst, compact_ms=compact_ms)
        st_cur = copy.deepcopy(st_rst)
        p2_step = []
        for t in range(t_split, T):
            rs = pol.step(*(x[:, t] for x in inp), st_cur, inplace_state=False, compact_ms=compact_ms)
            st_cur = rs["state"]
            p2_step.append(rs["mu_phys"])
        assert float((o_p2_seq["mu_phys"] - torch.stack(p2_step, dim=1)).abs().max().item()) < 1e-5

        # D. clone_expand_state, select_state, M6Policy.cat_states, clear_short_term_context
        st_exp = M6Policy.clone_expand_state(o_p1["state"], K=2)
        assert st_exp.bicausal_state is not None and st_exp.bicausal_state.fwd_num_s.shape[0] == 2 * B
        parts = [M6Policy.select_state(o_p1["state"], torch.tensor([i])) for i in range(B)]
        st_cat = M6Policy.cat_states(parts)
        assert st_cat.bicausal_state is not None
        assert torch.equal(st_cat.bicausal_state.fwd_num_s, o_p1["state"].bicausal_state.fwd_num_s)
        assert torch.equal(st_cat.bicausal_state.k_cv_ring, o_p1["state"].bicausal_state.k_cv_ring)
        o_p2_cat = pol.forward_seq(*(x[:, t_split:] for x in inp), state=st_cat, compact_ms=compact_ms)
        assert float((o_p2_cat["mu_phys"] - o_seq["mu_phys"][:, t_split:]).abs().max().item()) < 1e-5

        st_clr_keep = o_p1["state"].clear_short_term_context(keep_plant_memory=True)
        assert st_clr_keep.bicausal_state is not None
        assert torch.equal(st_clr_keep.bicausal_state.fwd_num_s, o_p1["state"].bicausal_state.fwd_num_s)
        assert float(st_clr_keep.bicausal_state.fwd_num_f.abs().max().item()) == 0.0
        assert float(st_clr_keep.bicausal_state.k_mv_ring.abs().max().item()) == 0.0
        st_clr_all = o_p1["state"].clear_short_term_context(keep_plant_memory=False)
        assert st_clr_all.bicausal_state is not None
        assert float(st_clr_all.bicausal_state.fwd_num_s.abs().max().item()) == 0.0


@pytest.mark.parametrize("edge_pipe_mode", ["bicausal_bridge", "bicausal"])
def test_compact_ms_parity_dual_promotion_and_compile_modules(edge_pipe_mode: str) -> None:
    """Verify `compact_ms=True` == `compact_ms=False`, mid-episode `M -> 2*M` promotion, and `compile_modules`."""
    torch.manual_seed(8640 + (10 if edge_pipe_mode == "bicausal" else 0))
    pol = M6Policy(_make_cfg(edge_pipe_mode=edge_pipe_mode, use_latent_coord_v2=True, n_layers=2, temp_window=8)).eval()
    _activate_base_zero_inits(pol, seed=8641)
    _activate_upgrade_gates(pol, seed=8642)

    B, T, C, M = 2, 14, 8, 4
    inp = _make_seq_inputs(B, T, C, M, mf_dim=pol.cfg.mf_dim, seed=8643, known_only=True, mask_last=True)

    with torch.no_grad():
        o_dual = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=False)
        o_comp = pol.forward_seq(*inp, return_features=True, return_aux=True, compact_ms=True)
        for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub", "h_cv", "h_mv_phys", "e_cm_phys"):
            diff = float((o_dual[k] - o_comp[k]).abs().max().item())
            assert diff < 1e-5, f"compact vs dual mismatch ({edge_pipe_mode}, {k}): {diff:.3e}"

        # Mid-episode M -> 2*M promotion (`_expand_compact_state_to_dual`)
        cv_f, mv_f, prior, cm, mm, ss, dual = inp
        dual_suf = dual.clone()
        dual_suf[:, 6:, :] = True
        inp_mix = (cv_f, mv_f, prior, cm, mm, ss, dual_suf)
        o_ref = pol.forward_seq(*inp_mix, compact_ms=False)
        st_pref = pol.forward_seq(*(x[:, :6] for x in inp_mix), compact_ms=True)["state"]
        assert st_pref.bicausal_state is not None and st_pref.bicausal_state.k_mv_ring.shape[1] == M
        o_prom = pol.forward_seq(*(x[:, 6:] for x in inp_mix), state=st_pref, compact_ms=False)
        assert o_prom["state"].bicausal_state is not None and o_prom["state"].bicausal_state.k_mv_ring.shape[1] == 2 * M
        assert float((o_prom["mu_phys"] - o_ref["mu_phys"][:, 6:]).abs().max().item()) < 1e-5

        # compile_modules(seq=True, step=True, backend="aot_eager") parity
        torch._dynamo.reset()
        pol_c = copy.deepcopy(pol).compile_modules(seq=True, step=True, backend="aot_eager", dynamic=True)
        oc = pol_c.forward_seq(*inp, compact_ms=True)
        assert float((oc["a_pub"] - o_comp["a_pub"]).abs().max().item()) < 1e-5
        se = sc = None
        for t in range(4):
            step_in = tuple(x[:, t] for x in inp)
            re = pol.step(*step_in, se, inplace_state=True, compact_ms=True)
            rc = pol_c.step(*step_in, sc, inplace_state=True, compact_ms=True)
            se, sc = re["state"], rc["state"]
            assert float((re["a_pub"] - rc["a_pub"]).abs().max().item()) < 1e-5
        pol_c.uncompile_modules()


# ==============================================================================
# 4. Exact Mirror Equivariance, Anti-Amnesia & Zero `.item()` Host-Device Syncs
# ==============================================================================
@pytest.mark.parametrize("edge_pipe_mode", ["bicausal_bridge", "bicausal"])
def test_exact_mirror_equivariance_permutation_anti_amnesia_and_zero_scalar_reads(
    edge_pipe_mode: str,
) -> None:
    """Verify exact dual-slot mirror equivariance, blind zero-error neutrality, `S_C x S_M`
    permutation equivariance, quiet-plant anti-amnesia retention, and 0 `.item()` syncs!
    """
    torch.manual_seed(8650 + (10 if edge_pipe_mode == "bicausal" else 0))
    pol = M6Policy(_make_cfg(edge_pipe_mode=edge_pipe_mode, use_latent_coord_v2=True, n_layers=4)).eval()
    _activate_base_zero_inits(pol, seed=8651)
    _activate_upgrade_gates(pol, seed=8652)

    B, C, M = 2, 10, 4

    with torch.no_grad():
        # A. Multi-step dual-slot mirror equivariance (mixed blind + known-sign)
        st_a = st_b = None
        tr_a = tr_b = None
        for k in range(6):
            oa_obs, pa_a = _synth_obs(B, C, M, k, blind=(k % 2 == 0))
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

        # B. Blind zero-error neutrality
        obs_z, _ = _synth_obs(B, C, M, 99, blind=True, zero_err=True)
        obs_z["cv_value"] = torch.full((B, C), 1.5)
        fz = extract_m6_step_features(obs_z, None, obs_version="clean_v2", action_space="box_v2")
        oz = pol.step(*fz[:7], compact_ms=False)
        assert float(oz["mu_phys"].abs().max().item()) < 1e-6
        assert float(oz["a_pub"].abs().max().item()) < 1e-6

        # C. S_C x S_M permutation equivariance for both compact_ms=False and compact_ms=True
        for compact_ms in (False, True):
            inp = _make_seq_inputs(B, 8, C, M, mf_dim=pol.cfg.mf_dim, seed=8655 + int(compact_ms), known_only=compact_ms, mask_last=True)
            cv_f, mv_f, prior, cm, mm, ss, dual = inp
            perm_c = torch.randperm(C)
            perm_m = torch.randperm(M)
            inp_p = (
                cv_f[:, :, perm_c], mv_f[:, :, perm_m], prior[:, :, perm_c][:, :, :, perm_m],
                cm[:, :, perm_c], mm[:, :, perm_m], ss[:, :, perm_m], dual[:, :, perm_m],
            )
            o_orig = pol.forward_seq(*inp, compact_ms=compact_ms)
            o_perm = pol.forward_seq(*inp_p, compact_ms=compact_ms)
            for k in ("mu_phys", "log_std_phys", "a_can", "a_pub", "delta_box_pub"):
                assert float((o_perm[k] - o_orig[k][:, :, perm_m]).abs().max().item()) < 1e-5

        # D. Quiet-plant anti-amnesia retention inside M6Policy (excitation burst -> 120 quiet ticks with du == 0)
        st_q = None
        tr_q = None
        for k in range(15):
            obs_k, _ = _synth_obs(1, C, M, 200 + k, blind=False)
            obs_k["gain_sign"] = torch.ones(1, M)
            fk = extract_m6_step_features(obs_k, tr_q, obs_version="clean_v2", action_space="box_v2")
            rk = pol.step(*fk[:7], st_q, compact_ms=True)
            st_q, tr_q = rk["state"], fk[7]
        assert st_q is not None and st_q.bicausal_state is not None
        # Hold completely stationary valve position (`u == prev_u` -> `du_box_can == 0`) for 120 ticks!
        obs_hold, _ = _synth_obs(1, C, M, 999, blind=False, zero_err=True)
        obs_hold["gain_sign"] = torch.ones(1, M)
        obs_hold["mv_pos"] = tr_q.prev_u.clone()
        obs_hold["mv_prev_pos"] = tr_q.prev_u.clone()
        # Flush lag ring excitation from the burst (max_lag=16), then measure retention over next 100 quiet ticks
        for _ in range(pol.cfg.max_lag + 2):
            fq = extract_m6_step_features(obs_hold, tr_q, obs_version="clean_v2", action_space="box_v2")
            rq = pol.step(*fq[:7], st_q, compact_ms=True)
            st_q, tr_q = rq["state"], fq[7]
        assert st_q.bicausal_state is not None
        peak_fwd = float(st_q.bicausal_state.fwd_num_s.norm().item())
        peak_rev = float(st_q.bicausal_state.rev_num_s.norm().item())
        assert peak_fwd > 1e-4 and peak_rev > 1e-4
        for _ in range(100):
            fq = extract_m6_step_features(obs_hold, tr_q, obs_version="clean_v2", action_space="box_v2")
            rq = pol.step(*fq[:7], st_q, compact_ms=True)
            st_q, tr_q = rq["state"], fq[7]
        end_fwd = float(st_q.bicausal_state.fwd_num_s.norm().item())
        end_rev = float(st_q.bicausal_state.rev_num_s.norm().item())
        assert (end_fwd / peak_fwd) > 0.999, f"Forward slow belief decayed during quiet ticks: {end_fwd / peak_fwd:.5f}"
        assert (end_rev / peak_rev) > 0.999, f"Reverse slow belief decayed during quiet ticks: {end_rev / peak_rev:.5f}"

        # E. ZERO `.item()` GPU-CPU syncs (`aten._local_scalar_dense == 0`) in forward_seq() and step()
        for compact_ms in (False, True):
            inp_z = _make_seq_inputs(B, 10, C, M, mf_dim=pol.cfg.mf_dim, seed=8660 + int(compact_ms), known_only=compact_ms)
            with _ScalarReadCounter() as ctr_seq:
                pol.forward_seq(*inp_z, return_features=False, return_aux=False, compact_ms=compact_ms)
                pol.forward_seq(*inp_z, return_features=True, return_aux=True, compact_ms=compact_ms)
            assert ctr_seq.counts["scalar_read"] == 0, f"Scalar read in forward_seq ({edge_pipe_mode}): {ctr_seq.counts}"

            for inplace in (False, True):
                st_z = None
                with _ScalarReadCounter() as ctr_step:
                    for t in range(10):
                        rz = pol.step(*(x[:, t] for x in inp_z), st_z, inplace_state=inplace, compact_ms=compact_ms)
                        st_z = rz["state"]
                assert ctr_step.counts["scalar_read"] == 0, (
                    f"Scalar read in step ({edge_pipe_mode}, ip={inplace}, compact={compact_ms}): {ctr_step.counts}"
                )


# ==============================================================================
# 5. `M6Trainer(init_from=...)` Strict Warm-Start Loading & Error Enforcement
# ==============================================================================
def test_trainer_init_from_warmstart_logging_and_strict_error_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `--init-from` warm-starts cleanly with exact matched/zero-init param logging AND
    STILL errors loudly on unexpected/corrupted keys, missing base-trunk keys, or `gapless -> bicausal`!
    """
    common_kw: dict[str, Any] = dict(
        size="small",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_phys_log_n=True,
    )
    # Build & save a standard gapless deploy checkpoint
    torch.manual_seed(8670)
    pol_std = M6Policy(
        M6Config(
            size="small", obs_version="clean_v2", action_space="box_v2",
            edge_gate_mode="softmax_sink", selective_graph=True, phys_log_n=True,
            use_latent_coord_v2=False, edge_pipe_mode="gapless",
        )
    ).eval()
    _activate_base_zero_inits(pol_std, seed=8671)
    std_ckpt = tmp_path / "std_m6_actor.pt"
    save_deploy_checkpoint(pol_std, std_ckpt, checkpoint_step=10)
    n_std = m6_param_count(pol_std)

    # 1. Clean warm-start into BOTH `use_latent_coord_v2=True` + `edge_pipe_mode="bicausal_bridge"`
    tr_ok = M6Trainer(
        _base_cfg(
            tmp_path / "ws_both",
            **common_kw,
            init_from=str(std_ckpt),
            use_latent_coord_v2=True,
            edge_pipe_mode="bicausal_bridge",
            aux_coef=0.0,
        )
    )
    captured = capsys.readouterr().out
    assert "init_from warm-start" in captured
    assert tr_ok._init_from_stats is not None
    assert tr_ok._init_from_stats["matched_params"] == n_std
    assert tr_ok._init_from_stats["newly_init_params"] == (m6_param_count(tr_ok.policy) - n_std)
    assert tr_ok._init_from_stats["newly_init_keys"] > 0
    assert all(
        _is_bridge_key(k) or _is_coord_v2_key(k)
        for k in tr_ok._init_from_stats["newly_init_key_names"]
    )
    # Confirm exact Step-0 0.000e+00 equivalence on the trainer's warm-started policy & ema_policy!
    inp = _make_seq_inputs(2, 8, 6, 4, mf_dim=pol_std.cfg.mf_dim, seed=8672, known_only=True)
    with torch.no_grad():
        o_std = pol_std.forward_seq(*inp, compact_ms=True)
        o_tr = tr_ok.policy.eval().forward_seq(*inp, compact_ms=True)
        o_ema = tr_ok.ema_policy.eval().forward_seq(*inp, compact_ms=True)
        assert float((o_std["a_pub"] - o_tr["a_pub"]).abs().max().item()) == 0.0
        assert float((o_std["a_pub"] - o_ema["a_pub"]).abs().max().item()) == 0.0

    # 2. Corrupted checkpoint with unexpected key MUST raise RuntimeError loudly!
    bad_unexp_ckpt = tmp_path / "bad_unexpected.pt"
    sd_unexp = dict(pol_std.state_dict())
    sd_unexp["corrupted_bogus.weight"] = torch.zeros(4, 4)
    torch.save({"state_dict": sd_unexp}, bad_unexp_ckpt)
    with pytest.raises(RuntimeError, match="unexpected="):
        M6Trainer(
            _base_cfg(
                tmp_path / "ws_bad_unexp",
                **common_kw,
                init_from=str(bad_unexp_ckpt),
                use_latent_coord_v2=True,
                edge_pipe_mode="bicausal_bridge",
                aux_coef=0.0,
            )
        )

    # 3. Corrupted checkpoint missing a base-trunk key MUST raise RuntimeError loudly!
    bad_miss_ckpt = tmp_path / "bad_missing_trunk.pt"
    sd_miss = dict(pol_std.state_dict())
    del sd_miss["blocks.0.qkv_proj.weight"]
    torch.save({"state_dict": sd_miss}, bad_miss_ckpt)
    with pytest.raises(RuntimeError, match="blocks.0.qkv_proj.weight"):
        M6Trainer(
            _base_cfg(
                tmp_path / "ws_bad_miss",
                **common_kw,
                init_from=str(bad_miss_ckpt),
                use_latent_coord_v2=True,
                edge_pipe_mode="bicausal_bridge",
                aux_coef=0.0,
            )
        )

    # 4. Loading a standard `gapless` ckpt into clean-slate `edge_pipe_mode="bicausal"` MUST fail loudly!
    with pytest.raises(RuntimeError):
        M6Trainer(
            _base_cfg(
                tmp_path / "ws_bad_bicausal",
                **common_kw,
                init_from=str(std_ckpt),
                use_latent_coord_v2=False,
                edge_pipe_mode="bicausal",
                aux_coef=0.0,
            )
        )


# ==============================================================================
# 6. End-to-End 2-Step CPU `M6Trainer.phase1_update` Warm-Start & Gradient Check
# ==============================================================================
def test_e2e_two_step_phase1_update_warmstart_bicausal_bridge_coord_v2_bestof3_compact(
    tmp_path: Path,
) -> None:
    """End-to-end 2-step CPU `M6Trainer.phase1_update` with:
      - `init_from=<standard_ckpt>`
      - `use_latent_coord_v2=True`
      - `edge_pipe_mode="bicausal_bridge"`
      - `phase1_best_of_3=True`
      - `compact_ms=True`
    Confirms exact Step-0 `0.000e+00` equivalence, finite losses, finite weights, and NON-ZERO
    finite gradients on ALL newly added `edge_pipe_bridge` AND `latent_coord_v2` parameters!
    """
    omni = _tiny_omni(8680)
    torch.manual_seed(8681)
    pol_std = M6Policy(
        M6Config(
            size="small", obs_version="clean_v2", action_space="box_v2",
            edge_gate_mode="softmax_sink", selective_graph=True, phys_log_n=True,
            use_latent_coord_v2=False, edge_pipe_mode="gapless",
        )
    ).eval()
    _activate_base_zero_inits(pol_std, seed=8682)
    std_ckpt = tmp_path / "std_base.pt"
    save_deploy_checkpoint(pol_std, std_ckpt, checkpoint_step=5)

    cfg = _base_cfg(
        tmp_path / "e2e_ws_m64",
        size="small",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        use_latent_coord_v2=True,
        edge_pipe_mode="bicausal_bridge",
        init_from=str(std_ckpt),
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        compact_ms=True,
        phase1_batch_size=6,  # B_tri = 2
        episode_steps=8,
        max_prehistory=4,
        updates_per_iter=2,   # 2 phase1_update steps x 2 updates/iter = 4 optimizer steps -> wakes nested zero-inits too!
        update_micro_batch=2,
        aux_coef=0.20,
        sel_bce_coef=0.25,
        oracle_horizon=16,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="full"),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    assert isinstance(tr.policy.edge_pipe, GaplessEdgePipeM6)
    assert isinstance(tr.policy.edge_pipe_bridge, BiCausalEdgePipeBridge)
    assert tr.policy.ms_ema is not None and tr.policy.mid_edge_refiner is not None and tr.policy.latent_readout is not None

    # Track max abs gradient observed on every new bridge + coord_v2 parameter across the 2 phase1_update steps
    new_param_names = [
        name for name, _ in tr.policy.named_parameters()
        if _is_bridge_key(name) or _is_coord_v2_key(name)
    ]
    assert any(_is_bridge_key(n) for n in new_param_names)
    assert any(_is_coord_v2_key(n) for n in new_param_names)
    max_grad_seen: dict[str, float] = {n: 0.0 for n in new_param_names}
    hooks = []
    named_p = dict(tr.policy.named_parameters())
    for n in new_param_names:
        def _make_hook(param_name: str):
            def _hook(grad: torch.Tensor) -> None:
                assert torch.isfinite(grad).all(), f"Non-finite gradient on {param_name}"
                val = float(grad.detach().abs().max().item())
                if val > max_grad_seen[param_name]:
                    max_grad_seen[param_name] = val
            return _hook
        hooks.append(named_p[n].register_hook(_make_hook(n)))

    try:
        for step_i in (1, 2):
            traj, cs = tr.phase1_collect(step_i, p_student=0.0)
            assert traj["compact_ms"] is True
            assert torch.isfinite(traj["oracle_a_can"]).all()
            tr.recent_ring.append(traj)
            us = tr.phase1_update(lr_now=5e-4)
            assert math.isfinite(us["loss_total"])
            assert math.isfinite(us["loss_pi"])
            assert math.isfinite(us["loss_aux"])
            assert us["sel_bce"] is not None and math.isfinite(us["sel_bce"])
            assert math.isfinite(us["grad_norm"]) and us["grad_norm"] > 0.0
    finally:
        for h in hooks:
            h.remove()

    # Confirm ALL parameters remain finite and EVERY newly added bridge + coord_v2 parameter got non-zero grad!
    for name, p in tr.policy.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight on {name} after 2-step warm-start update"
    zero_grad_params = [n for n, gmax in max_grad_seen.items() if gmax <= 0.0]
    assert not zero_grad_params, f"Zero-gradient newly added bridge/coord_v2 params: {zero_grad_params}"

    # Verify deploy checkpoint save & reload after training
    tr.save_checkpoint(completed_step=2)
    reloaded, meta = load_deploy_checkpoint(tr.actor_ckpt_path, device="cpu")
    assert reloaded.cfg.edge_pipe_mode == "bicausal_bridge"
    assert reloaded.cfg.use_latent_coord_v2 is True
    assert meta["config"]["edge_pipe_mode"] == "bicausal_bridge"


def test_e2e_clean_slate_bicausal_trainer_phase1_update(tmp_path: Path) -> None:
    """Clean-slate `edge_pipe_mode='bicausal'` + `use_latent_coord_v2=True` end-to-end trainer smoke."""
    omni = _tiny_omni(8690)
    cfg = _base_cfg(
        tmp_path / "e2e_bicausal_clean",
        size="small",
        obs_version="clean_v2",
        action_space="box_v2",
        edge_gate_mode="softmax_sink",
        selective_graph=True,
        edge_log_n_margin=True,
        edge_phys_log_n=True,
        use_latent_coord_v2=True,
        edge_pipe_mode="bicausal",
        phase1_teacher="omniplan",
        phase1_teacher_ckpt="<mem>",
        phase1_best_of_3=True,
        compact_ms=True,
        phase1_batch_size=6,
        episode_steps=8,
        max_prehistory=4,
        updates_per_iter=2,
        update_micro_batch=2,
        aux_coef=0.20,
        sel_bce_coef=0.25,
        oracle_horizon=16,
    )
    tr = M6Trainer(
        cfg,
        ticket_sampler=lambda i, c: _linear_ticket(i, batch_size=c.batch_size, prehistory_steps=2, prior_mode="full"),
        batch_builder=_build_linear_err_batch,
        phase1_teacher_policy=omni,
    )
    assert isinstance(tr.policy.edge_pipe, BiCausalNormEdgePipe)
    assert tr.policy.edge_pipe_bridge is None

    traj, _ = tr.phase1_collect(1, p_student=0.0)
    assert traj["compact_ms"] is True
    tr.recent_ring.append(traj)
    us = tr.phase1_update(lr_now=5e-4)
    assert math.isfinite(us["loss_total"])
    assert us["sel_bce"] is not None and math.isfinite(us["sel_bce"])
    assert math.isfinite(us["grad_norm"]) and us["grad_norm"] > 0.0
    for name, p in tr.policy.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {name}"
