"""Comprehensive end-to-end tests for `M7DeepPolicy` Phase-1 integration, `obs_version="clean_v3"`,
extended lag bins (`max_lag > 128`), real `M7DeepPolicy.compile_modules()`, and `C*Ms > 2400` P0 guard.

Verifies all 5 Swarm S20 deliverables with 100% backward compatibility:
  1. `obs_version="clean_v2"` bit-exact parity vs `"clean_v3"` restoring live `ch 10 (u_ach_gap_box)`,
     `ch 11 (u_ach_du_box)`, and `ch 16 (mv_ach_same_dim_ch)` strictly on `outer_pi_sp` ports with
     known SP readback (`0.0` diff on `direct_actuator` and `built_in_sp`, graceful fallback when
     `mv_sp_readback_known` is absent, exact parity with `FusedObsFeaturePacker`, and odd symmetry).
  2. `resolve_lag_bins(..., max_lag=128)` bit-exact parity vs `max_lag=192` covering `(129, 160)` and
     `(161, 192)`, plus orthonormal `BiCausalNormEdgePipe` and `forward_seq == step` parity at `max_lag=192`.
  3. Real `M7DeepPolicy.compile_modules()` selective inner-block compilation: multi-shape forward/backward
     parity (`< 1e-5`), `grad_ckpt=True`, clean `state_dict()` (zero `_orig_mod.`), `deepcopy`,
     `uncompile_modules()`, and graceful fallback on unsupported backend.
  4. `M6TrainConfig` / `scripts/train_m6.py --arch m7_deep` CLI & `M6Trainer` wiring, custom
     `box_v2_linear` / `box_v2_cubic` forward/inverse round-trip, and `C * Ms > 2400` P0 microbatch guard.
  5. Full end-to-end pipeline for `M7DeepPolicy` (`small` preset, `obs_version="clean_v3"`, `max_lag=192`,
     `box_v2_linear=0.12`):
       Phase-1 `M6Trainer` 2-step CPU smoke (including wired `outer_pi_sp` batch + `b3_fastpath` check)
       -> `actor.pt` -> `load_deploy_checkpoint(..., weights_only=True)` (zero forbidden keys)
       -> `AIOM6PublicController` inference on a wired plant + `certify_release` AST/purity checks
       -> `RLOOV2Trainer` (`--arch m7_deep --init-from actor.pt`) 1-step Phase-2 RL -> clean `actor.pt`.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from aio.m2_net import DEFAULT_LAG_BINS_M2, resolve_lag_bins
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m6.curriculum_defs import SearchDistillConfig, SearchTicket, build_batch_for_search_ticket
from aio.m6.controller import AIOM6PublicController
from aio.m6.edge_pipe_v2 import build_haar_lag_basis
from aio.m6.model import (
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    CF_M6,
    FORBIDDEN_DEPLOY_KEY_FRAGMENTS,
    MF_M6_V2,
    M6Config,
    M6ObsTracker,
    M6Policy,
    box_v2_to_y,
    extract_m6_clean_v2_step_features,
    extract_m6_step_features,
    flip_mv_feat_m6_v2,
    load_deploy_checkpoint,
    save_deploy_checkpoint,
    y_to_box_v2,
)
from aio.m6.rloo_v2_trainer import RLOOV2TrainConfig, RLOOV2Trainer
from aio.m6.step_fastpath import FusedObsFeaturePacker
from aio.m6.trainer import M6TrainConfig, M6Trainer, resolve_micro_batch
from aio.m7.deep_policy import (
    M7_DEEP_ARCH_VERSION,
    M7DeepConfig,
    M7DeepPolicy,
    export_m7_deep_deploy_state_dict,
    m7_deep_param_count,
)
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.plants import prior as PR
from hflash.wiring import ChannelWiringSpec, compile_wiring_recipe, init_wiring_state
import scripts.certify_release as cr
from scripts.train_m6 import build_arg_parser as build_m6_arg_parser, build_m6_train_config_from_args
from scripts.train_m6_rloo_v2 import (
    build_arg_parser as build_rloo_v2_arg_parser,
    build_config_from_args as build_rloo_v2_config_from_args,
)


def _make_ticket(
    iter_idx: int,
    *,
    family: str,
    prior_mode: str = "mixed",
    prehistory_steps: int = 4,
    batch_size: int = 2,
    env_seed: int = 72010,
) -> SearchTicket:
    return SearchTicket(
        iter_idx=int(iter_idx),
        domain="hflash_linear",
        domain_draw_idx=int(iter_idx),
        family=str(family),
        shape="6x3",
        dims=(6, 3, 0, 0),
        comp_z=None,
        comp_topology=None,
        mother_topology=None,
        prior_mode=prior_mode,  # type: ignore[arg-type]
        prehistory_steps=int(prehistory_steps),
        prehistory_mode="calm",
        quiet=False,
        use_work_order=False,
        batch_size=int(batch_size),
        env_seed=int(env_seed),
        wo_seed=int(env_seed) + 1,
        search_seed=int(env_seed) + 2,
    )


def _build_three_role_wired_batch(*, seed: int = 920_001, batch_size: int = 2, steps: int = 32) -> tuple[Any, Any]:
    """Build a wired HFlash batch containing `outer_pi_sp` (ch 0), `built_in_sp` (ch 1), and `direct_actuator` (ch 2)."""
    _ = steps
    base = PR.build(
        batch_size,
        seed=seed,
        dims=(6, 3, 0, 0),
        family="standard_v2",
        faults=0.0,
        permute_slots=False,
        stock_p=0.0,
        dtype=torch.float32,
    )
    st_eq = hflash_reset(base, calm=False)
    specs = []
    for u in range(batch_size):
        specs.append(
            [
                ChannelWiringSpec(
                    mv_idx=0,
                    physical_device_id=f"u{u}:m0",
                    write_tag="sp_opi",
                    write_unit="u",
                    role="outer_pi_sp",
                    inner_pv_idx=0,
                    kp=0.20,
                    ti=16.0,
                    delay_ticks=1,
                    readback_source="sp_readback",
                    sp_lo=-5.0,
                    sp_hi=5.0,
                ),
                ChannelWiringSpec(
                    mv_idx=1,
                    physical_device_id=f"u{u}:m1",
                    write_tag="sp_bi",
                    write_unit="u",
                    role="built_in_sp",
                    delay_ticks=1,
                    readback_source="sp_readback",
                ),
                ChannelWiringSpec(
                    mv_idx=2,
                    physical_device_id=f"u{u}:m2",
                    write_tag="mv_dir",
                    write_unit="u",
                    role="direct_actuator",
                    delay_ticks=1,
                    readback_source="actuator_pos",
                ),
            ]
        )
    wb = compile_wiring_recipe(base, specs)
    st = st_eq.replace(wiring_state=init_wiring_state(wb, st_eq))
    return wb, st


# ==============================================================================
# 1. `obs_version="clean_v3"` vs `"clean_v2"` Parity & Targeted `outer_pi_sp` Fix
# ==============================================================================
def test_clean_v3_fixes_outer_pi_sp_readback_with_zero_diff_on_other_ports_and_clean_v2_parity() -> None:
    wb = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=24, device="cpu")
    st = hflash_reset(wb, calm=False)
    B, C, M = int(wb.n), int(wb.ncv), int(wb.nmv)
    tr_v2: M6ObsTracker | None = None
    tr_v2_ref: M6ObsTracker | None = None
    tr_v3: M6ObsTracker | None = None
    tr_v3_nosp: M6ObsTracker | None = None
    packer_v2 = FusedObsFeaturePacker(B, C, M, obs_version="clean_v2", action_space="box_v2", units="normalized")
    packer_v3 = FusedObsFeaturePacker(B, C, M, obs_version="clean_v3", action_space="box_v2", units="normalized")

    seen_nonzero_gap = False
    seen_nonzero_du = False
    seen_ch16_one = False
    seen_non_opi_same_dim = False
    other_chs = [i for i in range(MF_M6_V2) if i not in (10, 11, 16)]

    # Drive non-zero alternating moves across dev-wired-normal-12x5 (contains direct_actuator, built_in_sp, outer_pi_sp)
    for k in range(8):
        obs = hflash_observe(wb, st, k, units="normalized", unpaired=False)
        mm_b = obs["mv_mask"] > 0.5
        opi_rb = (obs["mv_ach_same_dim"] < 0.5) & (obs["mv_sp_readback_known"] > 0.5) & mm_b
        non_opi_ports = (obs["mv_ach_same_dim"] > 0.5) & mm_b  # direct_actuator + built_in_sp
        assert bool(opi_rb.any().item())
        assert bool(non_opi_ports.any().item())
        seen_non_opi_same_dim = True

        f_v2 = extract_m6_step_features(obs, tr_v2, units="normalized", obs_version="clean_v2", action_space="box_v2")
        f_v2_ref = extract_m6_clean_v2_step_features(obs, tr_v2_ref, units="normalized", action_space="box_v2")
        f_v3 = extract_m6_step_features(obs, tr_v3, units="normalized", obs_version="clean_v3", action_space="box_v2")

        # 1a. Bit-exact `clean_v2` legacy parity (0.0 diff across all outputs)
        for t_a, t_b in zip(f_v2[:7], f_v2_ref[:7]):
            assert torch.equal(t_a, t_b)

        cv_v2, mv_v2 = f_v2[0], f_v2[1]
        cv_v3, mv_v3 = f_v3[0], f_v3[1]

        # 1b. Exact 0.0 diff on ALL CV features and ALL non-outer_pi_sp ports (direct_actuator, built_in_sp, unconfirmed, inactive)
        assert float((cv_v3 - cv_v2).abs().max().item()) == 0.0
        assert float((mv_v3[~opi_rb] - mv_v2[~opi_rb]).abs().max().item()) == 0.0
        assert float((mv_v3[non_opi_ports] - mv_v2[non_opi_ports]).abs().max().item()) == 0.0

        # 1c. On outer_pi_sp ports with SP readback: all channels EXCEPT (10, 11, 16) have exact 0.0 diff!
        assert float((mv_v3[opi_rb][:, other_chs] - mv_v2[opi_rb][:, other_chs]).abs().max().item()) == 0.0

        # 1d. On outer_pi_sp ports: clean_v2 permanently zeroes ch 10, 11, 16; clean_v3 restores them!
        assert float(mv_v2[opi_rb][:, 10].abs().max().item()) == 0.0
        assert float(mv_v2[opi_rb][:, 11].abs().max().item()) == 0.0
        assert float(mv_v2[opi_rb][:, 16].abs().max().item()) == 0.0
        assert torch.allclose(mv_v3[opi_rb][:, 16], torch.ones_like(mv_v3[opi_rb][:, 16]))
        seen_ch16_one = True
        if float(mv_v3[opi_rb][:, 10].abs().max().item()) > 1e-4:
            seen_nonzero_gap = True
        if float(mv_v3[opi_rb][:, 11].abs().max().item()) > 1e-4:
            seen_nonzero_du = True

        # 1e. Graceful fallback when mv_sp_readback_known is absent from obs -> exact match to clean_v2
        obs_no_sp = {kk: vv for kk, vv in obs.items() if kk != "mv_sp_readback_known"}
        f_v3_nosp = extract_m6_step_features(
            obs_no_sp, tr_v3_nosp, units="normalized", obs_version="clean_v3", action_space="box_v2"
        )
        assert torch.equal(f_v3_nosp[1], mv_v2)

        # 1f. FusedObsFeaturePacker parity for both clean_v2 and clean_v3
        p_v2 = packer_v2.pack(obs, clone_outputs=True)
        p_v3 = packer_v3.pack(obs, clone_outputs=True)
        assert float((p_v2[1] - mv_v2).abs().max().item()) < 1e-6
        assert float((p_v3[1] - mv_v3).abs().max().item()) < 1e-6
        assert float((p_v3[0] - cv_v3).abs().max().item()) < 1e-6

        # 1g. Exact involution on clean_v3 20-D MV features
        assert torch.equal(flip_mv_feat_m6_v2(flip_mv_feat_m6_v2(mv_v3)), mv_v3)

        tr_v2, tr_v2_ref, tr_v3, tr_v3_nosp = f_v2[7], f_v2_ref[7], f_v3[7], f_v3_nosp[7]
        act = torch.full((B, M), 0.45 if (k % 2 == 0) else -0.35, dtype=torch.float32)
        tr_v2 = tr_v2.with_prev_act(act)
        tr_v2_ref = tr_v2_ref.with_prev_act(act)
        tr_v3 = tr_v3.with_prev_act(act)
        tr_v3_nosp = tr_v3_nosp.with_prev_act(act)
        packer_v2.update_prev_action(act)
        packer_v3.update_prev_action(act)
        st, _ = hflash_step(wb, st, act, k, guard_mode="adaptive_fast", calm=False, unpermute=True)

    assert seen_non_opi_same_dim and seen_ch16_one and seen_nonzero_gap and seen_nonzero_du


# ==============================================================================
# 2. Extended Lag Bins (`max_lag > 128`) & `M7DeepPolicy` Parity at `max_lag=192`
# ==============================================================================
def test_resolve_lag_bins_max_lag_128_parity_and_extended_192_invariants() -> None:
    # 2a. Exact bit-exact legacy parity for max_lag <= 128
    assert resolve_lag_bins(None, max_lag=128) == DEFAULT_LAG_BINS_M2
    assert resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=128) == DEFAULT_LAG_BINS_M2
    assert len(resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=128)) == 15
    assert resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=64)[-1] == (55, 64)
    assert resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=16)[-1] == (14, 16)

    # 2b. Clean extension beyond 128 -> covers (129, 160), (161, 192) gaplessly
    bins_192 = resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=192)
    assert bins_192 == resolve_lag_bins(None, max_lag=192)
    assert bins_192[:15] == DEFAULT_LAG_BINS_M2
    assert bins_192[15:] == ((129, 160), (161, 192))
    # Contiguous gapless coverage 1..192
    assert bins_192[0][0] == 1 and bins_192[-1][1] == 192
    for (lo_a, hi_a), (lo_b, hi_b) in zip(bins_192, bins_192[1:]):
        assert lo_b == hi_a + 1 and lo_a <= hi_a and lo_b <= hi_b

    # 2c. Clean clamping for non-multiple max_lag > 128 and preservation of custom lag_bins
    bins_150 = resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=150)
    assert bins_150[-1] == (129, 150) and len(bins_150) == 16
    bins_210 = resolve_lag_bins(DEFAULT_LAG_BINS_M2, max_lag=210)
    assert bins_210[15:] == ((129, 160), (161, 192), (193, 210))
    custom = ((1, 2), (3, 8))
    assert resolve_lag_bins(custom, max_lag=192) == custom

    # 2d. Orthonormal Haar lag basis at max_lag=192
    basis, exc_basis, haar_idx = build_haar_lag_basis(bins_192, 192, haar_min_width=4)
    assert basis.shape[0] == 192
    assert 15 in haar_idx and 16 in haar_idx
    gram = basis.T @ basis
    assert float((gram - torch.eye(gram.shape[0])).abs().max().item()) < 1e-5
    assert torch.allclose(exc_basis.sum(dim=0), torch.ones(exc_basis.shape[1]), atol=1e-5)

    # 2e. M7DeepPolicy with max_lag=192 & temp_window=160: exact forward_seq == step parity
    torch.manual_seed(2027)
    cfg_192 = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=192,
        temp_window=160,
        obs_version="clean_v3",
        action_space="box_v2",
        box_v2_linear=0.12,
    )
    pol = M7DeepPolicy(cfg_192).eval()
    assert pol.edge_pipe.max_lag == 192
    assert len(pol.edge_pipe.lag_bins) == 17
    assert pol.cfg.box_v2_linear == pytest.approx(0.12)
    assert pol.cfg.box_v2_cubic == pytest.approx(0.38)

    B, T, C, M = 2, 12, 4, 3
    g = torch.Generator().manual_seed(77)
    cv = torch.randn(B, T, C, CF_M6, generator=g)
    mv = torch.randn(B, T, M, MF_M6_V2, generator=g)
    pp = torch.zeros(B, T, C, M, 3)
    cm = torch.ones(B, T, C)
    mm = torch.ones(B, T, M)
    ss = torch.ones(B, T, M)
    dm = torch.zeros(B, T, M, dtype=torch.bool)
    with torch.no_grad():
        out_seq = pol.forward_seq(cv, mv, pp, cm, mm, ss, dm, compact_ms=True)
        st_s = None
        db_steps = []
        for t in range(T):
            o_t = pol.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], st_s, compact_ms=True)
            st_s = o_t["state"]
            db_steps.append(o_t["delta_box_pub"])
        db_step = torch.stack(db_steps, dim=1)
    assert float((out_seq["delta_box_pub"] - db_step).abs().max().item()) < 1e-5

    # 2f. Exact preset parameter counts (`from_preset`) & Constitution §3.7 (deep <= 250M)
    p_small = m7_deep_param_count(M7DeepConfig.from_preset("small", obs_version="clean_v3", max_lag=192))
    p_lean = m7_deep_param_count(M7DeepConfig.from_preset("lean", obs_version="clean_v3", max_lag=192))
    p_deep = m7_deep_param_count(M7DeepConfig.from_preset("deep", obs_version="clean_v3", max_lag=192))
    assert 6_500_000 <= p_small <= 7_500_000
    assert 139_000_000 <= p_lean <= 143_000_000
    assert 243_000_000 <= p_deep <= 250_000_000


def test_box_v2_custom_linear_cubic_roundtrip_and_p0_microbatch_guard() -> None:
    y = torch.linspace(-1.0, 1.0, 401, dtype=torch.float64)
    for lin, cub in ((BOX_V2_LINEAR, BOX_V2_CUBIC), (0.12, 0.38), (0.20, 0.30)):
        d = y_to_box_v2(y, linear=lin, cubic=cub)
        y_rec = box_v2_to_y(d, linear=lin, cubic=cub)
        assert float((y_rec - y).abs().max().item()) < 1e-7
        assert float((d + y_to_box_v2(-y, linear=lin, cubic=cub)).abs().max().item()) == 0.0
        assert float(box_v2_to_y(torch.zeros(1), linear=lin, cubic=cub).item()) == 0.0

    with pytest.raises(ValueError, match="exceeds"):
        M7DeepConfig.from_preset("small", box_v2_linear=0.30, box_v2_cubic=0.30)

    # P0 VRAM safety guard: C * Ms > 2400 forces mb=1 even on small preset
    cfg_sm = M6TrainConfig(arch="m7_deep", m7_preset="small")
    m7_sm = cfg_sm.to_m7_deep_config()
    assert resolve_micro_batch(48, cfg_sm, n_mv=47, seq_len=288, m6_cfg=m7_sm, compact_ms=False) == 1
    assert resolve_micro_batch(41, cfg_sm, n_mv=41, seq_len=288, m6_cfg=m7_sm, compact_ms=False) == 1
    assert resolve_micro_batch(48, cfg_sm, n_mv=20, seq_len=288, m6_cfg=m7_sm, compact_ms=False) == 4
    assert resolve_micro_batch(48, cfg_sm, n_mv=47, seq_len=288, m6_cfg=m7_sm, compact_ms=True) > 1


# ==============================================================================
# 3. Real `M7DeepPolicy.compile_modules()` Parity, Clean `state_dict`, & Fallback
# ==============================================================================
def test_m7_deep_compile_modules_multishape_parity_clean_state_dict_and_fallback() -> None:
    torch._dynamo.reset()
    torch.manual_seed(7007)
    cfg = M7DeepConfig(
        size="custom",
        d_ch=32,
        d_edge=16,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_lag=16,
        temp_window=8,
        obs_version="clean_v3",
        action_space="box_v2",
        box_v2_linear=0.12,
    )
    pol_e = M7DeepPolicy(cfg).train()
    pol_c = copy.deepcopy(pol_e).compile_modules(seq=True, step=True, dynamic=True, backend="aot_eager")

    # Hooks populated on policy, every block, and every temp_attn; ZERO _orig_mod. keys!
    assert bool(pol_c._compiled_fns)
    assert all(bool(blk._compiled_fns) for blk in pol_c.blocks)
    assert list(pol_c.state_dict().keys()) == list(pol_e.state_dict().keys())
    assert not any("_orig_mod" in k for k in pol_c.state_dict())
    assert list(export_m7_deep_deploy_state_dict(pol_c).keys()) == list(pol_e.state_dict().keys())

    # deepcopy strips compiled hooks cleanly while keeping original compiled
    pol_dup = copy.deepcopy(pol_c)
    assert pol_dup._compiled_fns == {}
    assert all(blk._compiled_fns == {} for blk in pol_dup.blocks)
    assert bool(pol_c._compiled_fns)

    # Multi-shape forward_seq + backward + grad_ckpt + return_aux + step parity (including B=1 fallback)
    for shape_i, (B, T, C, M, cmp_ms) in enumerate([(2, 6, 4, 3, True), (3, 5, 5, 2, False), (1, 4, 3, 2, True)]):
        g = torch.Generator().manual_seed(900 + shape_i)
        cv = torch.randn(B, T, C, CF_M6, generator=g)
        mv = torch.randn(B, T, M, MF_M6_V2, generator=g)
        pp = torch.zeros(B, T, C, M, 3)
        cm = torch.ones(B, T, C)
        mm = torch.ones(B, T, M)
        ss = torch.ones(B, T, M)
        dm = torch.zeros(B, T, M, dtype=torch.bool) if cmp_ms else torch.ones(B, T, M, dtype=torch.bool)

        pol_e.zero_grad(set_to_none=True)
        pol_c.zero_grad(set_to_none=True)
        oe = pol_e.forward_seq(cv, mv, pp, cm, mm, ss, dm, return_features=True, return_aux=True, grad_ckpt=True, compact_ms=cmp_ms)
        oc = pol_c.forward_seq(cv, mv, pp, cm, mm, ss, dm, return_features=True, return_aux=True, grad_ckpt=True, compact_ms=cmp_ms)
        assert float((oe["delta_box_pub"] - oc["delta_box_pub"]).abs().max().item()) < 1e-5
        assert float((oe["aux"]["sel_logits_c2m"] - oc["aux"]["sel_logits_c2m"]).abs().max().item()) < 1e-5
        assert float((oe["aux"]["sel_logits_m2c"] - oc["aux"]["sel_logits_m2c"]).abs().max().item()) < 1e-5

        (oe["delta_box_pub"].square().mean() + 0.1 * oe["aux"]["sel_logits_c2m"].square().mean()).backward()
        (oc["delta_box_pub"].square().mean() + 0.1 * oc["aux"]["sel_logits_c2m"].square().mean()).backward()
        for (nk, pe), (_, pc) in zip(pol_e.named_parameters(), pol_c.named_parameters()):
            if pe.grad is not None:
                assert pc.grad is not None, f"Missing grad on {nk}"
                assert float((pe.grad - pc.grad).abs().max().item()) < 1e-4

        with torch.no_grad():
            pol_e.eval()
            pol_c.eval()
            se = sc = None
            for t in range(3):
                r_e = pol_e.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], se, compact_ms=cmp_ms)
                r_c = pol_c.step(cv[:, t], mv[:, t], pp[:, t], cm[:, t], mm[:, t], ss[:, t], dm[:, t], sc, compact_ms=cmp_ms)
                se, sc = r_e["state"], r_c["state"]
                assert float((r_e["delta_box_pub"] - r_c["delta_box_pub"]).abs().max().item()) < 1e-5
            pol_e.train()
            pol_c.train()

    # uncompile_modules clears all hooks; invalid backend falls back safely without raising
    pol_c.uncompile_modules()
    assert pol_c._compiled_fns == {}
    assert all(blk._compiled_fns == {} for blk in pol_c.blocks)
    pol_c.compile_modules(seq=True, step=True, backend="nonexistent_backend_xyz")
    assert pol_c._compiled_fns == {}


# ==============================================================================
# 4. End-to-End `M7DeepPolicy (small, clean_v3, max_lag=192, box_v2_linear=0.12)`:
#    CLI -> Phase-1 M6Trainer (2 steps incl. wired outer_pi_sp) -> actor.pt
#    -> load_deploy_checkpoint (weights_only=True) -> AIOM6PublicController
#    -> Phase-2 RLOOV2Trainer (1 step) -> clean Phase-2 actor.pt!
# ==============================================================================
def test_m7_deep_small_clean_v3_end_to_end_p1_deploy_and_p2_rloo_v2(tmp_path: Path) -> None:
    # 4a. CLI legacy parity for default `--arch m6` vs `--arch m7_deep`
    cfg_m6_def = build_m6_train_config_from_args(build_m6_arg_parser().parse_args([]))
    assert cfg_m6_def.arch == "m6"
    assert cfg_m6_def.obs_version == "m2_legacy"
    assert cfg_m6_def.action_space == "slew_v1"
    assert cfg_m6_def.selective_graph is False
    assert cfg_m6_def.edge_gate_mode == "sigmoid_sq"
    assert cfg_m6_def.max_lag == 128

    p1_dir = tmp_path / "p1_m7_small_clean_v3"
    p1_args = build_m6_arg_parser().parse_args(
        [
            "--stage", "phase1",
            "--arch", "m7_deep",
            "--m7-preset", "small",
            "--obs-version", "clean_v3",
            "--max-lag", "192",
            "--box-v2-linear", "0.12",
            "--use-compact-ms",
            "--out-dir", str(p1_dir),
            "--seed", "7201",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--phase1-iters", "2",
            "--phase1-batch-size", "2",
            "--episode-steps", "12",
            "--max-prehistory", "4",
            "--updates-per-iter", "1",
            "--update-micro-batch", "2",
            "--aux-coef", "0.20",
            "--sel-bce-coef", "0.25",
            "--oracle-horizon", "12",
            "--wired-closed-loop-oracle",
            "--eval-every", "0",
            "--full-eval-steps", "",
            "--save-every", "1",
            "--env-workers", "0",
            "--resume", "",
        ]
    )
    p1_cfg = build_m6_train_config_from_args(p1_args)
    assert p1_cfg.arch == "m7_deep" and p1_cfg.m7_preset == "small"
    assert p1_cfg.obs_version == "clean_v3" and p1_cfg.action_space == "box_v2"
    assert p1_cfg.selective_graph is True and p1_cfg.edge_gate_mode == "softmax_sink"
    assert p1_cfg.max_lag == 192 and p1_cfg.box_v2_linear == pytest.approx(0.12)
    assert p1_cfg.compact_ms is True

    # Deterministic 2-step sampler/builder: Step 1 = wired batch with outer_pi_sp, Step 2 = standard linear
    def _ticket_sampler(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
        return _make_ticket(
            iter_idx,
            family=("wired_outer_pi_test" if int(iter_idx) == 0 else "standard_v2"),
            prior_mode=("mixed" if int(iter_idx) == 0 else "full"),
            prehistory_steps=4,
            batch_size=2,
            env_seed=72010 + int(iter_idx),
        )

    def _batch_builder(tkt: SearchTicket, *, steps: int, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
        if tkt.family == "wired_outer_pi_test":
            wb, st = _build_three_role_wired_batch(seed=tkt.env_seed, batch_size=tkt.batch_size, steps=steps)
            return wb, st, {"domain": tkt.domain, "family": tkt.family}
        return build_batch_for_search_ticket(tkt, steps=steps, device=device)

    tr_p1 = M6Trainer(p1_cfg, ticket_sampler=_ticket_sampler, batch_builder=_batch_builder)
    assert isinstance(tr_p1.policy, M7DeepPolicy)
    assert tr_p1.policy.cfg.obs_version == "clean_v3"
    assert tr_p1.policy.cfg.max_lag == 192
    assert tr_p1.policy.cfg.box_v2_linear == pytest.approx(0.12)
    assert tr_p1.policy.cfg.box_v2_cubic == pytest.approx(0.38)
    assert tr_p1.policy.edge_pipe.max_lag == 192

    init_w = {k: v.detach().clone() for k, v in tr_p1.ema_policy.named_parameters()}
    summary = tr_p1.train()
    assert summary["completed_step"] == 2
    rows = [json.loads(ln) for ln in (p1_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    for r in rows:
        assert math.isfinite(r["loss_total"]) and math.isfinite(r["grad_norm"]) and r["grad_norm"] > 0.0
        assert r.get("sel_bce") is not None and math.isfinite(r["sel_bce"])
    assert any(not torch.equal(init_w[k], v) for k, v in tr_p1.ema_policy.named_parameters())

    # 4b. Reload Phase-1 actor.pt via load_deploy_checkpoint (weights_only=True, zero forbidden keys)
    actor_p1 = p1_dir / "actor.pt"
    assert actor_p1.is_file()
    raw_p1 = torch.load(actor_p1, map_location="cpu", weights_only=True)
    assert raw_p1["arch"] == M7_DEEP_ARCH_VERSION
    for top_k in raw_p1:
        assert not any(f in str(top_k).lower() for f in (*FORBIDDEN_DEPLOY_KEY_FRAGMENTS, "optimizer", "wrapper"))
    for sd_k in raw_p1["state_dict"]:
        assert "_orig_mod" not in sd_k
        assert not any(f in sd_k.lower() for f in FORBIDDEN_DEPLOY_KEY_FRAGMENTS)

    pol_dep, meta_dep = load_deploy_checkpoint(actor_p1, device="cpu")
    assert isinstance(pol_dep, M7DeepPolicy)
    assert pol_dep.cfg.obs_version == "clean_v3"
    assert pol_dep.cfg.max_lag == 192
    assert pol_dep.cfg.box_v2_linear == pytest.approx(0.12)
    assert pol_dep.cfg.box_v2_cubic == pytest.approx(0.38)
    assert meta_dep["checkpoint_step"] == 2

    # Gate-1 purity & AST audit via certify_release
    pur = cr.audit_checkpoint_purity(actor_p1, controller_type="m7_deep")
    assert pur["passed"] is True, f"Checkpoint purity failed: {pur}"
    ast_rep = cr.audit_deploy_ast(controller_type="m7_deep")
    assert ast_rep["passed"] is True, f"Deploy AST audit failed: {ast_rep}"

    # 4c. AIOM6PublicController inference on wired plant with outer_pi_sp
    ctl = AIOM6PublicController.from_checkpoint(actor_p1, device="cpu", units="physical", weights_only=True)
    assert isinstance(ctl.policy, M7DeepPolicy)
    assert ctl.cfg.obs_version == "clean_v3"
    wb_eval, st_eval = _build_three_role_wired_batch(seed=920_999, batch_size=2, steps=10)
    ctl.reset()
    for k in range(6):
        obs_k = hflash_observe(wb_eval, st_eval, k, units="physical", unpaired=False)
        a_k = ctl.act(obs_k)
        assert tuple(a_k.shape) == (2, 3) and torch.isfinite(a_k).all()
        st_eval, _ = hflash_step(wb_eval, st_eval, a_k, k, guard_mode="adaptive_fast", calm=False, unpermute=True)

    # 4d. Phase-2 CRN-RLOO v2 (`train_m6_rloo_v2.py --arch m7_deep --init-from actor.pt`) 1-step smoke
    p2_dir = tmp_path / "p2_rloo_v2_m7_small_clean_v3"
    rloo_args = build_rloo_v2_arg_parser().parse_args(
        [
            "--init-from", str(actor_p1),
            "--arch", "m7_deep",
            "--out-dir", str(p2_dir),
            "--steps", "1",
            "--seed", "7202",
            "--device", "cpu",
            "--no-bf16",
            "--no-grad-ckpt",
            "--batch-units", "2",
            "--group-size", "2",
            "--t-bptt", "6",
            "--t-tail", "4",
            "--ppo-epochs", "1",
            "--microbatch-units", "2",
            "--prefix-choices", "2",
            "--eval-mode", "none",
            "--save-every", "1",
            "--env-workers", "0",
            "--resume", "",
        ]
    )
    rloo_cfg = build_rloo_v2_config_from_args(rloo_args)

    def _p2_ticket_sampler(step_idx: int, _rcfg: RLOOV2TrainConfig) -> SearchTicket:
        return _make_ticket(
            step_idx,
            family="wired_outer_pi_test",
            prior_mode="mixed",
            prehistory_steps=2,
            batch_size=2,
            env_seed=10_072_020 + int(step_idx),
        )

    def _p2_batch_builder(tkt: SearchTicket, *, steps: int, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
        wb, st = _build_three_role_wired_batch(seed=tkt.env_seed, batch_size=tkt.batch_size, steps=steps)
        return wb, st, {"domain": tkt.domain, "family": tkt.family}

    tr_p2 = RLOOV2Trainer(rloo_cfg, ticket_sampler=_p2_ticket_sampler, batch_builder=_p2_batch_builder)
    assert tr_p2.is_m7_deep is True
    assert tr_p2.m6_cfg.obs_version == "clean_v3"
    assert tr_p2.m6_cfg.max_lag == 192
    assert tr_p2.m6_cfg.box_v2_linear == pytest.approx(0.12)
    assert tr_p2.m6_cfg.box_v2_cubic == pytest.approx(0.38)

    p2_row = tr_p2.train_step(1)
    assert math.isfinite(p2_row["ppo_loss"]) and math.isfinite(p2_row["grad_norm"]) and p2_row["grad_norm"] > 0.0
    tr_p2.save_checkpoint(1)

    actor_p2 = p2_dir / "actor.pt"
    assert actor_p2.is_file()
    pol_p2, _ = load_deploy_checkpoint(actor_p2, device="cpu")
    assert isinstance(pol_p2, M7DeepPolicy)
    assert pol_p2.cfg.obs_version == "clean_v3" and pol_p2.cfg.max_lag == 192
    assert cr.audit_checkpoint_purity(actor_p2, controller_type="m7_deep")["passed"] is True


def test_m7_deep_phase1_best_of_3_fastpath_smoke(tmp_path: Path) -> None:
    """Verify Best-of-3 CRN + `b3_fastpath=True` + WCL-Oracle works seamlessly with `M7DeepPolicy` & `M7DeepState`."""
    p1_dir = tmp_path / "p1_m7_b3_fastpath"
    cfg = M6TrainConfig(
        arch="m7_deep",
        m7_preset="small",
        obs_version="clean_v3",
        max_lag=192,
        box_v2_linear=0.12,
        out_dir=str(p1_dir),
        seed=7301,
        device="cpu",
        bf16=False,
        grad_ckpt=False,
        stage="phase1",
        phase1_teacher="oracle",
        phase1_best_of_3=True,
        b3_fastpath=True,
        phase1_iters=1,
        phase1_batch_size=6,  # // 3 -> 2 units per CRN trio
        episode_steps=10,
        max_prehistory=4,
        updates_per_iter=1,
        update_micro_batch=2,
        aux_coef=0.20,
        sel_bce_coef=0.25,
        oracle_horizon=10,
        eval_every=0,
        full_eval_steps=(),
        save_every=1,
        env_workers=0,
        resume=None,
    )

    def _tkt(iter_idx: int, _tcfg: SearchDistillConfig) -> SearchTicket:
        return _make_ticket(
            iter_idx,
            family="wired_outer_pi_test",
            prior_mode="full",
            prehistory_steps=4,
            batch_size=6,
            env_seed=73010 + int(iter_idx),
        )

    def _bb(tkt: SearchTicket, *, steps: int, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
        wb, st = _build_three_role_wired_batch(seed=tkt.env_seed, batch_size=tkt.batch_size, steps=steps)
        return wb, st, {"domain": tkt.domain, "family": tkt.family}

    tr = M6Trainer(cfg, ticket_sampler=_tkt, batch_builder=_bb)
    summary = tr.train()
    assert summary["completed_step"] == 1
    pol_dep, _ = load_deploy_checkpoint(p1_dir / "actor.pt", device="cpu")
    assert isinstance(pol_dep, M7DeepPolicy) and pol_dep.cfg.obs_version == "clean_v3"
