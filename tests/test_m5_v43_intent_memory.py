"""Comprehensive verification suite for M.5 V4.3 PR-3 `IntentWorkingMemory` (Pillar 1).

Covers all 7 mandatory verification gates:
  1. FP32 `step_act` vs `forward_sequence` exact parity (`max_abs_diff < 1e-5`) across `T = 24`
     ticks (multiple `refresh = 8` boundaries, misaligned continuation, mid-sequence `mv_sat` /
     `mv_auth` / `act_slip` / `mv_ack_pending` flips, masked MV slots, all 4 backbone modes,
     and standalone `IntentWorkingMemory` forward + analytical backward gradient parity).
  2. BF16 autocast rollout vs sequence parity + explicit `.bfloat16()` weight safety (zero NaN/Inf).
  3. Exact `S_C x S_M` permutation equivariance on `mu`, `log_std`, and `intent_h` (`< 1e-5`).
  4. Cold-start safety (`apply_safe_near_zero_action_init(gain=3e-6)` -> `|mu| < 1e-3`, `0.000%`
     rail push-out on `dev-linear-12x5`) AND 100% finite nonzero step-1 gradients on ALL
     `intent_mem` and backbone parameters.
  5. Complete `M5State` lifecycle parity: `init_state`, `clone`, `detach`, `to`,
     `repeat_interleave`, `index_select`, `slice_batch`, `cat_batch`, `reset_masked`,
     `clear_short_term_context` (zeroes `intent_h`, keeps SysID memory), `validate_for_config`,
     `make_carry_grad_state`, and `meta`-device sizing across all 4 model tiers.
  6. `torch.compile(inference_only=True)` compatibility & zero Dynamo graph breaks across varying
     `(C, M)` plant shapes and `grad_ckpt=True`.
  7. Deploy actor export (`export_deploy_actor_checkpoint`) + zero forbidden keys + reloaded
     `AIOM5PublicController` & `ControlV1Session` (`_M5ControlV1PolicyBridge` / `M5ControlV1Adapter`)
     closed-loop replay parity + `use_intent_memory=False` strict backward compatibility.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from torch import nn

from aio.m4.core_v5 import (
    M5_SIZES,
    M5Config,
    M5Policy,
    M5State,
    M5TrainWrapper,
    export_deploy_state_dict,
    m5_model_name,
    m5_model_size,
)
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import (
    AIOM5PublicController,
    M5ControlV1Adapter,
    compute_public_write_auth_and_clip,
    load_m5_deploy_checkpoint,
    make_m5_control_v1_session,
)
from aio.m4.m5_trainer import save_m5_deploy_checkpoint
from aio.m4.obs_v2 import F_CV_V2, F_MV_V2, MV_IDX, ObsV2Step
from aio.m4.temporal_v5 import IntentWorkingMemory, intent_memory_dim
from aio.m4.wiring_v1_bridge import (
    build_v1_events_from_wiring,
    build_v1_point_table_from_wiring,
    extract_step_transport_receipt,
)
from hflash.bench.audit import _contains_forbidden_ref
from hflash.bench.runner import PublicRunner
from hflash.core.step import observe, reset, step
from hflash.plants import prior as PR
from hflash.protocol.obs import PublicSpec
from hflash.work_order import WorkOrderRecipe, compile_work_order

ALL_4_MODES: tuple[tuple[Literal["gru_ms", "gated_linear"], Literal["fixed_stats", "learned_gated"]], ...] = (
    ("gru_ms", "fixed_stats"),
    ("gru_ms", "learned_gated"),
    ("gated_linear", "fixed_stats"),
    ("gated_linear", "learned_gated"),
)
MODE_IDS: tuple[str, ...] = tuple(f"{tm}+{pm}" for tm, pm in ALL_4_MODES)


def _slice_obs_v2_step(obs_seq: ObsV2Step, ti: int) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=obs_seq.cv_feat[:, ti],
        mv_feat=obs_seq.mv_feat[:, ti],
        dy_innov=obs_seq.dy_innov[:, ti],
        d2y_innov=obs_seq.d2y_innov[:, ti],
        du_innov=obs_seq.du_innov[:, ti],
        cv_mask=obs_seq.cv_mask[:, ti],
        mv_mask=obs_seq.mv_mask[:, ti],
        is_dv=obs_seq.is_dv[:, ti],
        is_flat=obs_seq.is_flat[:, ti],
        err_eff=obs_seq.err_eff[:, ti],
        viol_lo=obs_seq.viol_lo[:, ti],
        viol_hi=obs_seq.viol_hi[:, ti],
        log_stiff=obs_seq.log_stiff[:, ti],
        cv_weight=obs_seq.cv_weight[:, ti],
        mv_auth=obs_seq.mv_auth[:, ti],
    )


def _slice_obs_v2_span(obs_seq: ObsV2Step, t0: int, t1: int) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=obs_seq.cv_feat[:, t0:t1],
        mv_feat=obs_seq.mv_feat[:, t0:t1],
        dy_innov=obs_seq.dy_innov[:, t0:t1],
        d2y_innov=obs_seq.d2y_innov[:, t0:t1],
        du_innov=obs_seq.du_innov[:, t0:t1],
        cv_mask=obs_seq.cv_mask[:, t0:t1],
        mv_mask=obs_seq.mv_mask[:, t0:t1],
        is_dv=obs_seq.is_dv[:, t0:t1],
        is_flat=obs_seq.is_flat[:, t0:t1],
        err_eff=obs_seq.err_eff[:, t0:t1],
        viol_lo=obs_seq.viol_lo[:, t0:t1],
        viol_hi=obs_seq.viol_hi[:, t0:t1],
        log_stiff=obs_seq.log_stiff[:, t0:t1],
        cv_weight=obs_seq.cv_weight[:, t0:t1],
        mv_auth=obs_seq.mv_auth[:, t0:t1],
    )


def _make_rich_obs_v2_seq(
    batch: int,
    t_len: int,
    nc: int,
    nm: int,
    *,
    seed: int = 0,
    n_dv: int = 2,
    n_pad_cv: int = 0,
    n_pad_mv: int = 0,
    with_readback_flips: bool = True,
) -> tuple[ObsV2Step, torch.Tensor, torch.Tensor]:
    """Synthetic `ObsV2Step` sequence with realistic mid-sequence `mv_sat` / `mv_auth` / `act_slip` flips."""
    g = torch.Generator().manual_seed(seed)
    cv_mask = torch.ones((batch, t_len, nc), dtype=torch.float32)
    mv_mask = torch.ones((batch, t_len, nm), dtype=torch.float32)
    if n_pad_cv > 0:
        cv_mask[:, :, -n_pad_cv:] = 0.0
    if n_pad_mv > 0:
        mv_mask[:, :, -n_pad_mv:] = 0.0

    is_dv = torch.zeros((batch, t_len, nc), dtype=torch.float32)
    active_c = nc - n_pad_cv
    if n_dv > 0 and active_c > n_dv:
        is_dv[:, :, active_c - n_dv : active_c] = 1.0

    cv_feat = torch.randn((batch, t_len, nc, F_CV_V2), generator=g) * cv_mask[..., None]
    mv_feat = torch.randn((batch, t_len, nm, F_MV_V2), generator=g) * mv_mask[..., None]
    mv_auth = mv_mask.clone()

    if with_readback_flips and t_len >= 12:
        # Realistic execution-readback regime transitions mid-sequence!
        t_mid1 = t_len // 3
        t_mid2 = (2 * t_len) // 3
        # Rail saturation burst on MV 0
        mv_feat[:, t_mid1:t_mid2, 0, MV_IDX["mv_sat"]] = 1.0
        mv_feat[:, t_mid1:t_mid2, 0, MV_IDX["mv_near_rail"]] = 1.0
        mv_feat[:, t_mid1:t_mid2, 0, MV_IDX["mv_headroom_hi"]] = 0.0
        # Authority revocation & ack pending burst on MV 1 (if present)
        m_auth_idx = min(1, max(0, nm - n_pad_mv - 1))
        mv_feat[:, t_mid1 + 2 : t_mid2 - 1, m_auth_idx, MV_IDX["mv_auth"]] = 0.0
        mv_feat[:, t_mid1 + 2 : t_mid2 - 1, m_auth_idx, MV_IDX["mv_ack_pending"]] = 1.0
        mv_auth[:, t_mid1 + 2 : t_mid2 - 1, m_auth_idx] = 0.0
        # Actuator slip surge on MV 2 (if present)
        m_slip_idx = min(2, max(0, nm - n_pad_mv - 1))
        mv_feat[:, t_mid2:, m_slip_idx, MV_IDX["act_slip_inst"]] = 0.85
        mv_feat[:, t_mid2:, m_slip_idx, MV_IDX["act_slip"]] = 0.72
        mv_feat[:, t_mid2:, m_slip_idx, MV_IDX["mv_ach_ok"]] = 1.0
        mv_feat = mv_feat * mv_mask[..., None]

    obs = ObsV2Step(
        cv_feat=cv_feat,
        mv_feat=mv_feat,
        dy_innov=torch.randn((batch, t_len, nc), generator=g) * 0.5 * cv_mask,
        d2y_innov=torch.randn((batch, t_len, nc), generator=g) * 0.3 * cv_mask,
        du_innov=torch.randn((batch, t_len, nm), generator=g) * 0.4 * mv_mask,
        cv_mask=cv_mask,
        mv_mask=mv_mask,
        is_dv=is_dv,
        is_flat=torch.zeros((batch, t_len, nc), dtype=torch.float32),
        err_eff=torch.randn((batch, t_len, nc), generator=g) * cv_mask * (1.0 - is_dv),
        viol_lo=torch.rand((batch, t_len, nc), generator=g) * 0.4 * cv_mask * (1.0 - is_dv),
        viol_hi=torch.rand((batch, t_len, nc), generator=g) * 0.4 * cv_mask * (1.0 - is_dv),
        log_stiff=torch.rand((batch, t_len, nc), generator=g) * cv_mask,
        cv_weight=torch.ones((batch, t_len, nc), dtype=torch.float32) * cv_mask * (1.0 - is_dv),
        mv_auth=mv_auth,
    )

    prior = torch.zeros((batch, nc, nm, 3), dtype=torch.float32)
    active_edge = (cv_mask[:, 0, :, None] > 0.5) & (is_dv[:, 0, :, None] <= 0.5) & (mv_mask[:, 0, None, :] > 0.5)
    prior[..., 0] = active_edge.float()
    prior[..., 1] = torch.sign(torch.randn((batch, nc, nm), generator=g)) * active_edge.float()
    prior[..., 2] = 1.0
    dt = torch.full((batch,), 5.0, dtype=torch.float32)
    return obs, prior, dt


def _permute_obs_v2_seq(obs: ObsV2Step, pc: torch.Tensor, pm: torch.Tensor) -> ObsV2Step:
    return ObsV2Step(
        cv_feat=obs.cv_feat[:, :, pc],
        mv_feat=obs.mv_feat[:, :, pm],
        dy_innov=obs.dy_innov[:, :, pc],
        d2y_innov=obs.d2y_innov[:, :, pc],
        du_innov=obs.du_innov[:, :, pm],
        cv_mask=obs.cv_mask[:, :, pc],
        mv_mask=obs.mv_mask[:, :, pm],
        is_dv=obs.is_dv[:, :, pc],
        is_flat=obs.is_flat[:, :, pc],
        err_eff=obs.err_eff[:, :, pc],
        viol_lo=obs.viol_lo[:, :, pc],
        viol_hi=obs.viol_hi[:, :, pc],
        log_stiff=obs.log_stiff[:, :, pc],
        cv_weight=obs.cv_weight[:, :, pc],
        mv_auth=obs.mv_auth[:, :, pm],
    )


# ==============================================================================
# 1. Standalone IntentWorkingMemory & Full M5Policy FP32 Step-vs-Sequence Parity
# ==============================================================================
def test_intent_working_memory_standalone_step_vs_sequence_fwd_and_bwd_parity() -> None:
    """Exact `< 1e-5` FP32 forward & analytical backward parity between `step` and `forward_sequence`."""
    torch.manual_seed(4301)
    d_ch, d_mv_obs, d_alarm = 104, F_MV_V2, 104
    mod = IntentWorkingMemory(d_ch=d_ch, d_mv_obs=d_mv_obs, d_alarm=d_alarm)
    assert mod.d_int == intent_memory_dim(d_ch) == 52
    assert mod.d_r == 26 and mod.k_c == 13

    b, t_len, m = 3, 24, 6
    g = torch.Generator().manual_seed(4302)
    z_seq = torch.randn((b, t_len, m, d_ch), generator=g)
    obs_seq = torch.randn((b, t_len, m, d_mv_obs), generator=g)
    pa_seq = torch.randn((b, t_len, d_alarm), generator=g)
    mask_seq = torch.ones((b, t_len, m), dtype=torch.float32)
    mask_seq[:, :, -1] = 0.0  # padded/invalid MV slot
    mask_seq[1, 10:15, 2] = 0.0  # mid-sequence masked slot
    h0 = torch.randn((b, m, mod.d_int), generator=g) * 0.25

    # Verify broadcast-agnostic plant_alarm: (B, T, 2*d_alarm) == (B, T, M, 2*d_alarm)
    with torch.no_grad():
        z_a, h_a = mod.forward_sequence(z_seq, obs_seq, pa_seq, mask_seq, h0)
        z_b, h_b = mod.forward_sequence(z_seq, obs_seq, pa_seq.unsqueeze(2).expand(b, t_len, m, d_alarm), mask_seq, h0)
        assert torch.equal(z_a, z_b)
        assert torch.equal(h_a, h_b)

    # Sequential step rollout with autograd
    mod_step = copy.deepcopy(mod)
    z_s = z_seq.detach().clone().requires_grad_(True)
    obs_s = obs_seq.detach().clone().requires_grad_(True)
    pa_s = pa_seq.detach().clone().requires_grad_(True)
    h0_s = h0.detach().clone().requires_grad_(True)

    h_cur = h0_s
    z_outs: list[torch.Tensor] = []
    for ti in range(t_len):
        z_ti, h_cur = mod_step.step(z_s[:, ti], obs_s[:, ti], pa_s[:, ti], mask_seq[:, ti], h_cur)
        z_outs.append(z_ti)
    z_out_step = torch.stack(z_outs, dim=1)
    h_end_step = h_cur

    # O(log T) parallel scan forward_sequence with autograd
    mod_par = copy.deepcopy(mod)
    z_p = z_seq.detach().clone().requires_grad_(True)
    obs_p = obs_seq.detach().clone().requires_grad_(True)
    pa_p = pa_seq.detach().clone().requires_grad_(True)
    h0_p = h0.detach().clone().requires_grad_(True)
    z_out_par, h_end_par = mod_par.forward_sequence(z_p, obs_p, pa_p, mask_seq, h0_p)

    # Forward parity < 1e-5
    assert float((z_out_step - z_out_par).detach().abs().max()) < 1e-5
    assert float((h_end_step - h_end_par).detach().abs().max()) < 1e-5
    # Masked MV slot state must be strictly zero
    assert float(h_end_par[:, -1].detach().abs().max()) == 0.0

    # Backward parity < 1e-5 on ALL inputs, initial state, AND every module parameter!
    w_z = torch.randn_like(z_out_step)
    w_h = torch.randn_like(h_end_step)
    ((z_out_step * w_z).mean() + (h_end_step * w_h).mean()).backward()
    ((z_out_par * w_z).mean() + (h_end_par * w_h).mean()).backward()

    assert float((z_s.grad - z_p.grad).abs().max()) < 1e-5
    assert float((obs_s.grad - obs_p.grad).abs().max()) < 1e-5
    assert float((pa_s.grad - pa_p.grad).abs().max()) < 1e-5
    assert float((h0_s.grad - h0_p.grad).abs().max()) < 1e-5
    for (n1, p1), (n2, p2) in zip(mod_step.named_parameters(), mod_par.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.isfinite(p2.grad).all() and float(p2.grad.norm()) > 0.0
        assert float((p1.grad - p2.grad).abs().max()) < 1e-5, f"Grad mismatch on {n1}"


@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), ALL_4_MODES, ids=MODE_IDS)
def test_m5_policy_fp32_step_vs_sequence_parity_t24_refresh8_and_flips(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Exact `< 1e-5` FP32 `step_act` vs `forward_sequence` parity over `T = 24` (`refresh = 8`) + mid-seq flips."""
    torch.manual_seed(4310)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
        use_intent_memory=True,
    )
    pol = M5Policy(cfg).eval()
    obs_seq, prior, dt = _make_rich_obs_v2_seq(
        batch=2,
        t_len=24,
        nc=10,
        nm=5,
        seed=4311,
        n_dv=2,
        n_pad_cv=1,
        n_pad_mv=1,
        with_readback_flips=True,
    )

    with torch.no_grad():
        # Full T=24 rollout via step_act
        st_step = None
        mu_steps: list[torch.Tensor] = []
        ls_steps: list[torch.Tensor] = []
        st_at_5: M5State | None = None
        for ti in range(24):
            mu_t, ls_t, st_step = pol.step_act(_slice_obs_v2_step(obs_seq, ti), prior, dt, st_step)
            mu_steps.append(mu_t)
            ls_steps.append(ls_t)
            if ti == 4:
                st_at_5 = st_step.clone()
        mu_step_seq = torch.stack(mu_steps, dim=1)
        ls_step_seq = torch.stack(ls_steps, dim=1)

        # Full T=24 parallel forward_sequence
        mu_par, ls_par, st_par = pol.forward_sequence(obs_seq, prior, dt)

    assert st_step is not None and st_step.intent_h is not None and st_par.intent_h is not None
    assert float((mu_step_seq - mu_par).abs().max()) < 1e-5
    assert float((ls_step_seq - ls_par).abs().max()) < 1e-5
    assert float((st_step.intent_h - st_par.intent_h).abs().max()) < 1e-5
    assert float(mu_par[:, :, -1].abs().max()) == 0.0
    assert float(st_par.intent_h[:, -1].abs().max()) == 0.0

    # Misaligned chunk continuation starting from tick=5 (spans ticks 5..23 -> 3 segment groups [3, 8, 8]!)
    assert st_at_5 is not None and st_at_5.tick == 5
    with torch.no_grad():
        obs_tail = _slice_obs_v2_span(obs_seq, 5, 24)
        mu_tail, ls_tail, st_tail = pol.forward_sequence(obs_tail, prior, dt, init_state=st_at_5)
    assert st_tail.intent_h is not None
    assert float((mu_step_seq[:, 5:] - mu_tail).abs().max()) < 1e-5
    assert float((ls_step_seq[:, 5:] - ls_tail).abs().max()) < 1e-5
    assert float((st_step.intent_h - st_tail.intent_h).abs().max()) < 1e-5

    # Full-policy backward gradient parity (step_act rollout vs forward_sequence)
    pol_s = copy.deepcopy(pol).train()
    pol_p = copy.deepcopy(pol).train()
    obs_short = _slice_obs_v2_span(obs_seq, 0, 12)
    st_g = None
    mu_gs: list[torch.Tensor] = []
    ls_gs: list[torch.Tensor] = []
    for ti in range(12):
        m_ti, l_ti, st_g = pol_s.step_act(_slice_obs_v2_step(obs_short, ti), prior, dt, st_g)
        mu_gs.append(m_ti)
        ls_gs.append(l_ti)
    mu_gs_t = torch.stack(mu_gs, dim=1)
    ls_gs_t = torch.stack(ls_gs, dim=1)
    mu_gp_t, ls_gp_t, _ = pol_p.forward_sequence(obs_short, prior, dt)

    (mu_gs_t.pow(2).mean() + 0.5 * ls_gs_t.pow(2).mean()).backward()
    (mu_gp_t.pow(2).mean() + 0.5 * ls_gp_t.pow(2).mean()).backward()
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max())
        for p1, p2 in zip(pol_s.parameters(), pol_p.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-4


# ==============================================================================
# 2. BF16 Rollout vs Sequence Parity & Zero NaN/Inf
# ==============================================================================
def test_bf16_rollout_vs_sequence_parity_and_no_nan() -> None:
    """Tight BF16 autocast parity + explicit `.bfloat16()` weight safety with zero NaN/Inf."""
    torch.manual_seed(4320)
    cfg = M5Config(
        size="tiny",
        refresh=8,
        window=16,
        patch=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
    )
    pol = M5Policy(cfg).eval()
    obs_seq, prior, dt = _make_rich_obs_v2_seq(
        batch=2, t_len=24, nc=10, nm=5, seed=4321, n_dv=2, n_pad_mv=1, with_readback_flips=True
    )

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        st_step = None
        mu_steps: list[torch.Tensor] = []
        ls_steps: list[torch.Tensor] = []
        for ti in range(24):
            mu_t, ls_t, st_step = pol.step_act(_slice_obs_v2_step(obs_seq, ti), prior, dt, st_step)
            mu_steps.append(mu_t)
            ls_steps.append(ls_t)
        mu_step_bf16 = torch.stack(mu_steps, dim=1)
        ls_step_bf16 = torch.stack(ls_steps, dim=1)
        mu_par_bf16, ls_par_bf16, st_par_bf16 = pol.forward_sequence(obs_seq, prior, dt)

    assert st_step is not None and st_step.intent_h is not None and st_par_bf16.intent_h is not None
    assert st_step.intent_h.dtype == torch.float32
    assert st_par_bf16.intent_h.dtype == torch.float32
    for t in (mu_step_bf16, ls_step_bf16, mu_par_bf16, ls_par_bf16, st_step.intent_h, st_par_bf16.intent_h):
        assert torch.isfinite(t).all()
    assert float((mu_step_bf16 - mu_par_bf16).abs().max()) < 5e-3
    assert float((ls_step_bf16 - ls_par_bf16).abs().max()) < 5e-3
    assert float((st_step.intent_h - st_par_bf16.intent_h).abs().max()) < 1e-2

    # Also verify BF16 autocast backward + explicit .bfloat16() cast on IntentWorkingMemory keeps intent_h FP32
    pol_train = copy.deepcopy(pol).train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mu_tr, ls_tr, st_tr = pol_train.forward_sequence(_slice_obs_v2_span(obs_seq, 0, 12), prior, dt)
        (mu_tr.pow(2).mean() + ls_tr.pow(2).mean()).backward()
    assert st_tr.intent_h is not None and st_tr.intent_h.dtype == torch.float32
    assert pol_train.intent_mem is not None
    for pname, p in pol_train.intent_mem.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"BF16 autocast bad grad on {pname}"

    mod_bf16 = copy.deepcopy(pol.intent_mem).bfloat16().eval()  # type: ignore[arg-type]
    with torch.no_grad():
        z_in = torch.randn((2, 8, 5, cfg.d_ch), dtype=torch.bfloat16)
        pa_in = torch.randn((2, 8, 2 * pol.d_alarm), dtype=torch.bfloat16)
        h0 = mod_bf16.init_state(2, 5, "cpu")
        z_out_bf16, h_end_bf16 = mod_bf16.forward_sequence(
            z_in, obs_seq.mv_feat[:, :8].bfloat16(), pa_in, obs_seq.mv_mask[:, :8], h0
        )
    assert h_end_bf16.dtype == torch.float32
    assert torch.isfinite(z_out_bf16).all() and torch.isfinite(h_end_bf16).all()


# ==============================================================================
# 3. Exact S_C x S_M Permutation Equivariance
# ==============================================================================
@pytest.mark.parametrize(("temporal_mode", "pair_mem_mode"), [ALL_4_MODES[0], ALL_4_MODES[3]], ids=["gru_fixed", "glr_learned"])
def test_exact_sc_x_sm_permutation_equivariance(
    temporal_mode: Literal["gru_ms", "gated_linear"],
    pair_mem_mode: Literal["fixed_stats", "learned_gated"],
) -> None:
    """Permuting CVs by `P_C` and MVs by `P_M` permutes `mu`, `log_std`, and `intent_h` identically (`< 1e-5`)."""
    torch.manual_seed(4330)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        temporal_mode=temporal_mode,
        pair_mem_mode=pair_mem_mode,
        use_intent_memory=True,
    )
    pol = M5Policy(cfg).eval()
    nc, nm = 10, 6
    obs_seq, prior, dt = _make_rich_obs_v2_seq(
        batch=2, t_len=12, nc=nc, nm=nm, seed=4331, n_dv=2, n_pad_cv=1, n_pad_mv=1, with_readback_flips=True
    )

    pc = torch.tensor([4, 9, 0, 7, 2, 5, 1, 8, 3, 6], dtype=torch.long)
    pm = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long)
    obs_perm = _permute_obs_v2_seq(obs_seq, pc, pm)
    prior_perm = prior[:, pc][:, :, pm]

    with torch.no_grad():
        mu_ref, ls_ref, st_ref = pol.forward_sequence(obs_seq, prior, dt)
        mu_p, ls_p, st_p = pol.forward_sequence(obs_perm, prior_perm, dt)

        # Also check step_act rollout permutation equivariance
        st_step_ref = None
        st_step_p = None
        for ti in range(12):
            m_r, _, st_step_ref = pol.step_act(_slice_obs_v2_step(obs_seq, ti), prior, dt, st_step_ref)
            m_p, _, st_step_p = pol.step_act(_slice_obs_v2_step(obs_perm, ti), prior_perm, dt, st_step_p)
            assert float((m_r[:, pm] - m_p).abs().max()) < 1e-5

    assert st_ref.intent_h is not None and st_p.intent_h is not None
    assert st_step_ref is not None and st_step_ref.intent_h is not None
    assert st_step_p is not None and st_step_p.intent_h is not None
    assert float((mu_ref[:, :, pm] - mu_p).abs().max()) < 1e-5
    assert float((ls_ref[:, :, pm] - ls_p).abs().max()) < 1e-5
    assert float((st_ref.intent_h[:, pm] - st_p.intent_h).abs().max()) < 1e-5
    assert float((st_step_ref.intent_h[:, pm] - st_step_p.intent_h).abs().max()) < 1e-5


# ==============================================================================
# 4. Cold-Start Safety (0.000% Push-Out) + Non-Zero Step-1 Gradients on ALL Params
# ==============================================================================
def _measure_dev_linear_12x5_push_out(policy: M5Policy, batch: Any, *, steps: int = 128) -> tuple[float, float]:
    ctl = AIOM5PublicController(policy.eval(), device="cpu", units="physical")
    ctl.reset(PublicSpec(ncv=batch.ncv, nmv=batch.nmv, units="physical", paired=True))
    st = reset(batch, calm=False)
    stopped = (st.fail | st.tripped).clone()
    valid_cnt = torch.zeros((steps, batch.n), dtype=torch.float64)
    push_hit = torch.zeros((steps, batch.n), dtype=torch.float64)
    max_abs = 0.0

    for k in range(steps):
        obs = observe(batch, st, k, units="physical", unpaired=False)
        a = ctl.act(obs)
        auth_k, _ = compute_public_write_auth_and_clip(obs, a, device=torch.device("cpu"), unbatched=False)
        alive_pre = (~(st.fail | st.tripped)) & (~stopped)
        valid_k = auth_k & alive_pre[:, None]

        pos_k = obs["mv_pos"].to(torch.float64)
        lo_k = obs["mv_lo"].to(torch.float64)
        hi_k = obs["mv_hi"].to(torch.float64)
        z_k = (pos_k - lo_k) / (hi_k - lo_k).clamp_min(1e-12)
        af = torch.nan_to_num(a.to(torch.float64), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        vf = valid_k.to(torch.float64)
        max_abs = max(max_abs, float((af.abs() * vf).max().item()))
        push_k = valid_k & (((z_k < 1e-5) & (af < -1e-5)) | ((z_k > 1.0 - 1e-5) & (af > 1e-5)))

        valid_cnt[k] = vf.sum(dim=-1)
        push_hit[k] = push_k.to(torch.float64).sum(dim=-1)

        st, out = step(batch, st, a, k, guard_mode="adaptive", calm=False, unpermute=True)
        stopped = stopped | out.fail | out.trip | (~torch.isfinite(out.loss))

    vc = valid_cnt.sum(dim=0)
    ph = push_hit.sum(dim=0)
    unit_pcts = [100.0 * float(ph[u]) / float(vc[u]) for u in range(batch.n) if float(vc[u]) > 0.0]
    return sum(unit_pcts) / max(1, len(unit_pcts)), max_abs


def _apply_near_zero_action_init(policy: M5Policy, *, gain: float = 3e-6) -> None:
    """Scale M5Policy action heads to N(0, gain / sqrt(d_in)) with zero bias for cold-start test."""
    heads: list[nn.Linear] = [policy.mu_head]
    if policy.act_init_head is not None:
        heads.append(policy.act_init_head)
    for ref_blk in policy.refine_steps:
        heads.append(ref_blk.act_proj)
    with torch.no_grad():
        for head in heads:
            nn.init.normal_(head.weight, mean=0.0, std=float(gain) / math.sqrt(float(max(1, int(head.in_features)))))
            if head.bias is not None:
                nn.init.zeros_(head.bias)


def test_cold_start_safety_and_nonzero_step1_gradients() -> None:
    """Near-zero action head init (`gain=3e-6`) -> `|mu| < 1e-3`, `0.000%` push-out, & 100% nonzero step-1 grads."""
    batch = build_dev_diag_batch("dev-linear-12x5", n_scale=1.0, steps=128, device="cpu")
    for size in ("tiny", "small"):
        torch.manual_seed(5001)
        pol = M5Policy(
            M5Config(
                size=size,
                refresh=8,
                temporal_mode="gated_linear",
                pair_mem_mode="learned_gated",
                use_intent_memory=True,
            )
        )
        _apply_near_zero_action_init(pol, gain=3e-6)
        push_pct, max_abs = _measure_dev_linear_12x5_push_out(pol, batch, steps=128)
        assert push_pct == 0.0, f"size={size}: expected 0.000% cold-start push-out, got {push_pct:.4f}%"
        assert max_abs < 1e-3, f"size={size}: expected |mu| < 1e-3, got {max_abs:.6f}"

    # Verify 100% of intent_mem AND backbone parameters receive strictly finite nonzero step-1 gradients!
    obs_seq, prior, dt = _make_rich_obs_v2_seq(batch=2, t_len=16, nc=12, nm=5, seed=4341, n_dv=2)
    target = torch.randn((2, 16, 5), generator=torch.Generator().manual_seed(4342)) * 0.25

    for tm, pm in ALL_4_MODES:
        torch.manual_seed(5001)
        pol = M5Policy(
            M5Config(
                size="tiny",
                refresh=8,
                temporal_mode=tm,
                pair_mem_mode=pm,
                use_intent_memory=True,
            )
        )
        _apply_near_zero_action_init(pol, gain=3e-6)
        mu, log_std, _ = pol.forward_sequence(obs_seq, prior, dt)
        assert float(mu.detach().abs().max()) < 1e-3
        loss = (0.5 * ((mu - target) / log_std.exp()).pow(2) + log_std).mean()
        loss.backward()

        assert pol.intent_mem is not None
        intent_params = list(pol.intent_mem.named_parameters())
        assert len(intent_params) > 0
        for pname, p in intent_params:
            assert p.grad is not None, f"({tm}, {pm}) intent_mem.{pname} got None grad"
            assert torch.isfinite(p.grad).all(), f"({tm}, {pm}) intent_mem.{pname} got non-finite grad"
            assert float(p.grad.detach().norm()) > 0.0, f"({tm}, {pm}) intent_mem.{pname} got zero grad"

        zero_or_bad = [
            name
            for name, p in pol.named_parameters()
            if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.detach().norm()) == 0.0
        ]
        assert zero_or_bad == [], f"({tm}, {pm}) zero/non-finite step-1 grads: {zero_or_bad}"


# ==============================================================================
# 5. Complete M5State Lifecycle Parity & Meta-Device Sizing
# ==============================================================================
def test_m5_state_lifecycle_and_validation_with_intent_memory() -> None:
    """Verify every `M5State` lifecycle op, handover reset, validation, carry-grad, and meta sizing."""
    # Meta-device sizing across all 4 tiers without weight allocation
    for size, dims in M5_SIZES.items():
        d_ch = dims[0]
        cfg_off = M5Config(size=size, use_intent_memory=False)
        cfg_on = M5Config(size=size, use_intent_memory=True)
        assert cfg_on.d_int == intent_memory_dim(d_ch)
        assert cfg_on.d_int >= 16 and (cfg_on.d_int % 4) == 0
        n_off = m5_model_size(cfg_off)
        n_on = m5_model_size(cfg_on)
        assert n_on > n_off
        assert m5_model_name(cfg_on).startswith("AIO M.5.")

    torch.manual_seed(4350)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
    )
    pol = M5Policy(cfg).eval()
    obs_seq, prior, dt = _make_rich_obs_v2_seq(batch=3, t_len=8, nc=8, nm=4, seed=4351, n_dv=1)

    st0 = pol.init_state(3, 8, 4)
    assert st0.intent_h is not None
    assert st0.intent_h.shape == (3, 4, cfg.d_int)
    assert st0.intent_h.dtype == torch.float32
    assert float(st0.intent_h.abs().max()) == 0.0
    st0.validate_for_config(cfg, batch=3, nc=8, nm=4)

    with torch.no_grad():
        _, _, st = pol.forward_sequence(obs_seq, prior, dt, init_state=st0)
    assert st.intent_h is not None and float(st.intent_h.abs().max()) > 0.0

    # clone & detach preserve values with independent storage
    st_cl = st.clone()
    assert st_cl.intent_h is not None and torch.equal(st_cl.intent_h, st.intent_h)
    st_cl.intent_h.add_(1.0)
    assert not torch.equal(st_cl.intent_h, st.intent_h)
    st_det = st.detach()
    assert st_det.intent_h is not None and not st_det.intent_h.requires_grad

    # to(device="cpu") preserves FP32 intent_h
    st_to = st.to(device="cpu")
    assert st_to.intent_h is not None and torch.equal(st_to.intent_h, st.intent_h)

    # repeat_interleave, index_select, slice_batch, cat_batch
    st_rep = st.repeat_interleave(2, dim=0)
    assert st_rep.intent_h is not None and st_rep.intent_h.shape == (6, 4, cfg.d_int)
    assert torch.equal(st_rep.intent_h[0], st.intent_h[0])
    assert torch.equal(st_rep.intent_h[1], st.intent_h[0])
    assert torch.equal(st_rep.intent_h[4], st.intent_h[2])

    idx = torch.tensor([2, 0], dtype=torch.long)
    st_sel = st.index_select(idx, dim=0)
    assert st_sel.intent_h is not None and torch.equal(st_sel.intent_h, st.intent_h[idx])

    st_sl0 = st.slice_batch(slice(0, 1))
    st_sl1 = st.slice_batch([1, 2])
    st_cat = M5State.cat_batch([st_sl0, st_sl1], dim=0)
    assert st_cat.intent_h is not None and torch.equal(st_cat.intent_h, st.intent_h)

    # Mixing None and Tensor intent_h in cat_batch must raise ValueError
    st_none_int = copy.copy(st_sl1)
    st_none_int.intent_h = None
    with pytest.raises(ValueError, match="intent_h"):
        M5State.cat_batch([st_sl0, st_none_int], dim=0)

    # reset_masked zeroes ONLY masked batch rows
    rst_mask = torch.tensor([True, False, True], dtype=torch.bool)
    st_rst = st.reset_masked(rst_mask)
    assert st_rst.intent_h is not None
    assert float(st_rst.intent_h[0].abs().max()) == 0.0
    assert float(st_rst.intent_h[2].abs().max()) == 0.0
    assert torch.equal(st_rst.intent_h[1], st.intent_h[1])

    # clear_short_term_context(keep_plant_memory=True): zeroes intent_h, keeps SysID memory!
    assert st.learned_pair_state is not None
    st_ho = st.clear_short_term_context(keep_plant_memory=True)
    assert st_ho.intent_h is not None and float(st_ho.intent_h.abs().max()) == 0.0
    assert st_ho.learned_pair_state is not None
    assert torch.equal(st_ho.learned_pair_state.pair_mem, st.learned_pair_state.pair_mem)
    assert float(st_ho.learned_pair_state.z_u.abs().max()) == 0.0

    # validate_for_config error checks
    bad_none = st.clone()
    bad_none.intent_h = None
    with pytest.raises(ValueError, match="intent_h is None"):
        bad_none.validate_for_config(cfg, batch=3, nc=8, nm=4)

    bad_ndim = st.clone()
    bad_ndim.intent_h = torch.zeros((3, cfg.d_int), dtype=torch.float32)
    with pytest.raises(ValueError, match="must be 3D"):
        bad_ndim.validate_for_config(cfg, batch=3, nc=8, nm=4)

    bad_dtype = st.clone()
    bad_dtype.intent_h = st.intent_h.to(torch.bfloat16)
    with pytest.raises(ValueError, match="must be torch.float32"):
        bad_dtype.validate_for_config(cfg, batch=3, nc=8, nm=4)

    bad_dim = st.clone()
    bad_dim.intent_h = torch.zeros((3, 4, cfg.d_int + 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="dim mismatch"):
        bad_dim.validate_for_config(cfg, batch=3, nc=8, nm=4)

    bad_nm = st.clone()
    bad_nm.intent_h = torch.zeros((3, 5, cfg.d_int), dtype=torch.float32)
    with pytest.raises(ValueError, match="MV dim mismatch"):
        bad_nm.validate_for_config(cfg, batch=3, nc=8, nm=4)

    # make_carry_grad_state includes intent_h and propagates finite nonzero carry gradients!
    pol.train()
    st_carry, carry_dict = st.make_carry_grad_state()
    assert "intent_h" in carry_dict
    assert st_carry.intent_h is carry_dict["intent_h"]
    assert carry_dict["intent_h"].requires_grad
    mu_c, ls_c, _ = pol.forward_sequence(_slice_obs_v2_span(obs_seq, 0, 4), prior, dt, init_state=st_carry)
    (mu_c.pow(2).mean() + ls_c.pow(2).mean()).backward()
    assert carry_dict["intent_h"].grad is not None
    assert torch.isfinite(carry_dict["intent_h"].grad).all()
    assert float(carry_dict["intent_h"].grad.norm()) > 0.0


# ==============================================================================
# 6. torch.compile(inference_only=True) Compatibility & Zero Graph Breaks
# ==============================================================================
def test_torch_compile_inference_only_with_intent_memory() -> None:
    """Verify `compile_modules(inference_only=True)` registers `intent_mem_step`, zero graph breaks, & parity."""
    torch._dynamo.reset()
    torch.manual_seed(4360)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        use_temporal_transformer=True,
        grad_ckpt=True,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
    )
    net_eager = M5Policy(cfg)
    net_comp = copy.deepcopy(net_eager).compile_modules(
        mode="default",
        dynamic=True,
        backend="aot_eager",
        inference_only=True,
    )
    assert net_comp._compile_inference_only is True
    assert "intent_mem_step" in net_comp._compiled_fns
    assert "fast_readout_trunk" in net_comp._compiled_fns
    assert "action_heads" in net_comp._compiled_fns

    # Varying (C, M) plant shapes: eval+no_grad compiled vs eager exact parity + train+grad_ckpt eager fallback
    for c, m in ((12, 5), (24, 10), (7, 3)):
        obs_seq, prior, dt = _make_rich_obs_v2_seq(2, 8, c, m, seed=4360 + c, n_dv=1)
        net_eager.eval()
        net_comp.eval()
        with torch.no_grad():
            ste, stc = None, None
            for ti in range(5):
                obs_t = _slice_obs_v2_step(obs_seq, ti)
                ae, le, ste = net_eager.step_act(obs_t, prior, dt, ste)
                ac, lc, stc = net_comp.step_act(obs_t, prior, dt, stc)
                assert float((ae - ac).abs().max()) < 1e-5
                assert float((le - lc).abs().max()) < 1e-5
                assert ste.intent_h is not None and stc.intent_h is not None
                assert float((ste.intent_h - stc.intent_h).abs().max()) < 1e-5

            ms_e, ls_e, sts_e = net_eager.forward_sequence(obs_seq, prior, dt)
            ms_c, ls_c, sts_c = net_comp.forward_sequence(obs_seq, prior, dt)
            assert float((ms_e - ms_c).abs().max()) < 1e-5
            assert float((ls_e - ls_c).abs().max()) < 1e-5
            assert sts_e.intent_h is not None and sts_c.intent_h is not None
            assert float((sts_e.intent_h - sts_c.intent_h).abs().max()) < 1e-5

        # Train + grad_ckpt=True falls back to eager cleanly with exact gradient parity
        net_eager.train()
        net_comp.train()
        net_eager.zero_grad(set_to_none=True)
        net_comp.zero_grad(set_to_none=True)
        mt_e, lt_e, _ = net_eager.forward_sequence(obs_seq, prior, dt)
        mt_c, lt_c, _ = net_comp.forward_sequence(obs_seq, prior, dt)
        assert torch.equal(mt_e.detach(), mt_c.detach())
        (mt_e.pow(2).mean() + lt_e.pow(2).mean()).backward()
        (mt_c.pow(2).mean() + lt_c.pow(2).mean()).backward()
        for p1, p2 in zip(net_eager.parameters(), net_comp.parameters()):
            if p1.grad is not None:
                assert p2.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)

    graph_breaks = dict(torch._dynamo.utils.counters["graph_break"])
    assert len(graph_breaks) == 0, f"IntentWorkingMemory compile graph breaks: {graph_breaks}"

    # Verify dispatch guard via call counter on intent_mem_step
    calls = {"intent_mem_step": 0}
    orig_step = net_comp.intent_mem.step  # type: ignore[union-attr]

    def _counted_step(*args: Any, **kwargs: Any) -> Any:
        calls["intent_mem_step"] += 1
        return orig_step(*args, **kwargs)

    net_comp._compiled_fns["intent_mem_step"] = _counted_step
    obs_seq, prior, dt = _make_rich_obs_v2_seq(2, 4, 8, 4, seed=4369, n_dv=1)
    net_comp.eval()
    with torch.no_grad():
        net_comp.step_act(_slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    assert calls["intent_mem_step"] == 1
    net_comp.train()
    net_comp.step_act(_slice_obs_v2_step(obs_seq, 0), prior, dt, None)
    assert calls["intent_mem_step"] == 1  # Eager fallback during training!


# ==============================================================================
# 7. Deploy Export, AIOM5PublicController & ControlV1Session Replay + Compat
# ==============================================================================
def test_deploy_export_controller_and_control_v1_replay_parity(tmp_path: Path) -> None:
    """Export -> reload -> bit-exact closed-loop replay in `AIOM5PublicController` & `ControlV1Session`."""
    torch.manual_seed(4370)
    cfg = M5Config(
        size="tiny",
        refresh=4,
        window=16,
        patch=4,
        temporal_mode="gated_linear",
        pair_mem_mode="learned_gated",
        use_intent_memory=True,
    )
    pol = M5Policy(cfg).eval()

    # 1. Export deploy actor checkpoint + verify zero forbidden keys
    ckpt_path = tmp_path / "m5_v43_intent_actor.pt"
    save_m5_deploy_checkpoint(ckpt_path, pol, step_idx=1, extra_meta={"pr": "v4.3-pr3-intent"})
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert M5Config.from_dict(raw["config"]) == cfg
    assert any(k.startswith("intent_mem.") for k in raw["state_dict"])
    forbidden_frags = ("critic", "value_head", "priv", "aux", "ema", "search", "oracle", "teacher", "price", "sysid")
    for k in raw["state_dict"]:
        for frag in forbidden_frags:
            assert frag not in k.lower(), f"Forbidden fragment {frag!r} in deploy key {k!r}"

    # Also verify M5TrainWrapper.export_deploy_state_dict keeps intent_mem & strips aux/critic
    wrapper = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
    clean_sd = export_deploy_state_dict(wrapper)
    assert set(clean_sd.keys()) == set(pol.state_dict().keys())

    # 2. Reload via load_m5_deploy_checkpoint & AIOM5PublicController.from_checkpoint
    reloaded_pol, meta = load_m5_deploy_checkpoint(ckpt_path, device="cpu")
    assert reloaded_pol.cfg.use_intent_memory is True
    assert meta["params"] == m5_model_size(cfg)

    ctl_loaded = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="physical")
    ctl_mem = AIOM5PublicController(pol, device="cpu", units="physical")
    ctl_norm = AIOM5PublicController.from_checkpoint(ckpt_path, device="cpu", units="normalized")
    assert ctl_loaded.PRIVILEGED is False
    assert _contains_forbidden_ref(ctl_loaded) is None

    batch = PR.build(2, seed=4371, dims=(12, 5, 2, 2), family="standard_v2", permute_slots=True)
    rr = PublicRunner(units="physical").run(batch, ctl_loaded, steps=12)
    assert rr.privileged is False and torch.isfinite(rr.unit_losses).all()

    # Bit-exact closed-loop replay parity (reloaded vs in-memory) + physical-vs-normalized parity!
    st_l = reset(batch, calm=True)
    st_m = reset(batch, calm=True)
    st_n = reset(batch, calm=True)
    ctl_loaded.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_mem.reset(batch.public_spec(units="physical", unpaired=False))
    ctl_norm.reset(batch.public_spec(units="normalized", unpaired=False))
    for k in range(12):
        obs_l = observe(batch, st_l, k, units="physical")
        obs_m = observe(batch, st_m, k, units="physical")
        obs_n = observe(batch, st_n, k, units="normalized")
        a_l = ctl_loaded.act(obs_l)
        a_m = ctl_mem.act(obs_m)
        a_n = ctl_norm.act(obs_n)
        assert torch.equal(a_l, a_m), f"tick={k}: reloaded vs in-memory action mismatch"
        assert float((a_l - a_n).abs().max()) < 1e-5, f"tick={k}: physical vs normalized mismatch"
        st_l, _ = step(batch, st_l, a_l, k, calm=True, unpermute=True)
        st_m, _ = step(batch, st_m, a_m, k, calm=True, unpermute=True)
        st_n, _ = step(batch, st_n, a_n, k, calm=True, unpermute=True)

    assert ctl_loaded._m5_state is not None and ctl_loaded._m5_state.intent_h is not None
    assert float(ctl_loaded._m5_state.intent_h.abs().max()) > 0.0

    # 3. ControlV1Session (_M5ControlV1PolicyBridge / M5ControlV1Adapter) closed-loop replay parity
    wo = compile_work_order(
        PR.build(1, seed=4372, dims=(8, 4, 1, 1), family="standard_v2", permute_slots=False),
        WorkOrderRecipe(
            wiring_modes=("mixed_direct_sp",),
            period_ticks_choices=(1, 2),
            delay_ticks_choices=(0, 1),
            in_flight_policies=("ordered_pipelined",),
            auth_event_prob=0.3,
            plan_steps=10,
        ),
        seed=4372,
    )
    bw = wo.batch
    stw = reset(bw, calm=True)
    obs0 = observe(bw, stw, 0, units="physical")
    pt = build_v1_point_table_from_wiring("intent_v1_test", bw, obs0, episode=0, units="physical")
    dt_s = float(pt["period_s"])

    adapter_loaded = M5ControlV1Adapter.from_checkpoint(pt, ckpt_path, device="cpu", decision_mode="shadow")
    session_mem = make_m5_control_v1_session(pt, pol, device="cpu", decision_mode="shadow")
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    prev_rcpt = None
    for k in range(10):
        ts_k = t0 + timedelta(seconds=k * dt_s)
        obs_k = observe(bw, stw, k, units="physical")
        evs = build_v1_events_from_wiring(
            bw, obs_k, stw, episode=0, ts=ts_k, dt_s=dt_s, prev_step_transport=prev_rcpt, units="physical"
        )
        adapter_loaded.ingest(evs)
        session_mem.ingest(evs)
        dec_l = adapter_loaded.suggest(ts_k, decision_id=f"d{k}")
        dec_m = session_mem.suggest(ts_k, decision_id=f"d{k}")
        assert dec_l["moves"] == dec_m["moves"], f"tick={k}: ControlV1 reloaded vs mem mismatch"
        assert dec_l == adapter_loaded.suggest(ts_k, decision_id=f"d{k}")  # same-tick idempotency

        # Step simulator using proposed moves
        spec_w = bw.public_spec(episode=0, units="physical", unpaired=False)
        a_cmd = torch.zeros((1, bw.nmv), dtype=torch.float32)
        for j, mname in enumerate(spec_w.mv_names):
            mv_entry = dec_l["moves"].get(mname)
            if mv_entry is not None and mv_entry.get("delta") is not None:
                slew_j = float(obs_k["mv_write_point_slew_nom"][0, j].item())
                if slew_j > 1e-12:
                    a_cmd[0, j] = max(-1.0, min(1.0, float(mv_entry["delta"]) / slew_j))
        stw, _ = step(bw, stw, a_cmd, k, calm=True, unpermute=True)
        prev_rcpt = extract_step_transport_receipt(bw, stw, episode=0)


def test_backward_compatibility_default_use_intent_memory_false() -> None:
    """Legacy `use_intent_memory=False` default & dicts without the flag remain 100% unchanged."""
    cfg_default = M5Config()
    assert cfg_default.use_intent_memory is False

    legacy_dict = {k: v for k, v in cfg_default.to_dict().items() if k != "use_intent_memory"}
    cfg_loaded = M5Config.from_dict(legacy_dict)
    assert cfg_loaded == cfg_default
    assert cfg_loaded.use_intent_memory is False

    torch.manual_seed(4380)
    pol = M5Policy(M5Config(size="tiny", refresh=4)).eval()
    assert pol.intent_mem is None
    assert not any("intent_mem" in k for k in pol.state_dict())

    st0 = pol.init_state(2, 8, 4)
    assert st0.intent_h is None
    st0.validate_for_config(pol.cfg, batch=2, nc=8, nm=4)

    obs_seq, prior, dt = _make_rich_obs_v2_seq(2, 12, 8, 4, seed=4381, n_dv=1)
    with torch.no_grad():
        mu_par, ls_par, st_par = pol.forward_sequence(obs_seq, prior, dt)
        st_s = None
        mus = []
        for ti in range(12):
            m_t, _, st_s = pol.step_act(_slice_obs_v2_step(obs_seq, ti), prior, dt, st_s)
            mus.append(m_t)
        mu_step = torch.stack(mus, dim=1)
    assert st_par.intent_h is None and st_s is not None and st_s.intent_h is None
    assert float((mu_par - mu_step).abs().max()) < 1e-5
