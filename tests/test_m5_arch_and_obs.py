"""Comprehensive verification suite for AIO M.5 Pure-Neural Architecture, ObsV2, and RL V5.

Covers all 7 verification gates:
  1. Zero-Formula & Zero-Leakage Constitutional Audit (AST + deploy export stripping)
  2. Observation V2 Stiffness, Frozen-Sensor, Actuator-Slip & Unit/Offset-Invariance Proof
  3. Scale Invariance Across 1x1, 12x5, 24x10, 48x20 & Zero Deadband Paralysis
  4. Excitation-Gated Persistent Pair Memory Proof (t=128..255 retention, delay=100 bin 14, integrating d2y)
  5. Step-vs-Sequence Chunked Replay Exact Parity (<1e-5 FP32), S_C x S_M Equivariance & Zero Per-Tick CPU Sync
  6. RL V5 Math, Gradient Stability & Blind 12x5 PRBS AuxSysID (>95% sign(K) in <50 AdamW steps)
  7. Parameter Budget & 48x20 Throughput/Backward Profile across tiny / small / medium / large
"""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from aio.m4.core_v5 import (
    LAG_BINS_V5,
    M5_SIZES,
    N_LAG_BINS,
    M5AuxSysIDHeads,
    M5Config,
    M5Policy,
    M5PrivilegedCritic,
    M5TrainWrapper,
    export_deploy_state_dict,
    lag_to_bin_index,
    m5_model_name,
    m5_model_size,
)
from aio.m4.obs_v2 import (
    CV_IDX,
    F_CV_V2,
    F_MV_V2,
    MV_IDX,
    OBS_CONTRACT_V2_VERSION,
    ObsV2Step,
    build_obs_v2_from_public_obs,
    build_obs_v2_step,
    slice_obs_v2_step,
    stack_obs_v2_steps,
    symlog,
)
from aio.m4.rl_v5 import (
    compute_separated_rloo_gae_advantages,
    compute_tail_preserving_cost,
    critic_huber_loss,
    gaussian_logp,
    ppo_dual_clip_ema_kl_loss,
    update_ema,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_random_obs_v2_seq(
    b: int,
    t_len: int,
    c: int,
    m: int,
    *,
    seed: int = 0,
    with_dv: bool = False,
    with_zone: bool = False,
    err_scale: float = 1.0,
) -> tuple[ObsV2Step, torch.Tensor, torch.Tensor]:
    """Generate a synthetic public `ObsV2Step` sequence `(B, T, ...)` with realistic ranges."""
    g = torch.Generator().manual_seed(seed)
    state = None
    steps: list[ObsV2Step] = []
    dt = torch.full((b,), 5.0)
    is_zone = torch.zeros((b, c))
    is_dv = torch.zeros((b, c))
    if with_zone and c >= 2:
        is_zone[:, 0] = 1.0
    if with_dv and c >= 4:
        is_dv[:, -2:] = 1.0
    elif with_dv and c >= 3:
        is_dv[:, -1] = 1.0

    cv_tol = torch.full((b, c), 0.25)
    cv_lo = torch.where(is_zone > 0.5, torch.full((b, c), -10.0), torch.full((b, c), -2.0))
    cv_hi = torch.where(is_zone > 0.5, torch.full((b, c), 10.0), torch.full((b, c), 2.0))
    cv_ref = torch.zeros((b, c))
    mv_lo = torch.full((b, m), -1.0)
    mv_hi = torch.full((b, m), 1.0)
    mv_slew = torch.full((b, m), 0.1)

    cv_val = torch.randn((b, c), generator=g) * err_scale
    mv_acc = torch.zeros((b, m))
    for _ in range(t_len):
        du = torch.randn((b, m), generator=g) * 0.05
        mv_acc = (mv_acc + du).clamp(-0.95, 0.95)
        cv_val = 0.85 * cv_val + torch.randn((b, c), generator=g) * (0.4 * err_scale)
        step, state = build_obs_v2_step(
            cv_val=cv_val,
            cv_ref=cv_ref,
            cv_lo=cv_lo,
            cv_hi=cv_hi,
            cv_tol=cv_tol,
            mv_acc=mv_acc,
            mv_lo=mv_lo,
            mv_hi=mv_hi,
            mv_slew=mv_slew,
            mv_req=(du / 0.1).clamp(-1.0, 1.0),
            mv_ach=mv_acc - 0.01 * torch.randn((b, m), generator=g),
            mv_ach_ok=torch.ones((b, m)),
            is_zone=is_zone,
            is_dv=is_dv,
            dt=dt,
            state=state,
            units="physical",
        )
        steps.append(step)

    # Unpaired prior (1, 0, 0) for controlled CVs, (0, 0, 1) for DVs
    active_ctrl = (1.0 - is_dv)[:, :, None].expand(b, c, m)
    prior = torch.stack((active_ctrl, torch.zeros((b, c, m)), 1.0 - active_ctrl), dim=-1)
    return stack_obs_v2_steps(steps, dim=1), prior, dt


# ==============================================================================
# 1. Zero-Formula & Zero-Leakage Constitutional Audit
# ==============================================================================
def test_constitutional_zero_formula_and_zero_leakage_audit() -> None:
    forbidden_imports = {
        "scipy",
        "cvxpy",
        "osqp",
        "quadprog",
        "ecos",
        "scs",
        "casadi",
    }
    forbidden_idents = {
        "ProcessBatch",
        "SimState",
        "ExternalPlantSpec",
        "work_order",
        "work_order_input",
        "linear_price",
        "cv_price",
        "mv_price",
    }

    for rel_path in ("aio/m4/obs_v2.py", "aio/m4/core_v5.py"):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_imports, f"Forbidden import {alias.name!r} in {rel_path}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                assert mod not in forbidden_imports, f"Forbidden import-from {node.module!r} in {rel_path}"
                for alias in node.names:
                    assert alias.name not in forbidden_idents, f"Forbidden symbol {alias.name!r} in {rel_path}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_idents, f"Forbidden identifier {node.id!r} in {rel_path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_idents, f"Forbidden attribute {node.attr!r} in {rel_path}"
            elif isinstance(node, ast.FunctionDef):
                arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
                for a_name in arg_names:
                    assert "price" not in a_name.lower(), f"Forbidden price arg {a_name!r} in {rel_path}:{node.name}"
                    assert "work_order" not in a_name.lower(), f"Forbidden work_order arg {a_name!r} in {rel_path}:{node.name}"

    # Verify M5TrainWrapper -> export_deploy_state_dict strips 100% of aux_heads and critic weights
    cfg = M5Config(size="tiny", refresh=4)
    bundle = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
    full_keys = list(bundle.state_dict().keys())
    assert any(k.startswith("aux_heads.") for k in full_keys)
    assert any(k.startswith("critic.") for k in full_keys)

    deploy_sd = export_deploy_state_dict(bundle)
    assert len(deploy_sd) > 0
    for k in deploy_sd:
        kl = k.lower()
        assert "aux_heads" not in kl and "critic" not in kl and "privileged" not in kl and "sysid" not in kl, (
            f"Leaked train-only key {k!r} in deploy state_dict!"
        )

    # Also verify compile-prefixed dict stripping and strict=True reload into standalone M5Policy
    compiled_sd = {f"_orig_mod.{k}": v for k, v in bundle.state_dict().items()}
    deploy_sd_2 = export_deploy_state_dict(compiled_sd)
    assert set(deploy_sd.keys()) == set(deploy_sd_2.keys())

    deploy_net = M5Policy(cfg)
    deploy_net.load_state_dict(deploy_sd, strict=True)
    assert not hasattr(deploy_net, "aux_heads")
    assert not hasattr(deploy_net, "critic")

    # Verify outputs match between bundle.policy and freshly loaded deploy_net
    obs_seq, prior, dt = _make_random_obs_v2_seq(2, 8, 4, 2, seed=7)
    bundle.eval()
    deploy_net.eval()
    with torch.no_grad():
        mu1, ls1, _ = bundle.policy.forward_sequence(obs_seq, prior, dt)
        mu2, ls2, _ = deploy_net.forward_sequence(obs_seq, prior, dt)
    assert torch.allclose(mu1, mu2, atol=1e-7)
    assert torch.allclose(ls1, ls2, atol=1e-7)


# ==============================================================================
# 2. Observation V2 Stiffness, Frozen-Sensor, Actuator-Slip & Unit-Invariance Proof
# ==============================================================================
def test_obs_v2_zone_stiffness_symlog_flat_slip_and_unit_invariance() -> None:
    assert OBS_CONTRACT_V2_VERSION == "aio.m5.obs_contract/v2"
    assert F_CV_V2 == len(CV_IDX)
    assert F_MV_V2 == len(MV_IDX)

    # Case A: Zone CV with 100x stiffness (zone_half = 100 * tol)
    #   CV0: zone CV strictly inside [lo, hi] (val = 40, lo = -100, hi = 100, tol = 1.0 -> stiff = 100x)
    #   CV1: zone CV violating hi by +70*tol (val = 170, lo = -100, hi = 100, tol = 1.0 -> stiff = 100x)
    #   CV2: setpoint CV with large error = 100*tol (no +-16 clamp!)
    b, c, m = 1, 3, 2
    cv_lo = torch.tensor([[-100.0, -100.0, -5.0]], dtype=torch.float64)
    cv_hi = torch.tensor([[100.0, 100.0, 5.0]], dtype=torch.float64)
    cv_tol = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
    cv_ref = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    cv_val = torch.tensor([[40.0, 170.0, -100.0]], dtype=torch.float64)
    is_zone = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64)

    mv_acc = torch.tensor([[0.2, -0.5]], dtype=torch.float64)
    mv_ach = torch.tensor([[0.0, -0.5]], dtype=torch.float64)  # MV0 slipping by +2 slew steps!
    mv_lo = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
    mv_hi = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    mv_slew = torch.tensor([[0.1, 0.1]], dtype=torch.float64)
    dt = torch.tensor([5.0], dtype=torch.float64)

    step, st = build_obs_v2_step(
        cv_val=cv_val,
        cv_ref=cv_ref,
        cv_lo=cv_lo,
        cv_hi=cv_hi,
        cv_tol=cv_tol,
        is_zone=is_zone,
        mv_acc=mv_acc,
        mv_ach=mv_ach,
        mv_ach_ok=torch.ones((b, m)),
        mv_lo=mv_lo,
        mv_hi=mv_hi,
        mv_slew=mv_slew,
        dt=dt,
        units="physical",
    )

    # 1. tol_norm is NEVER overwritten to 1.0 on zone CVs (1 / 100 = 0.01)!
    assert math.isclose(float(step.cv_feat[0, 0, CV_IDX["tol_norm"]]), 0.01, rel_tol=1e-5)
    assert math.isclose(float(step.cv_feat[0, 1, CV_IDX["tol_norm"]]), 0.01, rel_tol=1e-5)
    assert math.isclose(float(step.cv_feat[0, 2, CV_IDX["tol_norm"]]), 1.0, rel_tol=1e-5)

    # 2. log_stiff = log(100) / log(300) for zone CVs, 0.0 for setpoint CV
    expected_log_stiff = math.log(100.0) / math.log(300.0)
    assert math.isclose(float(step.log_stiff[0, 0]), expected_log_stiff, rel_tol=1e-5)
    assert math.isclose(float(step.log_stiff[0, 1]), expected_log_stiff, rel_tol=1e-5)
    assert float(step.log_stiff[0, 2]) == 0.0

    # 3. Zone CV strictly inside [lo, hi] has EXACT err_eff == 0.0 & y_in_zone == 1.0 (zero midpoint pull!)
    assert float(step.err_eff[0, 0]) == 0.0
    assert float(step.viol_lo[0, 0]) == 0.0
    assert float(step.viol_hi[0, 0]) == 0.0
    assert float(step.cv_feat[0, 0, CV_IDX["y_in_zone"]]) == 1.0

    # 4. Stiff zone CV violating hi by +70*tol screams symlog(70) = 4.26268 (NOT 0.54!)
    expected_v70 = math.log1p(70.0)
    assert math.isclose(float(step.viol_hi[0, 1]), expected_v70, rel_tol=1e-5)
    assert math.isclose(float(step.err_eff[0, 1]), -expected_v70, rel_tol=1e-5)
    assert float(step.cv_feat[0, 1, CV_IDX["y_in_zone"]]) == 0.0

    # 5. symlog stays finite and sensitive at err=100 (NO +-16 saturation!)
    assert math.isclose(float(step.err_eff[0, 2]), math.log1p(100.0), rel_tol=1e-5)
    assert float(symlog(torch.tensor(100.0))) > float(symlog(torch.tensor(50.0))) > float(symlog(torch.tensor(16.0)))

    # 6. Causal is_flat triggers cleanly on frozen sensor (0 on tick 0, ramps to 1.0 over 8 frozen ticks)
    assert float(step.is_flat[0, 0]) == 0.0
    st_f = st
    for k in range(1, 10):
        # Freeze CV0, keep CV1 & CV2 moving
        cv_val_k = torch.tensor([[40.0, 170.0 + 0.5 * k, -100.0 + 1.0 * k]], dtype=torch.float64)
        step_k, st_f = build_obs_v2_step(
            cv_val=cv_val_k,
            cv_ref=cv_ref,
            cv_lo=cv_lo,
            cv_hi=cv_hi,
            cv_tol=cv_tol,
            is_zone=is_zone,
            mv_acc=mv_acc,
            mv_ach=mv_ach,
            mv_ach_ok=torch.ones((b, m)),
            mv_lo=mv_lo,
            mv_hi=mv_hi,
            mv_slew=mv_slew,
            dt=dt,
            state=st_f,
            units="physical",
        )
        expected_flat = min(1.0, k / 8.0)
        assert math.isclose(float(step_k.is_flat[0, 0]), expected_flat, abs_tol=1e-6)
        assert float(step_k.is_flat[0, 1]) == 0.0
        assert float(step_k.is_flat[0, 2]) == 0.0
    # Unfreeze CV0 -> is_flat drops immediately back to 0.0
    step_unfreeze, _ = build_obs_v2_step(
        cv_val=torch.tensor([[41.0, 175.0, -90.0]], dtype=torch.float64),
        cv_ref=cv_ref,
        cv_lo=cv_lo,
        cv_hi=cv_hi,
        cv_tol=cv_tol,
        is_zone=is_zone,
        mv_acc=mv_acc,
        mv_ach=mv_ach,
        mv_ach_ok=torch.ones((b, m)),
        mv_lo=mv_lo,
        mv_hi=mv_hi,
        mv_slew=mv_slew,
        dt=dt,
        state=st_f,
        units="physical",
    )
    assert float(step_unfreeze.is_flat[0, 0]) == 0.0

    # 7. Causal act_slip detects stuck/lagging MV0 vs healthy MV1
    assert float(step_k.mv_feat[0, 0, MV_IDX["act_slip"]]) > 0.9  # approaches symlog(2.0) = 1.0986
    assert abs(float(step_k.mv_feat[0, 1, MV_IDX["act_slip"]])) < 1e-6

    # 8. Exact Unit-Scale & Offset Invariance across norm / m3/h / K / kPa rescalings (< 1e-6!)
    # Compare base normalized trajectory vs affine-rescaled physical units (scale=37.5, offset=+423.15 K for CV;
    # scale=240.0, offset=+1200.0 m3/h for MV) over 12 ticks including setpoint changes and frozen tick.
    cv_scales = torch.tensor([[1.0, 37.5, 101.325]], dtype=torch.float64)
    cv_offsets = torch.tensor([[0.0, 423.15, 1500.0]], dtype=torch.float64)
    mv_scales = torch.tensor([[240.0, 12.5]], dtype=torch.float64)
    mv_offsets = torch.tensor([[1200.0, 50.0]], dtype=torch.float64)

    st_norm = None
    st_phys = None
    g = torch.Generator().manual_seed(123)
    y_base = torch.tensor([[20.0, 115.0, -3.0]], dtype=torch.float64)
    u_base = torch.tensor([[0.1, -0.3]], dtype=torch.float64)
    max_cv_diff = 0.0
    max_mv_diff = 0.0
    for ti in range(12):
        dy = torch.randn((1, 3), generator=g, dtype=torch.float64) * 2.0
        if ti in (5, 6, 7):
            dy[0, 0] = 0.0  # test invariance of is_flat threshold too!
        y_base = y_base + dy
        du = torch.randn((1, 2), generator=g, dtype=torch.float64) * 0.04
        u_base = (u_base + du).clamp(-0.9, 0.9)
        u_ach_base = u_base - torch.tensor([[0.05, 0.0]], dtype=torch.float64)
        age_steps = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float64)

        # Normalized units (age in steps)
        s_n, st_norm = build_obs_v2_step(
            cv_val=y_base,
            cv_ref=cv_ref,
            cv_lo=cv_lo,
            cv_hi=cv_hi,
            cv_tol=cv_tol,
            cv_age=age_steps,
            is_zone=is_zone,
            mv_acc=u_base,
            mv_ach=u_ach_base,
            mv_ach_ok=torch.ones((1, 2)),
            mv_lo=mv_lo,
            mv_hi=mv_hi,
            mv_slew=mv_slew,
            mv_req=(du / mv_slew).clamp(-1.0, 1.0),
            dt=dt,
            state=st_norm,
            units="normalized",
        )
        # Physical engineering units (age in seconds = age_steps * dt)
        s_p, st_phys = build_obs_v2_step(
            cv_val=y_base * cv_scales + cv_offsets,
            cv_ref=cv_ref * cv_scales + cv_offsets,
            cv_lo=cv_lo * cv_scales + cv_offsets,
            cv_hi=cv_hi * cv_scales + cv_offsets,
            cv_tol=cv_tol * cv_scales,
            cv_age=age_steps * dt[:, None],
            is_zone=is_zone,
            mv_acc=u_base * mv_scales + mv_offsets,
            mv_ach=u_ach_base * mv_scales + mv_offsets,
            mv_ach_ok=torch.ones((1, 2)),
            mv_lo=mv_lo * mv_scales + mv_offsets,
            mv_hi=mv_hi * mv_scales + mv_offsets,
            mv_slew=mv_slew * mv_scales,
            mv_req=(du / mv_slew).clamp(-1.0, 1.0),
            dt=dt,
            state=st_phys,
            units="physical",
        )
        max_cv_diff = max(max_cv_diff, float((s_n.cv_feat - s_p.cv_feat).abs().max()))
        max_mv_diff = max(max_mv_diff, float((s_n.mv_feat - s_p.mv_feat).abs().max()))

    assert max_cv_diff < 1e-6, f"CV unit-invariance violated: max_diff={max_cv_diff}"
    assert max_mv_diff < 1e-6, f"MV unit-invariance violated: max_diff={max_mv_diff}"

    # Verify public Hflash Obs dict adapter runs cleanly without errors
    pub_obs = dict(
        cv_value=y_base[0],
        cv_prev=y_base[0],
        cv_target=cv_ref[0],
        cv_prev_target=cv_ref[0],
        cv_lo=cv_lo[0],
        cv_hi=cv_hi[0],
        cv_band=torch.tensor([100.0, 100.0, 1.0], dtype=torch.float64),
        cv_tol=cv_tol[0],
        cv_mask=torch.ones(3),
        cv_is_zone=is_zone[0],
        cv_is_dv=torch.zeros(3),
        cv_known=torch.ones(3),
        cv_age=torch.zeros(3),
        cv_priority=torch.ones(3),
        mv_pos=u_base[0],
        mv_prev_pos=u_base[0],
        mv_lo=mv_lo[0],
        mv_hi=mv_hi[0],
        mv_slew=mv_slew[0],
        mv_slew_nom=mv_slew[0],
        mv_mask=torch.ones(2),
        dt=dt[0],
    )
    pub_step, _ = build_obs_v2_from_public_obs(pub_obs, units="physical")
    assert pub_step.cv_feat.shape == (1, 3, F_CV_V2)
    assert pub_step.mv_feat.shape == (1, 2, F_MV_V2)


# ==============================================================================
# 3. Scale Invariance Across 1x1, 12x5, 24x10, 48x20 & Zero Deadband Paralysis
# ==============================================================================
def test_scale_invariance_1x1_to_48x20_and_no_deadband_paralysis() -> None:
    torch.manual_seed(42)
    cfg = M5Config(size="tiny", refresh=4)
    assert cfg.deadband == 0.0, "M.5 default deadband must be 0.0 (no 0.10 paralysis!)"
    net = M5Policy(cfg).eval()

    dims = [(1, 1), (12, 5), (24, 10), (48, 20)]
    rms_by_dim: dict[tuple[int, int], float] = {}
    nonzero_frac: dict[tuple[int, int], float] = {}

    with torch.no_grad():
        for c, m in dims:
            obs_seq, prior, dt = _make_random_obs_v2_seq(4, 12, c, m, seed=100 + c, with_zone=True, err_scale=1.5)
            mu_seq, log_std_seq, _ = net.forward_sequence(obs_seq, prior, dt)
            std_seq = torch.exp(log_std_seq)
            assert torch.isfinite(mu_seq).all()
            assert (std_seq >= cfg.sigma_min - 1e-6).all() and (std_seq <= cfg.sigma_max + 1e-6).all()
            rms_by_dim[(c, m)] = float(mu_seq.pow(2).mean().sqrt())
            nonzero_frac[(c, m)] = float((mu_seq.abs() > 1e-4).float().mean())

    base_rms = rms_by_dim[(1, 1)]
    assert base_rms > 1e-3, f"Initial action RMS too small: {base_rms}"
    for dim, rms in rms_by_dim.items():
        ratio = rms / base_rms
        assert 0.6 <= ratio <= 1.6, (
            f"Scale invariance failed at {dim}: rms={rms:.4f}, base_1x1={base_rms:.4f}, ratio={ratio:.3f}"
        )
        # Zero deadband=0.10 paralysis: practically 100% of active MVs respond smoothly
        assert nonzero_frac[dim] > 0.95, f"Deadband paralysis detected at {dim}: nonzero_frac={nonzero_frac[dim]:.3f}"


# ==============================================================================
# 4. Excitation-Gated Persistent Pair Memory Proof (Fixes t=128..255 Amnesia!)
# ==============================================================================
def test_excitation_gated_persistent_pair_memory_long_delay_and_integrating() -> None:
    cfg = M5Config(size="tiny", refresh=16, use_temporal_transformer=False)
    net = M5Policy(cfg).eval()

    # ---- Subtest 4A: 40 ticks PRBS -> 256 ticks quiet closed-loop control (ZERO t=128..255 amnesia!) ----
    b, c, m = 2, 6, 3
    g = torch.Generator().manual_seed(2026)
    true_k = torch.tensor(
        [
            [+1.2, -0.8, 0.0],
            [-1.0, +0.9, +0.5],
            [0.0, -1.1, +1.0],
            [+0.7, 0.0, -0.9],
            [-0.8, +1.3, 0.0],
            [+0.6, -0.7, +1.1],
        ],
        dtype=torch.float32,
    )
    true_k_b = true_k[None].expand(b, c, m)
    delay = 3  # lag 3 -> bin index 2
    delay_bin = lag_to_bin_index(delay)
    assert delay_bin == 2

    du_hist = torch.zeros((b, 350, m))
    # 40 ticks of strong PRBS excitation (+-1.0)
    du_hist[:, :40] = (torch.randint(0, 2, (b, 40, m), generator=g).float() * 2.0 - 1.0) * 0.8
    # Followed by 256 ticks of quiet closed-loop control (tiny reverse-correlated trim |du| ~ 0.02!)
    du_hist[:, 40:296] = torch.randn((b, 256, m), generator=g) * 0.015

    prior = torch.zeros((b, c, m, 3))
    prior[..., 0] = 1.0
    dt = torch.full((b,), 5.0)
    cv_lo = torch.full((b, c), -20.0)
    cv_hi = torch.full((b, c), 20.0)
    cv_tol = torch.ones((b, c))
    cv_ref = torch.zeros((b, c))
    mv_lo = torch.full((b, m), -10.0)
    mv_hi = torch.full((b, m), 10.0)
    mv_slew = torch.ones((b, m))

    obs_state = None
    m5_state = net.init_state(b, c, m)
    y = torch.zeros((b, c))
    u = torch.zeros((b, m))
    corr_at_48 = None

    with torch.no_grad():
        for ti in range(296):
            du_t = du_hist[:, ti]
            u = u + du_t
            du_lag = du_hist[:, ti - delay] if ti >= delay else torch.zeros((b, m))
            # During quiet phase (ti >= 45), add small reverse disturbance correlated with quiet trim
            if ti >= 45:
                dy_t = torch.einsum("bcm,bm->bc", true_k_b, du_lag) - 0.03 * torch.randn((b, c), generator=g)
            else:
                dy_t = torch.einsum("bcm,bm->bc", true_k_b, du_lag)
            y = y + dy_t
            step, obs_state = build_obs_v2_step(
                cv_val=y,
                cv_ref=cv_ref,
                cv_lo=cv_lo,
                cv_hi=cv_hi,
                cv_tol=cv_tol,
                mv_acc=u,
                mv_lo=mv_lo,
                mv_hi=mv_hi,
                mv_slew=mv_slew,
                dt=dt,
                state=obs_state,
                units="physical",
            )
            _, _, m5_state = net.step_act(step, prior, dt, m5_state)
            if ti == 48:
                corr_at_48 = m5_state.normalized_pair_excit_corr()[:, :, :, 0, delay_bin].clone()

    assert corr_at_48 is not None
    corr_at_295 = m5_state.normalized_pair_excit_corr()[:, :, :, 0, delay_bin]
    cos_sim = float(F.cosine_similarity(corr_at_48.flatten(), corr_at_295.flatten(), dim=0))
    coupled_mask = true_k_b.abs() > 0.1
    sign_acc_48 = float((corr_at_48[coupled_mask].sign() == true_k_b[coupled_mask].sign()).float().mean())
    sign_acc_295 = float((corr_at_295[coupled_mask].sign() == true_k_b[coupled_mask].sign()).float().mean())
    assert cos_sim > 0.95, f"Excitation-gated pair memory decayed! cos_sim={cos_sim:.4f}"
    assert sign_acc_48 == 1.0 and sign_acc_295 == 1.0, (
        f"Sign accuracy degraded: t=48 -> {sign_acc_48:.3f}, t=295 -> {sign_acc_295:.3f}"
    )

    # ---- Subtest 4B: Long Dead-Time Detection (delay=100 -> 1-indexed bin 14 / 0-indexed bin 13: 85..106) ----
    delay_long = 100
    bin_100 = lag_to_bin_index(delay_long)
    assert bin_100 == 13 and LAG_BINS_V5[bin_100] == (85, 106)

    b2, c2, m2 = 1, 2, 2
    k_long = torch.tensor([[[+1.5, 0.0], [0.0, -1.5]]])
    # Realistic industrial FOPDT with dead_time=100, tau=6 ticks, coherent 4-tick PRBS excitation
    t_long = 220
    du_blocks = (torch.randint(0, 2, (b2, t_long // 4, m2), generator=g).float() * 2.0 - 1.0) * 0.9
    du_long = torch.zeros((b2, t_long, m2))
    du_long[:, ::4] = du_blocks
    prior2 = torch.zeros((b2, c2, m2, 3))
    prior2[..., 0] = 1.0
    obs_st2 = None
    m5_st2 = net.init_state(b2, c2, m2)
    y2 = torch.zeros((b2, c2))
    u2 = torch.zeros((b2, m2))
    u2_hist = torch.zeros((b2, t_long, m2))
    alpha_fopdt = math.exp(-1.0 / 6.0)
    with torch.no_grad():
        for ti in range(t_long):
            u2 = u2 + du_long[:, ti]
            u2_hist[:, ti] = u2
            u_del = u2_hist[:, ti - delay_long] if ti >= delay_long else torch.zeros((b2, m2))
            y2 = alpha_fopdt * y2 + (1.0 - alpha_fopdt) * torch.einsum("bcm,bm->bc", k_long, u_del)
            st2, obs_st2 = build_obs_v2_step(
                cv_val=y2,
                cv_ref=torch.zeros((b2, c2)),
                cv_lo=torch.full((b2, c2), -50.0),
                cv_hi=torch.full((b2, c2), 50.0),
                cv_tol=torch.ones((b2, c2)),
                mv_acc=u2,
                mv_lo=torch.full((b2, m2), -50.0),
                mv_hi=torch.full((b2, m2), 50.0),
                mv_slew=torch.ones((b2, m2)),
                dt=torch.tensor([5.0]),
                state=obs_st2,
                units="physical",
            )
            _, _, m5_st2 = net.step_act(st2, prior2, torch.tensor([5.0]), m5_st2)

    corr_long = m5_st2.normalized_pair_excit_corr()[0, :, :, 0, :]  # (C=2, M=2, 15)
    assert int(corr_long[0, 0].abs().argmax()) == bin_100
    assert int(corr_long[1, 1].abs().argmax()) == bin_100
    assert float(corr_long[0, 0, bin_100]) > 0.35
    assert float(corr_long[1, 1, bin_100]) < -0.35

    # ---- Subtest 4C: Integrating Plant (dy_t = K_I * u_{t-d}) with Bipolar Pulses -> d2y Channel Clean! ----
    # On an integrating plant, a bipolar MV pulse (du = +1 at t, du = -1 at t+1) yields d2y_t = K_I * du_{t-d}
    # with EXACT positive sign in the d2y correlation channel (channel index 1), zero sign inversion!
    delay_int = 2
    bin_int = lag_to_bin_index(delay_int)
    k_int = torch.tensor([[[+1.0, -1.0]]])  # (1, C=1, M=2)
    du_int = torch.zeros((1, 60, 2))
    # Bipolar pulse pairs separated in time
    for t_p in (4, 14, 24, 34, 44):
        du_int[0, t_p, 0] = +0.9
        du_int[0, t_p + 1, 0] = -0.9
        du_int[0, t_p + 5, 1] = +0.9
        du_int[0, t_p + 6, 1] = -0.9

    prior3 = torch.zeros((1, 1, 2, 3))
    prior3[..., 0] = 1.0
    obs_st3 = None
    m5_st3 = net.init_state(1, 1, 2)
    y3 = torch.zeros((1, 1))
    u3 = torch.zeros((1, 2))
    u3_hist = torch.zeros((1, 60, 2))
    with torch.no_grad():
        for ti in range(60):
            u3 = u3 + du_int[:, ti]
            u3_hist[:, ti] = u3
            u_lag = u3_hist[:, ti - delay_int] if ti >= delay_int else torch.zeros((1, 2))
            # Integrating process: y_{t} = y_{t-1} + K_I * u_{t-d} -> d2y_t = K_I * du_{t-d}
            y3 = y3 + torch.einsum("bcm,bm->bc", k_int, u_lag)
            st3, obs_st3 = build_obs_v2_step(
                cv_val=y3,
                cv_ref=torch.zeros((1, 1)),
                cv_lo=torch.full((1, 1), -50.0),
                cv_hi=torch.full((1, 1), 50.0),
                cv_tol=torch.ones((1, 1)),
                mv_acc=u3,
                mv_lo=torch.full((1, 2), -50.0),
                mv_hi=torch.full((1, 2), 50.0),
                mv_slew=torch.ones((1, 2)),
                dt=torch.tensor([5.0]),
                state=obs_st3,
                units="physical",
            )
            _, _, m5_st3 = net.step_act(st3, prior3, torch.tensor([5.0]), m5_st3)

    corr_d2y = m5_st3.normalized_pair_excit_corr()[0, 0, :, 1, bin_int]  # (M=2,)
    assert float(corr_d2y[0]) > 0.35, f"Integrating +1 edge not cleanly detected in d2y: {float(corr_d2y[0]):.4f}"
    assert float(corr_d2y[1]) < -0.35, f"Integrating -1 edge not cleanly detected in d2y: {float(corr_d2y[1]):.4f}"


# ==============================================================================
# 5. Step-vs-Sequence Exact Parity (<1e-5), S_C x S_M Equivariance & Zero CPU Sync
# ==============================================================================
@pytest.mark.parametrize("shape", [(12, 5), (48, 20)])
def test_step_vs_sequence_exact_parity_and_zero_cpu_sync(
    shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    c, m = shape
    b, t_len = 2, 64
    torch.manual_seed(77)
    cfg = M5Config(size="tiny", refresh=8, window=32, patch=8, use_temporal_transformer=True)
    net = M5Policy(cfg).eval()

    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=99 + c, with_dv=True, with_zone=True)

    # First run 11 warmup ticks so init_state is non-trivial AND mid-refresh (tick=11, 11 % 8 != 0)!
    warmup_seq, _, _ = _make_random_obs_v2_seq(b, 11, c, m, seed=55 + c, with_dv=True, with_zone=True)
    with torch.no_grad():
        _, _, warm_state = net.forward_sequence(warmup_seq, prior, dt)

        # Sequence forward over all 64 ticks from mid-refresh warm_state
        mu_seq, ls_seq, end_seq = net.forward_sequence(obs_seq, prior, dt, init_state=warm_state.clone())

        # Step-by-step online rollout over all 64 ticks from exact same warm_state
        st = warm_state.clone()
        mu_steps: list[torch.Tensor] = []
        ls_steps: list[torch.Tensor] = []
        for ti in range(t_len):
            mu_t, ls_t, st = net.step_act(slice_obs_v2_step(obs_seq, ti), prior, dt, st)
            mu_steps.append(mu_t)
            ls_steps.append(ls_t)
        mu_step_all = torch.stack(mu_steps, dim=1)
        ls_step_all = torch.stack(ls_steps, dim=1)

    max_mu_err = float((mu_seq - mu_step_all).abs().max())
    max_ls_err = float((ls_seq - ls_step_all).abs().max())
    max_edge_err = float((end_seq.cached_edge - st.cached_edge).abs().max())
    max_pair_err = float((end_seq.pair_excit - st.pair_excit).abs().max())
    max_gru_err = float((end_seq.gru_h - st.gru_h).abs().max())

    assert max_mu_err < 1e-5, f"step vs seq mu mismatch on {shape}: {max_mu_err:.2e}"
    assert max_ls_err < 1e-5, f"step vs seq log_std mismatch on {shape}: {max_ls_err:.2e}"
    assert max_edge_err < 1e-5, f"step vs seq edge mismatch on {shape}: {max_edge_err:.2e}"
    assert max_pair_err < 1e-5, f"step vs seq pair_excit mismatch on {shape}: {max_pair_err:.2e}"
    assert max_gru_err < 1e-5, f"step vs seq gru_h mismatch on {shape}: {max_gru_err:.2e}"

    # Zero per-tick CPU sync proof: monkeypatch .item / .cpu / .tolist during build_obs_v2_step & step_act!
    if shape == (12, 5):
        sync_calls = {"count": 0}

        def _forbid(self, *args, **kwargs):
            sync_calls["count"] += 1
            raise AssertionError("Host CPU sync (.item/.cpu/.tolist) is FORBIDDEN in obs_v2 / step_act!")

        step_in = slice_obs_v2_step(obs_seq, 0)
        st_sync = warm_state.clone()
        st_obs = None
        cv_v = torch.randn((b, c))
        cv_r = torch.zeros((b, c))
        cv_lo = torch.full((b, c), -5.0)
        cv_hi = torch.full((b, c), 5.0)
        cv_tol = torch.ones((b, c))
        mv_a = torch.zeros((b, m))
        mv_lo = torch.full((b, m), -1.0)
        mv_hi = torch.full((b, m), 1.0)
        mv_sl = torch.full((b, m), 0.1)

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid)
            mp.setattr(torch.Tensor, "cpu", _forbid)
            mp.setattr(torch.Tensor, "tolist", _forbid)
            with torch.no_grad():
                step_out, st_obs = build_obs_v2_step(
                    cv_val=cv_v,
                    cv_ref=cv_r,
                    cv_lo=cv_lo,
                    cv_hi=cv_hi,
                    cv_tol=cv_tol,
                    mv_acc=mv_a,
                    mv_lo=mv_lo,
                    mv_hi=mv_hi,
                    mv_slew=mv_sl,
                    dt=dt,
                    state=st_obs,
                )
                _, _, st_sync = net.step_act(step_out, prior, dt, st_sync)
                # Also trigger a refresh tick cleanly with zero host sync!
                st_sync.tick = 0
                _, _, _ = net.step_act(step_in, prior, dt, st_sync)
        assert sync_calls["count"] == 0


def test_exact_sc_x_sm_permutation_equivariance() -> None:
    torch.manual_seed(11)
    cfg = M5Config(size="tiny", refresh=4, window=16, patch=4)
    net = M5Policy(cfg).eval()

    b, t_len, c, m = 2, 12, 8, 4
    obs_seq, prior, dt = _make_random_obs_v2_seq(b, t_len, c, m, seed=31, with_dv=True, with_zone=True)
    perm_c = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4])
    perm_m = torch.tensor([2, 0, 3, 1])

    obs_perm = ObsV2Step(
        cv_feat=obs_seq.cv_feat[:, :, perm_c],
        mv_feat=obs_seq.mv_feat[:, :, perm_m],
        dy_innov=obs_seq.dy_innov[:, :, perm_c],
        d2y_innov=obs_seq.d2y_innov[:, :, perm_c],
        du_innov=obs_seq.du_innov[:, :, perm_m],
        cv_mask=obs_seq.cv_mask[:, :, perm_c],
        mv_mask=obs_seq.mv_mask[:, :, perm_m],
        is_dv=obs_seq.is_dv[:, :, perm_c],
        is_flat=obs_seq.is_flat[:, :, perm_c],
        err_eff=obs_seq.err_eff[:, :, perm_c],
        viol_lo=obs_seq.viol_lo[:, :, perm_c],
        viol_hi=obs_seq.viol_hi[:, :, perm_c],
        log_stiff=obs_seq.log_stiff[:, :, perm_c],
        cv_weight=obs_seq.cv_weight[:, :, perm_c],
        mv_auth=obs_seq.mv_auth[:, :, perm_m],
    )
    prior_perm = prior[:, perm_c][:, :, perm_m]

    with torch.no_grad():
        mu1, ls1, _ = net.forward_sequence(obs_seq, prior, dt)
        mu2, ls2, _ = net.forward_sequence(obs_perm, prior_perm, dt)

    assert torch.allclose(mu1[:, :, perm_m], mu2, atol=1e-5)
    assert torch.allclose(ls1[:, :, perm_m], ls2, atol=1e-5)


# ==============================================================================
# 6. RL V5 Math, Gradient Stability & Blind 12x5 PRBS AuxSysID (>95% sign(K) <50 steps)
# ==============================================================================
def test_rl_v5_tail_cost_separated_advantages_and_ppo_ema_kl() -> None:
    # 6A. Tail-preserving cost gradient vs bounded_lex across high-cost tail
    x40 = torch.tensor(40.0, requires_grad=True)
    c_log = compute_tail_preserving_cost(x40, scale=2.0)
    (g_log40,) = torch.autograd.grad(c_log, x40)

    x0 = torch.tensor(1e-6, requires_grad=True)
    (g_log0,) = torch.autograd.grad(compute_tail_preserving_cost(x0, scale=2.0), x0)

    def _bounded_lex(x: torch.Tensor, bmax: float) -> torch.Tensor:
        return (bmax * x) / (bmax + x)

    (g_lex4_40,) = torch.autograd.grad(_bounded_lex(x40, 4.0), x40)
    (g_lex4_0,) = torch.autograd.grad(_bounded_lex(x0, 4.0), x0)
    (g_lex2_40,) = torch.autograd.grad(_bounded_lex(x40, 2.0), x40)
    (g_lex2_0,) = torch.autograd.grad(_bounded_lex(x0, 2.0), x0)

    # Exact calculus checks:
    #   d/dx log1p(x/2) at 40 = 1/42 vs d/dx [4x/(4+x)] at 40 = 1/121 -> raw 2.88x, origin-norm 5.76x
    #   vs M.4 default bounded_lex(2.0) at 40 = 1/441 -> raw 10.5x, origin-norm 21.0x (>15x!)
    #   and at x=120 vs bounded_lex(4.0): origin-norm = 15.75x (>15x!)
    assert math.isclose(float(g_log40), 1.0 / 42.0, rel_tol=1e-6)
    rel_ratio_b4_x40 = float((g_log40 / g_log0) / (g_lex4_40 / g_lex4_0))
    rel_ratio_b2_x40 = float((g_log40 / g_log0) / (g_lex2_40 / g_lex2_0))
    assert math.isclose(rel_ratio_b4_x40, 121.0 / 21.0, rel_tol=1e-4)
    assert rel_ratio_b2_x40 > 15.0  # 21.0x!

    x120 = torch.tensor(120.0, requires_grad=True)
    (g_log120,) = torch.autograd.grad(compute_tail_preserving_cost(x120, scale=2.0), x120)
    (g_lex4_120,) = torch.autograd.grad(_bounded_lex(x120, 4.0), x120)
    rel_ratio_b4_x120 = float((g_log120 / g_log0) / (g_lex4_120 / g_lex4_0))
    assert rel_ratio_b4_x120 > 15.0  # 15.75x!

    # 6B. Separated survival advantage stays strictly in [-2, +2] even on T=320 trips (NEVER -1536!)
    b, g_forks, t_len = 8, 4, 320
    ng = b * g_forks
    gen = torch.Generator().manual_seed(55)
    raw_op = torch.rand((ng, t_len), generator=gen) * 20.0
    events = torch.zeros((ng, t_len))
    active = torch.ones((ng, t_len))
    # Force half the forks to trip at t=100 (T=320 long horizon!)
    for bi in range(b):
        for gi in range(g_forks):
            idx = bi * g_forks + gi
            if gi == 0:
                events[idx, 100] = 1.0
                active[idx, 101:] = 0.0

    values = torch.randn((ng, t_len), generator=gen) * 0.5
    adv_out = compute_separated_rloo_gae_advantages(
        raw_op=raw_op,
        events=events,
        active_mask=active,
        groups=g_forks,
        values=values,
        gamma=0.992,
        gae_lambda=0.95,
        tail_mask_steps=64,
        cvar_weight=1.0,
        cvar_frac=0.25,
    )
    assert float(adv_out["adv_surv"].min()) >= -2.0 - 1e-6
    assert float(adv_out["adv_surv"].max()) <= 2.0 + 1e-6
    assert float(adv_out["adv"].min()) >= -3.0 - 1e-6
    assert float(adv_out["adv"].max()) <= 3.0 + 1e-6
    assert 0.8 <= float(adv_out["adv_rms"]) <= 1.15
    # Verify tail mask zeroed final 64 ticks cleanly
    assert float(adv_out["adv"][:, -64:].abs().max()) == 0.0
    # Verify worst-25% CVaR unit weights upweighted top-25% units and kept mean == 1.0
    uw = adv_out["unit_weights"][:, 0]
    assert math.isclose(float(uw.mean()), 1.0, abs_tol=1e-5)
    assert float(uw.max()) > float(uw.min())

    # 6C. End-to-end PPO dual-clip + KL-to-EMA + GAE + AuxSysID finite non-zero gradients across all params
    torch.manual_seed(17)
    cfg = M5Config(size="tiny", refresh=4, window=16, patch=4)
    bundle = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
    ema_policy = copy.deepcopy(bundle.policy).eval()

    obs_seq, prior, dt = _make_random_obs_v2_seq(4, 16, 6, 3, seed=404, with_dv=True, with_zone=True)
    with torch.no_grad():
        old_mu, old_ls, _ = bundle.policy.forward_sequence(obs_seq, prior, dt)
        ema_mu, ema_ls, _ = ema_policy.forward_sequence(obs_seq, prior, dt)
        old_std = torch.exp(old_ls)
        ema_std = torch.exp(ema_ls)
        actions = old_mu + old_std * torch.randn_like(old_mu)
        old_logp = gaussian_logp(actions, old_mu, old_std)

    mu, ls, _, feats = bundle.policy.forward_sequence(obs_seq, prior, dt, return_features=True)
    std = torch.exp(ls)
    logp = gaussian_logp(actions, mu, std)

    priv_sum = torch.randn((4, 16, 16))
    assert bundle.critic is not None
    v_pred = bundle.critic(feats["cv_feat"], feats["mv_feat"], priv_sum, cv_mask=obs_seq.cv_mask, mv_mask=obs_seq.mv_mask)
    adv_res = compute_separated_rloo_gae_advantages(
        raw_op=torch.rand((4, 16)) * 5.0,
        events=torch.zeros((4, 16)),
        active_mask=torch.ones((4, 16)),
        groups=2,
        values=v_pred.detach(),
        tail_mask_steps=0,
    )
    val_loss = critic_huber_loss(v_pred, adv_res["value_targets"], mask=adv_res["valid_mask"])

    aux_preds = bundle.aux_heads(feats["edge_feat"], feats["cv_feat"], feats["mv_feat"])
    aux_targets = dict(
        sign_k=torch.randint(0, 2, (4, 16, 6, 3)).float() * 2.0 - 1.0,
        log_abs_k=torch.zeros((4, 16, 6, 3)),
        dead_bin=torch.randint(0, N_LAG_BINS, (4, 16, 6, 3)),
        is_coupled=torch.ones((4, 16, 6, 3)),
        is_rhp=torch.zeros((4, 16, 6, 3)),
        is_frozen=torch.zeros((4, 16, 6)),
        is_integrating=torch.zeros((4, 16, 6)),
        is_stuck=torch.zeros((4, 16, 3)),
    )
    aux_out = bundle.aux_heads.compute_loss(aux_preds, aux_targets)

    loss_dict = ppo_dual_clip_ema_kl_loss(
        logp=logp,
        old_logp=old_logp,
        adv=adv_res["adv"],
        mu=mu,
        std=std,
        ema_mu=ema_mu,
        ema_std=ema_std,
        mask=obs_seq.mv_mask,
        aux_loss=aux_out["total_loss"],
        value_loss=val_loss,
    )
    assert torch.isfinite(loss_dict["total_loss"])
    loss_dict["total_loss"].backward()

    n_grad = 0
    for name, p in bundle.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
            if float(p.grad.abs().max()) > 0.0:
                n_grad += 1
    assert n_grad == sum(1 for p in bundle.parameters() if p.requires_grad)

    # Verify update_ema moves EMA weights strictly toward policy weights
    with torch.no_grad():
        for p in bundle.policy.parameters():
            p.add_(0.1)
    p0_before = next(ema_policy.parameters()).clone()
    update_ema(ema_policy, bundle.policy, tau=0.1)
    p0_after = next(ema_policy.parameters())
    assert torch.allclose(p0_after, p0_before + 0.01, atol=1e-6)


def test_aux_sysid_learns_blind_12x5_prbs_sign_k_fast() -> None:
    """Verify M5AuxSysIDHeads + M5Policy learns >95% sign(K) on synthetic blind 12x5 PRBS in <50 AdamW steps."""
    torch.manual_seed(2026)
    cfg = M5Config(size="tiny", refresh=8, window=16, patch=4, use_temporal_transformer=False)
    policy = M5Policy(cfg)
    aux = M5AuxSysIDHeads(cfg)
    opt = torch.optim.AdamW(list(policy.parameters()) + list(aux.parameters()), lr=6e-3, weight_decay=1e-4)

    def _sample_blind_12x5(
        b_sz: int, t_len: int, seed: int
    ) -> tuple[ObsV2Step, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c, m = 12, 5
        gen = torch.Generator().manual_seed(seed)
        # Realistic 12x5 industrial MIMO coupling (~50% density, >=1 MV per CV, 100% blind prior!)
        is_coupled = (torch.rand((b_sz, c, m), generator=gen) < 0.5).float()
        # Ensure every CV has at least 1 active MV
        row_empty = is_coupled.sum(dim=-1) < 0.5
        fallback_mv = torch.randint(0, m, (b_sz, c), generator=gen)
        for bi in range(b_sz):
            for ci in range(c):
                if bool(row_empty[bi, ci]):
                    is_coupled[bi, ci, int(fallback_mv[bi, ci])] = 1.0
        k_sign = (torch.randint(0, 2, (b_sz, c, m), generator=gen).float() * 2.0 - 1.0) * is_coupled
        k_mag = (0.6 + torch.rand((b_sz, c, m), generator=gen) * 0.9) * is_coupled
        k_mat = k_sign * k_mag
        lags = torch.randint(1, 7, (b_sz, c, m), generator=gen)
        dead_bins = torch.tensor(
            [[[lag_to_bin_index(int(lags[bi, ci, mi])) for mi in range(m)] for ci in range(c)] for bi in range(b_sz)],
            dtype=torch.long,
        )
        # Standard industrial random-telegraph PRBS (p_switch=0.25, bounded u in {-0.85, +0.85})
        u_seq = torch.zeros((b_sz, t_len, m))
        cur = (torch.randint(0, 2, (b_sz, m), generator=gen).float() * 2.0 - 1.0) * 0.85
        for ti in range(t_len):
            sw = torch.rand((b_sz, m), generator=gen) < 0.25
            cur = torch.where(sw, -cur, cur)
            u_seq[:, ti] = cur
        alpha_fopdt = math.exp(-1.0 / 2.0)
        y = torch.zeros((b_sz, c))
        obs_state = None
        steps: list[ObsV2Step] = []
        for ti in range(t_len):
            u_t = u_seq[:, ti]
            tgt_y = torch.zeros((b_sz, c))
            for d_lag in range(1, 7):
                if ti >= d_lag:
                    mask_d = (lags == d_lag).float()
                    tgt_y = tgt_y + torch.einsum("bcm,bm->bc", k_mat * mask_d, u_seq[:, ti - d_lag])
            y = alpha_fopdt * y + (1.0 - alpha_fopdt) * tgt_y
            st_t, obs_state = build_obs_v2_step(
                cv_val=y,
                cv_ref=torch.zeros((b_sz, c)),
                cv_lo=torch.full((b_sz, c), -50.0),
                cv_hi=torch.full((b_sz, c), 50.0),
                cv_tol=torch.ones((b_sz, c)),
                mv_acc=u_t,
                mv_lo=torch.full((b_sz, m), -2.0),
                mv_hi=torch.full((b_sz, m), 2.0),
                mv_slew=torch.ones((b_sz, m)),
                dt=torch.full((b_sz,), 5.0),
                state=obs_state,
                units="physical",
            )
            steps.append(st_t)
        prior_blind = torch.zeros((b_sz, c, m, 3))
        prior_blind[..., 0] = 1.0  # 100% blind prior (possible=1, dir=0, known=0)!
        return stack_obs_v2_steps(steps, dim=1), prior_blind, torch.full((b_sz,), 5.0), k_sign, k_mag, dead_bins, is_coupled

    # Pre-build a pool of 24 diverse blind 12x5 plants + 8 completely unseen held-out blind plants
    obs_train_pool = [_sample_blind_12x5(4, 128, seed=900 + k) for k in range(6)]
    obs_val, prior_val, dt_val, k_sign_val, _, _, is_coup_val = _sample_blind_12x5(8, 128, seed=20260)

    sign_acc = 0.0
    for step_idx in range(45):
        obs_seq, prior_blind, dt, k_sign, k_mag, dead_bins, is_coup = obs_train_pool[step_idx % len(obs_train_pool)]
        opt.zero_grad(set_to_none=True)
        _, _, _, feats = policy.forward_sequence(obs_seq, prior_blind, dt, return_features=True)
        # Supervise at the final 3 refresh snapshots (t=104, 112, 120)
        sel = torch.tensor([104, 112, 120], dtype=torch.long)
        preds = aux(feats["edge_feat"][:, sel], feats["cv_feat"][:, sel], feats["mv_feat"][:, sel])
        ks3 = k_sign[:, None].expand(-1, 3, -1, -1)
        km3 = k_mag[:, None].expand(-1, 3, -1, -1)
        db3 = dead_bins[:, None].expand(-1, 3, -1, -1)
        ic3 = is_coup[:, None].expand(-1, 3, -1, -1)
        losses = aux.compute_loss(
            preds,
            dict(
                sign_k=ks3,
                log_abs_k=torch.log(km3.clamp_min(1e-3)),
                dead_bin=db3,
                is_coupled=ic3,
            ),
            coupled_mask=ic3,
            weights=dict(sign_k=2.0, log_abs_k=0.5, dead_bin=0.5, is_coupled=0.75),
        )
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(aux.parameters()), 2.0)
        opt.step()
        cm_tr = is_coup > 0.5
        sign_acc = float((preds["sign_tanh"][:, -1].detach()[cm_tr].sign() == k_sign[cm_tr]).float().mean())

    with torch.no_grad():
        _, _, _, val_feats = policy.forward_sequence(obs_val, prior_val, dt_val, return_features=True)
        val_preds = aux(val_feats["edge_feat"][:, -1], val_feats["cv_feat"][:, -1], val_feats["mv_feat"][:, -1])
        cm_val = is_coup_val > 0.5
        val_sign_acc = float((val_preds["sign_tanh"][cm_val].sign() == k_sign_val[cm_val]).float().mean())
        val_coup_acc = float(((val_preds["is_coupled_logit"] > 0.0).float() == is_coup_val).float().mean())

    print(
        f"[Blind 12x5 PRBS AuxSysID] train_sign_acc={sign_acc:.4f}, "
        f"unseen_val_sign_acc={val_sign_acc:.4f}, unseen_val_coupled_acc={val_coup_acc:.4f}"
    )
    assert sign_acc > 0.95, f"Blind 12x5 PRBS train sign(K) accuracy stalled at {sign_acc:.3f} (<0.95)!"
    assert val_sign_acc > 0.95, f"Blind 12x5 PRBS unseen held-out sign(K) accuracy={val_sign_acc:.3f} (<0.95)!"
    assert val_coup_acc > 0.90, f"Blind 12x5 PRBS unseen held-out is_coupled accuracy={val_coup_acc:.3f} (<0.90)!"


# ==============================================================================
# 7. Parameter Budget & 48x20 Forward + Backward Profile
# ==============================================================================
def test_parameter_budget_and_48x20_forward_backward() -> None:
    counts = {s: m5_model_size(M5Config(size=s)) for s in M5_SIZES}
    for s, n in counts.items():
        name = m5_model_name(M5Config(size=s))
        assert name.startswith("AIO M.5.")
        print(f"[M.5 Param Budget] {s:6s}: {n:11,d} ({n / 1e6:5.2f}M) -> {name}")

    assert 500_000 <= counts["tiny"] <= 2_000_000
    assert 6_000_000 <= counts["small"] <= 12_000_000
    assert 20_000_000 <= counts["medium"] <= 35_000_000
    assert 40_000_000 <= counts["large"] <= 65_000_000

    # Verify 48x20 full forward + backward runs cleanly with finite gradients
    cfg = M5Config(size="tiny", refresh=8, window=32, patch=8)
    bundle = M5TrainWrapper(cfg, priv_dim=16, use_critic=True)
    obs_seq, prior, dt = _make_random_obs_v2_seq(2, 16, 48, 20, seed=4820, with_dv=True, with_zone=True)
    mu, ls, end_st, feats = bundle.policy.forward_sequence(obs_seq, prior, dt, return_features=True)
    assert mu.shape == (2, 16, 20)
    assert ls.shape == (2, 16, 20)
    assert end_st.tick == 16
    assert torch.isfinite(mu).all() and torch.isfinite(ls).all()

    preds = bundle.aux_heads(feats["edge_feat"][:, -1], feats["cv_feat"][:, -1], feats["mv_feat"][:, -1])
    assert bundle.critic is not None
    v = bundle.critic(feats["cv_feat"], feats["mv_feat"], torch.zeros((2, 16, 16)))
    loss = mu.pow(2).mean() + ls.pow(2).mean() + preds["sign_tanh"].pow(2).mean() + v.pow(2).mean()
    loss.backward()
    for name, p in bundle.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite 48x20 grad on {name}"
