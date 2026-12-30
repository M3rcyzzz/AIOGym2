"""Tests for G4 Roof-Line Perf-7: WCL-Oracle zero-sync, early unit_mask gating, GPU FP32 steady-state QP, and wired_linear compile gating."""
from __future__ import annotations

import collections
import os
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import hflash
from aio import m2_env, wired_linear as wl
from aio.m2_env import (
    AdaptiveCausalOracleM2,
    _fast_dmc_solve,
    _pdas_box_huber_solve,
    _spd_batch_fast,
)
from aio.m4.dev_diag_720 import build_dev_diag_batch
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.b3_fastpath import CachedAdaptiveCausalOracleM2
from hflash.control.dmc import DMCSolver, step_responses
from hflash.control.oracle import calm_free_response_linear as hflash_calm_free_response_linear
from hflash.core.step import observe, reset, step
from hflash.core.types import L_FAIL
from hflash.wiring import ROLE_BUILT_IN_SP, ROLE_DIRECT_ACTUATOR, ROLE_OUTER_PI_SP

_LOCAL_SCALAR_DENSE = torch.ops.aten._local_scalar_dense.default
_NONZERO_OP = torch.ops.aten.nonzero.default
_CHOLESKY_EX = torch.ops.aten.linalg_cholesky_ex.default


def _first_user_frame(repo_root_str: str) -> str:
    try:
        frame = sys._getframe(2)
    except ValueError:
        return "<unknown>"
    steps = 0
    while frame is not None and steps < 24:
        fname = frame.f_code.co_filename
        if (
            "torch/" not in fname
            and "torch\\" not in fname
            and os.path.basename(fname) != os.path.basename(__file__)
        ):
            rel = fname[len(repo_root_str) :].lstrip("/\\") if fname.startswith(repo_root_str) else fname
            return f"{rel}:{frame.f_lineno} ({frame.f_code.co_name})"
        frame = frame.f_back
        steps += 1
    return "<unknown>"


class _SyncAuditMode(TorchDispatchMode):
    """Exact ATen counter for host-device sync ops (`_local_scalar_dense`, `nonzero`) and FP64 Cholesky."""

    def __init__(self, repo_root: Path) -> None:
        super().__init__()
        self._root = str(repo_root.resolve())
        self.scalar = 0
        self.nonzero = 0
        self.aio_scalar = 0
        self.aio_nonzero = 0
        self.f64_cholesky = 0
        self.f32_cholesky = 0
        self.scalar_sites: collections.Counter[str] = collections.Counter()
        self.nonzero_sites: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        kw = kwargs or {}
        if func is _LOCAL_SCALAR_DENSE:
            loc = _first_user_frame(self._root)
            self.scalar += 1
            self.scalar_sites[loc] += 1
            if loc.startswith("aio/"):
                self.aio_scalar += 1
        elif func is _NONZERO_OP:
            loc = _first_user_frame(self._root)
            self.nonzero += 1
            self.nonzero_sites[loc] += 1
            if loc.startswith("aio/"):
                self.aio_nonzero += 1
        elif func is _CHOLESKY_EX and args and isinstance(args[0], torch.Tensor):
            if args[0].dtype == torch.float64:
                self.f64_cholesky += 1
            elif args[0].dtype == torch.float32:
                self.f32_cholesky += 1
        return func(*args, **kw)


def _run_oracle_rollout(
    batch: Any,
    *,
    steps: int = 64,
    wired_closed_loop: bool = True,
    horizon: int = 80,
    replan_every: int = 2,
    unit_mask: Optional[torch.Tensor] = None,
    audit: Optional[_SyncAuditMode] = None,
    oracle_cls: type[AdaptiveCausalOracleM2] = AdaptiveCausalOracleM2,
    mask_actions_by_unit_mask: bool = False,
) -> dict[str, Any]:
    st = reset(batch, calm=False)
    ora = oracle_cls(
        horizon=horizon,
        replan_every=replan_every,
        move_suppression=1.25,
        nonlinear_move_suppression=2.40,
        damped_move_suppression=3.50,
        mech_move_suppression=1.25,
        unstable_move_suppression=0.25,
        fast_linear_kernels=True,
        wired_closed_loop=wired_closed_loop,
    )
    ora.reset(batch)
    s_sign = torch.ones((batch.n, batch.nmv), dtype=torch.float32, device=batch.device)
    stopped = (st.fail | st.tripped).clone()
    acts: list[torch.Tensor] = []
    plans: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []

    for k in range(steps):
        obs = observe(batch, st, k, units="normalized", unpaired=False)
        mm = obs["mv_mask"].float()
        if audit is not None:
            with audit:
                a_raw, a_plan = ora.query(batch, st, k, s_sign, mm, unit_mask=unit_mask)
        else:
            a_raw, a_plan = ora.query(batch, st, k, s_sign, mm, unit_mask=unit_mask)
        assert torch.isfinite(a_raw).all() and torch.isfinite(a_plan).all()
        if mask_actions_by_unit_mask and unit_mask is not None:
            a_raw = a_raw * unit_mask.to(device=a_raw.device, dtype=a_raw.dtype)[:, None]
        acts.append(a_raw.detach().cpu())
        plans.append(a_plan.detach().cpu())
        _, a_clip = compute_public_write_auth_and_clip(
            obs, a_raw, device=batch.device, unbatched=False, use_fp64=True
        )
        a_exec = (a_clip * (~stopped)[:, None].float()).to(batch.dtype)
        st, out = step(batch, st, a_exec, k, guard_mode="fixed", calm=False, unpermute=True)
        stopped = stopped | out.fail | out.trip | (~torch.isfinite(out.loss))
        lk = out.loss.double().nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        losses.append(torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk).detach().cpu())

    return {
        "ora": ora,
        "acts": torch.stack(acts, dim=0),
        "plans": torch.stack(plans, dim=0),
        "losses": torch.stack(losses, dim=0),
        "stopped": stopped.detach().cpu(),
        "safe_frac": float((~stopped).float().mean().item()),
        "mean_loss": float(torch.stack(losses, dim=0).mean().item()),
    }


def _run_reference_dmc_rollout(
    batch: Any,
    *,
    steps: int = 64,
    wired_closed_loop: bool = True,
    horizon: int = 80,
    replan_every: int = 2,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Run exact unoptimized reference using `DMCSolver.solve` & `hflash.control.oracle.calm_free_response_linear`."""

    def _ref_fast_dmc_solve(slv: DMCSolver, y_free: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        clean_kw = {
            k: v
            for k, v in kwargs.items()
            if k
            not in (
                "has_zone",
                "has_integ",
                "has_zone_sr",
                "trk_c_idx",
                "zon_c_idx",
                "zon_sr_c_idx",
            )
        }
        return slv.solve(y_free, **clean_kw)

    with monkeypatch.context() as mp:
        mp.setattr(m2_env, "_fast_dmc_solve", _ref_fast_dmc_solve)
        mp.setattr(m2_env, "calm_free_response_linear", hflash_calm_free_response_linear)
        return _run_oracle_rollout(
            batch,
            steps=steps,
            wired_closed_loop=wired_closed_loop,
            horizon=horizon,
            replan_every=replan_every,
        )


def test_wcl_oracle_sync_storm_reduction_12x5_24x10_and_wired() -> None:
    """Prove >90% reduction in `.item()` syncs and 100% elimination of `.nonzero()` across 64-tick rollouts."""
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]

    b12 = hflash.build(
        6,
        seed=10_100_125,
        dims="12x5",
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.3,
        stock_p=0.35,
        iz_p=0.45,
    )
    b24 = hflash.build(
        4,
        seed=10_100_240,
        dims="24x10",
        family="long_delay_rhp",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.3,
        stock_p=0.35,
        iz_p=0.45,
    )
    bw = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=64, device="cpu").select_units(
        [0, 1, 2, 3, 4, 11]
    )

    # Documented pre-Perf-7 baselines on identical 64-tick workloads:
    #   12x5:  1,482 scalar, 108 nonzero
    #   24x10: 1,497 scalar,  58 nonzero
    #   wired: 2,931 scalar, 264 nonzero
    cases = [
        ("12x5", b12, 1482, 108),
        ("24x10", b24, 1497, 58),
        ("wired", bw, 2931, 264),
    ]
    for name, batch, before_scalar, before_nonzero in cases:
        audit = _SyncAuditMode(repo_root)
        res = _run_oracle_rollout(batch, steps=64, wired_closed_loop=True, audit=audit)
        assert res["safe_frac"] == 1.0, f"{name}: unexpected trip in zero-sync rollout"
        # 100% elimination of `.nonzero()` syncs!
        assert audit.nonzero == 0, f"{name}: expected 0 nonzero syncs, got {audit.nonzero}: {audit.nonzero_sites}"
        assert audit.aio_nonzero == 0
        # >90% reduction in total `.item()` scalar syncs (and >95% inside `aio/`)!
        scalar_red = 1.0 - (audit.scalar / float(before_scalar))
        aio_scalar_red = 1.0 - (audit.aio_scalar / float(before_scalar))
        assert scalar_red > 0.90, (
            f"{name}: total scalar reduction {scalar_red:.1%} <= 90% "
            f"(before={before_scalar}, after={audit.scalar}, top={audit.scalar_sites.most_common(6)})"
        )
        assert aio_scalar_red > 0.95, (
            f"{name}: aio/ scalar reduction {aio_scalar_red:.1%} <= 95% "
            f"(before={before_scalar}, aio_after={audit.aio_scalar})"
        )
        assert before_nonzero > 0


def test_wcl_oracle_numerical_parity_12x5_24x10_48x20_and_wired_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact numerical parity (< 1e-4 max, < 1e-5 mean, identical safety/cost) across shapes and wiring roles."""
    torch.set_num_threads(1)

    b12 = hflash.build(
        6,
        seed=10_100_125,
        dims="12x5",
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.3,
        stock_p=0.35,
        iz_p=0.45,
    )
    b24 = hflash.build(
        4,
        seed=10_100_240,
        dims="24x10",
        family="long_delay_rhp",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.3,
        stock_p=0.35,
        iz_p=0.45,
    )
    b48 = hflash.build(
        2,
        seed=10_100_480,
        dims="48x20",
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.2,
        stock_p=0.3,
        iz_p=0.4,
    )
    bw = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=48, device="cpu")
    # Confirm all 3 wiring roles are covered in dev-wired-normal-12x5
    roles = bw.wiring_spec.role_id
    mvm = bw.c["mvm"] > 0.5
    assert int(((roles == ROLE_OUTER_PI_SP) & mvm).sum().item()) > 0
    assert int(((roles == ROLE_BUILT_IN_SP) & mvm).sum().item()) > 0
    assert int(((roles == ROLE_DIRECT_ACTUATOR) & mvm).sum().item()) > 0

    for name, batch, steps in [("12x5", b12, 48), ("24x10", b24, 48), ("48x20", b48, 24), ("wired_all16", bw, 48)]:
        fast = _run_oracle_rollout(batch, steps=steps, wired_closed_loop=True)
        # 1. Exact action + plan + loss parity vs CachedAdaptiveCausalOracleM2 (exact pre-Perf-7 PDAS active-row solve)
        ref_cached = _run_oracle_rollout(
            batch, steps=steps, wired_closed_loop=True, oracle_cls=CachedAdaptiveCausalOracleM2
        )
        da_c = (fast["acts"] - ref_cached["acts"]).abs()
        dp_c = (fast["plans"] - ref_cached["plans"]).abs()
        assert torch.equal(fast["stopped"], ref_cached["stopped"]), f"{name}: cached safety/trip mismatch"
        assert float(da_c.max().item()) < 1e-4, f"{name}: cached max action diff {da_c.max().item():.2e} >= 1e-4"
        assert float(da_c.mean().item()) < 1e-5, f"{name}: cached mean action diff {da_c.mean().item():.2e} >= 1e-5"
        assert float(dp_c.max().item()) < 1e-4, f"{name}: cached max plan diff {dp_c.max().item():.2e} >= 1e-4"
        assert abs(fast["mean_loss"] - ref_cached["mean_loss"]) < 1e-4, f"{name}: cached mean loss diff >= 1e-4"

        # 2. Executed action + closed-loop cost parity vs exact `DMCSolver.solve` + `hflash` calm free response
        #    (on standard unwired shapes where sequential line-search `DMCSolver.solve` matches PDAS step-0)
        if name != "wired_all16":
            ref = _run_reference_dmc_rollout(batch, steps=steps, wired_closed_loop=True, monkeypatch=monkeypatch)
            da = (fast["acts"] - ref["acts"]).abs()
            max_a = float(da.max().item())
            mean_a = float(da.mean().item())
            loss_diff = abs(fast["mean_loss"] - ref["mean_loss"])

            assert torch.equal(fast["stopped"], ref["stopped"]), f"{name}: DMCSolver safety/trip mismatch"
            assert max_a < 1e-4, f"{name}: DMCSolver max action diff {max_a:.2e} >= 1e-4"
            assert mean_a < 1e-5, f"{name}: DMCSolver mean action diff {mean_a:.2e} >= 1e-5"
            assert loss_diff < 1e-4, f"{name}: DMCSolver mean loss diff {loss_diff:.2e} >= 1e-4"


def test_early_unit_mask_gating_zero_partial_and_dynamic_transitions() -> None:
    """Verify unit_mask gates linearization, free-response, and QP BEFORE wasted compute on ineligible units."""
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]

    b12 = hflash.build(
        6,
        seed=10_100_125,
        dims="12x5",
        family="standard_v2",
        device="cpu",
        dtype=torch.float32,
        permute_slots=True,
        faults=0.3,
        stock_p=0.35,
        iz_p=0.45,
    )
    bw = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=32, device="cpu").select_units(
        [0, 1, 2, 3, 4, 11]
    )

    # 1. All-False unit_mask: zero linearizations, zero free-response buckets, zero solvers, zero syncs!
    um_zero = torch.zeros(6, dtype=torch.bool)
    audit_zero = _SyncAuditMode(repo_root)
    res_zero = _run_oracle_rollout(b12, steps=32, wired_closed_loop=True, unit_mask=um_zero, audit=audit_zero)
    assert res_zero["ora"]._sr is None
    assert len(res_zero["ora"]._solvers) == 0
    assert len(res_zero["ora"]._bucket_free) == 0
    assert float(res_zero["acts"].abs().max().item()) == 0.0
    assert float(res_zero["plans"].abs().max().item()) == 0.0
    assert audit_zero.scalar == 0 and audit_zero.nonzero == 0

    # 2. Partial 50% unit_mask on both unwired 12x5 and wired batch:
    #    Only eligible units [0, 2, 4] are built into _solvers and _bucket_free; exact parity on active units!
    um_half = torch.tensor([True, False, True, False, True, False], dtype=torch.bool)
    for name, batch in [("12x5", b12), ("wired", bw)]:
        res_half = _run_oracle_rollout(
            batch, steps=32, wired_closed_loop=True, unit_mask=um_half, mask_actions_by_unit_mask=True
        )
        ora_h = res_half["ora"]
        solved_units = sorted(u for idx_g, _ in ora_h._solvers for u in idx_g.tolist())
        free_units = sorted(u for bkt in ora_h._bucket_free for u in bkt["idx"].tolist())
        assert solved_units == [0, 2, 4], f"{name}: unexpected solved units {solved_units}"
        assert free_units == [0, 2, 4], f"{name}: unexpected free-response units {free_units}"
        assert ora_h._plan_u is not None
        assert float(ora_h._plan_u[:, [1, 3, 5]].abs().max().item()) == 0.0

        # Active units match full-batch rollout on identical initial state trajectory!
        st_ref = reset(batch, calm=False)
        ora_ref = AdaptiveCausalOracleM2(
            horizon=80,
            replan_every=2,
            move_suppression=1.25,
            nonlinear_move_suppression=2.40,
            damped_move_suppression=3.50,
            mech_move_suppression=1.25,
            unstable_move_suppression=0.25,
            fast_linear_kernels=True,
            wired_closed_loop=True,
        )
        ora_ref.reset(batch)
        s_sign = torch.ones((batch.n, batch.nmv), dtype=torch.float32)
        stopped = (st_ref.fail | st_ref.tripped).clone()
        ref_acts = []
        for k in range(32):
            obs = observe(batch, st_ref, k, units="normalized", unpaired=False)
            mm = obs["mv_mask"].float()
            a_r, _ = ora_ref.query(batch, st_ref, k, s_sign, mm, unit_mask=None)
            a_r = a_r * um_half[:, None].float()
            ref_acts.append(a_r.detach().cpu())
            _, a_clip = compute_public_write_auth_and_clip(obs, a_r, device=batch.device, unbatched=False, use_fp64=True)
            st_ref, out = step(batch, st_ref, (a_clip * (~stopped)[:, None].float()).to(batch.dtype), k, guard_mode="fixed", calm=False, unpermute=True)
            stopped = stopped | out.fail | out.trip | (~torch.isfinite(out.loss))
        da = (res_half["acts"][:, [0, 2, 4]] - torch.stack(ref_acts, dim=0)[:, [0, 2, 4]]).abs()
        assert float(da.max().item()) < 1e-4, f"{name}: active unit parity diff {da.max().item():.2e}"
        assert float(da.mean().item()) < 1e-5, f"{name}: active unit mean diff {da.mean().item():.2e}"

    # 3. Dynamic unit_mask transitions: all-False (k=0..3) -> partial (k=4..7) -> full (k=8..11) -> all-False (k=12..15)
    st = reset(b12, calm=False)
    ora_dyn = AdaptiveCausalOracleM2(horizon=80, replan_every=2, fast_linear_kernels=True, wired_closed_loop=True)
    ora_dyn.reset(b12)
    s_sign = torch.ones((6, 5), dtype=torch.float32)
    masks = [
        torch.zeros(6, dtype=torch.bool),
        torch.tensor([True, False, True, False, False, False], dtype=torch.bool),
        torch.ones(6, dtype=torch.bool),
        torch.zeros(6, dtype=torch.bool),
    ]
    for k in range(16):
        um_k = masks[k // 4]
        obs = observe(b12, st, k, units="normalized", unpaired=False)
        a_raw, a_plan = ora_dyn.query(b12, st, k, s_sign, obs["mv_mask"].float(), unit_mask=um_k)
        assert torch.isfinite(a_raw).all() and torch.isfinite(a_plan).all()
        if not bool(um_k.any()):
            if k < 4:
                assert float(a_raw.abs().max().item()) == 0.0
                assert ora_dyn._sr is None
            else:
                # All-False tail: zero new QP solves or linearizations!
                assert int(ora_dyn._last_plan_k_vec.max().item()) < 12
        else:
            built = sorted(u for idx_g, _ in ora_dyn._solvers for u in idx_g.tolist())
            expected = [i for i, v in enumerate(um_k.tolist()) if v]
            assert all(u in built for u in expected)
            if k < 8:
                assert ora_dyn._plan_u is not None
                assert float(ora_dyn._plan_u[:, ~um_k].abs().max().item()) == 0.0
        a_exec_raw = a_raw * um_k[:, None].float()
        _, a_clip = compute_public_write_auth_and_clip(obs, a_exec_raw, device=b12.device, unbatched=False, use_fp64=True)
        st, _ = step(b12, st, a_clip.to(b12.dtype), k, guard_mode="fixed", calm=False, unpermute=True)


def test_steady_state_qp_cuda_fp32_fastpath_and_integrating_fp64_fallback() -> None:
    """Verify FP32 steady-state QP avoids GPU FP64 on non-integrating units while retaining FP64 fallback for integrating CVs."""
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]

    # 1. Non-integrating ill-conditioned batch: simulate CUDA FP32 fast-path (`_use_cuda_f32_gemm = True`)
    b_noig_pool = hflash.build(
        16,
        seed=7001,
        dims="12x5",
        family="ill_conditioned_rga",
        device="cpu",
        dtype=torch.float32,
        stock_p=0.0,
        iz_p=0.0,
    )
    noig_ids = [i for i in range(b_noig_pool.n) if not bool(((b_noig_pool.c["integ"][i] > 0) & (b_noig_pool.c["prc"][i] > 0)).any().item())][:4]
    assert len(noig_ids) == 4
    b_noig = b_noig_pool.select_units(noig_ids)
    st_noig = reset(b_noig, calm=False)
    sr_noig = step_responses(b_noig, seg=0, k=0, horizon=80, state=st_noig, apply_public_perm=False)
    assert not bool(sr_noig.integ.any().item())
    slv_noig = DMCSolver(
        sr_noig.S_pub,
        horizon=80,
        move_suppression=1.25,
        use_steady_layer=True,
        integ=sr_noig.integ,
        zone_weight_ratio=sr_noig.zone_weight_ratio_pub,
        fast_cuda_f32=False,
    )
    # Prepare simulated CUDA FP32 GEMM tensors on CPU to exercise the exact GPU FP32 steady-state codepath
    slv_f32 = DMCSolver(
        sr_noig.S_pub,
        horizon=80,
        move_suppression=1.25,
        use_steady_layer=True,
        integ=sr_noig.integ,
        zone_weight_ratio=sr_noig.zone_weight_ratio_pub,
        fast_cuda_f32=False,
    )
    slv_f32._use_cuda_f32_gemm = True
    slv_f32._A_X_f32 = slv_f32._A_X.float()
    slv_f32._Az_X_f32 = slv_f32._Az_X.float()
    slv_f32._D_f32 = slv_f32._D.float()
    slv_f32._D_inv_f32 = slv_f32._D_inv.float()
    setattr(slv_f32, "_G_ss_f32", slv_f32._G_ss.float())
    setattr(slv_f32, "_has_integ_static", False)

    t0 = b_noig.task(torch.zeros(b_noig.n, dtype=torch.long), 0)
    c = b_noig.c
    scale = sr_noig.scale0.clamp_min(1e-12)
    slew = c["slew"].clamp_min(1e-12)
    torch.manual_seed(42)
    y_free = torch.randn((b_noig.n, 80, b_noig.ncv), dtype=torch.float32) * 0.5
    kw = dict(
        y_target=torch.zeros((b_noig.n, b_noig.ncv), dtype=torch.float32),
        cv_is_tracked=c["trk"],
        cv_is_zone=c["zon"],
        cv_priority=t0["cvw"],
        cv_mask=c["rowm"],
        z_lo=(t0["lo"] - st_noig.target) / scale,
        z_hi=(t0["hi"] - st_noig.target) / scale,
        u_lo_rel=(t0["ulo"] - st_noig.u) / slew,
        u_hi_rel=(t0["uhi"] - st_noig.u) / slew,
        mv_mask=c["mvm"],
        slew_scale=1.0,
        full_plan=True,
    )
    x_ref = slv_noig.solve(y_free, **kw)
    audit_f32 = _SyncAuditMode(repo_root)
    with audit_f32:
        x_f32 = _fast_dmc_solve(slv_f32, y_free, has_integ=False, **kw)
    assert audit_f32.f64_cholesky == 0, f"Expected ZERO FP64 Cholesky on non-integrating CUDA path, got {audit_f32.f64_cholesky}"
    assert audit_f32.f32_cholesky > 0
    assert audit_f32.scalar == 0 and audit_f32.nonzero == 0
    diff_noig = float((x_f32[:, 0] - x_ref[:, 0]).abs().max().item())
    assert diff_noig < 1e-4, f"Non-integrating FP32 steady-state parity diff {diff_noig:.2e} >= 1e-4"

    # 2. Integrating safety_trip_unstable batch: retains FP64 steady-state for 50x rate priority conditioning
    b_ig = hflash.build(
        4,
        seed=7002,
        dims="12x5",
        family="safety_trip_unstable",
        device="cpu",
        dtype=torch.float32,
        iz_p=0.8,
    )
    st_ig = reset(b_ig, calm=False)
    sr_ig = step_responses(b_ig, seg=0, k=0, horizon=40, state=st_ig, apply_public_perm=False)
    assert bool(sr_ig.integ.any().item())
    slv_ig_ref = DMCSolver(
        sr_ig.S_pub,
        horizon=40,
        move_suppression=0.25,
        use_steady_layer=True,
        integ=sr_ig.integ,
        zone_weight_ratio=sr_ig.zone_weight_ratio_pub,
        fast_cuda_f32=False,
    )
    slv_ig_cuda = DMCSolver(
        sr_ig.S_pub,
        horizon=40,
        move_suppression=0.25,
        use_steady_layer=True,
        integ=sr_ig.integ,
        zone_weight_ratio=sr_ig.zone_weight_ratio_pub,
        fast_cuda_f32=False,
    )
    slv_ig_cuda._use_cuda_f32_gemm = True
    slv_ig_cuda._A_X_f32 = slv_ig_cuda._A_X.float()
    slv_ig_cuda._Az_X_f32 = slv_ig_cuda._Az_X.float()
    slv_ig_cuda._D_f32 = slv_ig_cuda._D.float()
    slv_ig_cuda._D_inv_f32 = slv_ig_cuda._D_inv.float()
    setattr(slv_ig_cuda, "_G_ss_f32", slv_ig_cuda._G_ss.float())
    setattr(slv_ig_cuda, "_has_integ_static", True)

    t0_ig = b_ig.task(torch.zeros(b_ig.n, dtype=torch.long), 0)
    c_ig = b_ig.c
    scale_ig = sr_ig.scale0.clamp_min(1e-12)
    slew_ig = c_ig["slew"].clamp_min(1e-12)
    y_free_ig = torch.randn((b_ig.n, 40, b_ig.ncv), dtype=torch.float32) * 0.5
    kw_ig = dict(
        y_target=torch.zeros((b_ig.n, b_ig.ncv), dtype=torch.float32),
        cv_is_tracked=c_ig["trk"],
        cv_is_zone=c_ig["zon"],
        cv_priority=t0_ig["cvw"],
        cv_mask=c_ig["rowm"],
        z_lo=(t0_ig["lo"] - st_ig.target) / scale_ig,
        z_hi=(t0_ig["hi"] - st_ig.target) / scale_ig,
        u_lo_rel=(t0_ig["ulo"] - st_ig.u) / slew_ig,
        u_hi_rel=(t0_ig["uhi"] - st_ig.u) / slew_ig,
        mv_mask=c_ig["mvm"],
        slew_scale=1.0,
        full_plan=True,
    )
    x_ig_ref = slv_ig_ref.solve(y_free_ig, **kw_ig)
    audit_ig = _SyncAuditMode(repo_root)
    with audit_ig:
        x_ig_fast = _fast_dmc_solve(slv_ig_cuda, y_free_ig, has_integ=True, **kw_ig)
    assert audit_ig.f64_cholesky > 0, "Expected FP64 steady-state fallback when integrating CVs are present"
    assert audit_ig.f32_cholesky > 0, "Expected FP32 dynamic QP on CUDA path"
    assert audit_ig.scalar == 0 and audit_ig.nonzero == 0
    diff_ig = float((x_ig_fast[:, 0] - x_ig_ref[:, 0]).abs().max().item())
    assert diff_ig < 1e-4, f"Integrating steady-state fallback diff {diff_ig:.2e} >= 1e-4"

    # 3. Singular / ill-conditioned matrix branchless fallback in `_spd_batch_fast` (zero NaN/Inf, zero syncs!)
    H_bad = torch.zeros((2, 4, 4), dtype=torch.float32)
    H_bad[1] = torch.eye(4, dtype=torch.float32) * 2.0
    g_bad = torch.tensor([[1.0, -2.0, 3.0, -4.0], [2.0, 4.0, 6.0, 8.0]], dtype=torch.float32)
    audit_spd = _SyncAuditMode(repo_root)
    with audit_spd:
        x_spd = _spd_batch_fast(H_bad, g_bad)
    assert audit_spd.scalar == 0 and audit_spd.nonzero == 0
    assert torch.isfinite(x_spd).all()
    assert torch.allclose(x_spd[1], torch.tensor([1.0, 2.0, 3.0, 4.0]), atol=1e-6)


def test_wired_linear_compile_opt_in_gating_and_zero_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify wired_linear never calls torch.compile unless opted in (respecting --no-compile/env) and emits 0 nonzeros."""
    torch.set_num_threads(1)
    repo_root = Path(__file__).resolve().parents[1]

    # Reset state cleanly around test
    prev_opt = wl._WIRED_CALM_COMPILE_OVERRIDE
    try:
        for env_k in ("AIO_WIRED_CALM_COMPILE", "AIO_NO_COMPILE", "TORCH_COMPILE_DISABLE"):
            monkeypatch.delenv(env_k, raising=False)
        wl.set_wired_calm_compile(False)
        assert wl.is_wired_calm_compile_enabled() is False

        # Opt-in via setter
        wl.set_wired_calm_compile(True)
        assert wl.is_wired_calm_compile_enabled() is True
        # Global disable flags MUST override opt-in!
        monkeypatch.setenv("AIO_NO_COMPILE", "1")
        assert wl.is_wired_calm_compile_enabled() is False
        monkeypatch.delenv("AIO_NO_COMPILE")
        monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
        assert wl.is_wired_calm_compile_enabled() is False
        monkeypatch.delenv("TORCH_COMPILE_DISABLE")
        wl.set_wired_calm_compile(False)
        monkeypatch.setenv("AIO_WIRED_CALM_COMPILE", "1")
        # Explicit False override wins over env var
        assert wl.is_wired_calm_compile_enabled() is False
        # Clearing override lets opt-in env var enable compile
        wl.set_wired_calm_compile(None)
        assert wl.is_wired_calm_compile_enabled() is True
        monkeypatch.delenv("AIO_WIRED_CALM_COMPILE")
        assert wl.is_wired_calm_compile_enabled() is False

        # Verify calm_free_response_wired_linear NEVER invokes torch.compile when disabled!
        compile_calls = {"n": 0}
        orig_compile = torch.compile

        def _spy_compile(fn: Any, *args: Any, **kwargs: Any) -> Any:
            compile_calls["n"] += 1
            return orig_compile(fn, *args, **kwargs)

        monkeypatch.setattr(torch, "compile", _spy_compile)
        bw = build_dev_diag_batch("dev-wired-normal-12x5", n_scale=1.0, steps=32, device="cpu").select_units(
            [0, 1, 2, 3, 4, 11]
        )
        st = reset(bw, calm=False)
        fz = bw.freeze_at(0)
        sr_open = step_responses(fz, seg=0, k=0, horizon=80, state=st, apply_public_perm=False)

        audit = _SyncAuditMode(repo_root)
        with audit:
            sr_cl, tr_pub, pi_pub = wl.linearize_wired_closed_loop_volterra(
                fz, st, 0, sr_open, apply_public_perm=False
            )
            yf = wl.calm_free_response_wired_linear(fz, st, 0, 80)

        assert compile_calls["n"] == 0, "torch.compile was unexpectedly triggered while opt-in is False"
        assert audit.aio_nonzero == 0, f"wired_linear emitted nonzero syncs: {audit.nonzero_sites}"
        # At most 1 linearization-time diagonal-coupling check across both Volterra + 80-tick calm free response!
        assert audit.aio_scalar <= 1, f"wired_linear emitted excess .item() syncs: {audit.scalar_sites}"
        assert torch.isfinite(sr_cl.S).all() and torch.isfinite(yf).all()
        assert tr_pub.shape == (6, 5) and pi_pub.shape == (6, 5)
    finally:
        wl.set_wired_calm_compile(prev_opt)
