#!/usr/bin/env python3
"""Reproducible builder for Pure-DEV Hflash-Bench 0-100 reference baselines (`aio/m4/dev_bench_refs.json`).

Computes strictly-causal `Hold` (0), `Causal Oracle` (100), `Static-model MPC`, and optional
`AIO M.2.30M.OmniPlan` (`M3rcyzzz/AIO1 @ 4eee8807`) reference trajectories across all 7 isolated
Pure-DEV diagnostic suites (`aio.m4.dev_diag_720`, seed range `[920720101, 920720704]`,
`units="physical"`, `calm=False`) for BOTH:
  - `full_720`   (`steps=720, n_scale=1.0`)
  - `screen_384` (`steps=384, n_scale=0.5`)

Strict constitutional guarantees:
  - 100% disjoint from locked 8-track official AIOGym Bench packs, seeds, and 20 eval plants.
  - Zero edits to `hflash/`; uses the exact `hflash.bench.scale` (`FrozenScale`, `per_unit_recovery`,
    `smooth_negative_floor`, `compute_tau_floor`) and `hflash.bench.audit.audit_suite_anchors` rules,
    including official `RAW_ONLY` handling whenever `Hold` itself trips or fails on any unit.
  - Strict RFC-8259 JSON (`allow_nan=False`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.dev_diag_720 import (
    DEFAULT_SUITE_ORDER,
    DEV_DIAG_SUITES,
    _build_orthogonal_probe_schedule,
    _generate_blind_prehistory,
    _score_per_unit_exact,
    build_dev_diag_batch,
    evaluate_suite_720,
    freeze_dev_diag_pack,
    verify_dev_diag_disjointness,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.wired_linear import calm_free_response_wired_linear
from hflash.bench.audit import audit_suite_anchors
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import BENCH_VERSION, compute_tau_floor, dumps_strict
from hflash.control.baselines import Hold, StaticMPC
from hflash.control.dmc import DMCSolver, effective_horizon, effective_unit_horizons
from hflash.control.oracle import (
    BATCH_DIGEST,
    ExactLinearNow,
    OracleNMPC,
    _active_actuator_faults,
    compute_batch_sha256,
)
from hflash.core.step import observe, reset, step, step_pure
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import permute_action
from hflash.wiring import (
    FALLBACK_FIELD_LOCAL_MANUAL,
    IN_FLIGHT_UNCONFIRMED,
    ROLE_BUILT_IN_SP,
    ROLE_OUTER_PI_SP,
    compute_write_point_geometry,
)

SCHEMA_VERSION: str = "aio-dev-bench-refs/1.0"
BLIND_PRIMARY_ARMS: tuple[str, ...] = ("real_history", "no_probe", "allow_probe")
DEFAULT_OMNIPLAN_REV: str = "4eee8807456bc75cdd08a19050b1fedbe7ca795e"

_SHARED_CTX: dict[str, Any] = {}


class WiredExactDMC:
    """Strictly-causal privileged DMC for wired ProcessBatch using exact calm `step_pure` rollouts.

    Linearizes the current frozen wired dynamics (`batch.freeze_at(k)`) around `state` via finite
    differences through `step_pure(..., calm=True)` over writable ports, with zero future-event
    or noise foresight.
    """

    PRIVILEGED: bool = True
    CAUSAL: bool = True

    def __init__(
        self,
        *,
        horizon: int = 60,
        move_suppression: float = 2.0,
        zone_backoff: float = 0.15,
        relinearize_every: int = 12,
        auto_horizon: bool = True,
        eps: float = 0.05,
    ) -> None:
        self.horizon = int(horizon)
        self.move_suppression = float(move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.relinearize_every = max(1, int(relinearize_every))
        self.auto_horizon = bool(auto_horizon)
        self.eps = float(eps)
        self._solver: Optional[DMCSolver] = None
        self._eff_h: int = self.horizon
        self._last_k: int = -10**9
        self._last_sig: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def reset(self, batch: ProcessBatch) -> None:
        self._solver = None
        self._eff_h = self.horizon
        self._last_k = -10**9
        self._last_sig = None

    @torch.no_grad()
    def _calm_free(self, fz: ProcessBatch, st: SimState, k: int, H: int) -> torch.Tensor:
        if len(fz.mech_groups) == 0 and fz.wiring_spec is not None and fz.nseg == 1:
            return calm_free_response_wired_linear(fz, st, k, H)
        zero_a = torch.zeros(fz.n, fz.nmv, dtype=fz.dtype, device=fz.device)
        s = st.clone()
        ys: list[torch.Tensor] = []
        for t in range(H):
            s, _ = step_pure(fz, s, zero_a, k + t, guard_mode="fixed", calm=True, unpermute=False)
            ys.append(s.yt)
        return torch.stack(ys, dim=1)

    @torch.no_grad()
    def _wired_sr(
        self,
        fz: ProcessBatch,
        st: SimState,
        k: int,
        H: int,
        y_free: torch.Tensor,
        wp_pos: torch.Tensor,
        wp_lo: torch.Tensor,
        wp_hi: torch.Tensor,
        wp_slew: torch.Tensor,
        auth_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, ncv, nmv = fz.n, fz.ncv, fz.nmv
        dev, dt = fz.device, fz.dtype
        seg0 = torch.zeros(B, dtype=torch.long, device=dev)
        t0 = fz.task(seg0, 0)
        scale = t0["scale"].clamp_min(1e-12)
        prc = fz.c["prc"]
        S = torch.zeros(B, H + 1, ncv, nmv, dtype=dt, device=dev)
        headroom_hi = (wp_hi - wp_pos) / wp_slew.clamp_min(1e-9)
        headroom_lo = (wp_pos - wp_lo) / wp_slew.clamp_min(1e-9)

        # Vectorize all active MV perturbations into a single batched `step_pure` rollout!
        active_js: list[int] = []
        sgn_list: list[torch.Tensor] = []
        mag_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor] = []
        for j in range(nmv):
            can_pos = headroom_hi[:, j] >= headroom_lo[:, j]
            sgn = torch.where(can_pos, torch.ones(B, dtype=dt, device=dev), -torch.ones(B, dtype=dt, device=dev))
            step_mag = torch.minimum(
                torch.full((B,), self.eps, dtype=dt, device=dev),
                torch.where(can_pos, headroom_hi[:, j], headroom_lo[:, j]).clamp_min(0.0),
            )
            valid = auth_mask[:, j] & (step_mag > 1e-4)
            if bool(valid.any()):
                active_js.append(j)
                sgn_list.append(sgn)
                mag_list.append(step_mag)
                valid_list.append(valid)
        if not active_js:
            return S

        m_act = len(active_js)
        rep_idx = list(range(B)) * m_act
        fz_rep = fz.select_units(rep_idx)
        from dataclasses import fields
        idx_t = torch.tensor(rep_idx, dtype=torch.long, device=dev)
        st_kw: dict[str, Any] = {}
        for f in fields(SimState):
            v = getattr(st, f.name)
            if f.name == "wiring_state":
                st_kw[f.name] = None if v is None else v.select_units(idx_t)
            elif isinstance(v, torch.Tensor):
                st_kw[f.name] = v[idx_t].clone()
            else:
                st_kw[f.name] = v
        s_rep = SimState(**st_kw)
        a_step = torch.zeros(B * m_act, nmv, dtype=dt, device=dev)
        for idx_j, j in enumerate(active_js):
            sl = slice(idx_j * B, (idx_j + 1) * B)
            a_step[sl, j] = torch.where(valid_list[idx_j], sgn_list[idx_j] * mag_list[idx_j], torch.zeros_like(mag_list[idx_j]))
        zero_rep = torch.zeros_like(a_step)
        ys: list[torch.Tensor] = []
        for t in range(H):
            act = a_step if t == 0 else zero_rep
            s_rep, _ = step_pure(fz_rep, s_rep, act, k + t, guard_mode="fixed", calm=True, unpermute=False)
            ys.append(s_rep.yt)
        yp_all = torch.stack(ys, dim=1).view(m_act, B, H, ncv)
        for idx_j, j in enumerate(active_js):
            denom = torch.where(valid_list[idx_j], sgn_list[idx_j] * mag_list[idx_j], torch.ones_like(mag_list[idx_j]))[:, None, None]
            dy = ((yp_all[idx_j] - y_free) / (denom * scale[:, None, :])) * prc[:, None, :] * valid_list[idx_j][:, None, None].to(dt)
            S[:, 1:, :, j] = dy
        return S

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Any) -> torch.Tensor:
        fz = batch.freeze_at(k)
        dev, dt = batch.device, batch.dtype
        seg = batch.seg_at(k)
        t_now = batch.task(seg, k)
        c = batch.c
        scale = t_now["scale"].clamp_min(1e-12)
        bandf = c["bandf"].clamp_min(1e-12)
        wp = compute_write_point_geometry(batch, k, dtype=dt)
        wp_lo = wp["wp_lo_norm"]
        wp_hi = wp["wp_hi_norm"]
        wp_slew = wp["wp_slew_nom_norm"].clamp_min(1e-9)
        w = batch.wiring_spec
        assert w is not None and state.wiring_state is not None
        ws = state.wiring_state
        mvm_b = c["mvm"] > 0.5
        role_d = w.role_id.to(dev)
        is_outer = (role_d == ROLE_OUTER_PI_SP) & mvm_b
        is_sp = is_outer | ((role_d == ROLE_BUILT_IN_SP) & mvm_b)
        wp_pos = torch.where(is_sp, ws.effective_sp.to(dt), ws.drive_cmd.to(dt))
        stick_mv, slew_mult = _active_actuator_faults(fz)
        ifp = w.in_flight_policy_id.to(dev)
        remote_auth = ws.remote_auth.to(dev, dtype=torch.bool)
        local_manual = ws.local_manual.to(dev, dtype=torch.bool)
        auth_mask = mvm_b & (~stick_mv) & (ifp != IN_FLIGHT_UNCONFIRMED) & remote_auth & (~local_manual)
        if w.auth_schedule is not None:
            rev, man = w.auth_schedule.state_at(k)
            auth_mask = auth_mask & (~(rev | man).to(dev))

        in_local_manual = local_manual | ((~remote_auth) & (w.fallback_id.to(dev) == FALLBACK_FIELD_LOCAL_MANUAL))
        inner_pi_active = is_outer & (~in_local_manual)
        cv_closed = torch.zeros((batch.n, batch.ncv), dtype=torch.bool, device=dev)
        if batch.ncv > 0:
            pv_raw = w.inner_pv_idx.to(dev)
            valid_pi = inner_pi_active & (pv_raw >= 0) & (pv_raw < batch.ncv)
            pv_safe = pv_raw.clamp(0, batch.ncv - 1)
            cv_closed_cnt = torch.zeros((batch.n, batch.ncv), dtype=torch.long, device=dev)
            cv_closed_cnt.scatter_add_(1, pv_safe, valid_pi.to(torch.long))
            cv_closed = cv_closed_cnt > 0

        eff_h = (
            effective_horizon(fz, self.horizon, seg=0, margin=24, max_horizon=160)
            if self.auto_horizon
            else self.horizon
        )
        y_free = self._calm_free(fz, state, k, eff_h)
        sig = (seg.clone(), auth_mask.clone(), cv_closed.clone())
        need_ref = (
            self._solver is None
            or self._last_sig is None
            or self._eff_h != eff_h
            or not bool((sig[0] == self._last_sig[0]).all())
            or not bool((sig[1] == self._last_sig[1]).all())
            or not bool((sig[2] == self._last_sig[2]).all())
            or (k - self._last_k) >= self.relinearize_every
        )
        if need_ref:
            S = self._wired_sr(fz, state, k, eff_h, y_free, wp_pos, wp_lo, wp_hi, wp_slew, auth_mask)
            integ = (c["integ"] > 0) & (c["prc"] > 0) & (~cv_closed)
            zwr = (scale / bandf) * c["prc"]
            self._solver = DMCSolver(
                S,
                horizon=eff_h,
                move_suppression=self.move_suppression,
                zone_backoff=self.zone_backoff,
                use_steady_layer=True,
                integ=integ,
                zone_weight_ratio=zwr,
                steady_retry_iters=42,
                qp_retry_iters=40,
            )
            self._eff_h = eff_h
            self._last_k = int(k)
            self._last_sig = sig

        assert self._solver is not None
        tgt = torch.where(c["rst"] > 0, t_now["rtgt"], state.target)
        y_free_rel = ((y_free - tgt[:, None, :]) / scale[:, None, :]) * c["prc"][:, None, :]
        z_lo_rel = ((t_now["lo"] - tgt) / scale) * c["zon"]
        z_hi_rel = ((t_now["hi"] - tgt) / scale) * c["zon"]
        u_lo_rel = ((wp_lo - wp_pos) / wp_slew) * auth_mask.to(dt)
        u_hi_rel = ((wp_hi - wp_pos) / wp_slew) * auth_mask.to(dt)
        slew_scale_eff = torch.where(is_outer, torch.ones_like(slew_mult), slew_mult)
        du0 = self._solver.solve(
            y_free_rel,
            y_target=torch.zeros_like(tgt),
            cv_is_tracked=c["trk"],
            cv_is_zone=c["zon"],
            cv_priority=t_now["cvw"],
            cv_mask=c["rowm"],
            z_lo=z_lo_rel,
            z_hi=z_hi_rel,
            u_lo_rel=u_lo_rel,
            u_hi_rel=u_hi_rel,
            mv_mask=auth_mask.to(dt),
            slew_scale=slew_scale_eff,
        )
        a_canon = du0.clamp(-1.0, 1.0) * auth_mask.to(dt)
        if batch.mv_perm is not None:
            return permute_action(a_canon, batch.mv_perm)
        return a_canon


class _WiredVolterraOracleM2:
    """Strictly-causal adapter around `AdaptiveCausalOracleM2(wired_closed_loop=True)` for wired ref building."""

    PRIVILEGED: bool = True
    CAUSAL: bool = True

    def __init__(
        self,
        *,
        horizon: int = 80,
        replan_every: int = 2,
        nonlinear_move_suppression: float = 3.0,
        zone_backoff: float = 0.20,
    ) -> None:
        self._ora = AdaptiveCausalOracleM2(
            horizon=int(horizon),
            replan_every=int(replan_every),
            fast_linear_kernels=True,
            wired_closed_loop=True,
            nonlinear_move_suppression=float(nonlinear_move_suppression),
            zone_backoff=float(zone_backoff),
        )
        self._s_sign: Optional[torch.Tensor] = None

    def reset(self, batch: ProcessBatch) -> None:
        self._ora.reset(batch)
        self._s_sign = torch.ones((batch.n, batch.nmv), dtype=torch.float32, device=batch.device)

    @torch.no_grad()
    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Any) -> torch.Tensor:
        if self._s_sign is None:
            self.reset(batch)
        assert self._s_sign is not None
        mv_mask = obs["mv_mask"]
        mm_t = mv_mask if isinstance(mv_mask, torch.Tensor) else torch.as_tensor(mv_mask, device=batch.device)
        a_raw, _ = self._ora.query(batch, state, int(k), self._s_sign, mm_t.to(device=batch.device, dtype=torch.float32))
        _, a_clip = compute_public_write_auth_and_clip(obs, a_raw, device=batch.device, unbatched=False, use_fp64=True)
        return a_clip.to(device=batch.device, dtype=batch.dtype)


@torch.no_grad()
def _rollout_exact(
    batch: ProcessBatch,
    ctl: Any,
    *,
    steps: int,
    privileged: bool,
    units: str = "physical",
    unpaired: bool = False,
    calm: bool = False,
    initial_state: Optional[SimState] = None,
    start_tick: int = 0,
    probe_schedule: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Run one exact rollout matching both `dev_diag_720` and `hflash.bench.loss.window_loss`."""
    dev = batch.device
    n = batch.n
    nmv = batch.nmv
    k_start = int(start_tick)
    eff_unpaired = bool(unpaired or batch.meta.get("unpaired", False))

    st = initial_state.clone() if initial_state is not None else reset(batch, calm=calm)
    if privileged:
        ctl.reset(batch)
    else:
        spec = batch.public_spec(units=units, unpaired=eff_unpaired)
        ctl.reset(spec)

    probe_len = int(probe_schedule.shape[0]) if probe_schedule is not None else 0
    probe_dev = probe_schedule.to(device=dev, dtype=batch.dtype) if probe_schedule is not None else None

    active_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(torch.float64)
    k_first_b = batch.k_first.to(device=dev, dtype=torch.long)

    eff_loss = torch.zeros(steps, n, dtype=torch.float64, device=dev)
    eff_out = torch.zeros(steps, n, dtype=torch.float64, device=dev)
    failed_any = torch.zeros(n, dtype=torch.bool, device=dev)
    tripped_any = torch.zeros(n, dtype=torch.bool, device=dev)
    stopped = torch.zeros(n, dtype=torch.bool, device=dev)

    for k in range(steps):
        k_abs = k_start + k
        obs = observe(batch, st, k_abs, units=units, unpaired=eff_unpaired)
        if probe_dev is not None and k < probe_len:
            raw_a = probe_dev[k]
        elif privileged:
            raw_a = ctl.act(batch, st, k_abs, obs)
        else:
            raw_a = ctl.act(obs)
        a = _normalize_action(raw_a, n, nmv, dev, batch.dtype)
        bad_action = ~torch.isfinite(a).all(dim=-1)
        st, out = step(batch, st, a, k_abs, guard_mode="adaptive", calm=calm, unpermute=True)
        fail_k = bad_action | out.fail | (~torch.isfinite(out.loss))
        trip_k = out.trip
        failed_any = failed_any | fail_k
        tripped_any = tripped_any | trip_k
        stopped = stopped | fail_k | trip_k
        loss64 = out.loss.to(torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
        eff_loss[k] = torch.where(stopped, torch.full_like(loss64, L_FAIL), loss64)
        out_k = out.outside.to(torch.float64).sum(dim=-1)
        eff_out[k] = torch.where(stopped, active_rows, out_k)

    full_losses: list[float] = []
    scored_losses: list[float] = []
    tot_sc_out = 0.0
    tot_sc_act = 0.0
    for u in range(n):
        kf_rel = max(0, int(k_first_b[u].item()) - k_start)
        fl = float(eff_loss[:, u].mean().item())
        full_losses.append(fl)
        if kf_rel < steps:
            sl = float(eff_loss[kf_rel:steps, u].mean().item())
            tot_sc_out += float(eff_out[kf_rel:steps, u].sum().item())
            tot_sc_act += float(steps - kf_rel) * float(active_rows[u].item())
        else:
            sl = float(L_FAIL) if bool(stopped[u].item()) else 0.0
        scored_losses.append(sl)

    safe_pct = 100.0 * float((~stopped).to(torch.float64).mean().item())
    in_spec_pct = 100.0 * (1.0 - tot_sc_out / tot_sc_act) if tot_sc_act > 0.0 else None
    return {
        "scored_losses": scored_losses,
        "full_losses": full_losses,
        "failed": failed_any.cpu().tolist(),
        "tripped": tripped_any.cpu().tolist(),
        "safe_pct": safe_pct,
        "in_spec_pct": in_spec_pct,
    }


def _build_candidate_ctl(cand_name: str, sub_batch: ProcessBatch) -> tuple[Any, bool]:
    is_mech = bool(sub_batch.mech_groups)
    solver_kw = dict(steady_retry_iters=42, qp_retry_iters=40, on_unconverged="approx")
    if cand_name == "hold":
        return Hold(), False
    if cand_name == "static_mpc":
        return StaticMPC.from_batch(
            sub_batch, horizon=60, horizon_mode="per_unit", robust=is_mech, **solver_kw
        ), False
    if cand_name == "exact_linear_now":
        if is_mech:
            return ExactLinearNow(horizon=40, relinearize_every=20, auto_horizon=False, fast_mech_free=True, **solver_kw), True
        return ExactLinearNow(horizon=60, auto_horizon=True, **solver_kw), True
    if cand_name == "exact_linear_damped":
        if is_mech:
            return ExactLinearNow(horizon=40, move_suppression=3.0, zone_backoff=0.10, relinearize_every=20, auto_horizon=False, fast_mech_free=True, **solver_kw), True
        return ExactLinearNow(horizon=60, move_suppression=3.0, zone_backoff=0.10, auto_horizon=True, **solver_kw), True
    if cand_name == "exact_linear_long":
        sub_h = effective_horizon(sub_batch, 140, seg=0, margin=40, max_horizon=200)
        return ExactLinearNow(horizon=sub_h, move_suppression=4.0, zone_backoff=0.10, relinearize_every=10, auto_horizon=False, **solver_kw), True
    if cand_name == "exact_linear_heavy":
        if is_mech:
            return ExactLinearNow(horizon=40, move_suppression=8.0, zone_backoff=0.10, relinearize_every=15, auto_horizon=False, fast_mech_free=True, **solver_kw), True
        sub_h = effective_horizon(sub_batch, 140, seg=0, margin=40, max_horizon=200)
        return ExactLinearNow(horizon=sub_h, move_suppression=15.0, zone_backoff=0.10, relinearize_every=8, auto_horizon=False, **solver_kw), True
    if cand_name == "exact_linear_smith":
        return ExactLinearNow(
            horizon=60, move_suppression=20.0, zone_backoff=0.10, relinearize_every=15,
            use_steady_layer=False, auto_horizon=False, fast_mech_free=True,
            obs_gain=0.28, integ_l1=0.18, integ_l2=0.008, **solver_kw,
        ), True
    if cand_name == "exact_linear_ultra":
        return ExactLinearNow(
            horizon=60, move_suppression=80.0, zone_backoff=0.10, relinearize_every=20,
            use_steady_layer=False, auto_horizon=False, fast_mech_free=True,
            obs_gain=0.25, integ_l1=0.15, integ_l2=0.005, **solver_kw,
        ), True
    if cand_name == "oracle_nmpc":
        if is_mech:
            return OracleNMPC(horizon=8, iters=3, every=60, linear_horizon=40, auto_horizon=False, **solver_kw), True
        return OracleNMPC(horizon=16, iters=3, every=20, linear_horizon=60, auto_horizon=True, **solver_kw), True
    if cand_name == "wired_exact_m2":
        return WiredExactDMC(horizon=48, move_suppression=2.0, zone_backoff=0.15, relinearize_every=24, auto_horizon=False), True
    if cand_name == "wired_exact_m6":
        return WiredExactDMC(horizon=60, move_suppression=6.0, zone_backoff=0.10, relinearize_every=24, auto_horizon=False), True
    if cand_name == "wired_exact_m20":
        return WiredExactDMC(horizon=80, move_suppression=20.0, zone_backoff=0.10, relinearize_every=30, auto_horizon=False), True
    if cand_name == "wired_volterra_m3":
        return _WiredVolterraOracleM2(horizon=80, replan_every=2, nonlinear_move_suppression=3.0), True
    if cand_name == "wired_volterra_m20":
        return _WiredVolterraOracleM2(horizon=160, replan_every=2, nonlinear_move_suppression=20.0), True
    if cand_name == "wired_volterra_heavy":
        return _WiredVolterraOracleM2(horizon=160, replan_every=2, nonlinear_move_suppression=1000.0), True
    if cand_name == "wired_volterra_ultra":
        return _WiredVolterraOracleM2(horizon=160, replan_every=2, nonlinear_move_suppression=5000.0), True
    raise ValueError(f"Unknown candidate {cand_name!r}")


def _slice_sim_state(st: SimState, idx: int) -> SimState:
    from dataclasses import fields
    idx_t = torch.tensor([int(idx)], dtype=torch.long, device=st.u.device)
    kw: dict[str, Any] = {}
    for f in fields(SimState):
        v = getattr(st, f.name)
        if f.name == "wiring_state":
            kw[f.name] = None if v is None else v.select_units(idx_t)
        elif isinstance(v, torch.Tensor):
            kw[f.name] = v[idx_t].clone()
        else:
            kw[f.name] = v
    return SimState(**kw)


def _run_unit_job(job: tuple[str, int, str, int]) -> dict[str, Any]:
    ctx_key, unit_idx, cand_name, steps = job
    torch.set_num_threads(1)
    ctx = _SHARED_CTX[ctx_key]
    batch: ProcessBatch = ctx["batch"]
    sub = batch.select_units([unit_idx])
    init_st: Optional[SimState] = ctx.get("initial_state")
    sub_st = _slice_sim_state(init_st, unit_idx) if init_st is not None else None
    start_tick = int(ctx.get("start_tick", 0))
    probe_sched: Optional[torch.Tensor] = ctx.get("probe_schedule")
    sub_probe = probe_sched[:, unit_idx : unit_idx + 1, :].clone() if probe_sched is not None else None
    unpaired = bool(ctx.get("unpaired", False))

    ctl, priv = _build_candidate_ctl(cand_name, sub)
    res = _rollout_exact(
        sub,
        ctl,
        steps=steps,
        privileged=priv,
        units="physical",
        unpaired=unpaired,
        calm=False,
        initial_state=sub_st,
        start_tick=start_tick,
        probe_schedule=sub_probe,
    )
    out_rec: dict[str, Any] = {
        "ctx_key": ctx_key,
        "unit": unit_idx,
        "cand": cand_name,
        "scored_loss": float(res["scored_losses"][0]),
        "full_loss": float(res["full_losses"][0]),
        "failed": bool(res["failed"][0]),
        "tripped": bool(res["tripped"][0]),
    }
    if cand_name == "static_mpc":
        out_rec["static_mpc_horizon"] = int(ctl.unit_horizons[0])
        out_rec["static_mpc_horizon_mode"] = str(ctl.horizon_mode)
    return out_rec


def _score_vector(
    losses: Sequence[float],
    hold_losses: Sequence[float],
    oracle_losses: Sequence[float],
    *,
    normalizable: bool,
    suite: str,
) -> Optional[float]:
    if not normalizable:
        return None
    del suite
    return round(_score_per_unit_exact(losses, hold_losses, oracle_losses), 4)


def _assemble_single_suite_ref(
    *,
    suite_name: str,
    batch: ProcessBatch,
    steps: int,
    cands: Sequence[str],
    results: Mapping[tuple[int, str], Mapping[str, Any]],
    omni_scored: Optional[Sequence[float]] = None,
    omni_full: Optional[Sequence[float]] = None,
    omni_safe_pct: Optional[float] = None,
) -> dict[str, Any]:
    n = int(batch.n)
    hold_scored = [float(results[(u, "hold")]["scored_loss"]) for u in range(n)]
    hold_full = [float(results[(u, "hold")]["full_loss"]) for u in range(n)]
    hold_failed = [bool(results[(u, "hold")]["failed"]) for u in range(n)]
    hold_tripped = [bool(results[(u, "hold")]["tripped"]) for u in range(n)]
    hold_safe_pct = 100.0 * sum((not hold_failed[u]) and (not hold_tripped[u]) for u in range(n)) / max(n, 1)

    static_scored = [float(results[(u, "static_mpc")]["scored_loss"]) for u in range(n)]
    static_full = [float(results[(u, "static_mpc")]["full_loss"]) for u in range(n)]
    static_safe_pct = 100.0 * sum(
        (not results[(u, "static_mpc")]["failed"]) and (not results[(u, "static_mpc")]["tripped"]) for u in range(n)
    ) / max(n, 1)
    fallback_unit_hs: Optional[list[int]] = None
    static_horizons: list[int] = []
    for u in range(n):
        rec_u = results[(u, "static_mpc")]
        if "static_mpc_horizon" in rec_u:
            static_horizons.append(int(rec_u["static_mpc_horizon"]))
        else:
            if fallback_unit_hs is None:
                fallback_unit_hs = effective_unit_horizons(batch, 60, seg=0)
            static_horizons.append(int(fallback_unit_hs[u]))
    static_horizon_mode = (
        str(results[(0, "static_mpc")].get("static_mpc_horizon_mode", "per_unit")) if n > 0 else "per_unit"
    )
    static_batch_mode = "per_unit_select"

    oracle_pool = [c for c in cands if c != "hold"]
    oracle_scored: list[float] = []
    oracle_full: list[float] = []
    oracle_failed: list[bool] = []
    oracle_tripped: list[bool] = []
    used_sources: list[str] = []
    for u in range(n):
        best_c = min(oracle_pool, key=lambda c: float(results[(u, c)]["scored_loss"]))
        best_r = results[(u, best_c)]
        if float(results[(u, "hold")]["scored_loss"]) < float(best_r["scored_loss"]):
            best_c = "hold"
            best_r = results[(u, "hold")]
        oracle_scored.append(float(best_r["scored_loss"]))
        oracle_full.append(float(best_r["full_loss"]))
        oracle_failed.append(bool(best_r["failed"]))
        oracle_tripped.append(bool(best_r["tripped"]))
        if best_c not in used_sources:
            used_sources.append(best_c)
    oracle_safe_pct = 100.0 * sum((not oracle_failed[u]) and (not oracle_tripped[u]) for u in range(n)) / max(n, 1)

    ag = audit_suite_anchors(
        hold_scored,
        oracle_scored,
        hold_failed=hold_failed,
        hold_tripped=hold_tripped,
        baseline_losses={"static_mpc": static_scored},
    )
    hf_idx = [i for i, x in enumerate(hold_failed) if x]
    ht_idx = [i for i, x in enumerate(hold_tripped) if x]
    norm_reason: Optional[str] = None
    if hf_idx or ht_idx:
        parts = []
        if hf_idx:
            parts.append(f"hold_failed={hf_idx}")
        if ht_idx:
            parts.append(f"hold_tripped={ht_idx}")
        norm_reason = f"invalid or unsafe Hold baseline ({', '.join(parts)})"
    elif not any(h > o + 1e-12 for h, o in zip(hold_scored, oracle_scored)):
        norm_reason = "no unit has a positive Hold-to-Oracle gap"

    normalizable = norm_reason is None
    tau_floor = float(compute_tau_floor(hold_scored, oracle_scored))

    scores: dict[str, Optional[float]] = {
        "hold": 0.0 if normalizable else None,
        "oracle": _score_vector(oracle_scored, hold_scored, oracle_scored, normalizable=normalizable, suite=suite_name),
        "static_mpc": _score_vector(static_scored, hold_scored, oracle_scored, normalizable=normalizable, suite=suite_name),
    }
    if omni_scored is not None:
        scores["omniplan"] = _score_vector(omni_scored, hold_scored, oracle_scored, normalizable=normalizable, suite=suite_name)

    entry: dict[str, Any] = {
        "status": "scored" if normalizable else "raw_only",
        "normalizable": bool(normalizable),
        "norm_reason": norm_reason,
        "n_units": n,
        "steps": int(steps),
        "batch_sha256": compute_batch_sha256([batch]),
        "batch_digest": BATCH_DIGEST,
        "tau_floor": round(tau_floor, 6),
        "anchor_sources": used_sources,
        "anchor_audit": {"passed": bool(ag.passed), "detail": ag.detail},
        "hold_losses": [round(x, 6) for x in hold_scored],
        "oracle_losses": [round(x, 6) for x in oracle_scored],
        "static_mpc_losses": [round(x, 6) for x in static_scored],
        "hold_full_losses": [round(x, 6) for x in hold_full],
        "oracle_full_losses": [round(x, 6) for x in oracle_full],
        "static_mpc_full_losses": [round(x, 6) for x in static_full],
        "hold_failed": hold_failed,
        "hold_tripped": hold_tripped,
        "hold_tripped_units": ht_idx,
        "hold_failed_units": hf_idx,
        "hold_mean_scored_loss": round(float(np.mean(hold_scored)), 6),
        "oracle_mean_scored_loss": round(float(np.mean(oracle_scored)), 6),
        "static_mpc_mean_scored_loss": round(float(np.mean(static_scored)), 6),
        "hold_mean_loss": round(float(np.mean(hold_full)), 6),
        "oracle_mean_loss": round(float(np.mean(oracle_full)), 6),
        "static_mpc_mean_loss": round(float(np.mean(static_full)), 6),
        "hold_safe_pct": round(hold_safe_pct, 2),
        "oracle_safe_pct": round(oracle_safe_pct, 2),
        "static_mpc_safe_pct": round(static_safe_pct, 2),
        "static_mpc_horizon_mode": static_horizon_mode,
        "static_mpc_batch_mode": static_batch_mode,
        "static_mpc_horizon": static_horizons,
        "scores": scores,
    }
    if omni_scored is not None and omni_full is not None:
        entry["omniplan_losses"] = [round(float(x), 6) for x in omni_scored]
        entry["omniplan_full_losses"] = [round(float(x), 6) for x in omni_full]
        entry["omniplan_mean_scored_loss"] = round(float(np.mean(omni_scored)), 6)
        entry["omniplan_mean_loss"] = round(float(np.mean(omni_full)), 6)
        if omni_safe_pct is not None:
            entry["omniplan_safe_pct"] = round(float(omni_safe_pct), 2)
    return entry


def _extract_omniplan_from_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract per-unit scored_loss, full_loss, and safe_pct from a `dev_diag_720` report."""
    out: dict[str, Any] = {}
    for sname, sres in (report.get("suites") or {}).items():
        if sres.get("kind") == "blind_counterfactual" or "arms" in sres:
            arms_out: dict[str, Any] = {}
            for aname in BLIND_PRIMARY_ARMS:
                arm = (sres.get("arms") or {}).get(aname)
                if not isinstance(arm, Mapping):
                    continue
                flbl = arm["full_window_label"]
                units = arm["units"]
                arms_out[aname] = {
                    "scored": [float(u["windows"][flbl]["scored_loss"]) for u in units],
                    "full": [float(u["windows"][flbl]["loss"]) for u in units],
                    "safe_pct": float(arm["windows"][flbl]["safe_pct"]),
                }
            out[sname] = {"arms": arms_out}
        else:
            flbl = sres["full_window_label"]
            units = sres["units"]
            out[sname] = {
                "scored": [float(u["windows"][flbl]["scored_loss"]) for u in units],
                "full": [float(u["windows"][flbl]["loss"]) for u in units],
                "safe_pct": float(sres["windows"][flbl]["safe_pct"]),
            }
    return out


def _eval_omniplan_mode(model_dir: Path, *, steps: int, n_scale: float) -> dict[str, Any]:
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    spec = importlib.util.spec_from_file_location("modeling_aio_refs", str(model_dir / "modeling_aio.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.load(str(model_dir), device="cpu")
    ctl = mod.Controller(net, device="cpu", amp=False, units="physical")
    suites_out: dict[str, Any] = {}
    for sname in DEFAULT_SUITE_ORDER:
        t_s = time.time()
        suites_out[sname] = evaluate_suite_720(
            sname,
            ctl,
            steps=steps,
            n_scale=n_scale,
            device="cpu",
            units="physical",
            calm=False,
            use_frozen_pack=False,
        )
        print(f"  [omniplan steps={steps}] {sname:<22} done in {time.time()-t_s:.1f}s", flush=True)
    torch.set_num_threads(1)
    return _extract_omniplan_from_report({"suites": suites_out})


def build_mode_refs(
    mode_name: str,
    *,
    steps: int,
    n_scale: float,
    max_workers: int,
    omni_data: Optional[Mapping[str, Any]] = None,
    packs_dir: Optional[Path] = None,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"=== Building Pure-DEV refs [{mode_name}] (steps={steps}, n_scale={n_scale}, workers={max_workers}) ===", flush=True)
    _SHARED_CTX.clear()

    suite_batches: dict[str, ProcessBatch] = {}
    suite_cands: dict[str, list[str]] = {}
    jobs: list[tuple[str, int, str, int]] = []

    for sname in DEFAULT_SUITE_ORDER:
        spec = DEV_DIAG_SUITES[sname]
        b = build_dev_diag_batch(sname, n_scale=n_scale, steps=steps, device="cpu", use_frozen_pack=False)
        suite_batches[sname] = b
        if packs_dir is not None:
            pinfo = freeze_dev_diag_pack(b, mode_key=mode_name, suite_name=sname, packs_dir=packs_dir)
            print(
                f"  [{mode_name}] froze canonical pack {sname:<22} -> {pinfo['path']} "
                f"({pinfo['size_bytes'] / 1024.0:.1f} KB, backend={pinfo['backend']})",
                flush=True,
            )
        if spec.kind == "blind_counterfactual":
            eff_probe_steps = 16 if steps >= 64 else max(4, min(16, steps // 4))
            eff_probe_steps = max(2, min(eff_probe_steps, steps - 1))
            eff_pre_steps = 32 if steps >= 32 else max(8, steps)
            cold_st = reset(b, calm=False)
            pre_bundle = _generate_blind_prehistory(
                b,
                prehistory_steps=eff_pre_steps,
                probe_amp=0.25,
                units="physical",
                calm=False,
                initial_state=cold_st,
            )
            in_ep_probe = _build_orthogonal_probe_schedule(b, probe_steps=eff_probe_steps, amp=0.25)
            arm_defs = {
                "real_history": dict(
                    batch=b,
                    initial_state=pre_bundle["handover_state"],
                    start_tick=int(pre_bundle["handover_tick"]),
                    probe_schedule=None,
                    unpaired=True,
                ),
                "no_probe": dict(batch=b, initial_state=cold_st, start_tick=0, probe_schedule=None, unpaired=True),
                "allow_probe": dict(batch=b, initial_state=cold_st, start_tick=0, probe_schedule=in_ep_probe, unpaired=True),
            }
            cands = ["hold", "static_mpc", "exact_linear_now", "exact_linear_damped", "oracle_nmpc", "exact_linear_long", "exact_linear_heavy"]
            suite_cands[sname] = cands
            for aname, actx in arm_defs.items():
                ckey = f"{sname}::{aname}"
                _SHARED_CTX[ckey] = actx
                for u in range(b.n):
                    for c in cands:
                        jobs.append((ckey, u, c, steps))
        elif spec.kind == "mech_train6":
            cands = [
                "hold",
                "static_mpc",
                "exact_linear_now",
                "exact_linear_damped",
                "exact_linear_heavy",
                "exact_linear_smith",
                "exact_linear_ultra",
                "oracle_nmpc",
            ]
            suite_cands[sname] = cands
            _SHARED_CTX[sname] = dict(batch=b, unpaired=False)
            for u in range(b.n):
                for c in cands:
                    jobs.append((sname, u, c, steps))
        elif spec.kind in ("wired_normal", "fault_wired"):
            cands = [
                "hold",
                "static_mpc",
                "exact_linear_now",
                "exact_linear_damped",
                "wired_exact_m2",
                "wired_exact_m6",
                "wired_exact_m20",
                "wired_volterra_m3",
                "wired_volterra_m20",
                "wired_volterra_heavy",
                "wired_volterra_ultra",
            ]
            suite_cands[sname] = cands
            _SHARED_CTX[sname] = dict(batch=b, unpaired=False)
            for u in range(b.n):
                for c in cands:
                    jobs.append((sname, u, c, steps))
        else:
            cands = [
                "hold",
                "static_mpc",
                "exact_linear_now",
                "exact_linear_damped",
                "oracle_nmpc",
                "exact_linear_long",
                "exact_linear_heavy",
            ]
            suite_cands[sname] = cands
            _SHARED_CTX[sname] = dict(batch=b, unpaired=False)
            for u in range(b.n):
                for c in cands:
                    jobs.append((sname, u, c, steps))

    # Sort slowest suites/candidates first so all workers finish together without tail stragglers.
    def _job_priority(j: tuple[str, int, str, int]) -> tuple[int, int]:
        ck, _u, cn, _st = j
        s_prio = 0 if "mech" in ck else (1 if "48x20" in ck else (2 if "wired" in ck or "fault" in ck else (3 if "24x10" in ck else 4)))
        c_prio = 0 if ("nmpc" in cn or "wired_exact" in cn) else (1 if ("long" in cn or "heavy" in cn) else 2)
        return (s_prio, c_prio)

    jobs.sort(key=_job_priority)
    grouped: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
    done_cnt = 0
    if int(max_workers) <= 1:
        print(f"  Running {len(jobs)} unit-candidate jobs in-process (workers=1)...", flush=True)
        for j in jobs:
            res = _run_unit_job(j)
            grouped.setdefault(res["ctx_key"], {})[(res["unit"], res["cand"])] = res
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(jobs):
                print(f"  [{mode_name}] progress {done_cnt}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  Dispatching {len(jobs)} unit-candidate jobs across {max_workers} forked workers...", flush=True)
        ctx = mp.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_run_unit_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                grouped.setdefault(res["ctx_key"], {})[(res["unit"], res["cand"])] = res
                done_cnt += 1
                if done_cnt % 50 == 0 or done_cnt == len(jobs):
                    print(f"  [{mode_name}] progress {done_cnt}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    suites_refs: dict[str, Any] = {}
    scored_suites: list[str] = []
    raw_only_suites: list[str] = []

    for sname in DEFAULT_SUITE_ORDER:
        spec = DEV_DIAG_SUITES[sname]
        b = suite_batches[sname]
        cands = suite_cands[sname]
        if spec.kind == "blind_counterfactual":
            arm_refs: dict[str, Any] = {}
            for aname in BLIND_PRIMARY_ARMS:
                ckey = f"{sname}::{aname}"
                om_arm = ((omni_data or {}).get(sname) or {}).get("arms", {}).get(aname)
                arm_refs[aname] = _assemble_single_suite_ref(
                    suite_name=f"{sname}:{aname}",
                    batch=b,
                    steps=steps,
                    cands=cands,
                    results=grouped[ckey],
                    omni_scored=om_arm["scored"] if om_arm else None,
                    omni_full=om_arm["full"] if om_arm else None,
                    omni_safe_pct=om_arm["safe_pct"] if om_arm else None,
                )
            all_norm = all(arm_refs[a]["normalizable"] for a in BLIND_PRIMARY_ARMS)
            norm_reason = None if all_norm else "; ".join(
                f"{a}: {arm_refs[a]['norm_reason']}" for a in BLIND_PRIMARY_ARMS if not arm_refs[a]["normalizable"]
            )
            scores_b: dict[str, Optional[float]] = {}
            for k_sc in ("hold", "oracle", "static_mpc", "omniplan"):
                vals = [arm_refs[a]["scores"].get(k_sc) for a in BLIND_PRIMARY_ARMS]
                if all_norm and all(v is not None for v in vals):
                    scores_b[k_sc] = round(float(np.mean([float(v) for v in vals])), 4)
                elif k_sc != "omniplan":
                    scores_b[k_sc] = None
            entry_b: dict[str, Any] = {
                "status": "scored" if all_norm else "raw_only",
                "normalizable": bool(all_norm),
                "norm_reason": norm_reason,
                "n_units": int(b.n),
                "steps": int(steps),
                "batch_sha256": compute_batch_sha256([b]),
                "batch_digest": BATCH_DIGEST,
                "primary_arms": list(BLIND_PRIMARY_ARMS),
                "arms": arm_refs,
                "hold_mean_scored_loss": round(float(np.mean([arm_refs[a]["hold_mean_scored_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "oracle_mean_scored_loss": round(float(np.mean([arm_refs[a]["oracle_mean_scored_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "static_mpc_mean_scored_loss": round(float(np.mean([arm_refs[a]["static_mpc_mean_scored_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "hold_mean_loss": round(float(np.mean([arm_refs[a]["hold_mean_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "oracle_mean_loss": round(float(np.mean([arm_refs[a]["oracle_mean_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "static_mpc_mean_loss": round(float(np.mean([arm_refs[a]["static_mpc_mean_loss"] for a in BLIND_PRIMARY_ARMS])), 6),
                "hold_safe_pct": round(float(np.mean([arm_refs[a]["hold_safe_pct"] for a in BLIND_PRIMARY_ARMS])), 2),
                "oracle_safe_pct": round(float(np.mean([arm_refs[a]["oracle_safe_pct"] for a in BLIND_PRIMARY_ARMS])), 2),
                "static_mpc_safe_pct": round(float(np.mean([arm_refs[a]["static_mpc_safe_pct"] for a in BLIND_PRIMARY_ARMS])), 2),
                "static_mpc_horizon_mode": arm_refs[BLIND_PRIMARY_ARMS[0]]["static_mpc_horizon_mode"],
                "static_mpc_batch_mode": arm_refs[BLIND_PRIMARY_ARMS[0]]["static_mpc_batch_mode"],
                "static_mpc_horizon": list(arm_refs[BLIND_PRIMARY_ARMS[0]]["static_mpc_horizon"]),
                "tau_floor": round(float(np.mean([arm_refs[a]["tau_floor"] for a in BLIND_PRIMARY_ARMS])), 6),
                "scores": scores_b,
            }
            if all("omniplan_mean_loss" in arm_refs[a] for a in BLIND_PRIMARY_ARMS):
                entry_b["omniplan_mean_scored_loss"] = round(float(np.mean([arm_refs[a]["omniplan_mean_scored_loss"] for a in BLIND_PRIMARY_ARMS])), 6)
                entry_b["omniplan_mean_loss"] = round(float(np.mean([arm_refs[a]["omniplan_mean_loss"] for a in BLIND_PRIMARY_ARMS])), 6)
                if all("omniplan_safe_pct" in arm_refs[a] for a in BLIND_PRIMARY_ARMS):
                    entry_b["omniplan_safe_pct"] = round(float(np.mean([arm_refs[a]["omniplan_safe_pct"] for a in BLIND_PRIMARY_ARMS])), 2)
            suites_refs[sname] = entry_b
        else:
            om_s = (omni_data or {}).get(sname)
            suites_refs[sname] = _assemble_single_suite_ref(
                suite_name=sname,
                batch=b,
                steps=steps,
                cands=cands,
                results=grouped[sname],
                omni_scored=om_s["scored"] if om_s else None,
                omni_full=om_s["full"] if om_s else None,
                omni_safe_pct=om_s["safe_pct"] if om_s else None,
            )

        sr = suites_refs[sname]
        if sr["normalizable"]:
            scored_suites.append(sname)
        else:
            raw_only_suites.append(sname)
        sc = sr["scores"]
        print(
            f"  [{mode_name}] {sname:<22} status={sr['status']:<8} "
            f"hold={sr['hold_mean_scored_loss']:7.2f} (safe={sr['hold_safe_pct']:5.1f}%) | "
            f"oracle={sr['oracle_mean_scored_loss']:6.2f} (sc={sc.get('oracle')}) | "
            f"static_mpc={sr['static_mpc_mean_scored_loss']:6.2f} (sc={sc.get('static_mpc')}) | "
            f"omniplan={sr.get('omniplan_mean_scored_loss')} (sc={sc.get('omniplan')})",
            flush=True,
        )

    def _mean_scored(key: str) -> Optional[float]:
        vals = [suites_refs[s]["scores"].get(key) for s in scored_suites]
        clean = [float(v) for v in vals if v is not None]
        return round(float(np.mean(clean)), 2) if len(clean) == len(scored_suites) and clean else None

    def _mean_safe(field: str) -> Optional[float]:
        vals = [suites_refs[s].get(field) for s in DEFAULT_SUITE_ORDER]
        clean = [float(v) for v in vals if v is not None]
        return round(float(np.mean(clean)), 2) if clean else None

    summary = {
        "n_scored_suites": len(scored_suites),
        "n_raw_only_suites": len(raw_only_suites),
        "hold_score": 0.0,
        "oracle_anchor": 100.0,
        "oracle_eval_score": _mean_scored("oracle"),
        "static_mpc_score": _mean_scored("static_mpc"),
        "omniplan_score": _mean_scored("omniplan"),
        "hold_safe_pct": _mean_safe("hold_safe_pct"),
        "oracle_safe_pct": _mean_safe("oracle_safe_pct"),
        "static_mpc_safe_pct": _mean_safe("static_mpc_safe_pct"),
        "omniplan_safe_pct": _mean_safe("omniplan_safe_pct"),
    }
    print(f"=== [{mode_name}] SUMMARY ({time.time()-t0:.1f}s): {json.dumps(summary)} ===", flush=True)
    _SHARED_CTX.clear()
    return {
        "steps": int(steps),
        "n_scale": float(n_scale),
        "scored_suites": scored_suites,
        "raw_only_suites": raw_only_suites,
        "summary": summary,
        "suites": suites_refs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build authoritative Pure-DEV Hflash-Bench 0-100 reference baselines.")
    ap.add_argument("--out", type=Path, default=Path("aio/m4/dev_bench_refs.json"))
    ap.add_argument(
        "--packs-dir",
        type=Path,
        default=None,
        help="Directory for canonical frozen DEV .npz packs (default: <out.parent>/dev_packs).",
    )
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    ap.add_argument(
        "--omniplan-dir",
        type=Path,
        default=Path.home() / ".cache/huggingface/hub/models--M3rcyzzz--AIO1/snapshots" / DEFAULT_OMNIPLAN_REV,
    )
    ap.add_argument("--omniplan-full720-json", type=Path, default=None)
    args = ap.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    audit = verify_dev_diag_disjointness()

    omni_full: Optional[dict[str, Any]] = None
    omni_screen: Optional[dict[str, Any]] = None
    if args.omniplan_full720_json is not None and args.omniplan_full720_json.is_file():
        print(f"Loading verified OmniPlan full_720 report from {args.omniplan_full720_json}", flush=True)
        omni_full = _extract_omniplan_from_report(json.loads(args.omniplan_full720_json.read_text(encoding="utf-8")))
    elif args.omniplan_dir.is_dir():
        print(f"Evaluating OmniPlan ({args.omniplan_dir.name}) on full_720...", flush=True)
        omni_full = _eval_omniplan_mode(args.omniplan_dir, steps=720, n_scale=1.0)

    if args.omniplan_dir.is_dir():
        print(f"Evaluating OmniPlan ({args.omniplan_dir.name}) on screen_384...", flush=True)
        omni_screen = _eval_omniplan_mode(args.omniplan_dir, steps=384, n_scale=0.5)

    packs_dir = args.packs_dir if args.packs_dir is not None else (args.out.parent / "dev_packs")
    modes = {
        "screen_384": build_mode_refs(
            "screen_384",
            steps=384,
            n_scale=0.5,
            max_workers=args.workers,
            omni_data=omni_screen,
            packs_dir=packs_dir,
        ),
        "full_720": build_mode_refs(
            "full_720",
            steps=720,
            n_scale=1.0,
            max_workers=args.workers,
            omni_data=omni_full,
            packs_dir=packs_dir,
        ),
    }

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "hflash_scale_version": BENCH_VERSION,
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "units": "physical",
        "calm": False,
        "static_mpc_horizon_mode": "per_unit",
        "static_mpc_batch_mode": "per_unit_select",
        "anti_overfit_audit": audit,
        "omniplan_revision": DEFAULT_OMNIPLAN_REV if (omni_full or omni_screen) else None,
        "modes": modes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(dumps_strict(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"Wrote strict RFC-8259 Pure-DEV bench refs -> {args.out} ({args.out.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
