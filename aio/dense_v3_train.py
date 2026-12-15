"""DenseAPC v3 High-Throughput Black-Box RL Trainer (`aio.dense_v3_train`):
  1. High-throughput GPU simulation (`B=64/32/16` linear on GPU, stiff ODE `mech-dev` stepped strictly
     on CPU with GPU policy inference — eliminating CUDA tiny-kernel ODE stalls).
  2. Training-side ONLY strictly-causal Oracle (`FastCausalOracle` wrapping `ExactLinearNow`,
     auto-horizon up to 200 covering `dead=128`, replan-every-4 multi-step receding horizon,
     O(1) free-response recursion with periodic calm resync — zero future foresight, 100% discarded
     at deployment).
  3. True Long-Horizon Cloned-Tree Parallel Branch RL (`collect_cloned_tree_rl`):
     Uses `hflash.step_pure` + `ProcessBatch.select_units` + `clone_expand_policy_state` to fork
     hard/blind units into `K=8` parallel CRN branches over `H_fork=160` steps (> `dead_max=128`),
     computing exact zero-bootstrap per-step CRN advantages, exact Causal Oracle return gaps,
     clipped PPO/GRPO updates, and Best-of-K realizable self-imitation (AWR).
  4. Rich World-Model + Multi-Step Plan auxiliary supervision (`AuxWorldHeadsV3`) + hybrid
     `MuonAdamW` optimization with micro-batched gradient accumulation and EMA evaluation on the
     exact frozen 720-step 8-track `AIOGym Bench`.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import hflash
from aio.dense_train import (
    DEFAULT_CANARY_SUITES_720,
    FULL_8TRACK_SUITES_720,
    _cosine_lr,
    _maybe_sleep_quiet_hours,
    _maybe_trim_cuda_cache,
    soft_update,
)
from aio.dense_v3 import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    AuxWorldHeadsV3,
    DenseAPCControllerV3,
    DenseAPCNetV3,
    PolicyStateV3,
    clone_expand_policy_state,
    encode_public_obs,
    extract_privileged_snapshot,
    save_dense_v3_ckpt,
    symlog,
)
from aio.nodiff_env import (
    AsyncBatchPrefetcher,
    NoDiffEnvFactory,
    ReadyBatch,
    assert_zero_leakage,
    parse_size_weights,
)
from aio.train import MuonAdamW
from aio.frozen_eval import (
    bench_eval_id,
    format_bench_summary_line,
    load_eval_track_detailed,
    preflight_bench_suites,
    require_selectable_bench_preflight,
    resume_best,
    summarize_bench_eval,
    summarize_raw_track_result,
)
from hflash.bench.runner import PublicRunner
from hflash.bench.scale import per_unit_recovery
from hflash.control.dmc import DMCSolver, StepResponseModel, effective_horizon, step_responses
from hflash.control.oracle import ExactLinearNow, _active_actuator_faults
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import permute_action


# ==============================================================================
# 0. Helpers: SimState Slicing, Size-Invariant Policy Log-Prob & MuonAdamW
# ==============================================================================
def slice_sim_state(st: SimState, idx: torch.Tensor) -> SimState:
    """Slice or repeat-expand a `SimState` along batch axis 0 without mutating the original."""
    idx_d = idx.to(device=st.u.device, dtype=torch.long)
    return SimState(
        **{
            f.name: (getattr(st, f.name)[idx_d].clone() if getattr(st, f.name) is not None else None)
            for f in dataclasses.fields(st)
        }
    )


def _cuda_sync_yield(device: torch.device, yield_ms: float = 0.0) -> None:
    """Drain CUDA stream and sleep briefly ONLY when WDDM yielding is requested (`yield_ms > 0`).
    On native Linux CUDA (`yield_ms <= 0`), skip forced stream syncs to avoid pipeline stalls."""
    if device.type == "cuda" and float(yield_ms) > 0.0:
        torch.cuda.synchronize(device)
        time.sleep(float(yield_ms) * 1e-3)


def _mv_mean_log_prob(
    a_raw: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    mv_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-MV mean Gaussian log-prob & entropy on pre-tanh `a_raw` (size-invariant across 5..20 MVs)."""
    std = log_std.exp()
    var = std * std
    lp_j = -0.5 * (((a_raw - mu) ** 2) / var.clamp_min(1e-8) + 2.0 * log_std + math.log(2.0 * math.pi))
    ent_j = log_std + 0.5 * (1.0 + math.log(2.0 * math.pi))
    den = mv_mask.sum(dim=-1).clamp_min(1.0)
    return (lp_j * mv_mask).sum(dim=-1) / den, (ent_j * mv_mask).sum(dim=-1) / den


def build_muon_adamw(
    policy: DenseAPCNetV3,
    aux: AuxWorldHeadsV3,
    *,
    lr: float,
    weight_decay: float = 1e-2,
    muon_mom: float = 0.95,
    muon_lr_mult: float = 4.0,
    routing_lr_mult: float = 6.0,
    opt_kind: str = "muon",
) -> torch.optim.Optimizer:
    """Hybrid Muon (2D Transformer/pair/FFN hidden weights, Moonlight-matched 4x LR) or pure decoupled AdamW."""
    use_muon = str(opt_kind).lower() == "muon"
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    adam_routing: list[nn.Parameter] = []

    routing_keys = (
        "lag_bias",
        "lag_pair_bias",
        "pair_bias",
        "z_edge_bias",
        "log_n_scale",
        "decay_logits",
        "cv_gate",
        "att_c2m",
        "att_m2c",
        "pv_att_",
        "z_lag_bias",
        "mu_gate",
        "pair_axial",
        "z_mv_",
        "z_cv_",
        "mv_gram",
        "gram_",
        "z_gram_bias",
        "plant_gate",
        "pair_mem_mid",
    )
    non_muon_prefixes = (
        "cv_enc",
        "mv_enc",
        "type_emb",
        "gru",
        "mu_coarse",
        "mu_fine",
        "mu_gate",
        "plant_gate",
        "log_std_head",
    )

    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in routing_keys):
            adam_routing.append(p)
        elif use_muon and p.ndim == 2 and not name.startswith(non_muon_prefixes) and min(p.shape) >= 16:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    for name, p in aux.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "kind": "muon",
                "lr": lr * muon_lr_mult,
                "lr_mult": muon_lr_mult,
                "weight_decay": weight_decay,
                "momentum": muon_mom,
            }
        )
    if adam_decay:
        groups.append({"params": adam_decay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "kind": "adamw", "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0})
    if adam_routing:
        groups.append(
            {
                "params": adam_routing,
                "kind": "adamw",
                "lr": lr * routing_lr_mult,
                "lr_mult": routing_lr_mult,
                "weight_decay": 0.0,
            }
        )
    if not use_muon:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    return MuonAdamW(groups, lr=lr)


def _set_opt_lr(opt: MuonAdamW, base_lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(base_lr) * float(pg.get("lr_mult", 1.0))


# ==============================================================================
# 1. Fast Strictly-Causal Oracle (Training-Side ONLY, Zero Future Foresight)
# ==============================================================================
def _shift_step_response(S: torch.Tensor, P: int, integ: torch.Tensor) -> Optional[torch.Tensor]:
    if S is None or S.shape[-1] == 0:
        return None
    S_last = torch.where(integ[:, None, :, None], 2.0 * S[:, P : P + 1] - S[:, P - 1 : P], S[:, P : P + 1])
    return torch.cat((S[:, 1 : P + 1], S_last), dim=1).contiguous()


class FastCausalOracle:
    """High-throughput strictly causal Oracle teacher (>3,000 steps/s, ~98 median on AIOGym Bench).

    - Runs 100% under `torch.no_grad()`, strictly causal (`batch.freeze_at(k)` only).
    - Uses fixed-cadence `relinearize_every` (avoiding the B=64 birthday-paradox stall of
      per-unit `seg_changed` full-batch relinearizations), exact O(1) causal superposition
      over realized MV + measured DV + unmeasured load (`S @ du + [Sd, Sq] @ dd`) with a
      damped Smith observer (`0.35 / 0.20 / 0.005`), and solves an `H_plan`-step QP once
      every `replan_every` steps.
    - Returns BOTH the immediate optimal move `a_can (B, nmv)` (canonical policy frame via `s_sign`)
      AND multi-step target plan velocities `(B, nmv, 4)` at horizons `(1, 3, 8, 16)`.
    """

    PLAN_OFFSETS: tuple[int, ...] = (1, 3, 8, 16)

    def __init__(
        self,
        *,
        horizon: int = 60,
        replan_every: int = 2,
        relinearize_every: int = 16,
        calm_sync_every: int = 0,
        move_suppression: float = 1.6,
        mech_move_suppression: float = 2.2,
        zone_backoff: float = 0.20,
        obs_gain: float = 0.55,
        integ_l1: float = 0.40,
        integ_l2: float = 0.015,
    ) -> None:
        self.horizon = int(horizon)
        self.replan_every = max(1, int(replan_every))
        self.relinearize_every = max(1, int(relinearize_every))
        self.calm_sync_every = max(0, int(calm_sync_every))
        self.move_suppression = float(move_suppression)
        self.mech_move_suppression = float(mech_move_suppression)
        self.zone_backoff = float(zone_backoff)
        self.obs_gain = float(obs_gain)
        self.integ_l1 = float(integ_l1)
        self.integ_l2 = float(integ_l2)

        self._ex: Optional[ExactLinearNow] = None
        self._is_mech: bool = False
        self._sr: Optional[StepResponseModel] = None
        self._solver: Optional[DMCSolver] = None
        self._S_sh: Optional[torch.Tensor] = None
        self._Sdq_sh: Optional[torch.Tensor] = None
        self._yf: Optional[torch.Tensor] = None
        self._prev_u: Optional[torch.Tensor] = None
        self._prev_d: Optional[torch.Tensor] = None
        self._last_step_k: int = -10**9
        self._last_relin_k: int = -10**9
        self._plan_u: Optional[torch.Tensor] = None  # (H_plan, B, nmv) canonical MV positions
        self._last_plan_k: int = -10**9
        self._h_plan: int = max(self.replan_every + 1, max(self.PLAN_OFFSETS) + 2)

    def reset(self, batch: ProcessBatch) -> None:
        self._is_mech = len(batch.mech_groups) > 0
        ms = self.mech_move_suppression if self._is_mech else self.move_suppression
        self._ex = ExactLinearNow(
            horizon=self.horizon,
            move_suppression=ms,
            zone_backoff=self.zone_backoff,
            relinearize_every=self.relinearize_every,
            auto_horizon=True,
            fast_mech_free=True,
            obs_gain=self.obs_gain,
            integ_l1=self.integ_l1,
            integ_l2=self.integ_l2,
        )
        self._ex.reset(batch)
        self._sr = None
        self._solver = None
        self._S_sh = None
        self._Sdq_sh = None
        self._yf = None
        self._prev_u = None
        self._prev_d = None
        self._last_step_k = -10**9
        self._last_relin_k = -10**9
        self._plan_u = None
        self._last_plan_k = -10**9

    def _update_free_response(
        self,
        fz: ProcessBatch,
        state: SimState,
        k: int,
    ) -> torch.Tensor:
        assert self._sr is not None and self._solver is not None and self._ex is not None
        P = self._solver.P
        dev, dt = state.yt.device, state.yt.dtype
        B, ncv = state.yt.shape
        integ = self._sr.integ.to(dev)

        need_calm = (
            not self._is_mech
            and self.calm_sync_every > 0
            and (self._yf is None or (k % self.calm_sync_every == 0))
        )
        if need_calm:
            yf_c = self._ex._calm_free_response(fz, state, k, P)
            self._yf = torch.cat((state.yt[:, None, :], yf_c), dim=1)
            self._prev_u = state.xv.clone()
            self._prev_d = state.d.clone() if state.d is not None else None
            self._last_step_k = int(k)
            return yf_c

        if (
            self._yf is None
            or self._prev_u is None
            or self._yf.shape != (B, P + 1, ncv)
            or k != self._last_step_k + 1
        ):
            self._yf = state.yt[:, None, :].expand(B, P + 1, ncv).clone()
            self._prev_u = state.xv.clone()
            self._prev_d = state.d.clone() if state.d is not None else None
            self._last_step_k = int(k)
            return self._yf[:, 1:]

        tail_sr = self._yf[:, -1:]
        tail_ig = 2.0 * self._yf[:, -1:] - self._yf[:, -2:-1]
        tail = torch.where(integ[:, None, :], tail_ig, tail_sr)
        yf = torch.cat((self._yf[:, 1:], tail), dim=1)

        if self._S_sh is not None:
            yf = yf + torch.einsum("blij,bj->bli", self._S_sh, state.xv - self._prev_u)
        if (
            self._Sdq_sh is not None
            and state.d is not None
            and self._prev_d is not None
            and state.d.shape[-1] == self._Sdq_sh.shape[-1]
        ):
            yf = yf + torch.einsum("blij,bj->bli", self._Sdq_sh, state.d - self._prev_d)

        innov = state.yt - yf[:, 0]
        t_grid = torch.arange(P + 1, dtype=dt, device=dev)[None, :, None]
        sr_corr = (self.obs_gain * innov)[:, None, :]
        ig_corr = (self.integ_l1 * innov)[:, None, :] + (self.integ_l2 * innov)[:, None, :] * t_grid
        yf = yf + torch.where(integ[:, None, :], ig_corr, sr_corr)

        self._yf = yf
        self._prev_u = state.xv.clone()
        self._prev_d = state.d.clone() if state.d is not None else None
        self._last_step_k = int(k)
        return yf[:, 1:]

    @torch.no_grad()
    def query(
        self,
        batch: ProcessBatch,
        state: SimState,
        k: int,
        s_sign_pub: torch.Tensor,
        mv_mask_pub: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(a_can (B, nmv), a_plan_can (B, nmv, 4))` in policy canonical direct-acting frame."""
        if self._ex is None:
            self.reset(batch)
        assert self._ex is not None
        dev = batch.device
        fz = batch.freeze_at(k)
        ms = self.mech_move_suppression if self._is_mech else self.move_suppression

        if self._solver is None or (k - self._last_relin_k) >= self.relinearize_every:
            eff_h = effective_horizon(fz, self.horizon, seg=0, margin=40, max_horizon=200)
            sr = step_responses(fz, seg=0, k=0, horizon=eff_h, state=state, apply_public_perm=False)
            solver = DMCSolver(
                sr.S_pub,
                horizon=eff_h,
                move_suppression=ms,
                zone_backoff=self.zone_backoff,
                use_steady_layer=True,
                integ=sr.integ,
                zone_weight_ratio=sr.zone_weight_ratio_pub,
            )
            P = solver.P
            integ = sr.integ.to(dev)
            dt_y = state.yt.dtype
            self._sr = sr
            self._solver = solver
            self._S_sh = _shift_step_response(sr.S.to(dev, dt_y), P, integ)
            if sr.Sd.shape[-1] + sr.Sq.shape[-1] > 0:
                Sdq = torch.cat((sr.Sd, sr.Sq), dim=-1).to(dev, dt_y)
                self._Sdq_sh = _shift_step_response(Sdq, P, integ)
            else:
                self._Sdq_sh = None
            self._last_relin_k = int(k)

        assert self._solver is not None
        y_free_raw = self._update_free_response(fz, state, k)

        need_solve = self._plan_u is None or (k - self._last_plan_k) >= self.replan_every
        if need_solve:
            c = fz.c
            t_task = fz.task(torch.zeros(fz.n, dtype=torch.long, device=dev))
            scale = t_task["scale"].clamp_min(1e-12)
            tgt = state.target
            y_free_rel = (y_free_raw - tgt[:, None, :]) / scale[:, None, :]
            z_lo_rel = (t_task["lo"] - tgt) / scale
            z_hi_rel = (t_task["hi"] - tgt) / scale
            slew = c["slew"].clamp_min(1e-12)
            u_lo_rel = (t_task["ulo"] - state.u) / slew
            u_hi_rel = (t_task["uhi"] - state.u) / slew
            stick_mv, _ = _active_actuator_faults(fz)
            mvm_eff = c["mvm"] * (~stick_mv).to(fz.dtype)

            X_slew = self._solver.solve(
                y_free_rel,
                y_target=torch.zeros_like(tgt),
                cv_is_tracked=c["trk"],
                cv_is_zone=c["zon"],
                cv_priority=t_task["cvw"],
                cv_mask=c["rowm"],
                z_lo=z_lo_rel,
                z_hi=z_hi_rel,
                u_lo_rel=u_lo_rel,
                u_hi_rel=u_hi_rel,
                mv_mask=mvm_eff,
                slew_scale=1.0,
                full_plan=True,
            )
            u_knots = torch.minimum(
                torch.maximum(state.u[:, None, :] + X_slew * slew[:, None, :], t_task["ulo"][:, None, :]),
                t_task["uhi"][:, None, :],
            )
            mt = torch.tensor(self._solver.MT, device=dev, dtype=torch.long)
            j_idx = (torch.searchsorted(mt, torch.arange(self._h_plan, device=dev), right=True) - 1).clamp_min(0)
            self._plan_u = u_knots[:, j_idx, :].transpose(0, 1).contiguous()
            self._last_plan_k = int(k)

        assert self._plan_u is not None
        off = min(max(0, k - self._last_plan_k), self._plan_u.shape[0] - 1)
        c = batch.c
        stick_mv, slew_mult = _active_actuator_faults(fz)
        slew_eff = (c["slew"] * slew_mult).clamp_min(1e-12)
        mvm_eff = c["mvm"] * (~stick_mv).to(batch.dtype)

        a_plant_0 = ((self._plan_u[off] - state.u) / slew_eff).clamp(-1.0, 1.0) * mvm_eff
        a_pub_0 = permute_action(a_plant_0, batch.mv_perm) if batch.mv_perm is not None else a_plant_0
        s_dev = s_sign_pub.to(device=dev, dtype=torch.float32)
        mm_dev = mv_mask_pub.to(device=dev, dtype=torch.float32)
        a_can_0 = (a_pub_0.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)

        plan_list = []
        for df in self.PLAN_OFFSETS:
            idx_f = min(off + df, self._plan_u.shape[0] - 1)
            a_df = ((self._plan_u[idx_f] - state.u) / (float(df) * slew_eff)).clamp(-1.0, 1.0) * mvm_eff
            a_df_pub = permute_action(a_df, batch.mv_perm) if batch.mv_perm is not None else a_df
            plan_list.append((a_df_pub.float() * s_dev * mm_dev).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0))
        a_plan_can = torch.stack(plan_list, dim=-1)  # (B, nmv, 4)
        return a_can_0, a_plan_can

    @torch.no_grad()
    def ensure_linearized(self, batch: ProcessBatch, state: SimState, k: int) -> None:
        """Refresh `self._sr` local linearization without running the QP solver (e.g. for mech PRBS Jacobian ID)."""
        if self._ex is None:
            self.reset(batch)
        if self._sr is None or (k - self._last_relin_k) >= self.relinearize_every:
            fz = batch.freeze_at(k)
            eff_h = effective_horizon(fz, self.horizon, seg=0, margin=40, max_horizon=200)
            self._sr = step_responses(fz, seg=0, k=0, horizon=eff_h, state=state, apply_public_perm=False)
            self._last_relin_k = int(k)

    @torch.no_grad()
    def current_keff_public(
        self,
        batch: ProcessBatch,
        s_sign_pub: torch.Tensor,
        mv_mask_pub: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Exact local MIMO Jacobian `(B, ncv, nmv)` in `(y / bandf) per (du / slew)` canonical public frame."""
        if self._sr is None:
            return None
        sr = self._sr
        g = sr.gain_pub.float() * sr.zone_weight_ratio_pub.float()[:, :, None]
        if batch.row_perm is not None:
            rp = batch.row_perm.to(device=g.device, dtype=torch.long)
            if rp.ndim == 1:
                g = g.index_select(1, rp)
            else:
                g = torch.gather(g, 1, rp[:, :, None].expand(-1, -1, g.shape[2]))
        if batch.mv_perm is not None:
            mp = batch.mv_perm.to(device=g.device, dtype=torch.long)
            if mp.ndim == 1:
                g = g.index_select(2, mp)
            else:
                g = torch.gather(g, 2, mp[:, None, :].expand(-1, g.shape[1], -1))
        s_dev = s_sign_pub.to(device=g.device, dtype=torch.float32)
        mm_dev = mv_mask_pub.to(device=g.device, dtype=torch.float32)
        return (g * s_dev[:, None, :] * mm_dev[:, None, :]).nan_to_num(0.0, 0.0, 0.0).clamp(-150.0, 150.0)


# ==============================================================================
# 2. High-Throughput Base Rollout + Parallel Cloned-Tree Long-Horizon RL
# ==============================================================================
@torch.no_grad()
def _fast_hold_loss(batch: ProcessBatch, steps: int = 256) -> torch.Tensor:
    """Fast Hold baseline loss `(B,)` on `batch.device` (takes ~0.15s on GPU, ~0.4s on CPU mech)."""
    st = hflash.reset(batch)
    zero_a = torch.zeros(batch.n, batch.nmv, dtype=batch.dtype, device=batch.device)
    lsum = torch.zeros(batch.n, dtype=torch.float32, device=batch.device)
    dead = torch.zeros(batch.n, dtype=torch.bool, device=batch.device)
    for k in range(steps):
        st, out = hflash.step(batch, st, zero_a, k, unpermute=False)
        dead = dead | out.fail | out.trip
        lsum += torch.where(dead, torch.full_like(out.loss, L_FAIL, dtype=torch.float32), out.loss.float().nan_to_num(L_FAIL))
    return (lsum / float(steps)).clamp(0.5, 200.0)


@torch.no_grad()
def collect_base_and_tree(
    ready: ReadyBatch,
    policy: DenseAPCNetV3,
    *,
    steps: int = 360,
    device: torch.device,
    amp: bool = True,
    mode: str = "policy",  # "policy" | "oracle_noisy" | "prbs"
    blind_probe_steps: int = 48,
    blind_probe_std: float = 0.22,
    base_noise_scale: float = 0.30,
    pair_drop_prob: float = 0.0,
    sign_corrupt_prob: float = 0.0,
    no_oracle_tree: bool = False,
    crisis_fork: bool = False,
    replan_every: int = 4,
    relinearize_every: int = 32,
    calm_sync_every: int = 0,
    move_suppression: float = 1.6,
    do_tree: bool = True,
    n_forks: int = 2,
    fork_batch: int = 16,
    fork_k: int = 8,
    fork_k_48: int = 0,
    fork_horizon: int = 160,
    gamma: float = 0.99,
    cuda_sync_every: int = 16,
    wddm_yield_ms: float = 0.0,
    sim_device: str = "auto",
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    """Run high-throughput base rollout (CPU ODE for mech, GPU or CPU for linear) + parallel cloned-tree RL."""
    is_mech = bool(ready.is_mech)
    sim_dev = torch.device("cpu") if (is_mech or sim_device == "cpu") else device
    batch = ready.batch.to(sim_dev)
    B, ncv, nmv = batch.n, batch.ncv, batch.nmv
    N_tok = ncv + nmv

    unp_sim = ready.unpaired.to(device=sim_dev, dtype=torch.bool)
    told_sim = ~unp_sim
    keep_pair = told_sim.to(dtype=batch.dtype)
    told_dev = told_sim.to(device=device)
    is_mech_b = (batch.c["mech"] > 0) if "mech" in batch.c else torch.zeros(B, dtype=torch.bool, device=sim_dev)
    is_mech_dev = is_mech_b.to(device=device)

    # Partial pairing-dropout & gain_sign-flip robustness augmentation on a fraction of told episodes
    # (applied consistently across base + cloned-tree rollouts so closed-loop sign verification is learned!)
    ep_pair_keep = torch.ones(B, ncv, nmv, device=sim_dev, dtype=batch.dtype)
    has_pair_drop = False
    if pair_drop_prob > 0.0 and bool(told_sim.any()):
        u_drop = torch.rand(B, generator=rng).to(sim_dev) < float(pair_drop_prob)
        drop_u = told_sim & u_drop
        if bool(drop_u.any()):
            rates = 0.30 + 0.40 * torch.rand(B, 1, 1, generator=rng).to(sim_dev)
            edge_keep = (torch.rand(B, ncv, nmv, generator=rng).to(sim_dev) >= rates).to(dtype=batch.dtype)
            ep_pair_keep = torch.where(drop_u[:, None, None], edge_keep, ep_pair_keep)
            has_pair_drop = True

    ep_sign_mult = torch.ones(B, nmv, device=sim_dev, dtype=batch.dtype)
    has_sign_corrupt = False
    if sign_corrupt_prob > 0.0 and bool(told_sim.any()):
        u_cor = torch.rand(B, generator=rng).to(sim_dev) < float(sign_corrupt_prob)
        cor_u = told_sim & u_cor
        if bool(cor_u.any()):
            flip_m = torch.rand(B, nmv, generator=rng).to(sim_dev) < 0.25
            j0 = torch.randint(0, nmv, (B,), generator=rng).to(sim_dev)
            flip_m[torch.arange(B, device=sim_dev), j0] = True
            ep_sign_mult = torch.where(cor_u[:, None] & flip_m, -ep_sign_mult, ep_sign_mult)
            has_sign_corrupt = True

    if ready.hold_loss is not None:
        hold_scale = ready.hold_loss.to(device=sim_dev, dtype=torch.float32).clamp(0.5, 200.0)
    else:
        hold_scale = _fast_hold_loss(batch, steps=min(steps, 256))

    oracle = FastCausalOracle(
        horizon=60,
        replan_every=replan_every,
        relinearize_every=relinearize_every,
        calm_sync_every=calm_sync_every,
        move_suppression=move_suppression,
    )
    use_oracle = (mode != "prbs") and (not no_oracle_tree)
    if use_oracle or bool(is_mech_b.any()):
        oracle.reset(batch)

    st = hflash.reset(batch)
    prev_yt = st.yt.clone()
    prev_act_pub = torch.zeros(B, nmv, device=device, dtype=torch.float32)
    pol_state: Optional[PolicyStateV3] = None

    # Store episode buffers directly on CPU (FP16 obs/priv, FP32 targets) for high-B memory efficiency
    cv_obs_seq = torch.zeros(B, steps, ncv, 20, dtype=torch.float16)
    mv_obs_seq = torch.zeros(B, steps, nmv, 8, dtype=torch.float16)
    pair_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16)
    cm_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    mm_seq = torch.zeros(B, steps, nmv, dtype=torch.float16)
    oracle_can_seq = torch.zeros(B, steps, nmv, dtype=torch.float32)
    oracle_plan_seq = torch.zeros(B, steps, nmv, 4, dtype=torch.float16)

    keff_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16)
    integ_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    err_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    zon_viol_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    log_stiff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    dy_true_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    yt_bandf_seq = torch.zeros(B, steps, ncv, dtype=torch.float32)
    dd_norm_seq = torch.zeros(B, steps, ncv, nmv, dtype=torch.float16)
    inflight_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)
    dist_eff_seq = torch.zeros(B, steps, ncv, dtype=torch.float16)

    raw_loss_sum = torch.zeros(B, dtype=torch.float32, device=sim_dev)
    step_losses_cpu = torch.zeros(B, steps, dtype=torch.float32) if crisis_fork else None
    dead = torch.zeros(B, dtype=torch.bool, device=sim_dev)

    eff_k = min(max(4, fork_k), 6) if is_mech else max(4, fork_k)
    if (not is_mech) and ncv >= 48 and int(fork_k_48) >= 4:
        eff_k = int(fork_k_48)
    eff_h = min(fork_horizon, 96) if is_mech else fork_horizon
    eff_fb = min(B, max(2, fork_batch // 2) if is_mech else fork_batch)

    # Fork checkpoints: either adaptive pre-crisis 64-step SimState grid (`crisis_fork=True`)
    # or static 1/2/3-fork placement (`k0=0`, mid, late).
    use_crisis_grid = bool(crisis_fork and do_tree and mode == "policy" and steps >= 128 and n_forks >= 2)
    grid_stride = 64
    fork_steps: set[int] = set()
    if do_tree and mode == "policy" and steps >= 64 and n_forks > 0:
        if use_crisis_grid:
            max_k0 = max(0, steps - eff_h)
            fork_steps = set(range(0, max_k0 + 1, grid_stride))
            fork_steps.add(0)
        else:
            fork_steps.add(0)
            if n_forks >= 3 and steps >= 360:
                mid_lo = max(64, steps // 5)
                mid_hi = max(mid_lo + 1, steps // 2 - 24)
                k0_mid = int(torch.randint(mid_lo, mid_hi, (1,), generator=rng).item()) if rng is not None else (steps // 3)
                late_lo = steps // 2
                late_hi = max(late_lo + 1, steps - eff_h + 1)
                k0_late = int(torch.randint(late_lo, late_hi, (1,), generator=rng).item()) if rng is not None else ((2 * steps) // 3)
                fork_steps.add(k0_mid)
                fork_steps.add(k0_late)
            elif n_forks >= 2 and steps >= 180:
                lo_k = steps // 3
                hi_k = max(lo_k + 1, steps - eff_h + 1)
                k0_2 = int(torch.randint(lo_k, hi_k, (1,), generator=rng).item()) if rng is not None else (steps // 2)
                fork_steps.add(k0_2)
    snaps: list[dict[str, Any]] = []

    nb = int((1, 4, 8, 16)[int(torch.randint(0, 4, (1,), generator=rng).item())])
    eps_blk = torch.zeros(B, nmv, device=device)

    policy.eval()
    t_base0 = time.time()
    for k in range(steps):
        if k in fork_steps:
            # Under `crisis_fork`, save lightweight SimState only (0 PCIe DMA for PolicyStateV3;
            # exact PolicyStateV3 is reconstructed on GPU only for the chosen Bf units at chosen crisis k0!).
            if (not use_crisis_grid) and pol_state is not None:
                alive_now = (~dead).cpu()
                loss_now = (raw_loss_sum / float(max(1, k))).cpu()
                sc_now = (100.0 * (hold_scale.cpu() - loss_now) / hold_scale.cpu().clamp_min(1.0)).clamp(-100.0, 110.0)
                prio_now = torch.where(alive_now, -sc_now + 45.0 * unp_sim.cpu().float(), torch.full_like(sc_now, -1e9))
                n_cand = min(B, max(eff_fb, min(B, 2 * eff_fb)))
                cand_idx = torch.topk(prio_now, k=n_cand).indices.sort().values
                pol_snap = clone_expand_policy_state(
                    pol_state,
                    cand_idx,
                    1,
                    B_orig=B,
                    N=N_tok,
                    dst_device=torch.device("cpu"),
                )
            else:
                cand_idx = torch.arange(B, dtype=torch.long)
                pol_snap = None
            snaps.append(
                {
                    "k0": int(k),
                    "st": st.clone(),
                    "prev_act": prev_act_pub.cpu().clone(),
                    "cand_idx": cand_idx,
                    "pol_state": pol_snap,
                    "loss_so_far": raw_loss_sum.clone(),
                    "dead_so_far": dead.clone(),
                }
            )

        obs_raw = hflash.observe(batch, st, k, units="normalized", unpaired=False)
        if bool(unp_sim.any()) or has_pair_drop or has_sign_corrupt:
            obs = dict(obs_raw)
            obs["pairing"] = obs_raw["pairing"] * keep_pair[:, None, None] * ep_pair_keep
            obs["gain_sign"] = obs_raw["gain_sign"] * keep_pair[:, None] * ep_sign_mult
        else:
            obs = obs_raw

        cv_f, mv_f, pair, cm, mm, s_sign = encode_public_obs(obs, prev_act_pub, device=device, dtype=torch.float32, units="normalized")
        priv = extract_privileged_snapshot(
            batch, st, prev_yt, k, told_mask=told_dev, s_sign=s_sign, device=device
        )

        if k % nb == 0:
            eps_blk = torch.randn(B, nmv, device=device)

        a_o_can: Optional[torch.Tensor] = None
        if use_oracle:
            a_o_can, a_o_plan = oracle.query(batch, st, k, s_sign, mm)
            oracle_can_seq[:, k] = a_o_can.cpu()
            oracle_plan_seq[:, k] = a_o_plan.half().cpu()
            a_o_can = a_o_can.to(device=device)
        elif bool(is_mech_b.any()):
            oracle.ensure_linearized(batch, st, k)

        if mode == "prbs":
            if k % max(4, nb) == 0:
                eps_blk = (torch.randint(0, 2, (B, nmv), device=device).float() * 2.0 - 1.0) * (
                    0.15 + 0.40 * torch.rand(B, 1, device=device)
                )
            a_can = eps_blk.clamp(-1.0, 1.0) * mm
        else:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu, log_std, _, _, _, pol_state = policy.forward_step(cv_f, mv_f, pair, cm, mm, pol_state)
            mu_f = mu.float()
            std_f = log_std.float().exp()
            blind_early = (~told_dev) & (k < blind_probe_steps)
            base_std = std_f * float(base_noise_scale)
            sigma = torch.where(blind_early[:, None], torch.full_like(std_f, float(blind_probe_std)), base_std)
            a_pol_can = torch.tanh((mu_f + sigma * eps_blk).clamp(-4.0, 4.0)) * mm
            if mode == "oracle_noisy" and a_o_can is not None:
                a_jit = (a_o_can + 0.08 * eps_blk).clamp(-1.0, 1.0) * mm
                a_can = torch.where(told_dev[:, None], a_jit, a_pol_can)
            else:
                a_can = a_pol_can

        a_pub_dev = a_can * s_sign
        a_pub_sim = a_pub_dev.to(device=sim_dev, dtype=batch.dtype)
        prev_yt = st.yt.clone()
        st, out = hflash.step(batch, st, a_pub_sim, k)
        prev_act_pub = a_pub_dev

        newly_dead = out.fail | out.trip
        dead = dead | newly_dead
        l_step = out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
        l_eff = torch.where(dead, torch.full_like(l_step, L_FAIL), l_step)
        raw_loss_sum += l_eff
        if step_losses_cpu is not None:
            step_losses_cpu[:, k] = l_eff.cpu()

        cv_obs_seq[:, k] = cv_f.half().cpu()
        mv_obs_seq[:, k] = mv_f.half().cpu()
        pair_seq[:, k] = pair.half().cpu()
        cm_seq[:, k] = cm.half().cpu()
        mm_seq[:, k] = mm.half().cpu()

        keff_cur = priv["k_eff_raw"]
        if bool(is_mech_b.any()):
            k_mech = oracle.current_keff_public(batch, s_sign, mm)
            if k_mech is not None:
                keff_cur = torch.where(is_mech_dev[:, None, None], k_mech.to(device=device), keff_cur)
        keff_seq[:, k] = keff_cur.half().cpu()
        integ_seq[:, k] = priv["integ"].half().cpu()
        err_true_seq[:, k] = priv["err_true"].half().cpu()
        zon_viol_seq[:, k] = (priv["p_cv"][..., 2] + priv["p_cv"][..., 3]).half().cpu()
        log_stiff_seq[:, k] = priv["p_cv"][..., 13].half().cpu()
        dy_true_seq[:, k] = priv["dy_true"].half().cpu()
        yt_bandf_seq[:, k] = priv["yt_bandf"].cpu()
        dd_norm_seq[:, k] = priv["dd_norm"].half().cpu()
        inflight_seq[:, k] = priv["p_cv"][..., 10].half().cpu()
        dist_eff_seq[:, k] = priv["p_cv"][..., 12].half().cpu()
        if device.type == "cuda" and cuda_sync_every > 0 and ((k + 1) % cuda_sync_every == 0):
            _cuda_sync_yield(device, wddm_yield_ms)

    dt_base = time.time() - t_base0
    # Free base-rollout KV caches before expanding cloned-tree branches!
    del pol_state
    if device.type == "cuda":
        _cuda_sync_yield(device, wddm_yield_ms)
        if wddm_yield_ms <= 0.0:
            torch.cuda.empty_cache()
    mean_loss = raw_loss_sum / float(steps)
    score_est = (100.0 * (hold_scale - mean_loss) / hold_scale.clamp_min(1.0)).clamp(-100.0, 110.0)
    oracle_gate = torch.ones(B, dtype=torch.float32)
    oracle_verified = torch.zeros(B, dtype=torch.bool)

    # Adaptive pre-crisis fork selection: always include k0=0, then pick the `n_forks - 1`
    # distinct non-zero 64-step buckets immediately preceding unit trip / blowup onsets!
    if use_crisis_grid and step_losses_cpu is not None and len(snaps) > 1:
        snaps_by_k0 = {int(s["k0"]): s for s in snaps}
        avail_nz = sorted(k0 for k0 in snaps_by_k0.keys() if k0 > 0)
        max_grid = avail_nz[-1] if avail_nz else 0
        hs_cpu = hold_scale.cpu().clamp_min(0.5)
        sc_cpu = score_est.cpu()
        bucket_mass: dict[int, float] = {k0: 0.0 for k0 in avail_nz}
        bucket_units: dict[int, list[int]] = {k0: [] for k0 in avail_nz}
        for bi in range(B):
            ls_b = step_losses_cpu[bi]
            tr_idx = (ls_b >= 0.9 * L_FAIL).nonzero().flatten()
            if tr_idx.numel() > 0:
                t_c = int(tr_idx[0].item())
            else:
                r16 = F.avg_pool1d(ls_b[None, None, :], min(16, steps), stride=1)[0, 0]
                bad_idx = (r16 > 1.5 * float(hs_cpu[bi].item())).nonzero().flatten()
                t_c = int(bad_idx[0].item()) if bad_idx.numel() > 0 else int(r16.argmax().item())
            k_pre = min(max_grid, max(0, ((t_c - 24) // grid_stride) * grid_stride))
            if k_pre in bucket_mass:
                w_u = max(1.0, 75.0 - float(sc_cpu[bi].item())) + (60.0 if tr_idx.numel() > 0 else 0.0)
                bucket_mass[k_pre] += w_u
                bucket_units[k_pre].append(bi)
        picked_k0 = [0]
        ranked_nz = sorted(avail_nz, key=lambda kk: (-bucket_mass[kk], kk))
        for kk in ranked_nz:
            if len(picked_k0) >= n_forks:
                break
            if bucket_mass[kk] > 0.0:
                picked_k0.append(kk)
        if len(picked_k0) < n_forks and avail_nz:
            # Fill remaining slots from evenly spaced non-zero grid points
            for frac in (0.5, 0.75, 0.33, 0.67):
                if len(picked_k0) >= n_forks:
                    break
                cand_k = avail_nz[min(len(avail_nz) - 1, int(round(frac * (len(avail_nz) - 1))))]
                if cand_k not in picked_k0:
                    picked_k0.append(cand_k)
        new_snaps = []
        for kk in sorted(picked_k0):
            s_k = snaps_by_k0[kk]
            s_k["crisis_units"] = set(bucket_units.get(kk, ()))
            new_snaps.append(s_k)
        snaps = new_snaps

    # ------------------------------------------------------------------
    # Parallel Cloned-Tree Long-Horizon RL Rollouts (`H_fork = 160` > dead_max=128!)
    # ------------------------------------------------------------------
    t_tree0 = time.time()
    tree_records: list[dict[str, Any]] = []
    tree_env_steps = 0
    oracle_gap_vals: list[float] = []
    win_rate_vals: list[float] = []

    for snap in snaps:
        k0 = int(snap["k0"])
        H_f = min(eff_h, max(16, steps - k0))
        if H_f < 16:
            continue

        # Select hardest + blind units among snap's candidate pool (always alive at k0)
        cand_idx = snap["cand_idx"]  # (B_cand,) CPU long
        alive_k0 = (~snap["dead_so_far"]).cpu()[cand_idx]
        if not bool(alive_k0.any()):
            continue
        # Priority score: lower episode score + blind bonus + pre-crisis unit bonus + alive filter
        crisis_u = snap.get("crisis_units") or set()
        crisis_bonus = torch.tensor([80.0 if int(ci) in crisis_u else 0.0 for ci in cand_idx.tolist()], dtype=torch.float32)
        prio_cand = -score_est.cpu()[cand_idx] + 45.0 * unp_sim.cpu().float()[cand_idx] + crisis_bonus
        prio_cand = torch.where(alive_k0, prio_cand, torch.full_like(prio_cand, -1e9))
        n_pick = min(eff_fb, int(alive_k0.sum().item()))
        local_pos = torch.topk(prio_cand, k=n_pick).indices.sort().values  # (Bf,) indices inside cand_idx
        idx_b = cand_idx[local_pos]  # (Bf,) original batch indices

        Bf = int(idx_b.numel())
        K = int(eff_k)
        BK = Bf * K
        rep_idx = idx_b.repeat_interleave(K)  # (BK,)

        sub_batch = batch.select_units(rep_idx)
        sub_st = slice_sim_state(snap["st"], rep_idx)
        sub_unp_sim = unp_sim[rep_idx.to(sim_dev)]
        sub_told_sim = ~sub_unp_sim
        sub_keep_pair = sub_told_sim.to(dtype=sub_batch.dtype)
        sub_ep_pair_keep = ep_pair_keep[rep_idx.to(sim_dev)]
        sub_ep_sign_mult = ep_sign_mult[rep_idx.to(sim_dev)]
        sub_told_dev = sub_told_sim.to(device=device)

        # Pure-RL (`no_oracle_tree=True`): ALL K branches are 100% realizable student branches!
        # Hybrid-Oracle (`no_oracle_tree=False`): branches 0..K-2 are policy, branch K-1 is pure Oracle.
        K_pol = K if no_oracle_tree else (K - 1)
        pol_mask_bk = (torch.arange(BK) % K) < K_pol
        pol_idx_bk = pol_mask_bk.nonzero().flatten()  # (Bf * K_pol,)
        pol_idx_dev = pol_idx_bk.to(device=device)
        if snap["pol_state"] is not None:
            sub_pol_st = clone_expand_policy_state(
                snap["pol_state"], local_pos, K_pol, B_orig=int(cand_idx.numel()), N=N_tok, dst_device=device
            )
            snap["pol_state"] = None
        elif k0 > 0:
            # Exact GPU PolicyStateV3 reconstruction for ONLY the Bf chosen units (~1s on GPU, 0 PCIe DMA!)
            st_rec: Optional[PolicyStateV3] = None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                for kr in range(k0):
                    _, _, _, _, _, st_rec = policy.forward_step(
                        cv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        mv_obs_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        pair_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        cm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        mm_seq[idx_b, kr].to(device=device, dtype=torch.float32),
                        st_rec,
                    )
            sub_pol_st = clone_expand_policy_state(
                st_rec, torch.arange(Bf, dtype=torch.long), K_pol, B_orig=Bf, N=N_tok, dst_device=device
            )
            del st_rec
        else:
            sub_pol_st = None
        prev_act_pol = snap["prev_act"][idx_b].to(device=device).repeat_interleave(K_pol, dim=0).clone()

        orc_idx_sim: Optional[torch.Tensor] = None
        orc_batch: Optional[ProcessBatch] = None
        orc_ctl: Optional[FastCausalOracle] = None
        if not no_oracle_tree:
            # Oracle runs ONLY on hybrid branch (K-2) and pure Oracle branch (K-1) -> only 2*Bf units!
            orc_mask_bk = (torch.arange(BK) % K) >= (K - 2)
            orc_idx_sim = orc_mask_bk.nonzero().flatten().to(sim_dev)
            orc_batch = sub_batch.select_units(orc_idx_sim)
            orc_ctl = FastCausalOracle(
                horizon=60,
                replan_every=replan_every,
                relinearize_every=relinearize_every,
                calm_sync_every=calm_sync_every,
                move_suppression=move_suppression,
            )
            orc_ctl.reset(orc_batch)

        # Multi-scale temporally-correlated block lengths across stochastic branches
        blk_choices = (1, 4, 8, 16, 32)
        br_ids_pol = torch.arange(K_pol, device=device).repeat(Bf)  # (Bf * K_pol,)
        br_blk = torch.tensor(
            [1 if g == 0 else (16 if (no_oracle_tree and g == K_pol - 2) else (8 if g == K_pol - 1 else blk_choices[(g - 1) % len(blk_choices)])) for g in range(K_pol)],
            device=device,
            dtype=torch.long,
        ).repeat(Bf)
        eps_br = torch.randn(Bf * K_pol, nmv, device=device)

        # Store trajectories for all K_pol policy branches (CPU FP16 obs, FP32 actions/logp/losses)
        br_cv = torch.zeros(Bf * K_pol, H_f, ncv, 20, dtype=torch.float16)
        br_mv = torch.zeros(Bf * K_pol, H_f, nmv, 8, dtype=torch.float16)
        br_pair = torch.zeros(Bf * K_pol, H_f, ncv, nmv, dtype=torch.float16)
        br_cm = torch.zeros(Bf * K_pol, H_f, ncv, dtype=torch.float16)
        br_mm = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float16)
        br_araw = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32)
        br_aexec = torch.zeros(Bf * K_pol, H_f, nmv, dtype=torch.float32)
        br_oldlp = torch.zeros(Bf * K_pol, H_f, dtype=torch.float32)
        br_losses = torch.zeros(BK, H_f, dtype=torch.float32, device=sim_dev)
        br_dead = torch.zeros(BK, dtype=torch.bool, device=sim_dev)

        has_rev_br = bool(no_oracle_tree and K_pol >= 6)
        has_damp_br = K_pol >= 5
        damp_g = (K_pol - 1) if no_oracle_tree else (K_pol - 2)
        rev_g = (K_pol - 2) if has_rev_br else -1

        for t in range(H_f):
            kt = k0 + t
            obs_all_raw = hflash.observe(sub_batch, sub_st, kt, units="normalized", unpaired=False)
            if bool(sub_unp_sim.any()) or has_pair_drop or has_sign_corrupt:
                obs_all = dict(obs_all_raw)
                obs_all["pairing"] = obs_all_raw["pairing"] * sub_keep_pair[:, None, None] * sub_ep_pair_keep
                obs_all["gain_sign"] = obs_all_raw["gain_sign"] * sub_keep_pair[:, None] * sub_ep_sign_mult
            else:
                obs_all = obs_all_raw

            # Extract policy-branch slice (Bf * K_pol)
            obs_pol = obs_all if no_oracle_tree else {kk: (vv[pol_idx_bk.to(vv.device)] if isinstance(vv, torch.Tensor) and vv.ndim > 0 and vv.shape[0] == BK else vv) for kk, vv in obs_all.items()}
            cv_p, mv_p, pair_p, cm_p, mm_p, s_sgn_p = encode_public_obs(obs_pol, prev_act_pol, device=device, dtype=torch.float32, units="normalized")

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                mu_p, lstd_p, _, _, _, sub_pol_st = policy.forward_step(cv_p, mv_p, pair_p, cm_p, mm_p, sub_pol_st)
            mu_pf = mu_p.float()
            lstd_pf = lstd_p.float()
            std_pf = lstd_pf.exp()

            # Refresh per-branch correlated block noise
            refresh = (t % br_blk) == 0
            if bool(refresh.any()):
                fresh = torch.randn(Bf * K_pol, nmv, device=device)
                eps_br = torch.where(refresh[:, None], fresh, eps_br)

            is_det = br_ids_pol == 0
            is_damp = (br_ids_pol == damp_g) if has_damp_br else torch.zeros_like(is_det)
            is_rev = (br_ids_pol == rev_g) if has_rev_br else torch.zeros_like(is_det)
            is_hyb = (br_ids_pol == (K_pol - 1)) if (not no_oracle_tree) else torch.zeros_like(is_det)
            blind_probe_m = (~sub_told_dev[pol_idx_dev]) & (kt < blind_probe_steps)
            std_base = torch.where(blind_probe_m[:, None], (std_pf * 1.8).clamp(0.14, 0.45), std_pf)
            std_eff = torch.where((is_det | is_damp | is_rev)[:, None], torch.zeros_like(std_pf), std_base)
            a_raw_p = (mu_pf + std_eff * eps_br).clamp(-4.0, 4.0)
            a_can_p = torch.tanh(a_raw_p) * mm_p
            if no_oracle_tree:
                # 100% realizable survival & sign-reversal branches:
                #   - When k0 == 0 and t < 4, gently probe (0.20*a_det) first so the plant causally reveals
                #     its response in dy/z_pair/plant_gate before switching to Safe-Hold (0.0) or Sign-Reverse (-0.35*a_det)!
                early_probe = (k0 == 0) and (t < 4)
                if has_rev_br and bool(is_rev.any()):
                    rev_mult = 0.20 if early_probe else -0.35
                    a_rev_can = (rev_mult * torch.tanh(mu_pf)).clamp(-0.995, 0.995) * mm_p
                    a_can_p = torch.where(is_rev[:, None], a_rev_can, a_can_p)
                    a_raw_p = torch.where(is_rev[:, None], torch.atanh(a_rev_can.clamp(-0.995, 0.995)), a_raw_p)
                if has_damp_br and bool(is_damp.any()):
                    if early_probe:
                        a_hold_can = (0.20 * torch.tanh(mu_pf)).clamp(-0.995, 0.995) * mm_p
                    else:
                        a_hold_can = torch.zeros_like(a_can_p)
                    a_can_p = torch.where(is_damp[:, None], a_hold_can, a_can_p)
                    a_raw_p = torch.where(is_damp[:, None], torch.atanh(a_hold_can.clamp(-0.995, 0.995)), a_raw_p)
            elif has_damp_br and bool(is_damp.any()):
                # 100% realizable Safe-Hold rescue branch in Hybrid mode:
                # brief 0.20x causal probe for t<4 when k0==0 so plant reveals blowup in dy/z_pair/plant_gate,
                # then clean 0.0 hold for t>=4 (and all t>=0 when k0>0).
                early_probe = (k0 == 0) and (t < 4)
                if early_probe:
                    a_hold_can = (0.20 * torch.tanh(mu_pf)).clamp(-0.995, 0.995) * mm_p
                else:
                    a_hold_can = torch.zeros_like(a_can_p)
                a_can_p = torch.where(is_damp[:, None], a_hold_can, a_can_p)
                a_raw_p = torch.where(is_damp[:, None], torch.atanh(a_hold_can.clamp(-0.995, 0.995)), a_raw_p)

            if not no_oracle_tree:
                assert orc_idx_sim is not None and orc_batch is not None and orc_ctl is not None
                # Query FastCausalOracle on hybrid (first 32 steps) + pure Oracle branch (all H_f steps)
                st_orc = slice_sim_state(sub_st, orc_idx_sim)
                gs_orc = obs_all_raw["gain_sign"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
                s_orc_raw = torch.where(gs_orc < -0.5, -torch.ones_like(gs_orc), torch.ones_like(gs_orc))
                mm_orc = obs_all_raw["mv_mask"][orc_idx_sim].to(device=sim_dev, dtype=torch.float32)
                a_orc_can, _ = orc_ctl.query(orc_batch, st_orc, kt, s_orc_raw, mm_orc)  # (2*Bf, nmv)
                a_orc_pub = (a_orc_can * s_orc_raw).to(device=device, dtype=torch.float32)

                if t < 32:
                    hyb_pos = is_hyb.nonzero().flatten()
                    a_hyb_orc_can = a_orc_pub[0::2] * s_sgn_p[hyb_pos] * mm_p[hyb_pos]
                    told_h = sub_told_dev[pol_idx_dev[hyb_pos]][:, None]
                    a_blend = (0.5 * torch.tanh(mu_pf[hyb_pos]) + 0.5 * a_hyb_orc_can).clamp(-0.995, 0.995) * mm_p[hyb_pos]
                    a_can_p = a_can_p.clone()
                    a_can_p[hyb_pos] = torch.where(told_h, a_blend, a_can_p[hyb_pos])
                    a_raw_p = a_raw_p.clone()
                    a_raw_p[hyb_pos] = torch.where(told_h, torch.atanh(a_blend.clamp(-0.995, 0.995)), a_raw_p[hyb_pos])

            old_lp_p, _ = _mv_mean_log_prob(a_raw_p, mu_pf, lstd_pf, mm_p)

            a_pub_pol = a_can_p * s_sgn_p
            if no_oracle_tree:
                a_pub_full = a_pub_pol
            else:
                assert orc_idx_sim is not None
                a_pub_full = torch.zeros(BK, nmv, device=device, dtype=torch.float32)
                a_pub_full[pol_idx_dev] = a_pub_pol
                a_pub_full[orc_idx_sim.to(device)[1::2]] = a_orc_pub[1::2]

            sub_st, sub_out = hflash.step(sub_batch, sub_st, a_pub_full.to(device=sim_dev, dtype=sub_batch.dtype), kt)
            prev_act_pol = a_pub_pol

            br_dead = br_dead | sub_out.fail | sub_out.trip
            ls = sub_out.loss.float().nan_to_num(L_FAIL, L_FAIL, L_FAIL)
            br_losses[:, t] = torch.where(br_dead, torch.full_like(ls, L_FAIL), ls)

            br_cv[:, t] = cv_p.half().cpu()
            br_mv[:, t] = mv_p.half().cpu()
            br_pair[:, t] = pair_p.half().cpu()
            br_cm[:, t] = cm_p.half().cpu()
            br_mm[:, t] = mm_p.half().cpu()
            br_araw[:, t] = a_raw_p.cpu()
            br_aexec[:, t] = a_can_p.cpu()
            br_oldlp[:, t] = old_lp_p.cpu()
            if device.type == "cuda" and cuda_sync_every > 0 and ((t + 1) % cuda_sync_every == 0):
                _cuda_sync_yield(device, wddm_yield_ms)

        tree_env_steps += BK * H_f

        # Exact discounted remaining cost-to-go G[b, g, t] over H_f steps (zero bootstrap bias!)
        L_bk = br_losses.reshape(Bf, K, H_f).cpu()  # (Bf, K, H_f)
        G = torch.zeros_like(L_bk)
        g_acc = torch.zeros(Bf, K, dtype=torch.float32)
        for t in range(H_f - 1, -1, -1):
            g_acc = L_bk[:, :, t] + float(gamma) * g_acc
            G[:, :, t] = g_acc

        J_mean = L_bk.mean(dim=-1)  # (Bf, K)
        J_det = J_mean[:, 0]
        dead_bk = br_dead.reshape(Bf, K).float().cpu()
        trip_det = dead_bk[:, 0]
        hs_f = hold_scale[idx_b.to(sim_dev)].cpu().clamp_min(0.5)

        if no_oracle_tree:
            S_det = torch.where(
                trip_det > 0.5,
                torch.full_like(J_det, -100.0),
                (100.0 * (hs_f - J_det) / hs_f).clamp(-100.0, 110.0),
            )
            gap_w = (1.0 + 3.0 * F.relu(70.0 - S_det) / 70.0 + 2.5 * trip_det).clamp(1.0, 6.0)
            oracle_gap_vals.append(float((J_det / hs_f).mean().item()))
            n_ppo_br = (K_pol - 2) if has_rev_br else ((K_pol - 1) if has_damp_br else K_pol)
        else:
            J_orc = J_mean[:, K - 1]
            trip_orc = dead_bk[:, K - 1]
            orc_ok = (J_orc < 0.75 * hs_f) & (trip_orc < 0.5)
            J_ref = torch.where(orc_ok, torch.minimum(J_orc, hs_f), hs_f)
            bench_denom = (hs_f - J_ref).clamp_min(0.5)
            bench_drop = F.relu(J_det - J_ref) / bench_denom
            lose_hold = (J_det > hs_f).float()
            gap_w = (1.0 + 1.5 * bench_drop + 1.5 * lose_hold + 2.0 * trip_det).clamp(1.0, 5.0)
            oracle_gap_vals.append(float((J_det - J_orc).mean().item()))
            for li, orig_b in enumerate(idx_b.tolist()):
                if not bool(orc_ok[li].item()):
                    oracle_gate[orig_b] = 0.0
                    oracle_verified[orig_b] = False
                else:
                    oracle_verified[orig_b] = True
                    if trip_det[li] < 0.5 and float(J_det[li]) <= 1.02 * float(J_orc[li]) + 0.05:
                        oracle_gate[orig_b] = min(float(oracle_gate[orig_b]), 0.05)
            n_ppo_br = (K_pol - 2) if has_damp_br else max(2, K_pol - 1)

        # Group-normalized per-step CRN advantages strictly across on-policy stochastic branches 1..n_ppo_br-1
        adv_full = torch.zeros(Bf, K_pol, H_f, dtype=torch.float32)
        if n_ppo_br >= 3:
            G_st = G[:, 1:n_ppo_br, :]  # (Bf, n_ppo_br - 1, H_f)
            g_mu = G_st.mean(dim=1, keepdim=True)
            g_sd = G_st.std(dim=1, keepdim=True).clamp_min(1e-2)
            adv_full[:, 1:n_ppo_br, :] = (-(G_st - g_mu) / g_sd).clamp(-3.0, 3.0)
        else:
            G_ppo = G[:, :n_ppo_br, :]
            g_mu = G_ppo.mean(dim=1, keepdim=True)
            g_sd = G_ppo.std(dim=1, keepdim=True).clamp_min(1e-2)
            adv_full[:, 1:n_ppo_br, :] = (-(G_ppo - g_mu) / g_sd).clamp(-3.0, 3.0)[:, 1:n_ppo_br, :]

        # Best-of-K realizable winning branch among 0..K_pol-1
        J_pol = J_mean[:, :K_pol].clone()  # (Bf, K_pol)
        if not no_oracle_tree:
            # Never allow hybrid oracle branch into AWR when FastCausalOracle failed/tripped on this unit!
            J_pol[:, K_pol - 1] = torch.where(orc_ok, J_pol[:, K_pol - 1], torch.full_like(J_pol[:, K_pol - 1], 1e9))
        # Gate survival (Safe-Hold / damped) & Sign-Reverse branches strictly to fragile/losing units
        # so healthy high-scoring units are 100% untouched (zero over-damping)!
        if no_oracle_tree:
            fragile_det = (trip_det > 0.5) | (J_det > 0.85 * hs_f)
            if has_rev_br:
                J_pol[:, rev_g] = torch.where(fragile_det, J_pol[:, rev_g], torch.full_like(J_pol[:, rev_g], 1e9))
            if has_damp_br:
                hold_helps = fragile_det & (J_pol[:, damp_g] < 0.85 * J_det)
                J_pol[:, damp_g] = torch.where(hold_helps, J_pol[:, damp_g], torch.full_like(J_pol[:, damp_g], 1e9))
        elif has_damp_br:
            # Gate Safe-Hold strictly to true trips / severe blowups where Hold clearly rescues the unit
            # (zero over-damping on healthy units; healthy or Oracle-solvable units still learn active control!).
            severe_det = (trip_det > 0.5) | (J_det > 1.30 * hs_f)
            hold_helps = severe_det & (J_pol[:, damp_g] < 0.75 * J_det)
            J_pol[:, damp_g] = torch.where(hold_helps, J_pol[:, damp_g], torch.full_like(J_pol[:, damp_g], 1e9))
        best_g = J_pol.argmin(dim=1)  # (Bf,)
        ar_bf = torch.arange(Bf)
        J_best = J_pol[ar_bf, best_g]
        trip_best = dead_bk[ar_bf, best_g]
        won = (best_g > 0) & (J_best < J_det - 1e-3)
        saved_trip = won & (trip_det > 0.5) & (trip_best < 0.5)
        if no_oracle_tree:
            S_best = torch.where(
                trip_best > 0.5,
                torch.full_like(J_best, -100.0),
                (100.0 * (hs_f - J_best) / hs_f).clamp(-100.0, 110.0),
            )
            rescued_blowup = won & (
                saved_trip | ((S_det < -15.0) & (S_best > S_det + 20.0) & ((best_g == damp_g) | (best_g == rev_g)))
            )
            # Zero out conflicting blowing-up PPO advantages on rescued units so 100% of signal goes to Safe-Hold/Reverse!
            if bool(rescued_blowup.any()):
                adv_full[rescued_blowup] = 0.0
            awr_raw = ((S_best - S_det) / 25.0).clamp(0.25, 3.5) * won.float()
            awr_w = torch.where(saved_trip | rescued_blowup, awr_raw.clamp_min(2.5), awr_raw)
        else:
            rescued_hold = won & has_damp_br & (best_g == damp_g) & (saved_trip | (J_det > 1.30 * hs_f))
            if bool(rescued_hold.any()):
                adv_full[rescued_hold] = 0.0
            awr_raw = ((J_det - J_best) / (J_det - J_ref).abs().clamp_min(0.5)).clamp(0.20, 2.0) * won.float()
            awr_w = torch.where(saved_trip | rescued_hold, torch.full_like(awr_raw, 2.0), awr_raw)
        win_rate_vals.append(float(won.float().mean().item()))

        # Save compact tree record for parallel sequence PPO + AWR update
        tree_records.append(
            {
                "k0": k0,
                "H": H_f,
                "Bf": Bf,
                "K_pol": K_pol,
                "n_ppo_br": n_ppo_br,
                "idx_b": idx_b,
                "cv_obs": br_cv.reshape(Bf, K_pol, H_f, ncv, 20),
                "mv_obs": br_mv.reshape(Bf, K_pol, H_f, nmv, 8),
                "pair": br_pair.reshape(Bf, K_pol, H_f, ncv, nmv),
                "cm": br_cm.reshape(Bf, K_pol, H_f, ncv),
                "mm": br_mm.reshape(Bf, K_pol, H_f, nmv),
                "a_raw": br_araw.reshape(Bf, K_pol, H_f, nmv),
                "a_exec": br_aexec.reshape(Bf, K_pol, H_f, nmv),
                "old_lp": br_oldlp.reshape(Bf, K_pol, H_f),
                "adv": adv_full,
                "best_g": best_g,
                "awr_w": awr_w,
                "gap_w": gap_w,
            }
        )
        del sub_pol_st, sub_batch, sub_st
        if orc_batch is not None:
            del orc_batch, orc_ctl
        if device.type == "cuda":
            _cuda_sync_yield(device, wddm_yield_ms)
            if wddm_yield_ms <= 0.0:
                torch.cuda.empty_cache()

    dt_tree = time.time() - t_tree0
    has_keff_b = torch.ones(B, dtype=torch.float32) if oracle._sr is not None else (~is_mech_b).float().cpu()
    return {
        "B": B,
        "T": steps,
        "ncv": ncv,
        "nmv": nmv,
        "mode": mode,
        "is_mech": is_mech,
        "told_mask": told_sim.cpu(),
        "has_linear": (~is_mech_b).float().cpu(),
        "has_keff": has_keff_b,
        "has_oracle": torch.full((B,), bool(use_oracle), dtype=torch.bool),
        "oracle_gate": oracle_gate,
        "oracle_verified": oracle_verified,
        "cv_obs": cv_obs_seq,
        "mv_obs": mv_obs_seq,
        "pair": pair_seq,
        "cm": cm_seq,
        "mm": mm_seq,
        "oracle_can": oracle_can_seq,
        "oracle_plan": oracle_plan_seq,
        "keff": keff_seq,
        "integ": integ_seq,
        "err_true": err_true_seq,
        "zon_viol": zon_viol_seq,
        "log_stiff": log_stiff_seq,
        "dy_true": dy_true_seq,
        "yt_bandf": yt_bandf_seq,
        "dd_norm": dd_norm_seq,
        "in_flight": inflight_seq,
        "dist_eff": dist_eff_seq,
        "tree_records": tree_records,
        "ep_loss": float(mean_loss.mean().item()),
        "ep_score_est": float(score_est.mean().item()),
        "trip_rate": float(dead.float().mean().item()),
        "unit_score": score_est.cpu(),
        "unit_trip": dead.float().cpu(),
        "oracle_gap": float(np.mean(oracle_gap_vals)) if oracle_gap_vals else float("nan"),
        "tree_win_rate": float(np.mean(win_rate_vals)) if win_rate_vals else float("nan"),
        "tree_env_steps": tree_env_steps,
        "dt_base": dt_base,
        "dt_tree": dt_tree,
    }


# ==============================================================================
# 3. Micro-Batched World-Model + Oracle-DAgger + Long-Horizon Cloned-Tree RL Steps
# ==============================================================================
def _compute_world_and_plan_loss(
    aux: AuxWorldHeadsV3,
    h_cv: torch.Tensor,
    h_mv: torch.Tensor,
    z_pair: torch.Tensor,
    ep: dict[str, Any],
    b_sl: slice,
    t0: int,
    t1: int,
    device: torch.device,
    plan_coef: float = 0.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rich World-Model / Latent Smith-Predictor + Multi-Step Plan auxiliary supervision."""
    pair_pred, cv_pred, plan_pred = aux(h_cv, h_mv, z_pair)
    T_tot = ep["T"]

    cm = ep["cm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    mm = ep["mm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    keff = ep["keff"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dd_n = ep["dd_norm"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    pair_pub = ep["pair"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    has_lin = ep["has_linear"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
    has_keff = ep.get("has_keff", ep["has_linear"])[b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
    told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)

    integ = ep["integ"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    err_t = ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dy_t = ep["dy_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    infl_t = ep["in_flight"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    dist_t = ep["dist_eff"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
    yt_full = ep["yt_bandf"][b_sl].to(device=device, dtype=torch.float32)

    t_idx = torch.arange(t0, t1, device=device)
    cm_sum = cm.sum().clamp_min(1.0)
    l_err = (F.smooth_l1_loss(cv_pred[..., 1], err_t, reduction="none") * cm).sum() / cm_sum
    l_dy = (F.smooth_l1_loss(cv_pred[..., 2], dy_t, reduction="none") * cm).sum() / cm_sum

    fut_losses = []
    for ci, h_off in ((3, 4), (4, 16), (5, 32), (6, 64)):
        tf = (t_idx + h_off).clamp_max(T_tot - 1)
        mf = ((t_idx + h_off) < T_tot).float()[None, :, None] * cm
        ft = symlog((yt_full[:, tf] - yt_full[:, t0:t1]).clamp(-200.0, 200.0))
        fut_losses.append((F.smooth_l1_loss(cv_pred[..., ci], ft, reduction="none") * mf).sum() / mf.sum().clamp_min(1.0))

    lin_cv = cm * ep["has_linear"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
    lin_cv_sum = lin_cv.sum().clamp_min(1.0)
    l_integ = (F.binary_cross_entropy_with_logits(cv_pred[..., 0], integ, reduction="none") * lin_cv).sum() / lin_cv_sum
    l_infl = (F.smooth_l1_loss(cv_pred[..., 7], infl_t, reduction="none") * lin_cv).sum() / lin_cv_sum
    l_dist = (F.smooth_l1_loss(cv_pred[..., 8], dist_t, reduction="none") * lin_cv).sum() / lin_cv_sum

    pm_k = cm[:, :, :, None] * mm[:, :, None, :] * has_keff
    pm_lin = cm[:, :, :, None] * mm[:, :, None, :] * has_lin
    zon_v = (
        ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32).clamp(0.0, 3.0)
        if "zon_viol" in ep
        else torch.zeros_like(cm)
    )
    log_stiff = (
        ep["log_stiff"][b_sl, t0:t1].to(device=device, dtype=torch.float32).clamp(0.0, 5.5)
        if "log_stiff" in ep
        else torch.zeros_like(cm)
    )
    stiff_boost = 1.0 + 0.5 * log_stiff[..., None]
    disclosed = told[:, None, None, None] & (pair_pub.abs() >= 0.5)
    is_unpub = ~disclosed
    unpub_w = torch.where(
        is_unpub,
        (5.0 + 2.5 * zon_v[..., None]) * stiff_boost,
        (1.0 + 1.5 * zon_v[..., None]) * (1.0 + 0.25 * log_stiff[..., None]),
    )
    t_ge_12 = (t_idx >= 12).float()[None, :, None, None]
    pm_id = pm_k * t_ge_12
    pm_lin_id = pm_lin * t_ge_12
    active_k = (keff.abs() > 0.05).float()
    sgn_tgt = torch.where(active_k > 0.5, torch.sign(keff), torch.zeros_like(keff))
    logk_tgt = torch.log(keff.abs() + 1e-2)
    sgn_pred = torch.tanh(pair_pred[..., 0])

    w_sgn = pm_id * unpub_w * (0.3 + 2.0 * active_k)
    l_sgn = (F.smooth_l1_loss(sgn_pred, sgn_tgt, reduction="none") * w_sgn).sum() / w_sgn.sum().clamp_min(1.0)
    w_k = pm_id * active_k * torch.where(is_unpub, 2.5 * stiff_boost, torch.ones_like(stiff_boost))
    l_logk = (F.smooth_l1_loss(pair_pred[..., 1], logk_tgt, reduction="none") * w_k).sum() / w_k.sum().clamp_min(1.0)
    w_dead = pm_lin_id * active_k
    l_dead = (F.smooth_l1_loss(torch.sigmoid(pair_pred[..., 2]), dd_n, reduction="none") * w_dead).sum() / w_dead.sum().clamp_min(1.0)
    w_coup = pm_id * torch.where(is_unpub, 2.0 * stiff_boost, torch.ones_like(stiff_boost))
    l_coup = (F.binary_cross_entropy_with_logits(pair_pred[..., 3], active_k, reduction="none") * w_coup).sum() / w_coup.sum().clamp_min(1.0)

    # Multi-step receding-horizon Oracle action plan supervision (strictly told + post-ID blind)
    l_plan = torch.zeros((), device=device)
    if plan_coef > 0.0 and bool(ep["has_oracle"][b_sl].any()):
        ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None, None]
        elig = torch.where(told[:, None, None], torch.ones_like(mm), (t_idx >= 48).float()[None, :, None] * 0.5)[..., None]
        w_pl = (ho * elig * mm[..., None]).expand_as(plan_pred)
        p_tgt = ep["oracle_plan"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
        if float(w_pl.sum().item()) > 0.0:
            l_plan = (F.smooth_l1_loss(plan_pred, p_tgt, beta=0.10, reduction="none") * w_pl).sum() / w_pl.sum().clamp_min(1.0)

    total = (
        2.2 * l_sgn
        + 0.8 * l_logk
        + 0.6 * l_dead
        + 0.4 * l_coup
        + 0.5 * l_integ
        + 0.4 * l_err
        + 0.4 * l_dy
        + 0.25 * sum(fut_losses)
        + 0.5 * l_infl
        + 0.35 * l_dist
        + float(plan_coef) * l_plan
    )

    with torch.no_grad():
        strong = (keff.abs() > 0.25) & (pm_id > 0.5)
        unpub_m = strong & is_unpub
        blind_m = strong & (~told[:, None, None, None])
        hit = (sgn_pred * sgn_tgt) > 0
        unpub_acc = float(hit[unpub_m].float().mean().item()) if bool(unpub_m.any()) else float("nan")
        blind_acc = float(hit[blind_m].float().mean().item()) if bool(blind_m.any()) else float("nan")
        keff_mae = float((pair_pred[..., 1] - logk_tgt).abs()[w_k > 0.5].mean().item()) if bool((w_k > 0.5).any()) else float("nan")
        infl_mae = float((cv_pred[..., 7] - infl_t).abs()[lin_cv > 0.5].mean().item()) if bool((lin_cv > 0.5).any()) else float("nan")

    return total, {
        "l_world": float(total.item()),
        "l_plan": float(l_plan.item()),
        "unpub_sgn": unpub_acc,
        "blind_sgn": blind_acc,
        "logk_mae": keff_mae,
        "infl_mae": infl_mae,
    }


def _tail_weights(ep: dict[str, Any], b_sl: slice, max_w: float, device: torch.device) -> torch.Tensor:
    u_sc = ep["unit_score"][b_sl].to(device=device, dtype=torch.float32)
    if max_w <= 1.0 or ep.get("mode") == "prbs":
        return torch.ones_like(u_sc)
    u_tr = ep["unit_trip"][b_sl].to(device=device, dtype=torch.float32)
    return (1.0 + (50.0 - u_sc).clamp_min(0.0) / 50.0 + 1.5 * u_tr).clamp(1.0, float(max_w))


def train_base_step(
    policy: DenseAPCNetV3,
    policy_ema: DenseAPCNetV3,
    aux: AuxWorldHeadsV3,
    opt: MuonAdamW,
    ep: dict[str, Any],
    *,
    chunk_len: int,
    micro_batch: int,
    oracle_coef: float,
    world_coef: float,
    tr_coef: float,
    plan_coef: float = 0.8,
    blind_dag_start: int,
    blind_dag_mult: float,
    tail_weight_max: float,
    amp: bool,
    device: torch.device,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
) -> dict[str, float]:
    """Micro-batched parallel `(B, T)` update: Oracle-Gap-Gated Causal Oracle + World-Model + EMA TR."""
    if oracle_coef <= 0.0 and world_coef <= 0.0 and tr_coef <= 0.0:
        return {"l_orc": 0.0, "l_tr": 0.0, "l_world": 0.0, "l_plan": 0.0, "gn": 0.0, "n_mb": 0.0}
    B, T = ep["B"], ep["T"]
    t0 = int(torch.randint(0, max(1, T - chunk_len + 1), (1,)).item())
    t1 = min(t0 + chunk_len, T)
    ctx = min(t0, 128)
    s_start = t0 - ctx

    policy.train()
    aux.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    mb = max(1, min(int(micro_batch), B))
    n_mb = (B + mb - 1) // mb
    acc_stats: dict[str, list[float]] = {
        "l_orc": [],
        "l_tr": [],
        "l_world": [],
        "l_plan": [],
        "unpub_sgn": [],
        "blind_sgn": [],
        "logk_mae": [],
        "infl_mae": [],
        "act_rms": [],
        "std_mean": [],
    }

    for b0 in range(0, B, mb):
        b1 = min(b0 + mb, B)
        b_sl = slice(b0, b1)
        scale_mb = float(b1 - b0) / float(B)

        cv_obs = ep["cv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32)
        mv_obs = ep["mv_obs"][b_sl, :t1].to(device=device, dtype=torch.float32)
        pair = ep["pair"][b_sl, :t1].to(device=device, dtype=torch.float32)
        cm_full = ep["cm"][b_sl, :t1].to(device=device, dtype=torch.float32)
        mm_full = ep["mm"][b_sl, :t1].to(device=device, dtype=torch.float32)

        # Compute EMA anchor BEFORE policy autograd forward so their activations never overlap in VRAM!
        a_ema = None
        if tr_coef > 0.0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                if s_start > 0:
                    e_gh0, e_ms0, e_ps0, e_gr0 = policy_ema.warmup_prefix_state(
                        cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start], return_gram=True
                    )
                    _cuda_sync_yield(device, wddm_yield_ms)
                else:
                    e_gh0 = e_ms0 = e_ps0 = e_gr0 = None
                mu_e, _, _, _, _, _, _, _ = policy_ema.forward_seq(
                    cv_obs[:, s_start:t1],
                    mv_obs[:, s_start:t1],
                    pair[:, s_start:t1],
                    cm_full[:, s_start:t1],
                    mm_full[:, s_start:t1],
                    gru_h0=e_gh0,
                    ms_ema0=e_ms0,
                    pair_state0=e_ps0,
                    gram_ema0=e_gr0,
                    t_offset=s_start,
                    sync_layers=sync_layers,
                )
                a_ema = torch.tanh(mu_e[:, ctx:].float()) * mm_full[:, t0:t1]
                del mu_e, e_gh0, e_ms0, e_ps0, e_gr0
            _cuda_sync_yield(device, wddm_yield_ms)

        if s_start > 0:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                gh0, ms0, ps0, gr0 = policy.warmup_prefix_state(
                    cv_obs[:, :s_start], mv_obs[:, :s_start], pair[:, :s_start], cm_full[:, :s_start], mm_full[:, :s_start], return_gram=True
                )
            _cuda_sync_yield(device, wddm_yield_ms)
        else:
            gh0 = ms0 = ps0 = gr0 = None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            mu_w, lstd_w, hcv_w, hmv_w, zp_w, _, _, _ = policy.forward_seq(
                cv_obs[:, s_start:t1],
                mv_obs[:, s_start:t1],
                pair[:, s_start:t1],
                cm_full[:, s_start:t1],
                mm_full[:, s_start:t1],
                gru_h0=gh0,
                ms_ema0=ms0,
                pair_state0=ps0,
                gram_ema0=gr0,
                t_offset=s_start,
                grad_ckpt=True,
                sync_layers=sync_layers,
            )
        _cuda_sync_yield(device, wddm_yield_ms)

        mu = mu_w[:, ctx:].float()
        lstd = lstd_w[:, ctx:].float()
        h_cv = hcv_w[:, ctx:].float()
        h_mv = hmv_w[:, ctx:].float()
        z_pair = zp_w[:, ctx:].float()
        mm = mm_full[:, t0:t1]
        a_det = torch.tanh(mu) * mm

        l_world, w_stats = _compute_world_and_plan_loss(aux, h_cv, h_mv, z_pair, ep, b_sl, t0, t1, device, plan_coef=plan_coef)
        tail_w = _tail_weights(ep, b_sl, tail_weight_max, device)

        # Oracle-gap-gated Causal Oracle distillation (zero on blind t < blind_dag_start!)
        l_orc = torch.zeros((), device=device)
        if oracle_coef > 0.0 and bool(ep["has_oracle"][b_sl].any()):
            ho = ep["has_oracle"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
            told = ep["told_mask"][b_sl].to(device=device, dtype=torch.bool)[:, None, None]
            og = ep["oracle_gate"][b_sl].to(device=device, dtype=torch.float32)[:, None, None]
            t_idx = torch.arange(t0, t1, device=device)[None, :, None]
            blind_post = (t_idx >= int(blind_dag_start)).float() * float(blind_dag_mult)
            elig = torch.where(told, torch.ones_like(mm), blind_post.expand_as(mm))
            err_mag = ep["err_true"][b_sl, t0:t1].to(device=device, dtype=torch.float32).abs().amax(dim=-1, keepdim=True)
            zon_mag = (
                ep["zon_viol"][b_sl, t0:t1].to(device=device, dtype=torch.float32).amax(dim=-1, keepdim=True)
                if "zon_viol" in ep
                else torch.zeros_like(err_mag)
            )
            shock_w = (1.0 + 0.35 * err_mag + 1.25 * zon_mag).clamp(1.0, 5.0)
            o_can = ep["oracle_can"][b_sl, t0:t1].to(device=device, dtype=torch.float32)
            ov = ep.get("oracle_verified")
            if ov is not None:
                ov_b = ov[b_sl].to(device=device, dtype=torch.bool)
                tail_orc = torch.where(ov_b, tail_w, tail_w.clamp_max(1.0))
            else:
                tail_orc = tail_w.clamp_max(1.5)
            w_o = ho * og * elig * shock_w * tail_orc[:, None, None] * mm
            if float(w_o.sum().item()) > 0.0:
                l_orc = (F.smooth_l1_loss(a_det, o_can, beta=0.08, reduction="none") * w_o).sum() / w_o.sum().clamp_min(1.0)

        l_tr = torch.zeros((), device=device)
        if a_ema is not None:
            l_tr = ((a_det - a_ema).square() * mm).sum() / mm.sum().clamp_min(1.0)

        loss = (oracle_coef * l_orc + world_coef * l_world + tr_coef * l_tr) * scale_mb
        loss.backward()
        _cuda_sync_yield(device, wddm_yield_ms)

        acc_stats["l_orc"].append(float(l_orc.item()))
        acc_stats["l_tr"].append(float(l_tr.item()))
        acc_stats["act_rms"].append(float((a_det.square() * mm).sum().div(mm.sum().clamp_min(1.0)).sqrt().item()))
        acc_stats["std_mean"].append(float((lstd.exp() * mm).sum().div(mm.sum().clamp_min(1.0)).item()))
        for k_s, v_s in w_stats.items():
            if math.isfinite(v_s):
                acc_stats[k_s].append(v_s)

    gn = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + list(aux.parameters()), 1.5).item())
    opt.step()
    _cuda_sync_yield(device, wddm_yield_ms)
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc_stats.items()}
    out["gn"] = gn
    out["n_mb"] = float(n_mb)
    return out


def train_tree_rl_step(
    policy: DenseAPCNetV3,
    policy_ema: DenseAPCNetV3,
    opt: MuonAdamW,
    ep: dict[str, Any],
    rec: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    micro_units: int,
    ppo_coef: float,
    awr_coef: float,
    kl_coef: float,
    ent_coef: float = 0.0,
    target_std: float = 0.16,
    std_anchor_coef: float = 0.06,
    clip_eps: float = 0.20,
    dual_clip_c: float = 3.0,
    snap_old_lp: bool = False,
    max_branch_chunk: Optional[int] = None,
    wddm_yield_ms: float = 0.0,
    sync_layers: bool = False,
    amp: bool,
    device: torch.device,
) -> dict[str, float]:
    """Long-horizon zero-bootstrap Cloned-Tree RL update (Dual-Clip PPO/GRPO + Best-of-K AWR + EMA TR + Target-Std)."""
    rec_list = [rec] if isinstance(rec, dict) else list(rec)
    if not rec_list:
        return {"l_ppo": 0.0, "l_awr": 0.0, "l_kl": 0.0, "clip_frac": 0.0, "approx_kl": 0.0, "rl_gn": 0.0}

    policy.train()
    policy_ema.eval()
    opt.zero_grad(set_to_none=True)

    scale_rec = 1.0 / float(len(rec_list))
    target_lstd = math.log(max(0.04, float(target_std)))
    ppo_vals, awr_vals, kl_vals, clip_vals, akl_vals = [], [], [], [], []

    for r in rec_list:
        k0 = int(r["k0"])
        H_f = int(r["H"])
        Bf = int(r["Bf"])
        K_pol = int(r["K_pol"])
        n_ppo_br = int(r["n_ppo_br"])
        idx_b = r["idx_b"]  # (Bf,)

        max_ctx = min(128, max(0, int(policy.window) - H_f))
        ctx = min(k0, max_ctx)
        s_start = k0 - ctx

        mu_step = max(1, min(int(micro_units), Bf))
        if max_branch_chunk is not None:
            br_step = max(1, min(int(max_branch_chunk), K_pol))
        else:
            br_step = 1 if ep["ncv"] >= 48 else (2 if ep["ncv"] >= 24 else 4)

        if snap_old_lp:
            r["old_lp_seq"] = r["old_lp"].clone()

        for u0 in range(0, Bf, mu_step):
            u1 = min(u0 + mu_step, Bf)
            Bu = u1 - u0
            scale_u = (float(Bu) / float(Bf)) * scale_rec
            orig_idx = idx_b[u0:u1]
            N_tok = ep["ncv"] + ep["nmv"]

            # Reconstruct exact recurrent prefix states up to s_start once per unit micro-batch (skips all Transformer blocks!)
            if s_start > 0:
                p_cv0 = ep["cv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mv0 = ep["mv_obs"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_pr0 = ep["pair"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_cm0 = ep["cm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                p_mm0 = ep["mm"][orig_idx, :s_start].to(device=device, dtype=torch.float32)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    gh_b, ms_b, ps_b, gr_b = policy.warmup_prefix_state(p_cv0, p_mv0, p_pr0, p_cm0, p_mm0, return_gram=True)
                    _cuda_sync_yield(device, wddm_yield_ms)
                    e_gh_b, e_ms_b, e_ps_b, e_gr_b = policy_ema.warmup_prefix_state(p_cv0, p_mv0, p_pr0, p_cm0, p_mm0, return_gram=True)
                    _cuda_sync_yield(device, wddm_yield_ms)
            else:
                gh_b = ms_b = ps_b = gr_b = e_gh_b = e_ms_b = e_ps_b = e_gr_b = None

            if ctx > 0:
                c_cv_u = ep["cv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_mv_u = ep["mv_obs"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_pr_u = ep["pair"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_cm_u = ep["cm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
                c_mm_u = ep["mm"][orig_idx, s_start:k0].to(device=device, dtype=torch.float32)
            else:
                c_cv_u = c_mv_u = c_pr_u = c_cm_u = c_mm_u = None

            # Precompute exact unit-level denominators so branch micro-batching has bit-identical gradients!
            gap_w = r["gap_w"][u0:u1].to(device=device, dtype=torch.float32)  # (Bu,)
            best_g = r["best_g"][u0:u1].to(device=device, dtype=torch.long)
            awr_w = r["awr_w"][u0:u1].to(device=device, dtype=torch.float32)  # (Bu,)
            mm_u_all = r["mm"][u0:u1].to(device=device, dtype=torch.float32)  # (Bu, K_pol, H_f, nmv)

            ppo_denom = float((gap_w.sum() * max(1, n_ppo_br - 1) * H_f).clamp_min(1.0).item())
            ent_denom = float(max(1, Bu * max(1, n_ppo_br - 1) * H_f))
            ar_u = torch.arange(Bu, device=device)
            awr_denom = float(((awr_w * gap_w)[:, None, None] * mm_u_all[ar_u, best_g]).sum().clamp_min(1.0).item())
            kl_denom = float(mm_u_all.sum().clamp_min(1.0).item())

            u_ppo_sum = 0.0
            u_awr_sum = 0.0
            u_kl_sum = 0.0
            u_clip_num = 0.0
            u_clip_den = 0.0
            u_akl_sum = 0.0

            for g0 in range(0, K_pol, br_step):
                g1 = min(g0 + br_step, K_pol)
                Kg = g1 - g0

                if s_start > 0:
                    assert gh_b is not None and ms_b is not None and ps_b is not None and gr_b is not None
                    assert e_gh_b is not None and e_ms_b is not None and e_ps_b is not None and e_gr_b is not None
                    rep_k = torch.arange(Bu, device=device).repeat_interleave(Kg)
                    gh0 = gh_b.reshape(2, Bu, N_tok, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_tok, policy.d).contiguous()
                    ms0 = ms_b[rep_k].contiguous()
                    ps0 = dataclasses.replace(ps_b, ema=ps_b.ema[rep_k].contiguous(), km_ring=ps_b.km_ring[rep_k].contiguous())
                    gr0 = gr_b[rep_k].contiguous()
                    e_gh0 = e_gh_b.reshape(2, Bu, N_tok, policy.d)[:, rep_k].reshape(2, Bu * Kg * N_tok, policy.d).contiguous()
                    e_ms0 = e_ms_b[rep_k].contiguous()
                    e_ps0 = dataclasses.replace(e_ps_b, ema=e_ps_b.ema[rep_k].contiguous(), km_ring=e_ps_b.km_ring[rep_k].contiguous())
                    e_gr0 = e_gr_b[rep_k].contiguous()
                else:
                    gh0 = ms0 = ps0 = gr0 = e_gh0 = e_ms0 = e_ps0 = e_gr0 = None

                b_cv = r["cv_obs"][u0:u1, g0:g1].to(device=device, dtype=torch.float32)
                b_mv = r["mv_obs"][u0:u1, g0:g1].to(device=device, dtype=torch.float32)
                b_pr = r["pair"][u0:u1, g0:g1].to(device=device, dtype=torch.float32)
                b_cm = r["cm"][u0:u1, g0:g1].to(device=device, dtype=torch.float32)
                b_mm = mm_u_all[:, g0:g1]

                if ctx > 0:
                    assert c_cv_u is not None and c_mv_u is not None and c_pr_u is not None and c_cm_u is not None and c_mm_u is not None
                    cv_in = torch.cat((c_cv_u[:, None].expand(-1, Kg, -1, -1, -1), b_cv), dim=2).reshape(Bu * Kg, ctx + H_f, ep["ncv"], 20)
                    mv_in = torch.cat((c_mv_u[:, None].expand(-1, Kg, -1, -1, -1), b_mv), dim=2).reshape(Bu * Kg, ctx + H_f, ep["nmv"], 8)
                    pr_in = torch.cat((c_pr_u[:, None].expand(-1, Kg, -1, -1, -1), b_pr), dim=2).reshape(Bu * Kg, ctx + H_f, ep["ncv"], ep["nmv"])
                    cm_in = torch.cat((c_cm_u[:, None].expand(-1, Kg, -1, -1), b_cm), dim=2).reshape(Bu * Kg, ctx + H_f, ep["ncv"])
                    mm_in = torch.cat((c_mm_u[:, None].expand(-1, Kg, -1, -1), b_mm), dim=2).reshape(Bu * Kg, ctx + H_f, ep["nmv"])
                else:
                    cv_in = b_cv.reshape(Bu * Kg, H_f, ep["ncv"], 20)
                    mv_in = b_mv.reshape(Bu * Kg, H_f, ep["nmv"], 8)
                    pr_in = b_pr.reshape(Bu * Kg, H_f, ep["ncv"], ep["nmv"])
                    cm_in = b_cm.reshape(Bu * Kg, H_f, ep["ncv"])
                    mm_in = b_mm.reshape(Bu * Kg, H_f, ep["nmv"])

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    mu_ema_all, lstd_ema_all, _, _, _, _, _, _ = policy_ema.forward_seq(
                        cv_in, mv_in, pr_in, cm_in, mm_in, gru_h0=e_gh0, ms_ema0=e_ms0, pair_state0=e_ps0, gram_ema0=e_gr0, t_offset=s_start, sync_layers=sync_layers
                    )
                    mu_ema = mu_ema_all[:, ctx:].float().reshape(Bu, Kg, H_f, ep["nmv"])
                    lstd_ema = lstd_ema_all[:, ctx:].float().reshape(Bu, Kg, H_f, ep["nmv"])
                    del mu_ema_all, lstd_ema_all, e_gh0, e_ms0, e_ps0, e_gr0
                _cuda_sync_yield(device, wddm_yield_ms)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                    mu_all, lstd_all, _, _, _, _, _, _ = policy.forward_seq(
                        cv_in, mv_in, pr_in, cm_in, mm_in, gru_h0=gh0, ms_ema0=ms0, pair_state0=ps0, gram_ema0=gr0, t_offset=s_start, grad_ckpt=True, sync_layers=sync_layers
                    )
                _cuda_sync_yield(device, wddm_yield_ms)

                mu = mu_all[:, ctx:].float().reshape(Bu, Kg, H_f, ep["nmv"])
                lstd = lstd_all[:, ctx:].float().reshape(Bu, Kg, H_f, ep["nmv"])

                # 1. Exact Dual-Clip PPO/GRPO on stochastic branches overlapping [1, n_ppo_br)
                l_ppo = torch.zeros((), device=device)
                l_ent = torch.zeros((), device=device)
                p_lo = max(1, g0)
                p_hi = min(n_ppo_br, g1)
                if ppo_coef > 0.0 and p_hi > p_lo:
                    sl = slice(p_lo - g0, p_hi - g0)
                    a_raw_s = r["a_raw"][u0:u1, p_lo:p_hi].to(device=device, dtype=torch.float32)
                    adv_s = r["adv"][u0:u1, p_lo:p_hi].to(device=device, dtype=torch.float32)
                    new_lp, ent = _mv_mean_log_prob(a_raw_s, mu[:, sl], lstd[:, sl], b_mm[:, sl])
                    if snap_old_lp:
                        old_lp_s = new_lp.detach()
                        r["old_lp_seq"][u0:u1, p_lo:p_hi] = old_lp_s.cpu()
                    else:
                        lp_src = r.get("old_lp_seq", r["old_lp"])
                        old_lp_s = lp_src[u0:u1, p_lo:p_hi].to(device=device, dtype=torch.float32)
                    log_ratio = (new_lp - old_lp_s).clamp(-2.5, 2.5)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv_s
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_s
                    ppo_min = torch.minimum(surr1, surr2)
                    # Dual-Clip PPO (Ye et al., 2020): prevents ratio >> 1 on adv < 0 from exploding l_ppo!
                    ppo_obj = torch.where(adv_s < 0.0, torch.maximum(ppo_min, float(dual_clip_c) * adv_s), ppo_min)
                    gw = gap_w[:, None, None]
                    l_ppo = -(ppo_obj * gw).sum() / ppo_denom
                    l_ent = ent.sum() / ent_denom
                    u_clip_num += float(((ratio - 1.0).abs() > clip_eps).float().sum().item())
                    u_akl_sum += float(log_ratio.abs().sum().item())
                    u_clip_den += float(ratio.numel())

                # 2. Best-of-K Realizable Self-Imitation (AWR) on winning branch g* falling inside [g0, g1)
                l_awr = torch.zeros((), device=device)
                if awr_coef > 0.0:
                    in_win = (awr_w > 0.0) & (best_g >= g0) & (best_g < g1)
                    if bool(in_win.any()):
                        wi = in_win.nonzero().flatten()
                        gi = best_g[wi] - g0
                        a_det_win = torch.tanh(mu[wi, gi]) * b_mm[wi, gi]
                        a_tgt_win = r["a_exec"][u0:u1][wi.cpu(), best_g[wi].cpu()].to(device=device, dtype=torch.float32)
                        w_win = (awr_w[wi] * gap_w[wi])[:, None, None] * b_mm[wi, gi]
                        l_awr = (F.smooth_l1_loss(a_det_win, a_tgt_win, beta=0.08, reduction="none") * w_win).sum() / awr_denom

                # 3. Bounded action-space trust region to EMA + Target-Std anchor
                #    Gently relax EMA trust-region to 0.50x on rescued blowup/trip units (`awr_w > 1.5`)
                #    while keeping strong anti-drift anchoring everywhere else!
                kl_u_w = torch.where(awr_w > 1.5, torch.full_like(awr_w, 0.50), torch.ones_like(awr_w))[:, None, None, None]
                kl_j = (torch.tanh(mu) - torch.tanh(mu_ema)).square() + 0.15 * (lstd - lstd_ema).square()
                l_kl = (kl_j * kl_u_w * b_mm).sum() / kl_denom
                l_std = ((lstd - target_lstd).square() * b_mm).sum() / kl_denom

                loss = (
                    ppo_coef * l_ppo
                    + awr_coef * l_awr
                    + kl_coef * l_kl
                    + std_anchor_coef * l_std
                    - ent_coef * l_ent
                ) * scale_u
                loss.backward()
                _cuda_sync_yield(device, wddm_yield_ms)

                u_ppo_sum += float(l_ppo.item())
                u_awr_sum += float(l_awr.item())
                u_kl_sum += float(l_kl.item())
                del mu_all, lstd_all, mu, lstd, mu_ema, lstd_ema, loss

            ppo_vals.append(u_ppo_sum)
            awr_vals.append(u_awr_sum)
            kl_vals.append(u_kl_sum)
            clip_vals.append(u_clip_num / max(1.0, u_clip_den))
            akl_vals.append(u_akl_sum / max(1.0, u_clip_den))

    gn = float(nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
    opt.step()
    _cuda_sync_yield(device, wddm_yield_ms)
    return {
        "l_ppo": float(np.mean(ppo_vals)) if ppo_vals else 0.0,
        "l_awr": float(np.mean(awr_vals)) if awr_vals else 0.0,
        "l_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
        "clip_frac": float(np.mean(clip_vals)) if clip_vals else 0.0,
        "approx_kl": float(np.mean(akl_vals)) if akl_vals else 0.0,
        "rl_gn": gn,
    }


def _sample_replay_v3(
    replay: Sequence[dict[str, Any]],
    priority: float = 1.5,
    rng: Optional[torch.Generator] = None,
) -> dict[str, Any]:
    n = len(replay)
    if n <= 1 or priority <= 0.0:
        return replay[int(torch.randint(0, n, (1,), generator=rng).item())]
    weights = []
    for ep in replay:
        if ep.get("mode") == "prbs":
            weights.append(1.0)
        else:
            sc = float(ep.get("ep_score_est", 40.0))
            tr = float(ep.get("trip_rate", 0.0))
            hard = min(1.5, max(0.0, (50.0 - sc) / 100.0)) + 1.5 * tr
            weights.append(1.0 + float(priority) * hard)
    idx = int(torch.multinomial(torch.tensor(weights, dtype=torch.float32), 1, generator=rng).item())
    return replay[idx]


# ==============================================================================
# 4. Exact Frozen 720-Step AIOGym Bench Evaluator for `DenseAPCNetV3`
# ==============================================================================
@torch.no_grad()
def evaluate_aiogym_bench_v3(
    policy: DenseAPCNetV3,
    refs_dir: Path,
    device: torch.device,
    *,
    suites: tuple[tuple[str, int, str], ...] = FULL_8TRACK_SUITES_720,
    steps: int = 720,
    cached_batches: Optional[dict[str, Any]] = None,
    amp: bool = True,
    sim_device: str = "auto",
) -> dict[str, dict[str, float]]:
    policy.eval()
    _maybe_trim_cuda_cache(device, force=True)
    results: dict[str, dict[str, float]] = {}
    for name, n_units, ref_file in suites:
        track = load_eval_track_detailed(refs_dir, name, n_units, ref_file, steps, cached_batches)
        if not track.runnable or track.batches is None:
            print(f"[eval] Skipping {name} ({ref_file}): {track.reason}. Check the frozen pack and refs.", flush=True)
            continue
        batches_cpu = track.batches
        run_batches = batches_cpu if (name.startswith("mech-") or sim_device == "cpu") else [b.to(device) for b in batches_cpu]
        ctl = DenseAPCControllerV3(policy, device=device, amp=amp)
        res = PublicRunner(unpaired=(name == "unpaired-12x5")).run(run_batches, ctl, steps=steps)
        ul = res.unit_losses.detach().cpu().numpy()
        if track.normalizable and track.scale is not None:
            _, unit_sc, _ = per_unit_recovery(ul, track.scale.hold_losses, track.scale.oracle_losses, tau_floor=track.scale.tau_floor)
            results[name] = {
                "status": "scored",
                "score": round(float(np.mean(unit_sc)), 2),
                "med": round(float(np.median(unit_sc)), 2),
                "loss": round(float(ul.mean()), 2),
                "safe": round(float(res.safe_pct), 1),
                "in_spec_pct": round(float(res.in_spec_pct), 1),
                "action_tv": round(float(res.mean_tv), 4),
            }
            if name == "synth-12x5":
                b0 = run_batches[0]
                P0 = b0.params(torch.zeros(b0.n, dtype=torch.long, device=b0.device), 0)
                t0 = b0.task(torch.zeros(b0.n, dtype=torch.long, device=b0.device), 0)
                K_abs = (
                    P0["K"][:, :, : b0.nmv].abs().float()
                    * b0.c["slew"][:, None, :].float()
                    / t0["scale"][:, :, None].float().clamp_min(1e-6)
                )
                K_eff = (K_abs * b0.c["rowm"][:, :, None].float() * b0.c["mvm"][:, None, :].float()).amax(dim=(1, 2)).cpu().numpy()
                qs = np.quantile(K_eff, [0.0, 0.25, 0.5, 0.75, 1.0])
                for qi in range(4):
                    m = (K_eff >= qs[qi]) & (K_eff <= qs[qi + 1] + (1e-5 if qi == 3 else -1e-9))
                    results[name][f"q{qi}"] = round(float(unit_sc[m].mean()), 1)
        else:
            results[name] = summarize_raw_track_result(res, track)
        del run_batches, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


# ==============================================================================
# 5. Main Training Loop (`DenseAPC v3`)
# ==============================================================================
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DenseAPC v3 High-Throughput Causal-Oracle + Cloned-Tree RL Trainer")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--refs-dir", type=str, default="/mnt/d/aiogym2-runs/h5_bench_v2/refs")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-pair", type=int, default=32)
    ap.add_argument("--sizes", type=str, default="12x5:0.45,24x10:0.30,48x20:0.25")
    ap.add_argument("--batch-12", type=int, default=48)
    ap.add_argument("--batch-24", type=int, default=24)
    ap.add_argument("--batch-48", type=int, default=12)
    ap.add_argument("--mb-12", type=int, default=16)
    ap.add_argument("--mb-24", type=int, default=8)
    ap.add_argument("--mb-48", type=int, default=4)
    ap.add_argument("--mech-prob", type=float, default=0.25)
    ap.add_argument("--mech-batch", type=int, default=8)
    ap.add_argument("--mech-drift-prob", type=float, default=0.60)
    ap.add_argument("--unpaired", type=float, default=0.25)
    ap.add_argument("--pair-drop-prob", type=float, default=0.30)
    ap.add_argument("--sign-corrupt-prob", type=float, default=0.0)
    ap.add_argument("--no-oracle-tree", action="store_true", default=False)
    ap.add_argument("--crisis-fork", action="store_true", default=False)
    ap.add_argument("--faults", type=float, default=0.35)
    ap.add_argument("--stock-p", type=float, default=0.45)
    ap.add_argument("--iz-p", type=float, default=0.55)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--long-steps", type=int, default=720)
    ap.add_argument("--long-rollout-prob", type=float, default=0.40)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--replan-every", type=int, default=4)
    ap.add_argument("--relinearize-every", type=int, default=32)
    ap.add_argument("--calm-sync-every", type=int, default=0)
    ap.add_argument("--move-suppression", type=float, default=1.6)
    ap.add_argument("--n-forks", type=int, default=2)
    ap.add_argument("--fork-batch-12", type=int, default=8)
    ap.add_argument("--fork-batch-24", type=int, default=4)
    ap.add_argument("--fork-batch-48", type=int, default=2)
    ap.add_argument("--fork-k", type=int, default=8)
    ap.add_argument("--fork-k-48", type=int, default=0)
    ap.add_argument("--fork-horizon", type=int, default=160)
    ap.add_argument("--tree-start-iter", type=int, default=20)
    ap.add_argument("--tree-every", type=int, default=1)
    ap.add_argument("--cuda-sync-every", type=int, default=16)
    ap.add_argument("--max-branch-chunk", type=int, default=0)
    ap.add_argument("--wddm-yield-ms", type=float, default=0.0)
    ap.add_argument("--sim-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--sync-layers", action="store_true", default=False)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--oracle-coef", type=float, default=1.0)
    ap.add_argument("--oracle-floor", type=float, default=0.25)
    ap.add_argument("--oracle-decay-iters", type=int, default=400)
    ap.add_argument("--world-coef", type=float, default=0.35)
    ap.add_argument("--plan-coef", type=float, default=0.80)
    ap.add_argument("--tr-coef", type=float, default=0.20)
    ap.add_argument("--ppo-coef", type=float, default=0.35)
    ap.add_argument("--awr-coef", type=float, default=0.50)
    ap.add_argument("--kl-coef", type=float, default=0.25)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--target-std", type=float, default=0.16)
    ap.add_argument("--std-anchor-coef", type=float, default=0.06)
    ap.add_argument("--base-noise-scale", type=float, default=0.30)
    ap.add_argument("--rl-lr-mult", type=float, default=0.35)
    ap.add_argument("--kl-stop", type=float, default=0.05)
    ap.add_argument("--blind-dag-start", type=int, default=48)
    ap.add_argument("--blind-dag-mult", type=float, default=0.50)
    ap.add_argument("--blind-probe-std", type=float, default=0.22)
    ap.add_argument("--tail-weight-max", type=float, default=4.0)
    ap.add_argument("--replay-priority", type=float, default=1.5)
    ap.add_argument("--base-steps", type=int, default=8)
    ap.add_argument("--rl-epochs", type=int, default=2)
    ap.add_argument("--replay-cap", type=int, default=12)
    ap.add_argument("--tau-ema", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--opt", type=str, default="muon", choices=["muon", "adamw"])
    ap.add_argument("--muon-lr-mult", type=float, default=4.0)
    ap.add_argument("--routing-lr-mult", type=float, default=6.0)
    ap.add_argument("--lr-min-frac", type=float, default=0.12)
    ap.add_argument("--lr-decay-iters", type=int, default=2000)
    ap.add_argument("--warmup-iters", type=int, default=15)
    ap.add_argument("--hours", type=float, default=36.0)
    ap.add_argument("--max-iters", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-full", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-ema", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--quiet-hours", type=str, default="")
    ap.add_argument("--quiet-eval-margin-min", type=float, default=20.0)
    ap.add_argument("--resume-from-ema", action="store_true", default=False)
    ap.add_argument("--reset-iter", action="store_true", default=False)
    ap.add_argument("--reset-best", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prefetch-workers", type=int, default=3)
    ap.add_argument(
        "--allow-unselectable-bench",
        action="store_true",
        default=False,
        help="Continue training for monitoring even if frozen bench inputs cannot produce a complete selectable best.pt.",
    )
    args = ap.parse_args(argv)
    if args.eval_every < 0:
        ap.error("--eval-every must be non-negative")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 13)
    assert_zero_leakage(seed=None)

    policy = DenseAPCNetV3(d=args.d, n_layers=args.layers, n_heads=args.heads, d_pair=args.d_pair).to(device)
    policy_ema = copy.deepcopy(policy).to(device)
    for p in policy_ema.parameters():
        p.requires_grad_(False)
    aux = AuxWorldHeadsV3(d=args.d, d_pair_in=args.d_pair).to(device)
    opt = build_muon_adamw(
        policy,
        aux,
        lr=args.lr,
        muon_lr_mult=args.muon_lr_mult,
        routing_lr_mult=args.routing_lr_mult,
        opt_kind=args.opt,
    )

    eval_suites = FULL_8TRACK_SUITES_720 if args.eval_full else DEFAULT_CANARY_SUITES_720
    eval_cache: dict[str, Any] = {}
    if args.eval_every > 0:
        bench_preflight = preflight_bench_suites(
            Path(args.refs_dir),
            eval_suites,
            steps=720,
            cached_batches=eval_cache,
            verbose=True,
        )
        require_selectable_bench_preflight(
            bench_preflight,
            select_by="bench",
            run_name="DenseAPC v3",
            allow_unselectable=bool(args.allow_unselectable_bench),
            dev_hint="--eval-every 0",
        )
    best_main_id = None
    start_iter = 0
    best_main = -1e9
    total_env_steps = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        pol_src = ck.get("policy_ema", ck["policy"]) if args.resume_from_ema else ck["policy"]
        ema_src = ck.get("policy_ema", ck["policy"])
        miss_p, unexp_p = policy.load_state_dict(pol_src, strict=False)
        miss_e, unexp_e = policy_ema.load_state_dict(ema_src, strict=False)
        allowed_new = (
            "att_c2m",
            "att_m2c",
            "pv_att_",
            "z_lag_bias",
            "mu_gate",
            "pair_axial",
            "z_mv_",
            "z_cv_",
            "mv_gram",
            "gram_",
            "z_gram_bias",
            "plant_gate",
            "pair_mem_mid",
        )
        if unexp_p or unexp_e or any(not any(t in k for t in allowed_new) for k in miss_p + miss_e):
            raise RuntimeError(f"Incompatible resume ckpt: missing={miss_p} unexpected={unexp_p}")
        if miss_p:
            print(f"[DenseAPC v3] Warm-started {len(miss_p)} zero-init v3.x architectural weights.", flush=True)
        if "aux" in ck:
            aux.load_state_dict(ck["aux"])
        if "opt" in ck and not miss_p and not args.resume_from_ema:
            saved_mults = [pg.get("lr_mult", 1.0) for pg in opt.param_groups]
            try:
                opt.load_state_dict(ck["opt"])
                for pg, mult in zip(opt.param_groups, saved_mults):
                    pg["lr_mult"] = mult
            except ValueError as exc:
                print(f"[DenseAPC v3] Optimizer group layout changed ({exc}); starting fresh opt state.", flush=True)
        meta_r = ck.get("meta") or {}
        start_iter = 0 if args.reset_iter else int(meta_r.get("iter", 0))
        if not args.reset_best and args.eval_every > 0:
            best_main_id = bench_eval_id(Path(args.refs_dir), eval_suites)
            best_main = resume_best(meta_r, "best_main", best_main_id)
        total_env_steps = 0 if args.reset_iter else int(meta_r.get("env_steps", 0))
        print(f"[DenseAPC v3] Resumed {args.resume} iter={start_iter} best_main={best_main:+.2f}", flush=True)

    n_pol = sum(p.numel() for p in policy.parameters())
    n_aux = sum(p.numel() for p in aux.parameters())
    print(
        f"[DenseAPC v3] device={device} | policy={n_pol/1e6:.2f}M (pure neural, 0 formulas) | aux={n_aux/1e6:.2f}M | "
        f"B={args.batch_12}/{args.batch_24}/{args.batch_48} mech={args.mech_batch}(CPU) | "
        f"tree K={args.fork_k} H={args.fork_horizon} | {args.opt} lr={args.lr} | quiet='{args.quiet_hours}' | out={out_dir}",
        flush=True,
    )

    size_weights = parse_size_weights(args.sizes)
    batch_by_size = {(12, 5): args.batch_12, (24, 10): args.batch_24, (48, 20): args.batch_48}
    mb_by_ncv = {12: args.mb_12, 24: args.mb_24, 48: args.mb_48}
    fb_by_ncv = {12: args.fork_batch_12, 24: args.fork_batch_24, 48: args.fork_batch_48}

    # teacher_mode=None & precompute_baselines=False -> ZERO slow CPU PublicMPCTeacher/Hold prefetcher stall!
    factory = NoDiffEnvFactory(
        mixture="stage13_h5",
        size_weights=size_weights,
        batch_by_size=batch_by_size,
        mech_prob=args.mech_prob,
        mech_batch=args.mech_batch,
        mech_fams_per_batch=3,
        mech_drift_prob=args.mech_drift_prob,
        unpaired_prob=args.unpaired,
        faults_prob=args.faults,
        stock_p=args.stock_p,
        iz_p=args.iz_p,
        stay_min=1,
        stay_max=1,
        teacher_mode=None,
        precompute_baselines=False,
        base_seed=args.seed + start_iter * 19,
    )
    prefetch = AsyncBatchPrefetcher(factory, workers=args.prefetch_workers, maxsize=6).start()
    replay: deque[dict[str, Any]] = deque(maxlen=args.replay_cap)
    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    eval_f = (out_dir / "eval_history.jsonl").open("a", encoding="utf-8")

    t_start = time.time()

    try:
        for it in range(start_iter + 1, start_iter + args.max_iters + 1):
            _maybe_sleep_quiet_hours(args.quiet_hours, device=device, margin_sec=120.0)
            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.hours:
                print(f"[DenseAPC v3] Reached budget {args.hours}h at iter {it-1}, stopping cleanly.", flush=True)
                break

            # Linear warmup (from 0.15*lr -> 1.0*lr) then smooth cosine LR decay
            if args.warmup_iters > 0 and it <= args.warmup_iters:
                frac = float(it) / float(args.warmup_iters)
                lr_cur = float(args.lr) * (0.15 + 0.85 * frac)
            else:
                lr_cur = _cosine_lr(args.lr, it, args.warmup_iters, args.lr_decay_iters, args.lr_min_frac)
            _set_opt_lr(opt, lr_cur)

            ready = prefetch.get()
            in_warmup = it <= args.warmup_iters
            u = float(torch.rand(1, generator=rng).item())
            if args.no_oracle_tree:
                mode = "prbs" if u < 0.08 else "policy"
                orc_w = 0.0
            elif in_warmup:
                mode = "oracle_noisy" if u < 0.45 else ("prbs" if u < 0.70 else "policy")
                orc_w = float(args.oracle_coef)
            else:
                mode = "oracle_noisy" if u < 0.06 else ("prbs" if u < 0.14 else "policy")
                prog = min(1.0, float(it - args.warmup_iters) / float(max(1, args.oracle_decay_iters)))
                orc_w = float(args.oracle_floor) + (float(args.oracle_coef) - float(args.oracle_floor)) * 0.5 * (
                    1.0 + math.cos(math.pi * prog)
                )

            use_long = (
                not in_warmup
                and mode == "policy"
                and args.long_rollout_prob > 0.0
                and args.long_steps > args.steps
                and float(torch.rand(1, generator=rng).item()) < args.long_rollout_prob
            )
            roll_steps = int(args.long_steps) if use_long else int(args.steps)
            eff_tree_start = max(int(args.tree_start_iter), int(args.warmup_iters) + 1)
            do_tree = (
                mode == "policy"
                and it >= eff_tree_start
                and (it % max(1, args.tree_every) == 0)
                and args.n_forks > 0
            )
            f_batch = fb_by_ncv.get(ready.batch.ncv, args.fork_batch_12)

            ep = collect_base_and_tree(
                ready,
                policy,
                steps=roll_steps,
                device=device,
                amp=args.amp,
                mode=mode,
                blind_probe_steps=args.blind_dag_start,
                blind_probe_std=args.blind_probe_std,
                base_noise_scale=args.base_noise_scale,
                pair_drop_prob=args.pair_drop_prob,
                sign_corrupt_prob=args.sign_corrupt_prob,
                no_oracle_tree=args.no_oracle_tree,
                crisis_fork=args.crisis_fork,
                replan_every=args.replan_every,
                relinearize_every=args.relinearize_every,
                calm_sync_every=args.calm_sync_every,
                move_suppression=args.move_suppression,
                do_tree=do_tree,
                n_forks=args.n_forks,
                fork_batch=f_batch,
                fork_k=args.fork_k,
                fork_k_48=args.fork_k_48,
                fork_horizon=args.fork_horizon,
                gamma=args.gamma,
                cuda_sync_every=args.cuda_sync_every,
                wddm_yield_ms=args.wddm_yield_ms,
                sim_device=args.sim_device,
                rng=rng,
            )
            iter_steps = ep["B"] * ep["T"] + int(ep["tree_env_steps"])
            total_env_steps += iter_steps
            replay.append(ep)

            t_u0 = time.time()
            # 1. Run Cloned-Tree RL FIRST while trajectories are 100% strictly on-policy (ratio == 1.0 on epoch 0!)
            #    Accumulate jointly across all forks at scaled rl_lr_mult with Dual-Clip PPO + KL early-stop.
            rl_stats: list[dict[str, float]] = []
            if ep["tree_records"] and args.rl_epochs > 0:
                mu_u = 1
                _set_opt_lr(opt, lr_cur * float(args.rl_lr_mult))
                for ep_idx in range(args.rl_epochs):
                    st_r = train_tree_rl_step(
                        policy,
                        policy_ema,
                        opt,
                        ep,
                        ep["tree_records"],
                        micro_units=mu_u,
                        ppo_coef=args.ppo_coef,
                        awr_coef=args.awr_coef,
                        kl_coef=args.kl_coef,
                        ent_coef=args.ent_coef,
                        target_std=args.target_std,
                        std_anchor_coef=args.std_anchor_coef,
                        snap_old_lp=(ep_idx == 0),
                        max_branch_chunk=(args.max_branch_chunk if args.max_branch_chunk > 0 else None),
                        wddm_yield_ms=args.wddm_yield_ms,
                        sync_layers=args.sync_layers,
                        amp=args.amp,
                        device=device,
                    )
                    rl_stats.append(st_r)
                    if ep_idx > 0 and st_r.get("approx_kl", 0.0) > float(args.kl_stop):
                        break
                _set_opt_lr(opt, lr_cur)
                # Free heavy tree tensors immediately after on-policy RL update (keep base episode in replay)
                ep["tree_records"] = []

            # 2. Run micro-batched Oracle-DAgger + World-Model + Multi-Step Plan replay updates
            base_stats: list[dict[str, float]] = []
            for bi in range(args.base_steps):
                ep_b = replay[-1] if bi == 0 else _sample_replay_v3(replay, args.replay_priority, rng=rng)
                mb = mb_by_ncv.get(ep_b["ncv"], args.mb_12)
                st_b = train_base_step(
                    policy,
                    policy_ema,
                    aux,
                    opt,
                    ep_b,
                    chunk_len=args.chunk_len,
                    micro_batch=mb,
                    oracle_coef=orc_w,
                    world_coef=args.world_coef,
                    tr_coef=args.tr_coef if not in_warmup else 0.0,
                    plan_coef=(0.0 if args.no_oracle_tree else args.plan_coef),
                    blind_dag_start=args.blind_dag_start,
                    blind_dag_mult=args.blind_dag_mult,
                    tail_weight_max=args.tail_weight_max,
                    amp=args.amp,
                    device=device,
                    wddm_yield_ms=args.wddm_yield_ms,
                    sync_layers=args.sync_layers,
                )
                base_stats.append(st_b)

            soft_update(policy, policy_ema, args.tau_ema)
            if args.warmup_iters > 0 and it == args.warmup_iters:
                policy_ema.load_state_dict(policy.state_dict())
            if args.wddm_yield_ms <= 0.0:
                _maybe_trim_cuda_cache(device, frac=0.72)
            dt_upd = time.time() - t_u0

            def _avg(lst: list[dict[str, float]], key: str) -> float:
                vals = [x[key] for x in lst if key in x and math.isfinite(x[key])]
                return float(np.mean(vals)) if vals else float("nan")

            dt_tot = max(1e-3, ep["dt_base"] + ep["dt_tree"] + dt_upd)
            row = {
                "iter": it,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                "env_steps": total_env_steps,
                "steps_per_s": round(iter_steps / dt_tot, 1),
                "mode": mode,
                "dims": f"{ep['ncv']}x{ep['nmv']}",
                "mech": ep["is_mech"],
                "ep_loss": round(ep["ep_loss"], 3),
                "ep_score_est": round(ep["ep_score_est"], 2),
                "ep_p10": round(float(torch.quantile(ep["unit_score"], 0.10).item()), 1),
                "trip": round(ep["trip_rate"], 3),
                "orc_gap": round(ep["oracle_gap"], 3) if math.isfinite(ep["oracle_gap"]) else None,
                "win_rate": round(ep["tree_win_rate"], 3) if math.isfinite(ep["tree_win_rate"]) else None,
                "l_orc": round(_avg(base_stats, "l_orc"), 4),
                "l_world": round(_avg(base_stats, "l_world"), 4),
                "l_plan": round(_avg(base_stats, "l_plan"), 4),
                "l_ppo": round(_avg(rl_stats, "l_ppo"), 4) if rl_stats else None,
                "l_awr": round(_avg(rl_stats, "l_awr"), 4) if rl_stats else None,
                "l_kl": round(_avg(rl_stats, "l_kl"), 4) if rl_stats else None,
                "unpub_sgn": round(_avg(base_stats, "unpub_sgn"), 3),
                "blind_sgn": round(_avg(base_stats, "blind_sgn"), 3),
                "logk_mae": round(_avg(base_stats, "logk_mae"), 3),
                "infl_mae": round(_avg(base_stats, "infl_mae"), 3),
                "rms": round(_avg(base_stats, "act_rms"), 3),
                "std": round(_avg(base_stats, "std_mean"), 3),
                "orc_w": round(orc_w, 3),
                "lr": round(lr_cur, 7),
                "dt_base": round(ep["dt_base"], 2),
                "dt_tree": round(ep["dt_tree"], 2),
                "dt_roll": round(ep["dt_base"] + ep["dt_tree"], 2),
                "dt_upd": round(dt_upd, 2),
                "t_row": round(dt_tot, 2),
            }
            metrics_f.write(json.dumps(row) + "\n")
            metrics_f.flush()

            if it == start_iter + 1 or it % 5 == 0:
                rl_str = (
                    f"RL: ppo={row['l_ppo']:+.3f} awr={row['l_awr']:.3f} win={row['win_rate']:.2f} gap={row['orc_gap']:.2f}"
                    if row["l_ppo"] is not None
                    else "RL: warmup"
                )
                print(
                    f"[it {it:4d} | {row['elapsed_min']:5.1f}m | {total_env_steps/1e6:5.2f}M ({row['steps_per_s']:6.0f}/s) | "
                    f"{row['dims']:5s}{'*' if row['mech'] else ' '} {mode:12s}] "
                    f"sc~{row['ep_score_est']:+5.1f}(p10={row['ep_p10']:+5.1f}) trip={row['trip']:.2f} | "
                    f"orc={row['l_orc']:.3f} pl={row['l_plan']:.3f} {rl_str} | "
                    f"ID: unp={row['unpub_sgn']:.2f} bld={row['blind_sgn']:.2f} km={row['logk_mae']:.2f} inf={row['infl_mae']:.2f} | "
                    f"rms={row['rms']:.2f} std={row['std']:.2f} ({row['dt_base']:.1f}+{row['dt_tree']:.1f}+{row['dt_upd']:.1f}s)",
                    flush=True,
                )

            is_eval_iter = args.eval_every > 0 and (it % args.eval_every == 0 or it == args.warmup_iters)
            if args.save_every > 0 and (it % args.save_every == 0) and not is_eval_iter:
                save_dense_v3_ckpt(
                    str(out_dir / "last.pt"),
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta={
                        "iter": it,
                        "elapsed_min": row["elapsed_min"],
                        "env_steps": total_env_steps,
                        "best_main": round(best_main, 2) if best_main > -1e8 else -1e9,
                        "best_main_id": best_main_id,
                        "lr": round(lr_cur, 7),
                    },
                )

            if is_eval_iter:
                _maybe_sleep_quiet_hours(
                    args.quiet_hours, device=device, margin_sec=max(0.0, float(args.quiet_eval_margin_min)) * 60.0
                )
                t_e0 = time.time()
                use_ema_eval = bool(args.eval_ema and it > args.warmup_iters)
                eval_pol = policy_ema if use_ema_eval else policy
                ev = evaluate_aiogym_bench_v3(
                    eval_pol,
                    Path(args.refs_dir),
                    device,
                    suites=eval_suites,
                    steps=720,
                    cached_batches=eval_cache,
                    amp=args.amp,
                    sim_device=args.sim_device,
                )
                dt_ev = time.time() - t_e0
                ev_meta = summarize_bench_eval(ev, eval_suites)
                ran_full = bool(ev_meta["complete"])
                main_mean_opt = ev_meta["main_mean"]
                current_id = bench_eval_id(Path(args.refs_dir), eval_suites, cached_batches=eval_cache) if ran_full else None
                is_new_best = (
                    ran_full
                    and main_mean_opt is not None
                    and (current_id != best_main_id or float(main_mean_opt) > best_main)
                )
                if is_new_best and main_mean_opt is not None:
                    best_main_id = current_id
                    best_main = float(main_mean_opt)
                ev_row = {
                    "iter": it,
                    "elapsed_min": row["elapsed_min"],
                    "env_steps": total_env_steps,
                    "complete": ran_full,
                    "main_mean": main_mean_opt,
                    "partial_main_mean": ev_meta["partial_main_mean"],
                    "scored_tracks": ev_meta["scored_tracks"],
                    "raw_only_tracks": ev_meta["raw_only_tracks"],
                    "missing_tracks": ev_meta["missing_tracks"],
                    "best_main": round(best_main, 2) if best_main > -1e8 else None,
                    "best_main_id": best_main_id,
                    "eval_source": "policy_ema" if use_ema_eval else "policy",
                    "lr": round(lr_cur, 7),
                    "suites": ev,
                }
                eval_f.write(json.dumps(ev_row) + "\n")
                eval_f.flush()
                summary = format_bench_summary_line(ev)
                keff_str = ""
                if "synth-12x5" in ev and "q0" in ev["synth-12x5"]:
                    s0 = ev["synth-12x5"]
                    keff_str = f" | Keff=[{s0['q0']},{s0['q1']},{s0['q2']},{s0['q3']}]"
                src_tag = " EMA" if use_ema_eval else ""
                main_str = (
                    f"{main_mean_opt:+.2f}"
                    if main_mean_opt is not None
                    else (
                        f"MISSING(partial={ev_meta['partial_main_mean']:+.2f})"
                        if ev_meta["partial_main_mean"] is not None
                        else "MISSING"
                    )
                )
                print(
                    f"*** [AIOGym Bench v3 it={it}{src_tag} | {row['elapsed_min']:.1f}m | {dt_ev:.1f}s] "
                    f"main={main_str} | {summary}{keff_str}",
                    flush=True,
                )
                save_dense_v3_ckpt(
                    str(out_dir / "last.pt"),
                    policy,
                    aux,
                    policy_ema=policy_ema,
                    opt=opt,
                    meta=ev_row,
                )
                if is_new_best:
                    save_dense_v3_ckpt(
                        str(out_dir / "best.pt"),
                        eval_pol,
                        aux,
                        policy_ema=policy_ema,
                        opt=opt,
                        meta=ev_row,
                    )
                    print(f"    -> NEW BEST v3 checkpoint saved (main={best_main:+.2f}, src={ev_row['eval_source']})", flush=True)
    finally:
        prefetch.stop()
        metrics_f.close()
        eval_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
