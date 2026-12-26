#!/usr/bin/env python3
"""Standalone Fast GPU Trainer for Route 2 Privileged Neural Teacher (`M6PrivTeacher`, ~10M params).

  - Stage A (`--bc-iters 80`): Fast Oracle warm-start (`AdaptiveCausalOracleM2`) + Oracle execution
    noise (`--exec-noise-std 0.25`, `--exec-noise-prob 0.50`) + early Smooth DAgger (`p_student`
    ramp `0.15 -> 0.50` from step 3) + stationary infinite-horizon symlog value regression
    (`detach_value=True`) + replay ring with `MuonAdamW` policy optimizer and `AdamW` value optimizer.
  - Stage B (`--ppo-iters 300`): Drops Oracle completely -> pure GPU Privileged PPO/GAE
    self-improvement with frozen Stage-A anchor KL and decoupled value head updates.
  - Strictly training-only: checkpoints carry `"privileged_teacher": True` (rejected by
    `load_deploy_checkpoint`), and built-in DEV diagnostics are tagged `"privileged_teacher_diag_only": True`.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import asdict
import json, math, random, sys, time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from aio.dense_apc import symlog
from aio.m2_env import AdaptiveCausalOracleM2
from aio.m4.dev_diag_720 import DEFAULT_SUITE_ORDER as DEV_DIAG_SUITE_ORDER, DEV_DIAG_SUITES, build_dev_diag_batch, score_dev_report_0_100
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import _build_training_prior, _clean_metric_json, _cosine_lr, _incumbent_prehistory_action, _resolve_device, save_torch_atomic, write_text_atomic
from aio.m5_search.engine import SearchBatchPrefetcher, SearchTicket, build_batch_for_search_ticket, sample_search_ticket
from aio.m5_search.teacher_bank import compute_outer_pi_sp_mask
from aio.m6.model import M6ObsTracker, extract_m6_step_features
from aio.m6.privileged import (
    M6PrivConfig, M6PrivState, M6PrivTeacher, cat_priv_states, compute_gae_advantages,
    extract_m6_priv_step_features, save_priv_teacher_checkpoint, select_priv_state,
)
from aio.m6.trainer import (
    M6TrainConfig, _gaussian_kl, _mask_obs_by_prior, _phase2_std, _squashed_gaussian_log_prob,
    _step_cost, phase1_lr_at, sample_phase2_ticket,
)
from aio.train import MuonAdamW
from hflash.core.step import observe as hflash_observe, reset as hflash_reset, step as hflash_step
from hflash.core.types import L_FAIL

_T_KEYS = ("cv_feat", "mv_feat", "pair_prior", "priv_cv", "priv_mv", "priv_edge", "cv_mask", "mv_mask", "s_sign")
_PI_MUON_EXCLUDE = ("mu_head.3.", "log_std_head.", "cv_proj", "mv_proj", "gru")


def _stage_a_student_prob(step: int, bc_iters: int) -> float:
    if bc_iters <= 1 or step <= 2 or step % 4 == 0:
        return 0.0
    return 0.15 + 0.35 * min(1.0, float(step - 3) / float(max(1, bc_iters - 3)))


def _stationary_discounted_returns(costs: torch.Tensor, gamma: float) -> torch.Tensor:
    g = float(gamma)
    R = torch.empty_like(costs, dtype=torch.float32)
    t_ctrl = int(costs.shape[1])
    if t_ctrl <= 0:
        return R
    run = -costs[:, -1].float() / max(1e-3, 1.0 - g)
    R[:, -1] = run
    for t in range(t_ctrl - 2, -1, -1):
        run = -costs[:, t].float() + g * run
        R[:, t] = run
    return R


def _explained_var(v_pred: torch.Tensor, target: torch.Tensor) -> float:
    if target.numel() < 2:
        return 0.0
    var_y = float(target.var(unbiased=False).item())
    if not math.isfinite(var_y) or var_y <= 1e-8:
        return 0.0
    ev = 1.0 - float((target - v_pred).var(unbiased=False).item()) / var_y
    return float(ev) if math.isfinite(ev) else 0.0


def _build_stage_a_pi_optimizer(teacher: M6PrivTeacher, lr: float, *, weight_decay: float = 1e-2) -> MuonAdamW:
    muon_ps, adam_wd_ps, adam_no_wd_ps = [], [], []
    for name, p in teacher.named_parameters():
        if not p.requires_grad or name.startswith("value_head."):
            continue
        if p.ndim == 2 and min(p.shape) >= 16 and not any(tok in name for tok in _PI_MUON_EXCLUDE):
            muon_ps.append(p)
        elif p.ndim >= 2 and not name.startswith(("mu_head.3.", "log_std_head.")):
            adam_wd_ps.append(p)
        else:
            adam_no_wd_ps.append(p)
    groups = [
        dict(params=muon_ps, kind="muon", lr=float(lr) * 2.0, lr_mult=2.0, weight_decay=float(weight_decay), momentum=0.95),
        dict(params=adam_wd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=float(weight_decay), betas=(0.9, 0.95)),
        dict(params=adam_no_wd_ps, kind="adamw", lr=float(lr), lr_mult=1.0, weight_decay=0.0, betas=(0.9, 0.95)),
    ]
    return MuonAdamW([g for g in groups if g["params"]], lr=float(lr))


def _resolve_mb(n_cv: int, batch_size: int, base_mb: int) -> int:
    return max(1, min(int(batch_size), max(1, base_mb // 4) if n_cv >= 40 else (max(1, base_mb // 2) if n_cv >= 20 else max(1, base_mb))))


@torch.no_grad()
def eval_priv_teacher_dev(
    teacher: M6PrivTeacher, *, suites: Sequence[str] = DEV_DIAG_SUITE_ORDER, steps: int = 384,
    n_scale: float = 0.5, device: Union[str, torch.device] = "cpu", use_bf16: bool = False,
) -> dict[str, Any]:
    """Privileged-only DEV diagnostic on `DEV_DIAG_SUITE_ORDER` (NEVER a deployable public score)."""
    dev = torch.device(device)
    dev_str = dev.type if dev.type in ("cpu", "cuda", "mps") else "cpu"
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    was_train = teacher.training
    teacher.eval()
    lbl = f"0-{int(steps)}"

    def _run_suite(batch: Any, unpaired: bool) -> dict[str, Any]:
        st = hflash_reset(batch, calm=False)
        B = int(batch.n)
        outer_pi_bm = compute_outer_pi_sp_mask(batch, device=dev)
        told_u = torch.full((B,), not unpaired, device=dev, dtype=torch.bool)
        act_rows = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(device=dev, dtype=torch.float64)
        k_first = batch.k_first.detach().cpu()
        eff_loss = torch.zeros((int(steps), B), device=dev, dtype=torch.float64)
        eff_out = torch.zeros((int(steps), B), device=dev, dtype=torch.float64)
        stopped = (st.fail | st.tripped).to(device=dev, dtype=torch.bool)
        obs_tr, t_st, prev_yt = None, None, st.yt.clone()
        for k in range(int(steps)):
            obs = hflash_observe(batch, st, k, units="physical", unpaired=unpaired)
            cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = extract_m6_step_features(obs, obs_tr, units="physical", use_nominal_slew=True, device=dev)
            p_cv, p_mv, p_edge = extract_m6_priv_step_features(batch, st, prev_yt, k, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                tout = teacher.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign, t_st)
            t_st = tout["state"]
            _, clip_k = compute_public_write_auth_and_clip(obs, tout["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0), device=dev, unbatched=False, use_fp64=(dev.type == "cpu"))
            exec_k = clip_k * ((~(st.fail | st.tripped)).to(device=dev, dtype=torch.bool) & (~stopped))[:, None].float()
            obs_tr, prev_yt = obs_tr.with_prev_act(exec_k), st.yt.clone()
            st, out = hflash_step(batch, st, exec_k.to(batch.device, batch.dtype), k, guard_mode="adaptive", calm=False, unpermute=True)
            stopped = stopped | (out.fail | out.trip | (~torch.isfinite(out.loss))).to(device=dev, dtype=torch.bool)
            lk = out.loss.to(device=dev, dtype=torch.float64).nan_to_num(L_FAIL, L_FAIL, L_FAIL).clamp(0.0, L_FAIL)
            eff_loss[k] = torch.where(stopped, torch.full_like(lk, float(L_FAIL)), lk)
            eff_out[k] = torch.where(stopped, act_rows, out.outside.to(device=dev, dtype=torch.float64).sum(dim=-1))
        el_c, eo_c, stp_c, ar_c = eff_loss.cpu(), eff_out.cpu(), stopped.cpu(), act_rows.cpu()
        units_rec, sc_l_all, ib_all = [], [], []
        for u in range(B):
            kf = max(0, min(int(k_first[u].item()), int(steps) - 1))
            sc_l = float(el_c[kf:, u].mean().item())
            tot_a = float(int(steps) - kf) * float(ar_c[u].item())
            sc_l_all.append(sc_l)
            ib_all.append(100.0 * (1.0 - float(eo_c[kf:, u].sum().item()) / tot_a) if tot_a > 0.0 else 0.0)
            units_rec.append({"windows": {lbl: {"slot": "full", "scored_loss": sc_l, "loss": float(el_c[:, u].mean().item())}}})
        return {"full_window_label": lbl, "windows": {lbl: {"slot": "full", "safe_pct": 100.0 * float((~stp_c).float().mean().item()), "mean_loss": sum(sc_l_all) / max(len(sc_l_all), 1), "in_band_pct": sum(ib_all) / max(len(ib_all), 1)}}, "units": units_rec}

    suites_out: dict[str, Any] = {}
    for sname in suites:
        spec = DEV_DIAG_SUITES[sname]
        batch = build_dev_diag_batch(sname, n_scale=float(n_scale), steps=int(steps), device=("cpu" if spec.kind == "mech_train6" else dev_str))
        entry = _run_suite(batch, unpaired=bool(spec.unpaired))
        suites_out[sname] = {"kind": "blind_counterfactual", "arms": {a: entry for a in ("real_history", "no_probe", "allow_probe")}} if spec.kind == "blind_counterfactual" else {"kind": spec.kind, **entry}
    scored = score_dev_report_0_100({"config": {"steps": int(steps), "n_scale": float(n_scale)}, "suites": suites_out})
    if was_train:
        teacher.train()
    return {"privileged_teacher_diag_only": True, "deployable_public_score": False, "steps": int(steps), "n_scale": float(n_scale), "bench_score": scored.get("bench_score"), "safe_pct": scored.get("mean_safe_pct"), "suite_bench_scores": scored.get("suite_bench_scores"), "suite_safe_pct": scored.get("suite_safe_pct")}


@torch.no_grad()
def _collect_stage_a(
    teacher: M6PrivTeacher, tkt: SearchTicket, *, step_idx: int, p_student: float,
    args: argparse.Namespace, dev: torch.device, ac_type: str, use_bf16: bool, prefetcher: Optional[SearchBatchPrefetcher],
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_ctrl, fp64 = int(args.bc_episode_steps), (dev.type == "cpu")
    teacher.eval()
    batch, state, _ = prefetcher.get(tkt, device=dev) if prefetcher is not None else build_batch_for_search_ticket(tkt, steps=t_ctrl, device=dev)
    sim_dev, B, M, pre, unpaired = batch.device, int(batch.n), int(batch.nmv), int(tkt.prehistory_steps), (tkt.prior_mode == "none")
    prior_b = _build_training_prior(hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired), prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
    outer_pi_bm, told_u = compute_outer_pi_sp_mask(batch, device=dev), torch.full((B,), not unpaired, device=dev, dtype=torch.bool)
    gen = torch.Generator(device="cpu").manual_seed(((int(args.seed) * 1000003) ^ (int(step_idx) * 7919) ^ 0x50524956) & 0x7FFFFFFF)
    is_stu_u = torch.zeros(B, device=dev, dtype=torch.bool) if p_student <= 0.0 else (torch.rand(B, generator=gen) < float(p_student)).to(dev)
    need_stu, orc_idx = bool(is_stu_u.any().item()), (~is_stu_u).nonzero().flatten()
    wcl_ora = bool(getattr(args, "wired_closed_loop_oracle", False))
    oracle = AdaptiveCausalOracleM2(
        horizon=int(args.oracle_horizon), replan_every=int(args.oracle_replan_every),
        fast_linear_kernels=True, wired_closed_loop=wcl_ora,
    )
    oracle.reset(batch)
    obs_tr, t_st, prev_yt, pi_int = None, None, state.yt.clone(), torch.zeros((B, M), device=dev)
    seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _T_KEYS}

    for k_p in range(pre):
        obs_p = hflash_observe(batch, state, k_p, units="normalized", unpaired=unpaired)
        cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = extract_m6_step_features(_mask_obs_by_prior(obs_p, prior_b, tkt.prior_mode), obs_tr, units="normalized", use_nominal_slew=True, device=dev)
        p_cv, p_mv, p_edge = extract_m6_priv_step_features(batch, state, prev_yt, k_p, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev)
        for k_nm, ft in zip(_T_KEYS, (cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign)):
            seq_buf[k_nm].append(ft)
        if need_stu:
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                t_st = teacher.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign, t_st)["state"]
        a_inc, pi_int = _incumbent_prehistory_action(obs_p, mode=tkt.prehistory_mode, k=k_p, b=B, m=M, gen=gen, pi_int=pi_int, device=dev)
        _, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=dev, unbatched=False, use_fp64=fp64)
        exec_p = clip_p * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
        obs_tr, prev_yt = obs_tr.with_prev_act(exec_p), state.yt.clone()
        state, _ = hflash_step(batch, state, exec_p.to(sim_dev, batch.dtype), k_p, guard_mode=args.guard_mode, calm=bool(tkt.quiet), unpermute=True)

    noise_std = float(getattr(args, "exec_noise_std", 0.25))
    noise_prob = float(getattr(args, "exec_noise_prob", 0.50))
    use_noise = (not bool(tkt.quiet)) and noise_std > 0.0 and noise_prob > 0.0
    n_mask = (torch.rand((t_ctrl, B, M), generator=gen) < noise_prob).to(dev) if use_noise else None
    n_val = (torch.randn((t_ctrl, B, M), generator=gen) * noise_std).to(dev) if use_noise else None

    ora_l, am_l, al_l, c_l, roll_trip = [], [], [], [], torch.zeros(B, device=dev, dtype=torch.bool)
    st_handoff = state.clone() if orc_idx.numel() > 0 else None
    for t_i in range(t_ctrl):
        k_sim = pre + t_i
        obs_t = hflash_observe(batch, state, k_sim, units="normalized", unpaired=unpaired)
        cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = extract_m6_step_features(_mask_obs_by_prior(obs_t, prior_b, tkt.prior_mode), obs_tr, units="normalized", use_nominal_slew=True, device=dev)
        p_cv, p_mv, p_edge = extract_m6_priv_step_features(batch, state, prev_yt, k_sim, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev)
        for k_nm, ft in zip(_T_KEYS, (cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign)):
            seq_buf[k_nm].append(ft)
        alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
        mvc = obs_t.get("mv_confirmed")
        mv_conf = ((mvc.to(dev) > 0.5) if isinstance(mvc, torch.Tensor) else (torch.as_tensor(mvc, device=dev) > 0.5)) if mvc is not None else torch.ones((B, M), device=dev, dtype=torch.bool)
        if wcl_ora:
            a_oc, _ = oracle.query(batch, state, k_sim, s_sign, mm * mv_conf.float())
            tr_step = (
                oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                if oracle._wired_trusted_pub is not None
                else torch.ones((B, M), device=dev, dtype=torch.bool)
            )
            auth_t, a_o_pub = compute_public_write_auth_and_clip(obs_t, (a_oc.to(dev) * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step, 0.0), device=dev, unbatched=False, use_fp64=fp64)
            a_o_pub = a_o_pub.masked_fill(~tr_step, 0.0)
        else:
            tr_step = ~outer_pi_bm
            a_oc, _ = oracle.query(batch, state, k_sim, s_sign, mm * mv_conf.float() * (~outer_pi_bm).float())
            auth_t, a_o_pub = compute_public_write_auth_and_clip(obs_t, (a_oc.to(dev) * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(outer_pi_bm, 0.0), device=dev, unbatched=False, use_fp64=fp64)
            a_o_pub = a_o_pub.masked_fill(outer_pi_bm, 0.0)
        if need_stu:
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                tout = teacher.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign, t_st)
            t_st = tout["state"]
            a_s_in = tout["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            if not wcl_ora:
                a_s_in = a_s_in.masked_fill(outer_pi_bm, 0.0)
            _, a_stu = compute_public_write_auth_and_clip(obs_t, a_s_in, device=dev, unbatched=False, use_fp64=fp64)
            if not wcl_ora:
                a_stu = a_stu.masked_fill(outer_pi_bm, 0.0)
        else:
            a_stu = a_o_pub
        if n_mask is not None and n_val is not None:
            a_nsy = torch.where(n_mask[t_i], (a_o_pub + n_val[t_i]).clamp(-1.0, 1.0), a_o_pub).masked_fill(~tr_step, 0.0)
            _, a_orc = compute_public_write_auth_and_clip(obs_t, a_nsy, device=dev, unbatched=False, use_fp64=fp64)
            a_orc = a_orc.masked_fill(~tr_step, 0.0)
        else:
            a_orc = a_o_pub
        exec_t = torch.where(is_stu_u[:, None], a_stu, a_orc) * alive_pre[:, None].float()
        obs_tr, prev_yt = obs_tr.with_prev_act(exec_t), state.yt.clone()
        state, out_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_sim, guard_mode=args.guard_mode, calm=bool(tkt.quiet), unpermute=True)
        ct, evt = _step_cost(out_t, dev, extra_dead=~alive_pre)
        roll_trip = roll_trip | evt
        ora_l.append((a_o_pub * s_sign * mm).clamp(-1.0, 1.0)); am_l.append(auth_t & (mm > 0.5) & alive_pre[:, None] & tr_step); al_l.append(alive_pre); c_l.append(ct)

    costs = torch.stack(c_l, dim=1)
    hold_ok = torch.ones(B, device=dev, dtype=torch.bool)
    if st_handoff is not None and orc_idx.numel() > 0:
        idx_s = orc_idx.to(sim_dev)
        bh, sth = batch.select_units(idx_s), st_handoff.select_units(idx_s)
        za, htrip, hsum = torch.zeros((bh.n, M), device=sim_dev, dtype=batch.dtype), (sth.fail | sth.tripped).to(device=dev, dtype=torch.bool), torch.zeros(bh.n, device=dev)
        for th in range(t_ctrl):
            sth, oh = hflash_step(bh, sth, za, pre + th, guard_mode=args.guard_mode, calm=bool(tkt.quiet), unpermute=True)
            ch, evh = _step_cost(oh, dev)
            htrip, hsum = htrip | evh, hsum + ch
        hold_ok[orc_idx] = ((~roll_trip[orc_idx]) & htrip) | ((~roll_trip[orc_idx]) & (costs[orc_idx].mean(dim=1) <= (hsum / float(t_ctrl)) * 1.1 + 0.5))

    R = _stationary_discounted_returns(costs, float(args.gamma))
    traj = {k: torch.stack(v, dim=1).detach().cpu() for k, v in seq_buf.items()}
    traj.update(pre=int(pre), oracle_a_can=torch.stack(ora_l, dim=1).detach().cpu(), act_mask=(torch.stack(am_l, dim=1) & hold_ok[:, None, None]).detach().cpu(), alive=torch.stack(al_l, dim=1).detach().cpu(), ret_sym=symlog(R).detach().cpu())
    return traj, {"op_cost": float(costs.mean().item()), "trip_rate": float(roll_trip.float().mean().item()), "domain": str(tkt.domain), "family": str(tkt.family)}


@torch.no_grad()
def _collect_stage_b(
    teacher: M6PrivTeacher, tkt: SearchTicket, *, p2_idx: int,
    args: argparse.Namespace, dev: torch.device, ac_type: str, use_bf16: bool, prefetcher: Optional[SearchBatchPrefetcher],
) -> tuple[dict[str, Any], dict[str, Any]]:
    H, k0, fp64 = int(args.horizon), int(tkt.prehistory_steps), (dev.type == "cpu")
    teacher.eval()
    tkt_b = SearchTicket(**{**asdict(tkt), "prehistory_steps": 0})
    batch, state, _ = prefetcher.get(tkt_b, device=dev, steps=k0 + H + 1) if prefetcher is not None else build_batch_for_search_ticket(tkt_b, steps=k0 + H + 1, device=dev)
    sim_dev, B, M, unpaired = batch.device, int(batch.n), int(batch.nmv), (tkt.prior_mode == "none")
    prior_b = _build_training_prior(hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired), prior_mode=tkt.prior_mode, seed=tkt.env_seed, device=dev)
    outer_pi_bm, told_u = compute_outer_pi_sp_mask(batch, device=dev), torch.full((B,), not unpaired, device=dev, dtype=torch.bool)
    gen = torch.Generator(device="cpu").manual_seed(((int(args.seed) * 1000003) ^ (int(p2_idx) * 104729) ^ 0x50504F32) & 0x7FFFFFFF)
    ext_pre_u = (torch.rand(B, generator=gen) < 0.5).to(dev) if unpaired else torch.zeros(B, device=dev, dtype=torch.bool)
    obs_tr, t_st, prev_yt, pi_int = None, None, state.yt.clone(), torch.zeros((B, M), device=dev)
    pre_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _T_KEYS}

    for k in range(k0):
        obs_k = hflash_observe(batch, state, k, units="normalized", unpaired=unpaired)
        cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = extract_m6_step_features(_mask_obs_by_prior(obs_k, prior_b, tkt.prior_mode), obs_tr, units="normalized", use_nominal_slew=True, device=dev)
        p_cv, p_mv, p_edge = extract_m6_priv_step_features(batch, state, prev_yt, k, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev)
        for k_nm, ft in zip(_T_KEYS, (cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign)):
            pre_buf[k_nm].append(ft)
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
            tout = teacher.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign, t_st)
        t_st, a_raw = tout["state"], tout["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        if bool(ext_pre_u.any().item()):
            a_ext, pi_int = _incumbent_prehistory_action(obs_k, mode="prbs", k=k, b=B, m=M, gen=gen, pi_int=pi_int, device=dev)
            a_raw = torch.where(ext_pre_u[:, None], a_ext, a_raw)
        _, clip_k = compute_public_write_auth_and_clip(obs_k, a_raw, device=dev, unbatched=False, use_fp64=fp64)
        exec_k = clip_k * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
        obs_tr, prev_yt = obs_tr.with_prev_act(exec_k), state.yt.clone()
        state, _ = hflash_step(batch, state, exec_k.to(sim_dev, batch.dtype), k, guard_mode=args.guard_mode, calm=bool(tkt.quiet), unpermute=True)

    eps_all = torch.randn((H, B, M), generator=gen, dtype=torch.float32).to(dev)
    h_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _T_KEYS}
    ur_l, lp_l, am_l, al_l, c_l, vs_l, trip_u = [], [], [], [], [], [], torch.zeros(B, device=dev, dtype=torch.bool)
    for t_i in range(H):
        k_abs = k0 + t_i
        obs_t = hflash_observe(batch, state, k_abs, units="normalized", unpaired=unpaired)
        cv_f, mv_f, pair_pr, cm, mm, s_sign, _, obs_tr = extract_m6_step_features(_mask_obs_by_prior(obs_t, prior_b, tkt.prior_mode), obs_tr, units="normalized", use_nominal_slew=True, device=dev)
        p_cv, p_mv, p_edge = extract_m6_priv_step_features(batch, state, prev_yt, k_abs, told_mask=told_u, s_sign=s_sign, outer_pi_bm=outer_pi_bm, device=dev)
        for k_nm, ft in zip(_T_KEYS, (cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign)):
            h_buf[k_nm].append(ft)
        alive_pre = (~(state.fail | state.tripped)).to(device=dev, dtype=torch.bool)
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
            tout = teacher.step(cv_f, mv_f, pair_pr, p_cv, p_mv, p_edge, cm, mm, s_sign, t_st)
        t_st = tout["state"]
        mu_t, sig_t = tout["mu_phys"].float(), _phase2_std(tout["log_std_phys"], float(args.std_min), float(args.std_max))
        u_raw = (mu_t + sig_t * eps_all[t_i]).clamp(-6.0, 6.0)
        auth_t, clip_t = compute_public_write_auth_and_clip(obs_t, (torch.tanh(u_raw) * mm * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0), device=dev, unbatched=False, use_fp64=fp64)
        act_m = auth_t & (mm > 0.5) & alive_pre[:, None]
        am_f = act_m.float()
        lp_old = (_squashed_gaussian_log_prob(u_raw, mu_t, sig_t) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
        exec_t = clip_t * alive_pre[:, None].float()
        obs_tr, prev_yt = obs_tr.with_prev_act(exec_t), state.yt.clone()
        state, os_t = hflash_step(batch, state, exec_t.to(sim_dev, batch.dtype), k_abs, guard_mode=args.guard_mode, calm=bool(tkt.quiet), unpermute=True)
        ct, evt = _step_cost(os_t, dev, extra_dead=~alive_pre)
        trip_u = trip_u | evt
        ur_l.append(u_raw); lp_l.append(lp_old); am_l.append(act_m); al_l.append(alive_pre); c_l.append(ct); vs_l.append(tout["v_sym"].float())

    fb = extract_m6_step_features(_mask_obs_by_prior(hflash_observe(batch, state, k0 + H, units="normalized", unpaired=unpaired), prior_b, tkt.prior_mode), obs_tr, units="normalized", use_nominal_slew=True, device=dev)
    p_cv_b, p_mv_b, p_edge_b = extract_m6_priv_step_features(batch, state, prev_yt, k0 + H, told_mask=told_u, s_sign=fb[5], outer_pi_bm=outer_pi_bm, device=dev)
    with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
        v_boot_sym = teacher.step(fb[0], fb[1], fb[2], p_cv_b, p_mv_b, p_edge_b, fb[3], fb[4], fb[5], t_st)["v_sym"].float()

    costs, alive_seq, act_seq, v_sym_seq = torch.stack(c_l, dim=1), torch.stack(al_l, dim=1), torch.stack(am_l, dim=1), torch.stack(vs_l, dim=1)
    ret_sym_target, adv_seq, _ = compute_gae_advantages(costs, alive_seq, v_sym_seq, v_boot_sym, alive_end=~(state.fail | state.tripped).to(dev), gamma=float(args.gamma), gae_lambda=float(args.gae_lambda))
    rollout = {
        "B": B, "k0": k0, "prefix": ({k: torch.stack(v, dim=1).detach().cpu() for k, v in pre_buf.items()} if k0 > 0 else None),
        **{k: torch.stack(v, dim=1).detach().cpu() for k, v in h_buf.items()},
        "u_raw": torch.stack(ur_l, dim=1).detach().cpu(), "lp_old": torch.stack(lp_l, dim=1).detach().cpu(),
        "act_mask": act_seq.detach().cpu(), "alive": alive_seq.detach().cpu(),
        "adv": adv_seq.detach().cpu(), "ret_sym_target": ret_sym_target.detach().cpu(),
    }
    return rollout, {"op_cost": float(costs.mean().item()), "trip_rate": float(trip_u.float().mean().item()), "domain": str(tkt.domain), "family": str(tkt.family)}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Route 2 Fast GPU Privileged Teacher Trainer (`M6PrivTeacher`)")
    ap.add_argument("--out", "--out-dir", dest="out_dir", type=str, default="runs/m6_priv_teacher")
    ap.add_argument("--seed", type=int, default=6101)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", nargs="?", const="AUTO", default="AUTO")
    ap.add_argument("--stop-after", type=int, default=None)
    for fl, df in (("--d-ch", 384), ("--d-edge", 96), ("--n-layers", 5), ("--n-heads", 6), ("--d-z", 64), ("--d-z-edge", 32), ("--bc-iters", 80), ("--bc-batch-size", 32), ("--bc-episode-steps", 192), ("--bc-updates-per-iter", 6), ("--bc-ring-size", 8), ("--oracle-replan-every", 2), ("--oracle-horizon", 80), ("--ppo-iters", 300), ("--ppo-epochs", 2), ("--horizon", 256), ("--batch-units", 32), ("--max-units-48", 8), ("--max-units-mech", 16), ("--micro-batch", 16), ("--eval-every", 20), ("--eval-steps", 384), ("--full-eval-every", 0), ("--save-every", 20), ("--env-workers", 2)):
        ap.add_argument(fl, type=int, default=df)
    for fl, df in (("--bc-lr", 5e-4), ("--ppo-lr", 1e-4), ("--value-lr", 1e-3), ("--exec-noise-std", 0.25), ("--exec-noise-prob", 0.50), ("--gamma", 0.995), ("--gae-lambda", 0.95), ("--kl-coef", 0.02), ("--value-coef", 0.5), ("--ent-coef", 1e-3), ("--ppo-clip", 0.15), ("--std-min", 0.04), ("--std-max", 0.15), ("--grad-clip", 1.0), ("--eval-n-scale", 0.5)):
        ap.add_argument(fl, type=float, default=df)
    ap.add_argument("--include-siso", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wired-closed-loop-oracle", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--guard-mode", type=str, default="adaptive_fast")
    return ap


def train_priv_teacher(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(str(args.device))
    use_bf16 = bool(args.bf16 and dev.type == "cuda")
    ac_type = dev.type if dev.type in ("cuda", "cpu", "xpu", "hpu", "mps") else "cpu"
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    last_teacher_p, best_teacher_p, state_p = out_dir / "last_priv_teacher.pt", out_dir / "best_priv_teacher.pt", out_dir / "last_state.pt"
    metrics_p, eval_p = out_dir / "metrics.jsonl", out_dir / "eval_history.jsonl"

    torch.manual_seed(int(args.seed))
    t_cfg = M6PrivConfig(d_ch=args.d_ch, d_edge=args.d_edge, n_layers=args.n_layers, n_heads=args.n_heads, d_z=args.d_z, d_z_edge=args.d_z_edge)
    teacher = M6PrivTeacher(t_cfg).to(dev)
    anchor_teacher: Optional[M6PrivTeacher] = None
    n_params, bc_iters, ppo_iters = sum(p.numel() for p in teacher.parameters()), max(0, int(args.bc_iters)), max(0, int(args.ppo_iters))
    tot_steps = bc_iters + ppo_iters
    target_end = min(tot_steps, int(args.stop_after)) if args.stop_after is not None else tot_steps

    m6_ref_cfg = M6TrainConfig(
        size="small", seed=int(args.seed), phase1_batch_size=int(args.bc_batch_size),
        max_batch_24=max(1, int(args.bc_batch_size) // 2), max_batch_48=max(1, int(args.max_units_48)),
        max_batch_mech=max(1, int(args.max_units_mech)), max_batch_mech_heavy=max(1, int(args.max_units_mech) // 2),
        episode_steps=int(args.bc_episode_steps), max_prehistory=min(64, int(args.bc_episode_steps)),
        phase2_algo="aac", phase2_batch_units=int(args.batch_units), phase2_max_units_48=int(args.max_units_48),
        phase2_max_units_mech=int(args.max_units_mech), phase2_horizon=int(args.horizon),
        phase2_prefix_choices=tuple(sorted({0, min(32, int(args.horizon)), min(64, int(args.horizon))})),
        include_siso=bool(getattr(args, "include_siso", True)),
        guard_mode=args.guard_mode,  # type: ignore[arg-type]
    )
    p1_tkt_cfg = m6_ref_cfg.to_phase1_ticket_config()
    stage = "stage_a" if bc_iters > 0 else "stage_b"
    pi_params = [p for name, p in teacher.named_parameters() if p.requires_grad and not name.startswith("value_head.")]
    v_params = [p for p in teacher.value_head.parameters() if p.requires_grad]

    def _make_pi_opt(st_name: str) -> torch.optim.Optimizer:
        if st_name == "stage_a":
            return _build_stage_a_pi_optimizer(teacher, float(args.bc_lr), weight_decay=1e-2)
        return torch.optim.AdamW(pi_params, lr=float(args.ppo_lr), weight_decay=1e-2, betas=(0.9, 0.99))

    opt_pi: torch.optim.Optimizer = _make_pi_opt(stage)
    opt_v = torch.optim.AdamW(v_params, lr=float(args.value_lr), weight_decay=1e-2, betas=(0.9, 0.99))
    recent_ring: deque[dict[str, Any]] = deque(maxlen=max(1, int(args.bc_ring_size)))
    ring_rng = random.Random((int(args.seed) * 2654435761) & 0xFFFFFFFF)
    completed_step, best_score, best_step = 0, -1e18, -1

    res_p = state_p if (args.resume and str(args.resume).strip().upper() == "AUTO" and state_p.is_file()) else (Path(str(args.resume)).expanduser() if (args.resume and str(args.resume).strip().upper() != "AUTO") else None)
    if res_p is not None and res_p.is_file():
        ck = torch.load(res_p, map_location="cpu", weights_only=False)
        completed_step, stage = int(ck.get("step", 0)), str(ck.get("stage", stage))
        teacher.load_state_dict(ck["teacher_state_dict"], strict=True)
        if ck.get("anchor_state_dict") is not None:
            anchor_teacher = copy.deepcopy(teacher).to(dev).eval().requires_grad_(False)
            anchor_teacher.load_state_dict(ck["anchor_state_dict"], strict=True)
        opt_pi = _make_pi_opt(stage)
        opt_v = torch.optim.AdamW(v_params, lr=float(args.value_lr), weight_decay=1e-2, betas=(0.9, 0.99))
        if ck.get("value_optimizer_state_dict") is not None:
            opt_v.load_state_dict(ck["value_optimizer_state_dict"])
            if ck.get("optimizer_state_dict") is not None:
                opt_pi.load_state_dict(ck["optimizer_state_dict"])
        elif ck.get("optimizer_state_dict") is not None:
            try:
                opt_pi.load_state_dict(ck["optimizer_state_dict"])
            except ValueError:
                pass
        best_score, best_step = float(ck.get("best_score", -1e18)), int(ck.get("best_step", -1))

    write_text_atomic(out_dir / "config.json", json.dumps(_clean_metric_json({"params": n_params, "priv_cfg": t_cfg.to_dict(), "args": vars(args)}), indent=2, allow_nan=False) + "\n")
    prefetcher = SearchBatchPrefetcher(workers=int(args.env_workers), max_prefetch=4, steps=int(args.bc_episode_steps)) if int(args.env_workers) > 0 else None

    def _save(step_i: int) -> None:
        meta = {"stage": stage, "seed": int(args.seed), "best_score": (best_score if best_step > 0 else None)}
        save_priv_teacher_checkpoint(teacher, last_teacher_p, step=step_i, meta=meta)
        if not best_teacher_p.is_file():
            save_priv_teacher_checkpoint(teacher, best_teacher_p, step=step_i, meta=meta)
        save_torch_atomic(state_p, {"step": int(step_i), "stage": stage, "teacher_state_dict": teacher.state_dict(), "anchor_state_dict": (anchor_teacher.state_dict() if anchor_teacher is not None else None), "optimizer_state_dict": opt_pi.state_dict(), "value_optimizer_state_dict": opt_v.state_dict(), "best_score": float(best_score), "best_step": int(best_step)})

    try:
        for step in range(completed_step + 1, target_end + 1):
            ts0, in_a = time.perf_counter(), (step <= bc_iters)
            if prefetcher is not None:
                for nxt in range(step + 1, min(target_end + 1, step + 3)):
                    if nxt <= bc_iters:
                        prefetcher.submit(sample_search_ticket(nxt - 1, p1_tkt_cfg), steps=int(args.bc_episode_steps))
                    else:
                        ntk = sample_phase2_ticket(nxt - bc_iters - 1, m6_ref_cfg)
                        prefetcher.submit(SearchTicket(**{**asdict(ntk), "prehistory_steps": 0}), steps=int(ntk.prehistory_steps) + int(args.horizon) + 1)
            if (not in_a) and stage != "stage_b":
                stage = "stage_b"
                recent_ring.clear()
                anchor_teacher = copy.deepcopy(teacher).to(dev).eval().requires_grad_(False)
                opt_pi = _make_pi_opt("stage_b")
            elif (not in_a) and anchor_teacher is None:
                anchor_teacher = copy.deepcopy(teacher).to(dev).eval().requires_grad_(False)

            if in_a:
                p_stu, lr = _stage_a_student_prob(step, bc_iters), phase1_lr_at(step, bc_iters, float(args.bc_lr), warmup_steps=min(5, bc_iters), min_ratio=0.2)
                for pg in opt_pi.param_groups:
                    pg["lr"] = float(lr) * float(pg.get("lr_mult", 1.0))
                for pg in opt_v.param_groups:
                    pg["lr"] = float(args.value_lr)
                traj, cs = _collect_stage_a(teacher, sample_search_ticket(step - 1, p1_tkt_cfg), step_idx=step, p_student=p_stu, args=args, dev=dev, ac_type=ac_type, use_bf16=use_bf16, prefetcher=prefetcher)
                recent_ring.append(traj)
                n_u = max(1, int(args.bc_updates_per_iter))
                teacher.train()
                pi_a = vl_a = ev_a = gn_pi_a = gn_v_a = 0.0
                for u_i in range(n_u):
                    tr = recent_ring[-1] if (u_i < 2 or len(recent_ring) == 1) else ring_rng.choice(list(recent_ring))
                    B, C, pre = int(tr["cv_feat"].shape[0]), int(tr["cv_feat"].shape[2]), int(tr["pre"])
                    mb = _resolve_mb(C, B, int(args.micro_batch))
                    am_denom, al_denom = tr["act_mask"].float().sum().clamp_min(1.0).to(dev), tr["alive"].float().sum().clamp_min(1.0).to(dev)
                    opt_pi.zero_grad(set_to_none=True)
                    opt_v.zero_grad(set_to_none=True)
                    upi, uvl = 0.0, 0.0
                    vp_l: list[torch.Tensor] = []
                    for b0 in range(0, B, mb):
                        sl = slice(b0, min(B, b0 + mb))
                        tin = tuple(tr[k][sl].to(dev, non_blocking=True) for k in _T_KEYS)
                        ora, am, al, rsym = tr["oracle_a_can"][sl].to(dev), tr["act_mask"][sl].to(dev), tr["alive"][sl].to(dev), tr["ret_sym"][sl].to(dev)
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                            out = teacher.forward_seq(*tin, state=None, grad_ckpt=bool(args.grad_ckpt), detach_value=True)
                        am_f, al_f = am.float(), al.float()
                        v_c = out["v_sym"][:, pre:].float()
                        vp_l.append(v_c.detach().cpu())
                        l_pi = (F.smooth_l1_loss(out["a_can"][:, pre:].float(), ora.float(), beta=0.03, reduction="none") * am_f).sum() / am_denom
                        l_rail = 1e-3 * ((out["mu_phys"][:, pre:].float().abs() - 3.0).clamp_min(0.0).pow(2) * am_f).sum() / am_denom
                        l_val = (0.5 * (v_c - rsym.float()).square() * al_f).sum() / al_denom
                        loss_mb = l_pi + l_rail + float(args.value_coef) * l_val
                        if loss_mb.requires_grad:
                            loss_mb.backward()
                        upi += float(l_pi.detach().item()); uvl += float(l_val.detach().item())
                    pi_g = [p for p in pi_params if p.grad is not None]
                    v_g = [p for p in v_params if p.grad is not None]
                    gn_pi = float(torch.nn.utils.clip_grad_norm_(pi_g, float(args.grad_clip)).item()) if pi_g else 0.0
                    gn_v = float(torch.nn.utils.clip_grad_norm_(v_g, float(args.grad_clip)).item()) if v_g else 0.0
                    if pi_g and math.isfinite(gn_pi) and gn_pi > 0.0:
                        opt_pi.step()
                    if v_g and math.isfinite(gn_v) and gn_v > 0.0:
                        opt_v.step()
                    al_u = tr["alive"].bool()
                    ev_a += _explained_var(torch.cat(vp_l, dim=0)[al_u].float(), tr["ret_sym"][al_u].float())
                    pi_a += upi; vl_a += uvl; gn_pi_a += gn_pi; gn_v_a += gn_v
                row = {"step": step, "stage": "stage_a", "domain": cs["domain"], "family": cs["family"], "op_cost": cs["op_cost"], "trip_rate": cs["trip_rate"], "loss_pi": pi_a / n_u, "value_loss": vl_a / n_u, "ev": ev_a / n_u, "grad_norm": gn_pi_a / n_u, "grad_norm_v": gn_v_a / n_u, "p_student": p_stu, "lr": lr, "dt_s": round(time.perf_counter() - ts0, 2)}
                print(f"[priv_teacher:A step={step}/{tot_steps}] {cs['domain']}({cs['family']}) op={cs['op_cost']:.2f} pi={row['loss_pi']:.4f} vl={row['value_loss']:.4f} ev={row['ev']:.3f} gn={row['grad_norm']:.2f} gnv={row['grad_norm_v']:.2f} t={row['dt_s']:.1f}s", flush=True)
            else:
                p2_i = step - bc_iters - 1
                lr = _cosine_lr(p2_i, max(1, ppo_iters), float(args.ppo_lr), 0.15, 0.05)
                for pg in opt_pi.param_groups:
                    pg["lr"] = lr
                for pg in opt_v.param_groups:
                    pg["lr"] = float(args.value_lr)
                rollout, cs = _collect_stage_b(teacher, sample_phase2_ticket(p2_i, m6_ref_cfg), p2_idx=p2_i, args=args, dev=dev, ac_type=ac_type, use_bf16=use_bf16, prefetcher=prefetcher)
                B, k0, prefix, T, C = int(rollout["B"]), int(rollout["k0"]), rollout["prefix"], int(rollout["cv_feat"].shape[1]), int(rollout["cv_feat"].shape[2])
                mb = _resolve_mb(C, B, int(args.micro_batch))

                def _pref_st(net: M6PrivTeacher) -> Optional[M6PrivState]:
                    if prefix is None or k0 <= 0:
                        return None
                    sts = []
                    for b0 in range(0, B, mb):
                        st_b: Optional[M6PrivState] = None
                        for t_s in range(0, k0, T):
                            pin = tuple(prefix[k][b0 : min(B, b0 + mb), t_s : min(k0, t_s + T)].to(dev) for k in _T_KEYS)
                            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                                st_b = net.forward_seq(*pin, state=st_b)["state"].detach()
                        assert st_b is not None
                        sts.append(st_b)
                    return sts[0] if len(sts) == 1 else cat_priv_states(sts)

                assert anchor_teacher is not None
                with torch.no_grad():
                    ast = _pref_st(anchor_teacher)
                    ma_l, sa_l = [], []
                    for b0 in range(0, B, mb):
                        b1 = min(B, b0 + mb)
                        st_m = select_priv_state(ast, torch.arange(b0, b1, device=dev)) if ast is not None else None
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                            ao = anchor_teacher.forward_seq(*(rollout[k][b0:b1].to(dev) for k in _T_KEYS), state=st_m)
                        ma_l.append(ao["mu_phys"].float().cpu()); sa_l.append(_phase2_std(ao["log_std_phys"], float(args.std_min), float(args.std_max)).cpu())
                    mu_anc, sig_anc = torch.cat(ma_l, dim=0), torch.cat(sa_l, dim=0)

                teacher.train()
                am_all, al_all = rollout["act_mask"], rollout["alive"]
                vs_denom = (al_all & am_all.any(dim=-1)).float().sum().clamp_min(1.0).to(dev)
                am_denom, al_denom = am_all.float().sum().clamp_min(1.0).to(dev), al_all.float().sum().clamp_min(1.0).to(dev)
                n_ep, ppo_a, vl_a, kl_a, gn_pi_a, gn_v_a = max(1, int(args.ppo_epochs)), 0.0, 0.0, 0.0, 0.0, 0.0
                v_pred_last: Optional[torch.Tensor] = None
                for ep_i in range(n_ep):
                    with torch.no_grad():
                        st_k0 = _pref_st(teacher)
                    opt_pi.zero_grad(set_to_none=True)
                    opt_v.zero_grad(set_to_none=True)
                    e_ppo, e_vl, e_kl = 0.0, 0.0, 0.0
                    vp_l = []
                    for b0 in range(0, B, mb):
                        b1, sl = min(B, b0 + mb), slice(b0, min(B, b0 + mb))
                        st_m = select_priv_state(st_k0, torch.arange(b0, b1, device=dev)) if st_k0 is not None else None
                        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                            out = teacher.forward_seq(*(rollout[k][sl].to(dev, non_blocking=True) for k in _T_KEYS), state=st_m, grad_ckpt=bool(args.grad_ckpt), detach_value=True)
                        mu, sig, vp = out["mu_phys"].float(), _phase2_std(out["log_std_phys"], float(args.std_min), float(args.std_max)), out["v_sym"].float()
                        if ep_i == n_ep - 1:
                            vp_l.append(vp.detach().cpu())
                        am, al = am_all[sl].to(dev), al_all[sl].to(dev)
                        am_f, vs_f, al_f = am.float(), (al & am.any(dim=-1)).float(), al.float()
                        lp_n = (_squashed_gaussian_log_prob(rollout["u_raw"][sl].to(dev), mu, sig) * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp_min(1.0)
                        ratio, adv, ce = torch.exp((lp_n - rollout["lp_old"][sl].to(dev)).clamp(-10.0, 10.0)), rollout["adv"][sl].to(dev), float(args.ppo_clip)
                        l_ppo = -(torch.minimum(ratio * adv, ratio.clamp(1.0 - ce, 1.0 + ce) * adv) * vs_f).sum() / vs_denom
                        l_val = (0.5 * (vp - rollout["ret_sym_target"][sl].to(dev).float()).square() * al_f).sum() / al_denom
                        l_kl = (_gaussian_kl(mu, sig, mu_anc[sl].to(dev), sig_anc[sl].to(dev)) * am_f).sum() / am_denom
                        l_ent = ((0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(sig.clamp_min(1e-6))) * am_f).sum() / am_denom
                        loss_mb = l_ppo + float(args.value_coef) * l_val + float(args.kl_coef) * l_kl - float(args.ent_coef) * l_ent
                        if loss_mb.requires_grad:
                            loss_mb.backward()
                        e_ppo += float(l_ppo.detach().item()); e_vl += float(l_val.detach().item()); e_kl += float(l_kl.detach().item())
                    if ep_i == n_ep - 1:
                        v_pred_last = torch.cat(vp_l, dim=0)
                    pi_g = [p for p in pi_params if p.grad is not None]
                    v_g = [p for p in v_params if p.grad is not None]
                    gn_pi = float(torch.nn.utils.clip_grad_norm_(pi_g, float(args.grad_clip)).item()) if pi_g else 0.0
                    gn_v = float(torch.nn.utils.clip_grad_norm_(v_g, float(args.grad_clip)).item()) if v_g else 0.0
                    if pi_g and math.isfinite(gn_pi) and gn_pi > 0.0:
                        opt_pi.step()
                    if v_g and math.isfinite(gn_v) and gn_v > 0.0:
                        opt_v.step()
                    ppo_a += e_ppo; vl_a += e_vl; kl_a += e_kl; gn_pi_a += gn_pi; gn_v_a += gn_v
                assert v_pred_last is not None
                al_b = al_all.bool()
                ev_b = _explained_var(v_pred_last[al_b].float(), rollout["ret_sym_target"][al_b].float())
                row = {"step": step, "stage": "stage_b", "domain": cs["domain"], "family": cs["family"], "op_cost": cs["op_cost"], "trip_rate": cs["trip_rate"], "loss_ppo": ppo_a / n_ep, "value_loss": vl_a / n_ep, "ev": ev_b, "kl_anchor": kl_a / n_ep, "grad_norm": gn_pi_a / n_ep, "grad_norm_v": gn_v_a / n_ep, "lr": lr, "dt_s": round(time.perf_counter() - ts0, 2)}
                print(f"[priv_teacher:B step={step}/{tot_steps}] {cs['domain']}({cs['family']}) op={cs['op_cost']:.2f} ppo={row['loss_ppo']:.4f} vl={row['value_loss']:.4f} ev={row['ev']:.3f} kl={row['kl_anchor']:.4f} gn={row['grad_norm']:.2f} gnv={row['grad_norm_v']:.2f} t={row['dt_s']:.1f}s", flush=True)

            completed_step = step
            with metrics_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_clean_metric_json(row), allow_nan=False) + "\n")
            if (int(args.save_every) > 0 and step % int(args.save_every) == 0) or step in (bc_iters, target_end):
                _save(step)
            if (int(args.full_eval_every) > 0 and step % int(args.full_eval_every) == 0) or (int(args.eval_every) > 0 and step % int(args.eval_every) == 0):
                do_full = int(args.full_eval_every) > 0 and (step % int(args.full_eval_every) == 0)
                ev = eval_priv_teacher_dev(teacher, steps=(720 if do_full else int(args.eval_steps)), n_scale=(1.0 if do_full else float(args.eval_n_scale)), device=dev, use_bf16=use_bf16)
                ev["step"], bs = int(step), ev.get("bench_score")
                if bs is not None and math.isfinite(float(bs)) and float(bs) > best_score:
                    best_score, best_step = float(bs), int(step)
                    save_priv_teacher_checkpoint(teacher, best_teacher_p, step=step, meta={"stage": stage, "privileged_dev_score": best_score})
                with eval_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_clean_metric_json(ev), allow_nan=False) + "\n")
                print(f"[priv_teacher dev-diag @ step {step}] score={bs}/100 safe={ev.get('safe_pct')}% (PRIVILEGED DIAG ONLY)", flush=True)
        if completed_step > 0:
            _save(completed_step)
    finally:
        if prefetcher is not None:
            prefetcher.close()
    return {"completed_step": completed_step, "stage": stage, "params": n_params, "best_score": (best_score if best_step > 0 else None), "best_step": best_step, "last_ckpt": str(last_teacher_p), "best_ckpt": str(best_teacher_p)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    summary = train_priv_teacher(build_arg_parser().parse_args(argv))
    print(f"[priv_teacher] done: step={summary['completed_step']} params={summary['params']:,} best={summary['best_score']}@{summary['best_step']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
