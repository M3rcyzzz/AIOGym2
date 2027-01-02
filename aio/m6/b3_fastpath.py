"""Best-of-3 CRN Roof-Line Fast-Path for AIO M.6 Phase 1 (100% training-side, zero math change).

Eliminates 3 major sources of wasted compute inside Best-of-3 CRN rollouts (`_phase1_collect_best_of_3`)
while preserving exact `0.000e+00` (or `< 1e-6` FP32 GEMM rounding) mathematical equivalence on every unit,
every winner selection, every BC weight, and every supervised trajectory tensor:

  1. **Shared `1x` Prehistory Replay (`replay_shared_prehistory_then_expand`)**:
     Simulates causal prehistory (`k = 0..pre-1`, up to 96 ticks = 1/3 of an episode) ONCE at `1x`
     batch size `B` (never `3*B`), shares a single `encode_public_obs_m2_dual` pass between
     `AIOM2Controller` and the Student DAgger sequence buffer (eliminating 2x redundant encoding),
     and expands state (`ProcessBatch`, `SimState`, `M6ObsTracker`, `M6State`, `AIOM2Controller`,
     `PriorDisclosureMask`, `GaugeAugBatch`) cleanly into either an arbitrary `K`-branch fork or the
     compacted `2*B + K` Best-of-3 rollout layout.

  2. **Sparse-Branch Oracle Compaction (`SparseB3BranchCompactor`, `compact_b3_branches_for_rollout`,
     `scatter_b3_outcomes`, `pack_compacted_b3_trajectory`)**:
     - Pure-quiet / pure-blind batches (`K = 0`): drops the 3rd Oracle CRN branch completely
       (`3*B -> 2*B`, instant `-33.3%` rollout sim/obs/feature/aux compute & VRAM, `0` Oracle calls).
     - Partial-eligible batches (`0 < K < B`): compacts the rollout into a contiguous block layout
       `[0:B] = Student`, `[B:2*B] = OmniPlan/EMA`, `[2*B:2*B+K] = Damped-WCL-Oracle` (`2*B + K`
       rows instead of `3*B`), enabling zero-copy contiguous branch slicing (`v[:B]`, `v[B:2*B]`,
       `v[2*B:]`), single-pass `2*B` OmniPlan+DAgger encoding, `K`-unit Oracle ownership (`B/K x`
       fewer Oracle linearizations, free responses, and QP solves), and exact scatter back into the
       unmodified `compute_best_of_3_outcomes_and_weights` & `pack_tri_trajectory` contract.

  3. **Batched/Cached `WCL-Oracle` Fast-Path (`CachedAdaptiveCausalOracleM2`, `FastWCLOracleRunner`,
     `solve_dmc_cached`)**:
     - Compacted `K`-unit `AdaptiveCausalOracleM2` (never instantiated/reset when `K == 0`).
     - Alive-only gating (`~alive_ora` units skip QP replans completely; once all `K` units trip,
       skips `query()` completely — 0 wasted QP solves on tripped units, 0 math change because
       tripped Oracle branches never execute non-zero actions and can never win Best-of-3).
     - Per-row cached static steady-state factorizations (`LU` / `Cholesky`), static zone Gram
       (`Az`, `Az^T @ Az`), and static dynamic-QP Hessian + factorization (`H_track_0`, `H_0`,
       `LU_0` / `L_0`) reused across ticks whenever `(trk, zon, cv_priority, mv_mask)` are static
       and `|err_free| <= huber_delta`, with memory-light RHS assembly `A_X^T @ (wt^2 * err_free)`
       avoiding `O(B * P * C * n_var)` temporary allocation and `A_w^T @ A_w` / `cholesky_ex`!
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields as dc_fields
import math
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

from aio.dense_apc import extract_privileged_snapshot
from aio.m2_env import (
    AdaptiveCausalOracleM2,
    _BlockDiagonalDMCSolver,
    _fast_dmc_solve,
    _pdas_box_huber_solve,
    _spd_batch_fast,
    _update_dmc_solver_rows,
    extract_fault_targets_m2,
)
from aio.m2_net import (
    AIOM2Controller,
    clone_expand_policy_state_m2,
    encode_public_obs_m2_dual,
    resolve_mv_unit_slew,
)
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m4.m5_trainer import _incumbent_prehistory_action
from aio.m6.curriculum_defs import (
    compute_art3_identifiable_mask,
    compute_obs_clean_mask,
    compute_outer_pi_sp_mask,
)
from aio.m6.dual_rollout import (
    BestOf3RolloutSelection,
    _SEQ_KEYS,
    compute_best_of_3_outcomes_and_weights,
    mask_survival_crash_tail,
)
from aio.m6.edge_pipe_v2 import BiCausalEdgePipeState
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    scale_sr_targets_for_gauge,
    sim_action_to_gauge,
)
from aio.m6.handover_curriculum import PriorDisclosureMask, apply_generalized_prior_mask
from aio.m6.model import (
    BOX_V2_CUBIC,
    BOX_V2_LINEAR,
    BOX_V2_MAX_DELTA,
    CLEAN_OBS_VERSIONS,
    M6Config,
    M6ObsTracker,
    M6Policy,
    M6State,
    _align_mv_leading,
    _cat_m6_states,
    _obs_for_mv_slew,
    box_v2_to_slew_action,
    box_v2_to_y,
    extract_m6_step_features,
    resolve_mv_box_span,
    slew_action_to_box_v2,
)
from aio.m7.deep_policy import M7DeepState
from hflash.control.dmc import DMCSolver, StepResponseModel
from hflash.core.step import observe as hflash_observe, step as hflash_step
from hflash.core.types import L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import permute_action
from hflash.warm_history import WarmHistoryGenerator

BLIND_START: int = 40
_CLIP_OBS_KEYS: tuple[str, ...] = (
    "mv_write_point_pos", "mv_write_point_lo", "mv_write_point_hi", "mv_write_point_slew_nom", "mv_write_point_slew",
    "mv_pos", "mv_lo", "mv_hi", "mv_slew", "mv_slew_nom", "mv_mask",
    "mv_lim_conflict", "mv_write_auth", "mv_issue_eligible", "mv_write_window_open",
)
_AUX_BUF_KEYS: tuple[str, ...] = (
    "keff", "dead_norm", "sprof", "is_rhp", "is_frozen", "err_true", "in_flight_eff", "dist_eff", "is_stuck",
)

TickBoxGeom = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]


def resolve_relabel_micro_batch(
    n_cv: int,
    n_mv: int,
    seq_len: Optional[int] = None,
    *,
    is_public_ref: bool = False,
) -> int:
    """Lossless `no_grad` teacher/public-ref DAgger relabeling micro-batch cap.

    Bounds peak relabeling VRAM by accounting for total dual-slot graph tokens `n_tot = C + 2 * M`
    and sequence length `T` (e.g., `29x23 T=256 -> n_tot=75 -> mb_t=1`, `48x20 T=256 -> mb_t=1`,
    `12x5 T=256 -> mb_t=8`), preventing multi-unit OOM spikes on 16 GB GPUs while preserving 100%
    bit-exact `no_grad` relabeling outputs and full throughput on small/medium shapes.
    """
    n_tot = max(1, int(n_cv)) + 2 * max(1, int(n_mv))
    tok_load = n_tot * max(1, int(seq_len)) if seq_len is not None else 0
    if n_tot >= 64 or tok_load >= 14000:
        mb = 1
    elif n_tot >= 36 or tok_load >= 9000:
        mb = 2
    elif n_tot >= 24 or tok_load >= 6500:
        mb = 4
    elif n_tot >= 16 or tok_load >= 4000:
        mb = 8
    else:
        mb = 16
    if is_public_ref:
        mb = max(1, mb // 2)
    return mb


# ==============================================================================
# 0. Self-Contained Pure Helpers (Zero Circular Dependency on `aio.m6.trainer`)
# ==============================================================================
def _mask_obs_by_prior_local(obs: Mapping[str, Any], prior_b: torch.Tensor, prior_mode: str) -> Mapping[str, Any]:
    """Enforce `prior_mode` (`full|primary_only|mixed|none`) strictly on public `obs`."""
    if prior_mode == "full":
        return obs
    out = dict(obs)
    ref = obs["pairing"]
    dev = ref.device if isinstance(ref, torch.Tensor) else torch.device("cpu")
    dt = ref.dtype if isinstance(ref, torch.Tensor) else torch.float32
    if prior_mode == "none":
        out["pairing"] = torch.zeros_like(ref) if isinstance(ref, torch.Tensor) else torch.zeros_like(torch.as_tensor(ref, dtype=dt))
        gs = obs["gain_sign"]
        out["gain_sign"] = torch.zeros_like(gs) if isinstance(gs, torch.Tensor) else torch.zeros_like(torch.as_tensor(gs, dtype=dt))
        out.pop("pair_sign", None)
        return out
    if prior_mode == "primary_only":
        out.pop("pair_sign", None)
        return out
    pr = prior_b.detach().to(device=dev, dtype=torch.float32)
    ke = (pr[..., 0] > 0.5) & (pr[..., 2] > 0.5) & (pr[..., 1].abs() > 0.5)
    mv_kn = ke.any(dim=-2)
    p_t = ref if isinstance(ref, torch.Tensor) else torch.as_tensor(ref, device=dev, dtype=dt)
    gs_t = obs["gain_sign"] if isinstance(obs["gain_sign"], torch.Tensor) else torch.as_tensor(obs["gain_sign"], device=dev, dtype=dt)
    out["pairing"] = p_t * ke.to(dtype=p_t.dtype)
    out["gain_sign"] = gs_t * mv_kn.to(device=gs_t.device, dtype=gs_t.dtype)
    if out.get("pair_sign") is not None:
        ps_t = out["pair_sign"] if isinstance(out["pair_sign"], torch.Tensor) else torch.as_tensor(out["pair_sign"], device=dev, dtype=dt)
        out["pair_sign"] = ps_t * ke.to(device=ps_t.device, dtype=ps_t.dtype)
    return out


def _apply_prior_mask(
    obs: Mapping[str, Any],
    prior_b: torch.Tensor,
    prior_mode: str,
    gen_prior_mask: Optional[PriorDisclosureMask],
) -> Mapping[str, Any]:
    if gen_prior_mask is not None:
        return apply_generalized_prior_mask(obs, prior_mode, mask=gen_prior_mask)
    return _mask_obs_by_prior_local(obs, prior_b, prior_mode)


def _resolve_tick_box_geom_local(
    obs: Mapping[str, Any], *, use_nominal_slew: bool, device: torch.device
) -> TickBoxGeom:
    use_f64 = (
        device.type == "cpu"
        or any(
            isinstance(obs.get(k), torch.Tensor) and obs[k].dtype == torch.float64
            for k in ("mv_lo", "mv_hi", "mv_write_point_lo", "mv_write_point_hi", "mv_slew_nom", "mv_write_point_slew_nom")
        )
    )
    work_dt = torch.float64 if use_f64 else torch.float32
    u, u_lo, u_hi, w_mv, open_box, _ = resolve_mv_box_span(obs, device=device, dtype=work_dt)
    slew_unit, ok = resolve_mv_unit_slew(_obs_for_mv_slew(obs), use_nominal_slew=use_nominal_slew, device=device, dtype=work_dt)
    if slew_unit.ndim == 1 and w_mv.ndim == 2:
        slew_unit, ok = slew_unit.unsqueeze(0), ok.unsqueeze(0)
    return u, u_lo, u_hi, w_mv, open_box, slew_unit, ok


def _slew_to_box_with_geom_local(a_slew: torch.Tensor, geom: TickBoxGeom) -> torch.Tensor:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    a_w = a_slew.to(device=w_mv.device, dtype=w_mv.dtype)
    w_a = _align_mv_leading(w_mv, a_w)
    ob_a = _align_mv_leading(open_box, a_w)
    su_a = _align_mv_leading(slew_unit, a_w)
    ok_a = _align_mv_leading(ok, a_w)
    return torch.where(ok_a & ob_a, (a_w * su_a) / w_a, torch.zeros_like(a_w)).to(dtype=torch.float32)


def _box_to_slew_with_geom_local(delta_box_pub: torch.Tensor, geom: TickBoxGeom) -> torch.Tensor:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    d_w = delta_box_pub.to(device=w_mv.device, dtype=w_mv.dtype)
    w_a = _align_mv_leading(w_mv, d_w)
    ob_a = _align_mv_leading(open_box, d_w)
    su_a = _align_mv_leading(slew_unit, d_w)
    ok_a = _align_mv_leading(ok, d_w)
    return torch.where(ok_a & ob_a, ((d_w * w_a) / su_a).clamp(-1.0, 1.0), torch.zeros_like(d_w)).to(dtype=torch.float32)


def _clip_delta_box_with_geom_local(
    delta_box_pub: torch.Tensor, write_auth_mask: torch.Tensor, geom: TickBoxGeom
) -> torch.Tensor:
    u, u_lo, u_hi, w_mv, open_box, _, _ = geom
    u_f, lo_f, hi_f, w_f = u.float(), u_lo.float(), u_hi.float(), w_mv.float()
    d_w = delta_box_pub.to(device=u_f.device, dtype=torch.float32)
    if d_w.ndim == 1 and u_f.ndim == 2:
        d_w = d_w.unsqueeze(0)
    auth = write_auth_mask.to(device=u_f.device, dtype=torch.bool)
    if auth.ndim == 1 and u_f.ndim == 2:
        auth = auth.unsqueeze(0)
    clipped = torch.minimum(torch.maximum(d_w, (lo_f - u_f) / w_f), (hi_f - u_f) / w_f)
    return torch.where(open_box & auth, clipped, torch.zeros_like(clipped))


def _scale_sr_targets_with_geom_local(
    keff: torch.Tensor, sprof: torch.Tensor, geom: TickBoxGeom
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, _, w_mv, open_box, slew_unit, ok = geom
    w_f, su_f = w_mv.float(), slew_unit.float()
    ratio = torch.where(open_box & ok, w_f / su_f.clamp_min(1e-9), torch.zeros_like(w_f))
    r_k = ratio.to(device=keff.device, dtype=keff.dtype)[:, None, :]
    r_s = ratio.to(device=sprof.device, dtype=sprof.dtype)[:, None, :, None]
    return (keff * r_k).clamp(-150.0, 150.0), (sprof * r_s).clamp(-150.0, 150.0)


@torch.no_grad()
def _teacher_act_from_encoded_local(
    ctl: AIOM2Controller,
    enc: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool],
) -> torch.Tensor:
    """Step `AIOM2Controller` from pre-encoded public features (exact parity with `AIOM2Controller.act`)."""
    cv_f, mv_f, pair, cm, mm, s_sign, dual_mv, pair_is_signed = enc
    B, ncv = int(cv_f.shape[0]), int(cv_f.shape[1])
    if ctl.max_batch is not None:
        eff_max_b = max(1, int(ctl.max_batch))
    elif ctl.device.type == "cuda":
        eff_max_b = 16 if ncv >= 40 else (32 if ncv >= 20 else 64)
    else:
        eff_max_b = B
    with torch.amp.autocast(device_type=ctl.device.type, dtype=torch.bfloat16, enabled=ctl.amp):
        if B <= eff_max_b:
            mu, _, _, _, _, next_state = ctl.net.forward_step(
                cv_f, mv_f, pair, cm, mm, ctl._state,
                dual_mv=dual_mv, pair_is_signed=pair_is_signed,
                canonical_sign=s_sign, force_dual=ctl.physical_slots,
            )
            ctl._state = next_state
        else:
            n_chunks = (B + eff_max_b - 1) // eff_max_b
            cur_states = ctl._states if len(ctl._states) == n_chunks else [None] * n_chunks
            next_states: list[Any] = [None] * n_chunks
            mus = []
            for ci in range(n_chunks):
                b0 = ci * eff_max_b
                b1 = min(b0 + eff_max_b, B)
                mu_c, _, _, _, _, st_c = ctl.net.forward_step(
                    cv_f[b0:b1], mv_f[b0:b1], pair[b0:b1], cm[b0:b1], mm[b0:b1], cur_states[ci],
                    dual_mv=dual_mv[b0:b1], pair_is_signed=pair_is_signed,
                    canonical_sign=s_sign[b0:b1], force_dual=ctl.physical_slots,
                )
                next_states[ci] = st_c
                mus.append(mu_c)
            ctl._states = next_states
            mu = torch.cat(mus, dim=0)
    a_pub = (torch.tanh(mu.float()) * mm) * s_sign
    ctl._step_cnt += 1
    return a_pub


def _step_cost_local(
    out_step: Any, dev: torch.device, extra_dead: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    rl = out_step.loss.to(device=dev, dtype=torch.float32)
    ev = (out_step.fail | out_step.trip | (~torch.isfinite(out_step.loss))).to(device=dev, dtype=torch.bool)
    bad = ev if extra_dead is None else (ev | extra_dead)
    return (
        torch.where(bad, torch.full_like(rl, float(L_FAIL)), rl.nan_to_num(float(L_FAIL), float(L_FAIL), 0.0).clamp(0.0, float(L_FAIL))),
        ev,
    )


def _to_cpu_pinned(t: torch.Tensor, pin: bool) -> torch.Tensor:
    c = t.detach().cpu()
    return c.pin_memory() if pin else c


# ==============================================================================
# 1. Zero-Copy Contiguous Slicing & Arbitrary-Index State Expansion Primitives
# ==============================================================================
def slice_obs_contiguous(
    obs: Mapping[str, Any],
    start: int,
    end: int,
    batch_size: int,
) -> dict[str, Any]:
    """Zero-copy contiguous dim-0 view of batched tensors in a public `Obs` dict."""
    s, e, b = int(start), int(end), int(batch_size)
    return {
        k: (v[s:e] if (isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == b) else v)
        for k, v in obs.items()
    }


def slice_box_geom_contiguous(geom: Optional[TickBoxGeom], start: int, end: int) -> Optional[TickBoxGeom]:
    """Zero-copy contiguous dim-0 view of a cached per-tick `box_v2` geometry tuple."""
    if geom is None:
        return None
    s, e = int(start), int(end)
    return tuple(t[s:e] for t in geom)  # type: ignore[return-value]


def slice_sim_state_contiguous(state: SimState, start: int, end: int) -> SimState:
    """Slice `SimState` over a contiguous dim-0 range `[start:end)` (preserving `wiring_state`)."""
    s, e = int(start), int(end)
    idx = torch.arange(s, e, device=state.u.device, dtype=torch.long)
    return state.select_units(idx)


def expand_obs_tracker_by_index(tr: Optional[M6ObsTracker], idx: torch.Tensor) -> Optional[M6ObsTracker]:
    """Expand/gather every field of `M6ObsTracker` along dim 0 by arbitrary `idx` (zero aliasing)."""
    if tr is None:
        return None
    ix = idx.to(device=tr.prev_y.device, dtype=torch.long)
    sel = lambda t: (t.index_select(0, ix).detach().clone() if t is not None else None)  # noqa: E731
    return M6ObsTracker(
        prev_y=tr.prev_y.index_select(0, ix).detach().clone(),
        prev_tgt=tr.prev_tgt.index_select(0, ix).detach().clone(),
        prev_u=tr.prev_u.index_select(0, ix).detach().clone(),
        prev_act=tr.prev_act.index_select(0, ix).detach().clone(),
        has_prev=tr.has_prev.index_select(0, ix).detach().clone(),
        prev_du_req_box=sel(tr.prev_du_req_box),
        prev_ach=sel(tr.prev_ach),
        has_prev_ach=sel(tr.has_prev_ach),
        readback_stale_steps=sel(tr.readback_stale_steps),
    )


def expand_prior_disclosure_mask_by_index(
    mask: Optional[PriorDisclosureMask], idx: torch.Tensor
) -> Optional[PriorDisclosureMask]:
    """Expand/gather `PriorDisclosureMask` along dim 0 by arbitrary `idx` (zero aliasing)."""
    if mask is None:
        return None
    ix_s = idx.to(device=mask.sign_mask.device, dtype=torch.long)
    ix_p = idx.to(device=mask.pair_mask.device, dtype=torch.long)
    return PriorDisclosureMask(
        mode=mask.mode,
        sign_mask=mask.sign_mask.index_select(0, ix_s).detach().clone(),
        pair_mask=mask.pair_mask.index_select(0, ix_p).detach().clone(),
        sign_prob=mask.sign_prob,
        pair_prob=mask.pair_prob,
    )


def expand_aiom2_controller_state(
    ctl: AIOM2Controller,
    idx: torch.Tensor,
    *,
    b_orig: int,
    n_nodes: int,
) -> AIOM2Controller:
    """Clone-expand an `AIOM2Controller`'s recurrent `PolicyStateM2` + `_prev_act` along arbitrary `idx`.

    Returns a fresh independent `AIOM2Controller` sharing `ctl.net` with zero state aliasing.
    """
    out = AIOM2Controller(
        ctl.net,
        device=ctl.device,
        amp=ctl.amp,
        max_batch=ctl.max_batch,
        sync_every=ctl.sync_every,
        physical_slots=ctl.physical_slots,
        strict_finite=ctl.strict_finite,
        strict_output_finite=ctl.strict_output_finite,
    )
    out._units = ctl._units
    out._step_cnt = int(ctl._step_cnt)
    idx_dev = idx.to(device=ctl.device, dtype=torch.long)
    if ctl._prev_act is not None:
        out._prev_act = ctl._prev_act.index_select(0, idx_dev.to(ctl._prev_act.device)).detach().clone()
    if ctl._state is not None:
        out._state = clone_expand_policy_state_m2(
            ctl._state, idx_dev, 1, B_orig=int(b_orig), N=int(n_nodes), dst_device=ctl.device
        )
    elif ctl._states:
        # Handle chunked controller states by re-indexing each source chunk cleanly
        chunk_sz = max(1, (int(b_orig) + len(ctl._states) - 1) // len(ctl._states))
        # Ensure single-state layout if expanded batch fits `max_batch` or CPU
        b_new = int(idx_dev.numel())
        eff_max_b = max(1, int(ctl.max_batch)) if ctl.max_batch is not None else b_new
        if b_new > eff_max_b:
            out.max_batch = b_new
        # Rebuild per-unit slices from source chunks and stack into unified PolicyStateM2 via clone_expand
        unit_states: list[Any] = []
        idx_cpu = idx_dev.detach().cpu().tolist()
        for u in idx_cpu:
            ci = u // chunk_sz
            loc = u - ci * chunk_sz
            st_c = ctl._states[ci]
            if st_c is None:
                raise RuntimeError("Cannot expand uninitialized chunked AIOM2Controller state")
            b_c = int(st_c.ms_ema.e1.shape[0])
            unit_states.append(
                clone_expand_policy_state_m2(
                    st_c, torch.tensor([loc], device=ctl.device, dtype=torch.long), 1,
                    B_orig=b_c, N=int(n_nodes), dst_device=ctl.device,
                )
            )
        from aio.m2_net import (
            CascadedEMACache,
            GaplessPairCache,
            LayerCacheV3,
            PipeRingCache,
            PolicyStateM2,
            _expand_policy_state_m2_to_dual,
        )

        # If chunked states mix compact (C+M) and dual (C+2*M) layouts (e.g. wired unknown-sign unit in one chunk),
        # promote compact chunks cleanly to dual layout before concatenating!
        n_vals = [int(s.ms_ema.e1.shape[1]) for s in unit_states]
        n_min, n_max = min(n_vals), max(n_vals)
        if n_max != n_min:
            nmv_d = n_max - n_min
            ncv_d = n_min - nmv_d
            gru_mod = getattr(ctl.net, "gru", None)
            unit_states = [
                (_expand_policy_state_m2_to_dual(s, 1, ncv_d, nmv_d, gru=gru_mod) if int(s.ms_ema.e1.shape[1]) == n_min else s)
                for s in unit_states
            ]

        s0 = unit_states[0]
        n_st = int(s0.ms_ema.e1.shape[1])
        nl, _, d = s0.gru_h.shape

        def _cat_gp(attr: str) -> Optional[GaplessPairCache]:
            g0 = getattr(s0, attr)
            if g0 is None:
                return None
            return GaplessPairCache(
                ema=torch.cat([getattr(s, attr).ema for s in unit_states], dim=0),
                km_ring=torch.cat([getattr(s, attr).km_ring for s in unit_states], dim=0),
                prev_cv=torch.cat([getattr(s, attr).prev_cv for s in unit_states], dim=0),
                prev_mv=torch.cat([getattr(s, attr).prev_mv for s in unit_states], dim=0),
                ptr=g0.ptr,
                filled=g0.filled,
            )

        layers_cat: list[LayerCacheV3] = []
        for li in range(len(s0.layers)):
            l0 = s0.layers[li]
            _, H, W, dh = l0.k_ring.shape
            layers_cat.append(
                LayerCacheV3(
                    k_ring=torch.cat([s.layers[li].k_ring.reshape(1, n_st, H, W, dh) for s in unit_states], dim=0).reshape(b_new * n_st, H, W, dh).contiguous(),
                    v_ring=torch.cat([s.layers[li].v_ring.reshape(1, n_st, H, W, dh) for s in unit_states], dim=0).reshape(b_new * n_st, H, W, dh).contiguous(),
                    k_lag_ring=torch.cat([s.layers[li].k_lag_ring for s in unit_states], dim=0),
                    v_lag_ring=torch.cat([s.layers[li].v_lag_ring for s in unit_states], dim=0),
                    ptr=l0.ptr,
                    filled=l0.filled,
                    lag_ptr=l0.lag_ptr,
                    w_lag_ring=(
                        torch.cat([s.layers[li].w_lag_ring for s in unit_states], dim=0)
                        if l0.w_lag_ring is not None else None
                    ),
                )
            )
        out._state = PolicyStateM2(
            gru_h=torch.cat([s.gru_h.reshape(nl, 1, n_st, d) for s in unit_states], dim=1).reshape(nl, b_new * n_st, d).contiguous(),
            ms_ema=CascadedEMACache(
                e1=torch.cat([s.ms_ema.e1 for s in unit_states], dim=0),
                e2=torch.cat([s.ms_ema.e2 for s in unit_states], dim=0),
            ),
            pair0=_cat_gp("pair0"),
            pair_mid=_cat_gp("pair_mid"),
            pipe=(
                PipeRingCache(
                    mv_ring=torch.cat([s.pipe.mv_ring for s in unit_states], dim=0),
                    ptr=s0.pipe.ptr,
                    filled=s0.pipe.filled,
                )
                if s0.pipe is not None else None
            ),
            gram_ema=torch.cat([s.gram_ema for s in unit_states], dim=0) if s0.gram_ema is not None else None,
            layers=layers_cat,
            step=s0.step,
            slot_sign=torch.cat([s.slot_sign for s in unit_states], dim=0) if s0.slot_sign is not None else None,
            last_on=torch.cat([s.last_on for s in unit_states], dim=0) if s0.last_on is not None else None,
        )
    return out


def _canonicalize_ring_dim2(
    ring: torch.Tensor,
    ptr: int,
    filled: int,
    max_lag: int,
) -> torch.Tensor:
    """Re-pack circular ring `(B, K, max_lag + 1, D)` chronologically into `[:max_lag]` matching `forward_seq`."""
    w_p = max_lag + 1
    if max_lag <= 0 or int(ring.shape[2]) != w_p:
        return ring
    dev = ring.device
    lags = torch.arange(max_lag, 0, -1, device=dev, dtype=torch.long)
    slots = (int(ptr) - lags) % w_p
    valid = (lags <= int(filled)).to(dtype=ring.dtype)
    pref = ring.index_select(2, slots) * valid.view(1, 1, max_lag, *([1] * (ring.ndim - 3)))
    out = torch.zeros_like(ring)
    out[:, :, :max_lag] = pref
    return out


def _canonicalize_bicausal_state(es: BiCausalEdgePipeState) -> BiCausalEdgePipeState:
    w_fwd = int(es.k_mv_ring.shape[2])
    max_lag = max(0, w_fwd - 1)
    if max_lag > 0 and int(es.ptr) != max_lag:
        k_mv_r = _canonicalize_ring_dim2(es.k_mv_ring, es.ptr, es.filled, max_lag)
        p_r = _canonicalize_ring_dim2(es.pipe_ring, es.ptr, es.filled, max_lag)
        e_r = _canonicalize_ring_dim2(es.exc_ring, es.ptr, es.filled, max_lag)
        ptr_n = max_lag
        fill_n = min(int(es.filled), max_lag)
    else:
        k_mv_r, p_r, e_r, ptr_n, fill_n = es.k_mv_ring, es.pipe_ring, es.exc_ring, int(es.ptr), int(es.filled)

    w_rev = int(es.k_cv_ring.shape[2])
    max_rev_lag = max(0, w_rev - 1)
    if max_rev_lag > 0 and int(es.rev_ptr) != max_rev_lag:
        k_cv_r = _canonicalize_ring_dim2(es.k_cv_ring, es.rev_ptr, es.rev_filled, max_rev_lag)
        rptr_n = max_rev_lag
        rfill_n = min(int(es.rev_filled), max_rev_lag)
    else:
        k_cv_r, rptr_n, rfill_n = es.k_cv_ring, int(es.rev_ptr), int(es.rev_filled)

    return BiCausalEdgePipeState(
        fwd_num_f=es.fwd_num_f, fwd_sq_f=es.fwd_sq_f, fwd_sk_f=es.fwd_sk_f, fwd_w_f=es.fwd_w_f,
        fwd_num_s=es.fwd_num_s, fwd_sq_s=es.fwd_sq_s, fwd_sk_s=es.fwd_sk_s, fwd_w_s=es.fwd_w_s,
        rev_num_f=es.rev_num_f, rev_sq_f=es.rev_sq_f, rev_sk_f=es.rev_sk_f, rev_w_f=es.rev_w_f,
        rev_num_s=es.rev_num_s, rev_sq_s=es.rev_sq_s, rev_sk_s=es.rev_sk_s, rev_w_s=es.rev_w_s,
        k_mv_ring=k_mv_r, pipe_ring=p_r, exc_ring=e_r, k_cv_ring=k_cv_r,
        ptr=ptr_n, filled=fill_n, rev_ptr=rptr_n, rev_filled=rfill_n,
    )


def _canonicalize_kv_ring(
    t_k_ring: Optional[torch.Tensor],
    t_v_ring: Optional[torch.Tensor],
    t_ptr: int,
    step_count: int,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    if t_k_ring is None or t_v_ring is None:
        return t_k_ring, t_v_ring, int(t_ptr)
    W = int(t_k_ring.shape[4])
    if W <= 0:
        return t_k_ring, t_v_ring, int(t_ptr)
    L_used = min(W, max(0, int(step_count)))
    t_ptr_canon = L_used % W
    if int(t_ptr) == t_ptr_canon:
        return t_k_ring, t_v_ring, t_ptr_canon
    dev = t_k_ring.device
    if L_used >= W:
        slots = (int(t_ptr) + torch.arange(W, device=dev, dtype=torch.long)) % W
        tk_n = t_k_ring.transpose(0, 1).index_select(4, slots).contiguous().transpose(0, 1)
        tv_n = t_v_ring.transpose(0, 1).index_select(4, slots).contiguous().transpose(0, 1)
        return tk_n, tv_n, 0
    if L_used <= 0:
        return (
            torch.zeros_like(t_k_ring.transpose(0, 1)).transpose(0, 1),
            torch.zeros_like(t_v_ring.transpose(0, 1)).transpose(0, 1),
            0,
        )
    slots = (int(t_ptr) - torch.arange(L_used, 0, -1, device=dev, dtype=torch.long)) % W
    tk_lm = torch.zeros_like(t_k_ring.transpose(0, 1))
    tv_lm = torch.zeros_like(t_v_ring.transpose(0, 1))
    tk_lm[:, :, :, :, :L_used] = t_k_ring.transpose(0, 1).index_select(4, slots)
    tv_lm[:, :, :, :, :L_used] = t_v_ring.transpose(0, 1).index_select(4, slots)
    return tk_lm.contiguous().transpose(0, 1), tv_lm.contiguous().transpose(0, 1), t_ptr_canon


def canonicalize_policy_state_rings(
    state: Union[M6State, M7DeepState],
) -> Union[M6State, M7DeepState]:
    """Align `step()` and `forward_seq()` ring buffers to identical chronological layout & pointers."""
    tk_n, tv_n, t_ptr_n = _canonicalize_kv_ring(state.t_k_ring, state.t_v_ring, state.t_ptr, state.step_count)
    if isinstance(state, M7DeepState):
        return M7DeepState(
            gru_h=state.gru_h,
            prev_h=state.prev_h,
            ms_state=state.ms_state,
            edge_state=_canonicalize_bicausal_state(state.edge_state),
            has_prev=state.has_prev,
            step_count=state.step_count,
            t_k_ring=tk_n,
            t_v_ring=tv_n,
            t_filled=state.t_filled,
            t_ptr=t_ptr_n,
            t_all_full=state.t_all_full,
            t_min_filled=state.t_min_filled,
            t_max_filled=state.t_max_filled,
        )
    w_p = int(state.k_ring.shape[2])
    max_lag = max(0, w_p - 1)
    if max_lag > 0 and int(state.ptr) != max_lag:
        k_r = _canonicalize_ring_dim2(state.k_ring, state.ptr, state.filled, max_lag)
        p_r = _canonicalize_ring_dim2(state.pipe_ring, state.ptr, state.filled, max_lag)
        ptr_n = max_lag
        fill_n = min(int(state.filled), max_lag)
    else:
        k_r, p_r, ptr_n, fill_n = state.k_ring, state.pipe_ring, int(state.ptr), int(state.filled)
    bc_n = _canonicalize_bicausal_state(state.bicausal_state) if state.bicausal_state is not None else None
    return M6State(
        gru_h=state.gru_h,
        prev_h=state.prev_h,
        edge_ema=state.edge_ema,
        k_ring=k_r,
        pipe_ring=p_r,
        has_prev=state.has_prev,
        ptr=ptr_n,
        filled=fill_n,
        step_count=state.step_count,
        t_k_ring=tk_n,
        t_v_ring=tv_n,
        t_filled=state.t_filled,
        t_ptr=t_ptr_n,
        t_all_full=state.t_all_full,
        t_min_filled=state.t_min_filled,
        ms_cv_state=state.ms_cv_state,
        ms_mv_state=state.ms_mv_state,
        bicausal_state=bc_n,
    )


def clone_policy_state_to_device(
    state: Union[M6State, M7DeepState],
    device: Union[str, torch.device],
    *,
    pin_memory: bool = False,
    non_blocking: bool = False,
) -> Union[M6State, M7DeepState]:
    """Detach and move `M6State`/`M7DeepState` to `device`, ALWAYS cloning so buffers never alias."""
    tgt = torch.device(device)
    do_pin = bool(pin_memory) and tgt.type == "cpu"

    def _mv(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device=tgt, non_blocking=non_blocking)
        if out.data_ptr() == t.data_ptr():
            out = out.clone()
        else:
            out = out.contiguous()
        return out.pin_memory() if do_pin else out

    def _mv_kv(t: torch.Tensor) -> torch.Tensor:
        lm = t.transpose(0, 1).detach().to(device=tgt, non_blocking=non_blocking)
        if lm.data_ptr() == t.data_ptr():
            lm = lm.clone()
        lm = lm.contiguous()
        if do_pin:
            lm = lm.pin_memory()
        return lm.transpose(0, 1)

    return state._map(_mv, kv_fn=_mv_kv)


def slice_policy_state(
    state: Union[M6State, M7DeepState],
    sl: slice,
) -> Union[M6State, M7DeepState]:
    """Slice `M6State`/`M7DeepState` along batch dim 0 for micro-batched Truncated-BPTT."""
    B = int(state.gru_h.shape[0])
    start, stop, step = sl.indices(B)
    idx = torch.arange(start, stop, step, device=state.gru_h.device, dtype=torch.long)
    return M6Policy.select_state(state, idx)  # type: ignore[arg-type, return-value]


@torch.no_grad()
def attach_tbptt_init_states(
    traj: dict[str, Any],
    *,
    policy: M6Policy,
    seg_len: int,
    n_segs: int,
    compact_ms: bool,
    device: torch.device,
    ac_type: str = "cpu",
    use_bf16: bool = False,
    stu_seg_snaps: Optional[Sequence[Union[M6State, M7DeepState]]] = None,
    stu_traj_rows: Optional[torch.Tensor] = None,
    stu_snap_indices: Optional[torch.Tensor] = None,
    pin_cpu: bool = False,
) -> None:
    """Attach detached CPU-offloaded per-segment initial states to a continuous multi-segment `traj`.

    - Segment `0` always starts from `state=None` at `t=0`.
    - For `seg = 1 .. n_segs - 1`, rows originating from Student (`stu_traj_rows`) directly use
      their exact live detached rollout snapshots (`stu_seg_snaps[seg - 1]`), while any non-Student
      kept rows (e.g. OmniPlan / EMA / Oracle winners) obtain their exact detached `policy` state
      along the winning trajectory via `@torch.no_grad()` `policy.forward_seq`.
    - Ring pointers are canonicalized across both sources so `forward_seq(..., state=init_st)`
      matches continuous step-by-step rollout across every segment seam to `< 1e-5`.
    """
    n_s = int(n_segs)
    s_len = int(seg_len)
    if n_s <= 1 or s_len <= 0:
        return
    B_out = int(traj["cv_feat"].shape[0])
    T_tot = int(traj["cv_feat"].shape[1])
    pre = int(traj["pre_steps"])
    t_ctrl = T_tot - pre
    if B_out <= 0 or t_ctrl <= s_len:
        return

    C, M = int(traj["cv_feat"].shape[2]), int(traj["mv_feat"].shape[2])
    n_boundaries = n_s - 1

    has_stu_snaps = (
        stu_seg_snaps is not None
        and len(stu_seg_snaps) >= n_boundaries
        and stu_traj_rows is not None
        and stu_snap_indices is not None
        and int(stu_traj_rows.numel()) > 0
    )
    stu_rows_cpu = (
        stu_traj_rows.detach().to(device="cpu", dtype=torch.long)
        if has_stu_snaps and stu_traj_rows is not None
        else torch.empty((0,), dtype=torch.long)
    )
    stu_snap_idx_cpu = (
        stu_snap_indices.detach().to(device="cpu", dtype=torch.long)
        if has_stu_snaps and stu_snap_indices is not None
        else torch.empty((0,), dtype=torch.long)
    )
    is_stu_row = torch.zeros((B_out,), dtype=torch.bool)
    if int(stu_rows_cpu.numel()) > 0:
        is_stu_row[stu_rows_cpu] = True
    other_rows_cpu = (~is_stu_row).nonzero(as_tuple=False).flatten()

    # Replay non-Student kept rows through segments 0 .. n_segs - 2 in @torch.no_grad() micro-batches
    other_snaps: list[Optional[Union[M6State, M7DeepState]]] = [None] * n_boundaries
    n_other = int(other_rows_cpu.numel())
    if n_other > 0:
        mb_r = max(1, min(n_other, resolve_relabel_micro_batch(C, M, seq_len=pre + s_len, is_public_ref=True)))
        per_seg_chunks: list[list[Union[M6State, M7DeepState]]] = [[] for _ in range(n_boundaries)]
        for b0 in range(0, n_other, mb_r):
            b1 = min(n_other, b0 + mb_r)
            r_idx = other_rows_cpu[b0:b1]
            cur_st: Optional[Union[M6State, M7DeepState]] = None
            for seg_i in range(n_boundaries):
                t_a = 0 if seg_i == 0 else (pre + seg_i * s_len)
                t_b = pre + (seg_i + 1) * s_len
                seq_mb = tuple(traj[k].index_select(0, r_idx)[:, t_a:t_b].to(device, non_blocking=True) for k in _SEQ_KEYS)
                with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                    out_s = policy.forward_seq(*seq_mb, state=cur_st, compact_ms=bool(compact_ms))
                cur_st = out_s["state"]
                assert cur_st is not None
                per_seg_chunks[seg_i].append(
                    clone_policy_state_to_device(canonicalize_policy_state_rings(cur_st), "cpu", pin_memory=pin_cpu)
                )
        for seg_i in range(n_boundaries):
            chunks_s = per_seg_chunks[seg_i]
            other_snaps[seg_i] = chunks_s[0] if len(chunks_s) == 1 else _cat_m6_states(chunks_s)  # type: ignore[arg-type]

    seg_init_states: list[Optional[Union[M6State, M7DeepState]]] = [None]
    for seg_i in range(n_boundaries):
        st_stu_sel: Optional[Union[M6State, M7DeepState]] = None
        if has_stu_snaps and stu_seg_snaps is not None and int(stu_rows_cpu.numel()) > 0:
            raw_snap = stu_seg_snaps[seg_i]
            sel_s = M6Policy.select_state(raw_snap, stu_snap_idx_cpu)  # type: ignore[arg-type]
            st_stu_sel = clone_policy_state_to_device(
                canonicalize_policy_state_rings(sel_s), "cpu", pin_memory=pin_cpu  # type: ignore[arg-type]
            )
        st_oth = other_snaps[seg_i]
        if st_stu_sel is not None and st_oth is None:
            if torch.equal(stu_rows_cpu, torch.arange(B_out, dtype=torch.long)):
                merged = st_stu_sel
            else:
                inv = torch.empty((B_out,), dtype=torch.long)
                inv[stu_rows_cpu] = torch.arange(B_out, dtype=torch.long)
                merged = M6Policy.select_state(st_stu_sel, inv)  # type: ignore[arg-type]
        elif st_oth is not None and st_stu_sel is None:
            merged = st_oth
        else:
            assert st_stu_sel is not None and st_oth is not None
            if (
                st_stu_sel.t_k_ring is not None
                and st_oth.t_k_ring is not None
                and st_stu_sel.t_k_ring.dtype != st_oth.t_k_ring.dtype
            ):
                kv_dt = st_stu_sel.t_k_ring.dtype
                st_oth = st_oth._map(
                    lambda t: t,
                    kv_fn=lambda t: t.transpose(0, 1).to(dtype=kv_dt).contiguous().transpose(0, 1),
                )
            cat_st = _cat_m6_states([st_stu_sel, st_oth])  # type: ignore[list-item]
            perm = torch.cat((stu_rows_cpu, other_rows_cpu), dim=0)
            inv = torch.empty((B_out,), dtype=torch.long)
            inv[perm] = torch.arange(B_out, dtype=torch.long)
            merged = M6Policy.select_state(cat_st, inv)  # type: ignore[arg-type]
        seg_init_states.append(merged)

    traj["tbptt_seg_len"] = int(s_len)
    traj["tbptt_init_states"] = seg_init_states


def compute_b3_cascade_visibility_block_mask(
    *,
    mm_orig: torch.Tensor,
    outer_pi_orig: Optional[torch.Tensor],
    mv_sign_known_0: torch.Tensor,
    mv_wp_dir_known_0: Optional[torch.Tensor] = None,
    mv_write_auth_h: Optional[torch.Tensor] = None,
    mv_confirmed_h: Optional[torch.Tensor] = None,
    mv_lim_conflict_h: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return `(B,) bool` mask of units blocked from privileged Oracle by strict cascade visibility.

    Enforces `#8310245457` §3 on active `outer_pi_sp` ports:
      - Certified upper-SP -> CV direction (`mv_wp_dir_known > 0.5` when present AND `|gain_sign| > 0.5`)
      - Active write authority (`mv_write_auth > 0.5` when present) and confirmed/accepted transport
        (`mv_confirmed > 0.5` when present, `mv_lim_conflict < 0.5` when present).
    Any unit with >= 1 active `outer_pi_sp` port failing either check is excluded from privileged
    Branch 2 Oracle competition so ONLY public policies (Student vs OmniPlan / frozen ref) compete.
    """
    dev = mm_orig.device
    B = int(mm_orig.shape[0])
    if outer_pi_orig is None:
        return torch.zeros((B,), device=dev, dtype=torch.bool)
    opi_act = outer_pi_orig.to(device=dev, dtype=torch.bool) & mm_orig.to(device=dev, dtype=torch.bool)
    if not bool(opi_act.any().item()):
        return torch.zeros((B,), device=dev, dtype=torch.bool)

    def _to_bm(v: Any) -> torch.Tensor:
        t = v.to(device=dev) if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=dev)
        return t

    dir_ok = mv_sign_known_0.to(device=dev, dtype=torch.bool)
    if mv_wp_dir_known_0 is not None:
        dir_ok = dir_ok & (_to_bm(mv_wp_dir_known_0) > 0.5)
    auth_ok = torch.ones_like(opi_act)
    if mv_write_auth_h is not None:
        auth_ok = auth_ok & (_to_bm(mv_write_auth_h) > 0.5)
    if mv_confirmed_h is not None:
        auth_ok = auth_ok & (_to_bm(mv_confirmed_h) > 0.5)
    if mv_lim_conflict_h is not None:
        auth_ok = auth_ok & (_to_bm(mv_lim_conflict_h) < 0.5)
    port_blocked = opi_act & (~(dir_ok & auth_ok))
    return port_blocked.any(dim=-1)


def _compute_b3_mv_need_id_mask(
    *,
    mm_orig: torch.Tensor,
    mv_sign_known_0: torch.Tensor,
    cum_du_bm: torch.Tensor,
    pre_steps: int,
    ncv: int,
    gen_prior_mask: Optional[PriorDisclosureMask] = None,
    blind_start: int = BLIND_START,
) -> torch.Tensor:
    """Return `(B, M)` bool mask of active MVs still needing causal excitation before Oracle access."""
    dev = mm_orig.device
    mm_b = mm_orig.to(device=dev, dtype=torch.bool)
    sk_b = mv_sign_known_0.to(device=dev, dtype=torch.bool)
    mv_unknown_sign = mm_b & (~sk_b)
    mv_exc_handoff = (int(pre_steps) >= int(blind_start)) & (cum_du_bm.to(device=dev) > 1e-3)
    need_id = mv_unknown_sign & (~mv_exc_handoff)
    if int(ncv) > 1 and gen_prior_mask is not None and gen_prior_mask.mode != "full":
        pair_hidden_bm = (~gen_prior_mask.pair_mask.to(device=dev, dtype=torch.bool)).any(dim=-2) & mm_b
        need_id = need_id | (pair_hidden_bm & (~mv_exc_handoff))
    return need_id


def compute_b3_handoff_eligibility(
    *,
    mm_orig: torch.Tensor,
    mv_sign_known_0: torch.Tensor,
    cum_du_bm: torch.Tensor,
    pre_steps: int,
    quiet: Union[bool, torch.Tensor],
    ncv: int,
    gen_prior_mask: Optional[PriorDisclosureMask] = None,
    blind_start: int = BLIND_START,
    allow_cold_dual_oracle: bool = False,
    strict_cascade_visibility: bool = False,
    outer_pi_orig: Optional[torch.Tensor] = None,
    mv_wp_dir_known_0: Optional[torch.Tensor] = None,
    mv_write_auth_h: Optional[torch.Tensor] = None,
    mv_confirmed_h: Optional[torch.Tensor] = None,
    mv_lim_conflict_h: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strict Art. 3 + quiet + optional cascade visibility eligibility `(ora_eligible_u, quiet_mask_u, blind_unexcited_u)`.

    When `allow_cold_dual_oracle=False` (default, 100% legacy parity), any unit with unexcited
    unknown-sign (`dual_mv`) or hidden-pair MVs (`blind_unexcited_u == True`) is permanently blocked
    from Branch 2 Oracle (`ora_eligible_u = (~quiet_mask_u) & (~blind_unexcited_u)`).
    When `allow_cold_dual_oracle=True`, non-quiet cold-start `dual_mv`/blind units are admitted to
    Branch 2 ONLY behind `ColdDualCausalProbeGate`, which enforces a strictly public, sign-agnostic,
    zero-mean reversible commissioning probe and blocks ALL privileged Oracle execution & labels on
    unexcited MVs until `cum_du > 1e-3` AND `k_sim >= max(blind_start, k_first_exc + probe_steps)`.
    When `strict_cascade_visibility=True` (`#8310245457` §3), any unit with an active `outer_pi_sp`
    port whose upper-SP -> CV direction is uncertified (`mv_wp_dir_known == 0` / `|gain_sign| == 0`)
    OR whose write authority/transport acceptance is inactive at handoff (`mv_write_auth == 0` or
    `mv_confirmed == 0`) is strictly excluded from privileged Branch 2 Oracle competition (even when
    `allow_cold_dual_oracle=True` or warm history ran) so only public policies compete.
    Quiet plants (`quiet_mask_u == True`) are ALWAYS strictly blocked (`ora_eligible_u = False`).
    """
    dev = mm_orig.device
    B = int(mm_orig.shape[0])
    if isinstance(quiet, torch.Tensor):
        quiet_mask_u = quiet.to(device=dev, dtype=torch.bool).reshape(B)
    else:
        quiet_mask_u = torch.full((B,), bool(quiet), device=dev, dtype=torch.bool)
    need_id_bm = _compute_b3_mv_need_id_mask(
        mm_orig=mm_orig,
        mv_sign_known_0=mv_sign_known_0,
        cum_du_bm=cum_du_bm,
        pre_steps=pre_steps,
        ncv=ncv,
        gen_prior_mask=gen_prior_mask,
        blind_start=blind_start,
    )
    blind_unexcited_u = need_id_bm.any(dim=-1)
    if bool(strict_cascade_visibility):
        cascade_blocked_u = compute_b3_cascade_visibility_block_mask(
            mm_orig=mm_orig,
            outer_pi_orig=outer_pi_orig,
            mv_sign_known_0=mv_sign_known_0,
            mv_wp_dir_known_0=mv_wp_dir_known_0,
            mv_write_auth_h=mv_write_auth_h,
            mv_confirmed_h=mv_confirmed_h,
            mv_lim_conflict_h=mv_lim_conflict_h,
        )
    else:
        cascade_blocked_u = torch.zeros((B,), device=dev, dtype=torch.bool)
    if bool(allow_cold_dual_oracle):
        ora_eligible_u = (~quiet_mask_u) & (~cascade_blocked_u)
    else:
        ora_eligible_u = (~quiet_mask_u) & (~blind_unexcited_u) & (~cascade_blocked_u)
    blind_unexcited_u = blind_unexcited_u | cascade_blocked_u
    return ora_eligible_u, quiet_mask_u, blind_unexcited_u


def _public_cv_error_exceeds_deadband(
    obs: Mapping[str, Any],
    *,
    device: torch.device,
    tracked_tol: float = 0.25,
    zone_tol: float = 0.05,
) -> torch.Tensor:
    """Strictly public check `(K,) bool` whether any known CV exceeds tracking deadband or zone limits."""
    def _t(k: str) -> torch.Tensor:
        v = obs[k]
        return v.to(device=device, dtype=torch.float32) if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=device, dtype=torch.float32)

    y = _t("cv_value")
    tgt = _t("cv_target")
    lo = _t("cv_lo")
    hi = _t("cv_hi")
    tol = _t("cv_tol").clamp_min(1e-6)
    cm = _t("cv_mask") > 0.5
    known = (_t("cv_known") > 0.5) if obs.get("cv_known") is not None else torch.ones_like(cm)
    is_trk = (_t("cv_is_tracked") > 0.5) if obs.get("cv_is_tracked") is not None else torch.ones_like(cm)
    is_zon = (_t("cv_is_zone") > 0.5) if obs.get("cv_is_zone") is not None else torch.zeros_like(cm)
    vis = cm & known

    trk_err = (y - tgt).abs() / tol
    zon_viol = (torch.relu(lo - y) + torch.relu(y - hi)) / tol
    trk_hit = vis & is_trk & (trk_err > float(tracked_tol))
    zon_hit = vis & is_zon & (zon_viol > float(zone_tol))
    return (trk_hit | zon_hit).any(dim=-1)


class ColdDualCausalProbeGate:
    """Strictly causal, zero-leakage commissioning probe + post-excitation Oracle gate (Art. 3).

    Guarantees on cold-start non-quiet `dual_mv` / blind units (`need_id_km[j, m] == True`):
      1. ZERO privileged Oracle execution AND ZERO Oracle action supervision before causal
         identification (`cum_du > 1e-3` AND `k_sim >= max(blind_start, k_first_exc + probe_steps)`).
      2. During unexcited ticks when public CV error exceeds deadband (and to complete any already-started
         reversible pair), executes a strictly public, sign-agnostic, zero-mean alternating micro-probe
         `[+amp, -amp, ...]` clipped through `compute_public_write_auth_and_clip`.
      3. Units that never achieve causal excitation stay masked out of Best-of-3 Oracle wins.
      4. Quiet units (`quiet == True`) are NEVER admitted to this gate (`ora_eligible_u == False`).
    """

    def __init__(
        self,
        *,
        need_id_km: torch.Tensor,
        cum_du_km: torch.Tensor,
        pre_steps: int,
        blind_start: int = BLIND_START,
        probe_steps: int = 8,
        probe_amp: float = 0.15,
    ) -> None:
        dev = need_id_km.device
        self.need_id_km: torch.Tensor = need_id_km.to(device=dev, dtype=torch.bool).clone()
        self.cum_du_km: torch.Tensor = cum_du_km.to(device=dev, dtype=torch.float32).clone()
        self.blind_start: int = max(0, int(blind_start))
        p_st = max(2, int(probe_steps))
        self.probe_steps: int = p_st if (p_st % 2 == 0) else (p_st + 1)
        self.probe_amp: float = float(probe_amp)
        big_k = 10**9
        already_exc = self.cum_du_km > 1e-3
        pre_exc_k = max(0, int(pre_steps) - self.probe_steps)
        self.k_first_exc_km: torch.Tensor = torch.where(
            already_exc,
            torch.full_like(self.need_id_km, pre_exc_k, dtype=torch.long),
            torch.full_like(self.need_id_km, big_k, dtype=torch.long),
        )
        self.probe_count_km: torch.Tensor = torch.zeros_like(self.need_id_km, dtype=torch.long)
        self.ever_ready_k: torch.Tensor = ~self.need_id_km.any(dim=-1)

    def pre_oracle_masks(
        self,
        *,
        k_sim: int,
        mm_ora: torch.Tensor,
        alive_ora: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mv_causal_ready_km, oracle_alive_k)` BEFORE querying privileged `WCL-Oracle`."""
        id_ready_k = torch.maximum(
            torch.full_like(self.k_first_exc_km, self.blind_start),
            self.k_first_exc_km + self.probe_steps,
        )
        mv_ready = (~self.need_id_km) | ((self.cum_du_km > 1e-3) & (int(k_sim) >= id_ready_k))
        unit_ready = (mv_ready & (mm_ora > 0.5)).any(dim=-1)
        return mv_ready, alive_ora.to(dtype=torch.bool) & unit_ready

    @torch.no_grad()
    def apply_gate_and_step(
        self,
        *,
        obs_ora: Mapping[str, Any],
        mm_ora: torch.Tensor,
        alive_ora: torch.Tensor,
        k_sim: int,
        mv_causal_ready: torch.Tensor,
        a_ora: torch.Tensor,
        a_ora_can: torch.Tensor,
        a_ora_plan: torch.Tensor,
        auth_ora: torch.Tensor,
        fp64: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Enforce zero-leakage probe override on `~mv_causal_ready` MVs and advance excitation tracking."""
        dev = a_ora.device
        M = int(a_ora.shape[1])
        alive_b = alive_ora.to(device=dev, dtype=torch.bool)
        mm_b = mm_ora.to(device=dev) > 0.5
        need_probe = self.need_id_km & (~mv_causal_ready) & (self.probe_count_km < self.probe_steps) & mm_b
        err_active = _public_cv_error_exceeds_deadband(obs_ora, device=dev)
        probe_fire = need_probe & (err_active[:, None] | (self.probe_count_km > 0)) & alive_b[:, None]

        if bool(probe_fire.any().item()):
            m_idx = torch.arange(M, device=dev, dtype=torch.long)[None, :]
            p_sgn = torch.where(((self.probe_count_km + m_idx) % 2) == 0, 1.0, -1.0)
            a_probe_raw = torch.where(probe_fire, p_sgn * self.probe_amp, torch.zeros_like(a_ora))
            _, a_probe_clip = compute_public_write_auth_and_clip(
                obs_ora, a_probe_raw, device=dev, unbatched=False, use_fp64=fp64
            )
            a_probe_exec = a_probe_clip * probe_fire.float()
        else:
            a_probe_exec = torch.zeros_like(a_ora)

        # Strictly block privileged Oracle action AND supervision labels on unready MVs!
        a_ora_out = torch.where(mv_causal_ready, a_ora, a_probe_exec)
        a_ora_can_out = torch.where(mv_causal_ready, a_ora_can, torch.zeros_like(a_ora_can))
        a_ora_plan_out = torch.where(mv_causal_ready[..., None], a_ora_plan, torch.zeros_like(a_ora_plan))
        auth_ora_out = auth_ora & mv_causal_ready

        du_step = (a_ora_out * alive_b[:, None].float()).abs()
        self.cum_du_km = self.cum_du_km + du_step
        newly_exc = (self.cum_du_km > 1e-3) & (self.k_first_exc_km >= 10**8)
        self.k_first_exc_km = torch.where(
            newly_exc, torch.full_like(self.k_first_exc_km, int(k_sim)), self.k_first_exc_km
        )
        actually_probed = probe_fire & (du_step > 1e-6)
        self.probe_count_km = self.probe_count_km + actually_probed.long()
        self.ever_ready_k = self.ever_ready_k | (mv_causal_ready & self.need_id_km).any(dim=-1)
        return a_ora_out, a_ora_can_out, a_ora_plan_out, auth_ora_out

    def effective_blind_mask(
        self,
        blind_unexcited_u: torch.Tensor,
        ora_elig_units: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Clear `blind_unexcited_u` ONLY on units that achieved post-excitation causal readiness."""
        eff = blind_unexcited_u.clone()
        if ora_elig_units is None:
            return eff & (~self.ever_ready_k.to(device=eff.device))
        if int(ora_elig_units.numel()) > 0:
            ready_idx = ora_elig_units[self.ever_ready_k.to(device=ora_elig_units.device)]
            if int(ready_idx.numel()) > 0:
                eff.index_fill_(0, ready_idx.to(device=eff.device), False)
        return eff


# ==============================================================================
# 2. Pillar 1 — Shared `1x` Prehistory Replay (`replay_shared_prehistory_then_expand`)
# ==============================================================================
@dataclass
class SharedPrehistoryResult:
    """Outputs of `1x` causal prehistory replay plus optionally expanded post-handoff states."""

    batch_1x: ProcessBatch
    state_1x: SimState
    obs_tr_1x: Optional[M6ObsTracker]
    pol_st: Optional[M6State]
    ema_st: Optional[M6State]
    teacher_ctl: Optional[AIOM2Controller]
    prev_yt_1x: torch.Tensor
    prev_act_stu: Optional[torch.Tensor]
    cum_du_bm: torch.Tensor
    pi_int: torch.Tensor
    seq_buf: dict[str, list[torch.Tensor]]
    t_stu_buf: list[list[torch.Tensor]]
    t_pis: bool
    pre_steps: int
    ora_eligible_u: torch.Tensor
    quiet_mask_u: torch.Tensor
    blind_unexcited_u: torch.Tensor
    mv_need_id_bm: Optional[torch.Tensor] = None
    cascade_ora_blocked_u: Optional[torch.Tensor] = None
    # Optional expanded states (populated when `expand_repeats` or `compact_branches=True` is requested)
    batch_exp: Optional[ProcessBatch] = None
    state_exp: Optional[SimState] = None
    obs_tr_exp: Optional[M6ObsTracker] = None
    pol_st_exp: Optional[M6State] = None
    ema_st_exp: Optional[M6State] = None
    teacher_ctl_exp: Optional[AIOM2Controller] = None
    compactor: Optional["SparseB3BranchCompactor"] = None
    compacted_rollout: Optional["CompactedB3RolloutState"] = None


@torch.no_grad()
def replay_shared_prehistory_then_expand(
    *,
    batch: ProcessBatch,
    state: SimState,
    pre_steps: int,
    prior_b: torch.Tensor,
    prior_mode: str,
    prehistory_mode: str,
    quiet: Union[bool, torch.Tensor],
    policy: Optional[M6Policy],
    m6_cfg: M6Config,
    device: torch.device,
    ema_policy: Optional[M6Policy] = None,
    teacher_ctl: Optional[AIOM2Controller] = None,
    record_student_m2_buf: bool = False,
    gen_prior_mask: Optional[PriorDisclosureMask] = None,
    gauge_orig: Optional[GaugeAugBatch] = None,
    outer_pi_orig: Optional[torch.Tensor] = None,
    told_u: Optional[torch.Tensor] = None,
    guard_mode: str = "fixed",
    gen: Optional[torch.Generator] = None,
    ac_type: str = "cpu",
    use_bf16: bool = False,
    compact_ms: bool = True,
    obs_unpaired: Optional[bool] = None,
    expand_repeats: Optional[int] = None,
    expand_policy_states: bool = False,
    compact_branches: bool = False,
    blind_start: int = BLIND_START,
    allow_cold_dual_oracle: bool = False,
    strict_cascade_visibility: bool = False,
) -> SharedPrehistoryResult:
    """Replay causal prehistory ONCE at `1x` (`B`), then expand to `K*B` or compacted `2*B + K_elig`.

    Key guarantees:
      - `hflash_observe`, `hflash_step`, `extract_m6_step_features`, `M6Policy.step`, `ema_policy.step`,
        and `AIOM2Controller` run strictly at `1x` batch size `B` (never `3*B`!), cutting prehistory
        work by `3.0x` vs naive 3-branch prehistory simulation.
      - When `teacher_ctl` is provided AND `record_student_m2_buf=True`, calls `encode_public_obs_m2_dual`
        ONCE per tick and shares the exact encoded tensors between `_teacher_act_from_encoded` and
        `t_stu_buf` (eliminating 2x redundant encoding with exact `0.000e+00` diff).
      - When `compact_branches=True`, immediately builds `SparseB3BranchCompactor` + `CompactedB3RolloutState`
        of size `2*B + K_elig` (e.g. `2*B` when `K_elig == 0`!).
      - When `expand_repeats` is set (e.g. `3`), expands `batch`, `state`, `obs_tr` (and optionally
        `pol_st`, `ema_st`, `teacher_ctl` when `expand_policy_states=True`) via `repeat_interleave(K)`.
    """
    sim_dev = batch.device
    dev = device
    B, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
    pre = max(0, int(pre_steps))
    fp64 = dev.type == "cpu"
    unpaired = ((gen_prior_mask is None) and (prior_mode == "none")) if obs_unpaired is None else bool(obs_unpaired)
    calm_flag = bool(quiet.all().item()) if isinstance(quiet, torch.Tensor) else bool(quiet)

    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=unpaired)
    obs0_m = _apply_prior_mask(obs0, prior_b, prior_mode, gen_prior_mask)
    mm_orig = obs0["mv_mask"].to(dev) > 0.5
    mv_sign_known_0 = obs0_m["gain_sign"].to(dev).abs() > 0.5

    obs_v, act_s = m6_cfg.obs_version, m6_cfg.action_space
    is_box_v2 = act_s == "box_v2"
    need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)
    t_use_nom = (
        getattr(teacher_ctl.net, "slew_coord_version", "capped_v1") == "nominal_v2"
        if teacher_ctl is not None else False
    )

    obs_tr: Optional[M6ObsTracker] = None
    pol_st: Optional[M6State] = None
    ema_st: Optional[M6State] = None
    prev_yt = state.yt.clone()
    prev_act_stu: Optional[torch.Tensor] = None
    seq_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _SEQ_KEYS}
    t_stu_buf: list[list[torch.Tensor]] = [[] for _ in range(7)]
    t_pis = False
    pi_int = torch.zeros((B, M), device=dev, dtype=torch.float32)
    cum_du_bm = torch.zeros((B, M), device=dev, dtype=torch.float32)
    rng_gen = gen if gen is not None else torch.Generator(device="cpu").manual_seed(0)
    warm_gen: Optional[WarmHistoryGenerator] = None
    if pre > 0 and prehistory_mode == "warm_natural":
        warm_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=rng_gen).item())
        warm_gen = WarmHistoryGenerator(
            B, M, steps=pre, seed=warm_seed, quiet_mask=quiet, device=dev
        )

    for k_p in range(pre):
        obs_p = hflash_observe(batch, state, k_p, units="normalized", unpaired=unpaired)
        obs_p_m = _apply_prior_mask(obs_p, prior_b, prior_mode, gen_prior_mask)
        feats = extract_m6_step_features(
            apply_gauge_to_obs(obs_p_m, gauge_orig),
            obs_tr,
            units="normalized",
            use_nominal_slew=m6_cfg.use_nominal_slew,
            obs_version=obs_v,
            action_space=act_s,
            device=dev,
        )
        obs_tr = feats[7]
        for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
            seq_buf[k_nm].append(ft)

        # Single-pass M2 encoding shared between AIOM2Controller.forward_step and Student DAgger buffer!
        if teacher_ctl is not None:
            enc_p = encode_public_obs_m2_dual(
                obs_p_m,
                teacher_ctl._prev_act,
                device=dev,
                dtype=torch.float32,
                units="normalized",
                use_nominal_slew=t_use_nom,
            )
            _teacher_act_from_encoded_local(teacher_ctl, enc_p)
            if record_student_m2_buf:
                for i_t in range(7):
                    t_stu_buf[i_t].append(enc_p[i_t])
                t_pis = bool(enc_p[7])
        elif record_student_m2_buf:
            enc_p = encode_public_obs_m2_dual(
                obs_p_m,
                prev_act_stu,
                device=dev,
                dtype=torch.float32,
                units="normalized",
                use_nominal_slew=t_use_nom,
            )
            for i_t in range(7):
                t_stu_buf[i_t].append(enc_p[i_t])
            t_pis = bool(enc_p[7])

        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
            if policy is not None:
                pol_st = policy.step(*feats[:7], pol_st, inplace_state=True, compact_ms=compact_ms)["state"]
            if ema_policy is not None:
                ema_st = ema_policy.step(*feats[:7], ema_st, inplace_state=True, compact_ms=compact_ms)["state"]

        if prehistory_mode == "quiet_calm":
            a_inc = torch.zeros((B, M), device=dev, dtype=torch.float32)
        elif warm_gen is not None:
            a_inc = warm_gen.act(obs_p_m, k_p)
        else:
            a_inc, pi_int = _incumbent_prehistory_action(
                obs_p, mode=prehistory_mode, k=k_p, b=B, m=M, gen=rng_gen, pi_int=pi_int, device=dev
            )
        _, clip_p = compute_public_write_auth_and_clip(obs_p, a_inc, device=dev, unbatched=False, use_fp64=fp64)
        exec_p = clip_p * (~(state.fail | state.tripped)).to(device=dev, dtype=torch.float32)[:, None]
        cum_du_bm = cum_du_bm + exec_p.abs()
        if need_box_tr:
            du_req_box_p = slew_action_to_box_v2(
                exec_p, obs_p, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
            )
            obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig), prev_du_req_box=du_req_box_p)
        else:
            obs_tr = obs_tr.with_prev_act(sim_action_to_gauge(exec_p, gauge_orig))
        prev_yt = state.yt.clone()
        if teacher_ctl is not None:
            teacher_ctl._prev_act = exec_p.detach().clone()
        prev_act_stu = exec_p.detach().clone()
        state, _ = hflash_step(
            batch, state, exec_p.to(sim_dev, batch.dtype), k_p, guard_mode=guard_mode, calm=calm_flag, unpermute=True
        )

    mv_need_id_bm = _compute_b3_mv_need_id_mask(
        mm_orig=mm_orig,
        mv_sign_known_0=mv_sign_known_0,
        cum_du_bm=cum_du_bm,
        pre_steps=pre,
        ncv=C,
        gen_prior_mask=gen_prior_mask,
        blind_start=blind_start,
    )
    obs_h_casc: Optional[Mapping[str, Any]] = None
    if bool(strict_cascade_visibility) and outer_pi_orig is not None and bool(outer_pi_orig.any().item()):
        obs_h_casc = obs0 if pre == 0 else hflash_observe(batch, state, pre, units="normalized", unpaired=unpaired)
    ora_eligible_u, quiet_mask_u, blind_unexcited_u = compute_b3_handoff_eligibility(
        mm_orig=mm_orig,
        mv_sign_known_0=mv_sign_known_0,
        cum_du_bm=cum_du_bm,
        pre_steps=pre,
        quiet=quiet,
        ncv=C,
        gen_prior_mask=gen_prior_mask,
        blind_start=blind_start,
        allow_cold_dual_oracle=allow_cold_dual_oracle,
        strict_cascade_visibility=strict_cascade_visibility,
        outer_pi_orig=outer_pi_orig,
        mv_wp_dir_known_0=(obs0_m.get("mv_wp_dir_known") if obs_h_casc is not None else None),
        mv_write_auth_h=(obs_h_casc.get("mv_write_auth") if obs_h_casc is not None else None),
        mv_confirmed_h=(obs_h_casc.get("mv_confirmed") if obs_h_casc is not None else None),
        mv_lim_conflict_h=(obs_h_casc.get("mv_lim_conflict") if obs_h_casc is not None else None),
    )
    cascade_ora_blocked_u = (
        compute_b3_cascade_visibility_block_mask(
            mm_orig=mm_orig,
            outer_pi_orig=outer_pi_orig,
            mv_sign_known_0=mv_sign_known_0,
            mv_wp_dir_known_0=obs0_m.get("mv_wp_dir_known"),
            mv_write_auth_h=obs_h_casc.get("mv_write_auth"),
            mv_confirmed_h=obs_h_casc.get("mv_confirmed"),
            mv_lim_conflict_h=obs_h_casc.get("mv_lim_conflict"),
        )
        & (~quiet_mask_u)
        if obs_h_casc is not None
        else torch.zeros((B,), device=dev, dtype=torch.bool)
    )

    res = SharedPrehistoryResult(
        batch_1x=batch,
        state_1x=state,
        obs_tr_1x=obs_tr,
        pol_st=pol_st,
        ema_st=ema_st,
        teacher_ctl=teacher_ctl,
        prev_yt_1x=prev_yt,
        prev_act_stu=prev_act_stu,
        cum_du_bm=cum_du_bm,
        pi_int=pi_int,
        seq_buf=seq_buf,
        t_stu_buf=t_stu_buf,
        t_pis=t_pis,
        pre_steps=pre,
        ora_eligible_u=ora_eligible_u,
        quiet_mask_u=quiet_mask_u,
        blind_unexcited_u=blind_unexcited_u,
        mv_need_id_bm=mv_need_id_bm,
        cascade_ora_blocked_u=cascade_ora_blocked_u,
    )

    if compact_branches:
        comp_state = compact_b3_branches_for_rollout(
            batch_orig=batch,
            state_orig=state,
            ora_eligible_u=ora_eligible_u,
            obs_tr_orig=obs_tr,
            prior_orig=prior_b,
            gen_prior_mask_orig=gen_prior_mask,
            gauge_orig=gauge_orig,
            outer_pi_orig=outer_pi_orig,
            told_u_orig=told_u,
            prev_yt_orig=prev_yt,
            device=dev,
        )
        res.compactor = comp_state.compactor
        res.compacted_rollout = comp_state
        res.batch_exp = comp_state.batch
        res.state_exp = comp_state.state
        res.obs_tr_exp = comp_state.obs_tr
        if expand_policy_states:
            exp_idx = comp_state.compactor.expand_idx
            if pol_st is not None:
                res.pol_st_exp = M6Policy.select_state(pol_st, exp_idx)
            if ema_st is not None:
                res.ema_st_exp = M6Policy.select_state(ema_st, exp_idx)
            if teacher_ctl is not None:
                n_nodes = int(teacher_ctl._state.ms_ema.e1.shape[1]) if teacher_ctl._state is not None else (C + M)
                res.teacher_ctl_exp = expand_aiom2_controller_state(teacher_ctl, exp_idx, b_orig=B, n_nodes=n_nodes)
    elif expand_repeats is not None:
        k_rep = int(expand_repeats)
        if k_rep < 1:
            raise ValueError(f"expand_repeats must be >= 1, got {expand_repeats}")
        rep_idx_sim = torch.arange(B, device=sim_dev, dtype=torch.long).repeat_interleave(k_rep)
        rep_idx_dev = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(k_rep)
        res.batch_exp = batch.select_units(rep_idx_sim)
        res.state_exp = state.select_units(rep_idx_sim)
        res.obs_tr_exp = obs_tr.repeat_interleave(k_rep) if obs_tr is not None else None
        if expand_policy_states:
            if pol_st is not None:
                res.pol_st_exp = M6Policy.clone_expand_state(pol_st, k_rep)
            if ema_st is not None:
                res.ema_st_exp = M6Policy.clone_expand_state(ema_st, k_rep)
            if teacher_ctl is not None:
                n_nodes = int(teacher_ctl._state.ms_ema.e1.shape[1]) if teacher_ctl._state is not None else (C + M)
                res.teacher_ctl_exp = expand_aiom2_controller_state(teacher_ctl, rep_idx_dev, b_orig=B, n_nodes=n_nodes)

    return res


# ==============================================================================
# 3. Pillar 2 — Sparse-Branch Oracle Compaction & Exact Outcome Scatter / Pack
# ==============================================================================
@dataclass(frozen=True)
class SparseB3BranchCompactor:
    """Exact index-mapping algebra for sparse Best-of-3 rollouts (`3*B -> 2*B + K`).

    Contiguous block layout of compacted batch size `B_comp = 2*B + K`:
      - `[0 : B]`         -> Branch 0: Student (all `B` units, zero-copy slice)
      - `[B : 2*B]`       -> Branch 1: OmniPlan / EMA (all `B` units, zero-copy slice)
      - `[2*B : 2*B + K]` -> Branch 2: Damped-WCL-Oracle (ONLY `K` eligible units `ora_elig_units`)

    Provides exact O(1) mapping between compacted row indices `0..B_comp-1` and dense Best-of-3
    row indices `0..3*B-1` (`3*u + branch`) expected by `compute_best_of_3_outcomes_and_weights`
    and `pack_tri_trajectory`.
    """

    b_tri: int
    k_ora: int
    b_comp: int
    ora_eligible_u: torch.Tensor    # (B,) bool on `device`
    ora_elig_units: torch.Tensor    # (K,) long ascending unit IDs in `0..B-1` on `device`
    expand_idx: torch.Tensor        # (B_comp,) long unit IDs in `0..B-1` on `device`
    expand_idx_sim: torch.Tensor    # (B_comp,) long unit IDs on `sim_device`
    stu_idx: torch.Tensor           # (B,) long == arange(0, B)
    omni_idx: torch.Tensor          # (B,) long == arange(B, 2*B)
    ora_idx: torch.Tensor           # (K,) long == arange(2*B, 2*B + K)
    stu_slice: slice                # slice(0, B)
    omni_slice: slice               # slice(B, 2*B)
    ora_slice: slice                # slice(2*B, 2*B + K)
    dense_to_comp: torch.Tensor     # (3*B,) long, -1 for omitted ineligible Oracle rows
    comp_to_unit: torch.Tensor      # (B_comp,) long == expand_idx
    comp_to_branch: torch.Tensor    # (B_comp,) long in {0, 1, 2}

    @property
    def has_oracle(self) -> bool:
        return self.k_ora > 0

    @property
    def is_full_oracle(self) -> bool:
        return self.k_ora == self.b_tri

    @property
    def rollout_row_savings_frac(self) -> float:
        dense = 3 * self.b_tri
        return (float(dense - self.b_comp) / float(dense)) if dense > 0 else 0.0

    @classmethod
    def from_eligibility(
        cls,
        ora_eligible_u: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
        sim_device: Optional[torch.device] = None,
    ) -> "SparseB3BranchCompactor":
        if ora_eligible_u.ndim != 1:
            raise ValueError(f"Expected 1D ora_eligible_u, got shape {tuple(ora_eligible_u.shape)}")
        dev = ora_eligible_u.device if device is None else torch.device(device)
        sdev = dev if sim_device is None else torch.device(sim_device)
        elig_b = ora_eligible_u.to(device=dev, dtype=torch.bool)
        B = int(elig_b.shape[0])
        ora_elig_units = elig_b.nonzero(as_tuple=False).flatten().to(dtype=torch.long)
        K = int(ora_elig_units.numel())
        B_comp = 2 * B + K

        ar_b = torch.arange(B, device=dev, dtype=torch.long)
        expand_idx = torch.cat((ar_b, ar_b, ora_elig_units), dim=0) if K > 0 else torch.cat((ar_b, ar_b), dim=0)
        expand_idx_sim = expand_idx.to(device=sdev)

        stu_idx = ar_b
        omni_idx = ar_b + B
        ora_idx = torch.arange(2 * B, B_comp, device=dev, dtype=torch.long)

        dense_to_comp = torch.full((3 * B,), -1, device=dev, dtype=torch.long)
        if B > 0:
            dense_to_comp[0::3] = stu_idx
            dense_to_comp[1::3] = omni_idx
        if K > 0:
            dense_to_comp[3 * ora_elig_units + 2] = ora_idx

        comp_to_branch = torch.empty((B_comp,), device=dev, dtype=torch.long)
        if B > 0:
            comp_to_branch[:B] = 0
            comp_to_branch[B : 2 * B] = 1
        if K > 0:
            comp_to_branch[2 * B :] = 2

        return cls(
            b_tri=B,
            k_ora=K,
            b_comp=B_comp,
            ora_eligible_u=elig_b,
            ora_elig_units=ora_elig_units,
            expand_idx=expand_idx,
            expand_idx_sim=expand_idx_sim,
            stu_idx=stu_idx,
            omni_idx=omni_idx,
            ora_idx=ora_idx,
            stu_slice=slice(0, B),
            omni_slice=slice(B, 2 * B),
            ora_slice=slice(2 * B, B_comp),
            dense_to_comp=dense_to_comp,
            comp_to_unit=expand_idx,
            comp_to_branch=comp_to_branch,
        )

    def map_dense_keep_rows_to_compacted(self, keep_rows_dense: torch.Tensor) -> torch.Tensor:
        """Map dense `keep_rows` in `0..3*B-1` to compacted row indices in `0..B_comp-1`."""
        kr = keep_rows_dense.to(device=self.dense_to_comp.device, dtype=torch.long)
        mapped = self.dense_to_comp.index_select(0, kr)
        if mapped.numel() > 0 and bool((mapped < 0).any().item()):
            raise RuntimeError(
                "Ineligible Oracle row appeared in BestOf3 keep_rows! "
                "Verify ora_eligible_u matches compute_best_of_3_outcomes_and_weights."
            )
        return mapped

    def scatter_oracle_branch_to_dense(
        self,
        ora_k: torch.Tensor,
        *,
        fill_value: Union[float, int, bool] = 0.0,
    ) -> torch.Tensor:
        """Scatter `(K, ...)` Oracle tensor back into `(B, ...)` with `fill_value` on ineligible rows."""
        out = torch.full(
            (self.b_tri, *ora_k.shape[1:]),
            fill_value,
            device=ora_k.device,
            dtype=ora_k.dtype,
        )
        if self.k_ora > 0:
            out.index_copy_(0, self.ora_elig_units.to(ora_k.device), ora_k)
        return out

    def stack_and_gather_frames(
        self,
        item: Union[torch.Tensor, Sequence[torch.Tensor]],
        keep_rows_dense: torch.Tensor,
        *,
        pin_cpu: bool = False,
        to_half: bool = False,
    ) -> torch.Tensor:
        """Gather kept rows from stacked `(B|B_comp, ...)` tensor or mixed `(B)` pre + `(B_comp)` post lists."""
        kr_dev = keep_rows_dense.to(device=self.dense_to_comp.device, dtype=torch.long)
        keep_u = kr_dev // 3
        keep_comp = self.map_dense_keep_rows_to_compacted(kr_dev)
        if isinstance(item, torch.Tensor):
            n0 = int(item.shape[0])
            if n0 == self.b_comp:
                idx = keep_comp
            elif n0 == self.b_tri:
                idx = keep_u
            elif n0 == 3 * self.b_tri:
                idx = kr_dev
            else:
                raise ValueError(
                    f"Unexpected leading dim {n0} for compacted gather (expected B={self.b_tri}, "
                    f"B_comp={self.b_comp}, or 3*B={3 * self.b_tri})"
                )
            out = item.index_select(0, idx.to(device=item.device, dtype=torch.long))
        else:
            pre_f: list[torch.Tensor] = []
            post_f: list[torch.Tensor] = []
            for t in item:
                n0 = int(t.shape[0])
                if n0 == self.b_tri:
                    pre_f.append(t)
                elif n0 == self.b_comp:
                    post_f.append(t)
                else:
                    raise ValueError(
                        f"Unexpected tick frame leading dim {n0} (expected B={self.b_tri} or B_comp={self.b_comp})"
                    )
            parts: list[torch.Tensor] = []
            if pre_f:
                p_t = torch.stack(pre_f, dim=1)
                parts.append(p_t.index_select(0, keep_u.to(device=p_t.device, dtype=torch.long)))
            if post_f:
                q_t = torch.stack(post_f, dim=1)
                parts.append(q_t.index_select(0, keep_comp.to(device=q_t.device, dtype=torch.long)))
            if not parts:
                raise ValueError("Cannot gather empty tick sequence in pack_compacted_b3_trajectory")
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if to_half:
            out = out.half()
        return _to_cpu_pinned(out, pin_cpu)


@dataclass
class CompactedB3RolloutState:
    """Compacted `2*B + K` Best-of-3 rollout state ready for post-handoff simulation."""

    compactor: SparseB3BranchCompactor
    batch: ProcessBatch
    state: SimState
    obs_tr: Optional[M6ObsTracker]
    prior: Optional[torch.Tensor]
    gen_prior_mask: Optional[PriorDisclosureMask]
    gauge: Optional[GaugeAugBatch]
    outer_pi: Optional[torch.Tensor]
    told_u: Optional[torch.Tensor]
    prev_yt: Optional[torch.Tensor]
    # Compacted `K`-unit Oracle sub-batch (None when `K == 0` -> 0 Oracle memory/reset!)
    batch_ora: Optional[ProcessBatch]
    outer_pi_ora: Optional[torch.Tensor]


@torch.no_grad()
def compact_b3_branches_for_rollout(
    *,
    batch_orig: ProcessBatch,
    state_orig: SimState,
    ora_eligible_u: torch.Tensor,
    obs_tr_orig: Optional[M6ObsTracker] = None,
    prior_orig: Optional[torch.Tensor] = None,
    gen_prior_mask_orig: Optional[PriorDisclosureMask] = None,
    gauge_orig: Optional[GaugeAugBatch] = None,
    outer_pi_orig: Optional[torch.Tensor] = None,
    told_u_orig: Optional[torch.Tensor] = None,
    prev_yt_orig: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> CompactedB3RolloutState:
    """Expand `1x` handoff state into the exact sparse-compacted `2*B + K` Best-of-3 rollout state.

    - When `ora_eligible_u.any() == False` (`K == 0`): allocates ONLY `2*B` rows (`Student` + `OmniPlan`)
      and leaves `batch_ora = None` (instant `-33.3%` rollout compute & VRAM, `0` Oracle calls!).
    - When `0 < K < B`: allocates ONLY `2*B + K` rollout rows AND a `K`-unit `batch_ora` sub-batch
      so `WCL-Oracle` linearizes, predicts, and solves QPs ONLY on the `K` eligible units!
    - When `K == B`: allocates `3*B` rows in contiguous block layout `[S, O, Ora]` (zero-copy branch views).
    """
    sim_dev = batch_orig.device
    dev = ora_eligible_u.device if device is None else torch.device(device)
    comp = SparseB3BranchCompactor.from_eligibility(ora_eligible_u, device=dev, sim_device=sim_dev)

    batch_c = batch_orig.select_units(comp.expand_idx_sim)
    state_c = state_orig.select_units(comp.expand_idx_sim)
    obs_tr_c = expand_obs_tracker_by_index(obs_tr_orig, comp.expand_idx)
    prior_c = prior_orig.index_select(0, comp.expand_idx.to(prior_orig.device)) if prior_orig is not None else None
    gpm_c = expand_prior_disclosure_mask_by_index(gen_prior_mask_orig, comp.expand_idx)
    gauge_c = gauge_orig.select_units(comp.expand_idx) if gauge_orig is not None else None
    outer_pi_c = (
        outer_pi_orig.index_select(0, comp.expand_idx.to(outer_pi_orig.device))
        if outer_pi_orig is not None else None
    )
    told_c = told_u_orig.index_select(0, comp.expand_idx.to(told_u_orig.device)) if told_u_orig is not None else None
    prev_yt_c = (
        prev_yt_orig.index_select(0, comp.expand_idx.to(prev_yt_orig.device)).detach().clone()
        if prev_yt_orig is not None else None
    )

    if comp.has_oracle:
        ora_u_sim = comp.ora_elig_units.to(sim_dev)
        batch_ora = batch_orig if comp.is_full_oracle else batch_orig.select_units(ora_u_sim)
        outer_pi_ora = (
            (outer_pi_orig if comp.is_full_oracle else outer_pi_orig.index_select(0, comp.ora_elig_units.to(outer_pi_orig.device)))
            if outer_pi_orig is not None else None
        )
    else:
        batch_ora = None
        outer_pi_ora = None

    return CompactedB3RolloutState(
        compactor=comp,
        batch=batch_c,
        state=state_c,
        obs_tr=obs_tr_c,
        prior=prior_c,
        gen_prior_mask=gpm_c,
        gauge=gauge_c,
        outer_pi=outer_pi_c,
        told_u=told_c,
        prev_yt=prev_yt_c,
        batch_ora=batch_ora,
        outer_pi_ora=outer_pi_ora,
    )


@dataclass(frozen=True)
class CompactedB3Outcomes:
    """Scattered Best-of-3 outcomes with exact `BestOf3RolloutSelection` + compacted row indices."""

    selection: BestOf3RolloutSelection
    keep_comp_rows: torch.Tensor   # (B_out,) long indices into `0..B_comp-1`
    keep_units: torch.Tensor       # (B_out,) long indices into `0..B-1`
    costs_stu: torch.Tensor        # (B, T) or (B,)
    costs_omni: torch.Tensor       # (B, T) or (B,)
    costs_ora: torch.Tensor        # (B, T) or (B,)
    safe_stu: torch.Tensor         # (B,) bool
    safe_omni: torch.Tensor        # (B,) bool
    safe_ora: torch.Tensor         # (B,) bool


def scatter_b3_outcomes(
    compactor: SparseB3BranchCompactor,
    *,
    costs_comp: torch.Tensor,
    trip_comp: torch.Tensor,
    quiet_mask: Optional[torch.Tensor] = None,
    dagger_eligible: Optional[torch.Tensor] = None,
    blind_mask: Optional[torch.Tensor] = None,
    ora_margin: float = 0.02,
    quiet_weight: float = 1.0,
    w_min: float = 0.15,
    w_max: float = 3.0,
    self_anchor: float = 0.15,
    dagger_mult: float = 0.50,
    dagger_delta_min: float = 0.05,
    eps_j: float = 0.05,
    use_omni: bool = True,
    alive_steps_comp: Optional[torch.Tensor] = None,
    all_trip_survival_tiebreak: bool = False,
    survival_margin_steps: int = 16,
    survival_min_steps: int = 32,
    survival_weight_cap: float = 0.25,
) -> CompactedB3Outcomes:
    """Scatter compacted `2*B + K` outcomes back into exact `compute_best_of_3_outcomes_and_weights` contract.

    Mathematically `0.000e+00` identical to running all `3*B` branches on every field of
    `BestOf3RolloutSelection` (`keep_rows`, `unit_w`, `winner`, all role masks, `delta_rel`, and all
    telemetry scalars).
    """
    if int(costs_comp.shape[0]) != compactor.b_comp:
        raise ValueError(f"Expected costs_comp dim 0 == {compactor.b_comp}, got {tuple(costs_comp.shape)}")
    if trip_comp.shape != (compactor.b_comp,):
        raise ValueError(f"Expected trip_comp shape ({compactor.b_comp},), got {tuple(trip_comp.shape)}")

    dev = costs_comp.device
    trip_b = trip_comp.to(device=dev, dtype=torch.bool)
    costs_stu = costs_comp[compactor.stu_slice]
    costs_omni = costs_comp[compactor.omni_slice]
    safe_stu = ~trip_b[compactor.stu_slice]
    safe_omni = ~trip_b[compactor.omni_slice]

    if compactor.has_oracle:
        costs_ora = compactor.scatter_oracle_branch_to_dense(costs_comp[compactor.ora_slice], fill_value=float(L_FAIL))
        safe_ora = compactor.scatter_oracle_branch_to_dense(~trip_b[compactor.ora_slice], fill_value=False)
    else:
        costs_ora = torch.full_like(costs_stu, float(L_FAIL))
        safe_ora = torch.zeros(compactor.b_tri, device=dev, dtype=torch.bool)

    alive_stu: Optional[torch.Tensor] = None
    alive_omni: Optional[torch.Tensor] = None
    alive_ora: Optional[torch.Tensor] = None
    if alive_steps_comp is not None:
        if alive_steps_comp.shape != (compactor.b_comp,):
            raise ValueError(f"Expected alive_steps_comp shape ({compactor.b_comp},), got {tuple(alive_steps_comp.shape)}")
        al_c = alive_steps_comp.to(device=dev, dtype=torch.long)
        alive_stu = al_c[compactor.stu_slice]
        alive_omni = al_c[compactor.omni_slice]
        if compactor.has_oracle:
            alive_ora = compactor.scatter_oracle_branch_to_dense(al_c[compactor.ora_slice], fill_value=0)
        else:
            alive_ora = torch.zeros(compactor.b_tri, device=dev, dtype=torch.long)

    sel = compute_best_of_3_outcomes_and_weights(
        costs_stu, safe_stu,
        costs_omni, safe_omni,
        costs_ora, safe_ora,
        quiet_mask=quiet_mask,
        ora_eligible=compactor.ora_eligible_u.to(dev),
        dagger_eligible=dagger_eligible,
        ora_margin=ora_margin,
        quiet_weight=quiet_weight,
        w_min=w_min,
        w_max=w_max,
        self_anchor=self_anchor,
        dagger_mult=dagger_mult,
        dagger_delta_min=dagger_delta_min,
        eps_j=eps_j,
        use_omni=use_omni,
        blind_mask=blind_mask,
        alive_steps_stu=alive_stu,
        alive_steps_omni=alive_omni,
        alive_steps_ora=alive_ora,
        all_trip_survival_tiebreak=all_trip_survival_tiebreak,
        survival_margin_steps=survival_margin_steps,
        survival_min_steps=survival_min_steps,
        survival_weight_cap=survival_weight_cap,
    )
    keep_comp_rows = compactor.map_dense_keep_rows_to_compacted(sel.keep_rows)
    keep_units = sel.keep_rows // 3
    return CompactedB3Outcomes(
        selection=sel,
        keep_comp_rows=keep_comp_rows,
        keep_units=keep_units,
        costs_stu=costs_stu,
        costs_omni=costs_omni,
        costs_ora=costs_ora,
        safe_stu=safe_stu,
        safe_omni=safe_omni,
        safe_ora=safe_ora,
    )


def pack_compacted_b3_trajectory(
    *,
    compactor: SparseB3BranchCompactor,
    keep_rows: torch.Tensor,
    unit_w: torch.Tensor,
    pre_steps: int,
    seq_buf: Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]],
    oracle_a_can: Union[torch.Tensor, Sequence[torch.Tensor]],
    action_mask: Union[torch.Tensor, Sequence[torch.Tensor]],
    alive_ctrl: Union[torch.Tensor, Sequence[torch.Tensor]],
    has_linear: torch.Tensor,
    dir_known: torch.Tensor,
    outer_pi_bm: torch.Tensor,
    aux_targets: Optional[Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]]] = None,
    aux_trusted_mask: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
    rma_targets: Optional[Mapping[str, Union[torch.Tensor, Sequence[torch.Tensor]]]] = None,
    plan_mask: Optional[torch.Tensor] = None,
    is_survival_win: Optional[torch.Tensor] = None,
    pin_cpu: bool = False,
) -> dict[str, Any]:
    """Gather kept Best-of-3 rows from compacted `2*B + K` buffers into exact `pack_tri_trajectory` schema."""
    g = lambda x, half=False: compactor.stack_and_gather_frames(  # noqa: E731
        x, keep_rows, pin_cpu=pin_cpu, to_half=half
    )
    traj: dict[str, Any] = {k: g(seq_buf[k]) for k in _SEQ_KEYS}
    traj.update({
        "pre_steps": int(pre_steps),
        "dir_known": g(dir_known),
        "outer_pi_bm": g(outer_pi_bm),
        "oracle_a_can": g(oracle_a_can),
        "action_mask": g(action_mask),
        "alive_ctrl": g(alive_ctrl),
        "has_linear": g(has_linear),
        "aux_targets": (
            {k: g(v, half=True) for k, v in aux_targets.items() if (isinstance(v, torch.Tensor) or len(v) > 0)}
            if aux_targets else {}
        ),
        "rma_targets": (
            {k: g(v, half=True) for k, v in rma_targets.items() if (isinstance(v, torch.Tensor) or len(v) > 0)}
            if rma_targets else {}
        ),
        "unit_w": _to_cpu_pinned(unit_w.to(dtype=torch.float32), pin_cpu),
        "regret_score": float(unit_w.float().mean().item()) if unit_w.numel() > 0 else 0.0,
    })
    if aux_trusted_mask is not None and (isinstance(aux_trusted_mask, torch.Tensor) or len(aux_trusted_mask) > 0):
        traj["aux_trusted_mask"] = g(aux_trusted_mask)
    if plan_mask is not None:
        traj["plan_mask"] = g(plan_mask)
    if is_survival_win is not None and bool(is_survival_win.any().item()):
        traj["is_survival_win"] = _to_cpu_pinned(is_survival_win.to(dtype=torch.bool), pin_cpu)
    return traj


# ==============================================================================
# 4. Pillar 3 — Cached Static-Hessian/Factorization DMC QP & Fast WCL-Oracle
# ==============================================================================
@dataclass
class CachedDMCSolverStats:
    """Instrumentation counters for WCL-Oracle QP solves & static-factorization cache hits."""

    oracle_steps_executed: int = 0
    oracle_steps_skipped_ineligible: int = 0
    oracle_steps_skipped_all_dead: int = 0
    qp_calls: int = 0
    qp_units_total: int = 0
    qp_units_solved: int = 0
    qp_units_skipped_dead: int = 0
    steady_factor_hits: int = 0
    steady_factor_misses: int = 0
    zone_gram_hits: int = 0
    zone_gram_misses: int = 0
    dyn_factor_hits: int = 0
    dyn_factor_misses: int = 0
    dyn_huber_fallback_rows: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "oracle_steps_executed": int(self.oracle_steps_executed),
            "oracle_steps_skipped_ineligible": int(self.oracle_steps_skipped_ineligible),
            "oracle_steps_skipped_all_dead": int(self.oracle_steps_skipped_all_dead),
            "qp_calls": int(self.qp_calls),
            "qp_units_total": int(self.qp_units_total),
            "qp_units_solved": int(self.qp_units_solved),
            "qp_units_skipped_dead": int(self.qp_units_skipped_dead),
            "steady_factor_hits": int(self.steady_factor_hits),
            "steady_factor_misses": int(self.steady_factor_misses),
            "zone_gram_hits": int(self.zone_gram_hits),
            "zone_gram_misses": int(self.zone_gram_misses),
            "dyn_factor_hits": int(self.dyn_factor_hits),
            "dyn_factor_misses": int(self.dyn_factor_misses),
            "dyn_huber_fallback_rows": int(self.dyn_huber_fallback_rows),
        }


@torch.no_grad()
def _factor_spd_batch(Hm: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Factorize batched SPD matrices matching `_spd_batch_fast` (LU for n<=32, Cholesky for n>32)."""
    n_var = int(Hm.shape[-1])
    dev, dt = Hm.device, Hm.dtype
    if n_var == 0:
        return Hm.new_empty(Hm.shape), None, torch.zeros(Hm.shape[0], dtype=torch.int32, device=dev)
    if n_var <= 32:
        lu, piv, info = torch.linalg.lu_factor_ex(Hm)
        return lu, piv, info
    L, info = torch.linalg.cholesky_ex(Hm)
    return L, None, info


@torch.no_grad()
def _solve_from_factor_batch(
    Hm: torch.Tensor,
    fac: torch.Tensor,
    piv: Optional[torch.Tensor],
    info: torch.Tensor,
    gm: torch.Tensor,
) -> torch.Tensor:
    """Solve `Hm @ x = gm` from cached LU/Cholesky factors with exact `_spd_batch_fast` fallback."""
    n_var = int(Hm.shape[-1])
    if n_var == 0:
        return gm.new_zeros(gm.shape)
    rhs = gm.unsqueeze(-1)
    if piv is not None:
        X0 = torch.linalg.lu_solve(fac, piv, rhs).squeeze(-1)
    else:
        X0 = torch.cholesky_solve(rhs, fac).squeeze(-1)
    bad = (info != 0) | (~torch.isfinite(X0).all(dim=-1))
    if bool(bad.any().item()):
        idx_b = bad.nonzero().flatten()
        Hb = Hm[idx_b].double()
        gb = gm[idx_b].double().unsqueeze(-1)
        reg = 1e-8 * Hb.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1).clamp_min(1.0)
        eye = torch.eye(n_var, dtype=torch.float64, device=Hm.device)[None, :, :]
        Xb = torch.linalg.solve_ex(Hb + reg[:, None, None] * eye, gb)[0].squeeze(-1)
        X0 = X0.clone()
        X0[idx_b] = Xb.to(Hm.dtype)
    return X0.nan_to_num(0.0, 0.0, 0.0)


class _SolverFactorCache:
    """Per-row lazy factorization & static Gram cache attached to one `DMCSolver` instance."""

    def __init__(self, slv: DMCSolver) -> None:
        self.b_root = int(slv.B)
        self.ncv = int(slv.ncv)
        self.nmv = int(slv.nmv)
        self.n_var = int(slv.M * slv.nmv)
        self.device = slv.device
        self.dt_q = torch.float32 if slv._use_cuda_f32_gemm else torch.float64

        # Steady-state layer cache (always FP64, size nmv x nmv)
        self.s_valid = torch.zeros(self.b_root, dtype=torch.bool, device=self.device)
        self.s_sig_trk: Optional[torch.Tensor] = None
        self.s_sig_zon: Optional[torch.Tensor] = None
        self.s_sig_pri: Optional[torch.Tensor] = None
        self.s_sig_m64: Optional[torch.Tensor] = None
        self.s_H0: Optional[torch.Tensor] = None
        self.s_fac: Optional[torch.Tensor] = None
        self.s_piv: Optional[torch.Tensor] = None
        self.s_info: Optional[torch.Tensor] = None

        # Static zone Gram cache (depends only on zon, zwr, and slv._Az_X)
        self.z_valid = torch.zeros(self.b_root, dtype=torch.bool, device=self.device)
        self.z_sig_zon: Optional[torch.Tensor] = None
        self.z_Az: Optional[torch.Tensor] = None
        self.z_H_sc: Optional[torch.Tensor] = None
        self.z_wz_grid: Optional[torch.Tensor] = None
        self.z_zon_flat: Optional[torch.Tensor] = None
        self.z_hz_thresh: Optional[torch.Tensor] = None

        # Dynamic QP static Hessian + factorization cache (exact whenever |err_free| <= huber_delta)
        self.d_valid = torch.zeros(self.b_root, dtype=torch.bool, device=self.device)
        self.d_sig_trk: Optional[torch.Tensor] = None
        self.d_sig_zon: Optional[torch.Tensor] = None
        self.d_sig_pri: Optional[torch.Tensor] = None
        self.d_sig_m64: Optional[torch.Tensor] = None
        self.d_H_track: Optional[torch.Tensor] = None
        self.d_H: Optional[torch.Tensor] = None
        self.d_fac: Optional[torch.Tensor] = None
        self.d_piv: Optional[torch.Tensor] = None
        self.d_info: Optional[torch.Tensor] = None
        # Cached tracked-CV compacted A_X^T view/copy (avoids multi-MB index_select(2, trk_c_idx) per tick!)
        self.ax_trk_sig: Optional[torch.Tensor] = None
        self.ax_trk_idx: Optional[torch.Tensor] = None
        self.ax_trk_all: bool = False
        self.ax_trk_T: Optional[torch.Tensor] = None  # (B_root, n_var, P * n_trk_c)

    def invalidate_all(self) -> None:
        self.s_valid.zero_()
        self.z_valid.zero_()
        self.d_valid.zero_()
        self.ax_trk_sig = None
        self.ax_trk_T = None

    def invalidate_rows(self, loc_idx: torch.Tensor) -> None:
        ix = loc_idx.to(device=self.device, dtype=torch.long).reshape(-1)
        if ix.numel() > 0:
            self.s_valid[ix] = False
            self.z_valid[ix] = False
            self.d_valid[ix] = False
            self.ax_trk_sig = None
            self.ax_trk_T = None


@torch.no_grad()
def solve_dmc_cached(
    slv: DMCSolver,
    y_free: torch.Tensor,
    *,
    y_target: torch.Tensor,
    cv_is_tracked: torch.Tensor,
    cv_is_zone: torch.Tensor,
    cv_priority: torch.Tensor,
    cv_mask: torch.Tensor,
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
    u_lo_rel: torch.Tensor,
    u_hi_rel: torch.Tensor,
    mv_mask: torch.Tensor,
    slew_scale: Any = 1.0,
    full_plan: bool = False,
    cache: Optional[_SolverFactorCache] = None,
    root_rows: Optional[torch.Tensor] = None,
    stats: Optional[CachedDMCSolverStats] = None,
) -> torch.Tensor:
    """Zero-math-change cached-Hessian/factorization upgrade of `_fast_dmc_solve`.

    Reuses per-row cached:
      1. Steady-state target Hessian `H0_s` + LU/Cholesky factors across ticks when `(trk, zon, pri, mv_mask)` hold.
      2. Zone constraint matrix `Az` + zone Gram `Az^T @ Az` across ticks when `zon` holds.
      3. Dynamic tracking Hessian `H_track_0`, full SPD Hessian `H_0`, and LU/Cholesky factors on every
         row where `|err_free| <= huber_delta` (no Huber IRLS downweighting), computing `g_track` via
         memory-light `A_X^T @ (wt^2 * err_free)` without materializing `(B, P*C, n_var)` `A_w`!
    """
    if slv.dtype == torch.float64 or slv.rate_constraint_mode != "box_approx":
        return slv.solve(
            y_free,
            y_target=y_target,
            cv_is_tracked=cv_is_tracked,
            cv_is_zone=cv_is_zone,
            cv_priority=cv_priority,
            cv_mask=cv_mask,
            z_lo=z_lo,
            z_hi=z_hi,
            u_lo_rel=u_lo_rel,
            u_hi_rel=u_hi_rel,
            mv_mask=mv_mask,
            slew_scale=slew_scale,
            full_plan=full_plan,
        )

    B, P, ncv = y_free.shape
    dev = slv.device
    dt = torch.float64
    if P != slv.P:
        y_free = (
            y_free[:, : slv.P]
            if P > slv.P
            else torch.cat((y_free, y_free[:, -1:].expand(B, slv.P - P, ncv)), dim=1)
        )
    m64 = mv_mask.to(dev, dt)
    trk = (cv_is_tracked.to(dev) > 0.5) & (cv_mask.to(dev) > 0.5)
    zon = (cv_is_zone.to(dev) > 0.5) & (cv_mask.to(dev) > 0.5)
    pri64 = cv_priority.to(dev, dt)
    zwr = slv.zone_weight_ratio.to(dev, dt).clamp_min(1e-6)

    use_cache = cache is not None
    if use_cache:
        assert cache is not None
        rows = (
            torch.arange(B, device=dev, dtype=torch.long)
            if root_rows is None
            else root_rows.to(device=dev, dtype=torch.long)
        )
        is_full_root = (root_rows is None) and (B == cache.b_root)
    else:
        rows = torch.arange(B, device=dev, dtype=torch.long)
        is_full_root = False

    # 1. Steady-state target optimization layer (strictly FP64; caches H0_s + LU/Cholesky!)
    half_span = 0.5 * (z_hi.to(dev, dt) - z_lo.to(dev, dt)).clamp_min(0.0)
    backoff = torch.minimum(torch.full_like(half_span, slv.zone_backoff) / zwr, 0.2 * half_span) * zon.to(dt)
    zlo_b = torch.where(z_lo.to(dev, dt) > -1e5, z_lo.to(dev, dt) + backoff, z_lo.to(dev, dt))
    zhi_b = torch.where(z_hi.to(dev, dt) < 1e5, z_hi.to(dev, dt) - backoff, z_hi.to(dev, dt))

    if slv.use_steady_layer:
        G = slv._G_ss.to(dt) * m64[:, None, :]
        if slv._has_var_horizon and slv._horizon_vec is not None:
            ar_b = torch.arange(B, device=dev, dtype=torch.long)
            ie = (slv._horizon_vec - 1).clamp(0, max(0, y_free.shape[1] - 1))
            ip = (slv._horizon_vec - 2).clamp(0, max(0, y_free.shape[1] - 1))
            yf_e, yf_p = y_free[ar_b, ie].to(dt), y_free[ar_b, ip].to(dt)
            has_p = (slv._horizon_vec >= 2)[:, None] & (y_free.shape[1] >= 2)
            y_ss_free = torch.where(slv.integ, torch.where(has_p, yf_e - yf_p, torch.zeros_like(yf_e)), yf_e)
        else:
            y_ss_free = torch.where(
                slv.integ,
                (y_free[:, -1] - y_free[:, -2]).to(dt) if y_free.shape[1] >= 2 else torch.zeros(B, ncv, dtype=dt, device=dev),
                y_free[:, -1].to(dt),
            )
        y_ss_want = torch.where(slv.integ, torch.zeros_like(y_ss_free), y_target.to(dev, dt))
        w_trk_s = torch.sqrt(pri64.clamp_min(0.0)) * trk.to(dt)
        w_trk_s = torch.where(slv.integ & trk, w_trk_s * 50.0, w_trk_s)
        w_trk_s = torch.where(slv.integ & zon, math.sqrt(slv.zone_weight) * zwr * 50.0, w_trk_s)
        w_zon_s = math.sqrt(slv.zone_weight) * zwr * zon.to(dt)
        J_s = w_trk_s[:, :, None] * G
        e_s = w_trk_s * (y_ss_want - y_ss_free)
        g0_s = (J_s.transpose(1, 2) @ e_s.unsqueeze(-1)).squeeze(-1)

        if use_cache:
            assert cache is not None
            if cache.s_H0 is None:
                hit_s = torch.zeros(B, dtype=torch.bool, device=dev)
            else:
                assert cache.s_sig_trk is not None and cache.s_sig_zon is not None
                assert cache.s_sig_pri is not None and cache.s_sig_m64 is not None
                if is_full_root:
                    hit_s = (
                        cache.s_valid
                        & (cache.s_sig_trk == trk).all(dim=1)
                        & (cache.s_sig_zon == zon).all(dim=1)
                        & (cache.s_sig_pri == pri64).all(dim=1)
                        & (cache.s_sig_m64 == m64).all(dim=1)
                    )
                else:
                    hit_s = (
                        cache.s_valid.index_select(0, rows)
                        & (cache.s_sig_trk.index_select(0, rows) == trk).all(dim=1)
                        & (cache.s_sig_zon.index_select(0, rows) == zon).all(dim=1)
                        & (cache.s_sig_pri.index_select(0, rows) == pri64).all(dim=1)
                        & (cache.s_sig_m64.index_select(0, rows) == m64).all(dim=1)
                    )
            if bool(hit_s.all().item()):
                if stats is not None:
                    stats.steady_factor_hits += B
                assert cache.s_H0 is not None and cache.s_fac is not None and cache.s_info is not None
                H0_s = cache.s_H0 if is_full_root else cache.s_H0.index_select(0, rows)
                fac_s = cache.s_fac if is_full_root else cache.s_fac.index_select(0, rows)
                piv_s = (
                    (cache.s_piv if is_full_root else cache.s_piv.index_select(0, rows))
                    if cache.s_piv is not None else None
                )
                info_s = cache.s_info if is_full_root else cache.s_info.index_select(0, rows)
            else:
                n_hit = int(hit_s.sum().item())
                if stats is not None:
                    stats.steady_factor_hits += n_hit
                    stats.steady_factor_misses += (B - n_hit)
                miss_loc = (~hit_s).nonzero(as_tuple=False).flatten()
                J_sm = J_s.index_select(0, miss_loc)
                m_sm = m64.index_select(0, miss_loc)
                H0_sm = J_sm.transpose(1, 2) @ J_sm
                diag_sc = H0_sm.diagonal(dim1=1, dim2=2).amax(-1).clamp_min(1.0)
                H0_sm = H0_sm + torch.diag_embed(1.0 - m_sm + 1e-6 * diag_sc[:, None])
                fac_sm, piv_sm, info_sm = _factor_spd_batch(H0_sm)
                if cache.s_H0 is None:
                    nmv_c = int(slv.nmv)
                    cache.s_sig_trk = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.s_sig_zon = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.s_sig_pri = torch.zeros((cache.b_root, ncv), dtype=dt, device=dev)
                    cache.s_sig_m64 = torch.zeros((cache.b_root, nmv_c), dtype=dt, device=dev)
                    cache.s_H0 = torch.zeros((cache.b_root, nmv_c, nmv_c), dtype=dt, device=dev)
                    cache.s_fac = torch.zeros_like(cache.s_H0)
                    cache.s_piv = torch.zeros((cache.b_root, nmv_c), dtype=piv_sm.dtype, device=dev) if piv_sm is not None else None
                    cache.s_info = torch.zeros((cache.b_root,), dtype=info_sm.dtype, device=dev)
                dst_r = rows.index_select(0, miss_loc)
                assert cache.s_sig_trk is not None and cache.s_sig_zon is not None
                assert cache.s_sig_pri is not None and cache.s_sig_m64 is not None
                assert cache.s_fac is not None and cache.s_info is not None
                cache.s_sig_trk.index_copy_(0, dst_r, trk.index_select(0, miss_loc))
                cache.s_sig_zon.index_copy_(0, dst_r, zon.index_select(0, miss_loc))
                cache.s_sig_pri.index_copy_(0, dst_r, pri64.index_select(0, miss_loc))
                cache.s_sig_m64.index_copy_(0, dst_r, m_sm)
                cache.s_H0.index_copy_(0, dst_r, H0_sm)
                cache.s_fac.index_copy_(0, dst_r, fac_sm)
                if cache.s_piv is not None and piv_sm is not None:
                    cache.s_piv.index_copy_(0, dst_r, piv_sm)
                cache.s_info.index_copy_(0, dst_r, info_sm)
                cache.s_valid[dst_r] = True
                H0_s = cache.s_H0 if is_full_root else cache.s_H0.index_select(0, rows)
                fac_s = cache.s_fac if is_full_root else cache.s_fac.index_select(0, rows)
                piv_s = (
                    (cache.s_piv if is_full_root else cache.s_piv.index_select(0, rows))
                    if cache.s_piv is not None else None
                )
                info_s = cache.s_info if is_full_root else cache.s_info.index_select(0, rows)
            x_s = _solve_from_factor_batch(H0_s, fac_s, piv_s, info_s, g0_s)
        else:
            H0_s = J_s.transpose(1, 2) @ J_s
            diag_sc = H0_s.diagonal(dim1=1, dim2=2).amax(-1).clamp_min(1.0)
            H0_s = H0_s + torch.diag_embed(1.0 - m64 + 1e-6 * diag_sc[:, None])
            x_s = _spd_batch_fast(H0_s, g0_s)

        lo_s = torch.minimum(u_lo_rel.to(dev, dt) * m64, u_hi_rel.to(dev, dt) * m64)
        hi_s = torch.maximum(u_lo_rel.to(dev, dt) * m64, u_hi_rel.to(dev, dt) * m64)
        y_ss = y_ss_free + (G @ x_s.unsqueeze(-1)).squeeze(-1)
        zon_sr = zon & (~slv.integ)
        need_s = ((x_s < lo_s - 1e-7) | (x_s > hi_s + 1e-7)).any(-1) | (
            ((y_ss < zlo_b - 1e-7) | (y_ss > zhi_b + 1e-7)) & zon_sr
        ).any(-1)
        if bool(need_s.any().item()):
            idx_s = need_s.nonzero().flatten()
            mov_s = (m64[idx_s] > 0.5) & ((hi_s[idx_s] - lo_s[idx_s]) > 1e-12)
            has_zs = bool(zon_sr[idx_s].any().item())
            if has_zs:
                wzn = w_zon_s[idx_s]
                Az_s = wzn[:, :, None] * G[idx_s]
                zl_s = (zlo_b[idx_s] - y_ss_free[idx_s]) * wzn
                zh_s = (zhi_b[idx_s] - y_ss_free[idx_s]) * wzn
                zf_s = zon_sr[idx_s]
            else:
                Az_s = zl_s = zh_s = zf_s = None
            xc_s = _pdas_box_huber_solve(
                H0_s[idx_s], g0_s[idx_s], lo_s[idx_s], hi_s[idx_s], mov_s, x_s[idx_s],
                Azn=Az_s, zln=zl_s, zhn=zh_s, zfn=zf_s, huber_delta=0.0, max_iters=12, tol=1e-6,
            )
            x_c = torch.minimum(torch.maximum(x_s, lo_s), hi_s).index_copy(0, idx_s, xc_s)
            y_reach = y_ss_free + (G @ x_c.unsqueeze(-1)).squeeze(-1)
            constrained = need_s[:, None]
            tgt_eff = torch.where(constrained & trk & (~slv.integ), y_reach, y_target.to(dev, dt))
            zlo_eff = torch.where(constrained & zon_sr, torch.minimum(zlo_b, y_reach), zlo_b)
            zhi_eff = torch.where(constrained & zon_sr, torch.maximum(zhi_b, y_reach), zhi_b)
        else:
            tgt_eff, zlo_eff, zhi_eff = y_target.to(dev, dt), zlo_b, zhi_b
    else:
        tgt_eff, zlo_eff, zhi_eff = y_target.to(dev, dt), zlo_b, zhi_b

    # 2. Dynamic QP assembly with static zone-Gram + static Hessian/Cholesky reuse!
    dt_q = torch.float32 if slv._use_cuda_f32_gemm else torch.float64
    w_y = torch.sqrt(pri64.to(dt_q).clamp_min(0.0)) * trk.to(dt_q)
    err_free = tgt_eff.to(dt_q)[:, None, :] - y_free.to(dev, dt_q)
    trk_active = trk[:, None, :] if slv._p_mask is None else (trk[:, None, :] & (slv._p_mask > 0.5)[:, :, None])
    if slv.huber_delta > 0.0:
        ae = err_free.abs()
        # Only active tracked CVs (where w_y > 0 and p_mask > 0) can trigger Huber reweighting!
        # Zone/unmasked CVs have w_y == 0 and must NEVER falsely invalidate the static Hessian cache.
        no_huber_u = (~((ae > slv.huber_delta) & trk_active)).all(dim=(1, 2))
    else:
        ae = None
        no_huber_u = torch.ones(B, dtype=torch.bool, device=dev)

    n_var = slv.M * slv.nmv
    A_X_q = slv._A_X_f32 if (dt_q == torch.float32 and slv._A_X_f32 is not None) else slv._A_X.to(dt_q)
    m_q = m64.to(dt_q)
    # Compact across tracked CVs when zone/inactive CVs dominate, caching compacted A_X^T across ticks!
    trk_any_c = trk.any(dim=0)
    if use_cache and is_full_root:
        assert cache is not None
        if cache.ax_trk_sig is not None and torch.equal(cache.ax_trk_sig, trk_any_c):
            trk_c_idx = cache.ax_trk_idx
            n_trk_c = ncv if trk_c_idx is None else int(trk_c_idx.numel())
            A_X_trk_T = cache.ax_trk_T
            A_X_trk = None
        else:
            all_c_tracked = bool(trk_any_c.all().item())
            trk_c_idx = None if all_c_tracked else trk_any_c.nonzero(as_tuple=False).flatten()
            n_trk_c = ncv if trk_c_idx is None else int(trk_c_idx.numel())
            ax_sub = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
            A_X_trk_T = ax_sub.reshape(B, slv.P * n_trk_c, n_var).transpose(1, 2).contiguous() if n_trk_c > 0 else None
            cache.ax_trk_sig = trk_any_c.clone()
            cache.ax_trk_idx = trk_c_idx
            cache.ax_trk_all = all_c_tracked
            cache.ax_trk_T = A_X_trk_T
            A_X_trk = ax_sub
    else:
        all_c_tracked = bool(trk_any_c.all().item())
        trk_c_idx = None if all_c_tracked else trk_any_c.nonzero(as_tuple=False).flatten()
        n_trk_c = ncv if trk_c_idx is None else int(trk_c_idx.numel())
        A_X_trk = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
        A_X_trk_T = None

    # 2a. Cached zone constraint matrix `Az` and zone Gram `H_z_sc = Az^T @ Az`
    has_zone = bool(zon.any().item())
    H_z_sc: Optional[torch.Tensor] = None
    if has_zone:
        zwr_q = zwr.to(dt_q)
        if slv._has_var_horizon and slv._zl_idx_b is not None and slv._zdt_sqrt_b is not None and slv._zl_valid_b is not None:
            ar_b = torch.arange(B, device=dev, dtype=torch.long)[:, None]
            yz_free = y_free[ar_b, slv._zl_idx_b, :].to(dt_q)
            nz_use = slv._nz
        else:
            yz_free = y_free[:, [t - 1 for t in slv.ZL], :].to(dt_q)
            nz_use = len(slv.ZL)

        if use_cache:
            assert cache is not None
            if cache.z_Az is None:
                hit_z = torch.zeros(B, dtype=torch.bool, device=dev)
            else:
                assert cache.z_sig_zon is not None
                if is_full_root:
                    hit_z = cache.z_valid & (cache.z_sig_zon == zon).all(dim=1)
                else:
                    hit_z = cache.z_valid.index_select(0, rows) & (cache.z_sig_zon.index_select(0, rows) == zon).all(dim=1)
            if bool(hit_z.all().item()):
                if stats is not None:
                    stats.zone_gram_hits += B
                assert cache.z_Az is not None and cache.z_H_sc is not None
                assert cache.z_wz_grid is not None and cache.z_zon_flat is not None and cache.z_hz_thresh is not None
                Az = cache.z_Az if is_full_root else cache.z_Az.index_select(0, rows)
                H_z_sc = cache.z_H_sc if is_full_root else cache.z_H_sc.index_select(0, rows)
                wz_grid = cache.z_wz_grid if is_full_root else cache.z_wz_grid.index_select(0, rows)
                zon_flat = cache.z_zon_flat if is_full_root else cache.z_zon_flat.index_select(0, rows)
                hz_thresh = cache.z_hz_thresh if is_full_root else cache.z_hz_thresh.index_select(0, rows)
            else:
                n_hz = int(hit_z.sum().item())
                if stats is not None:
                    stats.zone_gram_hits += n_hz
                    stats.zone_gram_misses += (B - n_hz)
                miss_z = (~hit_z).nonzero(as_tuple=False).flatten()
                b_mz = int(miss_z.numel())
                zon_m = zon.index_select(0, miss_z)
                zwr_m = zwr_q.index_select(0, miss_z)
                if slv._has_var_horizon and slv._zdt_sqrt_b is not None and slv._zl_valid_b is not None:
                    zdt_m = slv._zdt_sqrt_b.index_select(0, miss_z).to(dt_q)
                    wz_m = math.sqrt(slv.zone_weight) * zdt_m[:, :, None] * (zwr_m * zon_m.to(dt_q))[:, None, :]
                    zf_m = (zon_m[:, None, :] & slv._zl_valid_b.index_select(0, miss_z)[:, :, None]).reshape(b_mz, -1)
                    hz_m = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_m)[:, :, None].expand(b_mz, nz_use, ncv).reshape(b_mz, -1)
                else:
                    zdt_s = slv._ZDT_sqrt.to(dt_q)
                    wz_m = math.sqrt(slv.zone_weight) * zdt_s[None, :, None] * (zwr_m * zon_m.to(dt_q))[:, None, :]
                    zf_m = zon_m[:, None, :].expand(b_mz, nz_use, ncv).reshape(b_mz, -1)
                    hz_m = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[None, :, None].expand(b_mz, nz_use, ncv).reshape(b_mz, -1)
                Az_X_q = slv._Az_X_f32 if (dt_q == torch.float32 and slv._Az_X_f32 is not None) else slv._Az_X.to(dt_q)
                Az_m = (Az_X_q.index_select(0, miss_z) * wz_m[:, :, :, None]).reshape(b_mz, nz_use * ncv, n_var)
                Hz_m = Az_m.transpose(1, 2) @ Az_m
                if cache.z_Az is None:
                    cache.z_sig_zon = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.z_Az = torch.zeros((cache.b_root, nz_use * ncv, n_var), dtype=dt_q, device=dev)
                    cache.z_H_sc = torch.zeros((cache.b_root, n_var, n_var), dtype=dt_q, device=dev)
                    cache.z_wz_grid = torch.zeros((cache.b_root, nz_use, ncv), dtype=dt_q, device=dev)
                    cache.z_zon_flat = torch.zeros((cache.b_root, nz_use * ncv), dtype=torch.bool, device=dev)
                    cache.z_hz_thresh = torch.zeros((cache.b_root, nz_use * ncv), dtype=dt_q, device=dev)
                dst_z = rows.index_select(0, miss_z)
                assert cache.z_sig_zon is not None and cache.z_H_sc is not None
                assert cache.z_wz_grid is not None and cache.z_zon_flat is not None and cache.z_hz_thresh is not None
                cache.z_sig_zon.index_copy_(0, dst_z, zon_m)
                cache.z_Az.index_copy_(0, dst_z, Az_m)
                cache.z_H_sc.index_copy_(0, dst_z, Hz_m)
                cache.z_wz_grid.index_copy_(0, dst_z, wz_m)
                cache.z_zon_flat.index_copy_(0, dst_z, zf_m)
                cache.z_hz_thresh.index_copy_(0, dst_z, hz_m)
                cache.z_valid[dst_z] = True
                Az = cache.z_Az if is_full_root else cache.z_Az.index_select(0, rows)
                H_z_sc = cache.z_H_sc if is_full_root else cache.z_H_sc.index_select(0, rows)
                wz_grid = cache.z_wz_grid if is_full_root else cache.z_wz_grid.index_select(0, rows)
                zon_flat = cache.z_zon_flat if is_full_root else cache.z_zon_flat.index_select(0, rows)
                hz_thresh = cache.z_hz_thresh if is_full_root else cache.z_hz_thresh.index_select(0, rows)
        else:
            if slv._has_var_horizon and slv._zdt_sqrt_b is not None and slv._zl_valid_b is not None:
                zdt_s = slv._zdt_sqrt_b.to(dt_q)
                wz_grid = math.sqrt(slv.zone_weight) * zdt_s[:, :, None] * (zwr_q * zon.to(dt_q))[:, None, :]
                zon_flat = (zon[:, None, :] & slv._zl_valid_b[:, :, None]).reshape(B, -1)
                hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[:, :, None].expand(B, nz_use, ncv).reshape(B, -1)
            else:
                zdt_s = slv._ZDT_sqrt.to(dt_q)
                wz_grid = math.sqrt(slv.zone_weight) * zdt_s[None, :, None] * (zwr_q * zon.to(dt_q))[:, None, :]
                zon_flat = zon[:, None, :].expand(B, nz_use, ncv).reshape(B, -1)
                hz_thresh = (slv.huber_delta * math.sqrt(slv.zone_weight) * zdt_s)[None, :, None].expand(B, nz_use, ncv).reshape(B, -1)
            Az_X_q = slv._Az_X_f32 if (dt_q == torch.float32 and slv._Az_X_f32 is not None) else slv._Az_X.to(dt_q)
            Az = (Az_X_q * wz_grid[:, :, :, None]).reshape(B, nz_use * ncv, n_var)
            H_z_sc = Az.transpose(1, 2) @ Az
        zlo_g = ((zlo_eff.to(dt_q)[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
        zhi_g = ((zhi_eff.to(dt_q)[:, None, :] - yz_free) * wz_grid).reshape(B, -1)
    else:
        Az = zlo_g = zhi_g = zon_flat = hz_thresh = None

    # Helper: assemble full SPD dynamic Hessian H from H_track + cached H_z_sc + move suppression
    Di_q = (slv._D_inv_f32 if (dt_q == torch.float32 and slv._D_inv_f32 is not None) else slv._D_inv.to(dt_q)).T[None, :, :]
    D_q = slv._D_f32 if (dt_q == torch.float32 and slv._D_f32 is not None) else slv._D.to(dt_q)

    def _assemble_full_H(H_trk_sub: torch.Tensor, loc_sub: Optional[torch.Tensor]) -> torch.Tensor:
        if loc_sub is None:
            b_s = B
            m_s = m_q
            h_sc = (H_trk_sub + 0.1 * H_z_sc) if (has_zone and H_z_sc is not None) else H_trk_sub
            p_term = (0.001 * slv._P_vec.to(dt_q)) if slv._P_vec is not None else (0.001 * slv.P)
            ms_term = slv._ms_vec.to(dt_q) if slv._ms_vec is not None else slv.move_suppression
        else:
            b_s = int(loc_sub.numel())
            m_s = m_q.index_select(0, loc_sub)
            h_sc = (
                (H_trk_sub + 0.1 * H_z_sc.index_select(0, loc_sub))
                if (has_zone and H_z_sc is not None) else H_trk_sub
            )
            p_term = (0.001 * slv._P_vec.index_select(0, loc_sub).to(dt_q)) if slv._P_vec is not None else (0.001 * slv.P)
            ms_term = slv._ms_vec.index_select(0, loc_sub).to(dt_q) if slv._ms_vec is not None else slv.move_suppression
        H_du_diag = ((Di_q @ h_sc) * Di_q).sum(dim=-1).clamp_min(0.0)
        mv_scale = H_du_diag.view(b_s, slv.M, slv.nmv).mean(dim=1).clamp_min(1e-4)
        sup_du = torch.where(m_s > 0.5, p_term + 0.02 * ms_term + (slv.lam_rel * ms_term) * mv_scale, torch.ones_like(mv_scale))
        return (
            H_trk_sub
            + D_q.T[None, :, :] @ (sup_du.repeat(1, slv.M)[:, :, None] * D_q[None, :, :])
            + torch.diag_embed((1.0 - m_s).repeat(1, slv.M))
        )

    # 2b. Fast path for static (no-Huber) rows using cached (H_0, LU_0/L_0) + tracked-CV compacted g_track!
    all_no_huber = bool(no_huber_u.all().item())
    any_no_huber = True if all_no_huber else bool(no_huber_u.any().item())
    err_trk = err_free if trk_c_idx is None else err_free.index_select(2, trk_c_idx)
    w_y_trk = w_y if trk_c_idx is None else w_y.index_select(1, trk_c_idx)
    if use_cache and any_no_huber:
        assert cache is not None
        wt0_trk = w_y_trk[:, None, :]
        if slv._p_mask is not None:
            wt0_trk = wt0_trk * slv._p_mask.to(dt_q)[:, :, None]
        else:
            wt0_trk = wt0_trk.expand(B, slv.P, n_trk_c)

        if all_no_huber:
            # 100% static rows: ZERO A_w allocation, ZERO A_w^T @ A_w on cache hits!
            if n_trk_c > 0:
                ew2 = ((wt0_trk * wt0_trk) * err_trk).reshape(B, slv.P * n_trk_c, 1)
                if A_X_trk_T is not None:
                    g_track = (A_X_trk_T @ ew2).squeeze(-1)
                else:
                    assert A_X_trk is not None
                    g_track = (A_X_trk.reshape(B, slv.P * n_trk_c, n_var).transpose(1, 2) @ ew2).squeeze(-1)
            else:
                g_track = torch.zeros((B, n_var), dtype=dt_q, device=dev)
            g = g_track * m_q.repeat(1, slv.M)

            if cache.d_H is None:
                hit_d = torch.zeros(B, dtype=torch.bool, device=dev)
            else:
                assert cache.d_sig_trk is not None and cache.d_sig_zon is not None
                assert cache.d_sig_pri is not None and cache.d_sig_m64 is not None
                if is_full_root:
                    hit_d = (
                        cache.d_valid
                        & (cache.d_sig_trk == trk).all(dim=1)
                        & (cache.d_sig_zon == zon).all(dim=1)
                        & (cache.d_sig_pri == pri64).all(dim=1)
                        & (cache.d_sig_m64 == m64).all(dim=1)
                    )
                else:
                    hit_d = (
                        cache.d_valid.index_select(0, rows)
                        & (cache.d_sig_trk.index_select(0, rows) == trk).all(dim=1)
                        & (cache.d_sig_zon.index_select(0, rows) == zon).all(dim=1)
                        & (cache.d_sig_pri.index_select(0, rows) == pri64).all(dim=1)
                        & (cache.d_sig_m64.index_select(0, rows) == m64).all(dim=1)
                    )
            if bool(hit_d.all().item()):
                if stats is not None:
                    stats.dyn_factor_hits += B
                assert cache.d_H is not None and cache.d_fac is not None and cache.d_info is not None
                H = cache.d_H if is_full_root else cache.d_H.index_select(0, rows)
                fac_d = cache.d_fac if is_full_root else cache.d_fac.index_select(0, rows)
                piv_d = (
                    (cache.d_piv if is_full_root else cache.d_piv.index_select(0, rows))
                    if cache.d_piv is not None else None
                )
                info_d = cache.d_info if is_full_root else cache.d_info.index_select(0, rows)
            else:
                n_hd = int(hit_d.sum().item())
                if stats is not None:
                    stats.dyn_factor_hits += n_hd
                    stats.dyn_factor_misses += (B - n_hd)
                miss_d = (~hit_d).nonzero(as_tuple=False).flatten()
                b_md = int(miss_d.numel())
                if n_trk_c > 0:
                    if A_X_trk is None:
                        A_X_trk = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
                    A_wm = (A_X_trk.index_select(0, miss_d) * wt0_trk.index_select(0, miss_d)[:, :, :, None]).reshape(b_md, slv.P * n_trk_c, n_var)
                    Ht_m = A_wm.transpose(1, 2) @ A_wm
                else:
                    Ht_m = torch.zeros((b_md, n_var, n_var), dtype=dt_q, device=dev)
                H_m = _assemble_full_H(Ht_m, miss_d)
                fac_m, piv_m, info_m = _factor_spd_batch(H_m)
                if cache.d_H is None:
                    cache.d_sig_trk = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.d_sig_zon = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.d_sig_pri = torch.zeros((cache.b_root, ncv), dtype=dt, device=dev)
                    cache.d_sig_m64 = torch.zeros((cache.b_root, int(slv.nmv)), dtype=dt, device=dev)
                    cache.d_H_track = torch.zeros((cache.b_root, n_var, n_var), dtype=dt_q, device=dev)
                    cache.d_H = torch.zeros((cache.b_root, n_var, n_var), dtype=dt_q, device=dev)
                    cache.d_fac = torch.zeros_like(cache.d_H)
                    cache.d_piv = torch.zeros((cache.b_root, n_var), dtype=piv_m.dtype, device=dev) if piv_m is not None else None
                    cache.d_info = torch.zeros((cache.b_root,), dtype=info_m.dtype, device=dev)
                dst_d = rows.index_select(0, miss_d)
                assert cache.d_sig_trk is not None and cache.d_sig_zon is not None
                assert cache.d_sig_pri is not None and cache.d_sig_m64 is not None
                assert cache.d_H_track is not None and cache.d_fac is not None and cache.d_info is not None
                cache.d_sig_trk.index_copy_(0, dst_d, trk.index_select(0, miss_d))
                cache.d_sig_zon.index_copy_(0, dst_d, zon.index_select(0, miss_d))
                cache.d_sig_pri.index_copy_(0, dst_d, pri64.index_select(0, miss_d))
                cache.d_sig_m64.index_copy_(0, dst_d, m64.index_select(0, miss_d))
                cache.d_H_track.index_copy_(0, dst_d, Ht_m)
                cache.d_H.index_copy_(0, dst_d, H_m)
                cache.d_fac.index_copy_(0, dst_d, fac_m)
                if cache.d_piv is not None and piv_m is not None:
                    cache.d_piv.index_copy_(0, dst_d, piv_m)
                cache.d_info.index_copy_(0, dst_d, info_m)
                cache.d_valid[dst_d] = True
                H = cache.d_H if is_full_root else cache.d_H.index_select(0, rows)
                fac_d = cache.d_fac if is_full_root else cache.d_fac.index_select(0, rows)
                piv_d = (
                    (cache.d_piv if is_full_root else cache.d_piv.index_select(0, rows))
                    if cache.d_piv is not None else None
                )
                info_d = cache.d_info if is_full_root else cache.d_info.index_select(0, rows)
            X = _solve_from_factor_batch(H, fac_d, piv_d, info_d, g)
        else:
            # Mixed batch: static rows hit cached (H_0, fac_0), Huber rows compute tracked-CV compacted Hessian
            assert ae is not None
            stat_loc = no_huber_u.nonzero(as_tuple=False).flatten()
            hub_loc = (~no_huber_u).nonzero(as_tuple=False).flatten()
            b_st, b_hb = int(stat_loc.numel()), int(hub_loc.numel())
            if stats is not None:
                stats.dyn_huber_fallback_rows += b_hb

            H = torch.empty((B, n_var, n_var), dtype=dt_q, device=dev)
            g = torch.empty((B, n_var), dtype=dt_q, device=dev)
            X = torch.empty((B, n_var), dtype=dt_q, device=dev)

            # Static subset
            rows_st = rows.index_select(0, stat_loc)
            wt_st = wt0_trk.index_select(0, stat_loc)
            if n_trk_c > 0:
                ew2_st = ((wt_st * wt_st) * err_trk.index_select(0, stat_loc)).reshape(b_st, slv.P * n_trk_c, 1)
                if A_X_trk_T is not None:
                    g_st = (A_X_trk_T.index_select(0, stat_loc) @ ew2_st).squeeze(-1) * m_q.index_select(0, stat_loc).repeat(1, slv.M)
                else:
                    assert A_X_trk is not None
                    g_st = (A_X_trk.index_select(0, stat_loc).reshape(b_st, slv.P * n_trk_c, n_var).transpose(1, 2) @ ew2_st).squeeze(-1) * m_q.index_select(0, stat_loc).repeat(1, slv.M)
            else:
                g_st = torch.zeros((b_st, n_var), dtype=dt_q, device=dev)
            if cache.d_H is None:
                hit_st = torch.zeros(b_st, dtype=torch.bool, device=dev)
            else:
                assert cache.d_sig_trk is not None and cache.d_sig_zon is not None
                assert cache.d_sig_pri is not None and cache.d_sig_m64 is not None
                hit_st = (
                    cache.d_valid.index_select(0, rows_st)
                    & (cache.d_sig_trk.index_select(0, rows_st) == trk.index_select(0, stat_loc)).all(dim=1)
                    & (cache.d_sig_zon.index_select(0, rows_st) == zon.index_select(0, stat_loc)).all(dim=1)
                    & (cache.d_sig_pri.index_select(0, rows_st) == pri64.index_select(0, stat_loc)).all(dim=1)
                    & (cache.d_sig_m64.index_select(0, rows_st) == m64.index_select(0, stat_loc)).all(dim=1)
                )
            n_hst = int(hit_st.sum().item())
            if stats is not None:
                stats.dyn_factor_hits += n_hst
                stats.dyn_factor_misses += (b_st - n_hst)
            if not bool(hit_st.all().item()):
                miss_st_sub = (~hit_st).nonzero(as_tuple=False).flatten()
                miss_glob_loc = stat_loc.index_select(0, miss_st_sub)
                b_ms = int(miss_glob_loc.numel())
                if n_trk_c > 0:
                    if A_X_trk is None:
                        A_X_trk = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
                    A_wm = (A_X_trk.index_select(0, miss_glob_loc) * wt0_trk.index_select(0, miss_glob_loc)[:, :, :, None]).reshape(b_ms, slv.P * n_trk_c, n_var)
                    Ht_m = A_wm.transpose(1, 2) @ A_wm
                else:
                    Ht_m = torch.zeros((b_ms, n_var, n_var), dtype=dt_q, device=dev)
                H_m = _assemble_full_H(Ht_m, miss_glob_loc)
                fac_m, piv_m, info_m = _factor_spd_batch(H_m)
                if cache.d_H is None:
                    cache.d_sig_trk = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.d_sig_zon = torch.zeros((cache.b_root, ncv), dtype=torch.bool, device=dev)
                    cache.d_sig_pri = torch.zeros((cache.b_root, ncv), dtype=dt, device=dev)
                    cache.d_sig_m64 = torch.zeros((cache.b_root, int(slv.nmv)), dtype=dt, device=dev)
                    cache.d_H_track = torch.zeros((cache.b_root, n_var, n_var), dtype=dt_q, device=dev)
                    cache.d_H = torch.zeros((cache.b_root, n_var, n_var), dtype=dt_q, device=dev)
                    cache.d_fac = torch.zeros_like(cache.d_H)
                    cache.d_piv = torch.zeros((cache.b_root, n_var), dtype=piv_m.dtype, device=dev) if piv_m is not None else None
                    cache.d_info = torch.zeros((cache.b_root,), dtype=info_m.dtype, device=dev)
                dst_ms = rows.index_select(0, miss_glob_loc)
                assert cache.d_sig_trk is not None and cache.d_sig_zon is not None
                assert cache.d_sig_pri is not None and cache.d_sig_m64 is not None
                assert cache.d_H_track is not None and cache.d_fac is not None and cache.d_info is not None
                cache.d_sig_trk.index_copy_(0, dst_ms, trk.index_select(0, miss_glob_loc))
                cache.d_sig_zon.index_copy_(0, dst_ms, zon.index_select(0, miss_glob_loc))
                cache.d_sig_pri.index_copy_(0, dst_ms, pri64.index_select(0, miss_glob_loc))
                cache.d_sig_m64.index_copy_(0, dst_ms, m64.index_select(0, miss_glob_loc))
                cache.d_H_track.index_copy_(0, dst_ms, Ht_m)
                cache.d_H.index_copy_(0, dst_ms, H_m)
                cache.d_fac.index_copy_(0, dst_ms, fac_m)
                if cache.d_piv is not None and piv_m is not None:
                    cache.d_piv.index_copy_(0, dst_ms, piv_m)
                cache.d_info.index_copy_(0, dst_ms, info_m)
                cache.d_valid[dst_ms] = True
            assert cache.d_H is not None and cache.d_fac is not None and cache.d_info is not None
            H_st = cache.d_H.index_select(0, rows_st)
            fac_st = cache.d_fac.index_select(0, rows_st)
            piv_st = cache.d_piv.index_select(0, rows_st) if cache.d_piv is not None else None
            info_st = cache.d_info.index_select(0, rows_st)
            X_st = _solve_from_factor_batch(H_st, fac_st, piv_st, info_st, g_st)
            H.index_copy_(0, stat_loc, H_st)
            g.index_copy_(0, stat_loc, g_st)
            X.index_copy_(0, stat_loc, X_st)

            # Huber-active subset (compacted strictly to tracked CVs!)
            if A_X_trk is None:
                A_X_trk = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
            ae_hb = err_trk.index_select(0, hub_loc).abs()
            h_wt_hb = torch.where(ae_hb > slv.huber_delta, torch.sqrt(slv.huber_delta / ae_hb.clamp_min(1e-6)), torch.ones_like(ae_hb))
            wt_hb = wt0_trk.index_select(0, hub_loc) * h_wt_hb
            A_wh = (A_X_trk.index_select(0, hub_loc) * wt_hb[:, :, :, None]).reshape(b_hb, slv.P * n_trk_c, n_var)
            E_wh = (wt_hb * err_trk.index_select(0, hub_loc)).reshape(b_hb, slv.P * n_trk_c, 1)
            Ht_hb = A_wh.transpose(1, 2) @ A_wh
            H_hb = _assemble_full_H(Ht_hb, hub_loc)
            g_hb = (A_wh.transpose(1, 2) @ E_wh).squeeze(-1) * m_q.index_select(0, hub_loc).repeat(1, slv.M)
            X_hb = _spd_batch_fast(H_hb, g_hb)
            H.index_copy_(0, hub_loc, H_hb)
            g.index_copy_(0, hub_loc, g_hb)
            X.index_copy_(0, hub_loc, X_hb)
    else:
        # All rows have active Huber reweighting (or caching disabled): still uses tracked-CV compaction + cached H_z_sc!
        if stats is not None and not all_no_huber:
            stats.dyn_huber_fallback_rows += B
        if n_trk_c > 0:
            if A_X_trk is None:
                A_X_trk = A_X_q if trk_c_idx is None else A_X_q.index_select(2, trk_c_idx)
            ae_trk = err_trk.abs()
            if slv.huber_delta > 0.0:
                h_wt = torch.where(ae_trk > slv.huber_delta, torch.sqrt(slv.huber_delta / ae_trk.clamp_min(1e-6)), torch.ones_like(ae_trk))
            else:
                h_wt = torch.ones_like(err_trk)
            wt_full = w_y_trk[:, None, :] * h_wt
            if slv._p_mask is not None:
                wt_full = wt_full * slv._p_mask.to(dt_q)[:, :, None]
            A_w = (A_X_trk * wt_full[:, :, :, None]).reshape(B, slv.P * n_trk_c, n_var)
            E_w = (wt_full * err_trk).reshape(B, slv.P * n_trk_c, 1)
            H_track = A_w.transpose(1, 2) @ A_w
            g = (A_w.transpose(1, 2) @ E_w).squeeze(-1) * m_q.repeat(1, slv.M)
        else:
            H_track = torch.zeros((B, n_var, n_var), dtype=dt_q, device=dev)
            g = torch.zeros((B, n_var), dtype=dt_q, device=dev)
        H = _assemble_full_H(H_track, None)
        X = _spd_batch_fast(H, g)

    # 3. Box + zone active-set Newton (PDAS) — identical to `_fast_dmc_solve`
    if isinstance(slew_scale, torch.Tensor):
        slew_v = slew_scale.to(dev, dt_q)
        slew_v = (
            slew_v.expand(B, slv.nmv)
            if slew_v.ndim == 0
            else (slew_v[:, None].expand(B, slv.nmv) if slew_v.ndim == 1 else slew_v)
        )
    else:
        slew_v = torch.full((B, slv.nmv), float(slew_scale), dtype=dt_q, device=dev)
    slew_v = slew_v.clamp_min(1e-9)
    steps_avail = (slv._MT_t.to(dt_q) + 1.0)[None, :, None] * slew_v[:, None, :]
    lo_m = torch.maximum(-steps_avail, torch.minimum(u_lo_rel.to(dev, dt_q)[:, None, :], steps_avail)) * m_q[:, None, :]
    hi_m = torch.minimum(steps_avail, torch.maximum(u_hi_rel.to(dev, dt_q)[:, None, :], -steps_avail)) * m_q[:, None, :]
    lo = torch.minimum(lo_m, hi_m).reshape(B, n_var)
    hi = torch.maximum(lo_m, hi_m).reshape(B, n_var)

    need = ((X < lo - 1e-6) | (X > hi + 1e-6)).any(-1)
    if has_zone and Az is not None and zlo_g is not None and zhi_g is not None and zon_flat is not None:
        pz = (Az @ X.unsqueeze(-1)).squeeze(-1)
        need = need | (((pz < zlo_g) | (pz > zhi_g)) & zon_flat).any(-1)

    if bool(need.any().item()):
        idx_n = need.nonzero().flatten()
        mov = (m_q[idx_n] > 0.5).repeat(1, slv.M) & ((hi[idx_n] - lo[idx_n]) > 1e-9)
        xc = _pdas_box_huber_solve(
            H[idx_n], g[idx_n], lo[idx_n], hi[idx_n], mov, X[idx_n],
            Azn=(Az[idx_n] if (has_zone and Az is not None) else None),
            zln=(zlo_g[idx_n] if (has_zone and zlo_g is not None) else None),
            zhn=(zhi_g[idx_n] if (has_zone and zhi_g is not None) else None),
            zfn=(zon_flat[idx_n] if (has_zone and zon_flat is not None) else None),
            hzn=(hz_thresh[idx_n] if (has_zone and hz_thresh is not None) else None),
            huber_delta=slv.huber_delta,
            max_iters=10,
            tol=(1e-4 if dt_q == torch.float32 else 1e-5),
        )
        X = X.clone()
        X[idx_n] = xc

    X_m = torch.minimum(torch.maximum(X, lo), hi).reshape(B, slv.M, slv.nmv).to(slv.dtype)
    return X_m if full_plan else X_m[:, 0]


class _CachedDMCSolverProxy:
    """Transparent drop-in proxy around `DMCSolver` or `_BlockDiagonalDMCSolver` with per-row factor cache."""

    def __init__(
        self,
        inner: Any,
        *,
        fast_pdas: bool = True,
        use_cache: bool = True,
        stats: Optional[CachedDMCSolverStats] = None,
        cache: Optional[_SolverFactorCache] = None,
        group_caches: Optional[list[_SolverFactorCache]] = None,
        root_rows: Optional[torch.Tensor] = None,
    ) -> None:
        self._inner = inner
        self._fast_pdas = bool(fast_pdas)
        self._use_cache = bool(use_cache)
        self._stats = stats
        self._root_rows = root_rows
        self._is_block = isinstance(inner, _BlockDiagonalDMCSolver)
        if not self._use_cache:
            self._cache = None
            self._group_caches = None
        elif self._is_block:
            self._cache = None
            self._group_caches = (
                group_caches
                if group_caches is not None
                else [_SolverFactorCache(g["slv"]) for g in inner._groups]
            )
        else:
            self._cache = cache if cache is not None else _SolverFactorCache(inner)
            self._group_caches = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def slice_rows(self, row_idx: torch.Tensor) -> "_CachedDMCSolverProxy":
        idx = row_idx.to(device=self._inner.device, dtype=torch.long).reshape(-1)
        next_root = idx if self._root_rows is None else self._root_rows.index_select(0, idx)
        return _CachedDMCSolverProxy(
            self._inner.slice_rows(idx),
            fast_pdas=self._fast_pdas,
            use_cache=self._use_cache,
            stats=self._stats,
            cache=self._cache,
            group_caches=self._group_caches,
            root_rows=next_root,
        )

    def invalidate_rows(self, loc_idx: torch.Tensor) -> None:
        if not self._use_cache:
            return
        idx = loc_idx.to(device=self._inner.device, dtype=torch.long).reshape(-1)
        if idx.numel() == 0:
            return
        if self._is_block and self._group_caches is not None:
            for g, gc in zip(self._inner._groups, self._group_caches):
                K = int(g["K"])
                sub_rows = (idx[:, None] * K + g["ar_k"][None, :]).reshape(-1)
                gc.invalidate_rows(sub_rows)
        elif self._cache is not None:
            self._cache.invalidate_rows(idx)

    @torch.no_grad()
    def solve(
        self,
        y_free: torch.Tensor,
        *,
        y_target: torch.Tensor,
        cv_is_tracked: torch.Tensor,
        cv_is_zone: torch.Tensor,
        cv_priority: torch.Tensor,
        cv_mask: torch.Tensor,
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
        u_lo_rel: torch.Tensor,
        u_hi_rel: torch.Tensor,
        mv_mask: torch.Tensor,
        slew_scale: Any = 1.0,
        full_plan: bool = False,
    ) -> torch.Tensor:
        if self._stats is not None:
            self._stats.qp_calls += 1
            self._stats.qp_units_solved += int(y_free.shape[0])
        if not self._fast_pdas:
            return self._inner.solve(
                y_free,
                y_target=y_target,
                cv_is_tracked=cv_is_tracked,
                cv_is_zone=cv_is_zone,
                cv_priority=cv_priority,
                cv_mask=cv_mask,
                z_lo=z_lo,
                z_hi=z_hi,
                u_lo_rel=u_lo_rel,
                u_hi_rel=u_hi_rel,
                mv_mask=mv_mask,
                slew_scale=slew_scale,
                full_plan=full_plan,
            )
        if not self._use_cache:
            if not self._is_block:
                return _fast_dmc_solve(
                    self._inner,
                    y_free,
                    y_target=y_target,
                    cv_is_tracked=cv_is_tracked,
                    cv_is_zone=cv_is_zone,
                    cv_priority=cv_priority,
                    cv_mask=cv_mask,
                    z_lo=z_lo,
                    z_hi=z_hi,
                    u_lo_rel=u_lo_rel,
                    u_hi_rel=u_hi_rel,
                    mv_mask=mv_mask,
                    slew_scale=slew_scale,
                    full_plan=full_plan,
                )
            return self._inner.solve(
                y_free,
                y_target=y_target,
                cv_is_tracked=cv_is_tracked,
                cv_is_zone=cv_is_zone,
                cv_priority=cv_priority,
                cv_mask=cv_mask,
                z_lo=z_lo,
                z_hi=z_hi,
                u_lo_rel=u_lo_rel,
                u_hi_rel=u_hi_rel,
                mv_mask=mv_mask,
                slew_scale=slew_scale,
                full_plan=full_plan,
            )
        if not self._is_block:
            return solve_dmc_cached(
                self._inner,
                y_free,
                y_target=y_target,
                cv_is_tracked=cv_is_tracked,
                cv_is_zone=cv_is_zone,
                cv_priority=cv_priority,
                cv_mask=cv_mask,
                z_lo=z_lo,
                z_hi=z_hi,
                u_lo_rel=u_lo_rel,
                u_hi_rel=u_hi_rel,
                mv_mask=mv_mask,
                slew_scale=slew_scale,
                full_plan=full_plan,
                cache=self._cache,
                root_rows=self._root_rows,
                stats=self._stats,
            )

        # Block-diagonal solver with per-group cached factorizations!
        blk: _BlockDiagonalDMCSolver = self._inner
        assert self._group_caches is not None
        B, P_in, _ = y_free.shape
        out_shape = (B, blk.M, blk.nmv) if full_plan else (B, blk.nmv)
        X_out = torch.zeros(out_shape, dtype=blk.dtype, device=blk.device)
        ss_is_tensor = isinstance(slew_scale, torch.Tensor)
        for g, gc in zip(blk._groups, self._group_caches):
            K, ck, mk = int(g["K"]), int(g["ck"]), int(g["mk"])
            cv_idx, mv_idx, mv_flat = g["cv_idx"], g["mv_idx"], g["mv_flat"]
            sub_rows = (
                None
                if self._root_rows is None
                else (self._root_rows[:, None] * K + g["ar_k"][None, :]).reshape(-1)
            )
            yf_g = y_free[:, :, cv_idx].permute(0, 2, 1, 3).reshape(B * K, P_in, ck)
            yt_g = y_target[:, cv_idx].reshape(B * K, ck)
            trk_g = cv_is_tracked[:, cv_idx].reshape(B * K, ck)
            zon_g = cv_is_zone[:, cv_idx].reshape(B * K, ck)
            pri_g = cv_priority[:, cv_idx].reshape(B * K, ck)
            cm_g = cv_mask[:, cv_idx].reshape(B * K, ck)
            zlo_g = z_lo[:, cv_idx].reshape(B * K, ck)
            zhi_g = z_hi[:, cv_idx].reshape(B * K, ck)
            ulo_g = u_lo_rel[:, mv_idx].reshape(B * K, mk)
            uhi_g = u_hi_rel[:, mv_idx].reshape(B * K, mk)
            mm_g = mv_mask[:, mv_idx].reshape(B * K, mk)
            ss_g = slew_scale[:, mv_idx].reshape(B * K, mk) if (ss_is_tensor and slew_scale.ndim == 2) else slew_scale
            X_g = solve_dmc_cached(
                g["slv"],
                yf_g,
                y_target=yt_g,
                cv_is_tracked=trk_g,
                cv_is_zone=zon_g,
                cv_priority=pri_g,
                cv_mask=cm_g,
                z_lo=zlo_g,
                z_hi=zhi_g,
                u_lo_rel=ulo_g,
                u_hi_rel=uhi_g,
                mv_mask=mm_g,
                slew_scale=ss_g,
                full_plan=full_plan,
                cache=gc,
                root_rows=sub_rows,
                stats=self._stats,
            )
            if full_plan:
                X_r = X_g.reshape(B, K, blk.M, mk).permute(0, 2, 1, 3).reshape(B, blk.M, K * mk)
                X_out.index_copy_(2, mv_flat, X_r.to(X_out.dtype))
            else:
                X_r = X_g.reshape(B, K * mk)
                X_out.index_copy_(1, mv_flat, X_r.to(X_out.dtype))
        return X_out


class CachedAdaptiveCausalOracleM2(AdaptiveCausalOracleM2):
    """Drop-in cached-Cholesky/LU subclass of `AdaptiveCausalOracleM2` (zero modification to `aio/m2_env.py`)."""

    def __init__(
        self,
        *args: Any,
        enable_factor_cache: bool = True,
        stats: Optional[CachedDMCSolverStats] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_factor_cache = bool(enable_factor_cache)
        self.fast_stats = stats if stats is not None else CachedDMCSolverStats()

    def _rebuild_solver_from_sr(
        self, batch: ProcessBatch, fz_use: Optional[ProcessBatch], state: SimState, k: int
    ) -> None:
        super()._rebuild_solver_from_sr(batch, fz_use, state, k)
        wrapped: list[tuple[torch.Tensor, Any]] = []
        for idx_g, slv_g in self._solvers:
            if isinstance(slv_g, _CachedDMCSolverProxy):
                wrapped.append((idx_g, slv_g))
            else:
                wrapped.append(
                    (
                        idx_g,
                        _CachedDMCSolverProxy(
                            slv_g,
                            fast_pdas=self.wired_closed_loop,
                            use_cache=self.enable_factor_cache,
                            stats=self.fast_stats,
                        ),
                    )
                )
        self._solvers = wrapped
        if self._solvers:
            self._solver = self._solvers[0][1]

    def _try_partial_solver_update(
        self, batch: ProcessBatch, state: SimState, idx_rel: torch.Tensor
    ) -> bool:
        if self._sr is None or not self._solvers or not self._bucket_free:
            return False
        sr = self._sr
        dev = batch.device
        rel_mask = torch.zeros(batch.n, dtype=torch.bool, device=dev)
        rel_mask[idx_rel.to(dev)] = True

        solver_hits: list[tuple[Any, Any, torch.Tensor, torch.Tensor]] = []
        for idx_g, slv_g in self._solvers:
            hit_g = rel_mask[idx_g]
            if not bool(hit_g.any().item()):
                continue
            loc_g = hit_g.nonzero().flatten()
            glob_g = idx_g[loc_g]
            inner_g = slv_g._inner if isinstance(slv_g, _CachedDMCSolverProxy) else slv_g
            if isinstance(inner_g, _BlockDiagonalDMCSolver) and not inner_g.can_update_rows(sr.S_pub[glob_g]):
                return False
            solver_hits.append((slv_g, inner_g, loc_g, glob_g))

        for slv_g, inner_g, loc_g, glob_g in solver_hits:
            P_g = int(inner_g.P)
            S_sub = sr.S_pub[glob_g, : P_g + 1]
            integ_sub = sr.integ[glob_g]
            zwr_sub = sr.zone_weight_ratio_pub[glob_g]
            if isinstance(inner_g, _BlockDiagonalDMCSolver):
                inner_g.update_rows(loc_g, S_sub, integ_sub, zwr_sub)
            else:
                _update_dmc_solver_rows(inner_g, loc_g, S_sub, integ_sub, zwr_sub)
            if isinstance(slv_g, _CachedDMCSolverProxy):
                slv_g.invalidate_rows(loc_g)

        from aio.dense_v3_train import _shift_step_response

        dt_y = state.yt.dtype
        integ_all = sr.integ.to(dev)
        has_dq = (sr.Sd.shape[-1] + sr.Sq.shape[-1]) > 0
        for bkt in self._bucket_free:
            idx_b = bkt["idx"]
            hit_b = rel_mask[idx_b]
            if not bool(hit_b.any().item()):
                continue
            loc_b = hit_b.nonzero().flatten()
            glob_b = idx_b[loc_b]
            Pg = int(bkt["P"])
            S_sh_sub = _shift_step_response(sr.S[glob_b, : Pg + 1].to(dev, dt_y), Pg, integ_all[glob_b])
            bkt["S_sh"].index_copy_(0, loc_b, S_sh_sub)
            if has_dq and bkt["Sdq_sh"] is not None:
                Sdq_sub = torch.cat((sr.Sd[glob_b, : Pg + 1], sr.Sq[glob_b, : Pg + 1]), dim=-1).to(dev, dt_y)
                bkt["Sdq_sh"].index_copy_(0, loc_b, _shift_step_response(Sdq_sub, Pg, integ_all[glob_b]))
        self._S_sh = self._bucket_free[0]["S_sh"]
        self._Sdq_sh = self._bucket_free[0]["Sdq_sh"]
        return True


@dataclass(frozen=True)
class FastWCLOracleStepOut:
    """Compacted `K`-unit outputs of one Damped-WCL-Oracle rollout tick."""

    a_ora: torch.Tensor         # (K, M) float32 public executed/clipped action
    a_ora_can: torch.Tensor     # (K, M) float32 canonical action
    a_ora_plan: torch.Tensor    # (K, M, 5) float32 canonical damped 5-step plan
    auth_ora: torch.Tensor      # (K, M) bool public write auth
    obs_clean: torch.Tensor     # (K,) bool H2/obs-clean mask
    cap_unobs: torch.Tensor     # (K, M) bool unobservable cap mask
    tr_step: torch.Tensor       # (K, M) bool wired port trust mask


class FastWCLOracleRunner:
    """Compacted, alive-gated, cached-factorization Damped-WCL-Oracle runner for Best-of-3 rollouts.

    Guarantees:
      - When `K == 0` (`~ora_eligible.any()`): ZERO Oracle creation, reset, linearization, or queries.
      - When `0 < K < B`: owns ONLY the `K`-unit `batch_ora` sub-batch (`B/K x` less linearization,
        free-response, and QP work!).
      - Skips QP replans on already-tripped units (`~alive_ora`) via `unit_mask=alive_ora`, and skips
        `query()` completely once all `K` units have tripped!
      - Reuses cached static steady-state & dynamic-QP LU/Cholesky factorizations across ticks!
    """

    def __init__(
        self,
        *,
        batch_ora: Optional[ProcessBatch],
        outer_pi_ora: Optional[torch.Tensor],
        nmv: int,
        device: torch.device,
        horizon: int = 80,
        replan_every: int = 2,
        ora_damping: float = 0.85,
        wcl_tanh_cap: float = 0.35,
        move_suppression: float = 1.25,
        nonlinear_move_suppression: float = 2.40,
        damped_move_suppression: float = 3.50,
        mech_move_suppression: float = 1.25,
        unstable_move_suppression: float = 0.25,
        enable_factor_cache: bool = True,
        skip_tripped_units: bool = True,
        oracle_cls: Optional[type[AdaptiveCausalOracleM2]] = None,
    ) -> None:
        self.batch_ora = batch_ora
        self.k_ora = int(batch_ora.n) if batch_ora is not None else 0
        self.nmv = int(nmv)
        self.device = device
        self.ora_damping = float(ora_damping)
        self.wcl_tanh_cap = float(wcl_tanh_cap)
        self.skip_tripped_units = bool(skip_tripped_units)
        self.outer_pi_ora = outer_pi_ora.to(device=device, dtype=torch.bool) if outer_pi_ora is not None else None
        self.has_outer_pi = bool(self.outer_pi_ora.any().item()) if (self.outer_pi_ora is not None and self.k_ora > 0) else False
        self.stats = CachedDMCSolverStats()
        self.oracle: Optional[AdaptiveCausalOracleM2] = None

        if self.batch_ora is not None and self.k_ora > 0:
            cls = oracle_cls if oracle_cls is not None else CachedAdaptiveCausalOracleM2
            kw: dict[str, Any] = dict(
                horizon=int(horizon),
                replan_every=max(1, int(replan_every)),
                move_suppression=float(move_suppression),
                nonlinear_move_suppression=float(nonlinear_move_suppression),
                damped_move_suppression=float(damped_move_suppression),
                mech_move_suppression=float(mech_move_suppression),
                unstable_move_suppression=float(unstable_move_suppression),
                fast_linear_kernels=True,
                wired_closed_loop=True,
            )
            if issubclass(cls, CachedAdaptiveCausalOracleM2):
                kw["enable_factor_cache"] = bool(enable_factor_cache)
                kw["stats"] = self.stats
            self.oracle = cls(**kw)
            self.oracle.reset(self.batch_ora)

    def _empty_out(self) -> FastWCLOracleStepOut:
        K, M, dev = self.k_ora, self.nmv, self.device
        return FastWCLOracleStepOut(
            a_ora=torch.zeros((K, M), device=dev, dtype=torch.float32),
            a_ora_can=torch.zeros((K, M), device=dev, dtype=torch.float32),
            a_ora_plan=torch.zeros((K, M, 5), device=dev, dtype=torch.float32),
            auth_ora=torch.zeros((K, M), device=dev, dtype=torch.bool),
            obs_clean=torch.zeros((K,), device=dev, dtype=torch.bool),
            cap_unobs=torch.zeros((K, M), device=dev, dtype=torch.bool),
            tr_step=torch.zeros((K, M), device=dev, dtype=torch.bool),
        )

    @torch.no_grad()
    def step(
        self,
        *,
        state_ora: Optional[SimState],
        obs_ora: Optional[Mapping[str, Any]],
        s_sign_ora: Optional[torch.Tensor],
        mm_ora: Optional[torch.Tensor],
        alive_ora: Optional[torch.Tensor],
        k_sim: int,
    ) -> FastWCLOracleStepOut:
        """Compute one Damped-WCL-Oracle tick for the `K` compacted eligible units."""
        if self.k_ora == 0 or self.oracle is None or self.batch_ora is None:
            self.stats.oracle_steps_skipped_ineligible += 1
            return self._empty_out()

        assert state_ora is not None and obs_ora is not None and s_sign_ora is not None and mm_ora is not None
        dev = self.device
        K, M = self.k_ora, self.nmv
        fp64 = dev.type == "cpu"

        alive_b = (
            alive_ora.to(device=dev, dtype=torch.bool)
            if alive_ora is not None
            else (~(state_ora.fail | state_ora.tripped)).to(device=dev, dtype=torch.bool)
        )
        self.stats.qp_units_total += K
        if self.skip_tripped_units:
            n_alive = int(alive_b.sum().item())
            self.stats.qp_units_skipped_dead += (K - n_alive)
            if n_alive == 0:
                self.stats.oracle_steps_skipped_all_dead += 1
                return self._empty_out()
            unit_mask_q: Optional[torch.Tensor] = alive_b if n_alive < K else None
        else:
            unit_mask_q = None

        self.stats.oracle_steps_executed += 1
        obs_clean_c = compute_obs_clean_mask(self.batch_ora, state_ora, obs_ora, k_sim, teacher_kind="oracle_m2", device=dev)
        if self.batch_ora.cap is not None:
            cu_p = (
                self.batch_ora.cap.active_at(k_sim) & (~self.oracle._observable_cap_mask(self.batch_ora, state_ora, k_sim))
            ).to(torch.float32)
            cap_unobs_c = (
                (permute_action(cu_p, self.batch_ora.mv_perm) > 0.5)
                if self.batch_ora.mv_perm is not None else (cu_p > 0.5)
            ).to(dev)
        else:
            cap_unobs_c = torch.zeros((K, M), device=dev, dtype=torch.bool)

        mv_conf_raw = obs_ora.get("mv_confirmed")
        mv_conf_c = (
            (mv_conf_raw.to(dev) > 0.5) if isinstance(mv_conf_raw, torch.Tensor)
            else (torch.as_tensor(mv_conf_raw, device=dev) > 0.5)
        ) if mv_conf_raw is not None else torch.ones((K, M), device=dev, dtype=torch.bool)

        a_oc_r, a_op_r = self.oracle.query(
            self.batch_ora, state_ora, k_sim, s_sign_ora, mm_ora * mv_conf_c.float(), unit_mask=unit_mask_q
        )
        tr_step_c = (
            self.oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
            if self.oracle._wired_trusted_pub is not None
            else torch.ones((K, M), device=dev, dtype=torch.bool)
        )
        a_pub_c = (a_oc_r.to(dev) * s_sign_ora).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0).masked_fill(~tr_step_c, 0.0)
        a_pub_c = a_pub_c * self.ora_damping
        auth_c, a_ora = compute_public_write_auth_and_clip(obs_ora, a_pub_c, device=dev, unbatched=False, use_fp64=fp64)
        a_ora = a_ora.masked_fill(~tr_step_c, 0.0)
        if self.wcl_tanh_cap > 0.0 and self.has_outer_pi and self.outer_pi_ora is not None:
            opi_act = self.outer_pi_ora & tr_step_c
            a_ora = torch.where(opi_act, self.wcl_tanh_cap * torch.tanh(a_ora / self.wcl_tanh_cap), a_ora)
        if self.skip_tripped_units and unit_mask_q is not None:
            a_ora = a_ora * alive_b[:, None].float()
            auth_c = auth_c & alive_b[:, None]
        a_ora_can = (a_ora * s_sign_ora * mm_ora).clamp(-1.0, 1.0)
        a_ora_plan = a_op_r.to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0) * self.ora_damping
        if self.skip_tripped_units and unit_mask_q is not None:
            a_ora_plan = a_ora_plan * alive_b[:, None, None].float()

        return FastWCLOracleStepOut(
            a_ora=a_ora,
            a_ora_can=a_ora_can,
            a_ora_plan=a_ora_plan,
            auth_ora=auth_c,
            obs_clean=obs_clean_c,
            cap_unobs=cap_unobs_c,
            tr_step=tr_step_c,
        )


@torch.no_grad()
def init_expanded_aux_oracle_at_handoff(
    *,
    batch_1x: ProcessBatch,
    state_1x: SimState,
    batch_exp: ProcessBatch,
    expand_idx: torch.Tensor,
    k_handoff: int,
    wcl_aux: bool = True,
    horizon: int = 128,
) -> AdaptiveCausalOracleM2:
    """Linearize `aux_oracle` ONCE at `1x` (`B`) at handoff `k_handoff`, then expand to `B_comp` (`0.000e+00` diff).

    Eliminates `2x-3x` redundant cuFFT/Volterra linearization at `t_i = 0` when all branches share
    identical handoff state `(batch_1x, state_1x)`.
    """
    aux_1x = AdaptiveCausalOracleM2(
        horizon=int(horizon), replan_every=999999, fast_linear_kernels=True, wired_closed_loop=bool(wcl_aux),
    )
    aux_1x.reset(batch_1x)
    aux_1x.ensure_linearized(batch_1x, state_1x, int(k_handoff))

    aux_exp = AdaptiveCausalOracleM2(
        horizon=int(horizon), replan_every=999999, fast_linear_kernels=True, wired_closed_loop=bool(wcl_aux),
    )
    aux_exp.reset(batch_exp)
    idx_sim = expand_idx.to(device=batch_exp.device, dtype=torch.long)

    def _sel_opt(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        return t.index_select(0, idx_sim.to(t.device)).detach().clone()

    if aux_1x._sr is not None:
        aux_exp._sr = StepResponseModel(
            **{
                f.name: getattr(aux_1x._sr, f.name).index_select(0, idx_sim.to(getattr(aux_1x._sr, f.name).device)).detach().clone()
                for f in dc_fields(aux_1x._sr)
            }
        )
    aux_exp._eff_h_vec = _sel_opt(aux_1x._eff_h_vec)
    aux_exp._eff_h = int(aux_1x._eff_h)
    aux_exp._last_seg = _sel_opt(aux_1x._last_seg)
    aux_exp._last_relin_k_vec = _sel_opt(aux_1x._last_relin_k_vec)
    aux_exp._last_relin_k = int(aux_1x._last_relin_k)
    aux_exp._wired_trusted_pub = _sel_opt(aux_1x._wired_trusted_pub)
    aux_exp._wired_pi_lin_pub = _sel_opt(aux_1x._wired_pi_lin_pub)
    aux_exp._wired_ycl_ok_pub = _sel_opt(aux_1x._wired_ycl_ok_pub)
    aux_exp._prev_wired_pi_pre = _sel_opt(aux_1x._prev_wired_pi_pre)
    aux_exp._prev_wired_inner_pi = _sel_opt(aux_1x._prev_wired_inner_pi)
    aux_exp._prev_wired_fault_sig = _sel_opt(aux_1x._prev_wired_fault_sig)
    aux_exp._sr_base_cache = None
    return aux_exp


# ==============================================================================
# 5. End-to-End Fast Best-of-3 Rollout Orchestrator (Wave 6 Drop-In)
# ==============================================================================
@torch.no_grad()
def run_fast_best_of_3_rollout(
    *,
    batch: ProcessBatch,
    state: SimState,
    pre_steps: int,
    t_ctrl: int,
    prior_b: torch.Tensor,
    prior_mode: str,
    prehistory_mode: str,
    quiet: Union[bool, torch.Tensor],
    policy: M6Policy,
    m6_cfg: M6Config,
    device: torch.device,
    use_omni: bool = True,
    teacher_ctl: Optional[AIOM2Controller] = None,
    teacher_net: Optional[Any] = None,
    ema_policy: Optional[M6Policy] = None,
    branch1_is_public_ref: bool = False,
    gen_prior_mask: Optional[PriorDisclosureMask] = None,
    gauge_orig: Optional[GaugeAugBatch] = None,
    guard_mode: str = "fixed",
    gen: Optional[torch.Generator] = None,
    ac_type: str = "cpu",
    use_bf16: bool = False,
    compact_ms: bool = True,
    need_aux: bool = False,
    wcl_aux: bool = True,
    oracle_horizon: int = 80,
    oracle_replan_every: int = 2,
    ora_damping: float = 0.85,
    ora_margin: float = 0.02,
    wcl_tanh_cap: float = 0.35,
    w_min: float = 0.15,
    w_max: float = 3.0,
    self_anchor: float = 0.15,
    dagger_mult: float = 0.50,
    quiet_weight: float = 1.0,
    enable_factor_cache: bool = True,
    skip_tripped_units: bool = True,
    oracle_cls: Optional[type[AdaptiveCausalOracleM2]] = None,
    allow_cold_dual_oracle: bool = False,
    strict_cascade_visibility: bool = False,
    blind_start: int = BLIND_START,
    cold_probe_steps: int = 8,
    all_trip_survival_tiebreak: bool = False,
    survival_margin_steps: int = 16,
    survival_min_steps: int = 32,
    survival_crash_tail_steps: int = 16,
    survival_weight_cap: float = 0.25,
    tbptt_seg_len: Optional[int] = None,
    policy_for_seq: Optional[M6Policy] = None,
    export_pol_state_fn: Optional[Callable[[], Any]] = None,
) -> tuple[dict[str, Any], dict[str, Any], CachedDMCSolverStats]:
    """Run complete Best-of-3 CRN rollout combining Pillars 1 + 2 + 3 with exact `0.000e+00` contract parity.

    Combines:
      1. `replay_shared_prehistory_then_expand` (`1x` prehistory + single-pass M2 encoding).
      2. `compact_b3_branches_for_rollout` (`3*B -> 2*B + K` contiguous block layout + zero-copy views).
      3. `FastWCLOracleRunner` (compacted `K`-unit `CachedAdaptiveCausalOracleM2` + alive-only QP gating).
      4. `scatter_b3_outcomes` + `pack_compacted_b3_trajectory` (exact `phase1_update` dict schema).
    """
    t0_r = time.perf_counter()
    sim_dev = batch.device
    dev = device
    B_tri, C, M = int(batch.n), int(batch.ncv), int(batch.nmv)
    fp64 = dev.type == "cpu"
    use_hc = gen_prior_mask is not None
    obs_unpaired = (not use_hc) and (prior_mode == "none")
    calm_flag = bool(quiet.all().item()) if isinstance(quiet, torch.Tensor) else bool(quiet)
    obs_v, act_s = m6_cfg.obs_version, m6_cfg.action_space
    is_box_v2 = act_s == "box_v2"
    b_lin = float(getattr(m6_cfg, "box_v2_linear", BOX_V2_LINEAR))
    b_cub = float(getattr(m6_cfg, "box_v2_cubic", BOX_V2_CUBIC))
    need_box_tr = is_box_v2 or (obs_v in CLEAN_OBS_VERSIONS)

    obs0 = hflash_observe(batch, state, 0, units="normalized", unpaired=obs_unpaired)
    obs0_m = _apply_prior_mask(obs0, prior_b, prior_mode, gen_prior_mask)
    mm_orig = obs0["mv_mask"].to(dev) > 0.5
    mv_sign_known_0 = obs0_m["gain_sign"].to(dev).abs() > 0.5
    art3_ora_bm = (
        mv_sign_known_0
        if use_hc
        else compute_art3_identifiable_mask(prior_b, teacher_kind="oracle_m2", prior_mode=prior_mode, device=dev)
    )
    outer_pi_orig = compute_outer_pi_sp_mask(batch, device=dev)
    told_u = (~(mm_orig & (~mv_sign_known_0))).all(dim=-1)
    t_use_nom = (
        getattr(teacher_ctl.net, "slew_coord_version", "capped_v1") == "nominal_v2"
        if teacher_ctl is not None else False
    )

    # Pillar 1 + Pillar 2: Shared `1x` prehistory replay -> sparse-compacted `2*B + K` rollout fork!
    pre_res = replay_shared_prehistory_then_expand(
        batch=batch,
        state=state,
        pre_steps=pre_steps,
        prior_b=prior_b,
        prior_mode=prior_mode,
        prehistory_mode=prehistory_mode,
        quiet=quiet,
        policy=policy,
        m6_cfg=m6_cfg,
        device=dev,
        ema_policy=(None if use_omni else ema_policy),
        teacher_ctl=(teacher_ctl if use_omni else None),
        record_student_m2_buf=use_omni,
        gen_prior_mask=gen_prior_mask,
        gauge_orig=gauge_orig,
        outer_pi_orig=outer_pi_orig,
        told_u=told_u,
        guard_mode=guard_mode,
        gen=gen,
        ac_type=ac_type,
        use_bf16=use_bf16,
        compact_ms=compact_ms,
        obs_unpaired=obs_unpaired,
        compact_branches=True,
        blind_start=blind_start,
        allow_cold_dual_oracle=allow_cold_dual_oracle,
        strict_cascade_visibility=strict_cascade_visibility,
    )
    assert pre_res.compactor is not None and pre_res.compacted_rollout is not None
    comp = pre_res.compactor
    crs = pre_res.compacted_rollout
    B_comp = comp.b_comp
    K_ora = comp.k_ora

    cold_gate: Optional[ColdDualCausalProbeGate] = None
    if bool(allow_cold_dual_oracle) and comp.has_oracle and pre_res.mv_need_id_bm is not None:
        need_id_k = pre_res.mv_need_id_bm.index_select(0, comp.ora_elig_units)
        if bool(need_id_k.any().item()):
            cold_gate = ColdDualCausalProbeGate(
                need_id_km=need_id_k,
                cum_du_km=pre_res.cum_du_bm.index_select(0, comp.ora_elig_units),
                pre_steps=int(pre_steps),
                blind_start=int(blind_start),
                probe_steps=int(cold_probe_steps),
            )

    batch_c, state_c, obs_tr = crs.batch, crs.state, crs.obs_tr
    prior_c, gpm_c, gauge_c = crs.prior, crs.gen_prior_mask, crs.gauge
    assert prior_c is not None and crs.outer_pi is not None and crs.told_u is not None and crs.prev_yt is not None
    outer_pi_c, told_c, prev_yt = crs.outer_pi, crs.told_u, crs.prev_yt
    pol_st, ema_st = pre_res.pol_st, pre_res.ema_st
    seq_buf = pre_res.seq_buf
    t_stu_buf = pre_res.t_stu_buf
    t_pis = pre_res.t_pis
    prev_act_stu = pre_res.prev_act_stu
    stu_clip_l: list[dict[str, Any]] = []

    # Pillar 3: Compacted `K`-unit WCL-Oracle runner (ZERO creation when K == 0!)
    ora_runner = FastWCLOracleRunner(
        batch_ora=crs.batch_ora,
        outer_pi_ora=crs.outer_pi_ora,
        nmv=M,
        device=dev,
        horizon=oracle_horizon,
        replan_every=oracle_replan_every,
        ora_damping=ora_damping,
        wcl_tanh_cap=wcl_tanh_cap,
        enable_factor_cache=enable_factor_cache,
        skip_tripped_units=skip_tripped_units,
        oracle_cls=oracle_cls,
    )

    aux_oracle: Optional[AdaptiveCausalOracleM2] = None
    if need_aux and int(t_ctrl) > 0:
        aux_oracle = init_expanded_aux_oracle_at_handoff(
            batch_1x=pre_res.batch_1x,
            state_1x=pre_res.state_1x,
            batch_exp=batch_c,
            expand_idx=comp.expand_idx,
            k_handoff=int(pre_steps),
            wcl_aux=wcl_aux,
        )

    trip_comp = (state_c.fail | state_c.tripped).to(device=dev, dtype=torch.bool)
    ora_l: list[torch.Tensor] = []
    fut_l: list[torch.Tensor] = []
    auth_l: list[torch.Tensor] = []
    alive_l: list[torch.Tensor] = []
    cost_l: list[torch.Tensor] = []
    clean_c_l: list[torch.Tensor] = []
    ucap_c_l: list[torch.Tensor] = []
    tr_c_l: list[torch.Tensor] = []
    aux_tr_l: list[torch.Tensor] = []
    aux_buf: dict[str, list[torch.Tensor]] = {k: [] for k in _AUX_BUF_KEYS}
    has_lin: Optional[torch.Tensor] = None
    eff_seg_len = int(tbptt_seg_len) if (tbptt_seg_len is not None and int(tbptt_seg_len) > 0) else 0
    tbptt_n_segs = (int(t_ctrl) + eff_seg_len - 1) // eff_seg_len if (eff_seg_len > 0 and int(t_ctrl) > eff_seg_len) else 1
    stu_seg_snaps: list[Union[M6State, M7DeepState]] = []

    for t_i in range(int(t_ctrl)):
        k_sim = int(pre_steps) + t_i
        if tbptt_n_segs > 1 and t_i > 0 and (t_i % eff_seg_len == 0):
            st_snap_raw = export_pol_state_fn() if export_pol_state_fn is not None else pol_st
            if st_snap_raw is not None:
                stu_seg_snaps.append(
                    clone_policy_state_to_device(canonicalize_policy_state_rings(st_snap_raw), "cpu")
                )
        obs_t = hflash_observe(batch_c, state_c, k_sim, units="normalized", unpaired=obs_unpaired)
        obs_t_m = _apply_prior_mask(obs_t, prior_c, prior_mode, gpm_c)
        obs_t_stu = apply_gauge_to_obs(obs_t_m, gauge_c)
        box_geom_t = (
            _resolve_tick_box_geom_local(obs_t, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev)
            if need_box_tr else None
        )
        feats = extract_m6_step_features(
            obs_t_stu, obs_tr, units="normalized",
            use_nominal_slew=m6_cfg.use_nominal_slew, obs_version=obs_v, action_space=act_s, device=dev,
        )
        _, _, _, _, mm, s_sign, _, obs_tr = feats
        for k_nm, ft in zip(_SEQ_KEYS, feats[:7]):
            seq_buf[k_nm].append(ft)
        alive_pre = (~(state_c.fail | state_c.tripped)).to(device=dev, dtype=torch.bool)

        # Branch 0: Student (zero-copy contiguous slice `[0:B]`)
        stu_f = tuple(t[comp.stu_slice] for t in feats[:7])
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
            out_s = policy.step(*stu_f, pol_st, inplace_state=True, compact_ms=compact_ms)
        pol_st = out_s["state"]
        obs_s_raw = slice_obs_contiguous(obs_t, 0, B_tri, B_comp)
        obs_s_stu = slice_obs_contiguous(obs_t_stu, 0, B_tri, B_comp)
        box_geom_s = slice_box_geom_contiguous(box_geom_t, 0, B_tri)
        du_req_box_stu: Optional[torch.Tensor] = None
        if is_box_v2:
            assert box_geom_s is not None
            db_s = out_s["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            a_s_sim = _box_to_slew_with_geom_local(db_s, box_geom_s)
            auth_s, a_stu = compute_public_write_auth_and_clip(obs_s_raw, a_s_sim, device=dev, unbatched=False, use_fp64=fp64)
            du_req_box_stu = _clip_delta_box_with_geom_local(db_s, auth_s & alive_pre[comp.stu_slice, None], box_geom_s)
            a_stu_gauge = sim_action_to_gauge(a_stu, gauge_orig)
        else:
            a_s_raw = out_s["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            auth_s_g, a_stu_g = compute_public_write_auth_and_clip(
                (obs_s_stu if gauge_orig is not None else obs_s_raw), a_s_raw, device=dev, unbatched=False, use_fp64=fp64
            )
            a_stu_gauge = a_stu_g
            if gauge_orig is not None:
                auth_s, a_stu = compute_public_write_auth_and_clip(
                    obs_s_raw, gauge_action_to_sim(a_stu_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                )
            else:
                auth_s, a_stu = auth_s_g, a_stu_g
        a_stu_can = (a_stu * s_sign[comp.stu_slice] * mm[comp.stu_slice]).clamp(-1.0, 1.0)

        # Branch 1: OmniPlan (single-pass contiguous `2*B` M2 encode for Student DAgger + OmniPlan!) or EMA
        obs_o_raw = slice_obs_contiguous(obs_t, B_tri, 2 * B_tri, B_comp)
        du_req_box_omni: Optional[torch.Tensor] = None
        if use_omni:
            assert teacher_ctl is not None
            obs_so_m = slice_obs_contiguous(obs_t_m, 0, 2 * B_tri, B_comp)
            if prev_act_stu is not None and teacher_ctl._prev_act is not None:
                prev_act_so: Optional[torch.Tensor] = torch.cat((prev_act_stu, teacher_ctl._prev_act), dim=0)
            elif prev_act_stu is None and teacher_ctl._prev_act is None:
                prev_act_so = None
            else:
                z_b = torch.zeros((B_tri, M), device=dev, dtype=torch.float32)
                prev_act_so = torch.cat(
                    (prev_act_stu if prev_act_stu is not None else z_b, teacher_ctl._prev_act if teacher_ctl._prev_act is not None else z_b),
                    dim=0,
                )
            enc_so = encode_public_obs_m2_dual(
                obs_so_m, prev_act_so, device=dev, dtype=torch.float32, units="normalized", use_nominal_slew=t_use_nom
            )
            enc_omni = (*(t[B_tri : 2 * B_tri] for t in enc_so[:7]), bool(enc_so[7]))
            a_omni_raw = _teacher_act_from_encoded_local(teacher_ctl, enc_omni).to(dev, torch.float32).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, a_omni_raw, device=dev, unbatched=False, use_fp64=fp64)
            for i_t in range(7):
                t_stu_buf[i_t].append(enc_so[i_t][:B_tri])
            t_pis = bool(enc_so[7])
            stu_clip_l.append({ck: obs_s_raw[ck] for ck in _CLIP_OBS_KEYS if obs_s_raw.get(ck) is not None})
        else:
            assert ema_policy is not None
            omni_f = tuple(t[comp.omni_slice] for t in feats[:7])
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                out_e = ema_policy.step(*omni_f, ema_st, inplace_state=True, compact_ms=compact_ms)
            ema_st = out_e["state"]
            if is_box_v2:
                box_geom_o = slice_box_geom_contiguous(box_geom_t, B_tri, 2 * B_tri)
                assert box_geom_o is not None
                db_e = out_e["delta_box_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                auth_o, a_omni = compute_public_write_auth_and_clip(obs_o_raw, _box_to_slew_with_geom_local(db_e, box_geom_o), device=dev, unbatched=False, use_fp64=fp64)
                du_req_box_omni = _clip_delta_box_with_geom_local(db_e, auth_o & alive_pre[comp.omni_slice, None], box_geom_o)
            else:
                a_e_raw = out_e["a_pub"].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                obs_o_stu = slice_obs_contiguous(obs_t_stu, B_tri, 2 * B_tri, B_comp)
                auth_o_g, a_e_g = compute_public_write_auth_and_clip(
                    (obs_o_stu if gauge_orig is not None else obs_o_raw), a_e_raw, device=dev, unbatched=False, use_fp64=fp64
                )
                if gauge_orig is not None:
                    auth_o, a_omni = compute_public_write_auth_and_clip(
                        obs_o_raw, gauge_action_to_sim(a_e_g, gauge_orig), device=dev, unbatched=False, use_fp64=fp64
                    )
                else:
                    auth_o, a_omni = auth_o_g, a_e_g
            if branch1_is_public_ref:
                stu_clip_l.append({ck: obs_s_raw[ck] for ck in _CLIP_OBS_KEYS if obs_s_raw.get(ck) is not None})
        a_omni_can = (a_omni * s_sign[comp.omni_slice] * mm[comp.omni_slice]).clamp(-1.0, 1.0)

        # Branch 2: Compacted `K`-unit Damped-WCL-Oracle (0 calls when K == 0 or all tripped!)
        if comp.has_oracle:
            st_c = slice_sim_state_contiguous(state_c, 2 * B_tri, B_comp)
            obs_c = slice_obs_contiguous(obs_t, 2 * B_tri, B_comp, B_comp)
            mm_ora_t = mm[comp.ora_slice]
            alive_ora_t = alive_pre[comp.ora_slice]
            if cold_gate is not None:
                mv_ready_t, ora_alive_q = cold_gate.pre_oracle_masks(
                    k_sim=k_sim, mm_ora=mm_ora_t, alive_ora=alive_ora_t
                )
            else:
                mv_ready_t, ora_alive_q = None, alive_ora_t
            ora_out = ora_runner.step(
                state_ora=st_c,
                obs_ora=obs_c,
                s_sign_ora=s_sign[comp.ora_slice],
                mm_ora=mm_ora_t,
                alive_ora=ora_alive_q,
                k_sim=k_sim,
            )
            if cold_gate is not None and mv_ready_t is not None:
                a_ora_g, a_ora_can_g, a_ora_plan_g, auth_ora_g = cold_gate.apply_gate_and_step(
                    obs_ora=obs_c,
                    mm_ora=mm_ora_t,
                    alive_ora=alive_ora_t,
                    k_sim=k_sim,
                    mv_causal_ready=mv_ready_t,
                    a_ora=ora_out.a_ora,
                    a_ora_can=ora_out.a_ora_can,
                    a_ora_plan=ora_out.a_ora_plan,
                    auth_ora=ora_out.auth_ora,
                    fp64=fp64,
                )
                ora_out = FastWCLOracleStepOut(
                    a_ora=a_ora_g,
                    a_ora_can=a_ora_can_g,
                    a_ora_plan=a_ora_plan_g,
                    auth_ora=auth_ora_g,
                    obs_clean=ora_out.obs_clean,
                    cap_unobs=ora_out.cap_unobs,
                    tr_step=ora_out.tr_step,
                )
            clean_c_l.append(ora_out.obs_clean)
            ucap_c_l.append(ora_out.cap_unobs)
            tr_c_l.append(ora_out.tr_step)
            a_can_c = torch.cat((a_stu_can, a_omni_can, ora_out.a_ora_can), dim=0)
            auth_c_all = torch.cat((auth_s, auth_o, ora_out.auth_ora), dim=0)
            exec_c = torch.cat((a_stu, a_omni, ora_out.a_ora), dim=0) * alive_pre[:, None].float()
        else:
            ora_out = ora_runner.step(
                state_ora=None, obs_ora=None, s_sign_ora=None, mm_ora=None, alive_ora=None, k_sim=k_sim
            )
            a_can_c = torch.cat((a_stu_can, a_omni_can), dim=0)
            auth_c_all = torch.cat((auth_s, auth_o), dim=0)
            exec_c = torch.cat((a_stu, a_omni), dim=0) * alive_pre[:, None].float()

        if is_box_v2:
            assert box_geom_t is not None
            ora_l.append(
                box_v2_to_y(
                    _slew_to_box_with_geom_local(a_can_c, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                    linear=b_lin,
                    cubic=b_cub,
                )
            )
        else:
            ora_l.append(sim_action_to_gauge(a_can_c, gauge_c))
        auth_l.append(auth_c_all)
        alive_l.append(alive_pre)

        if need_aux:
            a_plan_c = torch.zeros((B_comp, M, 5), device=dev, dtype=torch.float32)
            if comp.has_oracle:
                a_plan_c[comp.ora_slice] = ora_out.a_ora_plan
            if is_box_v2:
                assert box_geom_t is not None
                fut_l.append(
                    box_v2_to_y(
                        _slew_to_box_with_geom_local(a_plan_c, box_geom_t).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA),
                        linear=b_lin,
                        cubic=b_cub,
                    )
                )
            else:
                fut_l.append(sim_action_to_gauge(a_plan_c, gauge_c))
            priv = extract_privileged_snapshot(batch_c, state_c, prev_yt, k_sim, told_mask=told_c, s_sign=s_sign, device=dev)
            has_lin = priv["has_linear"].detach().clone() if has_lin is None else has_lin
            assert aux_oracle is not None
            aux_oracle.ensure_linearized(batch_c, state_c, k_sim)
            sr_t = aux_oracle.extract_step_response_targets(batch_c, s_sign, mm, k_sim)
            if wcl_aux:
                tr_aux_t = (
                    aux_oracle._wired_trusted_pub.to(dev, dtype=torch.bool)
                    if aux_oracle._wired_trusted_pub is not None
                    else (mm > 0.5)
                )
                aux_tr_l.append(tr_aux_t)
            keff_t, sprof_t, rhp_t = (sr_t[0].to(dev), sr_t[1].to(dev), sr_t[2].to(dev)) if sr_t is not None else (
                priv["k_eff_raw"], torch.zeros((B_comp, C, M, 4), device=dev), torch.zeros((B_comp, C, M), device=dev)
            )
            if is_box_v2:
                assert box_geom_t is not None
                keff_t, sprof_t = _scale_sr_targets_with_geom_local(keff_t, sprof_t, box_geom_t)
            else:
                keff_t, sprof_t = scale_sr_targets_for_gauge(keff_t, sprof_t, gauge_c)
            fr_t, stk_t = extract_fault_targets_m2(batch_c, state_c, k_sim, device=dev)
            for k_a, v_a in zip(
                _AUX_BUF_KEYS,
                (keff_t, priv["dd_norm"], sprof_t, rhp_t, fr_t, priv["err_true"], priv["p_cv"][..., 10], priv["p_cv"][..., 12], stk_t),
            ):
                aux_buf[k_a].append(v_a)

        prev_act_g = sim_action_to_gauge(exec_c, gauge_c)
        prev_act_g[comp.stu_slice] = a_stu_gauge * alive_pre[comp.stu_slice, None].float()
        if need_box_tr:
            assert box_geom_t is not None
            du_req_box_next = _slew_to_box_with_geom_local(exec_c, box_geom_t)
            if is_box_v2 and du_req_box_stu is not None:
                du_req_box_next[comp.stu_slice] = du_req_box_stu
                if du_req_box_omni is not None:
                    du_req_box_next[comp.omni_slice] = du_req_box_omni
            elif (not is_box_v2) and gauge_c is not None:
                du_req_box_next = slew_action_to_box_v2(
                    prev_act_g, obs_t_stu, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32
                )
            obs_tr = obs_tr.with_prev_act(prev_act_g, prev_du_req_box=du_req_box_next)
        else:
            obs_tr = obs_tr.with_prev_act(prev_act_g)
        prev_yt = state_c.yt.clone()
        if teacher_ctl is not None:
            teacher_ctl._prev_act = exec_c[comp.omni_slice].detach().clone()
            prev_act_stu = exec_c[comp.stu_slice].detach().clone()

        state_c, out_t = hflash_step(
            batch_c, state_c, exec_c.to(sim_dev, batch_c.dtype), k_sim,
            guard_mode=guard_mode, calm=calm_flag, unpermute=True,
        )
        ct, evt = _step_cost_local(out_t, dev, extra_dead=~alive_pre)
        trip_comp = trip_comp | (~alive_pre) | evt
        cost_l.append(ct)

    pin_cpu = (dev.type == "cuda") and torch.cuda.is_available()
    c_post = torch.stack(cost_l, dim=1) if int(t_ctrl) > 0 else torch.zeros((B_comp, 0), device=dev, dtype=torch.float32)
    alive_all_c = torch.stack(alive_l, dim=1) if alive_l else torch.zeros((B_comp, 0), device=dev, dtype=torch.bool)
    alive_steps_comp = alive_all_c.long().sum(dim=1)
    eff_blind_mask = (
        cold_gate.effective_blind_mask(pre_res.blind_unexcited_u, comp.ora_elig_units)
        if cold_gate is not None
        else pre_res.blind_unexcited_u
    )
    b3_out = scatter_b3_outcomes(
        comp,
        costs_comp=c_post,
        trip_comp=trip_comp,
        quiet_mask=pre_res.quiet_mask_u,
        dagger_eligible=torch.ones(B_tri, device=dev, dtype=torch.bool),
        blind_mask=eff_blind_mask,
        ora_margin=ora_margin,
        quiet_weight=quiet_weight,
        w_min=w_min,
        w_max=w_max,
        self_anchor=self_anchor,
        dagger_mult=dagger_mult,
        use_omni=(use_omni or branch1_is_public_ref),
        alive_steps_comp=alive_steps_comp,
        all_trip_survival_tiebreak=all_trip_survival_tiebreak,
        survival_margin_steps=survival_margin_steps,
        survival_min_steps=survival_min_steps,
        survival_weight_cap=survival_weight_cap,
    )
    b3_sel = b3_out.selection

    ora_all_c = torch.stack(ora_l, dim=1) if ora_l else torch.zeros((B_comp, 0, M), device=dev, dtype=torch.float32)
    auth_all_c = torch.stack(auth_l, dim=1) if auth_l else torch.zeros((B_comp, 0, M), device=dev, dtype=torch.bool)
    mm_ctrl_c = (
        torch.stack(seq_buf["mv_mask"][int(pre_steps):], dim=1)
        if int(t_ctrl) > 0 else torch.zeros((B_comp, 0, M), device=dev, dtype=torch.float32)
    )
    act_mask_c = auth_all_c & (mm_ctrl_c > 0.5) & alive_all_c[:, :, None]

    # Strict H2 + H3 + anti-leak supervision mask on compacted Branch 2 rows `[2*B : 2*B + K]`
    if comp.has_oracle and int(t_ctrl) > 0:
        tr_c_all = torch.stack(tr_c_l, dim=1)
        clean_c_all = torch.stack(clean_c_l, dim=1)
        ucap_c_all = torch.stack(ucap_c_l, dim=1)
        assert crs.outer_pi_ora is not None
        port_ok_c = tr_c_all | (crs.outer_pi_ora[:, None, :] & (~tr_c_all))
        act_mask_c[comp.ora_slice] = (
            act_mask_c[comp.ora_slice]
            & clean_c_all[:, :, None]
            & port_ok_c
            & (~ucap_c_all)
        )

    unrescued_all_trip = (
        b3_sel.is_all_trip & (~b3_sel.is_survival_win)
        if b3_sel.is_survival_win is not None
        else b3_sel.is_all_trip
    )
    if bool(unrescued_all_trip.any().item()):
        act_mask_c[b3_out.keep_comp_rows[unrescued_all_trip]] = False
    mask_survival_crash_tail(
        act_mask_c,
        alive_all_c,
        b3_out.keep_comp_rows,
        b3_sel.is_survival_win,
        crash_tail_steps=int(survival_crash_tail_steps),
    )
    if float(self_anchor) <= 0.0 and bool(b3_sel.is_stu_win.any().item()):
        act_mask_c[b3_out.keep_comp_rows[b3_sel.is_stu_win]] = False

    # Public-teacher student-state DAgger relabeling (decoupled from Oracle win; Student rows are `[0:B]` directly!)
    t_relabel_s = 0.0
    k_dag = int(b3_sel.is_stu_dagger.sum().item())
    t_net = teacher_net if teacher_net is not None else (teacher_ctl.net if teacher_ctl is not None else None)
    if use_omni and k_dag > 0 and t_net is not None and int(t_ctrl) > 0:
        t0_relabel = time.perf_counter()
        dag_u_idx = b3_out.keep_units[b3_sel.is_stu_dagger]
        t_cv, t_mv, t_pair, t_cm, t_mm, t_ss, t_dual = (
            torch.stack(buf, dim=1).index_select(0, dag_u_idx) for buf in t_stu_buf
        )
        mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(t_cv.shape[1]), is_public_ref=False)
        mu_chunks_d: list[torch.Tensor] = []
        for b0 in range(0, k_dag, mb_t):
            b1 = min(k_dag, b0 + mb_t)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                mu_c, *_ = t_net.forward_seq(
                    t_cv[b0:b1], t_mv[b0:b1], t_pair[b0:b1], t_cm[b0:b1], t_mm[b0:b1],
                    dual_mv=t_dual[b0:b1], pair_is_signed=t_pis, canonical_sign=t_ss[b0:b1], force_dual=False,
                )
            mu_chunks_d.append(mu_c[:, int(pre_steps):].float())
        a_dag_raw = (
            torch.tanh(torch.cat(mu_chunks_d, dim=0)) * t_mm[:, int(pre_steps):] * t_ss[:, int(pre_steps):]
        ).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
        clip_flat = {
            k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * int(t_ctrl), M)
            for k in stu_clip_l[0]
        }
        auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
            clip_flat, a_dag_raw.reshape(k_dag * int(t_ctrl), M), device=dev, unbatched=False, use_fp64=fp64
        )
        ss_dag = torch.stack([t[comp.stu_slice] for t in seq_buf["s_sign"][int(pre_steps):]], dim=1).index_select(0, dag_u_idx)
        mm_dag = mm_ctrl_c[comp.stu_slice].index_select(0, dag_u_idx)
        ora_dag_can = (pub_d_f.reshape(k_dag, int(t_ctrl), M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
        if is_box_v2:
            d_box_dag = slew_action_to_box_v2(
                ora_dag_can.reshape(k_dag * int(t_ctrl), M), clip_flat,
                use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32,
            ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            ora_dag_g = box_v2_to_y(d_box_dag, linear=b_lin, cubic=b_cub).reshape(k_dag, int(t_ctrl), M)
        else:
            ora_dag_g = sim_action_to_gauge(ora_dag_can, gauge_orig.select_units(dag_u_idx)) if gauge_orig is not None else ora_dag_can
        am_dag = auth_d_f.reshape(k_dag, int(t_ctrl), M) & (mm_dag > 0.5) & alive_all_c.index_select(0, dag_u_idx)[:, :, None]
        ora_all_c[dag_u_idx] = ora_dag_g
        act_mask_c[dag_u_idx] = am_dag
        t_relabel_s = float(time.perf_counter() - t0_relabel)
    elif branch1_is_public_ref and k_dag > 0 and ema_policy is not None and int(t_ctrl) > 0:
        t0_relabel = time.perf_counter()
        dag_u_idx = b3_out.keep_units[b3_sel.is_stu_dagger]
        f_dag = tuple(
            torch.stack([t[comp.stu_slice] for t in seq_buf[k]], dim=1).index_select(0, dag_u_idx)
            for k in _SEQ_KEYS
        )
        mb_t = resolve_relabel_micro_batch(C, M, seq_len=int(f_dag[0].shape[1]), is_public_ref=True)
        act_chunks_d: list[torch.Tensor] = []
        for b0 in range(0, k_dag, mb_t):
            b1 = min(k_dag, b0 + mb_t)
            f_mb = tuple(x[b0:b1] for x in f_dag)
            with torch.amp.autocast(ac_type, dtype=torch.bfloat16, enabled=use_bf16):
                out_d = ema_policy.forward_seq(*f_mb, compact_ms=compact_ms)
            if is_box_v2:
                act_chunks_d.append(
                    out_d["delta_box_pub"][:, int(pre_steps):].float().nan_to_num(0.0, 0.0, 0.0).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
                )
            else:
                act_chunks_d.append(
                    out_d["a_pub"][:, int(pre_steps):].float().nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
                )
        clip_flat = {
            k: torch.stack([d[k].index_select(0, dag_u_idx.to(d[k].device)) for d in stu_clip_l], dim=1).reshape(k_dag * int(t_ctrl), M)
            for k in stu_clip_l[0]
        }
        ss_dag = f_dag[5][:, int(pre_steps):]
        mm_dag = mm_ctrl_c[comp.stu_slice].index_select(0, dag_u_idx)
        if is_box_v2:
            db_dag_flat = torch.cat(act_chunks_d, dim=0).reshape(k_dag * int(t_ctrl), M)
            a_dag_sim = box_v2_to_slew_action(
                db_dag_flat, clip_flat, use_nominal_slew=m6_cfg.use_nominal_slew, device=dev
            )
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
                clip_flat, a_dag_sim, device=dev, unbatched=False, use_fp64=fp64
            )
            ora_dag_can = (pub_d_f.reshape(k_dag, int(t_ctrl), M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            d_box_dag = slew_action_to_box_v2(
                ora_dag_can.reshape(k_dag * int(t_ctrl), M), clip_flat,
                use_nominal_slew=m6_cfg.use_nominal_slew, device=dev, dtype=torch.float32,
            ).clamp(-BOX_V2_MAX_DELTA, BOX_V2_MAX_DELTA)
            ora_dag_g = box_v2_to_y(d_box_dag, linear=b_lin, cubic=b_cub).reshape(k_dag, int(t_ctrl), M)
        else:
            a_dag_raw = torch.cat(act_chunks_d, dim=0)
            g_dag = gauge_orig.select_units(dag_u_idx) if gauge_orig is not None else None
            a_dag_sim = gauge_action_to_sim(a_dag_raw, g_dag) if g_dag is not None else a_dag_raw
            auth_d_f, pub_d_f = compute_public_write_auth_and_clip(
                clip_flat, a_dag_sim.reshape(k_dag * int(t_ctrl), M), device=dev, unbatched=False, use_fp64=fp64
            )
            ora_dag_can = (pub_d_f.reshape(k_dag, int(t_ctrl), M) * ss_dag * mm_dag).clamp(-1.0, 1.0)
            ora_dag_g = sim_action_to_gauge(ora_dag_can, g_dag) if g_dag is not None else ora_dag_can
        am_dag = auth_d_f.reshape(k_dag, int(t_ctrl), M) & (mm_dag > 0.5) & alive_all_c.index_select(0, dag_u_idx)[:, :, None]
        ora_all_c[dag_u_idx] = ora_dag_g
        act_mask_c[dag_u_idx] = am_dag
        t_relabel_s = float(time.perf_counter() - t0_relabel)

    dir_known_c = torch.ones((B_comp, M), device=dev, dtype=torch.bool)
    if not (use_omni or branch1_is_public_ref):
        dir_known_c[comp.stu_slice] = art3_ora_bm
        dir_known_c[comp.omni_slice] = art3_ora_bm
    if comp.has_oracle:
        dir_known_c[comp.ora_slice] = art3_ora_bm.index_select(0, comp.ora_elig_units)

    aux_in = ({**aux_buf, **({"a_fut": fut_l} if fut_l else {})} if need_aux else {})
    if need_aux and fut_l:
        is_ora_comp = comp.comp_to_branch == 2
        plan_mask_c: Optional[torch.Tensor] = act_mask_c & is_ora_comp[:, None, None]
        if b3_sel.is_survival_win is not None and bool(b3_sel.is_survival_win.any().item()):
            plan_mask_c = plan_mask_c.clone()
            plan_mask_c[b3_out.keep_comp_rows[b3_sel.is_survival_win]] = False
    else:
        plan_mask_c = None
    has_lin_c = has_lin if has_lin is not None else torch.ones(B_comp, device=dev, dtype=torch.float32)

    traj = pack_compacted_b3_trajectory(
        compactor=comp,
        keep_rows=b3_sel.keep_rows,
        unit_w=b3_sel.unit_w,
        pre_steps=int(pre_steps),
        seq_buf=seq_buf,
        oracle_a_can=ora_all_c,
        action_mask=act_mask_c,
        alive_ctrl=alive_all_c,
        has_linear=has_lin_c,
        dir_known=dir_known_c,
        outer_pi_bm=outer_pi_c,
        aux_targets=aux_in,
        aux_trusted_mask=(aux_tr_l if aux_tr_l else None),
        plan_mask=plan_mask_c,
        is_survival_win=b3_sel.is_survival_win,
        pin_cpu=pin_cpu,
    )
    traj["compact_ms"] = bool(compact_ms)
    if tbptt_n_segs > 1:
        seq_pol = policy_for_seq if policy_for_seq is not None else policy
        stu_mask_keep = (b3_sel.keep_rows % 3) == 0
        stu_traj_rows = stu_mask_keep.nonzero(as_tuple=False).flatten()
        stu_snap_idx = (b3_sel.keep_rows[stu_mask_keep] // 3)
        attach_tbptt_init_states(
            traj,
            policy=seq_pol,
            seg_len=eff_seg_len,
            n_segs=tbptt_n_segs,
            compact_ms=bool(compact_ms),
            device=dev,
            ac_type=ac_type,
            use_bf16=use_bf16,
            stu_seg_snaps=stu_seg_snaps,
            stu_traj_rows=stu_traj_rows,
            stu_snap_indices=stu_snap_idx,
            pin_cpu=pin_cpu,
        )

    casc_blk_n = (
        int(pre_res.cascade_ora_blocked_u.sum().item())
        if pre_res.cascade_ora_blocked_u is not None
        else 0
    )
    telemetry: dict[str, Any] = {
        **b3_sel.telemetry,
        "b3_cascade_ora_blocked": casc_blk_n,
        "b3_b_comp": int(B_comp),
        "b3_k_ora": int(K_ora),
        "b3_row_savings_frac": float(comp.rollout_row_savings_frac),
        "sim_ticks": int(B_tri * int(pre_steps) + B_comp * int(t_ctrl)),
        "t_rollout_s": float(time.perf_counter() - t0_r),
        "t_relabel_s": float(t_relabel_s),
        **{f"b3_fast_{k}": v for k, v in ora_runner.stats.to_dict().items()},
    }
    return traj, telemetry, ora_runner.stats


__all__ = [
    "CachedAdaptiveCausalOracleM2",
    "CachedDMCSolverStats",
    "ColdDualCausalProbeGate",
    "CompactedB3Outcomes",
    "CompactedB3RolloutState",
    "FastWCLOracleRunner",
    "FastWCLOracleStepOut",
    "SharedPrehistoryResult",
    "SparseB3BranchCompactor",
    "attach_tbptt_init_states",
    "canonicalize_policy_state_rings",
    "clone_policy_state_to_device",
    "compact_b3_branches_for_rollout",
    "compute_b3_cascade_visibility_block_mask",
    "compute_b3_handoff_eligibility",
    "expand_aiom2_controller_state",
    "expand_obs_tracker_by_index",
    "expand_prior_disclosure_mask_by_index",
    "init_expanded_aux_oracle_at_handoff",
    "pack_compacted_b3_trajectory",
    "replay_shared_prehistory_then_expand",
    "resolve_relabel_micro_batch",
    "run_fast_best_of_3_rollout",
    "scatter_b3_outcomes",
    "slice_box_geom_contiguous",
    "slice_obs_contiguous",
    "slice_policy_state",
    "slice_sim_state_contiguous",
    "solve_dmc_cached",
]
