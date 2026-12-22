"""Factual 5-Metric Data-Value Audit for Hflash ProcessBatches & WorkOrders (#584 Pillar 3A).

Strictly pure Hflash (`torch` + `numpy` + stdlib + `hflash.*`, zero `aio` imports).
Per #584: template counts and random seed counts CANNOT prove simulation data is
sufficient or exhausted. Data value MUST be audited factually via 5 causal rollout metrics:

  1. `actual_writable_mv_count` & `writable_mv_frac`:
       Actual (unit, MV, tick) slots where `mv_auth == 1` & `mv_mask == 1` & not stuck & write accepted.
  2. `effective_response_directions`:
       Count & fraction of active `(CV, MV)` pairs with measurable causal physical response
       (`|dy/du| > eps` above sensor noise floor), broken down into positive, negative,
       inverse-response (RHP / non-minimum-phase), and unresponsive pairs.
  3. `post_handover_fault_exposure`:
       Count & fraction of units with active faults overlapping `[handover_tick, handover_tick + horizon)`
       AND actually observable in public sensor/readback residuals vs a fault-free twin.
  4. `recoverable_window_steps`:
       Distribution (`p10`, `median`, `mean`, fraction `>= max(64, 3*tau/dt)`) of remaining
       live ticks after the last fault clears within the horizon.
  5. `action_rank_flip_rate`:
       From identical handover states (same history + same exogenous disturbance), fraction of
       units where deterministic local candidate action perturbations flip the lexicographic
       outcome ranking (survival OR non-trivial cumulative loss margin > 5%).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.bench.loss import window_loss
from hflash.core.step import observe, reset, step
from hflash.core.types import (
    FAULT_KINDS,
    FAULT_STICK,
    FaultSpec,
    ProcessBatch,
    SimState,
)
from hflash.work_order import HflashWorkOrder, splitmix64_u64

DATA_AUDIT_SCHEMA: str = "hflash-data-value-audit/1.0"
SUFFICIENCY_POLICY: str = "factual_5_metric_only_template_and_seed_count_rejected"
REJECTED_PROXY_METRICS: tuple[str, ...] = ("template_count", "seed_count")
REQUIRED_FACTUAL_METRICS: tuple[str, ...] = (
    "actual_writable_mv_count",
    "effective_response_directions",
    "post_handover_fault_exposure",
    "recoverable_window_steps",
    "action_rank_flip_rate",
)


@dataclass(frozen=True)
class DataValueAuditReport:
    """Structured JSON-serializable report of all 5 factual Hflash data-value metrics."""

    label: str
    n_units: int
    dims: tuple[int, int, int, int]
    handover_tick: int
    horizon: int
    n_action_probes: int
    seed: int

    # Metric 1: Actual writable MV slots
    actual_writable_mv_count: int
    total_active_mv_slots: int
    writable_mv_frac: float
    writable_mv_per_unit_mean: float
    writable_mv_per_unit_p10: float

    # Metric 2: Effective causal response directions
    active_cv_mv_pairs: int
    effective_response_pair_count: int
    effective_response_pair_frac: float
    positive_pair_count: int
    positive_pair_frac: float
    negative_pair_count: int
    negative_pair_frac: float
    inverse_response_pair_count: int
    inverse_response_pair_frac: float
    unresponsive_pair_count: int
    unresponsive_pair_frac: float

    # Metric 3: Post-handover fault exposure (scheduled AND publicly observable)
    scheduled_post_handover_fault_units: int
    exposed_fault_units: int
    unobservable_fault_units: int
    post_handover_fault_exposure_frac: float
    exposed_fault_kind_counts: dict[str, int]

    # Metric 4: Recoverable window steps after last fault clears
    recoverable_steps_p10: float
    recoverable_steps_median: float
    recoverable_steps_mean: float
    recoverable_steps_min: float
    recoverable_steps_max: float
    recoverable_threshold_median: float
    recoverable_frac_ge_threshold: float
    faulted_recoverable_steps_median: Optional[float]
    faulted_recoverable_frac_ge_threshold: Optional[float]

    # Metric 5: Action rank flip rate (lexicographic survival / >5% cumulative loss margin)
    action_rank_flip_rate: float
    pairwise_rank_flip_rate: float
    survival_flip_frac: float
    loss_margin_flip_frac: float
    median_rel_loss_spread: float

    # Explicit anti-proxy policy metadata
    schema: str = DATA_AUDIT_SCHEMA
    sufficiency_policy: str = SUFFICIENCY_POLICY
    rejected_proxy_metrics: tuple[str, ...] = REJECTED_PROXY_METRICS

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dims"] = list(self.dims)
        d["rejected_proxy_metrics"] = list(self.rejected_proxy_metrics)
        return d


def validate_data_sufficiency_evidence(evidence: Union[DataValueAuditReport, Mapping[str, Any]]) -> dict[str, Any]:
    """Validate that a data-sufficiency/exhaustion claim uses all 5 factual metrics and rejects template/seed proxies."""
    if isinstance(evidence, DataValueAuditReport):
        return {
            "valid": True,
            "policy": evidence.sufficiency_policy,
            "rejected_proxies": list(evidence.rejected_proxy_metrics),
            "factual_metrics_present": list(REQUIRED_FACTUAL_METRICS),
        }
    if not isinstance(evidence, Mapping):
        raise TypeError("evidence must be a DataValueAuditReport or mapping")
    keys = set(evidence.keys())
    proxy_only_keys = {"template_count", "n_templates", "seed_count", "n_seeds"}
    required_keys = {
        "actual_writable_mv_count",
        "effective_response_pair_frac",
        "post_handover_fault_exposure_frac",
        "recoverable_steps_median",
        "action_rank_flip_rate",
    }
    missing = sorted(required_keys - keys)
    if missing:
        if keys & proxy_only_keys:
            raise ValueError(
                f"Rejected proxy-only data sufficiency claim ({sorted(keys & proxy_only_keys)}): "
                f"template count and seed count CANNOT prove data sufficiency or exhaustion; "
                f"missing required factual metrics: {missing}"
            )
        raise ValueError(f"Incomplete factual data audit evidence; missing required metrics: {missing}")
    return {
        "valid": True,
        "policy": SUFFICIENCY_POLICY,
        "rejected_proxies": list(REJECTED_PROXY_METRICS),
        "factual_metrics_present": sorted(required_keys),
    }


def _extract_unit_mv_writable_mask(batch: ProcessBatch) -> torch.Tensor:
    """Return `(B, nmv)` bool mask of statically writable active MVs in canonical MV order."""
    dev = batch.device
    mvm = batch.c["mvm"].to(dev) > 0.5
    slew_ok = batch.c["slew"].to(dev) > 1e-9
    t0 = batch.task(batch.seg_at(0), 0)
    span_ok = (t0["uhi"].to(dev) - t0["ulo"].to(dev)) > 1e-6
    base = mvm & slew_ok & span_ok
    umw = batch.meta.get("unit_mv_writable")
    if isinstance(umw, (list, tuple)) and len(umw) == batch.n:
        flags = torch.tensor(
            [[bool(row[j]) if j < len(row) else True for j in range(batch.nmv)] for row in umw],
            dtype=torch.bool,
            device=dev,
        )
        base = base & flags
    return base


def _fault_stick_mask_at(faults: Optional[FaultSpec], k: int, n: int, nmv: int, dev: torch.device) -> torch.Tensor:
    if faults is None or faults.n_slots == 0:
        return torch.zeros((n, nmv), dtype=torch.bool, device=dev)
    on = faults.active.to(dev) & (int(k) >= faults.k0.to(dev)) & (int(k) < (faults.k0.to(dev) + faults.dur.to(dev)))
    is_stick = (on & (faults.kind.to(dev) == FAULT_STICK))[:, :, None] & faults.mv_mask.to(dev)
    return is_stick.any(dim=1)


def _cap_collapsed_at(batch: ProcessBatch, k: int) -> torch.Tensor:
    dev = batch.device
    if batch.cap is None:
        return torch.zeros((batch.n, batch.nmv), dtype=torch.bool, device=dev)
    cap_on = batch.cap.active_at(int(k)).to(dev)
    collapsed = (batch.cap.cap_hi.to(dev) - batch.cap.cap_lo.to(dev)) <= 1e-6
    return cap_on & collapsed


def _estimate_sensor_noise_floor(batch: ProcessBatch) -> torch.Tensor:
    """Compute per-`(B, ncv)` public observation noise standard deviation in normalized CV coordinates."""
    dev = batch.device
    dt = batch.dtype
    nw = batch.c["nw"].to(device=dev, dtype=dt) if "nw" in batch.c else torch.zeros((batch.n, batch.ncv), device=dev, dtype=dt)
    if "cn_s" in batch.c and "cn_a" in batch.c:
        cn_s = batch.c["cn_s"].to(device=dev, dtype=dt)
        cn_a = batch.c["cn_a"].to(device=dev, dtype=dt).clamp(-0.98, 0.98)
        cn_var = (cn_s * cn_s) / (1.0 - cn_a * cn_a).clamp_min(0.05)
    else:
        cn_var = torch.zeros_like(nw)
    return torch.sqrt((nw * nw + cn_var).clamp_min(0.0))


def _probe_dither_action(
    batch: ProcessBatch,
    state: SimState,
    u_anchor: torch.Tensor,
    t_rel: int,
    *,
    amp_norm: float = 0.025,
) -> torch.Tensor:
    """Construct tiny zero-mean alternating feasible probe action in canonical MV order (`unpermute=False`)."""
    dev = batch.device
    dt = batch.dtype
    seg = batch.seg_at(t_rel)
    t_k = batch.task(seg, t_rel)
    ulo = t_k["ulo"].to(dev, dt)
    uhi = t_k["uhi"].to(dev, dt)
    slew = batch.c["slew"].to(dev, dt).clamp_min(1e-6)
    mvm = batch.c["mvm"].to(dev, dt)

    sign = 1.0 if (int(t_rel) % 2 == 0) else -1.0
    if batch.wiring_spec is not None and state.wiring_state is not None:
        # Wired channels operate in normalized slew steps directly via step_wired
        a = torch.full((batch.n, batch.nmv), 0.12 * sign, dtype=dt, device=dev) * mvm
        return a

    span = (uhi - ulo).clamp_min(0.0)
    step_target = torch.minimum(torch.full_like(span, float(amp_norm)), 0.15 * span)
    # If anchor is near a boundary, nudge inward on odd/even ticks cleanly
    u_hi_t = torch.minimum(u_anchor + step_target, uhi)
    u_lo_t = torch.maximum(u_anchor - step_target, ulo)
    u_des = u_hi_t if sign > 0.0 else u_lo_t
    # Ensure non-zero move if u_des == state.u while span > 0
    alt_des = u_lo_t if sign > 0.0 else u_hi_t
    u_des = torch.where((u_des - state.u).abs() < 1e-6, alt_des, u_des)
    a = ((u_des - state.u) / slew).clamp(-0.5, 0.5) * mvm
    return a


def _run_writable_and_fault_audit(
    batch: ProcessBatch,
    st_ho: SimState,
    *,
    handover_tick: int,
    horizon: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
) -> dict[str, Any]:
    """Run Metrics 1, 3, and 4 on `[handover_tick, handover_tick + horizon)` with exact twin fault comparison."""
    n, nmv, ncv = batch.n, batch.nmv, batch.ncv
    dev = batch.device
    dt = batch.dtype
    H = int(horizon)
    ho = int(handover_tick)
    mvm_static = _extract_unit_mv_writable_mask(batch)
    mvm_active = batch.c["mvm"].to(dev) > 0.5
    rowm_active = batch.c["rowm"].to(dev) > 0.5

    # Scheduled post-handover faults overlapping [ho, ho + H) on active CVs or MVs
    faults = batch.faults
    has_sched_fault = torch.zeros(n, dtype=torch.bool, device=dev)
    last_fault_clear = torch.full((n,), ho, dtype=torch.long, device=dev)
    unit_fault_kinds: list[set[str]] = [set() for _ in range(n)]
    if faults is not None and faults.n_slots > 0:
        f_act = faults.active.to(dev)
        f_k0 = faults.k0.to(dev)
        f_end = f_k0 + faults.dur.to(dev)
        overlap = f_act & (f_k0 < ho + H) & (f_end > ho)
        tgt_cv = (faults.row_mask.to(dev) & rowm_active[:, None, :]).any(dim=-1)
        tgt_mv = (faults.mv_mask.to(dev) & mvm_active[:, None, :]).any(dim=-1)
        valid_ov = overlap & (tgt_cv | tgt_mv)
        has_sched_fault = valid_ov.any(dim=1)
        clear_cand = torch.where(valid_ov, f_end, torch.full_like(f_end, ho))
        last_fault_clear = clear_cand.amax(dim=1)
        # Track fault kinds per unit
        vo_cpu = valid_ov.detach().cpu()
        fk_cpu = faults.kind.detach().cpu()
        for u in range(n):
            for s_i in range(faults.n_slots):
                if bool(vo_cpu[u, s_i].item()):
                    kid = int(fk_cpu[u, s_i].item())
                    if 0 <= kid < len(FAULT_KINDS):
                        unit_fault_kinds[u].add(FAULT_KINDS[kid])

    # Counterfactual clean twin (zero faults) for exact public sensor/readback residual observability
    has_any_faults = bool(has_sched_fault.any().item())
    batch_clean = batch.with_faults(None) if has_any_faults else None
    st_f = st_ho.clone()
    st_c = st_ho.clone() if has_any_faults else None
    u_anchor = st_ho.u.clone()

    is_wired = (batch.wiring_spec is not None) and (st_f.wiring_state is not None)
    if is_wired:
        assert batch.wiring_spec is not None
        delay_t = batch.wiring_spec.delay_ticks.to(dev, torch.long)
        max_delay = int(delay_t.max().item()) if delay_t.numel() > 0 else 0
    else:
        delay_t = torch.zeros((n, nmv), dtype=torch.long, device=dev)
        max_delay = 0

    eligible_hist: list[torch.Tensor] = []
    adopted_hist: list[torch.Tensor] = []
    unwired_writable_counts = torch.zeros((n, nmv), dtype=torch.long, device=dev)

    obs_fault_detected = torch.zeros(n, dtype=torch.bool, device=dev)
    first_stop_tick = torch.full((n,), ho + H, dtype=torch.long, device=dev)

    for step_i in range(H):
        k = ho + step_i
        alive_pre = ~(st_f.fail | st_f.tripped)
        a_probe = _probe_dither_action(batch, st_f, u_anchor, k)

        stick_k = _fault_stick_mask_at(faults, k, n, nmv, dev)
        cap_col_k = _cap_collapsed_at(batch, k)

        prev_adopted = (
            st_f.wiring_state.settled_adopted_count.to(dev).clone()
            if (is_wired and st_f.wiring_state is not None)
            else None
        )
        auth_ok_pre = (
            st_f.wiring_state.remote_auth.to(dev) & (~st_f.wiring_state.local_manual.to(dev))
            if (is_wired and st_f.wiring_state is not None)
            else None
        )
        u_pre = st_f.u.clone()
        xv_pre = st_f.xv.clone()

        st_f_next, _ = step(batch, st_f, a_probe, k, guard_mode=guard_mode, calm=False, unpermute=False)
        newly_stopped = alive_pre & (st_f_next.fail | st_f_next.tripped)
        first_stop_tick = torch.where(newly_stopped, torch.full_like(first_stop_tick, k), first_stop_tick)

        if is_wired:
            assert st_f_next.wiring_state is not None and prev_adopted is not None and auth_ok_pre is not None
            ws_n = st_f_next.wiring_state
            sent_k = ws_n.last_packet_sent.to(dev)
            elig_k = alive_pre[:, None] & mvm_static & auth_ok_pre & (~stick_k) & (~cap_col_k) & sent_k
            ad_inc = (ws_n.settled_adopted_count.to(dev) - prev_adopted) > 0
            ad_ok = alive_pre[:, None] & (~stick_k) & (~cap_col_k) & ad_inc
            eligible_hist.append(elig_k)
            adopted_hist.append(ad_ok)
        else:
            u_moved = (st_f_next.u - u_pre).abs() > 1e-7
            xv_moved = (st_f_next.xv - xv_pre).abs() > 1e-7
            # Count slot as writable when active, authorized, not stuck, and command accepted into actuator state
            # (allow positioner lag / small stiction on the first tick if u accepted & not stuck)
            accepted_u = u_moved & (xv_moved | (batch.c["aa"].to(dev) > 0.0) | (~stick_k))
            wr_k = alive_pre[:, None] & mvm_static & (~stick_k) & (~cap_col_k) & accepted_u
            unwired_writable_counts = unwired_writable_counts + wr_k.to(torch.long)

        if has_any_faults and batch_clean is not None and st_c is not None:
            st_c_next, _ = step(batch_clean, st_c, a_probe, k, guard_mode=guard_mode, calm=False, unpermute=False)
            obs_f = observe(batch, st_f_next, k + 1, obs_version="v3")
            obs_c = observe(batch_clean, st_c_next, k + 1, obs_version="v3")
            cm = (obs_c["cv_mask"] > 0.5).to(dev)
            known_diff = (((obs_f["cv_known"] - obs_c["cv_known"]).abs() > 0.5) & cm).any(dim=-1)
            cv_diff = (((obs_f["cv_value"] - obs_c["cv_value"]).abs() * cm.to(obs_f["cv_value"].dtype)).amax(dim=-1)) > 1e-4
            rb_diff = torch.zeros(n, dtype=torch.bool, device=dev)
            if "mv_achieved" in obs_f and "mv_ach_known" in obs_f and "mv_achieved" in obs_c and "mv_ach_known" in obs_c:
                both_k = ((obs_f["mv_ach_known"] > 0.5) & (obs_c["mv_ach_known"] > 0.5)).to(dev)
                rb_diff = (((obs_f["mv_achieved"] - obs_c["mv_achieved"]).abs() * both_k.to(obs_f["mv_achieved"].dtype)).amax(dim=-1)) > 1e-4
            obs_fault_detected = obs_fault_detected | (alive_pre & (known_diff | cv_diff | rb_diff))
            st_c = st_c_next

        st_f = st_f_next

    # Flush any in-flight wired packets sent during [ho, ho + H) to observe exact settlement verdict
    if is_wired and max_delay > 0:
        zero_a = torch.zeros((n, nmv), dtype=dt, device=dev)
        for d_i in range(max_delay):
            k = ho + H + d_i
            alive_pre = ~(st_f.fail | st_f.tripped)
            stick_k = _fault_stick_mask_at(faults, k, n, nmv, dev)
            cap_col_k = _cap_collapsed_at(batch, k)
            assert st_f.wiring_state is not None
            prev_adopted = st_f.wiring_state.settled_adopted_count.to(dev).clone()
            st_f_next, _ = step(batch, st_f, zero_a, k, guard_mode=guard_mode, calm=False, unpermute=False)
            assert st_f_next.wiring_state is not None
            ad_inc = (st_f_next.wiring_state.settled_adopted_count.to(dev) - prev_adopted) > 0
            ad_ok = alive_pre[:, None] & (~stick_k) & (~cap_col_k) & ad_inc
            adopted_hist.append(ad_ok)
            st_f = st_f_next

    if is_wired:
        elig_stack = torch.stack(eligible_hist, dim=0)    # (H, B, nmv)
        adopt_stack = torch.stack(adopted_hist, dim=0)    # (H + max_delay, B, nmv)
        t_base = torch.arange(H, dtype=torch.long, device=dev)[:, None, None]  # (H, 1, 1)
        t_settle = (t_base + delay_t[None, :, :]).clamp_max(adopt_stack.shape[0] - 1)
        matched_adopt = torch.gather(adopt_stack, 0, t_settle)
        per_unit_mv_writable = (elig_stack & matched_adopt).to(torch.long).sum(dim=0)  # (B, nmv)
    else:
        per_unit_mv_writable = unwired_writable_counts

    per_unit_writable = per_unit_mv_writable.sum(dim=1)  # (B,)
    total_writable = int(per_unit_writable.sum().item())
    total_active_slots = int(mvm_active.to(torch.long).sum().item()) * H
    writable_frac = float(total_writable) / float(max(total_active_slots, 1))

    exposed_mask = has_sched_fault & obs_fault_detected
    sched_cnt = int(has_sched_fault.to(torch.long).sum().item())
    exposed_cnt = int(exposed_mask.to(torch.long).sum().item())
    kind_counts: dict[str, int] = {fk: 0 for fk in FAULT_KINDS}
    exp_cpu = exposed_mask.detach().cpu().tolist()
    for u, is_exp in enumerate(exp_cpu):
        if is_exp:
            for fk in unit_fault_kinds[u]:
                kind_counts[fk] = kind_counts.get(fk, 0) + 1

    # Recoverable window steps: remaining live ticks after last fault clears within [ho, ho + H)
    clear_clamped = last_fault_clear.clamp(ho, ho + H)
    rec_steps = (first_stop_tick - clear_clamped).clamp_min(0).to(torch.float64)

    return {
        "actual_writable_mv_count": total_writable,
        "total_active_mv_slots": total_active_slots,
        "writable_mv_frac": writable_frac,
        "per_unit_writable": per_unit_writable.detach().cpu().numpy().astype(np.float64),
        "scheduled_fault_units": sched_cnt,
        "exposed_fault_units": exposed_cnt,
        "unobservable_fault_units": max(0, sched_cnt - exposed_cnt),
        "post_handover_fault_exposure_frac": float(exposed_cnt) / float(max(n, 1)),
        "exposed_fault_kind_counts": kind_counts,
        "has_sched_fault": has_sched_fault.detach().cpu().numpy().astype(bool),
        "rec_steps": rec_steps.detach().cpu().numpy().astype(np.float64),
    }


def _run_effective_response_audit(
    batch: ProcessBatch,
    st_ho: SimState,
    *,
    handover_tick: int,
    resp_horizon: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
) -> dict[str, Any]:
    """Run Metric 2 (causal positive / negative / inverse-response / unresponsive `(CV, MV)` pairs) + empirical `tau/dt`."""
    n, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev = batch.device
    dt = batch.dtype
    R = max(6, int(resp_horizon))
    ho = int(handover_tick)

    prc_mask = (batch.c["prc"].to(dev) > 0.5) & (batch.c["rowm"].to(dev) > 0.5)  # (B, ncv)
    mvm_mask = batch.c["mvm"].to(dev) > 0.5                                     # (B, nmv)
    noise_std = _estimate_sensor_noise_floor(batch)                             # (B, ncv)
    eps_mat = torch.maximum(torch.full_like(noise_std, 1e-3), 3.0 * noise_std)  # (B, ncv)

    # Calm baseline rollout from exact st_ho
    st_b = st_ho.clone()
    zero_a = torch.zeros((n, nmv), dtype=dt, device=dev)
    y_base_list: list[torch.Tensor] = []
    u_base_list: list[torch.Tensor] = []
    sp_base_list: list[torch.Tensor] = []
    is_wired = (batch.wiring_spec is not None) and (st_ho.wiring_state is not None)
    for t_i in range(R):
        st_b, _ = step(batch, st_b, zero_a, ho + t_i, guard_mode=guard_mode, calm=True, unpermute=False)
        y_base_list.append(st_b.yt.clone())
        u_base_list.append(st_b.xv.clone())
        if is_wired and st_b.wiring_state is not None:
            sp_base_list.append(st_b.wiring_state.effective_sp.to(dev, dt).clone())
    y_base = torch.stack(y_base_list, dim=0)  # (R, B, ncv)
    u_base = torch.stack(u_base_list, dim=0)  # (R, B, nmv)
    sp_base = torch.stack(sp_base_list, dim=0) if sp_base_list else None

    # Per-channel causal step perturbation
    n_active_pairs = 0
    n_pos = 0
    n_neg = 0
    n_inv = 0
    n_unresp = 0
    tau_samples_per_unit: list[list[float]] = [[] for _ in range(n)]

    t_late_len = max(3, R // 6)
    t_early_end = max(2, (3 * R) // 4)
    max_step_pulses = 2

    for j in range(nmv):
        col_active = mvm_mask[:, j]
        if not bool(col_active.any().item()):
            continue
        # Pick feasible step sign per unit from handover position
        dir_sign = torch.where(st_ho.u[:, j] < 0.78, torch.ones(n, dtype=dt, device=dev), -torch.ones(n, dtype=dt, device=dev))
        st_p = st_ho.clone()
        y_p_list: list[torch.Tensor] = []
        u_p_list: list[torch.Tensor] = []
        sp_p_list: list[torch.Tensor] = []
        sent_cnt = torch.zeros(n, dtype=torch.long, device=dev)
        for t_i in range(R):
            need_pulse = col_active & (sent_cnt < max_step_pulses)
            a_p = torch.zeros((n, nmv), dtype=dt, device=dev)
            a_p[:, j] = 0.85 * dir_sign * need_pulse.to(dt)
            st_p, _ = step(batch, st_p, a_p, ho + t_i, guard_mode=guard_mode, calm=True, unpermute=False)
            if is_wired and st_p.wiring_state is not None:
                sent_cnt = sent_cnt + st_p.wiring_state.last_packet_sent[:, j].to(torch.long)
            else:
                sent_cnt = sent_cnt + need_pulse.to(torch.long)
            y_p_list.append(st_p.yt.clone())
            u_p_list.append(st_p.xv.clone())
            if is_wired and st_p.wiring_state is not None:
                sp_p_list.append(st_p.wiring_state.effective_sp.to(dev, dt).clone())
        y_pert = torch.stack(y_p_list, dim=0)  # (R, B, ncv)
        u_pert = torch.stack(u_p_list, dim=0)  # (R, B, nmv)

        du_xv = (u_pert[:, :, j] - u_base[:, :, j]).abs().amax(dim=0)  # (B,)
        if is_wired and sp_base is not None and sp_p_list:
            sp_pert = torch.stack(sp_p_list, dim=0)
            du_sp = (sp_pert[:, :, j] - sp_base[:, :, j]).abs().amax(dim=0)
            du_eff = torch.maximum(du_xv, du_sp)
        else:
            du_eff = du_xv

        # Signed causal response dy for positive unit move
        dy_all = (y_pert - y_base) * dir_sign[None, :, None]  # (R, B, ncv)

        dy_np = dy_all.detach().cpu().numpy()
        eps_np = eps_mat.detach().cpu().numpy()
        prc_np = prc_mask.detach().cpu().numpy()
        col_np = col_active.detach().cpu().numpy()
        du_np = du_eff.detach().cpu().numpy()
        fail_np = (st_p.fail | st_p.tripped).detach().cpu().numpy()

        for u in range(n):
            if not col_np[u]:
                continue
            for c_i in range(ncv):
                if not prc_np[u, c_i]:
                    continue
                n_active_pairs += 1
                eps_uc = float(eps_np[u, c_i])
                if float(du_np[u]) <= 1e-6:
                    n_unresp += 1
                    continue
                traj = dy_np[:, u, c_i]
                if not np.all(np.isfinite(traj)):
                    traj = np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)
                peak_pos = float(np.max(traj))
                peak_neg = float(np.min(traj))
                peak_abs = max(abs(peak_pos), abs(peak_neg))
                if peak_abs <= eps_uc:
                    n_unresp += 1
                    continue

                dy_end = float(np.mean(traj[-t_late_len:]))
                early = traj[:t_early_end]
                is_inv = False
                if abs(dy_end) > eps_uc:
                    opp = early * dy_end < 0.0
                    if np.any(opp):
                        max_opp = float(np.max(np.abs(early[opp])))
                        if max_opp > max(eps_uc, 0.05 * abs(dy_end)):
                            is_inv = True
                elif (peak_pos > eps_uc) and (abs(peak_neg) > eps_uc):
                    is_inv = True

                # Estimate empirical t63 time constant in ticks on clean non-failing responses
                if not fail_np[u] and abs(dy_end) > eps_uc:
                    reached = np.nonzero(np.sign(dy_end) * traj >= 0.632 * abs(dy_end))[0]
                    if reached.size > 0:
                        tau_samples_per_unit[u].append(float(reached[0] + 1))

                if is_inv:
                    n_inv += 1
                elif dy_end > eps_uc or (abs(dy_end) <= eps_uc and peak_pos >= abs(peak_neg)):
                    n_pos += 1
                else:
                    n_neg += 1

    # Fallback tau/dt per unit from P0["p1r"] when empirical step response has no settled samples
    P0 = batch.params(batch.seg_at(ho), ho)
    p1r_np = P0["p1r"].detach().cpu().numpy() if "p1r" in P0 else None
    tau_ticks = np.zeros(n, dtype=np.float64)
    for u in range(n):
        if tau_samples_per_unit[u]:
            tau_ticks[u] = float(np.clip(np.median(tau_samples_per_unit[u]), 1.0, float(R)))
        elif p1r_np is not None:
            active_poles = np.abs(p1r_np[u])
            valid_p = active_poles[active_poles > 1e-4]
            if valid_p.size > 0:
                tau_ticks[u] = float(np.clip(1.0 / float(np.median(valid_p)), 1.0, 120.0))
            else:
                tau_ticks[u] = 10.0
        else:
            tau_ticks[u] = 10.0

    n_eff = n_pos + n_neg + n_inv
    denom = float(max(n_active_pairs, 1))
    return {
        "active_cv_mv_pairs": n_active_pairs,
        "effective_response_pair_count": n_eff,
        "effective_response_pair_frac": float(n_eff) / denom,
        "positive_pair_count": n_pos,
        "positive_pair_frac": float(n_pos) / denom,
        "negative_pair_count": n_neg,
        "negative_pair_frac": float(n_neg) / denom,
        "inverse_response_pair_count": n_inv,
        "inverse_response_pair_frac": float(n_inv) / denom,
        "unresponsive_pair_count": n_unresp,
        "unresponsive_pair_frac": float(n_unresp) / denom,
        "tau_ticks": tau_ticks,
    }


def _build_probe_directions(n_probes: int, nmv: int, seed: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
    """Construct `n_probes` deterministic local candidate action direction vectors of shape `(nmv,)`."""
    P = max(2, int(n_probes))
    dirs: list[torch.Tensor] = []
    # 0: Hold (zero perturbation)
    dirs.append(torch.zeros(nmv, dtype=dtype, device=device))
    # 1: Uniform positive local nudge
    if P >= 2:
        dirs.append(torch.full((nmv,), 0.40, dtype=dtype, device=device))
    # 2: Uniform negative local nudge
    if P >= 3:
        dirs.append(torch.full((nmv,), -0.40, dtype=dtype, device=device))
    # 3: Alternating sign orthogonal direction
    if P >= 4:
        alt = torch.tensor([0.40 if (j % 2 == 0) else -0.40 for j in range(nmv)], dtype=dtype, device=device)
        dirs.append(alt)
    # 4+: Deterministic SplitMix64 Rademacher local perturbations
    for p_i in range(4, P):
        vals = []
        for j in range(nmv):
            h = splitmix64_u64((int(seed) << 16) ^ (p_i * 1315423911) ^ (j * 2654435761))
            vals.append(0.40 if (h & 1) == 0 else -0.40)
        dirs.append(torch.tensor(vals, dtype=dtype, device=device))
    return dirs


def _run_action_rank_flip_audit(
    batch: ProcessBatch,
    st_ho: SimState,
    *,
    handover_tick: int,
    rank_horizon: int,
    n_action_probes: int,
    seed: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    margin_rel_threshold: float = 0.05,
    margin_abs_floor: float = 1e-3,
) -> dict[str, Any]:
    """Run Metric 5: identical handover state + identical disturbances -> lexicographic outcome rank-flip rate."""
    n, nmv = batch.n, batch.nmv
    dev = batch.device
    dt = batch.dtype
    H = max(4, int(rank_horizon))
    ho = int(handover_tick)
    mvm = batch.c["mvm"].to(dev, dt)

    dirs = _build_probe_directions(n_action_probes, nmv, seed, dev, dt)
    P = len(dirs)
    nudge_len = max(4, min(14, H // 4))

    cum_losses = np.zeros((P, n), dtype=np.float64)
    survived = np.zeros((P, n), dtype=bool)

    for p_i, dvec in enumerate(dirs):
        st = st_ho.clone()
        losses_t: list[torch.Tensor] = []
        fails_t: list[torch.Tensor] = []
        trips_t: list[torch.Tensor] = []
        a_active = dvec[None, :].expand(n, nmv) * mvm
        zero_a = torch.zeros((n, nmv), dtype=dt, device=dev)
        for step_i in range(H):
            a_k = a_active if step_i < nudge_len else zero_a
            st, out = step(batch, st, a_k, ho + step_i, guard_mode=guard_mode, calm=False, unpermute=False)
            losses_t.append(out.loss.detach().to(torch.float64))
            fails_t.append(out.fail.detach().to(torch.bool))
            trips_t.append(out.trip.detach().to(torch.bool))
        sl = torch.stack(losses_t, dim=0)
        fm = torch.stack(fails_t, dim=0)
        tm = torch.stack(trips_t, dim=0)
        wl = window_loss(sl, fm, tm, k_first=0).detach().cpu().numpy()
        any_bad = (fm | tm).any(dim=0).detach().cpu().numpy()
        cum_losses[p_i] = wl
        survived[p_i] = ~any_bad

    unit_flipped = np.zeros(n, dtype=bool)
    surv_flipped = np.zeros(n, dtype=bool)
    loss_flipped = np.zeros(n, dtype=bool)
    rel_spreads = np.zeros(n, dtype=np.float64)

    pair_flips = 0
    pair_total = 0

    for u in range(n):
        s_u = survived[:, u]
        l_u = cum_losses[:, u]
        has_surv_flip = bool(np.any(s_u) and not np.all(s_u))
        surv_flipped[u] = has_surv_flip

        surv_losses = l_u[s_u]
        if surv_losses.size >= 2:
            l_min = float(np.min(surv_losses))
            l_max = float(np.max(surv_losses))
            rel_sp = (l_max - l_min) / max(l_min, 1e-4)
            rel_spreads[u] = rel_sp
            has_loss_flip = bool((rel_sp > float(margin_rel_threshold)) and ((l_max - l_min) > float(margin_abs_floor)))
        else:
            rel_spreads[u] = 0.0
            has_loss_flip = False
        loss_flipped[u] = has_loss_flip
        unit_flipped[u] = has_surv_flip or has_loss_flip

        for a_i in range(P):
            for b_i in range(a_i + 1, P):
                pair_total += 1
                if bool(s_u[a_i]) != bool(s_u[b_i]):
                    pair_flips += 1
                elif bool(s_u[a_i]) and bool(s_u[b_i]):
                    la, lb = float(l_u[a_i]), float(l_u[b_i])
                    diff = abs(la - lb)
                    if (diff / max(min(la, lb), 1e-4) > float(margin_rel_threshold)) and (diff > float(margin_abs_floor)):
                        pair_flips += 1

    return {
        "action_rank_flip_rate": float(np.mean(unit_flipped)) if n > 0 else 0.0,
        "pairwise_rank_flip_rate": float(pair_flips) / float(max(pair_total, 1)),
        "survival_flip_frac": float(np.mean(surv_flipped)) if n > 0 else 0.0,
        "loss_margin_flip_frac": float(np.mean(loss_flipped)) if n > 0 else 0.0,
        "median_rel_loss_spread": float(np.median(rel_spreads)) if n > 0 else 0.0,
    }


@torch.no_grad()
def audit_batch_data_value(
    batch: Union[ProcessBatch, HflashWorkOrder],
    *,
    handover_tick: int = 0,
    horizon: int = 256,
    n_action_probes: int = 4,
    seed: int = 584,
    label: Optional[str] = None,
    initial_state: Optional[SimState] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive_fast",
    response_horizon: Optional[int] = None,
    rank_horizon: Optional[int] = None,
) -> DataValueAuditReport:
    """Compute all 5 factual data-value metrics on any Hflash `ProcessBatch` or `HflashWorkOrder`.

    Explicitly rejects template counts and random seed counts as data-sufficiency proofs.
    """
    if isinstance(batch, HflashWorkOrder):
        pb = batch.batch
        st_start = initial_state.clone() if initial_state is not None else batch.initial_state.clone()
        eff_label = label if label is not None else f"{batch.recipe.partition_family}:{batch.recipe.partition_topology}"
    elif isinstance(batch, ProcessBatch):
        pb = batch
        st_start = initial_state.clone() if initial_state is not None else reset(pb, calm=False)
        eff_label = label if label is not None else str(pb.meta.get("label", pb.meta.get("plant_names", ("batch",))[0] if isinstance(pb.meta.get("plant_names"), (list, tuple)) and pb.meta.get("plant_names") else "process_batch"))
    else:
        raise TypeError(f"Expected ProcessBatch or HflashWorkOrder, got {type(batch).__name__}")

    ho = int(handover_tick)
    H = int(horizon)
    P_probes = int(n_action_probes)
    if ho < 0:
        raise ValueError(f"handover_tick must be >= 0, got {handover_tick}")
    if H < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if P_probes < 2:
        raise ValueError(f"n_action_probes must be >= 2, got {n_action_probes}")

    # Advance neutrally to handover_tick if > 0
    st_ho = st_start.clone()
    if ho > 0:
        zero_a = torch.zeros((pb.n, pb.nmv), dtype=pb.dtype, device=pb.device)
        for k_pre in range(ho):
            st_ho, _ = step(pb, st_ho, zero_a, k_pre, guard_mode=guard_mode, calm=False, unpermute=False)

    # 1, 3, 4: Actual writable MV slots, post-handover fault exposure, recoverable steps
    m134 = _run_writable_and_fault_audit(pb, st_ho, handover_tick=ho, horizon=H, guard_mode=guard_mode)

    # Determine max dead time across active (CV, MV) pairs so long-delay/RHP families are never truncated
    max_dead_ticks = 0.0
    P_ho = pb.params(pb.seg_at(ho), ho)
    if "dead" in P_ho and pb.nmv > 0:
        prc_m = (pb.c["prc"].to(pb.device) > 0.5) & (pb.c["rowm"].to(pb.device) > 0.5)
        mvm_m = pb.c["mvm"].to(pb.device) > 0.5
        dead_mv = P_ho["dead"][:, :, : pb.nmv].to(pb.device) * (prc_m[:, :, None] & mvm_m[:, None, :]).to(P_ho["dead"].dtype)
        phi_min = st_ho.phi.to(pb.device).clamp_min(0.33)[:, None, None]
        if dead_mv.numel() > 0:
            max_dead_ticks = float((dead_mv / phi_min).amax().item())

    # 2: Effective causal response directions (+ empirical tau/dt)
    auto_resp_h = min(H, max(48, min(140, int(math.ceil(max_dead_ticks)) + 48)))
    resp_h = int(response_horizon) if response_horizon is not None else auto_resp_h
    m2 = _run_effective_response_audit(pb, st_ho, handover_tick=ho, resp_horizon=resp_h, guard_mode=guard_mode)

    # Metric 4 threshold completion: frac >= max(64, 3 * tau / dt)
    rec_steps = m134["rec_steps"]
    tau_ticks = m2["tau_ticks"]
    thresh = np.maximum(64.0, np.ceil(3.0 * tau_ticks))
    ge_thresh = rec_steps >= thresh
    has_sched_fault = m134["has_sched_fault"]
    if bool(np.any(has_sched_fault)):
        faulted_rec_med: Optional[float] = float(np.median(rec_steps[has_sched_fault]))
        faulted_rec_frac: Optional[float] = float(np.mean(ge_thresh[has_sched_fault]))
    else:
        faulted_rec_med = None
        faulted_rec_frac = None

    # 5: Action rank flip rate from identical handover states
    auto_rk_h = min(H, max(64, min(140, int(math.ceil(max_dead_ticks)) + 40)))
    rk_h = int(rank_horizon) if rank_horizon is not None else auto_rk_h
    m5 = _run_action_rank_flip_audit(
        pb,
        st_ho,
        handover_tick=ho,
        rank_horizon=rk_h,
        n_action_probes=P_probes,
        seed=int(seed),
        guard_mode=guard_mode,
    )

    per_u_wr = m134["per_unit_writable"]
    return DataValueAuditReport(
        label=str(eff_label),
        n_units=int(pb.n),
        dims=(int(pb.ncv), int(pb.nmv), int(pb.nd), int(pb.nq)),
        handover_tick=ho,
        horizon=H,
        n_action_probes=P_probes,
        seed=int(seed),
        actual_writable_mv_count=int(m134["actual_writable_mv_count"]),
        total_active_mv_slots=int(m134["total_active_mv_slots"]),
        writable_mv_frac=float(m134["writable_mv_frac"]),
        writable_mv_per_unit_mean=float(np.mean(per_u_wr)) if per_u_wr.size else 0.0,
        writable_mv_per_unit_p10=float(np.percentile(per_u_wr, 10)) if per_u_wr.size else 0.0,
        active_cv_mv_pairs=int(m2["active_cv_mv_pairs"]),
        effective_response_pair_count=int(m2["effective_response_pair_count"]),
        effective_response_pair_frac=float(m2["effective_response_pair_frac"]),
        positive_pair_count=int(m2["positive_pair_count"]),
        positive_pair_frac=float(m2["positive_pair_frac"]),
        negative_pair_count=int(m2["negative_pair_count"]),
        negative_pair_frac=float(m2["negative_pair_frac"]),
        inverse_response_pair_count=int(m2["inverse_response_pair_count"]),
        inverse_response_pair_frac=float(m2["inverse_response_pair_frac"]),
        unresponsive_pair_count=int(m2["unresponsive_pair_count"]),
        unresponsive_pair_frac=float(m2["unresponsive_pair_frac"]),
        scheduled_post_handover_fault_units=int(m134["scheduled_fault_units"]),
        exposed_fault_units=int(m134["exposed_fault_units"]),
        unobservable_fault_units=int(m134["unobservable_fault_units"]),
        post_handover_fault_exposure_frac=float(m134["post_handover_fault_exposure_frac"]),
        exposed_fault_kind_counts=dict(m134["exposed_fault_kind_counts"]),
        recoverable_steps_p10=float(np.percentile(rec_steps, 10)) if rec_steps.size else 0.0,
        recoverable_steps_median=float(np.median(rec_steps)) if rec_steps.size else 0.0,
        recoverable_steps_mean=float(np.mean(rec_steps)) if rec_steps.size else 0.0,
        recoverable_steps_min=float(np.min(rec_steps)) if rec_steps.size else 0.0,
        recoverable_steps_max=float(np.max(rec_steps)) if rec_steps.size else 0.0,
        recoverable_threshold_median=float(np.median(thresh)) if thresh.size else 64.0,
        recoverable_frac_ge_threshold=float(np.mean(ge_thresh)) if ge_thresh.size else 0.0,
        faulted_recoverable_steps_median=faulted_rec_med,
        faulted_recoverable_frac_ge_threshold=faulted_rec_frac,
        action_rank_flip_rate=float(m5["action_rank_flip_rate"]),
        pairwise_rank_flip_rate=float(m5["pairwise_rank_flip_rate"]),
        survival_flip_frac=float(m5["survival_flip_frac"]),
        loss_margin_flip_frac=float(m5["loss_margin_flip_frac"]),
        median_rel_loss_spread=float(m5["median_rel_loss_spread"]),
    )


def format_data_audit_table(reports: Sequence[DataValueAuditReport]) -> str:
    """Format a sequence of `DataValueAuditReport` objects as a crisp Markdown 5-metric table."""
    header = (
        "| Dataset / Family | N | Writable MV Slots (Frac) | Eff Resp (+ / - / Inv / Unresp) | "
        "Post-HO Fault Exposure | Recov Steps p10/Med/Mean (>=Thr) | Action Rank Flip (Pairwise) |"
    )
    sep = "|---|---:|---:|---|---:|---:|---:|"
    lines = [header, sep]
    for r in reports:
        m1 = f"{r.actual_writable_mv_count}/{r.total_active_mv_slots} ({r.writable_mv_frac * 100:.1f}%)"
        m2 = (
            f"{r.effective_response_pair_count}/{r.active_cv_mv_pairs} ({r.effective_response_pair_frac * 100:.1f}%) "
            f"[+{r.positive_pair_count}/-{r.negative_pair_count}/~{r.inverse_response_pair_count}/0:{r.unresponsive_pair_count}]"
        )
        m3 = f"{r.exposed_fault_units}/{r.n_units} ({r.post_handover_fault_exposure_frac * 100:.1f}%, sched={r.scheduled_post_handover_fault_units})"
        m4 = (
            f"{r.recoverable_steps_p10:.0f}/{r.recoverable_steps_median:.0f}/{r.recoverable_steps_mean:.1f} "
            f"({r.recoverable_frac_ge_threshold * 100:.1f}% >= {r.recoverable_threshold_median:.0f})"
        )
        m5 = f"{r.action_rank_flip_rate * 100:.1f}% ({r.pairwise_rank_flip_rate * 100:.1f}%)"
        lines.append(f"| {r.label} | {r.n_units} | {m1} | {m2} | {m3} | {m4} | {m5} |")
    return "\n".join(lines)


__all__ = [
    "DATA_AUDIT_SCHEMA",
    "REJECTED_PROXY_METRICS",
    "REQUIRED_FACTUAL_METRICS",
    "SUFFICIENCY_POLICY",
    "DataValueAuditReport",
    "audit_batch_data_value",
    "format_data_audit_table",
    "validate_data_sufficiency_evidence",
]
