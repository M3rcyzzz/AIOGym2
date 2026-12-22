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
  5. `action_discriminability_rate`:
       Single-plant sanity screen (NOT cross-condition rank flip!): from an identical handover
       state on one plant, fraction of units where deterministic local candidate action
       perturbations produce distinct lexicographic outcomes (survival OR >5% cumulative loss
       margin), screening out dead/degenerate tasks where actions make no difference.

For true **two-condition strict rank inversion** (`cross_condition_strict_inversion_rate`),
use `evaluate_cross_condition_strict_inversion(...)` and the pure-Hflash fast-vs-slow
transport-delay benchmark suite (`run_cross_condition_inversion_benchmark_suite(...)`), which
evaluates shared candidate action pairs `(a1, a2)` across paired conditions `(cond_A, cond_B)`
with strictly disjoint denominators (`strict_inversion_count`, `same_order_count`, `tie_count`,
`infeasible_count`) and explicit public-history lookback window identifiability.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from hflash.bench.loss import window_loss
from hflash.core.step import observe, reset, step
from hflash.core.types import (
    DMAX,
    FAULT_KINDS,
    FAULT_STICK,
    FaultSpec,
    ProcessBatch,
    SimState,
)
from hflash.plants import prior as PR
from hflash.wiring import SETTLE_REJECTED_AUTH
from hflash.work_order import HflashWorkOrder, splitmix64_u64

DATA_AUDIT_SCHEMA: str = "hflash-data-value-audit/1.0"
SUFFICIENCY_POLICY: str = "factual_5_metric_only_template_and_seed_count_rejected"
REJECTED_PROXY_METRICS: tuple[str, ...] = ("template_count", "seed_count")
REQUIRED_FACTUAL_METRICS: tuple[str, ...] = (
    "actual_writable_mv_count",
    "effective_response_directions",
    "post_handover_fault_exposure",
    "recoverable_window_steps",
    "action_discriminability_rate",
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

    # Metric 5: Single-plant action discriminability (screens out dead/degenerate tasks; NOT cross-condition rank flip)
    action_discriminability_rate: float
    pairwise_action_discriminability_rate: float
    survival_discriminability_frac: float
    loss_margin_discriminability_frac: float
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
        "action_discriminability_rate",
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


def _run_action_discriminability_audit(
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
    """Run Metric 5 (single-plant action discriminability): screens out dead tasks where candidate actions make no difference.

    NOTE: This is strictly a single-plant discriminability screen (comparing candidate actions on
    the SAME plant/condition), NOT cross-condition strict rank inversion. For true two-condition
    strict rank inversion across `(cond_A, cond_B)`, use `evaluate_cross_condition_strict_inversion`.
    """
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

    unit_discrim = np.zeros(n, dtype=bool)
    surv_discrim = np.zeros(n, dtype=bool)
    loss_discrim = np.zeros(n, dtype=bool)
    rel_spreads = np.zeros(n, dtype=np.float64)

    pair_discrim = 0
    pair_total = 0

    for u in range(n):
        s_u = survived[:, u]
        l_u = cum_losses[:, u]
        has_surv_diff = bool(np.any(s_u) and not np.all(s_u))
        surv_discrim[u] = has_surv_diff

        surv_losses = l_u[s_u]
        if surv_losses.size >= 2:
            l_min = float(np.min(surv_losses))
            l_max = float(np.max(surv_losses))
            rel_sp = (l_max - l_min) / max(l_min, 1e-4)
            rel_spreads[u] = rel_sp
            has_loss_diff = bool((rel_sp > float(margin_rel_threshold)) and ((l_max - l_min) > float(margin_abs_floor)))
        else:
            rel_spreads[u] = 0.0
            has_loss_diff = False
        loss_discrim[u] = has_loss_diff
        unit_discrim[u] = has_surv_diff or has_loss_diff

        for a_i in range(P):
            for b_i in range(a_i + 1, P):
                pair_total += 1
                if bool(s_u[a_i]) != bool(s_u[b_i]):
                    pair_discrim += 1
                elif bool(s_u[a_i]) and bool(s_u[b_i]):
                    la, lb = float(l_u[a_i]), float(l_u[b_i])
                    diff = abs(la - lb)
                    if (diff / max(min(la, lb), 1e-4) > float(margin_rel_threshold)) and (diff > float(margin_abs_floor)):
                        pair_discrim += 1

    return {
        "action_discriminability_rate": float(np.mean(unit_discrim)) if n > 0 else 0.0,
        "pairwise_action_discriminability_rate": float(pair_discrim) / float(max(pair_total, 1)),
        "survival_discriminability_frac": float(np.mean(surv_discrim)) if n > 0 else 0.0,
        "loss_margin_discriminability_frac": float(np.mean(loss_discrim)) if n > 0 else 0.0,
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

    # 5: Single-plant action discriminability from identical handover states
    auto_rk_h = min(H, max(64, min(140, int(math.ceil(max_dead_ticks)) + 40)))
    rk_h = int(rank_horizon) if rank_horizon is not None else auto_rk_h
    m5 = _run_action_discriminability_audit(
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
        action_discriminability_rate=float(m5["action_discriminability_rate"]),
        pairwise_action_discriminability_rate=float(m5["pairwise_action_discriminability_rate"]),
        survival_discriminability_frac=float(m5["survival_discriminability_frac"]),
        loss_margin_discriminability_frac=float(m5["loss_margin_discriminability_frac"]),
        median_rel_loss_spread=float(m5["median_rel_loss_spread"]),
    )


def format_data_audit_table(reports: Sequence[DataValueAuditReport]) -> str:
    """Format a sequence of `DataValueAuditReport` objects as a crisp Markdown 5-metric table."""
    header = (
        "| Dataset / Family | N | Writable MV Slots (Frac) | Eff Resp (+ / - / Inv / Unresp) | "
        "Post-HO Fault Exposure | Recov Steps p10/Med/Mean (>=Thr) | Action Discrim (Pairwise) |"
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
        m5 = f"{r.action_discriminability_rate * 100:.1f}% ({r.pairwise_action_discriminability_rate * 100:.1f}%)"
        lines.append(f"| {r.label} | {r.n_units} | {m1} | {m2} | {m3} | {m4} | {m5} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# True Two-Condition Cross-Condition Strict Rank Inversion Audit (#584 Bug 3B)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CrossConditionInversionReport:
    """Structured report for true two-condition strict rank inversion with disjoint denominators."""

    case_name: str
    n_condition_pairs: int
    n_action_pairs: int
    handover_tick: int
    eval_horizon: int
    tie_eps: float

    # Strictly disjoint counts summing to total_pairs:
    total_pairs: int
    comparable_pairs: int
    strict_inversion_count: int
    same_order_count: int
    tie_count: int
    infeasible_count: int

    # Explicit rates:
    strict_inversion_rate: float            # strict_inversion_count / max(1, comparable_pairs)
    strict_inversion_over_all_pairs: float  # strict_inversion_count / max(1, total_pairs)
    tie_rate: float                         # tie_count / max(1, total_pairs)
    infeasible_rate: float                  # infeasible_count / max(1, total_pairs)

    # Public-history identifiability across lookback windows:
    handover_state_max_diff: Optional[float] = None
    history_window_max_diff: dict[int, float] = field(default_factory=dict)
    history_identifiable: dict[int, bool] = field(default_factory=dict)
    public_history_identifiable_inversion_by_window: dict[int, float] = field(default_factory=dict)
    public_history_identifiable_inversion_rate: Optional[float] = None

    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_action_schedule(
    act: torch.Tensor,
    *,
    n: int,
    nmv: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize candidate action tensor to shape `(H_act, n, nmv)`."""
    t = torch.as_tensor(act, dtype=dtype, device=device)
    if t.ndim == 1:
        if t.shape[0] != nmv:
            raise ValueError(f"Expected action dim {nmv}, got shape {tuple(t.shape)}")
        return t[None, None, :].expand(1, n, nmv).contiguous()
    if t.ndim == 2:
        if t.shape == (n, nmv):
            return t[None, :, :].contiguous()
        if t.shape[1] == nmv:
            return t[:, None, :].expand(t.shape[0], n, nmv).contiguous()
        raise ValueError(f"Incompatible 2D action shape {tuple(t.shape)} for (n={n}, nmv={nmv})")
    if t.ndim == 3 and t.shape[1] == n and t.shape[2] == nmv:
        return t.contiguous()
    raise ValueError(f"Expected 1D/2D/3D action tensor compatible with (n={n}, nmv={nmv}), got {tuple(t.shape)}")


@torch.no_grad()
def _eval_candidate_on_condition(
    batch: ProcessBatch,
    st_ho: SimState,
    a_seq: torch.Tensor,
    *,
    handover_tick: int,
    eval_horizon: int,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"],
    calm: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out one candidate action sequence `(H_act, B, nmv)` returning `(feasible, survived, cost)` of shape `(B,)`."""
    n, nmv = batch.n, batch.nmv
    dev = batch.device
    dt = batch.dtype
    ho = int(handover_tick)
    H = max(1, int(eval_horizon))
    h_act = int(a_seq.shape[0])

    st = st_ho.clone()
    mvm_static = _extract_unit_mv_writable_mask(batch)
    faults = batch.faults
    is_wired = (batch.wiring_spec is not None) and (st.wiring_state is not None)

    feasible = ~(st.fail.to(dev) | st.tripped.to(dev))
    zero_a = torch.zeros((n, nmv), dtype=dt, device=dev)
    losses_t: list[torch.Tensor] = []
    fails_t: list[torch.Tensor] = []
    trips_t: list[torch.Tensor] = []

    for step_i in range(H):
        k = ho + step_i
        a_k = a_seq[step_i] if step_i < h_act else zero_a
        if step_i < h_act:
            finite_ok = torch.isfinite(a_k).all(dim=-1)
            move_req = a_k.abs() > 1e-6
            any_req = move_req.any(dim=-1)
            stick_k = _fault_stick_mask_at(faults, k, n, nmv, dev)
            cap_col_k = _cap_collapsed_at(batch, k)
            t_k = batch.task(batch.seg_at(k), k)
            ulo = t_k["ulo"].to(dev, dt)
            uhi = t_k["uhi"].to(dev, dt)
            # Requesting positive move while pinned at uhi or negative move while pinned at ulo is infeasible
            bound_blocked = ((a_k > 1e-6) & (st.u >= uhi - 1e-6)) | ((a_k < -1e-6) & (st.u <= ulo + 1e-6))
            chan_ok = mvm_static & (~stick_k) & (~cap_col_k) & (~bound_blocked)
            if is_wired and st.wiring_state is not None:
                auth_ok = st.wiring_state.remote_auth.to(dev) & (~st.wiring_state.local_manual.to(dev))
                chan_ok = chan_ok & auth_ok
            req_ok = (~move_req | chan_ok).all(dim=-1)
            alive_pre = ~(st.fail.to(dev) | st.tripped.to(dev))
            feasible = feasible & finite_ok & (~any_req | alive_pre) & req_ok

        a_step = torch.where(torch.isfinite(a_k), a_k, zero_a)
        st, out = step(batch, st, a_step, k, guard_mode=guard_mode, calm=calm, unpermute=False)
        if step_i < h_act and is_wired and st.wiring_state is not None:
            move_req = a_k.abs() > 1e-6
            rej_auth = (st.wiring_state.last_settled_status.to(dev) == SETTLE_REJECTED_AUTH) & move_req
            feasible = feasible & (~rej_auth.any(dim=-1))

        losses_t.append(out.loss.detach().to(torch.float64))
        fails_t.append(out.fail.detach().to(torch.bool))
        trips_t.append(out.trip.detach().to(torch.bool))

    sl = torch.stack(losses_t, dim=0)
    fm = torch.stack(fails_t, dim=0)
    tm = torch.stack(trips_t, dim=0)
    wl = window_loss(sl, fm, tm, k_first=0).detach().cpu().numpy().astype(np.float64)
    surv = ~(fm | tm).any(dim=0).detach().cpu().numpy().astype(bool)
    feas = feasible.detach().cpu().numpy().astype(bool)
    return feas, surv, wl


@torch.no_grad()
def evaluate_cross_condition_strict_inversion(
    batch_a: ProcessBatch,
    st_a: SimState,
    batch_b: ProcessBatch,
    st_b: SimState,
    action_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    handover_tick: int = 0,
    eval_horizon: int = 32,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    calm: bool = True,
    tie_eps: float = 1e-4,
    history_obs_a: Optional[torch.Tensor] = None,
    history_obs_b: Optional[torch.Tensor] = None,
    history_windows: Sequence[int] = (64, 256, 512, 1024),
    history_ident_eps: float = 1e-4,
    case_name: str = "custom",
    meta: Optional[Mapping[str, Any]] = None,
) -> CrossConditionInversionReport:
    """Evaluate true two-condition strict rank inversion across `(cond_A, cond_B)` and shared action pairs `(a1, a2)`.

    Every `(unit, action_pair)` is classified into strictly disjoint buckets:
      - `infeasible_count`: either `a1` or `a2` is infeasible/unwritable on either `cond_A` or `cond_B`
      - `tie_count`: `|cost_A(a1) - cost_A(a2)| <= tie_eps` OR `|cost_B(a1) - cost_B(a2)| <= tie_eps`
      - `strict_inversion_count`: `(cost_A(a1) - cost_A(a2)) * (cost_B(a1) - cost_B(a2)) < 0`
      - `same_order_count`: strictly same winner on both conditions
    """
    if batch_a.n != batch_b.n or batch_a.nmv != batch_b.nmv:
        raise ValueError(
            f"Condition pair shape mismatch: A=(n={batch_a.n}, nmv={batch_a.nmv}) vs B=(n={batch_b.n}, nmv={batch_b.nmv})"
        )
    if not action_pairs:
        raise ValueError("action_pairs must be non-empty")

    n = int(batch_a.n)
    nmv = int(batch_a.nmv)
    ho = int(handover_tick)
    H = max(1, int(eval_horizon))
    eps_t = float(tie_eps)

    # Precompute per-unit public history differences across requested lookback windows
    handover_diff_max: Optional[float] = None
    win_max_diff: dict[int, float] = {}
    win_ident: dict[int, bool] = {}
    per_unit_win_ident: dict[int, np.ndarray] = {}
    if history_obs_a is not None and history_obs_b is not None:
        ha = history_obs_a.detach().to(torch.float64)
        hb = history_obs_b.detach().to(torch.float64)
        if ha.shape != hb.shape or ha.ndim != 3 or ha.shape[1] != n:
            raise ValueError(
                f"history_obs_a/b must share shape (T, {n}, D), got {tuple(ha.shape)} vs {tuple(hb.shape)}"
            )
        diff_abs = (ha - hb).abs()  # (T, n, D)
        handover_diff_max = float(diff_abs[-1].max().item()) if diff_abs.shape[0] > 0 else 0.0
        for w_len in history_windows:
            W = int(w_len)
            sub = diff_abs[max(0, diff_abs.shape[0] - W) :]
            per_u_max = sub.amax(dim=(0, 2)).cpu().numpy().astype(np.float64)  # (n,)
            w_max = float(np.max(per_u_max)) if per_u_max.size else 0.0
            win_max_diff[W] = w_max
            win_ident[W] = bool(w_max > float(history_ident_eps))
            per_unit_win_ident[W] = per_u_max > float(history_ident_eps)

    infeasible_count = 0
    tie_count = 0
    strict_inversion_count = 0
    same_order_count = 0
    ident_inv_counts: dict[int, int] = {int(w): 0 for w in per_unit_win_ident}

    for a1_raw, a2_raw in action_pairs:
        a1_a = _normalize_action_schedule(a1_raw, n=n, nmv=nmv, device=batch_a.device, dtype=batch_a.dtype)
        a2_a = _normalize_action_schedule(a2_raw, n=n, nmv=nmv, device=batch_a.device, dtype=batch_a.dtype)
        a1_b = _normalize_action_schedule(a1_raw, n=n, nmv=nmv, device=batch_b.device, dtype=batch_b.dtype)
        a2_b = _normalize_action_schedule(a2_raw, n=n, nmv=nmv, device=batch_b.device, dtype=batch_b.dtype)

        fa1, sa1, ca1 = _eval_candidate_on_condition(
            batch_a, st_a, a1_a, handover_tick=ho, eval_horizon=H, guard_mode=guard_mode, calm=calm
        )
        fa2, sa2, ca2 = _eval_candidate_on_condition(
            batch_a, st_a, a2_a, handover_tick=ho, eval_horizon=H, guard_mode=guard_mode, calm=calm
        )
        fb1, sb1, cb1 = _eval_candidate_on_condition(
            batch_b, st_b, a1_b, handover_tick=ho, eval_horizon=H, guard_mode=guard_mode, calm=calm
        )
        fb2, sb2, cb2 = _eval_candidate_on_condition(
            batch_b, st_b, a2_b, handover_tick=ho, eval_horizon=H, guard_mode=guard_mode, calm=calm
        )

        for u in range(n):
            if not (bool(fa1[u]) and bool(fa2[u]) and bool(fb1[u]) and bool(fb2[u])):
                infeasible_count += 1
                continue

            # Lexicographic cost difference: surviving strictly beats failing/tripping
            if bool(sa1[u]) != bool(sa2[u]):
                diff_a = -1.0 if bool(sa1[u]) else 1.0
                tie_a = False
            else:
                diff_a = float(ca1[u] - ca2[u])
                tie_a = abs(diff_a) <= eps_t

            if bool(sb1[u]) != bool(sb2[u]):
                diff_b = -1.0 if bool(sb1[u]) else 1.0
                tie_b = False
            else:
                diff_b = float(cb1[u] - cb2[u])
                tie_b = abs(diff_b) <= eps_t

            if tie_a or tie_b:
                tie_count += 1
            elif (diff_a * diff_b) < 0.0:
                strict_inversion_count += 1
                for W, u_mask in per_unit_win_ident.items():
                    if bool(u_mask[u]):
                        ident_inv_counts[W] += 1
            else:
                same_order_count += 1

    total_pairs = n * len(action_pairs)
    comparable_pairs = strict_inversion_count + same_order_count
    assert total_pairs == infeasible_count + tie_count + comparable_pairs

    strict_inv_rate = float(strict_inversion_count) / float(max(1, comparable_pairs))
    strict_inv_all = float(strict_inversion_count) / float(max(1, total_pairs))
    tie_rate = float(tie_count) / float(max(1, total_pairs))
    infeas_rate = float(infeasible_count) / float(max(1, total_pairs))

    pub_ident_by_win: dict[int, float] = {}
    pub_ident_rate: Optional[float] = None
    if per_unit_win_ident:
        for W in sorted(per_unit_win_ident.keys()):
            pub_ident_by_win[W] = float(ident_inv_counts[W]) / float(max(1, comparable_pairs))
        pub_ident_rate = pub_ident_by_win[max(pub_ident_by_win.keys())]

    return CrossConditionInversionReport(
        case_name=str(case_name),
        n_condition_pairs=n,
        n_action_pairs=len(action_pairs),
        handover_tick=ho,
        eval_horizon=H,
        tie_eps=eps_t,
        total_pairs=total_pairs,
        comparable_pairs=comparable_pairs,
        strict_inversion_count=strict_inversion_count,
        same_order_count=same_order_count,
        tie_count=tie_count,
        infeasible_count=infeasible_count,
        strict_inversion_rate=strict_inv_rate,
        strict_inversion_over_all_pairs=strict_inv_all,
        tie_rate=tie_rate,
        infeasible_rate=infeas_rate,
        handover_state_max_diff=handover_diff_max,
        history_window_max_diff=win_max_diff,
        history_identifiable=win_ident,
        public_history_identifiable_inversion_by_window=pub_ident_by_win,
        public_history_identifiable_inversion_rate=pub_ident_rate,
        meta=dict(meta) if meta is not None else {},
    )


def _set_packed_tensor(
    flat: torch.Tensor,
    lay: Mapping[str, tuple[int, int, tuple[int, ...]]],
    key: str,
    val: torch.Tensor,
) -> None:
    a, b, shp = lay[key]
    if val.ndim == len(shp) + 1:
        v_exp = val[:, None].expand(flat.shape[0], flat.shape[1], *shp)
    else:
        v_exp = val
    flat[:, :, a:b] = v_exp.reshape(flat.shape[0], flat.shape[1], b - a)


def _build_parallel_delay_condition_batch(
    *,
    n_units: int,
    delays: tuple[int, int],
    handover_tick: int,
    gain_k: float = 0.60,
    tau_ticks: float = 2.0,
    slew: float = 0.25,
    sp_step: float = 0.15,
    seed: int = 584,
    dtype: torch.dtype = torch.float64,
) -> ProcessBatch:
    """Construct pure-Hflash 2-path parallel transport-delay ProcessBatch with identical `+K` gains and `+ / +` static prior.

    CV 0 is the combined parallel-path process output (`+K` on both paths, transport delays `delays = (d0, d1)`).
    CV 1 is the total-flow balance (`0.5 * (u_0 + u_1)`, zero delay, nominal target `0.50`), enforcing
    identical `+ / +` static gain matrix across `cond_A` and `cond_B` while staying identically `0.50`
    for all fixed-total-flow equal-and-opposite moves (`du_0 = -du_1`).
    """
    ncv, nmv = 2, 2
    B = int(n_units)
    base1 = PR.build(
        1,
        seed=int(seed),
        dims=(ncv, nmv, 0, 0),
        family="long_delay_rhp",
        device="cpu",
        dtype=dtype,
        nseg=2,
        dmax=DMAX,
        permute_slots=False,
        quiet=True,
    )
    P_flat = base1.P.repeat(B, 1, 1).clone()
    T_flat = base1.T.repeat(B, 1, 1).clone()
    c = {k: v.repeat(B, *([1] * (v.ndim - 1))).clone() for k, v in base1.c.items()}
    start = {k: v.repeat(B, *([1] * (v.ndim - 1))).clone() for k, v in base1.start.items()}

    u0 = 0.50
    y0 = 0.50
    K_row0 = torch.tensor([float(gain_k), float(gain_k)], dtype=dtype)
    K_row1 = torch.tensor([0.50, 0.50], dtype=dtype)
    K_mat = torch.stack((K_row0, K_row1), dim=0)[None, :, :].expand(B, ncv, nmv).clone()
    bias_mat = y0 - (K_mat * u0).sum(dim=-1)  # (B, 2): exact steady-state y = 0.50 at u = (0.50, 0.50)

    dead_row0 = torch.tensor([float(delays[0]), float(delays[1])], dtype=dtype)
    dead_row1 = torch.tensor([0.0, 0.0], dtype=dtype)
    dead_mat = torch.stack((dead_row0, dead_row1), dim=0)[None, :, :].expand(B, ncv, nmv).clone()

    p1r_row0 = torch.tensor([-1.0 / float(tau_ticks), -1.0 / float(tau_ticks)], dtype=dtype)
    p1r_row1 = torch.tensor([-4.0, -4.0], dtype=dtype)
    p1r_mat = torch.stack((p1r_row0, p1r_row1), dim=0)[None, :, :].expand(B, ncv, nmv).clone()

    _set_packed_tensor(P_flat, base1.lay, "K", K_mat)
    _set_packed_tensor(P_flat, base1.lay, "p1r", p1r_mat)
    _set_packed_tensor(P_flat, base1.lay, "p2r", p1r_mat)
    _set_packed_tensor(P_flat, base1.lay, "p1i", torch.zeros((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "p2i", torch.zeros((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "c0r", torch.ones((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "c1r", torch.zeros((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "c0i", torch.zeros((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "c1i", torch.zeros((B, ncv, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "dead", dead_mat)
    _set_packed_tensor(P_flat, base1.lay, "gam", torch.ones((B, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "fs", torch.zeros((B, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "fd", torch.zeros((B, nmv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "tlag", torch.ones((B, ncv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "wa", torch.zeros((B, ncv), dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "wb", torch.full((B, ncv), 0.5, dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "wc", torch.full((B, ncv), 0.5, dtype=dtype))
    _set_packed_tensor(P_flat, base1.lay, "bias", bias_mat)

    # Seg 0: nominal 0.50 during prehistory; Seg 1: CV 0 steps +sp_step / -sp_step, CV 1 stays fixed at 0.50
    tgt_segs = torch.full((B, 2, ncv), y0, dtype=dtype)
    for u in range(B):
        sgn = 1.0 if (u % 2 == 0) else -1.0
        tgt_segs[u, 1, 0] = y0 + sgn * float(sp_step)
        tgt_segs[u, 1, 1] = y0
    _set_packed_tensor(T_flat, base1.tlay, "tgt", tgt_segs)
    _set_packed_tensor(T_flat, base1.tlay, "rtgt", tgt_segs)
    _set_packed_tensor(T_flat, base1.tlay, "lo", torch.zeros((B, ncv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "hi", torch.ones((B, ncv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "plo", torch.full((B, ncv), -0.5, dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "phi", torch.full((B, ncv), 1.5, dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "scale", torch.full((B, ncv), 0.05, dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "cvw", torch.ones((B, ncv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "ulo", torch.zeros((B, nmv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "uhi", torch.ones((B, nmv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "alo", torch.full((B, ncv), 0.01, dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "ahi", torch.full((B, ncv), 0.01, dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "blo", torch.zeros((B, ncv), dtype=dtype))
    _set_packed_tensor(T_flat, base1.tlay, "bhi", torch.zeros((B, ncv), dtype=dtype))

    c["rowm"] = torch.ones((B, ncv), dtype=dtype)
    c["mvm"] = torch.ones((B, nmv), dtype=dtype)
    if "mvf" in c:
        c["mvf"] = torch.ones((B, nmv), dtype=dtype)
    c["slew"] = torch.full((B, nmv), float(slew), dtype=dtype)
    c["dt"] = torch.full((B,), 10.0, dtype=dtype)
    for zkey in ("nw", "cn_s", "od_s", "quant", "an_T", "as", "integ", "zon", "dvr"):
        if zkey in c:
            c[zkey] = torch.zeros((B, ncv), dtype=dtype)
    c["aa"] = torch.zeros((B, nmv), dtype=dtype)
    c["nlag"] = torch.zeros((B, ncv), dtype=c["nlag"].dtype)
    c["trk"] = torch.ones((B, ncv), dtype=dtype)
    c["prc"] = torch.ones((B, ncv), dtype=dtype)
    c["warp"] = torch.zeros((B,), dtype=dtype)
    c["bias"] = bias_mat.clone()
    for opt_z in ("c_seat", "curve_kind", "sin_amp", "per_amp", "pulse_amp"):
        if opt_z in c:
            c[opt_z] = torch.zeros_like(c[opt_z])
    # Identical POSITIVE static prior (+ / +) on BOTH paths -> static priors CANNOT distinguish fast vs slow!
    if "pairing" in c:
        c["pairing"] = torch.ones((B, ncv, nmv), dtype=dtype)
    if "gain_sign" in c:
        c["gain_sign"] = torch.ones((B, ncv, nmv), dtype=dtype)
    if "psign" in c:
        c["psign"] = torch.ones_like(c["psign"])
    if "cv_lo_unit" in c:
        c["cv_lo_unit"] = torch.zeros((B, ncv), dtype=dtype)
    if "cv_span_unit" in c:
        c["cv_span_unit"] = torch.ones((B, ncv), dtype=dtype)
    if "mv_lo_unit" in c:
        c["mv_lo_unit"] = torch.zeros((B, nmv), dtype=dtype)
    if "mv_span_unit" in c:
        c["mv_span_unit"] = torch.ones((B, nmv), dtype=dtype)

    start["u"] = torch.full((B, nmv), u0, dtype=dtype)
    start["un"] = torch.full((B, nmv), u0, dtype=dtype)
    start["ue"] = torch.full((B, nmv), u0, dtype=dtype)
    start["v"] = torch.full((B, ncv), y0, dtype=dtype)

    seg_k = torch.tensor([[0, int(handover_tick)]] * B, dtype=torch.long)
    kinds = torch.tensor([[0, 1]] * B, dtype=torch.long)
    ramp = torch.tensor([[1.0, 1.0]] * B, dtype=dtype)
    hold_k = torch.tensor([[0, int(handover_tick)]] * B, dtype=torch.long)

    return ProcessBatch(
        n=B,
        dims=(ncv, nmv, 0, 0),
        P=P_flat,
        lay=base1.lay,
        T=T_flat,
        tlay=base1.tlay,
        c=c,
        start=start,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        s0=0,
        dmax=DMAX,
        seed=int(seed),
        blind=False,
    )


@torch.no_grad()
def run_parallel_fast_slow_transport_delay_case(
    *,
    case_name: str = "parallel_fast_slow_transport_delay",
    delays_a: tuple[int, int] = (2, 18),
    delays_b: tuple[int, int] = (18, 2),
    excitation_offset: Optional[int] = 400,
    handover_tick: int = 1024,
    eval_horizon: int = 32,
    n_pairs: int = 4,
    pulse_hold_ticks: int = 6,
    gain_k: float = 0.60,
    tau_ticks: float = 2.0,
    slew: float = 0.25,
    sp_step: float = 0.15,
    seed: int = 584,
    tie_eps: float = 1e-4,
    history_windows: Sequence[int] = (64, 256, 512, 1024),
) -> CrossConditionInversionReport:
    """Run one pure-Hflash 2-path parallel transport-delay cross-condition strict rank inversion benchmark case.

    Both paths share identical POSITIVE steady-state gain (`+K > 0`) and identical `+ / +` static
    prior, with fixed total flow (`u_0 + u_1 = 1.0` via equal-and-opposite moves `du_0 = -du_1`).
    Only the path transport delays `(d0, d1)` swap between `cond_A` and `cond_B`.
    When `excitation_offset` is set (e.g. `400` or `740` ticks before `handover_tick = 1024`),
    a single equal-and-opposite allocation pulse occurs at `t_exc = handover_tick - excitation_offset`
    (half positive-first on path 0, half negative-first on path 0) and returns cleanly to nominal
    `(0.5, 0.5)`, so the handover state and entire recent 256-tick window are identical (`<= 1e-6`).
    """
    B = max(2, int(n_pairs))
    ho = int(handover_tick)
    dtype = torch.float64

    batch_a = _build_parallel_delay_condition_batch(
        n_units=B, delays=delays_a, handover_tick=ho,
        gain_k=gain_k, tau_ticks=tau_ticks, slew=slew, sp_step=sp_step, seed=seed, dtype=dtype,
    )
    batch_b = _build_parallel_delay_condition_batch(
        n_units=B, delays=delays_b, handover_tick=ho,
        gain_k=gain_k, tau_ticks=tau_ticks, slew=slew, sp_step=sp_step, seed=seed, dtype=dtype,
    )
    st_a = reset(batch_a, calm=True)
    st_b = reset(batch_b, calm=True)

    # Build prehistory equal-and-opposite excitation schedule (half positive-first, half negative-first on path 0)
    exc_signs = torch.tensor([1.0 if (u < B // 2) else -1.0 for u in range(B)], dtype=dtype)
    t_exc = (ho - int(excitation_offset)) if excitation_offset is not None else None
    t_ret = (t_exc + int(pulse_hold_ticks) + 1) if t_exc is not None else None
    if t_exc is not None and (t_exc < 0 or t_ret is not None and t_ret >= ho):
        raise ValueError(f"Invalid excitation_offset={excitation_offset} for handover_tick={ho}")

    def _pack_public_obs(b: ProcessBatch, st: SimState, k_tick: int) -> torch.Tensor:
        o = observe(b, st, k_tick, obs_version="v3")
        return torch.cat((o["cv_value"], o["cv_target"], o["mv_pos"], o["mv_achieved"]), dim=-1)  # (B, 8)

    hist_a_list: list[torch.Tensor] = [_pack_public_obs(batch_a, st_a, 0)]
    hist_b_list: list[torch.Tensor] = [_pack_public_obs(batch_b, st_b, 0)]
    zero_a = torch.zeros((B, 2), dtype=dtype)

    for k in range(ho):
        if t_exc is not None and k == t_exc:
            a_k = torch.stack((exc_signs, -exc_signs), dim=-1)  # exact equal-and-opposite (+1, -1) / (-1, +1)
        elif t_ret is not None and k == t_ret:
            a_k = torch.stack((-exc_signs, exc_signs), dim=-1)  # exact return to nominal (0.5, 0.5)
        else:
            a_k = zero_a
        st_a, _ = step(batch_a, st_a, a_k, k, guard_mode="adaptive", calm=True, unpermute=False)
        st_b, _ = step(batch_b, st_b, a_k, k, guard_mode="adaptive", calm=True, unpermute=False)
        hist_a_list.append(_pack_public_obs(batch_a, st_a, k + 1))
        hist_b_list.append(_pack_public_obs(batch_b, st_b, k + 1))

    hist_a = torch.stack(hist_a_list, dim=0)  # (ho + 1, B, 5)
    hist_b = torch.stack(hist_b_list, dim=0)  # (ho + 1, B, 5)

    # Symmetric post-handover equal-and-opposite allocation step pairs (+d, -d) vs (-d, +d) preserving u0 + u1 = 1.0
    action_pairs = [
        (torch.tensor([+1.0, -1.0], dtype=dtype), torch.tensor([-1.0, +1.0], dtype=dtype)),
        (torch.tensor([+0.6, -0.6], dtype=dtype), torch.tensor([-0.6, +0.6], dtype=dtype)),
    ]

    return evaluate_cross_condition_strict_inversion(
        batch_a,
        st_a,
        batch_b,
        st_b,
        action_pairs,
        handover_tick=ho,
        eval_horizon=eval_horizon,
        guard_mode="adaptive",
        calm=True,
        tie_eps=tie_eps,
        history_obs_a=hist_a,
        history_obs_b=hist_b,
        history_windows=history_windows,
        history_ident_eps=1e-4,
        case_name=case_name,
        meta={
            "delays_a": list(delays_a),
            "delays_b": list(delays_b),
            "excitation_offset": excitation_offset,
            "gain_k": float(gain_k),
            "static_prior_sign": ["+", "+"],
            "excitation_first_signs": exc_signs.tolist(),
        },
    )


def run_cross_condition_inversion_benchmark_suite(
    *,
    handover_tick: int = 1024,
    eval_horizon: int = 32,
    n_pairs: int = 4,
    seed: int = 584,
) -> list[CrossConditionInversionReport]:
    """Run the canonical positive (`400`-ago & `740`-ago) and 3 mandatory negative control benchmark cases."""
    return [
        run_parallel_fast_slow_transport_delay_case(
            case_name="pos:parallel_fast_slow_delay(exc=400)",
            delays_a=(2, 18),
            delays_b=(18, 2),
            excitation_offset=400,
            handover_tick=handover_tick,
            eval_horizon=eval_horizon,
            n_pairs=n_pairs,
            seed=seed,
        ),
        run_parallel_fast_slow_transport_delay_case(
            case_name="pos:parallel_fast_slow_delay(exc=740)",
            delays_a=(2, 18),
            delays_b=(18, 2),
            excitation_offset=740,
            handover_tick=handover_tick,
            eval_horizon=eval_horizon,
            n_pairs=n_pairs,
            seed=seed,
        ),
        run_parallel_fast_slow_transport_delay_case(
            case_name="neg:equal_speed_paths(10,10)",
            delays_a=(10, 10),
            delays_b=(10, 10),
            excitation_offset=400,
            handover_tick=handover_tick,
            eval_horizon=eval_horizon,
            n_pairs=n_pairs,
            seed=seed,
        ),
        run_parallel_fast_slow_transport_delay_case(
            case_name="neg:no_history_excitation(2,18_vs_18,2)",
            delays_a=(2, 18),
            delays_b=(18, 2),
            excitation_offset=None,
            handover_tick=handover_tick,
            eval_horizon=eval_horizon,
            n_pairs=n_pairs,
            seed=seed,
        ),
        run_parallel_fast_slow_transport_delay_case(
            case_name="neg:duplicate_condition(2,18_vs_2,18)",
            delays_a=(2, 18),
            delays_b=(2, 18),
            excitation_offset=400,
            handover_tick=handover_tick,
            eval_horizon=eval_horizon,
            n_pairs=n_pairs,
            seed=seed,
        ),
    ]


def format_cross_condition_inversion_table(reports: Sequence[CrossConditionInversionReport]) -> str:
    """Format two-condition strict rank inversion benchmark reports as a Markdown table."""
    header = (
        "| Case | Total / Comp / Inv / Same / Tie / Infeas | Oracle Strict Inv (All) | "
        "HO Diff | Ident (64/256/512/1024) | Public-Hist Ident Inv (Max / 512 / 1024) |"
    )
    sep = "|---|---:|---:|---:|---|---:|"
    lines = [header, sep]
    for r in reports:
        counts = (
            f"{r.total_pairs}/{r.comparable_pairs}/{r.strict_inversion_count}/"
            f"{r.same_order_count}/{r.tie_count}/{r.infeasible_count}"
        )
        oracle = f"{r.strict_inversion_rate * 100:.1f}% ({r.strict_inversion_over_all_pairs * 100:.1f}%)"
        ho_d = f"{r.handover_state_max_diff:.2e}" if r.handover_state_max_diff is not None else "n/a"
        wins = (64, 256, 512, 1024)
        ident_str = "/".join(
            ("T" if r.history_identifiable.get(w, False) else "F") for w in wins
        ) if r.history_identifiable else "n/a"
        if r.public_history_identifiable_inversion_rate is not None:
            p512 = r.public_history_identifiable_inversion_by_window.get(512, 0.0) * 100.0
            p1024 = r.public_history_identifiable_inversion_by_window.get(1024, 0.0) * 100.0
            pub_str = f"{r.public_history_identifiable_inversion_rate * 100:.1f}% ({p512:.1f}% / {p1024:.1f}%)"
        else:
            pub_str = "n/a"
        lines.append(f"| {r.case_name} | {counts} | {oracle} | {ho_d} | {ident_str} | {pub_str} |")
    return "\n".join(lines)


__all__ = [
    "DATA_AUDIT_SCHEMA",
    "REJECTED_PROXY_METRICS",
    "REQUIRED_FACTUAL_METRICS",
    "SUFFICIENCY_POLICY",
    "CrossConditionInversionReport",
    "DataValueAuditReport",
    "audit_batch_data_value",
    "evaluate_cross_condition_strict_inversion",
    "format_cross_condition_inversion_table",
    "format_data_audit_table",
    "run_cross_condition_inversion_benchmark_suite",
    "run_parallel_fast_slow_transport_delay_case",
    "validate_data_sufficiency_evidence",
]
