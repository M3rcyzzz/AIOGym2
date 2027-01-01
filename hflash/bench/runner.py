"""Hard-isolated evaluation runners (`PublicRunner` & `PrivilegedRunner`) with universal `own-stay`.

Key contracts:
  - `PublicController`: `reset(spec: PublicSpec)` + `act(obs: Obs) -> Tensor` (optional `resume(spec)`).
  - `PrivilegedController`: `reset(batch: ProcessBatch)` + `act(batch, state, k, obs) -> Tensor`.
  - `PublicRunner`: NEVER passes `ProcessBatch` or `SimState` to a controller; rejects any controller
    tagged `PRIVILEGED = True`; runs continuous multi-window `own-stay` (`lead=None`, zero segment
    teleports); immediately latches `fail` and charges `L_FAIL = 500.0` on non-finite actions.
  - `PrivilegedRunner`: for `OracleNMPC` / `ExactLinearNow` / `TeacherSidecar` / `ClairvoyantBound`
    ONLY; automatically stamps `privileged = True` on every result and scorecard.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, Sequence, runtime_checkable

import torch

from hflash.bench.loss import WindowScoreAccumulator, multi_window_loss, window_loss
from hflash.core.step import observe, reset, resume, step
from hflash.core.types import BIG, HORIZON, L_FAIL, ProcessBatch, SimState
from hflash.protocol.obs import (
    DEFAULT_OBS_VERSION,
    Obs,
    PublicSpec,
    get_obs_profile,
    require_obs_capabilities,
)


@runtime_checkable
class PublicController(Protocol):
    """Strict public-interface controller protocol (zero access to `ProcessBatch` or `SimState`)."""

    def reset(self, spec: PublicSpec) -> None: ...

    def act(self, obs: Obs) -> torch.Tensor: ...


@runtime_checkable
class PrivilegedController(Protocol):
    """Explicit privileged controller protocol (Oracle, TeacherSidecar, ClairvoyantBound only)."""

    def reset(self, batch: ProcessBatch) -> None: ...

    def act(self, batch: ProcessBatch, state: SimState, k: int, obs: Obs) -> torch.Tensor: ...


@dataclass
class RolloutResult:
    """Complete multi-window `own-stay` rollout record."""

    privileged: bool
    window_losses: torch.Tensor              # (W, B) float64 per-window mean loss in [0, 500]
    unit_losses: torch.Tensor                # (B,) float64 multi-window mean loss in [0, 500]
    failed: torch.Tensor                     # (W, B) bool
    tripped: torch.Tensor                    # (W, B) bool
    restarted: torch.Tensor                  # (W, B) bool (units restarted at rest from prior fail or trip)
    safe_pct: float                          # % of unit-windows with zero fail and zero trip
    in_spec_pct: Optional[float]             # % of scored active CV-steps inside allowed band/zone (None if 0 scored steps)
    is_integrating: torch.Tensor             # (B,) bool
    pre_event_losses: Optional[torch.Tensor] = None   # (B,) float64
    post_event_losses: Optional[torch.Tensor] = None  # (B,) float64
    unit_outside: Optional[torch.Tensor] = None       # (B,) float64 total outside active CV-steps
    unit_active_cv_steps: Optional[torch.Tensor] = None  # (B,) float64 total active CV-steps
    unit_tv: Optional[torch.Tensor] = None            # (B,) float64 mean valve-travel TV (|du|/slew per active MV-step)
    mean_tv: float = 0.0                              # scalar mean valve-travel TV across units
    first_event_step: Optional[torch.Tensor] = None   # (B,) int64 first fail/trip step across rollout (-1 if safe)
    final_state: Optional[SimState] = None
    trace: Optional[list[dict[str, Any]]] = None
    window_end_states: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    solver_audit: Optional[dict[str, Any]] = None
    task_audit: Optional[dict[str, Any]] = None
    score_records: Optional[dict[str, Any]] = None
    work_order_audit: Optional[dict[str, Any]] = None
    interlock_audit: Optional[dict[str, Any]] = None
    delegation_audit: Optional[dict[str, Any]] = None


def changed_k(batch: ProcessBatch) -> torch.Tensor:
    """Return `(B,)` first decision index where plant parameters (`P` or mech `g.P`) or faults activate (`BIG` if none)."""
    n, nseg = batch.n, batch.nseg
    dev = batch.device
    best = torch.full((n,), BIG, dtype=torch.long, device=dev)
    if nseg > 1:
        valid = batch.seg_k[:, 1:] < BIG
        diff = (batch.P[:, 1:, :] - batch.P[:, 0:1, :]).abs().amax(dim=-1) > 1e-9  # (n, nseg-1)
        for g in batch.mech_groups:
            if g.P.ndim == 3 and g.P.shape[1] == nseg:
                g_diff = (g.P[:, 1:, :] - g.P[:, 0:1, :]).abs().amax(dim=-1) > 1e-9
                diff[g.idx] = diff[g.idx] | g_diff
        proc = diff & valid
        cand = torch.where(proc, batch.seg_k[:, 1:], torch.full_like(batch.seg_k[:, 1:], BIG))
        best = torch.minimum(best, cand.amin(dim=1))
    if batch.faults is not None and batch.faults.n_slots > 0:
        f_k0 = torch.where(batch.faults.active, batch.faults.k0, torch.full_like(batch.faults.k0, BIG))
        best = torch.minimum(best, f_k0.amin(dim=1))
    return best


def _normalize_action(a: Any, n: int, nmv: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = a if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=dtype)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 1 and n == 1:
        t = t.unsqueeze(0)
    if t.shape != (n, nmv):
        raise ValueError(f"Controller returned action shape {tuple(t.shape)}, expected {(n, nmv)}")
    return t


def _validate_initial_state(batch: ProcessBatch, initial_state: SimState) -> None:
    """Validate that `initial_state` matches `batch` shapes, device, dtype, and wiring state."""
    if not isinstance(initial_state, SimState):
        raise TypeError(f"initial_state must be a SimState or None, got {type(initial_state).__name__}")

    n = batch.n
    ncv, nmv, _, _, ndq, nu = batch.dims
    dmax_p1 = batch.dmax + 1
    mx_shape = tuple(batch.start["mx"].shape) if "mx" in batch.start else (n, 1)

    expected_shapes: dict[str, tuple[int, ...]] = {
        "u": (n, nmv),
        "prev_u": (n, nmv),
        "ua": (n, nmv),
        "xv": (n, nmv),
        "buf": (n, dmax_p1, nu),
        "sr": (n, ncv, nu, 2),
        "si": (n, ncv, nu, 2),
        "l1": (n, ncv),
        "l2": (n, ncv),
        "v": (n, ncv),
        "fl": (n, ncv),
        "mx": mx_shape,
        "ou": (n, ndq),
        "d": (n, ndq),
        "odr": (n, ncv),
        "od": (n, ncv),
        "ys": (n, ncv),
        "cn": (n, ncv),
        "held": (n, ncv),
        "pend": (n, ncv),
        "age": (n, ncv),
        "bad": (n, ncv),
        "dropped": (n, ncv),
        "last": (n, ncv),
        "y": (n, ncv),
        "prev_y": (n, ncv),
        "yt": (n, ncv),
        "target": (n, ncv),
        "last_target": (n, ncv),
        "thist": (n, dmax_p1, ncv),
        "rhist": (n, dmax_p1, ncv),
        "alo": (n, dmax_p1, ncv),
        "ahi": (n, dmax_p1, ncv),
        "lo": (n, dmax_p1, ncv),
        "hi": (n, dmax_p1, ncv),
        "fail": (n,),
        "tripped": (n,),
        "phi": (n,),
        "dead_steps": (n, ncv, nu),
    }
    optional_shapes: dict[str, tuple[int, ...]] = {
        "phi_hist": (n, dmax_p1),
        "mv_sat": (n, nmv),
        "prev_xv": (n, nmv),
    }
    bool_fields = frozenset({"fail", "tripped", "dropped"})

    for name, exp_shape in expected_shapes.items():
        val = getattr(initial_state, name, None)
        if not isinstance(val, torch.Tensor):
            raise ValueError(
                f"initial_state.{name} must be a torch.Tensor with shape {exp_shape}, got {type(val).__name__}"
            )
        if tuple(val.shape) != exp_shape:
            raise ValueError(
                f"initial_state.{name} has shape {tuple(val.shape)}, expected {exp_shape} "
                f"for batch (n={n}, ncv={ncv}, nmv={nmv}, ndq={ndq}, dmax={batch.dmax})"
            )
        if val.device != batch.device:
            raise ValueError(
                f"initial_state.{name} is on device {val.device}, expected {batch.device}"
            )
        if name in bool_fields:
            if val.dtype != torch.bool:
                raise ValueError(
                    f"initial_state.{name} has dtype {val.dtype}, expected torch.bool"
                )
        elif name == "dead_steps":
            if val.dtype != torch.long:
                raise ValueError(
                    f"initial_state.{name} has dtype {val.dtype}, expected torch.int64"
                )
        elif (not val.is_floating_point()) or val.dtype != batch.dtype:
            raise ValueError(
                f"initial_state.{name} has dtype {val.dtype}, expected {batch.dtype}"
            )

    for name, exp_shape in optional_shapes.items():
        val = getattr(initial_state, name, None)
        if val is None:
            continue
        if not isinstance(val, torch.Tensor):
            raise ValueError(
                f"initial_state.{name} must be a torch.Tensor or None, got {type(val).__name__}"
            )
        if tuple(val.shape) != exp_shape:
            raise ValueError(
                f"initial_state.{name} has shape {tuple(val.shape)}, expected {exp_shape} "
                f"for batch (n={n}, ncv={ncv}, nmv={nmv}, ndq={ndq}, dmax={batch.dmax})"
            )
        if val.device != batch.device:
            raise ValueError(
                f"initial_state.{name} is on device {val.device}, expected {batch.device}"
            )
        if (not val.is_floating_point()) or val.dtype != batch.dtype:
            raise ValueError(
                f"initial_state.{name} has dtype {val.dtype}, expected {batch.dtype}"
            )

    has_wiring = batch.wiring_spec is not None
    ws = initial_state.wiring_state
    if has_wiring and ws is None:
        raise ValueError(
            "batch.wiring_spec is set, so initial_state.wiring_state must be initialized (got None)"
        )
    if (not has_wiring) and ws is not None:
        raise ValueError(
            "initial_state.wiring_state is set, but batch.wiring_spec is None"
        )
    if has_wiring and ws is not None:
        if not (hasattr(ws, "drive_cmd") and hasattr(ws, "clone")):
            raise ValueError(
                f"initial_state.wiring_state must be a valid WiringSimState, got {type(ws).__name__}"
            )
        if tuple(ws.drive_cmd.shape) != (n, nmv):
            raise ValueError(
                f"initial_state.wiring_state has shape {tuple(ws.drive_cmd.shape)}, expected {(n, nmv)}"
            )
        if ws.drive_cmd.device != batch.device:
            raise ValueError(
                f"initial_state.wiring_state is on device {ws.drive_cmd.device}, expected {batch.device}"
            )
        if ws.drive_cmd.dtype != batch.dtype:
            raise ValueError(
                f"initial_state.wiring_state has dtype {ws.drive_cmd.dtype}, expected {batch.dtype}"
            )


def _run_stay(
    batches: Sequence[ProcessBatch],
    ctl: Any,
    *,
    privileged: bool,
    steps: Optional[int] = None,
    initial_state: Optional[SimState] = None,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
    require_capabilities: Sequence[str] = (),
    strict_window_horizon: bool = False,
    calm: bool = False,
    cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
    cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
    cold_start_quantize: bool = False,
    include_wiring_role: bool = False,
    include_cv_limit_semantics: bool = False,
    include_wp_dir_prior: bool = False,
    trace_indices: Optional[Sequence[int]] = None,
    audit_diff_tol: float = 1e-3,
    audit_flat_min_k: int = 130,
) -> RolloutResult:
    """Shared continuous `own-stay` execution core (`lead=None`, zero teleports across windows)."""
    if cold_start_prev_u not in ("equilibrium", "current"):
        raise ValueError(
            f"Unsupported cold_start_prev_u={cold_start_prev_u!r}; expected 'equilibrium' or 'current'"
        )
    if cold_start_held_sample not in ("noiseless", "observed"):
        raise ValueError(
            f"Unsupported cold_start_held_sample={cold_start_held_sample!r}; expected 'noiseless' or 'observed'"
        )
    if not isinstance(cold_start_quantize, bool):
        raise ValueError(
            f"Unsupported cold_start_quantize={cold_start_quantize!r}; expected a bool"
        )
    if isinstance(batches, ProcessBatch):
        batch_list = [batches]
    else:
        batch_list = list(batches)
    if not batch_list:
        raise ValueError("batches must contain at least one ProcessBatch")
    if initial_state is not None:
        if len(batch_list) > 1:
            raise ValueError(
                f"initial_state is only supported for single-window rollouts (n_windows == 1), "
                f"got {len(batch_list)} windows."
            )
        _validate_initial_state(batch_list[0], initial_state)

    profile = get_obs_profile(obs_version)
    require_obs_capabilities(profile, require_capabilities)
    n_steps = int(steps if steps is not None else HORIZON)
    if n_steps < 1:
        raise ValueError(f"steps must be >= 1, got {n_steps}")
    if strict_window_horizon and len(batch_list) > 1 and n_steps != HORIZON:
        raise ValueError(
            f"Multi-window rollout ({len(batch_list)} windows) requires steps == {HORIZON} because "
            f"continuation windows advance schedules and periodic/analyzer phases by {HORIZON} steps; "
            f"got steps={n_steps} (#527)."
        )

    st: Optional[SimState] = None
    win_losses_list: list[torch.Tensor] = []
    win_failed_list: list[torch.Tensor] = []
    win_tripped_list: list[torch.Tensor] = []
    win_restarted_list: list[torch.Tensor] = []
    win_end_states: list[tuple[torch.Tensor, torch.Tensor]] = []

    total_outside = 0.0
    total_active_cv_steps = 0.0

    # Pre / post process-change accumulators across windows
    n = batch_list[0].n
    dev = batch_list[0].device
    unit_outside = torch.zeros(n, dtype=torch.float64, device=dev)
    unit_active_cv_steps = torch.zeros(n, dtype=torch.float64, device=dev)
    unit_actual_outside = torch.zeros(n, dtype=torch.float64, device=dev)
    unit_actual_active_cv = torch.zeros(n, dtype=torch.float64, device=dev)
    unit_scored_steps_tot = torch.zeros(n, dtype=torch.long, device=dev)
    unit_executed_steps_tot = torch.zeros(n, dtype=torch.long, device=dev)
    unit_tv_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    unit_tv_cnt = torch.zeros(n, dtype=torch.float64, device=dev)
    first_event_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    pre_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    pre_cnt = torch.zeros(n, dtype=torch.float64, device=dev)
    post_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    post_cnt = torch.zeros(n, dtype=torch.float64, device=dev)
    had_proc_yet = torch.zeros(n, dtype=torch.bool, device=dev)
    valid_steps = torch.zeros(n, dtype=torch.long, device=dev)

    from hflash.bench.audit import InterlockAuditAccumulator, PublicWorkOrderAuditAccumulator

    wo_audit = PublicWorkOrderAuditAccumulator.from_batch(
        batch_list[0], diff_tol=audit_diff_tol, flat_min_k=audit_flat_min_k
    )
    il_audit = InterlockAuditAccumulator.from_batch(batch_list[0])
    trace_out: Optional[list[dict[str, Any]]] = [] if trace_indices is not None else None
    t_idx_t = torch.as_tensor(list(trace_indices), dtype=torch.long, device=dev) if trace_indices is not None else None

    with torch.no_grad():
        for w_idx, batch in enumerate(batch_list):
            eff_unpaired = bool(unpaired or batch.meta.get("unpaired", False))
            if st is None:
                restarted = torch.zeros(batch.n, dtype=torch.bool, device=batch.device)
                if initial_state is not None:
                    st = initial_state.clone()
                else:
                    st = reset(
                        batch,
                        calm=calm,
                        cold_start_prev_u=cold_start_prev_u,
                        cold_start_held_sample=cold_start_held_sample,
                        cold_start_quantize=cold_start_quantize,
                    )
                if privileged:
                    ctl.reset(batch)
                else:
                    spec = batch.public_spec(
                        units=units,
                        unpaired=eff_unpaired,
                        include_wiring_role=include_wiring_role,
                    )
                    ctl.reset(spec)
            else:
                restarted = (st.fail | st.tripped).clone()
                st = resume(
                    batch,
                    st,
                    calm=calm,
                    cold_start_prev_u=cold_start_prev_u,
                    cold_start_held_sample=cold_start_held_sample,
                    cold_start_quantize=cold_start_quantize,
                )
                if privileged:
                    if hasattr(ctl, "resume"):
                        ctl.resume(batch)
                    else:
                        ctl.reset(batch)
                else:
                    spec = batch.public_spec(
                        units=units,
                        unpaired=eff_unpaired,
                        include_wiring_role=include_wiring_role,
                    )
                    if hasattr(ctl, "resume"):
                        ctl.resume(spec)
                    if hasattr(ctl, "restart") and bool(restarted.any()):
                        ctl.restart(restarted)

            step_losses = torch.zeros(n_steps, batch.n, dtype=torch.float64, device=batch.device)
            failed_mask = torch.zeros(n_steps, batch.n, dtype=torch.bool, device=batch.device)
            tripped_mask = torch.zeros(n_steps, batch.n, dtype=torch.bool, device=batch.device)
            win_acc = WindowScoreAccumulator.from_batch(batch, horizon=n_steps)

            kc = changed_k(batch)
            active_mvs_per_unit = batch.c["mvm"].sum(dim=-1).to(torch.float64).clamp_min(1.0)
            slew_b = batch.c["slew"].to(torch.float64).clamp_min(1e-12)
            mvm_b = batch.c["mvm"].to(torch.float64)
            stopped_run = torch.zeros(batch.n, dtype=torch.bool, device=batch.device)

            for k in range(n_steps):
                obs = observe(
                    batch,
                    st,
                    k,
                    units=units,
                    unpaired=eff_unpaired,
                    obs_version=profile.version,
                    include_wiring_role=include_wiring_role,
                    include_cv_limit_semantics=include_cv_limit_semantics,
                    include_wp_dir_prior=include_wp_dir_prior,
                )
                if privileged:
                    raw_a = ctl.act(batch, st, k, obs)
                else:
                    # HARD ISOLATION: only `obs` crosses the boundary!
                    raw_a = ctl.act(obs)

                a = _normalize_action(raw_a, batch.n, batch.nmv, batch.device, batch.dtype)
                bad_action = ~torch.isfinite(a).all(dim=-1)
                u_before = st.u.to(torch.float64)
                st_before = st

                st, out = step(batch, st, a, k, guard_mode="adaptive", calm=calm, unpermute=True)

                fail_k = bad_action | out.fail
                trip_k = out.trip
                ev_k = fail_k | trip_k | (~torch.isfinite(out.loss))
                first_event_step = torch.where(
                    (first_event_step < 0) & ev_k,
                    torch.full_like(first_event_step, w_idx * n_steps + k),
                    first_event_step,
                )
                stopped_run = stopped_run | ev_k
                valid_steps = valid_steps + (~stopped_run).to(torch.long)
                wo_audit.update(batch, st_before, st, out, k, stopped=stopped_run)
                il_audit.update(batch, st_before, st, out, k, window=w_idx)

                step_losses[k] = out.loss.to(torch.float64)
                failed_mask[k] = fail_k
                tripped_mask[k] = trip_k
                win_acc.update(k, out.loss, out.outside.sum(dim=-1), fail_k, trip_k)

                on = k >= batch.k_first
                on_f = on.to(torch.float64)
                du_norm = ((st.u.to(torch.float64) - u_before).abs() / slew_b) * mvm_b
                tv_k = torch.where(stopped_run, torch.zeros_like(on_f), du_norm.sum(dim=-1) / active_mvs_per_unit)
                unit_tv_sum = unit_tv_sum + tv_k * on_f
                unit_tv_cnt = unit_tv_cnt + on_f

                eff_loss_k = torch.where(
                    stopped_run,
                    torch.full_like(step_losses[k], L_FAIL),
                    step_losses[k].clamp(0.0, L_FAIL),
                )
                is_post = had_proc_yet | (k >= kc)
                m_pre = on & (~is_post)
                m_post = on & is_post
                pre_sum = pre_sum + torch.where(m_pre, eff_loss_k, torch.zeros_like(eff_loss_k))
                pre_cnt = pre_cnt + m_pre.to(torch.float64)
                post_sum = post_sum + torch.where(m_post, eff_loss_k, torch.zeros_like(eff_loss_k))
                post_cnt = post_cnt + m_post.to(torch.float64)

                if trace_out is not None and t_idx_t is not None:
                    band = batch.c["bandf"][t_idx_t]
                    t_rec: dict[str, Any] = dict(
                        window=w_idx,
                        k=k + 1,
                        y_true=st.yt[t_idx_t].detach().cpu().tolist(),
                        y_meas=st.y[t_idx_t].detach().cpu().tolist(),
                        target=st.target[t_idx_t].detach().cpu().tolist(),
                        ref=out.ref[t_idx_t].detach().cpu().tolist(),
                        u=st.u[t_idx_t].detach().cpu().tolist(),
                        outside=out.outside[t_idx_t].int().detach().cpu().tolist(),
                        viol=out.viol[t_idx_t].detach().cpu().tolist(),
                        loss=out.loss[t_idx_t].detach().cpu().tolist(),
                        failed=fail_k[t_idx_t].detach().cpu().tolist(),
                        tripped=trip_k[t_idx_t].detach().cpu().tolist(),
                        ok_lo=(out.ref[t_idx_t] + (out.alo[t_idx_t] - 1.0) * band).detach().cpu().tolist(),
                        ok_hi=(out.ref[t_idx_t] + (out.ahi[t_idx_t] + 1.0) * band).detach().cpu().tolist(),
                    )
                    if out.trip_lo_hit is not None and out.trip_hi_hit is not None:
                        t_rec["trip_lo_hit"] = out.trip_lo_hit[t_idx_t].detach().cpu().tolist()
                        t_rec["trip_hi_hit"] = out.trip_hi_hit[t_idx_t].detach().cpu().tolist()
                    trace_out.append(t_rec)

            had_proc_yet = had_proc_yet | (kc < n_steps)
            settled_w = win_acc.settle(horizon=n_steps)
            w_loss = settled_w["unit_loss_h5"]
            unit_outside = unit_outside + settled_w["scored_outside"]
            unit_active_cv_steps = unit_active_cv_steps + settled_w["scored_active_cv"]
            unit_actual_outside = unit_actual_outside + settled_w["actual_outside"]
            unit_actual_active_cv = unit_actual_active_cv + settled_w["actual_active_cv"]
            unit_scored_steps_tot = unit_scored_steps_tot + settled_w["scored_steps"]
            unit_executed_steps_tot = unit_executed_steps_tot + settled_w["executed_steps"]
            win_losses_list.append(w_loss)
            win_failed_list.append(failed_mask.any(dim=0))
            win_tripped_list.append(tripped_mask.any(dim=0))
            win_restarted_list.append(restarted)
            win_end_states.append((st.u.detach().clone(), st.yt.detach().clone()))

    win_losses_t = torch.stack(win_losses_list, dim=0)    # (W, B)
    win_failed_t = torch.stack(win_failed_list, dim=0)    # (W, B)
    win_tripped_t = torch.stack(win_tripped_list, dim=0)  # (W, B)
    win_restarted_t = torch.stack(win_restarted_list, dim=0)
    unit_losses_t = multi_window_loss(win_losses_t)       # (B,)

    safe_units = (~win_failed_t) & (~win_tripped_t)
    safe_pct = 100.0 * float(safe_units.to(torch.float64).mean().item())
    total_outside = float(unit_outside.sum().item())
    total_active_cv_steps = float(unit_active_cv_steps.sum().item())
    in_spec_pct: Optional[float] = (
        100.0 * (1.0 - total_outside / total_active_cv_steps) if total_active_cv_steps > 0.0 else None
    )
    tot_act_out = float(unit_actual_outside.sum().item())
    tot_act_cv = float(unit_actual_active_cv.sum().item())
    actual_in_spec_pct: Optional[float] = (
        100.0 * (1.0 - tot_act_out / tot_act_cv) if tot_act_cv > 0.0 else None
    )
    unit_statuses: list[str] = []
    any_stopped_u = (win_failed_t | win_tripped_t).any(dim=0)
    for i in range(n):
        if int(unit_scored_steps_tot[i].item()) > 0:
            unit_statuses.append("scored")
        elif bool(any_stopped_u[i].item()):
            unit_statuses.append("failed_before_scoring")
        else:
            unit_statuses.append("no_scored_steps")
    score_records = {
        "official": {
            "scored_steps_per_unit": unit_scored_steps_tot.detach().cpu().tolist(),
            "outside_cv_steps": int(round(total_outside)),
            "active_cv_steps": int(round(total_active_cv_steps)),
            "in_spec_pct": in_spec_pct,
            "unit_statuses": unit_statuses,
        },
        "actual": {
            "executed_steps_per_unit": unit_executed_steps_tot.detach().cpu().tolist(),
            "outside_cv_steps": int(round(tot_act_out)),
            "active_cv_steps": int(round(tot_act_cv)),
            "in_spec_pct": actual_in_spec_pct,
        },
    }
    is_integ = ((batch_list[0].c["integ"] > 0) & (batch_list[0].c["prc"] > 0)).any(dim=-1)

    nan_v = torch.full((n,), float("nan"), dtype=torch.float64, device=dev)
    pre_losses = torch.where(pre_cnt > 0, pre_sum / pre_cnt.clamp_min(1.0), nan_v) if bool((pre_cnt > 0).any()) else None
    post_losses = torch.where(post_cnt > 0, post_sum / post_cnt.clamp_min(1.0), nan_v) if bool((post_cnt > 0).any()) else None
    unit_tv = unit_tv_sum / unit_tv_cnt.clamp_min(1.0)
    mean_tv = float(unit_tv.mean().item()) if bool((unit_tv_cnt > 0).any()) else 0.0

    solver_audit = ctl.solver_audit() if callable(getattr(ctl, "solver_audit", None)) else None
    task_audit = {
        "batch_size": int(n),
        "units": units,
        "unpaired": bool(unpaired or any(bool(b.meta.get("unpaired", False)) for b in batch_list)),
        "obs_version": profile.version,
        "obs_capabilities": dict(profile.capabilities),
        "required_capabilities": list(require_capabilities),
        "cold_start_prev_u": cold_start_prev_u,
        "cold_start_held_sample": cold_start_held_sample,
        "cold_start_quantize": cold_start_quantize,
        "custom_initial_state": bool(initial_state is not None),
        "include_wiring_role": bool(include_wiring_role),
        "include_cv_limit_semantics": bool(include_cv_limit_semantics),
        "include_wp_dir_prior": bool(include_wp_dir_prior),
        "steps_per_window": int(n_steps),
        "n_windows": len(batch_list),
        "total_steps": int(n_steps * len(batch_list)),
        "truncated_multi_window": bool(len(batch_list) > 1 and n_steps != HORIZON),
        "valid_steps_per_unit": valid_steps.detach().cpu().tolist(),
    }
    work_order_audit = wo_audit.summary(official_unit_losses=unit_losses_t)
    interlock_audit = il_audit.summary()
    delegation_audit: Optional[dict[str, Any]] = None
    if callable(getattr(ctl, "takeover_coverage_summary", None)):
        delegation_audit = ctl.takeover_coverage_summary(
            unit_losses=unit_losses_t,
            safe_pct=safe_pct,
            in_spec_pct=in_spec_pct,
        )

    return RolloutResult(
        privileged=privileged,
        window_losses=win_losses_t,
        unit_losses=unit_losses_t,
        failed=win_failed_t,
        tripped=win_tripped_t,
        restarted=win_restarted_t,
        safe_pct=safe_pct,
        in_spec_pct=in_spec_pct,
        is_integrating=is_integ,
        pre_event_losses=pre_losses,
        post_event_losses=post_losses,
        unit_outside=unit_outside,
        unit_active_cv_steps=unit_active_cv_steps,
        unit_tv=unit_tv,
        mean_tv=mean_tv,
        first_event_step=first_event_step,
        final_state=st,
        trace=trace_out,
        window_end_states=win_end_states,
        solver_audit=solver_audit,
        task_audit=task_audit,
        score_records=score_records,
        work_order_audit=work_order_audit,
        interlock_audit=interlock_audit,
        delegation_audit=delegation_audit,
    )


class PublicRunner:
    """Hard-isolated public evaluation runner executing continuous `own-stay` rollouts.

    Strictly forbids privileged controllers and NEVER passes `ProcessBatch` or `SimState` to `ctl`.
    Pass `include_wiring_role=True` to opt in to exposing policy-visible, public-MV-ordered
    `"wiring_role_id"` in `Obs` and `PublicSpec.mv_wiring_role_id` (masked by
    `expose_role_to_policy`; defaults to `False` for bit-exact locked compatibility, #735).
    Pass `cold_start_held_sample="observed"` to opt in to initializing slow-analyzer hold/pending
    buffers from the tick-0 public reading instead of noiseless `yt` (defaults to `"noiseless"`
    for bit-exact locked compatibility, #739).
    Pass `cold_start_quantize=True` to opt in to applying sensor quantization (`c["quant"]`) to
    the tick-0 public CV reading consistently with ticks `k >= 1` (defaults to `False` for
    bit-exact locked compatibility, #802).
    Pass `include_cv_limit_semantics=True` to opt in to exposing per-side `"cv_lo_is_process_limit"`
    and `"cv_hi_is_process_limit"` masks in `Obs` (distinguishing display range vs enforced hard
    process limits; defaults to `False` for bit-exact locked compatibility, #742).
    """

    def __init__(
        self,
        *,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
        require_capabilities: Sequence[str] = (),
        strict_window_horizon: bool = False,
        calm: bool = False,
        cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
        cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
        cold_start_quantize: bool = False,
        include_wiring_role: bool = False,
        include_cv_limit_semantics: bool = False,
        include_wp_dir_prior: bool = False,
    ) -> None:
        if cold_start_prev_u not in ("equilibrium", "current"):
            raise ValueError(
                f"Unsupported cold_start_prev_u={cold_start_prev_u!r}; expected 'equilibrium' or 'current'"
            )
        if cold_start_held_sample not in ("noiseless", "observed"):
            raise ValueError(
                f"Unsupported cold_start_held_sample={cold_start_held_sample!r}; expected 'noiseless' or 'observed'"
            )
        if not isinstance(cold_start_quantize, bool):
            raise ValueError(
                f"Unsupported cold_start_quantize={cold_start_quantize!r}; expected a bool"
            )
        self.units = units
        self.unpaired = bool(unpaired)
        self.obs_profile = get_obs_profile(obs_version)
        require_obs_capabilities(self.obs_profile, require_capabilities)
        self.obs_version: Literal["v1", "v2", "v3"] = self.obs_profile.version
        self.require_capabilities = tuple(str(c) for c in require_capabilities)
        self.strict_window_horizon = bool(strict_window_horizon)
        self.calm = bool(calm)
        self.cold_start_prev_u: Literal["equilibrium", "current"] = cold_start_prev_u
        self.cold_start_held_sample: Literal["noiseless", "observed"] = cold_start_held_sample
        self.cold_start_quantize: bool = cold_start_quantize
        self.include_wiring_role = bool(include_wiring_role)
        self.include_cv_limit_semantics = bool(include_cv_limit_semantics)
        self.include_wp_dir_prior = bool(include_wp_dir_prior)

    def run(
        self,
        batches: ProcessBatch | Sequence[ProcessBatch],
        ctl: PublicController,
        *,
        steps: Optional[int] = None,
        initial_state: Optional[SimState] = None,
        trace_indices: Optional[Sequence[int]] = None,
        audit_diff_tol: float = 1e-3,
        audit_flat_min_k: int = 130,
    ) -> RolloutResult:
        """Execute a hard-isolated public rollout over `batches`.

        Args:
            batches: Single `ProcessBatch` or sequence of continuation batches.
            ctl: Public controller implementing `reset(spec)` and `act(obs)`.
            steps: Steps per window (defaults to `HORIZON`).
            initial_state: Optional live `SimState` (e.g. post-prehistory handover state from
                `make_long_delay_pid_handover_batch`) for single-window rollouts (`n_windows == 1`).
                When `None` (default), window 0 initializes via `reset(batch)`. When provided,
                validated against `batch`, cloned via `.clone()` (preserving `wiring_state` without
                mutating caller state), and passed strictly to the simulator (`observe`/`step`)
                while `ctl` still only receives `PublicSpec` and public `Obs`.
            trace_indices: Optional episode indices to record per-step diagnostics.
            audit_diff_tol: Tolerance for `PublicWorkOrderAuditAccumulator`.
            audit_flat_min_k: Minimum tick for steady-target work-order audit window.
        """
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(
                f"Controller {type(ctl).__name__} is marked PRIVILEGED=True and cannot run in PublicRunner; "
                "use PrivilegedRunner instead."
            )
        if not (hasattr(ctl, "reset") and hasattr(ctl, "act")):
            raise TypeError(f"PublicController must define reset(spec) and act(obs), got {type(ctl).__name__}")
        return _run_stay(
            batches,
            ctl,
            privileged=False,
            steps=steps,
            initial_state=initial_state,
            units=self.units,
            unpaired=self.unpaired,
            obs_version=self.obs_version,
            require_capabilities=self.require_capabilities,
            strict_window_horizon=self.strict_window_horizon,
            calm=self.calm,
            cold_start_prev_u=self.cold_start_prev_u,
            cold_start_held_sample=self.cold_start_held_sample,
            cold_start_quantize=self.cold_start_quantize,
            include_wiring_role=self.include_wiring_role,
            include_cv_limit_semantics=self.include_cv_limit_semantics,
            include_wp_dir_prior=self.include_wp_dir_prior,
            trace_indices=trace_indices,
            audit_diff_tol=audit_diff_tol,
            audit_flat_min_k=audit_flat_min_k,
        )


class PrivilegedRunner:
    """Privileged evaluation runner for Oracle, TeacherSidecar, and diagnostic baselines ONLY.

    Every `RolloutResult` is stamped `privileged = True` so scorecards cannot impersonate public runs.
    """

    def __init__(
        self,
        *,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        obs_version: Literal["v1", "v2", "v3"] = DEFAULT_OBS_VERSION,
        require_capabilities: Sequence[str] = (),
        strict_window_horizon: bool = False,
        calm: bool = False,
        cold_start_prev_u: Literal["equilibrium", "current"] = "equilibrium",
        cold_start_held_sample: Literal["noiseless", "observed"] = "noiseless",
        cold_start_quantize: bool = False,
        include_wiring_role: bool = False,
        include_cv_limit_semantics: bool = False,
        include_wp_dir_prior: bool = False,
    ) -> None:
        if cold_start_prev_u not in ("equilibrium", "current"):
            raise ValueError(
                f"Unsupported cold_start_prev_u={cold_start_prev_u!r}; expected 'equilibrium' or 'current'"
            )
        if cold_start_held_sample not in ("noiseless", "observed"):
            raise ValueError(
                f"Unsupported cold_start_held_sample={cold_start_held_sample!r}; expected 'noiseless' or 'observed'"
            )
        if not isinstance(cold_start_quantize, bool):
            raise ValueError(
                f"Unsupported cold_start_quantize={cold_start_quantize!r}; expected a bool"
            )
        self.units = units
        self.unpaired = bool(unpaired)
        self.obs_profile = get_obs_profile(obs_version)
        require_obs_capabilities(self.obs_profile, require_capabilities)
        self.obs_version: Literal["v1", "v2", "v3"] = self.obs_profile.version
        self.require_capabilities = tuple(str(c) for c in require_capabilities)
        self.strict_window_horizon = bool(strict_window_horizon)
        self.calm = bool(calm)
        self.cold_start_prev_u: Literal["equilibrium", "current"] = cold_start_prev_u
        self.cold_start_held_sample: Literal["noiseless", "observed"] = cold_start_held_sample
        self.cold_start_quantize: bool = cold_start_quantize
        self.include_wiring_role = bool(include_wiring_role)
        self.include_cv_limit_semantics = bool(include_cv_limit_semantics)
        self.include_wp_dir_prior = bool(include_wp_dir_prior)

    def run(
        self,
        batches: ProcessBatch | Sequence[ProcessBatch],
        ctl: PrivilegedController,
        *,
        steps: Optional[int] = None,
        initial_state: Optional[SimState] = None,
        trace_indices: Optional[Sequence[int]] = None,
        audit_diff_tol: float = 1e-3,
        audit_flat_min_k: int = 130,
    ) -> RolloutResult:
        """Execute a privileged rollout over `batches` with optional single-window `initial_state`."""
        if not (hasattr(ctl, "reset") and hasattr(ctl, "act")):
            raise TypeError(f"PrivilegedController must define reset(batch) and act(batch, state, k, obs), got {type(ctl).__name__}")
        return _run_stay(
            batches,
            ctl,
            privileged=True,
            steps=steps,
            initial_state=initial_state,
            units=self.units,
            unpaired=self.unpaired,
            obs_version=self.obs_version,
            require_capabilities=self.require_capabilities,
            strict_window_horizon=self.strict_window_horizon,
            calm=self.calm,
            cold_start_prev_u=self.cold_start_prev_u,
            cold_start_held_sample=self.cold_start_held_sample,
            cold_start_quantize=self.cold_start_quantize,
            include_wiring_role=self.include_wiring_role,
            include_cv_limit_semantics=self.include_cv_limit_semantics,
            include_wp_dir_prior=self.include_wp_dir_prior,
            trace_indices=trace_indices,
            audit_diff_tol=audit_diff_tol,
            audit_flat_min_k=audit_flat_min_k,
        )
