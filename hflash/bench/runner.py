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

from hflash.bench.loss import multi_window_loss, window_loss
from hflash.core.step import observe, reset, resume, step
from hflash.core.types import BIG, HORIZON, L_FAIL, GradConfig, ProcessBatch, SimState
from hflash.protocol.obs import Obs, PublicSpec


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
    in_spec_pct: float                       # % of active CV-steps inside allowed band/zone limits
    is_integrating: torch.Tensor             # (B,) bool
    pre_event_losses: Optional[torch.Tensor] = None   # (B,) float64
    post_event_losses: Optional[torch.Tensor] = None  # (B,) float64
    unit_outside: Optional[torch.Tensor] = None       # (B,) float64 total outside active CV-steps
    unit_active_cv_steps: Optional[torch.Tensor] = None  # (B,) float64 total active CV-steps
    final_state: Optional[SimState] = None
    trace: Optional[list[dict[str, Any]]] = None
    window_end_states: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)


def changed_k(batch: ProcessBatch) -> torch.Tensor:
    """Return `(B,)` first decision index where plant parameters `P` change from segment 0 (`BIG` if none)."""
    n, nseg = batch.n, batch.nseg
    dev = batch.device
    if nseg <= 1:
        return torch.full((n,), BIG, dtype=torch.long, device=dev)
    p0 = batch.P[:, 0:1, :]
    diff = (batch.P[:, 1:, :] - p0).abs().amax(dim=-1) > 1e-9  # (n, nseg-1)
    valid = batch.seg_k[:, 1:] < BIG
    proc = diff & valid
    cand = torch.where(proc, batch.seg_k[:, 1:], torch.full_like(batch.seg_k[:, 1:], BIG))
    return cand.amin(dim=1)


def _normalize_action(a: Any, n: int, nmv: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = a if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=dtype)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 1 and n == 1:
        t = t.unsqueeze(0)
    if t.shape != (n, nmv):
        raise ValueError(f"Controller returned action shape {tuple(t.shape)}, expected {(n, nmv)}")
    return t


def _run_stay(
    batches: Sequence[ProcessBatch],
    ctl: Any,
    *,
    privileged: bool,
    steps: Optional[int] = None,
    units: Literal["normalized", "physical"] = "normalized",
    unpaired: bool = False,
    calm: bool = False,
    trace_indices: Optional[Sequence[int]] = None,
) -> RolloutResult:
    """Shared continuous `own-stay` execution core (`lead=None`, zero teleports across windows)."""
    if isinstance(batches, ProcessBatch):
        batch_list = [batches]
    else:
        batch_list = list(batches)
    if not batch_list:
        raise ValueError("batches must contain at least one ProcessBatch")

    n_steps = int(steps if steps is not None else HORIZON)
    gcfg = GradConfig(mv_ste="none", stop_ste=False, guard_mode="adaptive")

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
    pre_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    pre_cnt = torch.zeros(n, dtype=torch.float64, device=dev)
    post_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    post_cnt = torch.zeros(n, dtype=torch.float64, device=dev)
    had_proc_yet = torch.zeros(n, dtype=torch.bool, device=dev)

    trace_out: Optional[list[dict[str, Any]]] = [] if trace_indices is not None else None
    t_idx_t = torch.as_tensor(list(trace_indices), dtype=torch.long, device=dev) if trace_indices is not None else None

    with torch.no_grad():
        for w_idx, batch in enumerate(batch_list):
            if st is None:
                restarted = torch.zeros(batch.n, dtype=torch.bool, device=batch.device)
                st = reset(batch, calm=calm)
                if privileged:
                    ctl.reset(batch)
                else:
                    spec = batch.public_spec(units=units, unpaired=unpaired)
                    ctl.reset(spec)
            else:
                restarted = (st.fail | st.tripped).clone()
                st = resume(batch, st, calm=calm)
                if privileged:
                    if hasattr(ctl, "resume"):
                        ctl.resume(batch)
                    else:
                        ctl.reset(batch)
                else:
                    spec = batch.public_spec(units=units, unpaired=unpaired)
                    if hasattr(ctl, "resume"):
                        ctl.resume(spec)
                    if hasattr(ctl, "restart") and bool(restarted.any()):
                        ctl.restart(restarted)

            step_losses = torch.zeros(n_steps, batch.n, dtype=torch.float64, device=batch.device)
            failed_mask = torch.zeros(n_steps, batch.n, dtype=torch.bool, device=batch.device)
            tripped_mask = torch.zeros(n_steps, batch.n, dtype=torch.bool, device=batch.device)

            kc = changed_k(batch)
            active_rows_per_unit = (batch.c["trk"] + batch.c["zon"]).sum(dim=-1).to(torch.float64)
            stopped_run = torch.zeros(batch.n, dtype=torch.bool, device=batch.device)

            for k in range(n_steps):
                obs = observe(batch, st, k, units=units, unpaired=unpaired)
                if privileged:
                    raw_a = ctl.act(batch, st, k, obs)
                else:
                    # HARD ISOLATION: only `obs` crosses the boundary!
                    raw_a = ctl.act(obs)

                a = _normalize_action(raw_a, batch.n, batch.nmv, batch.device, batch.dtype)
                bad_action = ~torch.isfinite(a).all(dim=-1)

                st, out = step(batch, st, a, k, grad_cfg=gcfg, calm=calm, unpermute=True)

                fail_k = bad_action | out.fail
                trip_k = out.trip
                stopped_run = stopped_run | fail_k | trip_k | (~torch.isfinite(out.loss))

                step_losses[k] = out.loss.to(torch.float64)
                failed_mask[k] = fail_k
                tripped_mask[k] = trip_k

                on = k >= batch.k_first
                if bool(on.any()):
                    on_f = on.to(torch.float64)
                    # Stopped units count as outside on every active row for the remainder of the window
                    eff_out = torch.where(
                        stopped_run,
                        active_rows_per_unit,
                        out.outside.sum(dim=-1).to(torch.float64),
                    )
                    unit_outside = unit_outside + eff_out * on_f
                    unit_active_cv_steps = unit_active_cv_steps + active_rows_per_unit * on_f
                    total_outside += float((eff_out * on_f).sum().item())
                    total_active_cv_steps += float((active_rows_per_unit * on_f).sum().item())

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
                    trace_out.append(
                        dict(
                            window=w_idx,
                            k=k + 1,
                            y_true=st.yt[t_idx_t].detach().cpu().tolist(),
                            y_meas=st.y[t_idx_t].detach().cpu().tolist(),
                            target=st.target[t_idx_t].detach().cpu().tolist(),
                            ref=out.ref[t_idx_t].detach().cpu().tolist(),
                            u=st.u[t_idx_t].detach().cpu().tolist(),
                            outside=out.outside[t_idx_t].int().detach().cpu().tolist(),
                            loss=out.loss[t_idx_t].detach().cpu().tolist(),
                            failed=fail_k[t_idx_t].detach().cpu().tolist(),
                            tripped=trip_k[t_idx_t].detach().cpu().tolist(),
                            ok_lo=(out.ref[t_idx_t] + (out.alo[t_idx_t] - 1.0) * band).detach().cpu().tolist(),
                            ok_hi=(out.ref[t_idx_t] + (out.ahi[t_idx_t] + 1.0) * band).detach().cpu().tolist(),
                        )
                    )

            had_proc_yet = had_proc_yet | (kc < n_steps)
            w_loss = window_loss(step_losses, failed_mask, tripped_mask, batch.k_first)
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
    in_spec_pct = 100.0 * (1.0 - total_outside / max(total_active_cv_steps, 1.0)) if total_active_cv_steps > 0 else 100.0
    is_integ = ((batch_list[0].c["integ"] > 0) & (batch_list[0].c["prc"] > 0)).any(dim=-1)

    pre_losses = (pre_sum / pre_cnt.clamp_min(1.0)) if bool((pre_cnt > 0).any()) else None
    post_losses = (post_sum / post_cnt.clamp_min(1.0)) if bool((post_cnt > 0).any()) else None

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
        final_state=st,
        trace=trace_out,
        window_end_states=win_end_states,
    )


class PublicRunner:
    """Hard-isolated public evaluation runner executing continuous `own-stay` rollouts.

    Strictly forbids privileged controllers and NEVER passes `ProcessBatch` or `SimState` to `ctl`.
    """

    def __init__(
        self,
        *,
        units: Literal["normalized", "physical"] = "normalized",
        unpaired: bool = False,
        calm: bool = False,
    ) -> None:
        self.units = units
        self.unpaired = bool(unpaired)
        self.calm = bool(calm)

    def run(
        self,
        batches: ProcessBatch | Sequence[ProcessBatch],
        ctl: PublicController,
        *,
        steps: Optional[int] = None,
        trace_indices: Optional[Sequence[int]] = None,
    ) -> RolloutResult:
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
            units=self.units,
            unpaired=self.unpaired,
            calm=self.calm,
            trace_indices=trace_indices,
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
        calm: bool = False,
    ) -> None:
        self.units = units
        self.unpaired = bool(unpaired)
        self.calm = bool(calm)

    def run(
        self,
        batches: ProcessBatch | Sequence[ProcessBatch],
        ctl: PrivilegedController,
        *,
        steps: Optional[int] = None,
        trace_indices: Optional[Sequence[int]] = None,
    ) -> RolloutResult:
        if not (hasattr(ctl, "reset") and hasattr(ctl, "act")):
            raise TypeError(f"PrivilegedController must define reset(batch) and act(batch, state, k, obs), got {type(ctl).__name__}")
        return _run_stay(
            batches,
            ctl,
            privileged=True,
            steps=steps,
            units=self.units,
            unpaired=self.unpaired,
            calm=self.calm,
            trace_indices=trace_indices,
        )
