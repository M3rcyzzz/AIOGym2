"""First-class single-channel write-point hold / fallback delegation and whole-plant takeover coverage.

Pure Hflash (`torch` + stdlib + `hflash.*`, zero `aio` imports, zero privileged leakage).

Physical delegation semantics (honest distinction — NEVER conflate actuator hold with PID regulation):
  - When `incumbent is None`, delegated channels emit exact zero delta (`du = 0.0`, `"hold_wp"`):
      * On `outer_pi_sp` / `built_in_sp` channels, holding the setpoint (`du = 0`) leaves the inner
        PI / plant-native regulatory loop actively regulating its inner PV at the held setpoint.
      * On `direct_actuator` (or unwired) channels, zero delta (`du = 0`) is strictly
        **hold write-point (`du = 0`)** (holding the valve/actuator at its current position — NOT
        an incumbent PID continuing to regulate!).
  - When an explicit `incumbent` public controller is supplied, delegated channels execute
    `incumbent.act(obs)` instead of zero-delta hold.

Provides:
  - `TakeoverCoverageAccumulator`: pure-tensor step accumulator (zero `.item()` on hot path) tracking
    active writable MV-ticks controlled by the primary policy vs delegated channels (with honest
    role breakdown between inner-regulator SP hold and direct-actuator write-point hold).
  - `compute_takeover_coverage_summary`: stateless helper computing the exact canonical takeover
    coverage and whole-plant cost contract:
      * `takeover_mv_coverage_pct`          : % of active writable MV channels/ticks controlled by AIO
      * `takeover_unit_full_pct`            : % of units with 100% writable MV takeover
      * `takeover_unit_partial_pct`         : % of units with partial (0% < cov < 100%) MV takeover
      * `takeover_unit_zero_pct`            : % of units with 0% MV takeover (all delegated or 0 writable)
      * `whole_plant_cost`                  : exact mean official loss across ALL units & ALL CVs (zero cherry-picking!)
      * `delegated_hold_wp_mv_pct`          : % of active writable MV ticks delegated away from primary policy
      * `delegated_inner_reg_hold_mv_pct`   : % delegated on disclosed `outer_pi_sp`/`built_in_sp` (inner loop regulates)
      * `delegated_direct_hold_wp_mv_pct`   : % delegated on disclosed `direct_actuator`/unwired (write-point held constant)
      * `delegated_role_hidden_hold_wp_mv_pct` : % delegated on role-hidden (`unknown`) channels
  - `ChannelDelegationController`: strict `PublicController` (`PRIVILEGED = False`) combining a
    primary public controller with zero-delta write-point hold (`incumbent=None`) or an optional
    public fallback controller on delegated channels (`~mv_wp_dir_known` and/or policy-chosen masks),
    automatically feeding `RolloutResult.delegation_audit` in `PublicRunner`.
  - `evaluate_with_delegation`: one-call helper running `PublicRunner` with honest whole-plant scoring.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

from hflash.core.types import ProcessBatch, SimState
from hflash.protocol.obs import Obs, PublicSpec, resolve_obs_wp_dir_known


def _as_bool_bm(
    mask: Any,
    batch_size: int,
    nmv: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Broadcast a scalar, `(M,)`, `(B,)`, or `(B, M)` mask cleanly to `(B, M)` bool on `device`."""
    t = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
    t = t.to(device=device)
    t_b = t if t.dtype == torch.bool else (t > 0.5)
    if t_b.ndim == 0:
        return t_b.expand(batch_size, nmv)
    if t_b.ndim == 1:
        if t_b.shape[0] == nmv:
            return t_b[None, :].expand(batch_size, nmv)
        if t_b.shape[0] == batch_size:
            return t_b[:, None].expand(batch_size, nmv)
        raise ValueError(f"{name} 1D length {t_b.shape[0]} must match nmv={nmv} or batch_size={batch_size}")
    if t_b.ndim == 2 and tuple(t_b.shape) == (batch_size, nmv):
        return t_b
    raise ValueError(f"{name} shape {tuple(t_b.shape)} incompatible with {(batch_size, nmv)}")


def resolve_public_writable_mv_mask(obs: Mapping[str, Any]) -> torch.Tensor:
    """Infer `(B, M)` boolean active writable MV mask strictly from public `Obs` (zero privileged access).

    - Unwired `Obs`: `mv_mask > 0.5`.
    - Wired `Obs`: `mv_mask > 0.5` intersected with `mv_confirmed > 0.5` (which captures active,
      authorized, non-`unconfirmed`, non-timed-out channels while remaining `True` across closed
      `period_ticks` sub-windows), or `mv_write_auth > 0.5` if `mv_confirmed` is absent.
    """
    mvm = obs["mv_mask"]
    mvm_t = mvm if isinstance(mvm, torch.Tensor) else torch.as_tensor(mvm)
    if mvm_t.ndim == 1:
        mvm_t = mvm_t.unsqueeze(0)
    writable = mvm_t > 0.5
    if "mv_confirmed" in obs and obs["mv_confirmed"] is not None:
        conf = obs["mv_confirmed"]
        conf_t = conf if isinstance(conf, torch.Tensor) else torch.as_tensor(conf, device=writable.device)
        if conf_t.ndim == 1:
            conf_t = conf_t.unsqueeze(0)
        writable = writable & (conf_t.to(writable.device) > 0.5)
    elif "mv_write_auth" in obs and obs["mv_write_auth"] is not None:
        auth = obs["mv_write_auth"]
        auth_t = auth if isinstance(auth, torch.Tensor) else torch.as_tensor(auth, device=writable.device)
        if auth_t.ndim == 1:
            auth_t = auth_t.unsqueeze(0)
        writable = writable & (auth_t.to(writable.device) > 0.5)
    return writable


def resolve_public_issuable_mv_mask(obs: Mapping[str, Any]) -> torch.Tensor:
    """Infer `(B, M)` bool mask of active, authorized, currently issuable MV opportunities from public `Obs`.

    Strictly intersects `active (mv_mask > 0.5) & mv_write_auth & mv_issue_eligible` (falling back
    to `mv_write_window_open` if `mv_issue_eligible` is absent, or `mv_mask > 0.5` on unwired obs).
    Unlike `resolve_public_writable_mv_mask` (which tracks confirmed channel assignment across closed
    `period_ticks` sub-windows), this strictly measures real command-issue opportunities — never
    counting closed-window ticks or substituting non-zero action counts for opportunities!
    """
    mvm = obs["mv_mask"]
    mvm_t = mvm if isinstance(mvm, torch.Tensor) else torch.as_tensor(mvm)
    if mvm_t.ndim == 1:
        mvm_t = mvm_t.unsqueeze(0)
    issuable = mvm_t > 0.5
    if "mv_write_auth" in obs and obs["mv_write_auth"] is not None:
        auth = obs["mv_write_auth"]
        auth_t = auth if isinstance(auth, torch.Tensor) else torch.as_tensor(auth, device=issuable.device)
        if auth_t.ndim == 1:
            auth_t = auth_t.unsqueeze(0)
        issuable = issuable & (auth_t.to(issuable.device) > 0.5)
    if "mv_issue_eligible" in obs and obs["mv_issue_eligible"] is not None:
        elig = obs["mv_issue_eligible"]
        elig_t = elig if isinstance(elig, torch.Tensor) else torch.as_tensor(elig, device=issuable.device)
        if elig_t.ndim == 1:
            elig_t = elig_t.unsqueeze(0)
        issuable = issuable & (elig_t.to(issuable.device) > 0.5)
    elif "mv_write_window_open" in obs and obs["mv_write_window_open"] is not None:
        wopen = obs["mv_write_window_open"]
        wopen_t = wopen if isinstance(wopen, torch.Tensor) else torch.as_tensor(wopen, device=issuable.device)
        if wopen_t.ndim == 1:
            wopen_t = wopen_t.unsqueeze(0)
        issuable = issuable & (wopen_t.to(issuable.device) > 0.5)
    return issuable


class TakeoverCoverageAccumulator:
    """Pure-tensor per-step accumulator for single-channel takeover vs delegated write-point coverage.

    Zero CPU-GPU synchronizations inside `update(...)`; materializes exact percentages, honest
    delegation-mechanism breakdown (inner-regulator SP hold vs direct-actuator write-point hold),
    and whole-plant cost strictly inside `summary(...)`.
    """

    def __init__(self, batch_size: int, nmv: int, *, device: Union[str, torch.device] = "cpu") -> None:
        b = int(batch_size)
        m = int(nmv)
        if b < 1 or m < 1:
            raise ValueError(f"batch_size and nmv must be >= 1, got ({batch_size}, {nmv})")
        dev = torch.device(device)
        self.batch_size: int = b
        self.nmv: int = m
        self.device: torch.device = dev
        self.steps: int = 0
        self.writable_mv_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.aio_mv_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.delegated_mv_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.issuable_mv_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.aio_issuable_mv_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.delegated_inner_reg_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.delegated_direct_hold_wp_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self.delegated_role_hidden_ticks: torch.Tensor = torch.zeros((b, m), dtype=torch.long, device=dev)
        self._has_role_breakdown: bool = False

    def reset(self) -> None:
        self.steps = 0
        self.writable_mv_ticks.zero_()
        self.aio_mv_ticks.zero_()
        self.delegated_mv_ticks.zero_()
        self.issuable_mv_ticks.zero_()
        self.aio_issuable_mv_ticks.zero_()
        self.delegated_inner_reg_ticks.zero_()
        self.delegated_direct_hold_wp_ticks.zero_()
        self.delegated_role_hidden_ticks.zero_()
        self._has_role_breakdown = False

    @torch.no_grad()
    def update(
        self,
        takeover_mask: torch.Tensor,
        writable_mask: torch.Tensor,
        *,
        issuable_mask: Optional[torch.Tensor] = None,
        role_id: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate one decision step (pure tensor ops, zero host sync).

        Tracks BOTH:
          - assignment coverage over `writable_mask` (`takeover_mv_coverage_pct` / `assigned_mv_coverage_pct`)
          - true issuable opportunity coverage over `issuable_mask` (`active & mv_write_auth & mv_issue_eligible`,
            defaulting to `writable_mask` when omitted by stateless callers)

        Optional `role_id` (`(B, M)` int64 using public `ROLE_DIRECT_ACTUATOR=0`,
        `ROLE_BUILT_IN_SP=1`, `ROLE_OUTER_PI_SP=2`, `ROLE_UNKNOWN=3`) separates delegated ticks
        between inner-regulator SP hold (`outer_pi_sp`/`built_in_sp`), direct-actuator write-point
        hold (`direct_actuator`), and role-hidden (`unknown`).
        """
        w_b = _as_bool_bm(writable_mask, self.batch_size, self.nmv, self.device, "writable_mask")
        t_b = _as_bool_bm(takeover_mask, self.batch_size, self.nmv, self.device, "takeover_mask")
        iss_b = (
            _as_bool_bm(issuable_mask, self.batch_size, self.nmv, self.device, "issuable_mask")
            if issuable_mask is not None
            else w_b
        )
        taken_b = w_b & t_b
        deleg_b = w_b & (~t_b)
        self.writable_mv_ticks = self.writable_mv_ticks + w_b.long()
        self.aio_mv_ticks = self.aio_mv_ticks + taken_b.long()
        self.delegated_mv_ticks = self.delegated_mv_ticks + deleg_b.long()
        self.issuable_mv_ticks = self.issuable_mv_ticks + iss_b.long()
        self.aio_issuable_mv_ticks = self.aio_issuable_mv_ticks + (iss_b & t_b).long()
        if role_id is not None:
            r_t = role_id if isinstance(role_id, torch.Tensor) else torch.as_tensor(role_id)
            r_t = r_t.to(device=self.device, dtype=torch.long)
            if r_t.ndim == 1 and int(r_t.shape[0]) == self.nmv:
                r_t = r_t[None, :].expand(self.batch_size, self.nmv)
            if tuple(r_t.shape) == (self.batch_size, self.nmv):
                self._has_role_breakdown = True
                is_inner_reg = (r_t == 1) | (r_t == 2)  # built_in_sp | outer_pi_sp
                is_direct = r_t == 0                    # direct_actuator
                is_hidden = ~(is_inner_reg | is_direct)
                self.delegated_inner_reg_ticks = self.delegated_inner_reg_ticks + (deleg_b & is_inner_reg).long()
                self.delegated_direct_hold_wp_ticks = self.delegated_direct_hold_wp_ticks + (deleg_b & is_direct).long()
                self.delegated_role_hidden_ticks = self.delegated_role_hidden_ticks + (deleg_b & is_hidden).long()
        self.steps += 1

    @torch.no_grad()
    def summary(
        self,
        unit_losses: Optional[torch.Tensor] = None,
        *,
        safe_pct: Optional[float] = None,
        in_spec_pct: Optional[float] = None,
        delegation_fallback_mode: str = "hold_wp",
    ) -> dict[str, Any]:
        """Compute canonical takeover coverage & whole-plant cost report (zero cherry-picking)."""
        u_w = self.writable_mv_ticks.sum(dim=1).detach().cpu()  # (B,)
        u_a = self.aio_mv_ticks.sum(dim=1).detach().cpu()       # (B,)
        u_d = self.delegated_mv_ticks.sum(dim=1).detach().cpu() # (B,)
        u_iw = self.issuable_mv_ticks.sum(dim=1).detach().cpu() # (B,)
        u_ia = self.aio_issuable_mv_ticks.sum(dim=1).detach().cpu()  # (B,)

        tot_w = int(u_w.sum().item())
        tot_a = int(u_a.sum().item())
        tot_d = int(u_d.sum().item())
        tot_iw = int(u_iw.sum().item())
        tot_ia = int(u_ia.sum().item())
        mv_cov_pct = (100.0 * float(tot_a) / float(tot_w)) if tot_w > 0 else 0.0
        deleg_pct = (100.0 * float(tot_d) / float(tot_w)) if tot_w > 0 else 0.0
        iss_cov_pct = (100.0 * float(tot_ia) / float(tot_iw)) if tot_iw > 0 else 0.0
        unit_iss_cov_pct = [
            (100.0 * float(u_ia[u].item()) / float(u_iw[u].item())) if int(u_iw[u].item()) > 0 else 0.0
            for u in range(self.batch_size)
        ]

        deleg_inner_pct: Optional[float] = None
        deleg_direct_pct: Optional[float] = None
        deleg_hidden_pct: Optional[float] = None
        if self._has_role_breakdown:
            tot_inner = int(self.delegated_inner_reg_ticks.sum().detach().cpu().item())
            tot_direct = int(self.delegated_direct_hold_wp_ticks.sum().detach().cpu().item())
            tot_hidden = int(self.delegated_role_hidden_ticks.sum().detach().cpu().item())
            deleg_inner_pct = (100.0 * float(tot_inner) / float(tot_w)) if tot_w > 0 else 0.0
            deleg_direct_pct = (100.0 * float(tot_direct) / float(tot_w)) if tot_w > 0 else 0.0
            deleg_hidden_pct = (100.0 * float(tot_hidden) / float(tot_w)) if tot_w > 0 else 0.0

        b = self.batch_size
        n_full = 0
        n_partial = 0
        n_zero = 0
        unit_status: list[str] = []
        unit_cov_pct: list[float] = []
        for u in range(b):
            wu = int(u_w[u].item())
            au = int(u_a[u].item())
            if wu > 0 and au == wu:
                n_full += 1
                unit_status.append("full")
                unit_cov_pct.append(100.0)
            elif au <= 0:
                n_zero += 1
                unit_status.append("zero")
                unit_cov_pct.append(0.0)
            else:
                n_partial += 1
                unit_status.append("partial")
                unit_cov_pct.append(100.0 * float(au) / float(wu))

        full_pct = 100.0 * float(n_full) / float(b)
        partial_pct = 100.0 * float(n_partial) / float(b)
        zero_pct = 100.0 * float(n_zero) / float(b)

        whole_plant_cost: Optional[float] = None
        unit_whole_plant_costs: Optional[list[float]] = None
        if unit_losses is not None:
            ul = (
                unit_losses.detach().to(dtype=torch.float64).cpu().reshape(-1)
                if isinstance(unit_losses, torch.Tensor)
                else torch.as_tensor(unit_losses, dtype=torch.float64).reshape(-1)
            )
            if int(ul.numel()) != b:
                raise ValueError(f"unit_losses length {int(ul.numel())} != batch_size={b}")
            whole_plant_cost = float(ul.mean().item())
            unit_whole_plant_costs = [float(x) for x in ul.tolist()]

        return {
            "takeover_mv_coverage_pct": mv_cov_pct,
            "assigned_mv_coverage_pct": mv_cov_pct,
            "issuable_opportunity_coverage_pct": iss_cov_pct,
            "takeover_unit_full_pct": full_pct,
            "takeover_unit_partial_pct": partial_pct,
            "takeover_unit_zero_pct": zero_pct,
            "whole_plant_cost": whole_plant_cost,
            "delegated_hold_wp_mv_pct": deleg_pct,
            "delegated_inner_reg_hold_mv_pct": deleg_inner_pct,
            "delegated_direct_hold_wp_mv_pct": deleg_direct_pct,
            "delegated_role_hidden_hold_wp_mv_pct": deleg_hidden_pct,
            "delegation_fallback_mode": str(delegation_fallback_mode),
            "unit_whole_plant_costs": unit_whole_plant_costs,
            "unit_mv_coverage_pct": unit_cov_pct,
            "unit_issuable_opportunity_coverage_pct": unit_iss_cov_pct,
            "unit_takeover_status": unit_status,
            "n_units": b,
            "n_units_full": n_full,
            "n_units_partial": n_partial,
            "n_units_zero": n_zero,
            "steps": int(self.steps),
            "active_writable_mv_ticks": tot_w,
            "aio_controlled_mv_ticks": tot_a,
            "delegated_mv_ticks": tot_d,
            "issuable_opportunity_ticks": tot_iw,
            "aio_issuable_opportunity_ticks": tot_ia,
            "safe_pct": safe_pct,
            "in_spec_pct": in_spec_pct,
        }


@torch.no_grad()
def compute_takeover_coverage_summary(
    takeover_mask: torch.Tensor,
    writable_mask: torch.Tensor,
    unit_losses: Optional[torch.Tensor] = None,
    *,
    issuable_mask: Optional[torch.Tensor] = None,
    safe_pct: Optional[float] = None,
    in_spec_pct: Optional[float] = None,
) -> dict[str, Any]:
    """Stateless helper computing canonical takeover coverage & whole-plant cost from `(B, M)` or `(T, B, M)` masks."""
    t_raw = takeover_mask if isinstance(takeover_mask, torch.Tensor) else torch.as_tensor(takeover_mask)
    w_raw = writable_mask if isinstance(writable_mask, torch.Tensor) else torch.as_tensor(writable_mask)
    if t_raw.ndim == 2:
        t_seq = t_raw.unsqueeze(0)
    elif t_raw.ndim == 3:
        t_seq = t_raw
    else:
        raise ValueError(f"takeover_mask must have shape (B, M) or (T, B, M), got {tuple(t_raw.shape)}")
    if w_raw.ndim == 2:
        w_seq = w_raw.unsqueeze(0).expand_as(t_seq)
    elif w_raw.ndim == 3:
        w_seq = w_raw
    else:
        raise ValueError(f"writable_mask must have shape (B, M) or (T, B, M), got {tuple(w_raw.shape)}")
    if tuple(w_seq.shape) != tuple(t_seq.shape):
        raise ValueError(f"writable_mask shape {tuple(w_seq.shape)} != takeover_mask shape {tuple(t_seq.shape)}")

    iss_seq: Optional[torch.Tensor] = None
    if issuable_mask is not None:
        i_raw = issuable_mask if isinstance(issuable_mask, torch.Tensor) else torch.as_tensor(issuable_mask)
        if i_raw.ndim == 2:
            iss_seq = i_raw.unsqueeze(0).expand_as(t_seq)
        elif i_raw.ndim == 3:
            iss_seq = i_raw
        else:
            raise ValueError(f"issuable_mask must have shape (B, M) or (T, B, M), got {tuple(i_raw.shape)}")
        if tuple(iss_seq.shape) != tuple(t_seq.shape):
            raise ValueError(f"issuable_mask shape {tuple(iss_seq.shape)} != takeover_mask shape {tuple(t_seq.shape)}")

    T_steps, b, m = int(t_seq.shape[0]), int(t_seq.shape[1]), int(t_seq.shape[2])
    acc = TakeoverCoverageAccumulator(b, m, device=t_seq.device)
    for step_i in range(T_steps):
        acc.update(
            t_seq[step_i],
            w_seq[step_i],
            issuable_mask=iss_seq[step_i] if iss_seq is not None else None,
        )
    return acc.summary(unit_losses=unit_losses, safe_pct=safe_pct, in_spec_pct=in_spec_pct)


class ChannelDelegationController:
    """Strict `PublicController` wrapper performing per-channel AIO takeover vs write-point hold / fallback delegation.

    Zero privileged leakage (`PRIVILEGED = False`, sees ONLY `PublicSpec` and `Obs`).
    On every tick `k`, computes a `(B, M)` boolean `takeover_mask` strictly from public `Obs`:
      - channels with `takeover_mask == True` execute `primary.act(obs)`;
      - channels with `takeover_mask == False` execute `incumbent.act(obs)` when an explicit
        `incumbent` controller is provided, or exact `0.0` write-point hold (`du = 0.0`, `"hold_wp"`)
        when `incumbent is None`:
          * on `outer_pi_sp` / `built_in_sp`, holding SP lets the inner regulatory loop keep regulating;
          * on `direct_actuator` / unwired, `du = 0.0` holds the actuator write-point constant (NOT an
            incumbent PID regulating the loop).
    All units and all CVs remain honestly scored in the full-plant rollout (`whole_plant_cost`),
    and `PublicRunner` automatically records `RolloutResult.delegation_audit` from this wrapper!
    """

    PRIVILEGED: bool = False

    def __init__(
        self,
        primary: Any,
        *,
        incumbent: Optional[Any] = None,
        delegate_unknown_dir: bool = True,
        takeover_mask_fn: Optional[Callable[[Obs], torch.Tensor]] = None,
        static_takeover_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if getattr(primary, "PRIVILEGED", False):
            raise PermissionError(
                f"Primary controller {type(primary).__name__} is marked PRIVILEGED=True and cannot be wrapped in "
                "ChannelDelegationController"
            )
        if incumbent is not None and getattr(incumbent, "PRIVILEGED", False):
            raise PermissionError(
                f"Incumbent controller {type(incumbent).__name__} is marked PRIVILEGED=True and cannot be wrapped in "
                "ChannelDelegationController"
            )
        if not (hasattr(primary, "reset") and hasattr(primary, "act")):
            raise TypeError(f"primary must implement reset(spec) and act(obs), got {type(primary).__name__}")
        if incumbent is not None and not (hasattr(incumbent, "reset") and hasattr(incumbent, "act")):
            raise TypeError(f"incumbent must implement reset(spec) and act(obs), got {type(incumbent).__name__}")
        self.primary = primary
        self.incumbent = incumbent
        self.delegate_unknown_dir = bool(delegate_unknown_dir)
        self.takeover_mask_fn = takeover_mask_fn
        self.static_takeover_mask = static_takeover_mask
        self._spec: Optional[PublicSpec] = None
        self._acc: Optional[TakeoverCoverageAccumulator] = None
        self._last_takeover_mask: Optional[torch.Tensor] = None
        self._last_writable_mask: Optional[torch.Tensor] = None
        self._last_issuable_mask: Optional[torch.Tensor] = None

    @property
    def accumulator(self) -> Optional[TakeoverCoverageAccumulator]:
        return self._acc

    @property
    def last_takeover_mask(self) -> Optional[torch.Tensor]:
        return self._last_takeover_mask

    @property
    def last_writable_mask(self) -> Optional[torch.Tensor]:
        return self._last_writable_mask

    @property
    def last_issuable_mask(self) -> Optional[torch.Tensor]:
        return self._last_issuable_mask

    def reset(self, spec: PublicSpec) -> None:
        self._spec = spec
        self._acc = None
        self._last_takeover_mask = None
        self._last_writable_mask = None
        self._last_issuable_mask = None
        self.primary.reset(spec)
        if self.incumbent is not None:
            self.incumbent.reset(spec)

    def resume(self, spec: PublicSpec) -> None:
        self._spec = spec
        if hasattr(self.primary, "resume"):
            self.primary.resume(spec)
        if self.incumbent is not None and hasattr(self.incumbent, "resume"):
            self.incumbent.resume(spec)

    def restart(self, mask: torch.Tensor) -> None:
        if hasattr(self.primary, "restart"):
            self.primary.restart(mask)
        if self.incumbent is not None and hasattr(self.incumbent, "restart"):
            self.incumbent.restart(mask)

    @torch.no_grad()
    def act(self, obs: Obs) -> torch.Tensor:
        raw_p = self.primary.act(obs)
        mv_pos = obs["mv_pos"]
        dev = mv_pos.device if isinstance(mv_pos, torch.Tensor) else torch.device("cpu")
        dt = mv_pos.dtype if isinstance(mv_pos, torch.Tensor) else torch.float32
        a_p = raw_p if isinstance(raw_p, torch.Tensor) else torch.as_tensor(raw_p, device=dev, dtype=dt)
        a_p = a_p.to(device=dev, dtype=dt)
        was_1d = a_p.ndim == 1
        if was_1d:
            a_p = a_p.unsqueeze(0)
        b_sz, nmv = int(a_p.shape[0]), int(a_p.shape[1])

        if self.incumbent is not None:
            raw_i = self.incumbent.act(obs)
            a_i = raw_i if isinstance(raw_i, torch.Tensor) else torch.as_tensor(raw_i, device=dev, dtype=dt)
            a_i = a_i.to(device=dev, dtype=dt)
            if a_i.ndim == 1:
                a_i = a_i.unsqueeze(0)
        else:
            a_i = torch.zeros_like(a_p)

        writable_b = resolve_public_writable_mv_mask(obs).to(device=dev)
        if writable_b.shape != (b_sz, nmv):
            writable_b = _as_bool_bm(writable_b, b_sz, nmv, dev, "writable_mask")
        issuable_b = resolve_public_issuable_mv_mask(obs).to(device=dev)
        if issuable_b.shape != (b_sz, nmv):
            issuable_b = _as_bool_bm(issuable_b, b_sz, nmv, dev, "issuable_mask")

        takeover_b = torch.ones((b_sz, nmv), dtype=torch.bool, device=dev)
        if self.delegate_unknown_dir:
            dir_k = resolve_obs_wp_dir_known(obs)
            dir_k_t = dir_k if isinstance(dir_k, torch.Tensor) else torch.as_tensor(dir_k, device=dev)
            takeover_b = takeover_b & _as_bool_bm(dir_k_t, b_sz, nmv, dev, "mv_wp_dir_known")
        if self.static_takeover_mask is not None:
            takeover_b = takeover_b & _as_bool_bm(
                self.static_takeover_mask, b_sz, nmv, dev, "static_takeover_mask"
            )
        if self.takeover_mask_fn is not None:
            fn_m = self.takeover_mask_fn(obs)
            takeover_b = takeover_b & _as_bool_bm(fn_m, b_sz, nmv, dev, "takeover_mask_fn(obs)")

        if self._acc is None or self._acc.batch_size != b_sz or self._acc.nmv != nmv or self._acc.device != dev:
            self._acc = TakeoverCoverageAccumulator(b_sz, nmv, device=dev)
        role_vis: Optional[torch.Tensor] = None
        if "wiring_role_id" in obs and obs["wiring_role_id"] is not None:
            role_vis = obs["wiring_role_id"]
        elif "mv_wp_dir_provenance" in obs and obs["mv_wp_dir_provenance"] is not None:
            prov_t = obs["mv_wp_dir_provenance"]
            if isinstance(prov_t, torch.Tensor):
                # Infer public disclosed role cleanly from mv_wp_dir_provenance without touching hidden roles:
                # 0 (bare_actuator) -> ROLE_DIRECT_ACTUATOR(0); 1 (plant_native_sp) -> ROLE_BUILT_IN_SP(1);
                # 2/3 (outer_pi_unverified/certified) -> ROLE_OUTER_PI_SP(2); 4/5 -> ROLE_UNKNOWN(3)
                role_vis = torch.where(
                    prov_t == 0,
                    0,
                    torch.where(prov_t == 1, 1, torch.where((prov_t == 2) | (prov_t == 3), 2, 3)),
                )
        elif "mv_write_point_pos" not in obs:
            # Unwired public observation: all MVs are bare direct actuators (ROLE_DIRECT_ACTUATOR = 0)
            role_vis = torch.zeros((b_sz, nmv), dtype=torch.long, device=dev)
        self._acc.update(takeover_b, writable_b, issuable_mask=issuable_b, role_id=role_vis)
        self._last_takeover_mask = takeover_b
        self._last_writable_mask = writable_b
        self._last_issuable_mask = issuable_b

        combined = torch.where(takeover_b, a_p, a_i)
        return combined.squeeze(0) if was_1d else combined

    def takeover_coverage_summary(
        self,
        unit_losses: Optional[torch.Tensor] = None,
        *,
        safe_pct: Optional[float] = None,
        in_spec_pct: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return canonical takeover coverage and honest whole-plant cost report."""
        if self._acc is None:
            raise RuntimeError("ChannelDelegationController has not executed any steps yet")
        fb_mode = "hold_wp" if self.incumbent is None else f"controller:{type(self.incumbent).__name__}"
        return self._acc.summary(
            unit_losses=unit_losses,
            safe_pct=safe_pct,
            in_spec_pct=in_spec_pct,
            delegation_fallback_mode=fb_mode,
        )


def evaluate_with_delegation(
    batches: ProcessBatch | Sequence[ProcessBatch],
    primary: Any,
    *,
    incumbent: Optional[Any] = None,
    delegate_unknown_dir: bool = True,
    takeover_mask_fn: Optional[Callable[[Obs], torch.Tensor]] = None,
    static_takeover_mask: Optional[torch.Tensor] = None,
    runner: Optional[Any] = None,
    steps: Optional[int] = None,
    initial_state: Optional[SimState] = None,
    units: str = "normalized",
    unpaired: bool = False,
    calm: bool = False,
    include_wp_dir_prior: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Run an honest full-plant `PublicRunner` evaluation with per-channel incumbent/Hold delegation."""
    from hflash.bench.runner import PublicRunner

    wrapped = ChannelDelegationController(
        primary,
        incumbent=incumbent,
        delegate_unknown_dir=delegate_unknown_dir,
        takeover_mask_fn=takeover_mask_fn,
        static_takeover_mask=static_takeover_mask,
    )
    eff_runner = (
        runner
        if runner is not None
        else PublicRunner(
            units=units,  # type: ignore[arg-type]
            unpaired=unpaired,
            calm=calm,
            include_wp_dir_prior=include_wp_dir_prior,
        )
    )
    res = eff_runner.run(batches, wrapped, steps=steps, initial_state=initial_state)
    summary = wrapped.takeover_coverage_summary(
        unit_losses=res.unit_losses,
        safe_pct=res.safe_pct,
        in_spec_pct=res.in_spec_pct,
    )
    return res, summary


__all__ = [
    "ChannelDelegationController",
    "TakeoverCoverageAccumulator",
    "compute_takeover_coverage_summary",
    "evaluate_with_delegation",
    "resolve_public_issuable_mv_mask",
    "resolve_public_writable_mv_mask",
]
