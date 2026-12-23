"""Causal Delay & RHP Reversal Adaptive Horizon Sizing (`aio/m5_search/horizon_adapt.py`).

Training/simulation-only search utility (ZERO deploy imports or deploy-controller dependencies!).

Scientific Purpose:
  - Fixed short horizons (`H_diff=12`, `H_roll=48`) go completely blind on `long_delay_rhp`
    plants (`dead in [28, 64]` with 2x throughput `phi`-warp + strong RHP inverse-response
    zeros `beta in [0.7*tau, 2.4*tau]`), yielding 100% zero gradient at `H_diff=12` and >50%
    wrong-sign gradients at `H=48` (stopping inside the inverse-response trough).
  - `compute_causal_delay_horizon` inspects ONLY causally frozen plant dynamics at `fork_tick`
    to size `h_roll_eff`, `h_diff_eff`, `gamma_eff`, compute-neutral `n_forks_eff`, and
    multi-knot `plan_len` / `knot_edges`.

Strict Constitutional Article 3 & Causality Guarantees:
  1. 100% Strictly Causal: calls `batch.freeze_at(fork_tick)` so ALL future segments
     (`seg_k > fork_tick`), future faults, future caps, and future wiring schedules are
     stripped before any parameter inspection.
  2. 100% Art. 3 Blind-Invariant: uses ONLY gain magnitudes `|K|`, `dead`, `p1r, p2r, p1i, p2i`,
     and mode-gain-normalized residues `(c0r, c1r) / (c0r + c1r)`. Invariant under both
     `K -> -K` and simultaneous `(K, c0r, c1r) -> (-K, -c0r, -c1r)`.
  3. Seamless 5-Domain Coverage: cleanly handles unwired linear, wired linear, pure mechanistic
     (`mech`), compositional (`comp`), and mother-graph (`mother`) batches with zero crashes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch

from hflash.core.types import ProcessBatch, SimState


H_MECH_FLOOR: int = 48


@dataclass
class DelayHorizonProfile:
    """Causally computed delay, RHP-reversal, and lag-adaptive horizon profile."""

    dd_p90: float
    rev_p90: float
    tau_p90: float
    wire_delay_max: float
    h_roll_eff: int
    h_diff_eff: int
    gamma_eff: float
    n_forks_eff: int
    plan_len: int
    knot_edges: tuple[int, ...]
    is_long_delay: bool
    # Per-unit strictly causal physics profile & inviolable non-pruning barrier (V4.3)
    dd_p90_u: tuple[float, ...] = ()
    rev_p90_u: tuple[float, ...] = ()
    tau_p90_u: tuple[float, ...] = ()
    wire_extra_u: tuple[float, ...] = ()
    is_mech_u: tuple[bool, ...] = ()
    h_no_prune_u: tuple[int, ...] = ()
    h_phys_settle_u: tuple[int, ...] = ()


def _align_up(val: float, step: int) -> int:
    s = max(1, int(step))
    return int(math.ceil(max(0.0, float(val)) / float(s))) * s


def _batched_masked_quantile(x: torch.Tensor, mask: torch.Tensor, q: float = 0.90) -> torch.Tensor:
    """Vectorized per-row masked linear-interpolation quantile `(B, N) -> (B,)` (zero CPU syncs)."""
    b = int(x.shape[0])
    dev = x.device
    if int(x.shape[1]) == 0:
        return torch.zeros((b,), device=dev, dtype=torch.float64)
    big = torch.full_like(x, float("inf"))
    x_s, _ = torch.sort(torch.where(mask, x, big), dim=1)
    cnt = mask.sum(dim=1)  # (B,) long
    has_any = cnt > 0
    pos = (cnt.clamp_min(1).to(dtype=torch.float64) - 1.0) * float(q)
    lo_i = pos.floor().to(dtype=torch.long)
    hi_i = pos.ceil().to(dtype=torch.long)
    frac = pos - lo_i.to(dtype=torch.float64)
    v_lo = x_s.gather(1, lo_i[:, None]).squeeze(1)
    v_hi = x_s.gather(1, hi_i[:, None]).squeeze(1)
    out = v_lo + frac * (v_hi - v_lo)
    return torch.where(has_any, out, torch.zeros_like(out))


def _extract_phi_for_batch(
    frozen_b: ProcessBatch,
    sim_state: Optional[SimState],
) -> torch.Tensor:
    """Return strictly causal per-unit load-warp `phi` of shape `(frozen_b.n,)` float64."""
    dev = frozen_b.device
    n = int(frozen_b.n)
    if sim_state is None or getattr(sim_state, "phi", None) is None:
        return torch.ones((n,), device=dev, dtype=torch.float64)
    phi_raw = sim_state.phi.detach().to(device=dev, dtype=torch.float64).reshape(-1)
    phi_raw = torch.nan_to_num(phi_raw, nan=1.0, posinf=1.0, neginf=1.0)
    if int(phi_raw.numel()) == n:
        return phi_raw.clamp(0.25, 3.0)
    if int(phi_raw.numel()) > 0 and n % int(phi_raw.numel()) == 0:
        rep = n // int(phi_raw.numel())
        return phi_raw.repeat_interleave(rep).clamp(0.25, 3.0)
    if int(phi_raw.numel()) > 0 and int(phi_raw.numel()) % n == 0:
        grp = int(phi_raw.numel()) // n
        return phi_raw.view(n, grp).mean(dim=1).clamp(0.25, 3.0)
    if int(phi_raw.numel()) > 0:
        return torch.full((n,), float(phi_raw.mean().item()), device=dev, dtype=torch.float64).clamp(0.25, 3.0)
    return torch.ones((n,), device=dev, dtype=torch.float64)


def _compute_wire_delay_max_per_unit(frozen_b: ProcessBatch) -> torch.Tensor:
    """Return per-unit max active `delay_ticks + period_ticks` across wired MVs, shape `(B,)` float64."""
    dev = frozen_b.device
    n = int(frozen_b.n)
    zeros = torch.zeros((n,), device=dev, dtype=torch.float64)
    ws = frozen_b.wiring_spec
    if ws is None or n == 0:
        return zeros
    delay_t = getattr(ws, "delay_ticks", None)
    period_t = getattr(ws, "period_ticks", None)
    if delay_t is None or period_t is None:
        return zeros
    tot = (
        delay_t.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        + period_t.detach().to(device=dev, dtype=torch.float64).clamp_min(1.0)
    )
    if tot.numel() == 0:
        return zeros
    if tot.ndim == 1:
        tot = tot[None, :].expand(n, -1)
    elif int(tot.shape[0]) != n:
        return torch.full((n,), float(tot.max().item()), device=dev, dtype=torch.float64)
    mvm = frozen_b.c.get("mvm")
    if isinstance(mvm, torch.Tensor) and tuple(mvm.shape) == tuple(tot.shape):
        mv_act = mvm.to(device=dev) > 0
        masked = torch.where(mv_act, tot, torch.zeros_like(tot))
        return masked.amax(dim=1)
    return tot.amax(dim=1)


def _compute_wire_delay_max(frozen_b: ProcessBatch) -> float:
    """Return max active `delay_ticks + period_ticks` across wired MVs, or `0.0` if unwired."""
    per_u = _compute_wire_delay_max_per_unit(frozen_b)
    if per_u.numel() == 0:
        return 0.0
    return float(per_u.max().item())


def _extract_mech_din_per_unit(frozen_b: ProcessBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return strictly causal `(is_mech_u: (B,) bool, mech_din_max_u: (B,) float64)` from `frozen_b.mech_groups`."""
    dev = frozen_b.device
    n = int(frozen_b.n)
    is_mech_u = torch.zeros((n,), device=dev, dtype=torch.bool)
    mech_din_u = torch.zeros((n,), device=dev, dtype=torch.float64)
    if n == 0:
        return is_mech_u, mech_din_u
    if frozen_b._has_all_mech is True or ("K" not in frozen_b.lay):
        is_mech_u.fill_(True)
    if "mrow" in frozen_b.c:
        is_mech_u = is_mech_u | (frozen_b.c["mrow"].to(device=dev) > 0).any(dim=-1)
    if frozen_b.mech_groups:
        nmv = int(frozen_b.nmv)
        nu = int(frozen_b.nu)
        dmax_f = float(frozen_b.dmax)
        for g in frozen_b.mech_groups:
            idx_g = g.idx.detach().to(device=dev, dtype=torch.long)
            if idx_g.numel() == 0:
                continue
            is_mech_u[idx_g] = True
            din_g = g.din.detach().to(device=dev, dtype=torch.float64).clamp(0.0, dmax_f)
            if din_g.ndim == 2 and din_g.shape[1] > 0:
                chan_g = g.chan.detach().to(device=dev, dtype=torch.long)
                mv_ch = chan_g < nmv
                has_mv_row = mv_ch.any(dim=1, keepdim=True)
                use_ch = torch.where(has_mv_row, mv_ch, chan_g < nu)
                din_masked = torch.where(use_ch, din_g, torch.zeros_like(din_g))
                din_row_max = din_masked.amax(dim=1)
                mech_din_u.scatter_reduce_(0, idx_g, din_row_max, reduce="amax", include_self=True)
    return is_mech_u, mech_din_u


def _has_linear_dynamics(frozen_b: ProcessBatch) -> bool:
    """Return True iff `frozen_b` has linear process rows with `(K, dead, p1r, p2r, c0r, c1r)`."""
    req = ("K", "dead", "p1r", "p2r", "p1i", "p2i", "c0r", "c1r")
    if not all(k in frozen_b.lay for k in req):
        return False
    if frozen_b._has_all_mech is True:
        return False
    if frozen_b.mech_groups and "mrow" in frozen_b.c and "prc" in frozen_b.c:
        has_lin = bool(((frozen_b.c["prc"] > 0) & (frozen_b.c["mrow"] <= 0)).any().item())
        return has_lin
    return True


def _closed_form_rhp_reversal_ticks(
    p1r: torch.Tensor,
    p2r: torch.Tensor,
    p1i: torch.Tensor,
    p2i: torch.Tensor,
    c0r: torch.Tensor,
    c1r: torch.Tensor,
    phi_3d: torch.Tensor,
) -> torch.Tensor:
    """Compute sign-invariant RHP inverse-response zero-crossing time in ticks.

    For a 2nd-order real-pole channel with normalized mode step response:
        h(s) = 1 - c0_n * exp(p1 * s) - c1_n * exp(p2 * s),   c0_n + c1_n = 1
    where `c0_n = c0r / (c0r + c1r)` and `c1_n = c1r / (c0r + c1r)`:
      - Initial slope `h'(0) = -(c0_n * p1 + c1_n * p2) = -beta * p1 * p2`.
      - RHP zero (`beta > 0`) occurs iff `c0_n * p1 + c1_n * p2 > 0` (opposite sign to
        steady-state mode gain `1.0`), which is 100% invariant under both `K -> -K` and
        `(K, c0r, c1r) -> (-K, -c0r, -c1r)`.
      - Exact zero-crossing `h(s_cross) = 0` is initialized at the closed-form analytical
        upper bound `s0 = (-1 / p_slow) * ln(c_slow)` and refined by 3 safeguarded Newton
        steps (`< 1e-7` accuracy), then scaled to ticks via `s_cross / phi`.
    """
    g_mode = c0r + c1r
    valid_mode = g_mode.abs() > 1e-6
    g_safe = torch.where(valid_mode, g_mode, torch.ones_like(g_mode))
    c0_n = c0r / g_safe
    c1_n = c1r / g_safe

    is_real_2 = (
        valid_mode
        & (p1i.abs() < 1e-6)
        & (p2i.abs() < 1e-6)
        & (p1r < -1e-6)
        & (p2r < -1e-6)
        & ((p1r - p2r).abs() > 1e-6)
        & (c0_n.abs() > 1e-6)
        & (c1_n.abs() > 1e-6)
    )

    # Exact recovered zero time-constant beta = (c0_n * p1r + c1_n * p2r) / (p1r * p2r).
    # Since p1r < 0 and p2r < 0, p1r * p2r > 0, so beta > 0 iff initial slope < 0 (RHP inverse response).
    p_prod = (p1r * p2r).clamp_min(1e-12)
    beta_rec = torch.where(is_real_2, (c0_n * p1r + c1_n * p2r) / p_prod, torch.zeros_like(p1r))

    p1_slower = p1r >= p2r
    p_slow = torch.where(p1_slower, p1r, p2r)
    p_fast = torch.where(p1_slower, p2r, p1r)
    c_slow = torch.where(p1_slower, c0_n, c1_n)
    c_fast = torch.where(p1_slower, c1_n, c0_n)

    is_rhp = is_real_2 & (beta_rec > 1e-4) & (c_slow > 1.0 + 1e-6) & (c_fast < -1e-6)

    # Closed-form trough time s_peak (exact lower bound on zero-crossing time)
    # and slow-pole crossing s_hi = tau_slow * ln(c_slow) (exact tight upper bound).
    tau_slow = -1.0 / p_slow.clamp_max(-1e-6)
    pole_gap = (p_slow - p_fast).clamp_min(1e-9)
    ratio_peak = ((-c_fast * p_fast) / (c_slow * p_slow).clamp_max(-1e-12)).clamp_min(1.0)
    s_peak = torch.log(ratio_peak) / pole_gap
    s_hi = tau_slow * torch.log(c_slow.clamp_min(1.0 + 1e-6))

    s_cur = torch.where(is_rhp, s_hi, torch.zeros_like(p1r))
    for _ in range(3):
        exp_s = torch.exp((p_slow * s_cur).clamp(-80.0, 0.0))
        exp_f = torch.exp((p_fast * s_cur).clamp(-80.0, 0.0))
        f_val = 1.0 - c_slow * exp_s - c_fast * exp_f
        fp_val = (-c_slow * p_slow * exp_s - c_fast * p_fast * exp_f).clamp_min(1e-9)
        s_next = (s_cur - f_val / fp_val).clamp(min=s_peak, max=s_hi)
        s_cur = torch.where(is_rhp, s_next, torch.zeros_like(s_cur))

    rev_ticks = (s_cur / phi_3d).clamp(0.0, 240.0)
    return torch.where(is_rhp, rev_ticks, torch.zeros_like(rev_ticks))


def _dominant_lag_ticks(
    p1r: torch.Tensor,
    p2r: torch.Tensor,
    p1i: torch.Tensor,
    p2i: torch.Tensor,
    c0r: torch.Tensor,
    c1r: torch.Tensor,
    phi_3d: torch.Tensor,
    tlag: Optional[torch.Tensor] = None,
    nlag: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute sign-invariant dominant effective lag in ticks (float64)."""
    g_mode = c0r + c1r
    valid_mode = g_mode.abs() > 1e-6
    g_safe = torch.where(valid_mode, g_mode, torch.ones_like(g_mode))
    c0_n = c0r / g_safe
    c1_n = c1r / g_safe

    tau1 = -1.0 / p1r.clamp_max(-1e-6)
    has_p2 = (c1_n.abs() > 1e-6) | (p2i.abs() > 1e-6)
    tau2 = torch.where(has_p2, -1.0 / p2r.clamp_max(-1e-6), torch.zeros_like(tau1))

    is_complex = (p1i.abs() > 1e-6) | (p2i.abs() > 1e-6)
    is_pos_mix = (~is_complex) & has_p2 & (c0_n >= 0.0) & (c1_n >= 0.0)
    # Positive parallel modes (incl. slow tail_m): mean residence time c0_n*tau1 + c1_n*tau2
    # prevents tiny-weight ultra-slow recycle tails from artificially inflating dominant lag.
    tau_mix = c0_n * tau1 + c1_n * tau2
    tau_dom = torch.where(
        is_complex,
        tau1,
        torch.where(is_pos_mix, tau_mix, torch.maximum(tau1, tau2)),
    )
    tau_ticks = tau_dom / phi_3d

    if tlag is not None and nlag is not None:
        extra = (nlag.to(dtype=torch.float64).clamp_min(0.0) * tlag.to(dtype=torch.float64).clamp_min(0.0))[:, :, None]
        tau_ticks = tau_ticks + extra / phi_3d

    return tau_ticks.clamp(0.0, 240.0)


@torch.no_grad()
def compute_causal_delay_horizon(
    batch: ProcessBatch,
    sim_state: Optional[SimState],
    fork_tick: int,
    *,
    base_horizon: int = 48,
    max_horizon: int = 144,
    base_diff_horizon: int = 20,
    max_diff_horizon: int = 136,
    base_gamma: float = 0.985,
    base_forks: int = 6,
    min_forks: int = 3,
    refresh: int = 8,
) -> DelayHorizonProfile:
    """Compute a strictly causal, Art. 3 blind-invariant adaptive horizon profile at `fork_tick`.

    Args:
        batch: Hflash `ProcessBatch` (any of the 5 domains: linear unwired, linear wired,
            mechanistic `mech`, compositional `comp`, or `mother` graph).
        sim_state: Current `SimState` at `fork_tick` (reads causal `sim_state.phi` only;
            if `None`, assumes `phi = 1.0`).
        fork_tick: Decision tick `t_f >= 0`. Strictly freezes `batch` via `freeze_at(fork_tick)`.
        base_horizon: Baseline search rollout horizon (default `48`).
        max_horizon: Maximum adaptive search rollout horizon (default `144`).
        base_diff_horizon: Baseline differentiable proposal horizon (default `20`).
        max_diff_horizon: Maximum adaptive differentiable proposal horizon (default `136`).
        base_gamma: Baseline discount factor (default `0.985`).
        base_forks: Baseline fork budget per episode at `base_horizon` (default `6`).
        min_forks: Lower clamp on compute-neutral scaled fork budget (default `3`).
        refresh: Alignment granularity for `h_roll_eff` (default `8`).

    Returns:
        `DelayHorizonProfile` with strictly causal, blind-invariant horizon & knot sizing.
    """
    k_fork = max(0, int(fork_tick))
    base_h = max(1, int(base_horizon))
    max_h = max(base_h, int(max_horizon))
    ref = max(1, int(refresh))
    base_dh = max(1, int(base_diff_horizon))
    max_dh_cfg = max(1, int(max_diff_horizon))
    base_f = max(1, int(base_forks))
    min_f = max(1, min(base_f, int(min_forks)))

    # 1. Strict causal freeze at fork_tick (strips ALL seg_k > fork_tick, future faults/caps/wiring)
    frozen_b = batch.freeze_at(k_fork)
    dev = frozen_b.device
    n_u = int(frozen_b.n)
    wire_delay_max_u = _compute_wire_delay_max_per_unit(frozen_b)  # (B,) float64
    wire_extra_u_t = (wire_delay_max_u - 1.0).clamp_min(0.0)
    wire_delay_max = float(wire_delay_max_u.max().item()) if n_u > 0 else 0.0
    wire_extra = max(0.0, wire_delay_max - 1.0)

    is_mech_u_t, mech_din_u_t = _extract_mech_din_per_unit(frozen_b)
    dd_p90_u_t = torch.zeros((n_u,), device=dev, dtype=torch.float64)
    rev_p90_u_t = torch.zeros((n_u,), device=dev, dtype=torch.float64)
    tau_p90_u_t = torch.zeros((n_u,), device=dev, dtype=torch.float64)

    dd_p90 = 0.0
    rev_p90 = 0.0
    tau_p90 = 0.0

    # 2. Extract strictly causal, magnitude/pole-only delay, RHP-reversal, and lag statistics
    if _has_linear_dynamics(frozen_b) and frozen_b.nmv > 0 and frozen_b.ncv > 0:
        nmv = int(frozen_b.nmv)
        seg0 = torch.zeros((frozen_b.n,), dtype=torch.long, device=dev)
        P = frozen_b.params(seg0, k_fork)
        t = frozen_b.task(seg0, k_fork)
        c = frozen_b.c

        phi_1d = _extract_phi_for_batch(frozen_b, sim_state)  # (B,) float64
        phi_3d = phi_1d[:, None, None]  # (B, 1, 1)

        k_abs = P["K"][:, :, :nmv].detach().to(dtype=torch.float64).abs()
        dead_mv = P["dead"][:, :, :nmv].detach().to(dtype=torch.float64).clamp_min(0.0)
        p1r = P["p1r"][:, :, :nmv].detach().to(dtype=torch.float64)
        p2r = P["p2r"][:, :, :nmv].detach().to(dtype=torch.float64)
        p1i = P["p1i"][:, :, :nmv].detach().to(dtype=torch.float64)
        p2i = P["p2i"][:, :, :nmv].detach().to(dtype=torch.float64)
        c0r = P["c0r"][:, :, :nmv].detach().to(dtype=torch.float64)
        c1r = P["c1r"][:, :, :nmv].detach().to(dtype=torch.float64)

        row_ctrl = (c["prc"] > 0) & ((c["trk"] > 0) | (c["zon"] > 0))
        if "mrow" in c:
            row_ctrl = row_ctrl & (c["mrow"] <= 0)
        if "rst" in c:
            non_rst = row_ctrl & (c["rst"] <= 0)
            if bool(non_rst.any().item()):
                row_ctrl = non_rst

        mv_act = c["mvm"] > 0
        if "ulo" in t and "uhi" in t:
            mv_free = mv_act & (t["uhi"] > t["ulo"])
            if bool(mv_free.any().item()):
                mv_act = mv_free

        pair_base = row_ctrl[:, :, None] & mv_act[:, None, :] & (k_abs > 1e-4)
        # Focus on significant controlled MV->CV couplings (>= 25% of each row's dominant |K|)
        # so weak far-off cross-terms do not falsely inflate normal fast plants.
        k_row_max = (k_abs * mv_act[:, None, :].to(dtype=torch.float64)).amax(dim=-1, keepdim=True).clamp_min(1e-6)
        pair_sig = pair_base & (k_abs >= 0.25 * k_row_max)
        pair_mask = pair_sig if bool(pair_sig.any().item()) else pair_base

        if bool(pair_mask.any().item()):
            dd_eff = (dead_mv / phi_3d).clamp(0.0, float(frozen_b.dmax))
            rev_ticks = _closed_form_rhp_reversal_ticks(p1r, p2r, p1i, p2i, c0r, c1r, phi_3d)
            tlag_t = P["tlag"].detach() if "tlag" in P else None
            nlag_t = c["nlag"].detach() if "nlag" in c else None
            tau_ticks = _dominant_lag_ticks(p1r, p2r, p1i, p2i, c0r, c1r, phi_3d, tlag=tlag_t, nlag=nlag_t)

            dd_vals = dd_eff[pair_mask]
            rev_vals = rev_ticks[pair_mask]
            tau_vals = tau_ticks[pair_mask]

            dd_p90 = float(torch.quantile(dd_vals, 0.90).item())
            rev_p90 = float(torch.quantile(rev_vals, 0.90).item())
            tau_p90 = float(torch.quantile(tau_vals, 0.90).item())

            # Per-unit vectorized 90th percentiles (zero per-unit GPU syncs!)
            has_sig_u = pair_sig.any(dim=(1, 2))[:, None, None]
            pair_mask_u = torch.where(has_sig_u, pair_sig, pair_base)
            dd_p90_u_t = _batched_masked_quantile(dd_eff.reshape(n_u, -1), pair_mask_u.reshape(n_u, -1), 0.90)
            rev_p90_u_t = _batched_masked_quantile(rev_ticks.reshape(n_u, -1), pair_mask_u.reshape(n_u, -1), 0.90)
            tau_p90_u_t = _batched_masked_quantile(tau_ticks.reshape(n_u, -1), pair_mask_u.reshape(n_u, -1), 0.90)

    # Mechanistic units inherit causal `din` transport delays from `frozen_b.mech_groups`
    dd_p90_u_t = torch.where(is_mech_u_t, torch.maximum(dd_p90_u_t, mech_din_u_t), dd_p90_u_t)

    # Single stacked transfer of per-unit physics stats to CPU (ZERO per-unit GPU syncs)
    if n_u > 0:
        packed_u = (
            torch.stack(
                (
                    dd_p90_u_t,
                    rev_p90_u_t,
                    tau_p90_u_t,
                    wire_extra_u_t,
                    is_mech_u_t.to(dtype=torch.float64),
                ),
                dim=0,
            )
            .detach()
            .cpu()
            .tolist()
        )
        dd_u_tup = tuple(float(x) for x in packed_u[0])
        rev_u_tup = tuple(float(x) for x in packed_u[1])
        tau_u_tup = tuple(float(x) for x in packed_u[2])
        wire_u_tup = tuple(float(x) for x in packed_u[3])
        mech_u_tup = tuple(bool(x > 0.5) for x in packed_u[4])
        h_no_prune_list: list[int] = []
        h_phys_settle_list: list[int] = []
        mech_floor_eff = min(max_h, max(base_h, H_MECH_FLOOR))
        for u_i in range(n_u):
            dd_i = dd_u_tup[u_i]
            rev_i = rev_u_tup[u_i]
            tau_i = tau_u_tup[u_i]
            wire_i = wire_u_tup[u_i]
            is_m_i = mech_u_tup[u_i]
            h_np_i = _align_up(dd_i + 1.5 * rev_i + 0.5 * tau_i + wire_i + 8.0, ref)
            h_no_prune_list.append(h_np_i)
            tau_m_i = min(0.25 * tau_i, 8.0)
            raw_r_i = dd_i + 1.5 * rev_i + 16.0 + tau_m_i + wire_i
            h_fl_i = mech_floor_eff if is_m_i else base_h
            h_phys_settle_list.append(max(h_fl_i, min(max_h, _align_up(raw_r_i, ref))))
        h_no_prune_u_tup = tuple(h_no_prune_list)
        h_phys_settle_u_tup = tuple(h_phys_settle_list)
    else:
        dd_u_tup = ()
        rev_u_tup = ()
        tau_u_tup = ()
        wire_u_tup = ()
        mech_u_tup = ()
        h_no_prune_u_tup = ()
        h_phys_settle_u_tup = ()

    # 3. Adaptive rollout & differentiable horizons covering dead-time + RHP reversal + settling
    tau_margin = min(0.25 * tau_p90, 8.0)
    settling_roll = 16.0 + tau_margin
    settling_diff = 12.0 + tau_margin

    raw_roll = dd_p90 + 1.5 * rev_p90 + settling_roll + wire_extra
    h_roll_aligned = _align_up(raw_roll, ref)
    h_roll_eff = max(base_h, min(max_h, h_roll_aligned))

    raw_diff = dd_p90 + 1.5 * rev_p90 + settling_diff + wire_extra
    hi_dh = min(h_roll_eff, max_dh_cfg)
    lo_dh = min(base_dh, hi_dh)
    h_diff_eff = max(lo_dh, min(hi_dh, int(math.ceil(raw_diff))))

    gamma_eff = max(float(base_gamma), 1.0 - 0.72 / float(h_roll_eff))
    if h_roll_eff > base_h:
        n_forks_eff = max(min_f, int(round(float(base_f) * float(base_h) / float(h_roll_eff))))
    else:
        n_forks_eff = base_f

    plan_len = 16 if dd_p90 >= 24.0 else 12
    knot_edges: tuple[int, ...] = (0, 4, 8, 12, 16) if plan_len == 16 else (0, 2, 4, 8, 12)
    is_long_delay = bool((dd_p90 >= 24.0) or (rev_p90 >= 12.0) or (h_roll_eff > base_h))

    return DelayHorizonProfile(
        dd_p90=dd_p90,
        rev_p90=rev_p90,
        tau_p90=tau_p90,
        wire_delay_max=wire_delay_max,
        h_roll_eff=h_roll_eff,
        h_diff_eff=h_diff_eff,
        gamma_eff=gamma_eff,
        n_forks_eff=n_forks_eff,
        plan_len=plan_len,
        knot_edges=knot_edges,
        is_long_delay=is_long_delay,
        dd_p90_u=dd_u_tup,
        rev_p90_u=rev_u_tup,
        tau_p90_u=tau_u_tup,
        wire_extra_u=wire_u_tup,
        is_mech_u=mech_u_tup,
        h_no_prune_u=h_no_prune_u_tup,
        h_phys_settle_u=h_phys_settle_u_tup,
    )
