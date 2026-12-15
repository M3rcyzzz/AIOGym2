"""Counterfactual evaluation harness for announced target-change schedules (#342).

Evaluates a single pure-neural controller (identical weights) across matched twin futures
`(stay, switch)` that share IDENTICAL physics, initial state, 112-step pre-takeover history,
exogenous disturbances, sensor noise, MV permissions, and sampling clocks — differing ONLY
in whether the tracked targets switch on schedule and WHEN the confirmed schedule is released.

Modes tested:
  - `no_notice` (lead = 0): switch becomes known only when it takes effect.
  - `lead_16`, `lead_48`, `confirmed_at_takeover`: confirmed schedule released ahead of switch.
  - `wrong_order`: false confirmed announcement of a switch on the `stay` world (prices false-notice cost).
  - `rescheduled`: revision moves an announced switch later before its original effective time.
  - `cancelled`: confirmed announcement is revoked (`status='revoked'`) prior to original switch.
  - `forecast_only`: `status='forecast'` (v1 confirmed-only path ignores forecast; zero divergence vs `no_notice`).
  - `late_arrival`: revision arrives only after switch (verifies strictly zero history backfill).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import torch

from hflash.bench.runner import _normalize_action
from hflash.protocol.obs import (
    SCHEDULE_MAX_EVENTS,
    ScheduleEvent,
    ScheduleLedger,
    encode_public_schedule,
)

SCHEDULE_FAMILIES: tuple[str, ...] = ("quick", "slow", "reverse", "beyond")
PAST_STEPS: int = 112
HORIZON_STEPS: int = 192


@dataclass
class ScheduleTwinOrder:
    """Matched twin-future 2-MV / 3-CV benchmark batch (`stay` vs `switch`) from #342."""

    family: str
    n_pairs: int
    dt_s: float
    delay: np.ndarray        # (n_pairs, 2) int
    fast: np.ndarray         # (n_pairs, 2)
    slow: np.ndarray         # (n_pairs, 2)
    inverse: np.ndarray      # (n_pairs, 2)
    G: np.ndarray            # (n_pairs, 3, 2)
    width: np.ndarray        # (n_pairs, 1) zone half-width for CV2
    box: np.ndarray          # (n_pairs, 2) MV amplitude box [-box, +box]
    speed: np.ndarray        # (n_pairs, 2) MV single-step slew
    forced: np.ndarray       # (n_pairs, PAST+1, 2) pre-takeover command history
    r_switch: np.ndarray     # (n_pairs, H, 3) scheduled switch trajectory
    r_stay: np.ndarray       # (n_pairs, H, 3) stay-at-initial trajectory
    t1: np.ndarray           # (n_pairs, 2) first switch step per tracked CV
    t2: np.ndarray           # (n_pairs, 2) second switch step per tracked CV
    first_switch: np.ndarray # (n_pairs,) earliest switch step across tracked CVs
    load: np.ndarray         # (n_pairs, PAST+H, 3) exogenous disturbance
    present: np.ndarray      # (n_pairs, PAST+H+1, 3) bool sample availability clock
    noise: np.ndarray        # (n_pairs, PAST+H+1, 3) sensor noise
    permit: np.ndarray       # (n_pairs, H, 2) MV permission mask


def build_schedule_twin_orders(
    *,
    family: str = "reverse",
    n_pairs: int = 4,
    seed: int = 34201,
    dt_s: float = 1.0,
) -> ScheduleTwinOrder:
    """Construct matched twin-future synthetic orders (`stay` vs `switch`) per #342."""
    if family not in SCHEDULE_FAMILIES:
        raise ValueError(f"Unsupported family={family!r}; expected one of {SCHEDULE_FAMILIES}")
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be > 0, got {dt_s}")
    n = int(n_pairs)
    rng = np.random.default_rng(int(seed))
    s = (n, 2)

    if family == "quick":
        delay = np.column_stack([rng.integers(0, 5, n), rng.integers(1, 9, n)])
    elif family == "beyond":
        delay = np.column_stack([rng.integers(36, 60, n), rng.integers(65, 96, n)])
    else:
        delay = np.column_stack([rng.integers(14, 30, n), rng.integers(29, 60, n)])

    fast = rng.uniform(2.2, 4.4, s)
    slow = rng.uniform(7.5, 15.8, s)
    inverse = rng.uniform(0.0, 0.18, s) if family == "slow" else rng.uniform(0.5, 2.15, s)
    G = np.stack(
        [
            np.stack([rng.uniform(0.95, 2.5, n), rng.uniform(-0.83, 0.41, n)], axis=1),
            np.stack([rng.uniform(-0.35, 0.84, n), -rng.uniform(0.95, 2.22, n)], axis=1),
            rng.uniform(-0.76, 0.77, (n, 2)),
        ],
        axis=1,
    )
    width = rng.uniform(0.94, 1.67, (n, 1))
    box = rng.uniform(5.2, 7.2, s)
    speed = rng.uniform(0.62, 1.0, s)

    # Identical 112-step pre-takeover ramp/plateau prefix settling back to u = 0
    past = np.arange(-PAST_STEPS + 1, 1)[None, :, None]
    period = np.stack([rng.integers(6, 15, size=n), rng.integers(9, 17, size=n)], axis=1)
    phase = rng.integers(1, 8, size=s)
    cycles = (past + phase[:, None, :]) // period[:, None, :]
    tgt_pre = np.where(cycles % 2 == 0, 1.0, -1.0) * rng.uniform(0.6, 1.28, s)[:, None, :]
    tgt_pre = np.where(past >= -rng.integers(6, 19, size=(n, 1, 1)), 0.0, tgt_pre)
    forced = np.zeros((n, PAST_STEPS + 1, 2), dtype=np.float64)
    for i in range(PAST_STEPS):
        forced[:, i + 1] = forced[:, i] + np.clip(tgt_pre[:, i] - forced[:, i], -1.0, 1.0)
    assert float(np.max(np.abs(forced[:, -1]))) < 1e-9

    # Twin production schedules: stay at initial target vs two scheduled grade changes
    k = np.arange(HORIZON_STEPS)[None, :, None]
    initial = rng.uniform(1.25, 3.95, s) * rng.choice([-1.0, 1.0], size=s)
    after = -initial * rng.uniform(0.43, 1.1, s)
    end = initial * rng.uniform(0.12, 0.89, s)
    t1 = rng.integers(43, 90, size=(n, 2))
    t2 = rng.integers(101, 156, size=(n, 2))
    goal_sw = np.where(k < t1[:, None, :], initial[:, None, :], np.where(k < t2[:, None, :], after[:, None, :], end[:, None, :]))
    goal_st = np.broadcast_to(initial[:, None, :], goal_sw.shape).copy()
    r_switch = np.concatenate([goal_sw, np.zeros((n, HORIZON_STEPS, 1))], axis=2)
    r_stay = np.concatenate([goal_st, np.zeros((n, HORIZON_STEPS, 1))], axis=2)
    first_switch = np.minimum(t1[:, 0], t1[:, 1])

    drift = rng.uniform(-0.57, 0.57, (n, 1, 3)) * ((k >= 32) & (k < 135))
    drift = drift + rng.uniform(-0.30, 0.30, (n, 1, 3)) * (k >= 78)
    load = np.concatenate([np.zeros((n, PAST_STEPS, 3)), drift], axis=1)

    t_grid = np.arange(-PAST_STEPS, HORIZON_STEPS + 1)[None, :, None]
    present = np.repeat(np.ones((n, 1, 3), dtype=bool), PAST_STEPS + HORIZON_STEPS + 1, axis=1)
    present[:, :, 0] = (t_grid[:, :, 0] % 19) != 7
    present[:, :, 2] = (t_grid[:, :, 0] % 7) == 0
    changing = np.diff(r_switch, axis=1, prepend=np.zeros((n, 1, 3))) != 0.0
    present[:, PAST_STEPS : PAST_STEPS + HORIZON_STEPS] |= changing

    noise = rng.normal(0.0, 0.016, size=(n, PAST_STEPS + HORIZON_STEPS + 1, 3))
    permit = np.ones((n, HORIZON_STEPS, 2), dtype=np.float64)
    permit[:, 57:70, 1] = 0.0

    return ScheduleTwinOrder(
        family=family,
        n_pairs=n,
        dt_s=float(dt_s),
        delay=delay,
        fast=fast,
        slow=slow,
        inverse=inverse,
        G=G,
        width=width,
        box=box,
        speed=speed,
        forced=forced,
        r_switch=r_switch,
        r_stay=r_stay,
        t1=t1,
        t2=t2,
        first_switch=first_switch,
        load=load,
        present=present,
        noise=noise,
        permit=permit,
    )


def _make_pair_ledgers(
    order: ScheduleTwinOrder,
    mode: str,
) -> tuple[list[ScheduleLedger], list[ScheduleLedger], np.ndarray]:
    """Build `(ledgers_stay, ledgers_switch, release_step)` for one announcement scenario."""
    n = order.n_pairs
    dt = order.dt_s
    led_stay: list[ScheduleLedger] = []
    led_switch: list[ScheduleLedger] = []
    release = np.zeros((n,), dtype=np.int64)

    for i in range(n):
        fs = int(order.first_switch[i])
        if mode == "no_notice":
            rel = fs
            ev_st: list[ScheduleEvent] = []
            ev_sw: list[ScheduleEvent] = []
        elif mode == "lead_16":
            rel = max(0, fs - 16)
            ev_st = []
            ev_sw = [
                ScheduleEvent(ci, f"sw1_c{ci}", 1, rel * dt, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ] + [
                ScheduleEvent(ci, f"sw2_c{ci}", 1, rel * dt, int(order.t2[i, ci]) * dt, float(order.r_switch[i, int(order.t2[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ]
        elif mode == "lead_48":
            rel = max(0, fs - 48)
            ev_st = []
            ev_sw = [
                ScheduleEvent(ci, f"sw1_c{ci}", 1, rel * dt, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ] + [
                ScheduleEvent(ci, f"sw2_c{ci}", 1, rel * dt, int(order.t2[i, ci]) * dt, float(order.r_switch[i, int(order.t2[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ]
        elif mode == "confirmed_at_takeover":
            rel = 0
            ev_st = []
            ev_sw = [
                ScheduleEvent(ci, f"sw1_c{ci}", 1, 0.0, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ] + [
                ScheduleEvent(ci, f"sw2_c{ci}", 1, 0.0, int(order.t2[i, ci]) * dt, float(order.r_switch[i, int(order.t2[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ]
        elif mode == "wrong_order":
            # False confirmed announcement on the stay world (switch never occurs!)
            rel = max(0, fs - 32)
            ev_st = [
                ScheduleEvent(ci, f"false_c{ci}", 1, rel * dt, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ]
            ev_sw = []
        elif mode == "rescheduled":
            # Revision 1 announces early switch at t1 - 8; Revision 2 corrects effective_time back to true t1
            rel = max(0, fs - 32)
            rev2_t = max(rel + 4, fs - 16)
            ev_st = []
            ev_sw = []
            for ci in (0, 1):
                t1_i = int(order.t1[i, ci])
                tgt1 = float(order.r_switch[i, t1_i, ci])
                ev_sw.append(ScheduleEvent(ci, f"sw1_c{ci}", 1, rel * dt, max(rel + 1, t1_i - 8) * dt, tgt1, status="confirmed"))
                ev_sw.append(ScheduleEvent(ci, f"sw1_c{ci}", 2, rev2_t * dt, t1_i * dt, tgt1, status="confirmed"))
        elif mode == "cancelled":
            # Confirmed at rel, then explicitly revoked before switch on the stay world
            rel = max(0, fs - 32)
            rev_t = max(rel + 6, fs - 12)
            ev_st = []
            for ci in (0, 1):
                t1_i = int(order.t1[i, ci])
                tgt1 = float(order.r_switch[i, t1_i, ci])
                ev_st.append(ScheduleEvent(ci, f"can_c{ci}", 1, rel * dt, t1_i * dt, tgt1, status="confirmed"))
                ev_st.append(ScheduleEvent(ci, f"can_c{ci}", 2, rev_t * dt, t1_i * dt, tgt1, status="revoked"))
            ev_sw = []
        elif mode == "forecast_only":
            rel = 0
            ev_st = []
            ev_sw = [
                ScheduleEvent(ci, f"fc1_c{ci}", 1, 0.0, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="forecast")
                for ci in (0, 1)
            ]
        elif mode == "late_arrival":
            # Revision becomes available ONLY after switch already took effect (must never backfill!)
            rel = fs
            ev_st = []
            ev_sw = [
                ScheduleEvent(ci, f"late_c{ci}", 1, (int(order.t1[i, ci]) + 2) * dt, int(order.t1[i, ci]) * dt, float(order.r_switch[i, int(order.t1[i, ci]), ci]), status="confirmed")
                for ci in (0, 1)
            ]
        else:
            raise ValueError(f"Unsupported schedule mode={mode!r}")

        release[i] = rel
        led_stay.append(ScheduleLedger(ev_st))
        led_switch.append(ScheduleLedger(ev_sw))
    return led_stay, led_switch, release


@torch.no_grad()
def run_schedule_notice_falsification(
    make_controller: Callable[[], Any],
    *,
    family: str = "reverse",
    n_pairs: int = 2,
    seed: int = 34201,
    dt_s: float = 1.0,
    horizon: int = HORIZON_STEPS,
    modes: Sequence[str] = (
        "no_notice",
        "lead_16",
        "lead_48",
        "confirmed_at_takeover",
        "wrong_order",
        "rescheduled",
        "cancelled",
        "forecast_only",
        "late_arrival",
    ),
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run causal counterfactual schedule-notice falsification on one pure-neural controller (#342)."""
    dev = torch.device(device)
    H_use = min(int(horizon), HORIZON_STEPS)
    order = build_schedule_twin_orders(family=family, n_pairs=n_pairs, seed=seed, dt_s=dt_s)
    n = order.n_pairs
    B = 2 * n  # [0..n-1: stay futures, n..2n-1: switch futures]

    # Duplicate twin parameters identically across [stay, switch]
    delay = np.concatenate([order.delay, order.delay], axis=0)
    fast = np.concatenate([order.fast, order.fast], axis=0)
    slow = np.concatenate([order.slow, order.slow], axis=0)
    inverse = np.concatenate([order.inverse, order.inverse], axis=0)
    G = np.concatenate([order.G, order.G], axis=0)
    width = np.concatenate([order.width, order.width], axis=0)
    box = np.concatenate([order.box, order.box], axis=0)
    speed = np.concatenate([order.speed, order.speed], axis=0)
    forced = np.concatenate([order.forced, order.forced], axis=0)
    load = np.concatenate([order.load, order.load], axis=0)
    present = np.concatenate([order.present, order.present], axis=0)
    noise = np.concatenate([order.noise, order.noise], axis=0)
    permit = np.concatenate([order.permit, order.permit], axis=0)
    r_all = np.concatenate([order.r_stay, order.r_switch], axis=0)

    site_ix = np.arange(B)[:, None]
    ch_ix = np.arange(2)[None, :]
    pair_mat = np.zeros((B, 3, 2), dtype=np.float32)
    pair_mat[:, 0, 0] = 1.0
    pair_mat[:, 1, 1] = 1.0
    gsign = np.tile(np.array([1.0, -1.0], dtype=np.float32), (B, 1))
    cv_mask_np = np.ones((B, 3), dtype=np.float32)
    cv_trk_np = np.tile(np.array([1.0, 1.0, 0.0], dtype=np.float32), (B, 1))
    cv_zon_np = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (B, 1))
    cv_dv_np = np.zeros((B, 3), dtype=np.float32)
    cv_pri_np = np.ones((B, 3), dtype=np.float32)
    mv_mask_np = np.ones((B, 2), dtype=np.float32)
    dt_np = np.full((B,), float(dt_s), dtype=np.float32)
    scale_np = np.concatenate([np.ones((B, 2), dtype=np.float64), width], axis=1)

    def _run_one(mode: str) -> dict[str, Any]:
        led_stay, led_switch, rel_steps = _make_pair_ledgers(order, mode)
        ledgers = led_stay + led_switch

        u_hist = np.zeros((B, PAST_STEPS + H_use + 1, 2), dtype=np.float64)
        y_hist = np.zeros((B, PAST_STEPS + H_use + 1, 3), dtype=np.float64)
        s_slow = np.zeros((B, 2), dtype=np.float64)
        s_fast = np.zeros((B, 2), dtype=np.float64)
        t_cur = 0

        def _advance(u_cmd: np.ndarray) -> np.ndarray:
            nonlocal t_cur, s_slow, s_fast
            t_cur += 1
            u_hist[:, t_cur] = u_cmd
            idx = np.maximum(0, t_cur - delay)
            x_d = u_hist[site_ix, idx, ch_ix]
            s_slow = s_slow + (x_d - s_slow) / slow
            s_fast = s_fast + (x_d - s_fast) / fast
            z = s_slow + inverse * (s_slow - s_fast)
            y_hist[:, t_cur] = np.einsum("bij,bj->bi", G, z) + load[:, t_cur - 1]
            return y_hist[:, t_cur]

        # Run identical 112-step pre-takeover physical history
        for i in range(PAST_STEPS):
            _advance(forced[:, i + 1])

        ctl = make_controller()
        ctl.reset(SimpleNamespace(units="normalized"))

        total_cost = np.zeros((B,), dtype=np.float64)
        pre_switch_cost = np.zeros((B,), dtype=np.float64)
        total_stroke = np.zeros((B,), dtype=np.float64)
        viol_steps = np.zeros((B,), dtype=np.float64)
        max_pre_obs_diff = 0.0
        max_pre_act_diff = 0.0
        max_post_act_diff = 0.0

        for k in range(H_use):
            t_idx = PAST_STEPS + k
            y_meas = y_hist[:, t_idx] + noise[:, t_idx]
            y_prev = y_hist[:, t_idx - 1] + noise[:, t_idx - 1]
            known = present[:, t_idx].astype(np.float64)
            r_cur = r_all[:, k]
            r_prev = r_all[:, k - 1] if k > 0 else r_all[:, 0]

            # Build strictly causal normalized public observation
            cv_val = np.where(known > 0.5, (y_meas - r_cur) / scale_np, 0.0)
            cv_prv = np.where(known > 0.5, (y_prev - r_cur) / scale_np, 0.0)
            cv_ptgt = (r_prev - r_cur) / scale_np
            cv_lo = np.concatenate([np.full((B, 2), -10.0), -width], axis=1)
            cv_hi = np.concatenate([np.full((B, 2), 10.0), width], axis=1)
            cv_lo_n = (cv_lo - r_cur) / scale_np
            cv_hi_n = (cv_hi - r_cur) / scale_np

            u_cur = u_hist[:, t_idx]
            u_prv = u_hist[:, t_idx - 1]
            span = np.maximum(2.0 * box, 1e-9)
            eff_slew_phys = speed * permit[:, k]
            mv_pos_n = 2.0 * (u_cur + box) / span - 1.0
            mv_prv_n = 2.0 * (u_prv + box) / span - 1.0
            mv_slew_n = 2.0 * eff_slew_phys / span
            mv_slew_nom_n = 2.0 * speed / span

            obs: dict[str, Any] = {
                "cv_value": torch.as_tensor(cv_val, device=dev, dtype=torch.float32),
                "cv_prev": torch.as_tensor(cv_prv, device=dev, dtype=torch.float32),
                "cv_target": torch.zeros((B, 3), device=dev, dtype=torch.float32),
                "cv_prev_target": torch.as_tensor(cv_ptgt, device=dev, dtype=torch.float32),
                "cv_lo": torch.as_tensor(cv_lo_n, device=dev, dtype=torch.float32),
                "cv_hi": torch.as_tensor(cv_hi_n, device=dev, dtype=torch.float32),
                "cv_band": torch.ones((B, 3), device=dev, dtype=torch.float32),
                "cv_tol": torch.ones((B, 3), device=dev, dtype=torch.float32),
                "cv_mask": torch.as_tensor(cv_mask_np, device=dev),
                "cv_is_tracked": torch.as_tensor(cv_trk_np, device=dev),
                "cv_is_zone": torch.as_tensor(cv_zon_np, device=dev),
                "cv_is_dv": torch.as_tensor(cv_dv_np, device=dev),
                "cv_known": torch.as_tensor(known, device=dev, dtype=torch.float32),
                "cv_age": torch.zeros((B, 3), device=dev, dtype=torch.float32),
                "cv_priority": torch.as_tensor(cv_pri_np, device=dev),
                "mv_pos": torch.as_tensor(mv_pos_n, device=dev, dtype=torch.float32),
                "mv_prev_pos": torch.as_tensor(mv_prv_n, device=dev, dtype=torch.float32),
                "mv_lo": -torch.ones((B, 2), device=dev, dtype=torch.float32),
                "mv_hi": torch.ones((B, 2), device=dev, dtype=torch.float32),
                "mv_slew": torch.as_tensor(mv_slew_n, device=dev, dtype=torch.float32),
                "mv_slew_nom": torch.as_tensor(mv_slew_nom_n, device=dev, dtype=torch.float32),
                "mv_achieved": torch.as_tensor(mv_pos_n, device=dev, dtype=torch.float32),
                "mv_prev_achieved": torch.as_tensor(mv_prv_n, device=dev, dtype=torch.float32),
                "mv_ach_known": torch.ones((B, 2), device=dev, dtype=torch.float32),
                "mv_confirmed": torch.as_tensor(permit[:, k], device=dev, dtype=torch.float32),
                "mv_sat": torch.zeros((B, 2), device=dev, dtype=torch.float32),
                "mv_mask": torch.as_tensor(mv_mask_np, device=dev),
                "pairing": torch.as_tensor(pair_mat, device=dev),
                "gain_sign": torch.as_tensor(gsign, device=dev),
                "dt": torch.as_tensor(dt_np, device=dev),
            }
            sched = encode_public_schedule(
                ledgers,
                now_s=float(k) * float(dt_s),
                current_target=r_cur,
                scale=scale_np,
                cv_mask=cv_mask_np,
                cv_is_tracked=cv_trk_np,
                units="normalized",
                max_events=SCHEDULE_MAX_EVENTS,
                include_forecast=False,
            )
            for sk, sv in sched.items():
                obs[sk] = torch.as_tensor(sv, device=dev, dtype=torch.float32)

            # Check strict pre-release twin identity on observations
            for i in range(n):
                if k < int(rel_steps[i]):
                    d_cv = float((obs["cv_value"][i] - obs["cv_value"][n + i]).abs().max().item())
                    d_sd = float((obs["cv_sched_delta"][i] - obs["cv_sched_delta"][n + i]).abs().max().item())
                    d_sv = float((obs["cv_sched_valid"][i] - obs["cv_sched_valid"][n + i]).abs().max().item())
                    max_pre_obs_diff = max(max_pre_obs_diff, d_cv, d_sd, d_sv)

            raw_a = ctl.act(obs)
            act = _normalize_action(raw_a, B, 2, dev, torch.float32).clamp(-1.0, 1.0).cpu().numpy().astype(np.float64)

            for i in range(n):
                da = float(np.max(np.abs(act[i] - act[n + i])))
                if k < int(rel_steps[i]):
                    max_pre_act_diff = max(max_pre_act_diff, da)
                elif k < int(order.first_switch[i]):
                    max_post_act_diff = max(max_post_act_diff, da)

            u_next = np.clip(u_cur + act * eff_slew_phys, -box, box)
            y_next = _advance(u_next)
            err = r_cur - y_next
            err[:, 2:] = np.maximum(0.0, np.abs(y_next[:, 2:]) - width)
            stage = (err**2).mean(axis=1) + 0.4 * ((u_next - u_cur) ** 2).mean(axis=1)
            total_cost += stage
            total_stroke += np.abs(u_next - u_cur).mean(axis=1)
            viol_steps += (np.abs(y_next[:, 2]) > width[:, 0] + 1e-6).astype(np.float64)
            for i in range(n):
                if k < int(order.first_switch[i]):
                    pre_switch_cost[i] += stage[i]
                    pre_switch_cost[n + i] += stage[n + i]

        pair_avg_cost = 0.5 * (total_cost[:n] + total_cost[n:])
        return {
            "J_mean": float(pair_avg_cost.mean()),
            "J_stay_mean": float(total_cost[:n].mean()),
            "J_switch_mean": float(total_cost[n:].mean()),
            "J_tail_p90": float(np.percentile(pair_avg_cost, 90)),
            "pre_switch_cost_mean": float(0.5 * (pre_switch_cost[:n].mean() + pre_switch_cost[n:].mean())),
            "total_stroke_mean": float(total_stroke.mean()),
            "zone_violation_rate": float(viol_steps.mean() / max(1, H_use)),
            "max_pre_release_obs_diff": max_pre_obs_diff,
            "max_pre_release_action_diff": max_pre_act_diff,
            "max_post_release_pre_switch_action_diff": max_post_act_diff,
        }

    out_modes = {m_name: _run_one(m_name) for m_name in modes}
    base_stay = out_modes["no_notice"]["J_stay_mean"] if "no_notice" in out_modes else None
    penalties: dict[str, float] = {}
    if base_stay is not None:
        if "wrong_order" in out_modes:
            penalties["wrong_order_penalty"] = out_modes["wrong_order"]["J_stay_mean"] - base_stay
        if "cancelled" in out_modes:
            penalties["cancelled_penalty"] = out_modes["cancelled"]["J_stay_mean"] - base_stay

    return {
        "family": family,
        "n_pairs": n,
        "dt_s": float(dt_s),
        "horizon": H_use,
        "modes": out_modes,
        "penalties": penalties,
        "gates": {
            "zero_pre_release_obs_leakage": all(v["max_pre_release_obs_diff"] < 1e-6 for v in out_modes.values()),
            "zero_pre_release_action_leakage": all(v["max_pre_release_action_diff"] < 1e-6 for v in out_modes.values()),
        },
    }


__all__ = [
    "HORIZON_STEPS",
    "PAST_STEPS",
    "SCHEDULE_FAMILIES",
    "ScheduleTwinOrder",
    "build_schedule_twin_orders",
    "run_schedule_notice_falsification",
]
