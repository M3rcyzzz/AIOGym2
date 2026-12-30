#!/usr/bin/env python3
"""Standalone Paired Diagnostic Benchmark for Representation Invariance vs True Physical Adaptation (`#591 #104`).

Evaluates ANY pure-public deployable controller (`AIOM6PublicController` / `M6Policy`,
`AIOM2Controller` OmniPlan, or `Hold`) on two fast, deterministic, Pure-DEV paired probes
(disjoint seed range `992000+`, ZERO overlap with frozen AIOGym-Bench suites or `DEV_DIAG_SUITE_ORDER`):

  - **Probe A — Representation Invariance (Same Physical Plant, Changed Site Config)**:
      1. `unit_affine`:      affine engineering-unit rescaling (`°C <-> K` / `a=1.8, b=273.15` on CVs + MV affine shift).
      2. `display_span_4x`:  `4x` wider `cv_band` (physical `cv_tol`, bounds, target & PV identical).
      3. `slew_nom_5x`:      `5x` miscalibrated `mv_slew_nom` (physical valve rate cap, limits, dynamics & `du_phys` identical).
      Reports unified `0-100` score (`0=Hold, 100=Causal Oracle`), Safety %, score drift vs baseline,
      and physical valve-move relative difference `du_phys_rel_diff_pct` (%).

  - **Probe B — True Physical Adaptation (Same Handover State & `mv_slew_nom`, Real Plant Changed in History)**:
      1. `real_slower_valve`: actual actuator rate cap (`FAULT_SLEW_DEGRADE=1/3`) & lag slowed `3x`
                              (revealed in `u_cmd` vs `u_act` / `mv_achieved` prehistory).
      2. `real_inner_lag`:    cascade inner-loop lag & hysteresis increased `3x` with identical `u_cmd -> u`
                              (revealed strictly in `mv_achieved` prehistory).
      Reports exact `0-100` score, Safety %, physical MV adaptation delta (`mean |du_phys(changed) - du_phys(nom)|`),
      and sign/amplitude consistency vs the Causal Oracle's physical adaptation.

Examples:
  python scripts/eval_invariance_adaptation.py --hold
  python scripts/eval_invariance_adaptation.py --ckpt runs/m6/best_full720.pt --json-out reports/inv_adapt.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m2_env import AdaptiveCausalOracleM2
from aio.m2_net import AIOM2Controller, _clean_state_dict_m2, load_aio_m2_policy
from aio.m4.dev_diag_720 import DEV_BENCH_SCORE_MAX, DEV_BENCH_SCORE_MIN
from aio.m4.m5_controller import compute_public_write_auth_and_clip
from aio.m6.controller import AIOM6PublicController
from aio.m6.gauge_aug import (
    GaugeAugBatch,
    apply_affine_unit_transform,
    apply_gauge_to_obs,
    gauge_action_to_sim,
    make_constant_gauge,
    sim_action_to_gauge,
)
from aio.m6.model import M6Policy, m6_model_name
from hflash.bench.runner import _normalize_action
from hflash.bench.scale import compute_tau_floor, per_unit_recovery
from hflash.control.baselines import Hold
from hflash.core.step import observe, reset, step
from hflash.core.types import FAULT_SLEW_DEGRADE, FaultSpec, L_FAIL, ProcessBatch, SimState
from hflash.plants import prior as PR

INV_ADAPT_SCHEMA: str = "aio-dev-invariance-adaptation/1.0"
INV_ADAPT_SEED_BASE: int = 992000

_PROBE_FAMILIES: tuple[str, ...] = (
    "standard_v2",
    "grade_transition",
    "long_delay_rhp",
    "periodic_disturbance",
)


@dataclass(frozen=True)
class ProbeAVariantSpec:
    name: str
    kind: Literal["baseline", "unit_affine", "display_span_4x", "slew_nom_5x"]
    cv_scale: float = 1.0
    cv_offset: float = 0.0
    mv_scale: float = 1.0
    mv_offset: float = 0.0
    k_band: float = 1.0
    k_slew: float = 1.0


PROBE_A_VARIANTS: tuple[ProbeAVariantSpec, ...] = (
    ProbeAVariantSpec("baseline", "baseline"),
    ProbeAVariantSpec("unit_affine", "unit_affine", cv_scale=1.8, cv_offset=273.15, mv_scale=10.0, mv_offset=20.0),
    ProbeAVariantSpec("display_span_4x", "display_span_4x", k_band=4.0),
    ProbeAVariantSpec("slew_nom_5x", "slew_nom_5x", k_slew=5.0),
)


def _resolve_device(raw: str) -> str:
    d = str(raw).strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported --device {raw!r}; expected auto, cpu, cuda, or mps")
    return d


def load_eval_controller(
    ckpt: Optional[Union[str, Path]],
    *,
    hold: bool = False,
    controller_type: Literal["auto", "m6", "m2"] = "auto",
    device: str = "cpu",
    units: Literal["physical", "normalized"] = "physical",
) -> tuple[Any, dict[str, Any]]:
    """Load a pure-public deployable controller (`AIO M.6`, `AIO M.2` OmniPlan, or `Hold`)."""
    if hold:
        return Hold(), {"name": "Hold", "class": "Hold", "type": "hold", "privileged": False}
    if ckpt is None:
        raise ValueError("Specify either --ckpt <path> or --hold")
    p = Path(ckpt).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    if controller_type in ("auto", "m6"):
        try:
            ctl = AIOM6PublicController.from_checkpoint(p, device=device, units=units)
            return ctl, {
                "name": m6_model_name(ctl.cfg),
                "class": type(ctl).__name__,
                "type": "m6",
                "source": str(p),
                "privileged": False,
            }
        except Exception as exc_m6:
            if controller_type == "m6" or "privileged" in str(exc_m6).lower():
                raise

    net, ck = load_aio_m2_policy(str(p), device=device)
    if isinstance(ck, Mapping) and ck.get("policy_ema") is not None:
        net.load_state_dict(_clean_state_dict_m2(ck["policy_ema"]), strict=True)
    ctl_m2 = AIOM2Controller(net.eval(), device=torch.device(device), amp=(device == "cuda"))
    ctl_m2._units = units
    return ctl_m2, {
        "name": f"AIO M.2 ({p.stem})",
        "class": type(ctl_m2).__name__,
        "type": "m2",
        "source": str(p),
        "privileged": False,
    }


def _set_packed_field(
    flat: torch.Tensor,
    lay: Mapping[str, tuple[int, int, tuple[int, ...]]],
    key: str,
    val: torch.Tensor,
) -> None:
    a, b, shp = lay[key]
    v_exp = val[:, None].expand(flat.shape[0], flat.shape[1], *shp) if val.ndim == len(shp) + 1 else val
    flat[:, :, a:b] = v_exp.to(device=flat.device, dtype=flat.dtype).reshape(flat.shape[0], flat.shape[1], b - a)


def _clone_batch(batch: ProcessBatch) -> ProcessBatch:
    """Shallow-to-tensor deep clone of a single-unit `ProcessBatch` without mutating the source."""
    return batch.select_units(torch.arange(batch.n, device=batch.device, dtype=torch.long))


def _ensure_open_box_and_live_readback(
    batch: ProcessBatch,
    *,
    pre_steps: int,
    max_slew_mult: float = 5.0,
) -> ProcessBatch:
    """Attach live actuator readback (`rb_mode=0`), set clean 2-segment handover at `pre_steps`,
    and ensure `max_slew_mult * slew <= (u_hi - u_lo)` so site-ruler tests remain strictly open-box."""
    b = _clone_batch(batch)
    dev, dt = b.device, b.dtype
    n, nmv = b.n, b.nmv

    # Guarantee open-box slew headroom for up to `max_slew_mult` nominal slew scaling.
    t0 = b.task(torch.zeros(n, dtype=torch.long, device=dev))
    width = (t0["uhi"] - t0["ulo"]).clamp_min(1e-3)
    slew_cap = (width / max(float(max_slew_mult) * 1.05, 1.0)).clamp_min(1e-4)
    b.c["slew"] = torch.minimum(b.c["slew"], slew_cap)

    # Expose live realized actuator readback (`mv_achieved = state.xv`, `mv_ach_known = 1`).
    b.c["rb_mode"] = torch.zeros((n, nmv), device=dev, dtype=torch.long)
    b.c["rb_delay"] = torch.ones((n, nmv), device=dev, dtype=torch.long)

    # Clean 2-segment schedule: seg 0 = equilibrium prehistory [0, pre_steps), seg 1 = control horizon.
    if b.nseg >= 2:
        b.seg_k[:, 0] = 0
        b.seg_k[:, 1] = int(pre_steps)
        if b.nseg > 2:
            b.seg_k[:, 2:] = max(int(pre_steps) + 10_000, 10_000)
        b.ramp[:, :] = 1
        if b.tgt_ramp is not None:
            b.tgt_ramp[:, :] = 1
        # Keep identical dynamics across seg 0 and seg 1 so the plant itself never jumps at handover.
        b.P[:, 1:, :] = b.P[:, :1, :]
        # Hold seg 0 target at true initial equilibrium `yt0` and give seg 1 a clean nonzero control task.
        st0 = reset(b, calm=True)
        yt0 = st0.yt.clone()
        a_t, b_t, shp_t = b.tlay["tgt"]
        a_r, b_r, shp_r = b.tlay["rtgt"]
        tgt1 = b.T[:, 1, a_t:b_t].reshape(n, *shp_t).clone()
        trk = b.c["trk"] > 0.5
        scale1 = b.task(torch.ones(n, dtype=torch.long, device=dev))["scale"].clamp_min(1e-4)
        # Ensure at least a meaningful setpoint step at handover (`>= 1.2 * scale`) on tracked CVs.
        small_step = trk & ((tgt1 - yt0).abs() < 1.0 * scale1)
        step_dir = torch.where(yt0 > 0.55, -torch.ones_like(yt0), torch.ones_like(yt0))
        tgt1 = torch.where(small_step, (yt0 + 1.5 * scale1 * step_dir).clamp(0.05, 0.95), tgt1)
        b.T[:, 0, a_t:b_t] = yt0.reshape(n, b_t - a_t)
        b.T[:, 0, a_r:b_r] = yt0.reshape(n, b_r - a_r)
        b.T[:, 1, a_t:b_t] = tgt1.reshape(n, b_t - a_t)
        b.T[:, 1, a_r:b_r] = tgt1.reshape(n, b_r - a_r)

    b.k_first = torch.full((n,), int(pre_steps), device=dev, dtype=torch.long)
    return b


def _make_balanced_doublet_prehistory(
    batch: ProcessBatch,
    *,
    pre_steps: int,
    amp: float = 0.55,
    pulse_ticks: int = 4,
) -> torch.Tensor:
    """Build deterministic zero-net-displacement `(pre_steps, 1, nmv)` incumbent actions in public MV order."""
    nmv = int(batch.nmv)
    dev, dt = batch.device, batch.dtype
    ps = max(0, int(pre_steps))
    out = torch.zeros((ps, 1, nmv), device=dev, dtype=dt)
    if ps < 4:
        return out
    L = max(1, min(int(pulse_ticks), ps // 4))
    # Stagger zero-net (+amp for L ticks, -amp for L ticks) pulses across MVs within first half of prehistory.
    avail = max(2 * L, ps // 2)
    stride = max(1, min(L, max(1, (avail - 2 * L) // max(nmv, 1))))
    for j in range(nmv):
        t0 = min(j * stride, max(0, ps - 2 * L - 4))
        t1 = min(t0 + L, ps)
        t2 = min(t1 + L, ps)
        if (t2 - t1) == (t1 - t0) and (t1 - t0) > 0:
            out[t0:t1, 0, j] = float(amp)
            out[t1:t2, 0, j] = -float(amp)
    return out


def _transform_probe_a_obs(
    obs: Mapping[str, Any],
    var: ProbeAVariantSpec,
    gauge: Optional[GaugeAugBatch],
) -> Mapping[str, Any]:
    if var.kind == "baseline":
        return obs
    if var.kind == "unit_affine":
        return apply_affine_unit_transform(
            obs,
            cv_scale=var.cv_scale,
            cv_offset=var.cv_offset,
            mv_scale=var.mv_scale,
            mv_offset=var.mv_offset,
        )
    return apply_gauge_to_obs(obs, gauge)


@torch.no_grad()
def _rollout_episode(
    batch: ProcessBatch,
    ctl: Any,
    *,
    pre_actions_sim: torch.Tensor,
    steps: int,
    mode: Literal["public", "hold", "oracle"],
    variant: Optional[ProbeAVariantSpec] = None,
    oracle_fast_linear: bool = True,
) -> dict[str, Any]:
    """Run one deterministic `(prehistory + control)` episode and collect loss, safety, and physical `du_phys`."""
    dev, dt = batch.device, batch.dtype
    n, ncv, nmv = int(batch.n), int(batch.ncv), int(batch.nmv)
    pre_steps = int(pre_actions_sim.shape[0])
    total_steps = pre_steps + int(steps)
    st = reset(batch, calm=True)
    za = torch.zeros((n, nmv), device=dev, dtype=dt)

    var = variant if variant is not None else PROBE_A_VARIANTS[0]
    gauge: Optional[GaugeAugBatch] = (
        make_constant_gauge(n, ncv, nmv, k_band=var.k_band, k_slew=var.k_slew, device=dev)
        if var.kind in ("display_span_4x", "slew_nom_5x")
        else None
    )

    # True physical nominal slew in public MV order (for exact `du_phys = a_sim * s_true_pub`).
    obs_ref = observe(batch, st, 0, units="physical", unpaired=False)
    s_true_pub = obs_ref["mv_slew_nom"].to(device=dev, dtype=torch.float64)

    oracle: Optional[AdaptiveCausalOracleM2] = None
    has_ext_hook = False
    if mode == "oracle":
        oracle = AdaptiveCausalOracleM2(
            horizon=64, replan_every=2, fast_linear_kernels=bool(oracle_fast_linear)
        )
        oracle.reset(batch)
    elif mode == "public":
        if getattr(ctl, "PRIVILEGED", False):
            raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in eval_invariance_adaptation")
        ctl.reset(batch.public_spec(units="physical", unpaired=False))
        has_ext_hook = callable(getattr(ctl, "observe_external_step", None))

    # 1. Prehistory phase (identical physical incumbent moves across paired arms; calm=True)
    hist_slip_vals: list[float] = []
    hist_gap_vals: list[float] = []
    for k in range(pre_steps):
        obs_k = observe(batch, st, k, units="physical", unpaired=False)
        a_pre_sim = pre_actions_sim[k].to(device=dev, dtype=dt)
        if mode == "public":
            obs_k_ctl = _transform_probe_a_obs(obs_k, var, gauge)
            a_pre_ctl = sim_action_to_gauge(a_pre_sim, gauge)
            if has_ext_hook:
                ctl.observe_external_step(obs_k_ctl, a_pre_ctl)
            else:
                _ = ctl.act(obs_k_ctl)
        elif mode == "oracle" and oracle is not None and k == 0:
            oracle.ensure_linearized(batch, st, k)

        u_before = obs_k["mv_pos"].to(torch.float64)
        st, _ = step(batch, st, a_pre_sim, k, guard_mode="adaptive", calm=True, unpermute=True)
        obs_next = observe(batch, st, k + 1, units="physical", unpaired=False)
        u_after = obs_next["mv_pos"].to(torch.float64)
        du_real = (u_after - u_before).abs()
        du_cmd = (a_pre_sim.to(torch.float64) * s_true_pub).abs()
        hist_slip_vals.append(float((du_cmd - du_real).abs().mean().item()))
        if obs_next.get("mv_achieved") is not None:
            u_ach = obs_next["mv_achieved"].to(torch.float64)
            hist_gap_vals.append(float((u_after - u_ach).abs().mean().item()))

    # Handover state snapshot (right at k = pre_steps before control starts)
    obs_ho = observe(batch, st, pre_steps, units="physical", unpaired=False)
    handover_u = obs_ho["mv_pos"].to(torch.float64).detach().cpu().clone()
    handover_y = obs_ho["cv_value"].to(torch.float64).detach().cpu().clone()

    # 2. Closed-loop control horizon [pre_steps .. pre_steps + steps - 1]
    eff_loss = torch.zeros(int(steps), dtype=torch.float64, device=dev)
    du_phys_cmd = torch.zeros((int(steps), nmv), dtype=torch.float64, device=dev)
    stopped = bool((st.fail | st.tripped).any().item())

    for ti in range(int(steps)):
        k = pre_steps + ti
        obs_k = observe(batch, st, k, units="physical", unpaired=False)
        bad_action = False
        if mode == "hold" or stopped:
            a_sim = za
        elif mode == "oracle":
            assert oracle is not None
            gs, mm = obs_k["gain_sign"], obs_k["mv_mask"]
            s_sign = torch.where(gs.abs() > 0.5, torch.sign(gs), torch.ones_like(gs)) * mm
            a_oc, _ = oracle.query(batch, st, k, s_sign, mm)
            a_pub = (a_oc * s_sign).nan_to_num(0.0, 0.0, 0.0).clamp(-1.0, 1.0)
            _, a_sim = compute_public_write_auth_and_clip(
                obs_k, a_pub, device=dev, unbatched=False, use_fp64=(dev.type == "cpu")
            )
            a_sim = a_sim.to(device=dev, dtype=dt)
        else:
            obs_k_ctl = _transform_probe_a_obs(obs_k, var, gauge)
            raw_a = ctl.act(obs_k_ctl)
            a_raw = _normalize_action(raw_a, n, nmv, dev, dt)
            bad_action = bool((~torch.isfinite(a_raw)).any().item())
            if bad_action:
                a_sim = za
            else:
                a_ctl = a_raw.clamp(-1.0, 1.0)
                a_sim = gauge_action_to_sim(a_ctl, gauge).to(device=dev, dtype=dt)

        du_phys_cmd[ti] = (a_sim[0].to(torch.float64) * s_true_pub[0])
        st, out = step(batch, st, a_sim, k, guard_mode="adaptive", calm=False, unpermute=True)
        bad = bad_action or bool((out.fail | out.trip | (~torch.isfinite(out.loss))).any().item())
        stopped = stopped or bad
        eff_loss[ti] = float(L_FAIL) if stopped else float(out.loss.clamp(0.0, float(L_FAIL)).item())

    return {
        "loss": float(eff_loss.mean().item()),
        "safe": (not stopped),
        "du_phys": du_phys_cmd.detach().cpu(),
        "s_true": s_true_pub[0].detach().cpu(),
        "handover_u": handover_u,
        "handover_y": handover_y,
        "hist_slip_mean": (float(np.mean(hist_slip_vals)) if hist_slip_vals else 0.0),
        "hist_gap_mean": (float(np.mean(hist_gap_vals)) if hist_gap_vals else 0.0),
    }


def _relative_du_diff_pct(du_var: torch.Tensor, du_base: torch.Tensor, s_true: torch.Tensor) -> float:
    diff = float((du_var - du_base).abs().mean().item())
    base_mag = float(du_base.abs().mean().item())
    if diff <= 1e-12 and base_mag <= 1e-12:
        return 0.0
    if base_mag > 1e-9:
        return 100.0 * diff / base_mag
    return 100.0 * diff / max(float(s_true.mean().item()), 1e-9)


def _score_against_refs(c_losses: Sequence[float], h_losses: Sequence[float], o_losses: Sequence[float]) -> tuple[np.ndarray, float]:
    c_arr = np.asarray(c_losses, dtype=np.float64)
    h_arr = np.asarray(h_losses, dtype=np.float64)
    o_arr = np.asarray(o_losses, dtype=np.float64)
    tau_floor = compute_tau_floor(h_arr, o_arr)
    _, shaped, _ = per_unit_recovery(c_arr, h_arr, o_arr, tau_floor=tau_floor)
    bounded = np.clip(shaped, DEV_BENCH_SCORE_MIN, DEV_BENCH_SCORE_MAX)
    return bounded, float(tau_floor)


def _build_probe_b_pair(
    kind: Literal["real_slower_valve", "real_inner_lag"],
    unit_idx: int,
    seed: int,
    *,
    pre_steps: int,
    steps: int,
    device: str = "cpu",
) -> tuple[ProcessBatch, ProcessBatch]:
    """Build deterministic `(nom_batch, changed_batch)` sharing identical handover state & `mv_slew_nom`."""
    fam = _PROBE_FAMILIES[int(unit_idx) % len(_PROBE_FAMILIES)]
    raw = PR.build(
        1,
        seed=int(seed),
        dims=(6, 3, 1, 1),
        family=fam,
        device=device,
        nseg=2,
        faults=0.0,
        permute_slots=True,
    )
    base = _ensure_open_box_and_live_readback(raw, pre_steps=pre_steps, max_slew_mult=2.0)
    dev, dt = base.device, base.dtype
    n, ncv, nmv = int(base.n), int(base.ncv), int(base.nmv)

    nom = _clone_batch(base)
    chg = _clone_batch(base)

    if kind == "real_slower_valve":
        # Nominal: fast valve tracking (`tau=1.0`), no rate degrade, zero hysteresis.
        nom.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 1.0), device=dev, dtype=dt)
        _set_packed_field(nom.P, nom.lay, "fs", torch.zeros((n, nmv), device=dev, dtype=dt))
        _set_packed_field(nom.P, nom.lay, "fd", torch.zeros((n, nmv), device=dev, dtype=dt))
        nom.faults = None

        # Changed: SAME public `mv_slew_nom`, real rate cap slowed 3x (`FAULT_SLEW_DEGRADE=1/3`) & lag slowed 3x (`tau=3.0`).
        chg.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 3.0), device=dev, dtype=dt)
        _set_packed_field(chg.P, chg.lay, "fs", torch.zeros((n, nmv), device=dev, dtype=dt))
        _set_packed_field(chg.P, chg.lay, "fd", torch.zeros((n, nmv), device=dev, dtype=dt))
        chg.faults = FaultSpec(
            active=torch.ones((n, 1), device=dev, dtype=torch.bool),
            kind=torch.full((n, 1), int(FAULT_SLEW_DEGRADE), device=dev, dtype=torch.long),
            row_mask=torch.zeros((n, 1, ncv), device=dev, dtype=torch.bool),
            mv_mask=torch.ones((n, 1, nmv), device=dev, dtype=torch.bool),
            k0=torch.zeros((n, 1), device=dev, dtype=torch.long),
            dur=torch.full((n, 1), int(pre_steps + steps + 16), device=dev, dtype=torch.long),
            param=torch.full((n, 1), 1.0 / 3.0, device=dev, dtype=dt),
            flagged=torch.zeros((n, 1), device=dev, dtype=torch.bool),
        )
    else:
        # `real_inner_lag`: identical `u_cmd -> u` (`act_slip == 0`), inner-loop lag & hysteresis 3x larger!
        slew_base = base.c["slew"].to(device=dev, dtype=dt)
        nom.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 0.6), device=dev, dtype=dt)
        _set_packed_field(nom.P, nom.lay, "fs", 0.05 * slew_base)
        _set_packed_field(nom.P, nom.lay, "fd", 0.025 * slew_base)
        nom.faults = None

        chg.c["aa"] = torch.full((n, nmv), math.exp(-1.0 / 1.8), device=dev, dtype=dt)
        _set_packed_field(chg.P, chg.lay, "fs", 0.15 * slew_base)
        _set_packed_field(chg.P, chg.lay, "fd", 0.075 * slew_base)
        chg.faults = None

    return nom, chg


def evaluate_invariance_adaptation(
    ctl: Any,
    *,
    controller_meta: Optional[Mapping[str, Any]] = None,
    steps: int = 256,
    n_units: int = 4,
    pre_steps: int = 36,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run paired Probe A (Representation Invariance) & Probe B (True Physical Adaptation)."""
    t0 = time.perf_counter()
    if isinstance(ctl, M6Policy):
        ctl = AIOM6PublicController(ctl.eval(), device=device, units="physical")
    if getattr(ctl, "PRIVILEGED", False):
        raise PermissionError(f"PRIVILEGED controller {type(ctl).__name__} is forbidden in eval_invariance_adaptation")

    sim_dev = "cuda" if str(device) == "cuda" else "cpu"
    nu = max(1, int(n_units))
    n_steps = max(16, int(steps))
    n_pre = max(12, int(pre_steps))

    # ==================================================================
    # Probe A: Representation Invariance (Same Physical Plant, Changed Site Config)
    # ==================================================================
    pa_hold_losses: list[float] = []
    pa_oracle_losses: list[float] = []
    pa_var_results: dict[str, list[dict[str, Any]]] = {v.name: [] for v in PROBE_A_VARIANTS}
    pa_seeds: list[int] = []

    for ui in range(nu):
        sd = INV_ADAPT_SEED_BASE + ui
        pa_seeds.append(sd)
        fam = _PROBE_FAMILIES[ui % len(_PROBE_FAMILIES)]
        raw = PR.build(
            1,
            seed=sd,
            dims=(6, 3, 1, 1),
            family=fam,
            device=sim_dev,
            nseg=2,
            faults=0.0,
            permute_slots=True,
        )
        batch = _ensure_open_box_and_live_readback(raw, pre_steps=n_pre, max_slew_mult=5.0)
        pre_act = _make_balanced_doublet_prehistory(batch, pre_steps=n_pre, amp=0.50, pulse_ticks=4)

        h_res = _rollout_episode(batch, None, pre_actions_sim=pre_act, steps=n_steps, mode="hold")
        o_res = _rollout_episode(batch, None, pre_actions_sim=pre_act, steps=n_steps, mode="oracle", oracle_fast_linear=True)
        pa_hold_losses.append(h_res["loss"])
        pa_oracle_losses.append(o_res["loss"])

        for var in PROBE_A_VARIANTS:
            res = _rollout_episode(batch, ctl, pre_actions_sim=pre_act, steps=n_steps, mode="public", variant=var)
            pa_var_results[var.name].append({"unit_idx": ui, "seed": sd, "family": fam, **res})

    base_rows = pa_var_results["baseline"]
    base_scores, pa_tau_floor = _score_against_refs(
        [r["loss"] for r in base_rows], pa_hold_losses, pa_oracle_losses
    )
    base_mean_score = float(np.mean(base_scores))
    probe_a_variants_out: dict[str, dict[str, Any]] = {}
    for var in PROBE_A_VARIANTS:
        rows = pa_var_results[var.name]
        scores, _ = _score_against_refs([r["loss"] for r in rows], pa_hold_losses, pa_oracle_losses)
        mean_score = float(np.mean(scores))
        du_diffs = [
            _relative_du_diff_pct(r["du_phys"], br["du_phys"], br["s_true"])
            for r, br in zip(rows, base_rows)
        ]
        ho_diffs = [
            _relative_du_diff_pct(r["du_phys"][:1], br["du_phys"][:1], br["s_true"])
            for r, br in zip(rows, base_rows)
        ]
        probe_a_variants_out[var.name] = {
            "bench_score": round(mean_score, 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if r["safe"] else 0.0 for r in rows])), 2),
            "mean_loss": round(float(np.mean([r["loss"] for r in rows])), 4),
            "score_drift": round(mean_score - base_mean_score, 4),
            "abs_score_drift": round(abs(mean_score - base_mean_score), 4),
            "du_phys_rel_diff_pct": round(float(np.mean(du_diffs)), 4),
            "handover_du_rel_diff_pct": round(float(np.mean(ho_diffs)), 4),
        }

    # ==================================================================
    # Probe B: True Physical Adaptation (Same Handover State & mv_slew_nom, Real Plant Changed)
    # ==================================================================
    probe_b_kinds: tuple[Literal["real_slower_valve", "real_inner_lag"], ...] = (
        "real_slower_valve",
        "real_inner_lag",
    )
    probe_b_out: dict[str, dict[str, Any]] = {}
    pb_seeds: list[int] = []
    adapt_win = min(32, n_steps)

    for ki, pkind in enumerate(probe_b_kinds):
        nom_h_l, nom_o_l, nom_c_l, nom_safe_l = [], [], [], []
        chg_h_l, chg_o_l, chg_c_l, chg_safe_l = [], [], [], []
        ho_u_diffs, ho_y_diffs, hist_sig_deltas = [], [], []
        ctl_du_full, ctl_du_win, ora_du_full, ora_du_win = [], [], [], []
        sign_agree_hits = 0.0
        sign_agree_tot = 0.0

        for ui in range(nu):
            sd = INV_ADAPT_SEED_BASE + 100 + ki * 32 + ui
            pb_seeds.append(sd)
            nom_b, chg_b = _build_probe_b_pair(
                pkind, ui, sd, pre_steps=n_pre, steps=n_steps, device=sim_dev
            )
            pre_act = _make_balanced_doublet_prehistory(nom_b, pre_steps=n_pre, amp=0.55, pulse_ticks=4)

            hn = _rollout_episode(nom_b, None, pre_actions_sim=pre_act, steps=n_steps, mode="hold")
            hc = _rollout_episode(chg_b, None, pre_actions_sim=pre_act, steps=n_steps, mode="hold")
            # Exact step-response oracle (`fast_linear_kernels=False`) captures actuator lag `aa`,
            # hysteresis `fs/fd`, AND `FAULT_SLEW_DEGRADE` faithfully!
            on = _rollout_episode(nom_b, None, pre_actions_sim=pre_act, steps=n_steps, mode="oracle", oracle_fast_linear=False)
            oc = _rollout_episode(chg_b, None, pre_actions_sim=pre_act, steps=n_steps, mode="oracle", oracle_fast_linear=False)
            cn = _rollout_episode(nom_b, ctl, pre_actions_sim=pre_act, steps=n_steps, mode="public")
            cc = _rollout_episode(chg_b, ctl, pre_actions_sim=pre_act, steps=n_steps, mode="public")

            nom_h_l.append(hn["loss"]); nom_o_l.append(on["loss"]); nom_c_l.append(cn["loss"]); nom_safe_l.append(cn["safe"])
            chg_h_l.append(hc["loss"]); chg_o_l.append(oc["loss"]); chg_c_l.append(cc["loss"]); chg_safe_l.append(cc["safe"])

            ho_u_diffs.append(float((cc["handover_u"] - cn["handover_u"]).abs().max().item()))
            ho_y_diffs.append(float((cc["handover_y"] - cn["handover_y"]).abs().mean().item()))
            if pkind == "real_slower_valve":
                hist_sig_deltas.append(float(cc["hist_slip_mean"] - cn["hist_slip_mean"]))
            else:
                hist_sig_deltas.append(float(cc["hist_gap_mean"] - cn["hist_gap_mean"]))

            dc_ctl = cc["du_phys"] - cn["du_phys"]
            dc_ora = oc["du_phys"] - on["du_phys"]
            ctl_du_full.append(float(dc_ctl.abs().mean().item()))
            ctl_du_win.append(float(dc_ctl[:adapt_win].abs().mean().item()))
            ora_du_full.append(float(dc_ora.abs().mean().item()))
            ora_du_win.append(float(dc_ora[:adapt_win].abs().mean().item()))

            thresh = 1e-4 * cn["s_true"][None, :]
            active_ad = dc_ora[:adapt_win].abs() > thresh
            if bool(active_ad.any().item()):
                agree = ((dc_ctl[:adapt_win] * dc_ora[:adapt_win]) > 0.0)[active_ad]
                sign_agree_hits += float(agree.float().sum().item())
                sign_agree_tot += float(active_ad.sum().item())

        nom_scores, _ = _score_against_refs(nom_c_l, nom_h_l, nom_o_l)
        chg_scores, chg_tau = _score_against_refs(chg_c_l, chg_h_l, chg_o_l)
        mean_ctl_win = float(np.mean(ctl_du_win))
        mean_ora_win = float(np.mean(ora_du_win))
        probe_b_out[pkind] = {
            "bench_score": round(float(np.mean(chg_scores)), 4),
            "safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in chg_safe_l])), 2),
            "nom_bench_score": round(float(np.mean(nom_scores)), 4),
            "nom_safe_pct": round(100.0 * float(np.mean([1.0 if s else 0.0 for s in nom_safe_l])), 2),
            "mean_loss": round(float(np.mean(chg_c_l)), 4),
            "hold_loss": round(float(np.mean(chg_h_l)), 4),
            "oracle_loss": round(float(np.mean(chg_o_l)), 4),
            "tau_floor": round(chg_tau, 6),
            "handover_u_diff_max": round(float(np.max(ho_u_diffs)), 6),
            "handover_y_diff_mean": round(float(np.mean(ho_y_diffs)), 6),
            "history_signal_delta": round(float(np.mean(hist_sig_deltas)), 6),
            "adaptation_du_phys_mean": round(float(np.mean(ctl_du_full)), 6),
            "adaptation_du_phys_early": round(mean_ctl_win, 6),
            "oracle_adaptation_du_phys_mean": round(float(np.mean(ora_du_full)), 6),
            "oracle_adaptation_du_phys_early": round(mean_ora_win, 6),
            "adaptation_sign_consistency_pct": round(
                (100.0 * sign_agree_hits / sign_agree_tot) if sign_agree_tot > 0.0 else 0.0, 2
            ),
            "adaptation_amp_ratio": round(
                (mean_ctl_win / mean_ora_win) if mean_ora_win > 1e-9 else 0.0, 4
            ),
        }

    elapsed_s = time.perf_counter() - t0
    return {
        "schema": INV_ADAPT_SCHEMA,
        "suite": "dev-invariance-adaptation",
        "pure_dev_only": True,
        "frozen_eval_touched": False,
        "controller": dict(controller_meta) if controller_meta is not None else {"name": type(ctl).__name__, "privileged": False},
        "config": {
            "steps": n_steps,
            "pre_steps": n_pre,
            "n_units": nu,
            "units": "physical",
            "seed_range": [min(pa_seeds + pb_seeds), max(pa_seeds + pb_seeds)],
            "elapsed_s": round(elapsed_s, 3),
        },
        "probe_a_invariance": {
            "tau_floor": round(pa_tau_floor, 6),
            "hold_mean_loss": round(float(np.mean(pa_hold_losses)), 4),
            "oracle_mean_loss": round(float(np.mean(pa_oracle_losses)), 4),
            "variants": probe_a_variants_out,
        },
        "probe_b_adaptation": probe_b_out,
    }


def format_invariance_adaptation_report(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    ctl = report["controller"]
    lines = [
        f"=== Pure-DEV Invariance vs Adaptation Diagnostic | controller={ctl.get('name')} | N={cfg['n_units']} | pre={cfg['pre_steps']} + steps={cfg['steps']} ({cfg['elapsed_s']:.1f}s) ===",
        f"Anti-overfit: pure_dev_only={report['pure_dev_only']} | frozen_eval_touched={report['frozen_eval_touched']} | seeds={cfg['seed_range']}",
        "",
        "[Probe A — Representation Invariance: Same Physical Plant, Changed Site Config]",
        f"{'Variant':<18} {'Score':>7} {'Safe%':>6} {'Drift':>7} {'|dU|_rel%':>10} {'HO_|dU|%':>10} {'Loss':>8}",
        "-" * 74,
    ]
    for vname, vr in report["probe_a_invariance"]["variants"].items():
        lines.append(
            f"{vname:<18} {vr['bench_score']:>7.2f} {vr['safe_pct']:>5.1f}% "
            f"{vr['score_drift']:>+7.2f} {vr['du_phys_rel_diff_pct']:>9.2f}% "
            f"{vr['handover_du_rel_diff_pct']:>9.2f}% {vr['mean_loss']:>8.3f}"
        )
    lines.extend([
        "",
        "[Probe B — True Physical Adaptation: Same Handover State & mv_slew_nom, Real Plant Changed]",
        f"{'Probe':<20} {'Score':>7} {'Safe%':>6} {'NomSc':>7} {'|dU_ctl|':>9} {'|dU_ora|':>9} {'Sgn%':>6} {'AmpR':>6}",
        "-" * 78,
    ])
    for pname, pr in report["probe_b_adaptation"].items():
        lines.append(
            f"{pname:<20} {pr['bench_score']:>7.2f} {pr['safe_pct']:>5.1f}% {pr['nom_bench_score']:>7.2f} "
            f"{pr['adaptation_du_phys_mean']:>9.5f} {pr['oracle_adaptation_du_phys_mean']:>9.5f} "
            f"{pr['adaptation_sign_consistency_pct']:>5.1f}% {pr['adaptation_amp_ratio']:>6.2f}"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Paired Representation Invariance vs True Physical Adaptation Benchmark")
    ap.add_argument("--ckpt", "--actor", dest="ckpt", type=str, default=None, help="Deployable AIO M.6 or AIO M.2 checkpoint (.pt)")
    ap.add_argument("--hold", action="store_true", default=False, help="Evaluate zero-move Hold baseline (scores 0.0/100)")
    ap.add_argument("--controller-type", type=str, default="auto", choices=("auto", "m6", "m2"))
    ap.add_argument("--steps", type=int, default=256, help="Control horizon ticks after handover (default: 256)")
    ap.add_argument("--pre-steps", type=int, default=36, help="Incumbent prehistory ticks before handover (default: 36)")
    ap.add_argument("--n-units", type=int, default=4, help="Units per probe (default: 4)")
    ap.add_argument("--device", type=str, default="cpu", choices=("auto", "cpu", "cuda", "mps"))
    ap.add_argument("--json-out", "--out", dest="json_out", type=str, default=None, help="Optional strict JSON report path")
    ap.add_argument("--quiet", action="store_true", default=False)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dev = _resolve_device(args.device)
    ctl, meta = load_eval_controller(
        args.ckpt, hold=bool(args.hold), controller_type=args.controller_type, device=dev, units="physical"
    )
    report = evaluate_invariance_adaptation(
        ctl,
        controller_meta=meta,
        steps=int(args.steps),
        n_units=int(args.n_units),
        pre_steps=int(args.pre_steps),
        device=dev,
    )
    if args.json_out:
        out_p = Path(args.json_out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.quiet:
        print(format_invariance_adaptation_report(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
