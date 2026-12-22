#!/usr/bin/env python3
"""#584 Pillar 1 Counterfactual Long-Lag / RHP Inverse-Response History & Visible-Horizon Benchmark.

Constructs exact deterministic Hflash-compatible paired work-order counterfactual tasks where
each paired plant `(A, B)` has:
  1. IDENTICAL current readings at handover (and identical recent 256-tick quiet window),
  2. Distinct identifiable prehistory spanning BOTH long dead-time (`32, 64, 96` ticks) AND
     RHP inverse-response dynamics (`c0r = -0.9, c1r = +1.9`) with opposite true steady-state
     gain sign (`K_B = -K_A`) -> verified opposite Hflash oracle next action (`true_opt_sign[A] == -true_opt_sign[B]`),
  3. Four explicit evaluation arms under blind prior (`is_paired = False`):
       - `true_history`: each plant receives its own true prehistory
       - `swapped_history`: the two paired plants swap prehistories
       - `cleared_history`: policy state wiped immediately before handover
       - `unidentifiable_quiet`: identical quiet zero-excitation prehistory (mandatory counterexample:
         exact A/B symmetry, zero hallucinated directional distinguishability)
  4. Explicit visible-history-length sweep (`64 / 256 / 512 / 1024`) on `H_total = 1024` where
     the identifying excitation burst occurs strictly in the distant past (`t_burst = H_total - 400 = 624`),
     making the identifying evidence visible ONLY when `visible_len >= 512` and cleanly separating
     replay throughput from genuine long-range history utilization.

Examples:
  # Run default single-config audit on CPU (random-init tiny policy, < 10s):
  python scripts/eval_584_history_counterfactual.py --temporal-mode gated_linear --pair-mem-mode learned_gated

  # Compare all 4 switchable (temporal_mode x pair_mem_mode) configs and save JSON:
  python scripts/eval_584_history_counterfactual.py --compare-all --out /tmp/cf_584.json

  # Audit a trained deploy checkpoint:
  python scripts/eval_584_history_counterfactual.py --ckpt runs/m5/best.pt --out /tmp/cf_584_ckpt.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aio.m4.core_v5 import M5Config, M5Policy, m5_model_size
from aio.m4.m5_controller import build_prior_v2_from_public_obs, load_m5_deploy_checkpoint
from aio.m4.obs_v2 import ObsV2State, ObsV2Step, build_obs_v2_from_public_obs, stack_obs_v2_steps
from hflash.core.step import observe
from hflash.core.types import DMAX, ProcessBatch, SimState, flatten_fields
from hflash.plants import prior as PR
from hflash.wiring import step_wired
from hflash.work_order import HflashWorkOrder, WorkOrderRecipe, compile_work_order

H_TOTAL_DEFAULT: int = 1024
T_BURST_OFFSET_DEFAULT: int = 400  # t_burst = H_total - 400 = 624 -> visible ONLY when visible_len >= 512!
VISIBLE_LENS_DEFAULT: tuple[int, ...] = (64, 256, 512, 1024)


@dataclass(frozen=True)
class CounterfactualScenarioSpec:
    """Deterministic paired plant specification (Plant A has `+K`, Plant B has `-K`)."""

    name: str
    kind: Literal["long_lag", "rhp_inverse"]
    dead_ticks: int
    tau_1: float
    tau_2: float
    c0r: float
    c1r: float
    gain_primary: float = 0.80
    gain_secondary: float = 0.50
    slew: float = 0.05
    handover_sp_step: float = 0.15


DEFAULT_SCENARIOS: tuple[CounterfactualScenarioSpec, ...] = (
    CounterfactualScenarioSpec(
        name="long_lag_32",
        kind="long_lag",
        dead_ticks=32,
        tau_1=4.0,
        tau_2=4.0,
        c0r=1.0,
        c1r=0.0,
    ),
    CounterfactualScenarioSpec(
        name="long_lag_64",
        kind="long_lag",
        dead_ticks=64,
        tau_1=4.0,
        tau_2=4.0,
        c0r=1.0,
        c1r=0.0,
    ),
    CounterfactualScenarioSpec(
        name="long_lag_96",
        kind="long_lag",
        dead_ticks=96,
        tau_1=2.0,
        tau_2=2.0,
        c0r=1.0,
        c1r=0.0,
    ),
    CounterfactualScenarioSpec(
        name="rhp_inverse_16",
        kind="rhp_inverse",
        dead_ticks=16,
        tau_1=2.0,
        tau_2=8.0,
        c0r=-1.8,
        c1r=2.8,  # c0r + c1r = +1.0 steady-state gain, strong opposite-sign initial kick!
    ),
)


@dataclass
class PairedCounterfactualEpisode:
    """Pre-simulated deterministic Hflash paired episode (Plant A `+K` vs Plant B `-K`)."""

    spec: CounterfactualScenarioSpec
    work_order_id: str
    h_total: int
    t_burst: int
    obs_true_a: ObsV2Step          # (1, H_total + 1, ...) chronological [0 .. H_total]
    obs_true_b: ObsV2Step          # (1, H_total + 1, ...) chronological [0 .. H_total]
    obs_quiet_a: ObsV2Step         # (1, H_total + 1, ...) zero-excitation prehistory + handover
    obs_quiet_b: ObsV2Step         # (1, H_total + 1, ...) zero-excitation prehistory + handover
    prior_blind: torch.Tensor      # (1, C, M, 3) blind prior (possible=1, dir=0, known=0)
    dt: torch.Tensor               # (1,) decision period in seconds
    oracle_opt_sign_a: int         # verified +1 from live Hflash rollout
    oracle_opt_sign_b: int         # verified -1 from live Hflash rollout
    oracle_loss_a_pos: float
    oracle_loss_a_neg: float
    oracle_loss_b_pos: float
    oracle_loss_b_neg: float
    handover_obs_diff_max: float
    recent_256_diff_max: float
    burst_window_diff_max: float
    rhp_inverse_dip_verified: Optional[bool]


def _set_packed_field(
    flat: torch.Tensor,
    lay: dict[str, tuple[int, int, tuple[int, ...]]],
    key: str,
    val: torch.Tensor,
) -> None:
    """Write `(B, nseg, *shape)` or `(B, *shape)` tensor into packed Hflash `P` or `T`."""
    a, b, shp = lay[key]
    if val.ndim == len(shp) + 1:
        v_exp = val[:, None].expand(flat.shape[0], flat.shape[1], *shp)
    else:
        v_exp = val
    flat[:, :, a:b] = v_exp.reshape(flat.shape[0], flat.shape[1], b - a)


def build_paired_hflash_work_order(
    spec: CounterfactualScenarioSpec,
    *,
    handover_tick: int,
    seed: int = 584,
) -> HflashWorkOrder:
    """Build an exact deterministic 2-unit Hflash `HflashWorkOrder` (unit 0 = Plant A `+K`, unit 1 = Plant B `-K`).

    Uses 2 segments (`seg 0`: equilibrium `tgt = 0.50` for prehistory `[0, handover_tick)`,
    `seg 1`: identical handover step `tgt = 0.50 + handover_sp_step` for `k >= handover_tick`).
    Zero noise, zero unmeasured disturbances, linear unity valve/output curves, blind prior.
    """
    ncv, nmv = 4, 2
    base1 = PR.build(
        1,
        seed=seed,
        dims=(ncv, nmv, 0, 0),
        family="long_delay_rhp",
        device="cpu",
        dtype=torch.float32,
        nseg=2,
        dmax=DMAX,
        permute_slots=False,
        quiet=True,
    )
    # Duplicate unit 0 identically to unit 1 so ALL metadata/band/tolerance/unit-scale tensors match bit-for-bit!
    P_flat = base1.P.repeat(2, 1, 1).clone()
    T_flat = base1.T.repeat(2, 1, 1).clone()
    c = {k: v.repeat(2, *([1] * (v.ndim - 1))).clone() for k, v in base1.c.items()}
    start = {k: v.repeat(2, *([1] * (v.ndim - 1))).clone() for k, v in base1.start.items()}
    base = base1

    # Exact deterministic dynamics tensor P for both segments
    k_a = torch.tensor(
        [
            [spec.gain_primary, 0.0],
            [0.0, spec.gain_primary],
            [spec.gain_secondary, 0.0],
            [0.0, spec.gain_secondary],
        ],
        dtype=torch.float32,
    )
    k_pair = torch.stack((k_a, -k_a), dim=0)  # (2, 4, 2): unit 0 = +K, unit 1 = -K
    u0 = 0.5
    y0 = 0.5
    # Guarantee identical steady-state y = 0.50 at u = 0.50 for both Plant A and Plant B
    bias_pair = y0 - (k_pair * u0).sum(dim=-1)  # (2, 4)

    _set_packed_field(P_flat, base.lay, "K", k_pair)
    _set_packed_field(P_flat, base.lay, "p1r", torch.full((2, ncv, nmv), -1.0 / float(spec.tau_1)))
    _set_packed_field(P_flat, base.lay, "p2r", torch.full((2, ncv, nmv), -1.0 / float(spec.tau_2)))
    _set_packed_field(P_flat, base.lay, "p1i", torch.zeros((2, ncv, nmv)))
    _set_packed_field(P_flat, base.lay, "p2i", torch.zeros((2, ncv, nmv)))
    _set_packed_field(P_flat, base.lay, "c0r", torch.full((2, ncv, nmv), float(spec.c0r)))
    _set_packed_field(P_flat, base.lay, "c1r", torch.full((2, ncv, nmv), float(spec.c1r)))
    _set_packed_field(P_flat, base.lay, "c0i", torch.zeros((2, ncv, nmv)))
    _set_packed_field(P_flat, base.lay, "c1i", torch.zeros((2, ncv, nmv)))
    _set_packed_field(P_flat, base.lay, "dead", torch.full((2, ncv, nmv), float(spec.dead_ticks)))
    _set_packed_field(P_flat, base.lay, "gam", torch.ones((2, nmv)))
    _set_packed_field(P_flat, base.lay, "fs", torch.zeros((2, nmv)))
    _set_packed_field(P_flat, base.lay, "fd", torch.zeros((2, nmv)))
    _set_packed_field(P_flat, base.lay, "tlag", torch.ones((2, ncv)))
    _set_packed_field(P_flat, base.lay, "wa", torch.zeros((2, ncv)))
    _set_packed_field(P_flat, base.lay, "wb", torch.full((2, ncv), 0.5))
    _set_packed_field(P_flat, base.lay, "wc", torch.full((2, ncv), 0.5))
    _set_packed_field(P_flat, base.lay, "bias", bias_pair)

    # Exact deterministic task tensor T: seg 0 = equilibrium 0.50, seg 1 = handover step 0.50 + delta_sp
    tgt_segs = torch.zeros((2, 2, ncv), dtype=torch.float32)
    tgt_segs[:, 0, :] = y0
    tgt_segs[:, 1, :] = y0 + float(spec.handover_sp_step)
    _set_packed_field(T_flat, base.tlay, "tgt", tgt_segs)
    _set_packed_field(T_flat, base.tlay, "rtgt", tgt_segs)
    _set_packed_field(T_flat, base.tlay, "lo", torch.zeros((2, ncv)))
    _set_packed_field(T_flat, base.tlay, "hi", torch.ones((2, ncv)))
    _set_packed_field(T_flat, base.tlay, "plo", torch.full((2, ncv), -0.5))
    _set_packed_field(T_flat, base.tlay, "phi", torch.full((2, ncv), 1.5))
    _set_packed_field(T_flat, base.tlay, "scale", torch.full((2, ncv), 0.05))
    _set_packed_field(T_flat, base.tlay, "cvw", torch.ones((2, ncv)))
    _set_packed_field(T_flat, base.tlay, "ulo", torch.zeros((2, nmv)))
    _set_packed_field(T_flat, base.tlay, "uhi", torch.ones((2, nmv)))
    _set_packed_field(T_flat, base.tlay, "alo", torch.full((2, ncv), 0.02))
    _set_packed_field(T_flat, base.tlay, "ahi", torch.full((2, ncv), 0.02))
    _set_packed_field(T_flat, base.tlay, "blo", torch.zeros((2, ncv)))
    _set_packed_field(T_flat, base.tlay, "bhi", torch.zeros((2, ncv)))

    # Clean deterministic plant constants c (zero noise, zero sensor lag, zero valve lag, unity units)
    c["rowm"] = torch.ones((2, ncv))
    c["mvm"] = torch.ones((2, nmv))
    if "mvf" in c:
        c["mvf"] = torch.ones((2, nmv))
    c["slew"] = torch.full((2, nmv), float(spec.slew))
    c["dt"] = torch.full((2,), 5.0)
    c["nw"] = torch.zeros((2, ncv))
    c["cn_s"] = torch.zeros((2, ncv))
    c["od_s"] = torch.zeros((2, ncv))
    c["quant"] = torch.zeros((2, ncv))
    c["an_T"] = torch.zeros((2, ncv))
    c["as"] = torch.zeros((2, ncv))
    c["aa"] = torch.zeros((2, nmv))
    c["nlag"] = torch.zeros((2, ncv), dtype=c["nlag"].dtype)
    c["integ"] = torch.zeros((2, ncv))
    c["zon"] = torch.zeros((2, ncv))
    c["dvr"] = torch.zeros((2, ncv))
    c["trk"] = torch.ones((2, ncv))
    c["warp"] = torch.zeros((2,))
    c["prc"] = torch.zeros((2, ncv))
    c["bias"] = bias_pair.clone()
    if "c_seat" in c:
        c["c_seat"] = torch.zeros_like(c["c_seat"])
    if "curve_kind" in c:
        c["curve_kind"] = torch.zeros_like(c["curve_kind"])
    if "sin_amp" in c:
        c["sin_amp"] = torch.zeros_like(c["sin_amp"])
    if "per_amp" in c:
        c["per_amp"] = torch.zeros_like(c["per_amp"])
    if "pulse_amp" in c:
        c["pulse_amp"] = torch.zeros_like(c["pulse_amp"])
    # Disable any prior pairing/sign disclosure so prior is 100% blind
    if "pairing" in c:
        c["pairing"] = torch.zeros((2, ncv, nmv))
    if "gain_sign" in c:
        c["gain_sign"] = torch.zeros((2, ncv, nmv))
    if "psign" in c:
        c["psign"] = torch.zeros_like(c["psign"])
    if "cv_lo_unit" in c:
        c["cv_lo_unit"] = torch.zeros((2, ncv))
    if "cv_span_unit" in c:
        c["cv_span_unit"] = torch.ones((2, ncv))
    if "mv_lo_unit" in c:
        c["mv_lo_unit"] = torch.zeros((2, nmv))
    if "mv_span_unit" in c:
        c["mv_span_unit"] = torch.ones((2, nmv))

    start["u"] = torch.full((2, nmv), u0)
    start["un"] = torch.full((2, nmv), u0)
    start["ue"] = torch.full((2, nmv), u0)
    start["v"] = torch.full((2, ncv), y0)

    seg_k = torch.tensor([[0, int(handover_tick)], [0, int(handover_tick)]], dtype=torch.long)
    kinds = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    ramp = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    hold_k = torch.tensor([[0, int(handover_tick)], [0, int(handover_tick)]], dtype=torch.long)

    batch = ProcessBatch(
        n=2,
        dims=(ncv, nmv, 0, 0),
        P=P_flat,
        lay=base.lay,
        T=T_flat,
        tlay=base.tlay,
        c=c,
        start=start,
        seg_k=seg_k,
        kinds=kinds,
        ramp=ramp,
        hold_k=hold_k,
        s0=0,
        dmax=DMAX,
        seed=seed,
        blind=True,
    )
    recipe = WorkOrderRecipe(
        partition_family=f"counterfactual_{spec.kind}",
        partition_topology=spec.name,
        split="eval",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        readback_modes=("normal",),
        plan_steps=64,
        handover_tick=0,
        fixed_nseg=2,
        paired_diagnostic=True,
    )
    return compile_work_order(
        batch,
        recipe,
        seed=seed,
        unit_ids=(f"{spec.name}:plant_A_pos", f"{spec.name}:plant_B_neg"),
        calm_reset=True,
    )


def _make_distant_burst_actions(
    h_total: int,
    t_burst: int,
    nmv: int = 2,
) -> torch.Tensor:
    """Zero-mean balanced excitation burst strictly inside `[t_burst, t_burst + 22)` returning `u` to exact `0.50`.

    MV0 steps `+1` for 4 ticks, holds 10 ticks (allowing full RHP inverse dip + reversal!), then `-1` for 4 ticks
    (exact net `du = 0` -> returns to `u = 0.50`). MV1 runs an orthogonal `-1 -> hold 10 -> +1` burst shifted by 4 ticks.
    All ticks outside `[t_burst, t_burst + 22)` have exact `action == 0.0`.
    """
    acts = torch.zeros((h_total, nmv), dtype=torch.float32)
    # MV0: [t_burst .. t_burst+3] = +1.0, hold 10 ticks, [t_burst+14 .. t_burst+17] = -1.0 -> net sum = 0.0
    acts[t_burst : t_burst + 4, 0] = +1.0
    acts[t_burst + 14 : t_burst + 18, 0] = -1.0
    # MV1: [t_burst+4 .. t_burst+7] = -1.0, hold 10 ticks, [t_burst+18 .. t_burst+21] = +1.0 -> net sum = 0.0
    acts[t_burst + 4 : t_burst + 8, 1] = -1.0
    acts[t_burst + 18 : t_burst + 22, 1] = +1.0
    return acts


def _slice_single_obs_v2(obs_pair: ObsV2Step, idx: int) -> ObsV2Step:
    sl = slice(idx, idx + 1)
    return ObsV2Step(**{k: getattr(obs_pair, k)[sl] for k in obs_pair.__dataclass_fields__})


def _slice_obs_v2_time(obs_seq: ObsV2Step, t_start: int, t_end: int) -> ObsV2Step:
    return ObsV2Step(**{k: getattr(obs_seq, k)[:, t_start:t_end] for k in obs_seq.__dataclass_fields__})


def _verify_hflash_oracle_opposition(
    wo: HflashWorkOrder,
    handover_state: SimState,
    handover_tick: int,
    dead_ticks: int,
) -> tuple[int, int, float, float, float, float]:
    """Verify ground-truth opposite optimal action signs directly in the live Hflash simulator."""
    eval_steps = int(dead_ticks) + 48
    nmv = wo.batch.nmv

    def _roll_probe(direction: float) -> tuple[float, float]:
        st = handover_state.clone()
        losses_a: list[float] = []
        losses_b: list[float] = []
        for s in range(eval_steps):
            # Apply 4 ticks of directional move then hold steady so steady-state effect settles cleanly
            act_val = direction if s < 4 else 0.0
            act = torch.full((2, nmv), act_val, dtype=torch.float32)
            st, _ = step_wired(wo.batch, st, act, handover_tick + s)
            if s >= dead_ticks + 16:
                err_sq = (st.yt - st.target).pow(2).mean(dim=-1)
                losses_a.append(float(err_sq[0].item()))
                losses_b.append(float(err_sq[1].item()))
        return sum(losses_a) / max(1, len(losses_a)), sum(losses_b) / max(1, len(losses_b))

    loss_a_pos, loss_b_pos = _roll_probe(+1.0)
    loss_a_neg, loss_b_neg = _roll_probe(-1.0)
    opt_a = +1 if loss_a_pos < loss_a_neg else -1
    opt_b = +1 if loss_b_pos < loss_b_neg else -1
    if opt_a != +1 or opt_b != -1 or opt_a != -opt_b:
        raise AssertionError(
            f"Oracle action opposition failed: opt_a={opt_a}, opt_b={opt_b}, "
            f"A(pos={loss_a_pos:.6f}, neg={loss_a_neg:.6f}), B(pos={loss_b_pos:.6f}, neg={loss_b_neg:.6f})"
        )
    return opt_a, opt_b, loss_a_pos, loss_a_neg, loss_b_pos, loss_b_neg


@torch.no_grad()
def simulate_paired_episodes_batched(
    specs: Sequence[CounterfactualScenarioSpec],
    *,
    h_total: int = H_TOTAL_DEFAULT,
    t_burst_offset: int = T_BURST_OFFSET_DEFAULT,
    seed: int = 584,
) -> list[PairedCounterfactualEpisode]:
    """Simulate ALL paired Hflash work-order episodes + quiet control in ONE batched `step_wired` pass (< 3s CPU!)."""
    t_burst = int(h_total) - int(t_burst_offset)
    if t_burst < 0 or t_burst + 22 > h_total - 256:
        raise ValueError(
            f"t_burst={t_burst} must leave >= 256 quiet settling ticks before h_total={h_total}"
        )

    wos: list[HflashWorkOrder] = [
        build_paired_hflash_work_order(spec, handover_tick=h_total, seed=seed + idx)
        for idx, spec in enumerate(specs)
    ]
    n_sc = len(specs)
    # Build one combined ProcessBatch of B = 2 * n_sc + 2 units:
    #   units [2*i, 2*i+1] = (Plant A, Plant B) for scenario i under distant excitation burst
    #   units [2*n_sc, 2*n_sc+1] = (Plant A, Plant B) under unidentifiable zero-excitation quiet prehistory
    all_batches = [wo.batch for wo in wos] + [wos[0].batch]
    b0 = all_batches[0]
    b_tot = 2 * n_sc + 2
    P_cat = torch.cat([b.P for b in all_batches], dim=0)
    T_cat = torch.cat([b.T for b in all_batches], dim=0)
    c_cat = {k: torch.cat([b.c[k] for b in all_batches], dim=0) for k in b0.c}
    start_cat = {k: torch.cat([b.start[k] for b in all_batches], dim=0) for k in b0.start}
    seg_k_cat = torch.cat([b.seg_k for b in all_batches], dim=0)
    kinds_cat = torch.cat([b.kinds for b in all_batches], dim=0)
    ramp_cat = torch.cat([b.ramp for b in all_batches], dim=0)
    hold_k_cat = torch.cat([b.hold_k for b in all_batches], dim=0)

    comb_batch = ProcessBatch(
        n=b_tot,
        dims=(b0.ncv, b0.nmv, 0, 0),
        P=P_cat,
        lay=b0.lay,
        T=T_cat,
        tlay=b0.tlay,
        c=c_cat,
        start=start_cat,
        seg_k=seg_k_cat,
        kinds=kinds_cat,
        ramp=ramp_cat,
        hold_k=hold_k_cat,
        s0=0,
        dmax=DMAX,
        seed=seed,
        blind=True,
    )
    comb_recipe = WorkOrderRecipe(
        partition_family="counterfactual_batched",
        partition_topology="long_lag_rhp_suite",
        split="eval",
        wiring_modes=("all_direct",),
        period_ticks_choices=(1,),
        delay_ticks_choices=(0,),
        readback_modes=("normal",),
        plan_steps=64,
        handover_tick=0,
        fixed_nseg=2,
        paired_diagnostic=True,
    )
    comb_wo = compile_work_order(comb_batch, comb_recipe, seed=seed, calm_reset=True)

    burst_acts = _make_distant_burst_actions(h_total, t_burst, nmv=b0.nmv)  # (h_total, nmv)
    act_mask = torch.ones((b_tot, 1), dtype=torch.float32)
    act_mask[2 * n_sc :] = 0.0  # Last 2 units are unidentifiable quiet control (exact zero excitation!)

    st = comb_wo.initial_state.clone()
    obs_st: Optional[ObsV2State] = None
    steps_all: list[ObsV2Step] = []
    y_burst_trace: list[torch.Tensor] = []
    prior_blind: Optional[torch.Tensor] = None
    dt_t: Optional[torch.Tensor] = None

    for k in range(h_total + 1):
        pub = observe(comb_wo.batch, st, k, units="physical")
        v2_step, obs_st = build_obs_v2_from_public_obs(pub, state=obs_st, units="physical")
        if prior_blind is None:
            prior_blind = build_prior_v2_from_public_obs(pub, is_paired=False)[0:1]
            dt_t = torch.as_tensor(pub["dt"], dtype=torch.float32)[0:1]
        steps_all.append(v2_step)
        if t_burst <= k < t_burst + 96:
            y_burst_trace.append(st.yt.clone())
        if k < h_total:
            act_k = burst_acts[k][None, :] * act_mask
            st, _ = step_wired(comb_wo.batch, st, act_k, k)

    assert prior_blind is not None and dt_t is not None
    obs_stacked = stack_obs_v2_steps(steps_all, dim=1)  # (B_tot, H_total + 1, ...)
    obs_quiet_a = _slice_single_obs_v2(obs_stacked, 2 * n_sc)
    obs_quiet_b = _slice_single_obs_v2(obs_stacked, 2 * n_sc + 1)
    y_burst_t = torch.stack(y_burst_trace, dim=1)  # (B_tot, 96, C)

    # Slice per-scenario handover SimState for live Hflash oracle opposition verification
    episodes: list[PairedCounterfactualEpisode] = []
    for idx, (spec, wo) in enumerate(zip(specs, wos)):
        ua, ub = 2 * idx, 2 * idx + 1
        obs_true_a = _slice_single_obs_v2(obs_stacked, ua)
        obs_true_b = _slice_single_obs_v2(obs_stacked, ub)

        handover_obs_diff_max = max(
            float((obs_true_a.cv_feat[:, -1] - obs_true_b.cv_feat[:, -1]).abs().max()),
            float((obs_true_a.mv_feat[:, -1] - obs_true_b.mv_feat[:, -1]).abs().max()),
        )
        recent_start = h_total - 256
        recent_256_diff_max = max(
            float((obs_true_a.cv_feat[:, recent_start:] - obs_true_b.cv_feat[:, recent_start:]).abs().max()),
            float((obs_true_a.mv_feat[:, recent_start:] - obs_true_b.mv_feat[:, recent_start:]).abs().max()),
        )
        burst_window_diff_max = float(
            (obs_true_a.cv_feat[:, t_burst:recent_start] - obs_true_b.cv_feat[:, t_burst:recent_start]).abs().max()
        )
        if handover_obs_diff_max >= 1e-4:
            raise AssertionError(
                f"{spec.name}: handover readings not identical! max_diff={handover_obs_diff_max:.3e}"
            )
        if recent_256_diff_max >= 1e-3:
            raise AssertionError(
                f"{spec.name}: recent 256-tick quiet window not identical! max_diff={recent_256_diff_max:.3e}"
            )
        if burst_window_diff_max <= 0.05:
            raise AssertionError(
                f"{spec.name}: burst prehistory not identifiable! max_diff={burst_window_diff_max:.3e}"
            )

        rhp_verified: Optional[bool] = None
        if spec.kind == "rhp_inverse":
            y_a_cv0 = y_burst_t[ua, :, 0] - 0.5
            min_dip = float(y_a_cv0.min())
            max_rise = float(y_a_cv0.max())
            rhp_verified = (min_dip < -0.02) and (max_rise > 0.05)
            if not rhp_verified:
                raise AssertionError(
                    f"{spec.name}: RHP inverse dip/reversal failed (min_dip={min_dip:.4f}, max_rise={max_rise:.4f})"
                )

        # Slice the 2-unit handover SimState cleanly from comb_wo state for exact oracle check
        sl = slice(ua, ub + 1)
        st_fields = {}
        for f_name in st.__dataclass_fields__:
            val = getattr(st, f_name)
            if f_name == "wiring_state":
                st_fields[f_name] = wo.initial_state.wiring_state.clone() if wo.initial_state.wiring_state is not None else None
            elif isinstance(val, torch.Tensor):
                st_fields[f_name] = val[sl].clone()
            else:
                st_fields[f_name] = val
        handover_st_pair = SimState(**st_fields)

        opt_a, opt_b, la_pos, la_neg, lb_pos, lb_neg = _verify_hflash_oracle_opposition(
            wo, handover_st_pair, h_total, spec.dead_ticks
        )
        episodes.append(
            PairedCounterfactualEpisode(
                spec=spec,
                work_order_id=wo.work_order_id,
                h_total=h_total,
                t_burst=t_burst,
                obs_true_a=obs_true_a,
                obs_true_b=obs_true_b,
                obs_quiet_a=obs_quiet_a,
                obs_quiet_b=obs_quiet_b,
                prior_blind=prior_blind,
                dt=dt_t,
                oracle_opt_sign_a=opt_a,
                oracle_opt_sign_b=opt_b,
                oracle_loss_a_pos=la_pos,
                oracle_loss_a_neg=la_neg,
                oracle_loss_b_pos=lb_pos,
                oracle_loss_b_neg=lb_neg,
                handover_obs_diff_max=handover_obs_diff_max,
                recent_256_diff_max=recent_256_diff_max,
                burst_window_diff_max=burst_window_diff_max,
                rhp_inverse_dip_verified=rhp_verified,
            )
        )
    return episodes


@torch.no_grad()
def simulate_paired_episode(
    spec: CounterfactualScenarioSpec,
    *,
    h_total: int = H_TOTAL_DEFAULT,
    t_burst_offset: int = T_BURST_OFFSET_DEFAULT,
    seed: int = 584,
) -> PairedCounterfactualEpisode:
    """Simulate a single paired Hflash work-order counterfactual episode."""
    return simulate_paired_episodes_batched(
        (spec,), h_total=h_total, t_burst_offset=t_burst_offset, seed=seed
    )[0]


def _concat_obs_v2_batch(a: ObsV2Step, b: ObsV2Step) -> ObsV2Step:
    return ObsV2Step(**{k: torch.cat((getattr(a, k), getattr(b, k)), dim=0) for k in a.__dataclass_fields__})


def _replace_last_tick_obs(pre_seq: ObsV2Step, handover_tick_obs: ObsV2Step) -> ObsV2Step:
    return ObsV2Step(
        **{
            k: torch.cat((getattr(pre_seq, k)[:, :-1], getattr(handover_tick_obs, k)[:, -1:]), dim=1)
            for k in pre_seq.__dataclass_fields__
        }
    )


@torch.no_grad()
def evaluate_policy_on_counterfactual_episodes(
    policy: M5Policy,
    episodes: Sequence[PairedCounterfactualEpisode],
    *,
    visible_lens: Sequence[int] = VISIBLE_LENS_DEFAULT,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate an `M5Policy` across all 4 counterfactual arms and visible-history-length sweep."""
    dev = torch.device(device)
    policy = policy.to(dev).eval()

    per_scenario: dict[str, Any] = {}
    arm_aggs: dict[str, list[dict[str, float]]] = {
        "true_history": [],
        "swapped_history": [],
        "cleared_history": [],
        "unidentifiable_quiet": [],
    }
    vis_aggs: dict[int, list[dict[str, float]]] = {int(v): [] for v in visible_lens}

    for ep in episodes:
        prior_2 = ep.prior_blind.to(dev).expand(2, -1, -1, -1).contiguous()
        dt_2 = ep.dt.to(dev).expand(2).contiguous()
        opt_signs = torch.tensor(
            [[float(ep.oracle_opt_sign_a)], [float(ep.oracle_opt_sign_b)]],
            device=dev,
            dtype=torch.float32,
        )

        # ---- Arm 1: true_history (full H_total prehistory + handover tick) ----
        obs_true_pair = _concat_obs_v2_batch(ep.obs_true_a, ep.obs_true_b).to(dev)
        mu_true_seq, _, _ = policy.forward_sequence(obs_true_pair, prior_2, dt_2)
        mu_true = mu_true_seq[:, -1]  # (2, M)

        # ---- Arm 2: swapped_history (A gets B's prehistory + A's handover; B gets A's prehistory + B's handover) ----
        obs_swap_a = _replace_last_tick_obs(ep.obs_true_b, ep.obs_true_a)
        obs_swap_b = _replace_last_tick_obs(ep.obs_true_a, ep.obs_true_b)
        obs_swap_pair = _concat_obs_v2_batch(obs_swap_a, obs_swap_b).to(dev)
        mu_swap_seq, _, _ = policy.forward_sequence(obs_swap_pair, prior_2, dt_2)
        mu_swap = mu_swap_seq[:, -1]

        # ---- Arm 3: cleared_history (fresh state right at handover tick only!) ----
        obs_clear_pair = _slice_obs_v2_time(obs_true_pair, ep.h_total, ep.h_total + 1)
        mu_clear_seq, _, _ = policy.forward_sequence(obs_clear_pair, prior_2, dt_2)
        mu_clear = mu_clear_seq[:, -1]

        # ---- Arm 4: unidentifiable_quiet (identical zero-excitation prehistory + handover) ----
        obs_quiet_pair = _concat_obs_v2_batch(ep.obs_quiet_a, ep.obs_quiet_b).to(dev)
        mu_quiet_seq, _, _ = policy.forward_sequence(obs_quiet_pair, prior_2, dt_2)
        mu_quiet = mu_quiet_seq[:, -1]

        def _sign_acc(mu_ab: torch.Tensor) -> float:
            # Exact tie-safe sign accuracy: zero outputs count as 0.5 (uncommitted), not arbitrary match!
            nz = mu_ab.abs() > 1e-7
            correct = (mu_ab.sign() == opt_signs).float()
            score = torch.where(nz, correct, torch.full_like(correct, 0.5))
            return float(score.mean().item())

        true_div_l1 = float((mu_true[0] - mu_true[1]).abs().mean().item())
        true_div_max = float((mu_true[0] - mu_true[1]).abs().max().item())
        true_signed_sep = float((mu_true[0] - mu_true[1]).mean().item())
        swap_flip_err = float(
            max(
                (mu_swap[0] - mu_true[1]).abs().max().item(),
                (mu_swap[1] - mu_true[0]).abs().max().item(),
            )
        )
        clear_sym_diff = float((mu_clear[0] - mu_clear[1]).abs().max().item())
        quiet_sym_diff = float((mu_quiet[0] - mu_quiet[1]).abs().max().item())
        quiet_rms = float(mu_quiet.pow(2).mean().sqrt().item())

        arms_out = {
            "true_history": {
                "mu_a": [round(float(x), 6) for x in mu_true[0].cpu().tolist()],
                "mu_b": [round(float(x), 6) for x in mu_true[1].cpu().tolist()],
                "action_divergence_l1": true_div_l1,
                "action_divergence_max": true_div_max,
                "signed_separation": true_signed_sep,
                "sign_accuracy": _sign_acc(mu_true),
            },
            "swapped_history": {
                "mu_a": [round(float(x), 6) for x in mu_swap[0].cpu().tolist()],
                "mu_b": [round(float(x), 6) for x in mu_swap[1].cpu().tolist()],
                "swap_flip_error_max": swap_flip_err,
                "signed_separation": float((mu_swap[0] - mu_swap[1]).mean().item()),
                "sign_accuracy": _sign_acc(mu_swap),
            },
            "cleared_history": {
                "mu_a": [round(float(x), 6) for x in mu_clear[0].cpu().tolist()],
                "mu_b": [round(float(x), 6) for x in mu_clear[1].cpu().tolist()],
                "symmetry_diff_max": clear_sym_diff,
                "sign_accuracy": _sign_acc(mu_clear),
            },
            "unidentifiable_quiet": {
                "mu_a": [round(float(x), 6) for x in mu_quiet[0].cpu().tolist()],
                "mu_b": [round(float(x), 6) for x in mu_quiet[1].cpu().tolist()],
                "symmetry_diff_max": quiet_sym_diff,
                "action_rms": quiet_rms,
                "sign_accuracy": _sign_acc(mu_quiet),
            },
        }
        arm_aggs["true_history"].append(
            {"action_divergence_l1": true_div_l1, "signed_separation": true_signed_sep, "sign_accuracy": arms_out["true_history"]["sign_accuracy"]}
        )
        arm_aggs["swapped_history"].append(
            {"swap_flip_error_max": swap_flip_err, "signed_separation": arms_out["swapped_history"]["signed_separation"], "sign_accuracy": arms_out["swapped_history"]["sign_accuracy"]}
        )
        arm_aggs["cleared_history"].append(
            {"symmetry_diff_max": clear_sym_diff, "sign_accuracy": arms_out["cleared_history"]["sign_accuracy"]}
        )
        arm_aggs["unidentifiable_quiet"].append(
            {"symmetry_diff_max": quiet_sym_diff, "action_rms": quiet_rms, "sign_accuracy": arms_out["unidentifiable_quiet"]["sign_accuracy"]}
        )

        # ---- Visible-History-Length Sweep (64 / 256 / 512 / 1024) ----
        vis_sweep: dict[str, Any] = {}
        for v_len in visible_lens:
            v_int = int(v_len)
            t_start = max(0, ep.h_total - v_int)
            obs_v = _slice_obs_v2_time(obs_true_pair, t_start, ep.h_total + 1)
            obs_diff_v = float((obs_v.cv_feat[0] - obs_v.cv_feat[1]).abs().max().item())
            t0 = time.perf_counter()
            mu_v_seq, _, _ = policy.forward_sequence(obs_v, prior_2, dt_2)
            replay_ms = (time.perf_counter() - t0) * 1000.0
            mu_v = mu_v_seq[:, -1]
            div_l1_v = float((mu_v[0] - mu_v[1]).abs().mean().item())
            div_max_v = float((mu_v[0] - mu_v[1]).abs().max().item())
            ssep_v = float((mu_v[0] - mu_v[1]).mean().item())
            sacc_v = _sign_acc(mu_v)
            burst_visible = (t_start <= ep.t_burst)
            vis_entry = {
                "visible_len": v_int,
                "t_start": t_start,
                "burst_visible": burst_visible,
                "obs_diff_in_window_max": obs_diff_v,
                "action_divergence_l1": div_l1_v,
                "action_divergence_max": div_max_v,
                "signed_separation": ssep_v,
                "sign_accuracy": sacc_v,
                "replay_ms": round(replay_ms, 3),
            }
            vis_sweep[str(v_int)] = vis_entry
            vis_aggs[v_int].append(
                {
                    "action_divergence_l1": div_l1_v,
                    "signed_separation": ssep_v,
                    "sign_accuracy": sacc_v,
                    "replay_ms": replay_ms,
                    "obs_diff_in_window_max": obs_diff_v,
                }
            )

        per_scenario[ep.spec.name] = {
            "kind": ep.spec.kind,
            "dead_ticks": ep.spec.dead_ticks,
            "work_order_id": ep.work_order_id,
            "h_total": ep.h_total,
            "t_burst": ep.t_burst,
            "oracle": {
                "opt_sign_a": ep.oracle_opt_sign_a,
                "opt_sign_b": ep.oracle_opt_sign_b,
                "opposite_verified": (ep.oracle_opt_sign_a == -ep.oracle_opt_sign_b),
                "loss_a_pos": round(ep.oracle_loss_a_pos, 6),
                "loss_a_neg": round(ep.oracle_loss_a_neg, 6),
                "loss_b_pos": round(ep.oracle_loss_b_pos, 6),
                "loss_b_neg": round(ep.oracle_loss_b_neg, 6),
            },
            "invariants": {
                "handover_obs_diff_max": ep.handover_obs_diff_max,
                "recent_256_diff_max": ep.recent_256_diff_max,
                "burst_window_diff_max": ep.burst_window_diff_max,
                "rhp_inverse_dip_verified": ep.rhp_inverse_dip_verified,
            },
            "arms": arms_out,
            "visible_history_sweep": vis_sweep,
        }

    def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        keys = rows[0].keys()
        return {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    summary = {
        "temporal_mode": policy.cfg.temporal_mode,
        "pair_mem_mode": policy.cfg.pair_mem_mode,
        "size": policy.cfg.size,
        "params": m5_model_size(policy),
        "n_scenarios": len(episodes),
        "arms": {name: _mean_dict(rows) for name, rows in arm_aggs.items()},
        "visible_history_sweep": {str(v): _mean_dict(vis_aggs[int(v)]) for v in visible_lens},
    }
    return {"summary": summary, "scenarios": per_scenario}


def run_counterfactual_benchmark(
    *,
    temporal_mode: Literal["gru_ms", "gated_linear"] = "gated_linear",
    pair_mem_mode: Literal["fixed_stats", "learned_gated"] = "learned_gated",
    size: str = "tiny",
    ckpt: Optional[str | Path] = None,
    compare_all: bool = False,
    seed: int = 584,
    h_total: int = H_TOTAL_DEFAULT,
    t_burst_offset: int = T_BURST_OFFSET_DEFAULT,
    visible_lens: Sequence[int] = VISIBLE_LENS_DEFAULT,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run the full #584 counterfactual benchmark end-to-end and return deterministic JSON payload."""
    t_start = time.perf_counter()
    episodes = simulate_paired_episodes_batched(
        DEFAULT_SCENARIOS, h_total=h_total, t_burst_offset=t_burst_offset, seed=seed
    )
    sim_s = time.perf_counter() - t_start

    results: dict[str, Any] = {}
    if ckpt is not None:
        policy, meta = load_m5_deploy_checkpoint(ckpt, device=device)
        tag = f"ckpt:{policy.cfg.temporal_mode}+{policy.cfg.pair_mem_mode}"
        res = evaluate_policy_on_counterfactual_episodes(
            policy, episodes, visible_lens=visible_lens, device=device
        )
        res["checkpoint_meta"] = meta
        results[tag] = res
    elif compare_all:
        combos: tuple[tuple[Literal["gru_ms", "gated_linear"], Literal["fixed_stats", "learned_gated"]], ...] = (
            ("gru_ms", "fixed_stats"),
            ("gated_linear", "fixed_stats"),
            ("gru_ms", "learned_gated"),
            ("gated_linear", "learned_gated"),
        )
        for tm, pm in combos:
            torch.manual_seed(seed)
            cfg = M5Config(
                size=size,
                refresh=8,
                window=128,
                patch=8,
                use_temporal_transformer=False,
                temporal_mode=tm,
                pair_mem_mode=pm,
            )
            policy = M5Policy(cfg)
            results[f"{tm}+{pm}"] = evaluate_policy_on_counterfactual_episodes(
                policy, episodes, visible_lens=visible_lens, device=device
            )
    else:
        torch.manual_seed(seed)
        cfg = M5Config(
            size=size,
            refresh=8,
            window=128,
            patch=8,
            use_temporal_transformer=False,
            temporal_mode=temporal_mode,
            pair_mem_mode=pair_mem_mode,
        )
        policy = M5Policy(cfg)
        results[f"{temporal_mode}+{pair_mem_mode}"] = evaluate_policy_on_counterfactual_episodes(
            policy, episodes, visible_lens=visible_lens, device=device
        )

    total_s = time.perf_counter() - t_start
    return {
        "schema": "aio.m5.history_counterfactual/1.0",
        "seed": int(seed),
        "h_total": int(h_total),
        "t_burst": int(h_total - t_burst_offset),
        "visible_lens": [int(v) for v in visible_lens],
        "scenarios": [s.name for s in DEFAULT_SCENARIOS],
        "sim_elapsed_s": round(sim_s, 3),
        "total_elapsed_s": round(total_s, 3),
        "results": results,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="#584 Pillar 1 Counterfactual Long-Lag / RHP History Audit")
    p.add_argument("--temporal-mode", choices=("gru_ms", "gated_linear"), default="gated_linear")
    p.add_argument("--pair-mem-mode", choices=("fixed_stats", "learned_gated"), default="learned_gated")
    p.add_argument("--size", choices=("tiny", "small", "medium", "large"), default="tiny")
    p.add_argument("--ckpt", type=str, default=None, help="Optional deploy checkpoint path (.pt)")
    p.add_argument("--compare-all", action="store_true", help="Evaluate all 4 (temporal_mode x pair_mem_mode) configs")
    p.add_argument("--seed", type=int, default=584)
    p.add_argument("--h-total", type=int, default=H_TOTAL_DEFAULT)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output file path")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    payload = run_counterfactual_benchmark(
        temporal_mode=args.temporal_mode,
        pair_mem_mode=args.pair_mem_mode,
        size=args.size,
        ckpt=args.ckpt,
        compare_all=bool(args.compare_all),
        seed=int(args.seed),
        h_total=int(args.h_total),
        device=args.device,
    )
    txt = json.dumps(payload, indent=2, allow_nan=False)
    if args.out:
        out_p = Path(args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
