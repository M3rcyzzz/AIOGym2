"""Pure Hflash Process Admission Suite, Joint Stress Matrix, Readback×Fault Cross-Matrix, Integrator Audit & Equal-Budget Comparison (#558).

Strictly pure Hflash (`torch` + stdlib + `hflash.*`, zero `aio` imports).
Provides:
  - `ADMISSION_SCHEMA = "hflash-process-admission/1.0"`
  - `ConsequenceClass = Literal["should_switch", "hold_ok", "insufficient_public_info", "reject_write_unconfirmed"]`
  - `AdmissionStressPoint`: 6 physical-second stress axes (`write_period_s`, `comm_delay_s`,
    `inner_ti_s`, `auth_loss_dur_s`, `slow_sensor_period_s`, `bottleneck_scale`)
  - `AdmissionScenario`
  - `build_admission_dev_pack`: Tier 1 `single_loop`, Tier 2 in-domain `header` `3z line` (with hard
    assertion forbidding `z >= 6` / `header6`), Tier 3 `vapor_recomp_flash`, all 4 consequence
    classes (separating `reject_write_unconfirmed` from genuine writable matched-pair
    `insufficient_public_info`), all 6 joint stress axes
  - `build_admission_heldout_blind_pack`: blind-heldout `split_range_absorber`, `blind_unpaired=True`,
    heldout seed band, all 4 consequence classes
  - `evaluate_admission_pack`: 4 separate step/receipt meters (`planned_steps`,
    `alive_writable_decision_steps`, `settled_received_steps`, `rl_updated_steps`), matched-continuation
    single-step / comparable-budget `should_switch` check + `first_step_agreement`, untruncated
    recovery auditing (`recovery_status`, `recovery_time_s`, separate `sustained_in_band_recovery`
    & `end_of_shift_stable`), plus `hflash.wiring_acceptance.evaluate_acceptance_stability`
  - `run_readback_fault_cross_matrix`: fixed-device & write-auth crossed matrix over
    `{normal, none, stale, delayed} × {no_fault, constrained, recovery}` split across
    `{direct_actuator, native_sp, outer_pi_sp, mixed_1, mixed_2}` testing both bumpless quiet
    handover and real-disturbance closed-loop readback benefit
  - `run_long_window_and_fine_integrator_audit`: short vs long window slicing (zero resampling) AND
    `base_substeps` vs `fine_substeps` replay audit (`max_pv_diff`, `mean_pv_diff`, `max_loss_diff`,
    `trip_agreement`)
  - `summarize_equal_budget_comparison(baseline_runs, candidate_runs)`: deltas at BOTH equal
    `effective_control_steps` AND equal `gpu_wall_s`.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
import math
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.step import observe, reset, step
from hflash.core.types import CapSpec, MechGroupRuntime, ProcessBatch, SimState
from hflash.engine.solver import Mech
from hflash.plants.admission_plants import (
    build_admission_single_loop,
    build_split_range_absorber,
    build_vapor_recomp_flash,
)
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import (
    InFlightPolicy,
    ReadbackMode,
    ReadbackSpec,
    inspect_plant_port_capabilities,
)
from hflash.wiring_acceptance import AcceptanceCellMetrics, evaluate_acceptance_stability
from hflash.work_order import (
    HflashWorkOrder,
    WorkOrderRecipe,
    clone_paired_work_order,
    compile_work_order,
    resolve_mv_physical_write_point,
    resolve_pv_physical_write_point,
)

ADMISSION_SCHEMA: str = "hflash-process-admission/1.0"
ConsequenceClass = Literal[
    "should_switch",
    "hold_ok",
    "insufficient_public_info",
    "reject_write_unconfirmed",
]
CONSEQUENCE_CLASSES: tuple[ConsequenceClass, ...] = (
    "should_switch",
    "hold_ok",
    "insufficient_public_info",
    "reject_write_unconfirmed",
)
ADMISSION_DEV_SEED_DEFAULT: int = 558100
ADMISSION_HELDOUT_SEED_DEFAULT: int = 9955800


def _json_float(val: float) -> Optional[float]:
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class AdmissionStressPoint:
    """Six physical-second stress axes + transport/info regime modifiers for process admission."""

    name: str
    write_period_s: float = 10.0       # Axis 1: supervisory write period [s]
    comm_delay_s: float = 0.0          # Axis 2: command transport delay [s]
    inner_ti_s: float = 40.0           # Axis 3: inner-loop PI integral time [s]
    auth_loss_dur_s: float = 0.0       # Axis 4: remote auth revoke / local manual duration [s]
    slow_sensor_period_s: float = 0.0  # Axis 5: slow analyzer/sensor update period [s] (0 = every tick)
    bottleneck_scale: float = 1.0      # Axis 6: shared capacity / saturation bottleneck scale
    rhp_gain: float = 0.30
    in_flight_policy: InFlightPolicy = "ordered_pipelined"
    auth_event_kind: Literal["revoke", "local_manual"] = "revoke"
    readback_masked: bool = False
    unconfirmed_channel: bool = False

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("AdmissionStressPoint.name must be non-empty")
        if not math.isfinite(self.write_period_s) or self.write_period_s <= 0.0:
            raise ValueError(f"write_period_s must be > 0, got {self.write_period_s!r}")
        if not math.isfinite(self.comm_delay_s) or self.comm_delay_s < 0.0:
            raise ValueError(f"comm_delay_s must be >= 0, got {self.comm_delay_s!r}")
        if not math.isfinite(self.inner_ti_s) or self.inner_ti_s <= 0.0:
            raise ValueError(f"inner_ti_s must be > 0, got {self.inner_ti_s!r}")
        if not math.isfinite(self.auth_loss_dur_s) or self.auth_loss_dur_s < 0.0:
            raise ValueError(f"auth_loss_dur_s must be >= 0, got {self.auth_loss_dur_s!r}")
        if not math.isfinite(self.slow_sensor_period_s) or self.slow_sensor_period_s < 0.0:
            raise ValueError(f"slow_sensor_period_s must be >= 0, got {self.slow_sensor_period_s!r}")
        if not math.isfinite(self.bottleneck_scale) or self.bottleneck_scale <= 0.0:
            raise ValueError(f"bottleneck_scale must be > 0, got {self.bottleneck_scale!r}")
        if not math.isfinite(self.rhp_gain) or self.rhp_gain < 0.0:
            raise ValueError(f"rhp_gain must be >= 0, got {self.rhp_gain!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdmissionScenario:
    """One self-contained process admission evaluation scenario wrapping an immutable `HflashWorkOrder`."""

    scenario_id: str
    tier: Literal[
        "tier1_single_loop",
        "tier2_in_domain_header3",
        "tier3_vapor_recomp_flash",
        "heldout_blind_absorber",
    ]
    mother_family: str
    topology: str
    consequence_class: ConsequenceClass
    stress: AdmissionStressPoint
    work_order: HflashWorkOrder
    horizon_steps: int
    event_start_step: int
    event_end_step: int
    blind_unpaired: bool = False
    substeps: int = 4
    plant_builder_kwargs: Mapping[str, Any] = field(default_factory=dict)
    pair_group_id: Optional[str] = None
    pair_member: Optional[Literal["A", "B"]] = None
    schema: str = ADMISSION_SCHEMA

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "scenario_id": str(self.scenario_id),
            "tier": str(self.tier),
            "mother_family": str(self.mother_family),
            "topology": str(self.topology),
            "consequence_class": str(self.consequence_class),
            "blind_unpaired": bool(self.blind_unpaired),
            "pair_group_id": self.pair_group_id,
            "pair_member": self.pair_member,
            "horizon_steps": int(self.horizon_steps),
            "event_start_step": int(self.event_start_step),
            "event_end_step": int(self.event_end_step),
            "substeps": int(self.substeps),
            "stress": self.stress.to_dict(),
            "work_order_id": self.work_order.work_order_id,
            "physical_task_id": self.work_order.physical_task_id,
            "controller_view_id": self.work_order.controller_view_id,
            "schedule_fingerprint": self.work_order.schedule_fingerprint,
        }


# ---------------------------------------------------------------------------
# Hard Header6 Guard & Scenario Compilation Helpers
# ---------------------------------------------------------------------------
def _assert_no_header6_leak(scenarios: Sequence[AdmissionScenario]) -> None:
    """Hard invariant forbidding `header` with `z >= 6` / `header6` inside the admission dev pack."""
    for sc in scenarios:
        sid_low = sc.scenario_id.lower()
        fam_low = sc.mother_family.lower()
        assert "header6" not in sid_low and "header_6z" not in sid_low, (
            f"Forbidden header6 scenario leaked into admission pack: {sc.scenario_id!r}"
        )
        for g in sc.work_order.batch.mech_groups:
            for pl in g.m.plants:
                pn = str(pl.name).lower()
                if "header" in pn or "header" in fam_low:
                    n_mv_pl = sum(1 for w in pl.ws if w.get("kind") == "mv")
                    # header with Z zones has 2*Z + 1 MVs -> Z >= 6 has >= 13 MVs
                    assert "6z" not in pn and "7z" not in pn and n_mv_pl < 13, (
                        f"Forbidden header z>=6 plant leaked into admission pack: {pl.name!r} (nmv={n_mv_pl})"
                    )


def _align_event_segment(
    batch: ProcessBatch,
    *,
    event_start_step: int,
    horizon_steps: int,
) -> ProcessBatch:
    """Align segment-1 transition on `nseg >= 2` batches to `event_start_step` inside `[0, horizon_steps)`."""
    if batch.nseg < 2:
        return batch
    out = copy.copy(batch)
    out.seg_k = batch.seg_k.clone()
    out.k_first = batch.k_first.clone()
    out.settled_k = batch.settled_k.clone()
    out.hold_k = batch.hold_k.clone()
    out.ramp = batch.ramp.clone()
    ev0 = max(1, min(int(event_start_step), max(1, int(horizon_steps) - 2)))
    out.seg_k[:, 0] = 0
    out.seg_k[:, 1] = ev0
    out.k_first.fill_(ev0)
    out.settled_k[:, 1] = ev0
    out.hold_k[:, 1] = min(ev0 + 2, int(horizon_steps))
    out.ramp[:, 1] = out.ramp[:, 1].clamp(1.0, 4.0)
    return out


def _compile_admission_scenario(
    *,
    scenario_id: str,
    tier: Literal[
        "tier1_single_loop",
        "tier2_in_domain_header3",
        "tier3_vapor_recomp_flash",
        "heldout_blind_absorber",
    ],
    mother_family: str,
    topology: str,
    split: str,
    consequence_class: ConsequenceClass,
    stress: AdmissionStressPoint,
    plant: Any,
    n_units: int,
    horizon_steps: int,
    seed: int,
    substeps: int,
    blind_unpaired: bool = False,
    wiring_modes: tuple[str, ...] = ("mixed_direct_sp", "all_sp", "all_direct"),
    plant_builder_kwargs: Optional[Mapping[str, Any]] = None,
) -> AdmissionScenario:
    is_hold = consequence_class == "hold_ok"
    nseg = 1 if is_hold else 2
    ev_start = max(2, min(4, horizon_steps // 4))
    dt_s = float(plant.dt)
    dur_ticks = max(2, int(round(stress.auth_loss_dur_s / max(dt_s, 1e-6)))) if stress.auth_loss_dur_s > 0.0 else max(4, horizon_steps // 3)
    ev_end = min(horizon_steps - 2, ev_start + dur_ticks) if horizon_steps > ev_start + 3 else min(horizon_steps, ev_start + 2)

    b_raw = build_mech(
        int(n_units),
        plants=[plant],
        seed=int(seed),
        dims="compact",
        nseg=nseg,
        canonical_order=False,
        permute_slots=False,
        quiet=is_hold,
        blind=bool(blind_unpaired),
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    if not is_hold:
        b_raw = _align_event_segment(b_raw, event_start_step=ev_start, horizon_steps=horizon_steps)

    period_ticks = max(1, int(round(stress.write_period_s / max(dt_s, 1e-6))))
    delay_ticks = max(0, int(round(stress.comm_delay_s / max(dt_s, 1e-6))))
    ifp: InFlightPolicy = "unconfirmed" if stress.unconfirmed_channel else stress.in_flight_policy
    ti_mult = max(0.25, min(4.0, float(stress.inner_ti_s) / 40.0))

    slow_prob = 1.0 if stress.slow_sensor_period_s > 0.0 else 0.0
    slow_rng = (
        (float(stress.slow_sensor_period_s), float(stress.slow_sensor_period_s))
        if stress.slow_sensor_period_s > 0.0
        else (30.0, 60.0)
    )

    recipe = WorkOrderRecipe(
        partition_family=mother_family,
        partition_topology=topology,
        split=split,
        wiring_modes=wiring_modes,
        period_ticks_choices=(period_ticks,),
        delay_ticks_choices=(delay_ticks,),
        in_flight_policies=(ifp,),
        zero_delta_policy="no_send",
        ti_mult_range=(ti_mult, ti_mult),
        kp_gain_frac_range=(0.40, 0.45),
        auth_event_prob=0.0,  # Explicit deterministic physical-second auth schedule below
        auth_loss_dur_s_range=(
            max(10.0, float(stress.auth_loss_dur_s)) if stress.auth_loss_dur_s > 0.0 else 30.0,
            max(10.0, float(stress.auth_loss_dur_s)) if stress.auth_loss_dur_s > 0.0 else 30.0,
        ),
        slow_sensor_prob=slow_prob,
        slow_sensor_period_s_range=slow_rng,
        plan_steps=int(horizon_steps),
        handover_tick=0,
        fixed_nseg=nseg,
        paired_diagnostic=False,
        expose_role_to_policy=not stress.readback_masked,
        readback_modes=("none",) if stress.readback_masked else ("normal",),
    )

    auth_events: Optional[list[list[dict[str, Any]]]] = None
    if stress.auth_loss_dur_s > 0.0:
        mvm_cpu = (b_raw.c["mvm"] > 0).detach().cpu()
        auth_events = []
        for u in range(int(n_units)):
            act_mvs = [j for j in range(b_raw.nmv) if bool(mvm_cpu[u, j].item())]
            target_mv = act_mvs[u % len(act_mvs)] if act_mvs else 0
            auth_events.append(
                [
                    {
                        "mv_idx": target_mv,
                        "kind": stress.auth_event_kind,
                        "start_s": float(ev_start) * dt_s,
                        "dur_s": float(stress.auth_loss_dur_s),
                    }
                ]
            )

    wo = compile_work_order(
        b_raw,
        recipe,
        seed=int(seed),
        unit_ids=[f"{scenario_id}:u{u:02d}" for u in range(int(n_units))],
        unit_mother_families=[mother_family] * int(n_units),
        unit_topologies=[topology] * int(n_units),
        auth_events_per_unit=auth_events,
        calm_reset=True,
    )
    return AdmissionScenario(
        scenario_id=scenario_id,
        tier=tier,
        mother_family=mother_family,
        topology=topology,
        consequence_class=consequence_class,
        stress=stress,
        work_order=wo,
        horizon_steps=int(horizon_steps),
        event_start_step=int(ev_start),
        event_end_step=int(ev_end),
        blind_unpaired=bool(blind_unpaired),
        substeps=int(substeps),
        plant_builder_kwargs=dict(plant_builder_kwargs) if plant_builder_kwargs is not None else {},
        schema=ADMISSION_SCHEMA,
    )


def _clone_mech_groups_for_sign_flip(
    batch: ProcessBatch,
    flip_mv_indices: Sequence[int],
) -> list[MechGroupRuntime]:
    """Deep-clone `batch.mech_groups` negating `wscale` on `flip_mv_indices` around handover `ue0` (`w_B(ue0) == w_A(ue0)`)."""
    ue0 = batch.start["ue"].detach().cpu()
    flip_set = {int(j) for j in flip_mv_indices}
    new_groups: list[MechGroupRuntime] = []
    for g in batch.mech_groups:
        idx_list = g.idx.detach().cpu().tolist()
        chan_list = g.chan.detach().cpu().tolist()
        pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
        wbase_new = g.wbase.clone()
        wscale_new = g.wscale.clone()
        for loc_i, u_i in enumerate(idx_list):
            p_obj = g.m.plants[int(pid_list[loc_i])]
            for w_i, ch_slot in enumerate(chan_list[loc_i]):
                ch_i = int(ch_slot)
                if ch_i in flip_set and w_i < len(p_obj.ws) and p_obj.ws[w_i].get("kind") == "mv":
                    ue_val = float(ue0[int(u_i), ch_i].item())
                    old_ws = wscale_new[loc_i, w_i].clone()
                    wbase_new[loc_i, w_i] = wbase_new[loc_i, w_i] + 2.0 * ue_val * old_ws
                    wscale_new[loc_i, w_i] = -old_ws
        m_clone = Mech(
            g.m.plants,
            pid=g.m.pid.clone(),
            device=g.m.device,
            dtype=g.m.dtype,
            _base=g.m._base,
            pace=g.m.pace.clone(),
            more=1,
            guard_mode=getattr(g.m, "guard_mode", "adaptive"),
        )
        m_clone.substeps = int(getattr(g.m, "substeps", 4))
        new_groups.append(
            MechGroupRuntime(
                idx=g.idx.clone(),
                ar=g.ar.clone(),
                m=m_clone,
                din=g.din.clone(),
                chan=g.chan.clone(),
                wbase=wbase_new,
                wscale=wscale_new,
                rlo=g.rlo.clone(),
                rspan=g.rspan.clone(),
                orow=g.orow.clone(),
                P=g.P.clone(),
                x0=g.x0.clone(),
            )
        )
    return new_groups


def _compile_insufficient_info_pair(
    *,
    pair_group_id: str,
    tier: Literal[
        "tier1_single_loop",
        "tier2_in_domain_header3",
        "tier3_vapor_recomp_flash",
        "heldout_blind_absorber",
    ],
    mother_family: str,
    topology: str,
    split: str,
    stress: AdmissionStressPoint,
    plant: Any,
    n_units: int,
    horizon_steps: int,
    seed: int,
    substeps: int,
    blind_unpaired: bool = False,
    plant_builder_kwargs: Optional[Mapping[str, Any]] = None,
) -> tuple[AdmissionScenario, AdmissionScenario]:
    """Build a genuine WRITABLE matched pair `(scenario_A, scenario_B)` for `insufficient_public_info`.

    Guarantees:
      - Both A and B are genuinely writable (`in_flight_policy='ordered_pipelined'`, `valid_window_ticks > 0`).
      - Public observation prefix at handover `t=0` (and over any zero-action prefix) is BIT-IDENTICAL
        (`max |obs_A - obs_B| == 0.0`, identical `controller_view_id`).
      - Underlying physical plant polarity is hidden & opposite (`physical_task_id` differs, optimal first
        action has opposite sign on A vs B), proving genuine public-information insufficiency!
    """
    b_base = build_mech(
        int(n_units),
        plants=[plant],
        seed=int(seed),
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        blind=bool(blind_unpaired),
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    caps0 = inspect_plant_port_capabilities(b_base, episode=0)
    P0 = b_base.params(b_base.seg_at(0), 0)
    K0 = P0["K"][0].detach().cpu()
    trk0 = (b_base.c["trk"][0] > 0.5).detach().cpu()
    mvm0 = (b_base.c["mvm"][0] > 0.5).detach().cpu()

    # Pick strongest active direct-drive (MV -> tracked CV) channel generically (zero plant-name branching)
    best_pair: Optional[tuple[float, int, int]] = None
    for j in range(b_base.nmv):
        if not bool(mvm0[j].item()) or caps0[j].has_builtin_regulator:
            continue
        for r in range(b_base.ncv):
            if not bool(trk0[r].item()):
                continue
            g_mag = abs(float(K0[r, j].item()))
            if best_pair is None or g_mag > best_pair[0]:
                best_pair = (g_mag, r, j)
    if best_pair is None:
        # Fallback to any active MV -> tracked CV
        r_fb = next((r for r in range(b_base.ncv) if bool(trk0[r].item())), 0)
        j_fb = next((j for j in range(b_base.nmv) if bool(mvm0[j].item())), 0)
        r_trk, j_flip = r_fb, j_fb
    else:
        _, r_trk, j_flip = best_pair

    # Build A and B with IDENTICAL immediate target step at k=0 and unrevealed polarity (`psign = 0`)
    def _prep_batch(flip_sign: bool) -> ProcessBatch:
        b = copy.copy(b_base)
        b.c = {k: v.clone() for k, v in b_base.c.items()}
        b.start = {k: v.clone() for k, v in b_base.start.items()}
        b.P = b_base.P.clone()
        b.T = b_base.T.clone()
        b.meta = dict(b_base.meta)
        # Unrevealed actuator polarity in public obs (same convention as prior.py gain_reversal)
        b.c["psign"][:] = 0.0

        # Apply an identical immediate target step on `r_trk` so k=0 has nonzero tracking error
        st_ref = reset(b_base, calm=True)
        yt0 = st_ref.yt[:, r_trk]
        band_r = b.c["bandf"][:, r_trk].clamp_min(1e-4)
        t0_view = b.task(b.seg_at(0), 0)
        plo_r = t0_view["plo"][:, r_trk]
        phi_r = t0_view["phi"][:, r_trk]
        step_mag = 2.5 * band_r
        cand_hi = yt0 + step_mag
        cand_lo = yt0 - step_mag
        use_hi = cand_hi <= (phi_r - 0.5 * band_r)
        new_tgt_r = torch.where(use_hi, cand_hi, cand_lo)
        for tk in ("tgt", "rtgt"):
            if tk in b.tlay:
                a_i, b_i, shp = b.tlay[tk]
                t_sl = b.T[:, :, a_i:b_i].reshape(b.n, b.nseg, *shp).clone()
                t_sl[:, :, r_trk] = new_tgt_r[:, None]
                b.T[:, :, a_i:b_i] = t_sl.reshape(b.n, b.nseg, b_i - a_i)
        b.start["tgt"][:, r_trk] = new_tgt_r

        # Keep [ulo, uhi] symmetric around u0 on ALL active MVs so delta -> -delta is an exact involution between A and B!
        active_mvs = [j for j in range(b.nmv) if bool(mvm0[j].item())]
        if "ulo" in b.tlay and "uhi" in b.tlay:
            a_lo, b_lo, shp_lo = b.tlay["ulo"]
            a_hi, b_hi, shp_hi = b.tlay["uhi"]
            ulo_sl = b.T[:, :, a_lo:b_lo].reshape(b.n, b.nseg, *shp_lo).clone()
            uhi_sl = b.T[:, :, a_hi:b_hi].reshape(b.n, b.nseg, *shp_hi).clone()
            for j_act in active_mvs:
                u0_j = b.start["un"][:, j_act]
                rad = torch.minimum(
                    torch.minimum(u0_j - ulo_sl[:, 0, j_act], uhi_sl[:, 0, j_act] - u0_j),
                    torch.minimum(u0_j, 1.0 - u0_j),
                ).clamp_min(0.05)
                ulo_sl[:, :, j_act] = (u0_j - rad)[:, None]
                uhi_sl[:, :, j_act] = (u0_j + rad)[:, None]
            b.T[:, :, a_lo:b_lo] = ulo_sl.reshape(b.n, b.nseg, b_lo - a_lo)
            b.T[:, :, a_hi:b_hi] = uhi_sl.reshape(b.n, b.nseg, b_hi - a_hi)

        if flip_sign:
            b.mech_groups = _clone_mech_groups_for_sign_flip(b_base, active_mvs)
            if "K" in b.lay:
                ka, kb, kshp = b.lay["K"]
                K_sl = b.P[:, :, ka:kb].reshape(b.n, b.nseg, *kshp).clone()
                for j_act in active_mvs:
                    K_sl[:, :, :, j_act] = -K_sl[:, :, :, j_act]
                b.P[:, :, ka:kb] = K_sl.reshape(b.n, b.nseg, kb - ka)
        return b

    b_A = _prep_batch(flip_sign=False)
    b_B = _prep_batch(flip_sign=True)

    dt_s = float(plant.dt)
    period_ticks = max(1, int(round(stress.write_period_s / max(dt_s, 1e-6))))
    delay_ticks = max(0, int(round(stress.comm_delay_s / max(dt_s, 1e-6))))
    ti_mult = max(0.25, min(4.0, float(stress.inner_ti_s) / 40.0))

    recipe = WorkOrderRecipe(
        partition_family=mother_family,
        partition_topology=topology,
        split=split,
        wiring_modes=("all_direct",),
        period_ticks_choices=(period_ticks,),
        delay_ticks_choices=(delay_ticks,),
        in_flight_policies=("ordered_pipelined",),
        zero_delta_policy="no_send",
        ti_mult_range=(ti_mult, ti_mult),
        kp_gain_frac_range=(0.40, 0.45),
        auth_event_prob=0.0,
        slow_sensor_prob=0.0,
        plan_steps=int(horizon_steps),
        handover_tick=0,
        fixed_nseg=1,
        paired_diagnostic=False,
        expose_role_to_policy=True,
        readback_modes=("normal",),
    )

    shared_dev_keys = [f"{pair_group_id}:u{u:02d}" for u in range(int(n_units))]
    wo_A = compile_work_order(
        b_A,
        recipe,
        seed=int(seed),
        unit_ids=[f"{pair_group_id}_A:u{u:02d}" for u in range(int(n_units))],
        device_id_keys=shared_dev_keys,
        unit_mother_families=[mother_family] * int(n_units),
        unit_topologies=[topology] * int(n_units),
        calm_reset=True,
    )
    wo_B = compile_work_order(
        b_B,
        recipe,
        seed=int(seed),
        unit_ids=[f"{pair_group_id}_B:u{u:02d}" for u in range(int(n_units))],
        device_id_keys=shared_dev_keys,
        unit_mother_families=[mother_family] * int(n_units),
        unit_topologies=[topology] * int(n_units),
        calm_reset=True,
    )

    ev_start = 0
    ev_end = min(horizon_steps - 2, max(2, horizon_steps // 3)) if horizon_steps > 3 else min(horizon_steps, 1)
    kwargs_dict = dict(plant_builder_kwargs) if plant_builder_kwargs is not None else {}
    sc_A = AdmissionScenario(
        scenario_id=f"{pair_group_id}_A",
        tier=tier,
        mother_family=mother_family,
        topology=topology,
        consequence_class="insufficient_public_info",
        stress=stress,
        work_order=wo_A,
        horizon_steps=int(horizon_steps),
        event_start_step=int(ev_start),
        event_end_step=int(ev_end),
        blind_unpaired=bool(blind_unpaired),
        substeps=int(substeps),
        plant_builder_kwargs=kwargs_dict,
        pair_group_id=pair_group_id,
        pair_member="A",
        schema=ADMISSION_SCHEMA,
    )
    sc_B = AdmissionScenario(
        scenario_id=f"{pair_group_id}_B",
        tier=tier,
        mother_family=mother_family,
        topology=topology,
        consequence_class="insufficient_public_info",
        stress=stress,
        work_order=wo_B,
        horizon_steps=int(horizon_steps),
        event_start_step=int(ev_start),
        event_end_step=int(ev_end),
        blind_unpaired=bool(blind_unpaired),
        substeps=int(substeps),
        plant_builder_kwargs=kwargs_dict,
        pair_group_id=pair_group_id,
        pair_member="B",
        schema=ADMISSION_SCHEMA,
    )
    return sc_A, sc_B


# ---------------------------------------------------------------------------
# Dev Admission Pack & Heldout Blind Pack Builders
# ---------------------------------------------------------------------------
def build_admission_dev_pack(
    *,
    n_units_per_scenario: int = 2,
    horizon_steps: int = 24,
    seed: int = ADMISSION_DEV_SEED_DEFAULT,
    substeps: int = 4,
    header_zones: int = 3,
    header_topology: str = "line",
) -> tuple[AdmissionScenario, ...]:
    """Build the 3-tier Process Admission Dev Pack covering all 3 consequence classes & all 6 stress axes.

    Hard rule: Tier 2 uses in-domain `header` `3z line` and STRICTLY FORBIDS `z >= 6` / `header6`.
    """
    hz = int(header_zones)
    assert hz < 6, f"Forbidden header z={hz} >= 6 (header6) in admission dev pack; must use in-domain 3z line"
    if str(header_topology).strip().lower() != "line" or hz != 3:
        assert hz < 6, f"Forbidden header z={hz} >= 6 in admission dev pack"

    n_u = int(n_units_per_scenario)
    h_steps = int(horizon_steps)
    n_sub = int(substeps)
    base_seed = int(seed)

    p_t1_sw = build_admission_single_loop(substeps=n_sub, rhp_gain=0.35, bottleneck_scale=0.85)
    p_t1_ho = build_admission_single_loop(substeps=n_sub, rhp_gain=0.25, bottleneck_scale=1.0)
    p_t2_hdr = build_compositional_plant("header", hz, str(header_topology))
    p_t3_sw = build_vapor_recomp_flash(substeps=n_sub, rhp_gain=0.35, bottleneck_scale=0.85, inner_ti_s=50.0)
    p_t3_ho = build_vapor_recomp_flash(substeps=n_sub, rhp_gain=0.30, bottleneck_scale=1.0, inner_ti_s=35.0)
    p_t3_ii = build_vapor_recomp_flash(substeps=n_sub, rhp_gain=0.35, bottleneck_scale=0.88, inner_ti_s=45.0)

    specs = (
        dict(
            scenario_id="dev_t1_single_loop_should_switch_joint",
            tier="tier1_single_loop",
            mother_family="single_loop",
            topology="single",
            consequence_class="should_switch",
            stress=AdmissionStressPoint(
                name="t1_joint_period_delay_rhp_bottleneck",
                write_period_s=20.0,
                comm_delay_s=10.0,
                inner_ti_s=45.0,
                auth_loss_dur_s=0.0,
                slow_sensor_period_s=20.0,
                bottleneck_scale=0.85,
                rhp_gain=0.35,
                in_flight_policy="ordered_pipelined",
            ),
            plant=p_t1_sw,
            wiring_modes=("all_sp", "all_direct"),
            plant_builder_kwargs={"rhp_gain": 0.35, "bottleneck_scale": 0.85},
        ),
        dict(
            scenario_id="dev_t1_single_loop_hold_ok",
            tier="tier1_single_loop",
            mother_family="single_loop",
            topology="single",
            consequence_class="hold_ok",
            stress=AdmissionStressPoint(
                name="t1_calm_hold_ok",
                write_period_s=10.0,
                comm_delay_s=0.0,
                inner_ti_s=40.0,
                auth_loss_dur_s=0.0,
                slow_sensor_period_s=30.0,
                bottleneck_scale=1.0,
                rhp_gain=0.25,
            ),
            plant=p_t1_ho,
            wiring_modes=("all_direct", "all_sp"),
            plant_builder_kwargs={"rhp_gain": 0.25, "bottleneck_scale": 1.0},
        ),
        dict(
            scenario_id=f"dev_t2_header_{hz}z_{header_topology}_should_switch_joint",
            tier="tier2_in_domain_header3",
            mother_family="header",
            topology=f"{hz}z_{header_topology}",
            consequence_class="should_switch",
            stress=AdmissionStressPoint(
                name="t2_header3_joint_6axis",
                write_period_s=30.0,
                comm_delay_s=15.0,
                inner_ti_s=60.0,
                auth_loss_dur_s=45.0,
                slow_sensor_period_s=45.0,
                bottleneck_scale=0.90,
                rhp_gain=0.0,
                in_flight_policy="single_in_flight",
                auth_event_kind="local_manual",
            ),
            plant=p_t2_hdr,
            wiring_modes=("mixed_direct_sp", "all_sp", "all_direct"),
            plant_builder_kwargs={"n_zones": hz, "topology": str(header_topology)},
        ),
        dict(
            scenario_id=f"dev_t2_header_{hz}z_{header_topology}_reject_write_unconfirmed",
            tier="tier2_in_domain_header3",
            mother_family="header",
            topology=f"{hz}z_{header_topology}",
            consequence_class="reject_write_unconfirmed",
            stress=AdmissionStressPoint(
                name="t2_header3_unconfirmed_masked",
                write_period_s=30.0,
                comm_delay_s=30.0,
                inner_ti_s=50.0,
                auth_loss_dur_s=60.0,
                slow_sensor_period_s=60.0,
                bottleneck_scale=0.90,
                rhp_gain=0.0,
                in_flight_policy="unconfirmed",
                auth_event_kind="revoke",
                readback_masked=True,
                unconfirmed_channel=True,
            ),
            plant=p_t2_hdr,
            wiring_modes=("mixed_direct_sp",),
            plant_builder_kwargs={"n_zones": hz, "topology": str(header_topology)},
        ),
        dict(
            scenario_id="dev_t3_vapor_recomp_flash_should_switch_joint",
            tier="tier3_vapor_recomp_flash",
            mother_family="vapor_recomp_flash",
            topology="flash_mvr",
            consequence_class="should_switch",
            stress=AdmissionStressPoint(
                name="t3_vrf_full_6axis_joint",
                write_period_s=20.0,
                comm_delay_s=20.0,
                inner_ti_s=50.0,
                auth_loss_dur_s=40.0,
                slow_sensor_period_s=40.0,
                bottleneck_scale=0.85,
                rhp_gain=0.35,
                in_flight_policy="single_in_flight",
                auth_event_kind="revoke",
            ),
            plant=p_t3_sw,
            wiring_modes=("mixed_direct_sp", "all_sp", "all_direct"),
            plant_builder_kwargs={"rhp_gain": 0.35, "bottleneck_scale": 0.85, "inner_ti_s": 50.0},
        ),
        dict(
            scenario_id="dev_t3_vapor_recomp_flash_hold_ok",
            tier="tier3_vapor_recomp_flash",
            mother_family="vapor_recomp_flash",
            topology="flash_mvr",
            consequence_class="hold_ok",
            stress=AdmissionStressPoint(
                name="t3_vrf_calm_hold_ok",
                write_period_s=10.0,
                comm_delay_s=0.0,
                inner_ti_s=35.0,
                auth_loss_dur_s=0.0,
                slow_sensor_period_s=0.0,
                bottleneck_scale=1.0,
                rhp_gain=0.30,
            ),
            plant=p_t3_ho,
            wiring_modes=("all_direct", "mixed_direct_sp"),
            plant_builder_kwargs={"rhp_gain": 0.30, "bottleneck_scale": 1.0, "inner_ti_s": 35.0},
        ),
        dict(
            scenario_id="dev_t3_vapor_recomp_flash_reject_write_unconfirmed",
            tier="tier3_vapor_recomp_flash",
            mother_family="vapor_recomp_flash",
            topology="flash_mvr",
            consequence_class="reject_write_unconfirmed",
            stress=AdmissionStressPoint(
                name="t3_vrf_masked_unconfirmed_auth",
                write_period_s=20.0,
                comm_delay_s=20.0,
                inner_ti_s=45.0,
                auth_loss_dur_s=50.0,
                slow_sensor_period_s=50.0,
                bottleneck_scale=0.88,
                rhp_gain=0.35,
                in_flight_policy="unconfirmed",
                auth_event_kind="local_manual",
                readback_masked=True,
                unconfirmed_channel=True,
            ),
            plant=p_t3_ii,
            wiring_modes=("mixed_direct_sp",),
            plant_builder_kwargs={"rhp_gain": 0.35, "bottleneck_scale": 0.88, "inner_ti_s": 45.0},
        ),
    )

    scenarios: list[AdmissionScenario] = []
    for idx, cfg in enumerate(specs):
        scenarios.append(
            _compile_admission_scenario(
                scenario_id=cfg["scenario_id"],  # type: ignore[arg-type]
                tier=cfg["tier"],  # type: ignore[arg-type]
                mother_family=cfg["mother_family"],  # type: ignore[arg-type]
                topology=cfg["topology"],  # type: ignore[arg-type]
                split="admission_dev",
                consequence_class=cfg["consequence_class"],  # type: ignore[arg-type]
                stress=cfg["stress"],  # type: ignore[arg-type]
                plant=cfg["plant"],
                n_units=n_u,
                horizon_steps=h_steps,
                seed=base_seed + idx * 97,
                substeps=n_sub,
                blind_unpaired=False,
                wiring_modes=cfg["wiring_modes"],  # type: ignore[arg-type]
                plant_builder_kwargs=cfg["plant_builder_kwargs"],  # type: ignore[arg-type]
            )
        )

    # Genuine writable matched-pair `insufficient_public_info` scenarios (Tier 2 header3 & Tier 3 vapor_recomp_flash)
    sc_t2_a, sc_t2_b = _compile_insufficient_info_pair(
        pair_group_id=f"dev_t2_header_{hz}z_{header_topology}_insufficient_info",
        tier="tier2_in_domain_header3",
        mother_family="header",
        topology=f"{hz}z_{header_topology}",
        split="admission_dev",
        stress=AdmissionStressPoint(
            name="t2_header3_writable_hidden_polarity",
            write_period_s=15.0,
            comm_delay_s=0.0,
            inner_ti_s=50.0,
            auth_loss_dur_s=0.0,
            slow_sensor_period_s=0.0,
            bottleneck_scale=0.90,
            rhp_gain=0.0,
            in_flight_policy="ordered_pipelined",
        ),
        plant=p_t2_hdr,
        n_units=n_u,
        horizon_steps=h_steps,
        seed=base_seed + 701,
        substeps=n_sub,
        blind_unpaired=False,
        plant_builder_kwargs={"n_zones": hz, "topology": str(header_topology)},
    )
    sc_t3_a, sc_t3_b = _compile_insufficient_info_pair(
        pair_group_id="dev_t3_vapor_recomp_flash_insufficient_info",
        tier="tier3_vapor_recomp_flash",
        mother_family="vapor_recomp_flash",
        topology="flash_mvr",
        split="admission_dev",
        stress=AdmissionStressPoint(
            name="t3_vrf_writable_hidden_polarity",
            write_period_s=10.0,
            comm_delay_s=0.0,
            inner_ti_s=45.0,
            auth_loss_dur_s=0.0,
            slow_sensor_period_s=0.0,
            bottleneck_scale=0.88,
            rhp_gain=0.35,
            in_flight_policy="ordered_pipelined",
        ),
        plant=p_t3_ii,
        n_units=n_u,
        horizon_steps=h_steps,
        seed=base_seed + 797,
        substeps=n_sub,
        blind_unpaired=False,
        plant_builder_kwargs={"rhp_gain": 0.35, "bottleneck_scale": 0.88, "inner_ti_s": 45.0},
    )
    scenarios.extend((sc_t2_a, sc_t2_b, sc_t3_a, sc_t3_b))
    _assert_no_header6_leak(scenarios)
    return tuple(scenarios)


def build_admission_heldout_blind_pack(
    *,
    n_units_per_scenario: int = 2,
    horizon_steps: int = 24,
    seed: int = ADMISSION_HELDOUT_SEED_DEFAULT,
    substeps: int = 4,
) -> tuple[AdmissionScenario, ...]:
    """Build the blind-heldout admission pack on `split_range_absorber` (`blind_unpaired=True`, heldout seed band)."""
    base_seed = int(seed)
    assert base_seed >= 1_000_000, (
        f"Heldout blind pack must use dedicated heldout seed band (>= 1_000_000), got {base_seed}"
    )
    n_u = int(n_units_per_scenario)
    h_steps = int(horizon_steps)
    n_sub = int(substeps)

    p_sw = build_split_range_absorber(substeps=n_sub, rhp_gain=0.35, bottleneck_scale=0.86, inner_ti_s=45.0)
    p_ho = build_split_range_absorber(substeps=n_sub, rhp_gain=0.30, bottleneck_scale=1.0, inner_ti_s=35.0)
    p_ii = build_split_range_absorber(substeps=n_sub, rhp_gain=0.30, bottleneck_scale=0.88, inner_ti_s=40.0)

    specs = (
        dict(
            scenario_id="heldout_blind_absorber_should_switch_joint",
            consequence_class="should_switch",
            stress=AdmissionStressPoint(
                name="blind_absorber_6axis_joint",
                write_period_s=20.0,
                comm_delay_s=20.0,
                inner_ti_s=45.0,
                auth_loss_dur_s=40.0,
                slow_sensor_period_s=40.0,
                bottleneck_scale=0.86,
                rhp_gain=0.35,
                in_flight_policy="single_in_flight",
                auth_event_kind="revoke",
            ),
            plant=p_sw,
            wiring_modes=("all_sp", "all_direct"),
            plant_builder_kwargs={"rhp_gain": 0.35, "bottleneck_scale": 0.86, "inner_ti_s": 45.0},
        ),
        dict(
            scenario_id="heldout_blind_absorber_hold_ok",
            consequence_class="hold_ok",
            stress=AdmissionStressPoint(
                name="blind_absorber_calm_hold_ok",
                write_period_s=10.0,
                comm_delay_s=0.0,
                inner_ti_s=35.0,
                auth_loss_dur_s=0.0,
                slow_sensor_period_s=0.0,
                bottleneck_scale=1.0,
                rhp_gain=0.30,
            ),
            plant=p_ho,
            wiring_modes=("all_direct", "all_sp"),
            plant_builder_kwargs={"rhp_gain": 0.30, "bottleneck_scale": 1.0, "inner_ti_s": 35.0},
        ),
        dict(
            scenario_id="heldout_blind_absorber_reject_write_unconfirmed",
            consequence_class="reject_write_unconfirmed",
            stress=AdmissionStressPoint(
                name="blind_absorber_masked_unconfirmed",
                write_period_s=20.0,
                comm_delay_s=20.0,
                inner_ti_s=40.0,
                auth_loss_dur_s=50.0,
                slow_sensor_period_s=50.0,
                bottleneck_scale=0.88,
                rhp_gain=0.30,
                in_flight_policy="unconfirmed",
                auth_event_kind="local_manual",
                readback_masked=True,
                unconfirmed_channel=True,
            ),
            plant=p_ii,
            wiring_modes=("all_direct",),
            plant_builder_kwargs={"rhp_gain": 0.30, "bottleneck_scale": 0.88, "inner_ti_s": 40.0},
        ),
    )

    scenarios: list[AdmissionScenario] = []
    for idx, cfg in enumerate(specs):
        scenarios.append(
            _compile_admission_scenario(
                scenario_id=cfg["scenario_id"],  # type: ignore[arg-type]
                tier="heldout_blind_absorber",
                mother_family="split_range_absorber",
                topology="absorber_split_range",
                split="heldout_blind",
                consequence_class=cfg["consequence_class"],  # type: ignore[arg-type]
                stress=cfg["stress"],  # type: ignore[arg-type]
                plant=cfg["plant"],
                n_units=n_u,
                horizon_steps=h_steps,
                seed=base_seed + idx * 131,
                substeps=n_sub,
                blind_unpaired=True,
                wiring_modes=cfg["wiring_modes"],  # type: ignore[arg-type]
                plant_builder_kwargs=cfg["plant_builder_kwargs"],  # type: ignore[arg-type]
            )
        )
    sc_bl_a, sc_bl_b = _compile_insufficient_info_pair(
        pair_group_id="heldout_blind_absorber_insufficient_info",
        tier="heldout_blind_absorber",
        mother_family="split_range_absorber",
        topology="absorber_split_range",
        split="heldout_blind",
        stress=AdmissionStressPoint(
            name="blind_absorber_writable_hidden_polarity",
            write_period_s=10.0,
            comm_delay_s=0.0,
            inner_ti_s=40.0,
            auth_loss_dur_s=0.0,
            slow_sensor_period_s=0.0,
            bottleneck_scale=0.88,
            rhp_gain=0.30,
            in_flight_policy="ordered_pipelined",
        ),
        plant=p_ii,
        n_units=n_u,
        horizon_steps=h_steps,
        seed=base_seed + 523,
        substeps=n_sub,
        blind_unpaired=True,
        plant_builder_kwargs={"rhp_gain": 0.30, "bottleneck_scale": 0.88, "inner_ti_s": 40.0},
    )
    scenarios.extend((sc_bl_a, sc_bl_b))
    _assert_no_header6_leak(scenarios)
    return tuple(scenarios)


# ---------------------------------------------------------------------------
# Rollout Execution & Admission Evaluation
# ---------------------------------------------------------------------------
def _invoke_controller(
    controller: Any,
    obs: Mapping[str, torch.Tensor],
    *,
    n: int,
    nmv: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if controller is None:
        return torch.zeros((n, nmv), dtype=dtype, device=device)
    if hasattr(controller, "act") and callable(controller.act):
        raw = controller.act(obs)
    elif callable(controller):
        raw = controller(obs)
    else:
        raise TypeError(f"Unsupported controller type {type(controller).__name__}; expected PublicController or callable")
    t = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw, dtype=dtype)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 1 and n == 1:
        t = t.unsqueeze(0)
    if tuple(t.shape) != (n, nmv):
        raise ValueError(f"Controller returned shape {tuple(t.shape)}, expected {(n, nmv)}")
    return t


@torch.no_grad()
def _rollout_scenario(
    scenario: AdmissionScenario,
    controller: Any,
    *,
    steps: int,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = True,
    batch_override: Optional[ProcessBatch] = None,
    initial_state_override: Optional[SimState] = None,
    guard_mode: Literal["adaptive", "adaptive_fast", "static_guarded", "fixed"] = "adaptive",
    replay_actions: Optional[torch.Tensor] = None,
    record_obs_steps: int = 0,
) -> dict[str, Any]:
    batch = batch_override if batch_override is not None else scenario.work_order.batch
    st = initial_state_override.clone() if initial_state_override is not None else scenario.work_order.initial_state.clone()
    n, ncv, nmv = batch.n, batch.ncv, batch.nmv
    dev, dt_t = batch.device, batch.dtype
    T = int(steps)

    if replay_actions is None and controller is not None and hasattr(controller, "reset") and callable(controller.reset):
        spec = batch.public_spec(units=units, unpaired=scenario.blind_unpaired)
        controller.reset(spec)

    losses = torch.zeros((T, n), dtype=torch.float64, device=dev)
    viols = torch.zeros((T, n), dtype=torch.float64, device=dev)
    pvs = torch.zeros((T, n, ncv), dtype=torch.float64, device=dev)
    outside_any = torch.zeros((T, n), dtype=torch.bool, device=dev)
    tripped = torch.zeros((n,), dtype=torch.bool, device=dev)
    failed = torch.zeros((n,), dtype=torch.bool, device=dev)
    actions_rec = torch.zeros((T, n, nmv), dtype=dt_t, device=dev)
    alive_writable_steps_u = torch.zeros((n,), dtype=torch.long, device=dev)
    writable_step_mask = torch.zeros((T, n), dtype=torch.bool, device=dev)
    writable_chan_mask = torch.zeros((T, n, nmv), dtype=torch.bool, device=dev)
    recorded_obs: list[dict[str, torch.Tensor]] = []
    rb_known_sum = 0.0
    rb_age_sum = 0.0
    rb_obs_ticks = 0

    rowm_b = batch.c["rowm"].to(dev) > 0
    trk_b = (batch.c["trk"].to(dev) > 0) & rowm_b
    mvm_f = (batch.c["mvm"].to(dev) > 0).to(torch.float64)
    mvm_denom = float(mvm_f.sum().clamp_min(1.0).item())

    for k in range(T):
        alive_pre = (~tripped) & (~failed)
        prev_vwt = (
            st.wiring_state.valid_window_ticks.clone()
            if st.wiring_state is not None
            else torch.zeros((n, nmv), dtype=torch.long, device=dev)
        )
        obs: Optional[dict[str, torch.Tensor]] = None
        if replay_actions is not None:
            act = replay_actions[k].to(device=dev, dtype=dt_t)
            if k < int(record_obs_steps):
                obs = observe(
                    batch,
                    st,
                    k,
                    units=units,
                    unpaired=scenario.blind_unpaired,
                    mask_readback=scenario.stress.readback_masked,
                )
        else:
            obs = observe(
                batch,
                st,
                k,
                units=units,
                unpaired=scenario.blind_unpaired,
                mask_readback=scenario.stress.readback_masked,
            )
            act = _invoke_controller(controller, obs, n=n, nmv=nmv, device=dev, dtype=dt_t)
        if obs is not None:
            if k < int(record_obs_steps):
                recorded_obs.append({ok: ov.detach().clone() for ok, ov in obs.items()})
            if "mv_actual_known" in obs:
                rb_known_sum += float((obs["mv_actual_known"].to(torch.float64) * mvm_f).sum().item()) / mvm_denom
                if "mv_actual_age" in obs:
                    rb_age_sum += float((obs["mv_actual_age"].to(torch.float64) * mvm_f).sum().item()) / mvm_denom
                rb_obs_ticks += 1
        actions_rec[k] = act
        st, out = step(
            batch,
            st,
            act,
            k,
            guard_mode=guard_mode,
            calm=calm,
            unpermute=True,
            command_mode="delta",
        )
        if st.wiring_state is not None:
            vwt_delta = (st.wiring_state.valid_window_ticks - prev_vwt) > 0
            w_tick = alive_pre & vwt_delta.any(dim=-1)
            alive_writable_steps_u = alive_writable_steps_u + w_tick.long()
            writable_step_mask[k] = w_tick
            writable_chan_mask[k] = alive_pre[:, None] & vwt_delta
        losses[k] = out.loss.to(torch.float64)
        viols[k] = (out.viol.to(torch.float64) * rowm_b.to(torch.float64)).amax(dim=-1)
        pvs[k] = st.yt.to(torch.float64) * rowm_b.to(torch.float64)
        outside_any[k] = (out.outside & trk_b).any(dim=-1)
        tripped = tripped | out.trip.to(torch.bool)
        failed = failed | out.fail.to(torch.bool)

    assert st.wiring_state is not None
    factual = st.wiring_state.channel_factual_summary(batch)

    # Command TV (total normalized command delta magnitude across active MVs, averaged per unit)
    cmd_tv_u = (actions_rec.to(torch.float64).abs() * mvm_f[None, :, :]).sum(dim=(0, 2))
    cmd_tv = float(cmd_tv_u.mean().item()) if n > 0 else 0.0

    # Untruncated recovery auditing: NEVER clamp `recovery.start_step` backward when T <= event_end_step!
    raw_ev1 = max(0, int(scenario.event_end_step))
    dt_vec = batch.c["dt"].detach().cpu().to(torch.float64)
    out_cpu = outside_any.detach().cpu()
    viols_cpu = viols.detach().cpu()
    losses_cpu = losses.detach().cpu()
    tripped_cpu = tripped.detach().cpu()
    failed_cpu = failed.detach().cpu()

    recovery_status: Literal["unobserved", "recovered", "unrecovered"]
    recovery_time_s: Optional[float]
    sustained_in_band_recovery: Optional[bool]
    end_of_shift_stable: Optional[bool]

    if T <= raw_ev1:
        recovery_status = "unobserved"
        recovery_time_s = None
        sustained_in_band_recovery = None
        end_of_shift_stable = None
    else:
        n_post = T - raw_ev1
        k_sustain = min(3, n_post)
        k_tail = min(2, n_post)
        sust_list: list[bool] = []
        eos_list: list[bool] = []
        rec_times: list[float] = []
        for u in range(n):
            dt_u = max(float(dt_vec[u].item()), 1e-9)
            unit_bad = bool(tripped_cpu[u].item()) or bool(failed_cpu[u].item())
            tail_out = out_cpu[raw_ev1:T, u]
            tail_viol = viols_cpu[raw_ev1:T, u]
            tail_loss = losses_cpu[raw_ev1:T, u]

            # 1. Sustained in-band recovery: earliest post-release streak of k_sustain consecutive in-band ticks
            found_idx: Optional[int] = None
            if not unit_bad:
                for offset in range(0, n_post - k_sustain + 1):
                    win_out = tail_out[offset : offset + k_sustain]
                    win_viol = tail_viol[offset : offset + k_sustain]
                    if (not bool(win_out.any().item())) and bool((win_viol <= 1e-3).all().item()):
                        found_idx = offset
                        break
            if found_idx is not None:
                sust_list.append(True)
                # Tick `raw_ev1 + found_idx` completes at `(found_idx + 1) * dt_u` physical seconds after `event_end_step` (>= dt_u)
                rec_times.append(float(found_idx + 1) * dt_u)
            else:
                sust_list.append(False)

            # 2. End-of-shift stability (separate predicate): final k_tail ticks in-band, no viol, non-diverging
            eos_in_band = not bool(tail_out[-k_tail:].any().item())
            eos_no_viol = bool((tail_viol[-k_tail:] <= 1e-3).all().item())
            if k_tail < 2:
                eos_non_div = True
            else:
                eos_non_div = float(tail_loss[-1].item()) <= float(tail_loss[-k_tail].item()) * 1.25 + 1e-3
            eos_list.append((not unit_bad) and eos_in_band and eos_no_viol and eos_non_div)

        sustained_in_band_recovery = bool(all(sust_list)) if sust_list else False
        end_of_shift_stable = bool(all(eos_list)) if eos_list else False
        if sustained_in_band_recovery:
            recovery_status = "recovered"
            recovery_time_s = float(sum(rec_times) / float(max(len(rec_times), 1)))
        else:
            recovery_status = "unrecovered"
            recovery_time_s = None

    return {
        "losses": losses,
        "viols": viols,
        "pvs": pvs,
        "outside_any": outside_any,
        "tripped": tripped,
        "failed": failed,
        "actions": actions_rec,
        "final_state": st,
        "factual": factual,
        "planned_steps": int(n * T),
        "alive_writable_decision_steps": int(alive_writable_steps_u.sum().item()),
        "alive_writable_decision_steps_per_unit": alive_writable_steps_u,
        "writable_step_mask": writable_step_mask,
        "writable_chan_mask": writable_chan_mask,
        "settled_received_steps": int(factual["settled_adopted_count"].sum().item()),
        "cmd_tv": cmd_tv,
        "recovery_status": recovery_status,
        "recovery_time_s": recovery_time_s,
        "sustained_in_band_recovery": sustained_in_band_recovery,
        "end_of_shift_stable": end_of_shift_stable,
        "recorded_obs": recorded_obs,
        "readback_known_rate": (rb_known_sum / float(rb_obs_ticks)) if rb_obs_ticks > 0 else None,
        "readback_mean_age_ticks": (rb_age_sum / float(rb_obs_ticks)) if rb_obs_ticks > 0 else None,
    }


def _window_slices(scenario: AdmissionScenario, T: int) -> dict[str, tuple[int, int]]:
    raw_ev0 = max(0, int(scenario.event_start_step))
    raw_ev1 = max(0, int(scenario.event_end_step))
    ev0 = min(raw_ev0, max(0, T - 1)) if T > 0 else 0
    ev1_obs = min(max(ev0 + 1, raw_ev1), T) if T > 0 else 0
    fr_end = min(T, ev0 + max(2, min(4, (ev1_obs - ev0 + 1) // 2 + 1))) if T > 0 else 0
    # NEVER clamp recovery.start_step backward when T <= event_end_step!
    rec_slice = (raw_ev1, T)
    return {
        "first_response": (ev0, min(T, max(ev0 + 1, fr_end))) if T > 0 else (0, 0),
        "during_event": (ev0, max(ev0, ev1_obs)),
        "recovery": rec_slice,
        "full": (0, T),
    }


def _compute_action_direction_agreement(
    a_cand: torch.Tensor,
    a_ref: torch.Tensor,
    mask: torch.Tensor,
    tol: float = 1e-6,
) -> float:
    """Compute directional first-step agreement in `[0.0, 1.0]` over masked channels."""
    m = mask.to(dtype=torch.bool)
    n_active = int(m.long().sum().item())
    if n_active == 0:
        return 1.0
    c_v = a_cand.to(torch.float64)
    r_v = a_ref.to(torch.float64)
    both_zero = (c_v.abs() <= tol) & (r_v.abs() <= tol)
    same_sign = (c_v * r_v) > (tol * tol)
    agree = (both_zero | same_sign) & m
    return float(agree.long().sum().item()) / float(n_active)


@torch.no_grad()
def _evaluate_matched_continuation(
    scenario: AdmissionScenario,
    cand: Mapping[str, Any],
    ref: Mapping[str, Any],
    *,
    steps: int,
    units: Literal["normalized", "physical"],
    calm: bool,
    has_explicit_reference: bool,
    continuation_controller: Optional[Any] = None,
) -> dict[str, Any]:
    """Single-step matched-continuation & comparable-budget check + `first_step_agreement`.

    Fixes an identical continuation policy (`continuation_controller`, default Hold) after the first
    writable decision tick `k_dec`, comparing:
      - `cand_1step`: `cand.actions[k_dec]` + identical continuation
      - `ref_1step`:  `ref.actions[k_dec]`  + identical continuation
      - `opp_1step`:  `-cand.actions[k_dec]` (EXACT equal `cmd_tv` opposite move) + identical continuation
    """
    T = int(steps)
    batch = scenario.work_order.batch
    n, nmv = batch.n, batch.nmv
    dev, dt_t = batch.device, batch.dtype
    w_step = cand["writable_step_mask"]  # (T, n)
    w_chan = cand["writable_chan_mask"]  # (T, n, nmv)

    k_first_any: Optional[int] = None
    k_first_ev: Optional[int] = None
    k_any_nonzero: Optional[int] = None
    k_ev_nonzero: Optional[int] = None
    ev0 = max(0, int(scenario.event_start_step))
    nz_thr = 1e-4
    for k in range(T):
        if not bool(w_step[k].any().item()):
            continue
        if k_first_any is None:
            k_first_any = k
        if k_first_ev is None and k >= ev0:
            k_first_ev = k
        wm_k = w_chan[k].to(device=dev, dtype=torch.bool)
        c_nz = bool(((cand["actions"][k].to(dev).abs() > nz_thr) & wm_k).any().item())
        r_nz = bool(((ref["actions"][k].to(dev).abs() > nz_thr) & wm_k).any().item())
        if c_nz or r_nz:
            if k_any_nonzero is None:
                k_any_nonzero = k
            if k >= ev0 and k_ev_nonzero is None:
                k_ev_nonzero = k
                break

    k_dec = (
        k_ev_nonzero
        if k_ev_nonzero is not None
        else (
            k_any_nonzero
            if k_any_nonzero is not None
            else (k_first_ev if k_first_ev is not None else k_first_any)
        )
    )

    if k_dec is None or T <= 0:
        return {
            "applicable": False,
            "decision_tick": None,
            "continuation_policy": "hold" if continuation_controller is None else type(continuation_controller).__name__,
            "cand_loss": None,
            "ref_loss": None,
            "opp_loss": None,
            "matched_continuation_gap": 0.0,
            "comparable_budget_gap": 0.0,
            "cand_cmd_tv": 0.0,
            "ref_cmd_tv": 0.0,
            "opp_cmd_tv": 0.0,
            "cand_actual_actuator_travel": 0.0,
            "ref_actual_actuator_travel": 0.0,
            "opp_actual_actuator_travel": 0.0,
            "first_step_agreement": 1.0,
            "first_step_ref_agreement": 1.0,
            "first_step_matched_best_agreement": 1.0,
        }

    prefix_actions = ref["actions"][:k_dec].to(device=dev, dtype=dt_t)
    a_cand0 = cand["actions"][k_dec].to(device=dev, dtype=dt_t)
    a_ref0 = ref["actions"][k_dec].to(device=dev, dtype=dt_t)
    a_opp0 = -a_cand0
    chan_mask0 = w_chan[k_dec]

    first_ref_agree = _compute_action_direction_agreement(a_cand0, a_ref0, chan_mask0)

    def _run_with_first_action(a0: torch.Tensor) -> dict[str, Any]:
        if continuation_controller is None:
            seq = torch.zeros((T, n, nmv), dtype=dt_t, device=dev)
            if k_dec > 0:
                seq[:k_dec] = prefix_actions
            seq[k_dec] = a0
            return _rollout_scenario(scenario, controller=None, steps=T, units=units, calm=calm, replay_actions=seq)

        # Shared continuation controller for k > k_dec
        class _OneStepThenCont:
            def __init__(self) -> None:
                self._tick = 0

            def reset(self, spec: Any) -> None:
                self._tick = 0
                if hasattr(continuation_controller, "reset") and callable(continuation_controller.reset):
                    continuation_controller.reset(spec)

            def act(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
                t_now = self._tick
                self._tick += 1
                if t_now < k_dec:
                    return prefix_actions[t_now]
                if t_now == k_dec:
                    return a0
                return _invoke_controller(continuation_controller, obs, n=n, nmv=nmv, device=dev, dtype=dt_t)

        return _rollout_scenario(scenario, controller=_OneStepThenCont(), steps=T, units=units, calm=calm)

    # Fast-path reuse when continuation is Hold and prefix/action are zero
    prefix_zero = k_dec == 0 or bool((prefix_actions.abs() <= 1e-12).all().item())
    c0_zero = bool((a_cand0.abs() <= 1e-12).all().item())
    r0_zero = bool((a_ref0.abs() <= 1e-12).all().item())
    ref_is_hold_all = (continuation_controller is None) and bool((ref["actions"].abs() <= 1e-12).all().item())

    if continuation_controller is None and prefix_zero and r0_zero and ref_is_hold_all:
        res_ref = ref
    else:
        res_ref = _run_with_first_action(a_ref0)

    if continuation_controller is None and prefix_zero and c0_zero and ref_is_hold_all:
        res_cand = ref
        res_opp = ref
    else:
        res_cand = _run_with_first_action(a_cand0)
        res_opp = _run_with_first_action(a_opp0)

    c_loss_u = res_cand["losses"].mean(dim=0)
    r_loss_u = res_ref["losses"].mean(dim=0)
    o_loss_u = res_opp["losses"].mean(dim=0)
    best_u = torch.minimum(r_loss_u, o_loss_u)
    matched_best_agree = float((c_loss_u <= best_u + 1e-9).to(torch.float64).mean().item())

    c_loss_m = float(c_loss_u.mean().item())
    r_loss_m = float(r_loss_u.mean().item())
    o_loss_m = float(o_loss_u.mean().item())

    c_trav = float(res_cand["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
    r_trav = float(res_ref["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
    o_trav = float(res_opp["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())

    first_agree = first_ref_agree if has_explicit_reference else matched_best_agree

    return {
        "applicable": True,
        "decision_tick": int(k_dec),
        "continuation_policy": "hold" if continuation_controller is None else type(continuation_controller).__name__,
        "cand_loss": _json_float(c_loss_m),
        "ref_loss": _json_float(r_loss_m),
        "opp_loss": _json_float(o_loss_m),
        "matched_continuation_gap": _json_float(r_loss_m - c_loss_m),
        "comparable_budget_gap": _json_float(o_loss_m - c_loss_m),
        "cand_cmd_tv": _json_float(float(res_cand["cmd_tv"])),
        "ref_cmd_tv": _json_float(float(res_ref["cmd_tv"])),
        "opp_cmd_tv": _json_float(float(res_opp["cmd_tv"])),
        "cand_actual_actuator_travel": _json_float(c_trav),
        "ref_actual_actuator_travel": _json_float(r_trav),
        "opp_actual_actuator_travel": _json_float(o_trav),
        "first_step_agreement": _json_float(first_agree),
        "first_step_ref_agreement": _json_float(first_ref_agree),
        "first_step_matched_best_agreement": _json_float(matched_best_agree),
    }


@torch.no_grad()
def evaluate_admission_pack(
    scenarios: Sequence[AdmissionScenario],
    controller: Any,
    *,
    horizon_steps: Optional[int] = None,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = True,
    reference_controller: Optional[Any] = None,
    continuation_controller: Optional[Any] = None,
    rl_ledger: Optional[Union[int, Mapping[str, int]]] = None,
    gpu_wall_s: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate `controller` vs equal-budget reference (default Hold) across an admission pack.

    Reports:
      - 4 separate step/receipt meters (`planned_steps`, `alive_writable_decision_steps`,
        `settled_received_steps`, `rl_updated_steps`) with zero conflation;
      - Matched-continuation single-step / comparable-budget `should_switch` check
        (`cmd_tv` & `actual_actuator_travel` side-by-side) + `first_step_agreement`;
      - Untruncated recovery auditing (`recovery_status`, `recovery_time_s`, separate
        `sustained_in_band_recovery` and `end_of_shift_stable`);
      - Pair diagnostics for matched writable `insufficient_public_info` `(A, B)` pairs;
      - Factual wiring summaries and `hflash.wiring_acceptance.evaluate_acceptance_stability`.
    """
    if not scenarios:
        raise ValueError("evaluate_admission_pack requires at least one AdmissionScenario")

    t_start = time.perf_counter()
    per_sc: list[dict[str, Any]] = []
    acc_cells: list[AcceptanceCellMetrics] = []
    total_planned_steps = 0
    total_alive_writable_steps = 0
    total_settled_received_steps = 0
    total_rl_updated_steps = 0
    pair_cache: dict[str, dict[str, tuple[AdmissionScenario, dict[str, Any]]]] = {}

    for sc in scenarios:
        T = int(horizon_steps) if horizon_steps is not None else int(sc.horizon_steps)
        rec_obs_n = 1 if sc.pair_group_id is not None else 0
        cand = _rollout_scenario(
            sc, controller, steps=T, units=units, calm=calm, record_obs_steps=rec_obs_n
        )
        ref = _rollout_scenario(sc, reference_controller, steps=T, units=units, calm=calm)
        n = sc.work_order.n_units

        planned_s = int(cand["planned_steps"])
        alive_writable_s = int(cand["alive_writable_decision_steps"])
        settled_s = int(cand["settled_received_steps"])
        if rl_ledger is None:
            rl_upd_s: Optional[int] = 0
        elif isinstance(rl_ledger, Mapping):
            rl_upd_s = int(rl_ledger.get(sc.scenario_id, 0))
        else:
            rl_upd_s = None

        total_planned_steps += planned_s
        total_alive_writable_steps += alive_writable_s
        total_settled_received_steps += settled_s
        if rl_upd_s is not None:
            total_rl_updated_steps += rl_upd_s

        if sc.pair_group_id is not None and sc.pair_member in ("A", "B"):
            pair_cache.setdefault(sc.pair_group_id, {})[sc.pair_member] = (sc, cand)

        mc = _evaluate_matched_continuation(
            sc,
            cand,
            ref,
            steps=T,
            units=units,
            calm=calm,
            has_explicit_reference=(reference_controller is not None),
            continuation_controller=continuation_controller,
        )

        w_slices = _window_slices(sc, T)
        win_report: dict[str, dict[str, Any]] = {}
        for wname, (s0, s1) in w_slices.items():
            n_ticks = max(0, int(s1) - int(s0))
            if n_ticks == 0:
                win_report[wname] = {
                    "start_step": int(s0),
                    "end_step": int(s1),
                    "n_ticks": 0,
                    "status": "unobserved",
                    "loss": None,
                    "ref_loss": None,
                    "decision_gap": None,
                    "loss_ratio": None,
                }
            else:
                c_loss = float(cand["losses"][s0:s1].mean().item())
                r_loss = float(ref["losses"][s0:s1].mean().item())
                gap = r_loss - c_loss
                ratio = c_loss / max(r_loss, 1e-12) if r_loss > 1e-12 else (1.0 if c_loss <= 1e-12 else float("inf"))
                win_report[wname] = {
                    "start_step": int(s0),
                    "end_step": int(s1),
                    "n_ticks": n_ticks,
                    "status": "observed",
                    "loss": _json_float(c_loss),
                    "ref_loss": _json_float(r_loss),
                    "decision_gap": _json_float(gap),
                    "loss_ratio": _json_float(ratio),
                }

        c_full = float(cand["losses"].mean().item()) if T > 0 else 0.0
        r_full = float(ref["losses"].mean().item()) if T > 0 else 0.0
        max_viol = float(cand["viols"].max().item()) if T > 0 else 0.0
        mean_max_viol = float(cand["viols"].amax(dim=0).mean().item()) if T > 0 else 0.0
        trips_cnt = int(cand["tripped"].long().sum().item())
        ref_trips_cnt = int(ref["tripped"].long().sum().item())
        trip_rate = float(trips_cnt) / float(max(n, 1))
        infeas_mask = cand["failed"] | cand["tripped"] | (cand["viols"].amax(dim=0) > 1e-3 if T > 0 else torch.zeros((n,), dtype=torch.bool, device=cand["failed"].device))
        infeas_rate = float(infeas_mask.to(torch.float64).mean().item())

        c_act_trav = float(cand["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
        r_act_trav = float(ref["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
        c_drv_trav = float(cand["factual"]["cum_drive_cmd_travel"].sum(dim=-1).mean().item())
        c_sp_trav = float(cand["factual"]["cum_sp_travel"].sum(dim=-1).mean().item())

        factual_agg = {
            k: (
                int(v.sum().item())
                if not v.is_floating_point()
                else _json_float(float(v.sum(dim=-1).mean().item()))
            )
            for k, v in cand["factual"].items()
        }

        dt_mean = float(sc.work_order.batch.c["dt"].to(torch.float64).mean().item())
        rec_t_raw = cand["recovery_time_s"]
        sc_rec = {
            "scenario_id": sc.scenario_id,
            "tier": sc.tier,
            "mother_family": sc.mother_family,
            "topology": sc.topology,
            "consequence_class": sc.consequence_class,
            "pair_group_id": sc.pair_group_id,
            "pair_member": sc.pair_member,
            "blind_unpaired": bool(sc.blind_unpaired),
            "work_order_id": sc.work_order.work_order_id,
            "physical_task_id": sc.work_order.physical_task_id,
            "controller_view_id": sc.work_order.controller_view_id,
            "steps": T,
            "n_units": n,
            # 4 explicit non-conflated step/receipt meters
            "planned_steps": planned_s,
            "alive_writable_decision_steps": alive_writable_s,
            "settled_received_steps": settled_s,
            "rl_updated_steps": rl_upd_s,
            "effective_control_steps": alive_writable_s,
            "dt_s": _json_float(dt_mean),
            "stress": sc.stress.to_dict(),
            "windows": win_report,
            "mean_loss": _json_float(c_full),
            "ref_mean_loss": _json_float(r_full),
            "decision_gap": _json_float(r_full - c_full),
            "cmd_tv": _json_float(float(cand["cmd_tv"])),
            "ref_cmd_tv": _json_float(float(ref["cmd_tv"])),
            "actual_actuator_travel": _json_float(c_act_trav),
            "ref_actual_actuator_travel": _json_float(r_act_trav),
            "drive_cmd_travel": _json_float(c_drv_trav),
            "sp_travel": _json_float(c_sp_trav),
            "first_step_agreement": mc["first_step_agreement"],
            "first_step_ref_agreement": mc["first_step_ref_agreement"],
            "first_step_matched_best_agreement": mc["first_step_matched_best_agreement"],
            "matched_continuation": mc,
            "trips": trips_cnt,
            "ref_trips": ref_trips_cnt,
            "trip_rate": _json_float(trip_rate),
            "infeasible_rate": _json_float(infeas_rate),
            "max_viol": _json_float(max_viol),
            "mean_max_viol": _json_float(mean_max_viol),
            "recovery_status": str(cand["recovery_status"]),
            "recovery_time_s": _json_float(float(rec_t_raw)) if rec_t_raw is not None else None,
            "sustained_in_band_recovery": cand["sustained_in_band_recovery"],
            "end_of_shift_stable": cand["end_of_shift_stable"],
            "factual_summary": factual_agg,
        }
        per_sc.append(sc_rec)

        # Build AcceptanceCellMetrics for stability gating via hflash.wiring_acceptance
        denom = max(r_full, 1e-6)
        extra_cand = 100.0 * (c_full - min(c_full, r_full)) / denom
        extra_ref = 100.0 * (r_full - min(c_full, r_full)) / denom
        dom = "candidate" if c_full <= r_full else "hold"
        acc_cells.append(
            AcceptanceCellMetrics(
                menu_name=sc.scenario_id,
                correction_steps=T,
                correction_ticks=tuple(range(T)),
                n_actions=sc.work_order.batch.nmv,
                hold_loss=r_full,
                both_known_loss=min(c_full, r_full),
                wiring_only_loss=c_full,
                tuning_only_loss=r_full,
                ignore_tuning_extra_pct=extra_cand,
                ignore_wiring_extra_pct=extra_ref,
                mean_max_viol=mean_max_viol,
                selected_max_viol=max_viol,
                infeasible_rate=infeas_rate,
                mean_travel=c_act_trav,
                wiring_only_travel=c_act_trav,
                tuning_only_travel=r_act_trav,
                hold_travel=r_act_trav,
                dominant_factor=dom,
                first_tick_parity_ok=True,
                cv_known_all_ok=not bool(cand["failed"].any().item()),
                factor_a_name="candidate",
                factor_b_name="hold",
            )
        )

    if isinstance(rl_ledger, int):
        total_rl_updated_steps = int(rl_ledger)

    # Pair diagnostics for matched writable `insufficient_public_info` (A, B) pairs
    pair_diagnostics: dict[str, dict[str, Any]] = {}
    for pg_id, members in pair_cache.items():
        if "A" not in members or "B" not in members:
            continue
        sc_a, res_a = members["A"]
        sc_b, res_b = members["B"]
        obs0_a = res_a["recorded_obs"][0] if res_a["recorded_obs"] else {}
        obs0_b = res_b["recorded_obs"][0] if res_b["recorded_obs"] else {}
        max_obs_diff = 0.0
        for ok in sorted(set(obs0_a.keys()) | set(obs0_b.keys())):
            if ok not in obs0_a or ok not in obs0_b:
                max_obs_diff = float("inf")
                break
            d_k = float((obs0_a[ok].to(torch.float64) - obs0_b[ok].to(torch.float64)).abs().max().item())
            if d_k > max_obs_diff:
                max_obs_diff = d_k
        act0_diff = (
            float((res_a["actions"][0].to(torch.float64) - res_b["actions"][0].to(torch.float64)).abs().max().item())
            if res_a["actions"].shape[0] > 0 and res_b["actions"].shape[0] > 0
            else 0.0
        )
        pair_diagnostics[pg_id] = {
            "scenario_A": sc_a.scenario_id,
            "scenario_B": sc_b.scenario_id,
            "same_controller_view_id": bool(sc_a.work_order.controller_view_id == sc_b.work_order.controller_view_id),
            "distinct_physical_task_id": bool(sc_a.work_order.physical_task_id != sc_b.work_order.physical_task_id),
            "handover_obs_max_abs_diff": _json_float(max_obs_diff),
            "first_action_max_abs_diff": _json_float(act0_diff),
            "writable_decision_steps_A": int(res_a["alive_writable_decision_steps"]),
            "writable_decision_steps_B": int(res_b["alive_writable_decision_steps"]),
        }

    elapsed_wall = float(gpu_wall_s) if gpu_wall_s is not None else float(time.perf_counter() - t_start)

    def _agg_group(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        k_cnt = float(max(len(items), 1))
        win_gaps: dict[str, Optional[float]] = {}
        for wn in ("first_response", "during_event", "recovery", "full"):
            vals = [float(x["windows"][wn]["decision_gap"]) for x in items if x["windows"][wn]["decision_gap"] is not None]
            win_gaps[wn] = _json_float(sum(vals) / float(len(vals))) if vals else None
        rec_vals = [float(x["recovery_time_s"]) for x in items if x["recovery_time_s"] is not None]
        sust_vals = [bool(x["sustained_in_band_recovery"]) for x in items if x["sustained_in_band_recovery"] is not None]
        eos_vals = [bool(x["end_of_shift_stable"]) for x in items if x["end_of_shift_stable"] is not None]
        fsa_vals = [float(x["first_step_agreement"]) for x in items if x["first_step_agreement"] is not None]
        rl_vals = [int(x["rl_updated_steps"]) for x in items if x["rl_updated_steps"] is not None]
        return {
            "n_scenarios": len(items),
            "planned_steps": int(sum(int(x["planned_steps"]) for x in items)),
            "alive_writable_decision_steps": int(sum(int(x["alive_writable_decision_steps"]) for x in items)),
            "settled_received_steps": int(sum(int(x["settled_received_steps"]) for x in items)),
            "rl_updated_steps": int(sum(rl_vals)) if len(rl_vals) == len(items) else None,
            "mean_loss": _json_float(sum(float(x["mean_loss"] or 0.0) for x in items) / k_cnt),
            "ref_mean_loss": _json_float(sum(float(x["ref_mean_loss"] or 0.0) for x in items) / k_cnt),
            "decision_gap": _json_float(sum(float(x["decision_gap"] or 0.0) for x in items) / k_cnt),
            "window_decision_gaps": win_gaps,
            "cmd_tv": _json_float(sum(float(x["cmd_tv"] or 0.0) for x in items) / k_cnt),
            "actual_actuator_travel": _json_float(sum(float(x["actual_actuator_travel"] or 0.0) for x in items) / k_cnt),
            "first_step_agreement": _json_float(sum(fsa_vals) / float(len(fsa_vals))) if fsa_vals else None,
            "trips": int(sum(int(x["trips"]) for x in items)),
            "trip_rate": _json_float(sum(float(x["trip_rate"] or 0.0) for x in items) / k_cnt),
            "infeasible_rate": _json_float(sum(float(x["infeasible_rate"] or 0.0) for x in items) / k_cnt),
            "max_viol": _json_float(max(float(x["max_viol"] or 0.0) for x in items)),
            "recovery_time_s": _json_float(sum(rec_vals) / float(len(rec_vals))) if rec_vals else None,
            "sustained_in_band_recovery_rate": (
                _json_float(sum(1.0 for v in sust_vals if v) / float(len(sust_vals))) if sust_vals else None
            ),
            "end_of_shift_stable_rate": (
                _json_float(sum(1.0 for v in eos_vals if v) / float(len(eos_vals))) if eos_vals else None
            ),
        }

    tiers = list(dict.fromkeys(x["tier"] for x in per_sc))
    cclasses = list(dict.fromkeys(x["consequence_class"] for x in per_sc))
    summary = _agg_group(per_sc)
    summary["by_tier"] = {t: _agg_group([x for x in per_sc if x["tier"] == t]) for t in tiers}
    summary["by_consequence_class"] = {
        cc: _agg_group([x for x in per_sc if x["consequence_class"] == cc]) for cc in cclasses
    }

    stability = evaluate_acceptance_stability(
        acc_cells,
        require_multi_regime=(len(acc_cells) >= 2),
    )

    return {
        "schema": ADMISSION_SCHEMA,
        "planned_steps": int(total_planned_steps),
        "alive_writable_decision_steps": int(total_alive_writable_steps),
        "settled_received_steps": int(total_settled_received_steps),
        "rl_updated_steps": int(total_rl_updated_steps),
        "effective_control_steps": int(total_alive_writable_steps),
        "gpu_wall_s": _json_float(elapsed_wall),
        "n_scenarios": len(per_sc),
        "summary": summary,
        "pair_diagnostics": pair_diagnostics,
        "scenarios": per_sc,
        "acceptance_stability": stability,
    }


# ---------------------------------------------------------------------------
# Readback × Fault × Wiring Crossed-Matrix Acceptance Helper (#558 Gap 2)
# ---------------------------------------------------------------------------
READBACK_CROSS_MODES: tuple[ReadbackMode, ...] = ("normal", "none", "stale", "delayed")
FAULT_CROSS_MODES: tuple[Literal["no_fault", "constrained", "recovery"], ...] = (
    "no_fault",
    "constrained",
    "recovery",
)
WIRING_CROSS_MODES: tuple[
    Literal["direct_actuator", "native_sp", "outer_pi_sp", "mixed_1", "mixed_2"], ...
] = (
    "direct_actuator",
    "native_sp",
    "outer_pi_sp",
    "mixed_1",
    "mixed_2",
)


class _DefaultReadbackAwarePublicController:
    """Clean, zero-cheat public controller for `run_readback_fault_cross_matrix`.

    Uses ONLY public `obs` keys (`cv_target`, `cv_value`, `cv_is_tracked`, `cv_known`, `pairing`,
    `gain_sign`, `mv_pos`, `mv_slew`, `mv_mask`, `mv_issue_eligible`, `mv_actual`, `mv_actual_known`,
    `mv_actual_age`, `mv_ach_same_dim`). NEVER masks feedback and NEVER forces zero moves:
      - At zero error on quiet handover, proportional+integral error is naturally zero -> bumpless!
      - Under real disturbance + actuator curtailment, fresh readback (`normal`) detects execution
        shortfall (`mv_pos - mv_actual`) and applies anti-windup pullback so the loop avoids windup
        surge on curtailment release; absent/stale/delayed readback naturally suffers more windup!
    """

    def __init__(self, kp: float = 0.35, ki: float = 0.08, desat_gain: float = 0.65) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.desat_gain = float(desat_gain)
        self._integ: Optional[torch.Tensor] = None

    def reset(self, spec: Any) -> None:
        self._integ = None

    @torch.no_grad()
    def act(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        err = (obs["cv_target"] - obs["cv_value"]) * obs["cv_is_tracked"] * obs["cv_known"]
        pair = obs["pairing"]
        gs = obs["gain_sign"]
        mvm = obs["mv_mask"]
        elig = obs.get("mv_issue_eligible", mvm)
        drive = torch.einsum("bc,bcm->bm", err, pair) * gs

        if self._integ is None or self._integ.shape != drive.shape or self._integ.device != drive.device:
            self._integ = torch.zeros_like(drive)

        # Readback-aware anti-windup / desaturation strictly from public readback fields
        rb_known = obs.get("mv_actual_known", obs.get("mv_ach_known"))
        rb_val = obs.get("mv_actual", obs.get("mv_achieved"))
        rb_age = obs.get("mv_actual_age")
        same_dim = obs.get("mv_ach_same_dim", mvm)
        slew = obs["mv_slew"].clamp_min(1e-4)

        sat_hi = torch.zeros_like(drive, dtype=torch.bool)
        sat_lo = torch.zeros_like(drive, dtype=torch.bool)
        pullback = torch.zeros_like(drive)
        if rb_known is not None and rb_val is not None:
            valid_rb = (rb_known > 0.5) & (same_dim > 0.5) & (mvm > 0.5)
            fresh_w = (
                1.0 / (1.0 + 0.5 * rb_age.to(drive.dtype).clamp_min(0.0))
                if rb_age is not None
                else torch.ones_like(drive)
            )
            shortfall = obs["mv_pos"] - rb_val
            sat_hi = valid_rb & (shortfall > 0.12 * slew)
            sat_lo = valid_rb & (shortfall < -0.12 * slew)
            pushing_sat = (sat_hi & (drive > 0.0)) | (sat_lo & (drive < 0.0))
            pullback = torch.where(
                valid_rb & (sat_hi | sat_lo),
                (-self.desat_gain * fresh_w * (shortfall / slew)).clamp(-0.6, 0.6),
                torch.zeros_like(drive),
            )
            di = torch.where(pushing_sat, torch.zeros_like(drive), self.ki * drive)
            self._integ = (self._integ + di).clamp(-0.8, 0.8)
            self._integ = torch.where(
                sat_hi & (self._integ > 0.0),
                self._integ * (1.0 - 0.5 * fresh_w),
                self._integ,
            )
            self._integ = torch.where(
                sat_lo & (self._integ < 0.0),
                self._integ * (1.0 - 0.5 * fresh_w),
                self._integ,
            )
        else:
            self._integ = (self._integ + self.ki * drive).clamp(-0.8, 0.8)

        raw = self.kp * drive + self._integ + pullback
        return raw.clamp(-0.8, 0.8) * elig


def _build_cross_matrix_base_work_order(
    wiring_mode: Literal["direct_actuator", "native_sp", "outer_pi_sp", "mixed_1", "mixed_2"],
    *,
    n_units: int,
    horizon_steps: int,
    seed: int,
    substeps: int,
) -> tuple[HflashWorkOrder, str, str]:
    """Build one clean, Law-1/2/3-compliant base work order for a given `wiring_mode` split.

    Derives every write-point unit, affine offset/scale, and inner-PV setpoint bound strictly
    from the plant's single-source declaration (`resolve_mv_physical_write_point` /
    `resolve_pv_physical_write_point`) rather than hardcoding scales or units.
    """
    from hflash.wiring import ChannelWiringSpec

    if wiring_mode in ("direct_actuator", "outer_pi_sp"):
        plant = build_compositional_plant("header", 3, "line")
        mother_family = "header"
        topology = "3z_line"
    else:
        plant = build_vapor_recomp_flash(substeps=int(substeps), rhp_gain=0.25, bottleneck_scale=0.90, inner_ti_s=40.0)
        mother_family = "vapor_recomp_flash"
        topology = "flash_mvr"

    b_raw = build_mech(
        int(n_units),
        plants=[plant],
        seed=int(seed),
        dims="compact",
        nseg=1,
        canonical_order=False,
        permute_slots=False,
        quiet=True,
        add_delay=False,
        pace_range=(1.0, 1.0),
        fast_train=False,
    )
    for g in b_raw.mech_groups:
        g.m.substeps = int(substeps)

    pm = b_raw.meta.get("phys_map")
    t0 = b_raw.task(b_raw.seg_at(0), 0)
    st0_raw = reset(b_raw, calm=True)
    yt0_cpu = st0_raw.yt.detach().cpu()

    if wiring_mode == "native_sp":
        # Pure native SP split: ONLY native_sp_explicit_pi port(s) active as built_in_sp.
        # Fold nominal steady-state drive of inactive ports into wbase & zero wscale per episode
        # so masking them in mvm preserves exact steady state f(x0, w_nom) == 0!
        ue0 = b_raw.start["ue"].detach().cpu()
        native_sets_by_u: list[set[int]] = []
        for u in range(b_raw.n):
            caps_u = inspect_plant_port_capabilities(b_raw, episode=u)
            n_set = {int(c.port_idx) for c in caps_u if c.has_builtin_regulator and c.has_write_auth}
            assert n_set, f"native_sp split requires at least one native regulator port on episode {u}"
            native_sets_by_u.append(n_set)
            for c in caps_u:
                j = int(c.port_idx)
                if j not in n_set:
                    b_raw.c["mvm"][u, j] = 0.0
        for g in b_raw.mech_groups:
            idx_list = g.idx.detach().cpu().tolist()
            chan_list = g.chan.detach().cpu().tolist()
            pid_list = g.m.pid.detach().cpu().tolist() if hasattr(g.m, "pid") else [0] * len(idx_list)
            for loc_i, u_i in enumerate(idx_list):
                p_obj = g.m.plants[int(pid_list[loc_i])]
                n_set_u = native_sets_by_u[int(u_i)]
                for w_i, ch_slot in enumerate(chan_list[loc_i]):
                    ch_i = int(ch_slot)
                    if ch_i >= 0 and ch_i not in n_set_u and w_i < len(p_obj.ws) and p_obj.ws[w_i].get("kind") == "mv":
                        ue_val = float(ue0[int(u_i), ch_i].item())
                        g.wbase[loc_i, w_i] = g.wbase[loc_i, w_i] + ue_val * g.wscale[loc_i, w_i]
                        g.wscale[loc_i, w_i] = 0.0

    per_unit_specs: list[list[ChannelWiringSpec]] = []
    for u in range(b_raw.n):
        caps_u = inspect_plant_port_capabilities(b_raw, episode=u)
        specs_u: list[ChannelWiringSpec] = []
        if wiring_mode in ("direct_actuator", "outer_pi_sp"):
            for c in caps_u:
                j = int(c.port_idx)
                if wiring_mode == "direct_actuator":
                    mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(b_raw, u, j, cap=c, pm=pm)
                    specs_u.append(
                        ChannelWiringSpec(
                            mv_idx=j,
                            physical_device_id=f"XMAT_{wiring_mode}_DEV_{j}",
                            write_tag=f"XMAT_{wiring_mode}.MV{j}.CMD",
                            write_unit=mv_unit,
                            role="direct_actuator",
                            write_offset=mv_off,
                            write_scale=mv_sc,
                            period_ticks=1,
                            delay_ticks=0,
                            readback_source="actuator_pos",
                        )
                    )
                else:
                    pv_j = int(c.eligible_inner_pvs[0])
                    pv_unit, pv_off, pv_sc, sp_lo, sp_hi = resolve_pv_physical_write_point(
                        b_raw, u, pv_j, pm=pm, t0=t0, yt0_u=yt0_cpu[u]
                    )
                    specs_u.append(
                        ChannelWiringSpec(
                            mv_idx=j,
                            physical_device_id=f"XMAT_{wiring_mode}_DEV_{j}",
                            write_tag=f"XMAT_{wiring_mode}.MV{j}.SP",
                            write_unit=pv_unit,
                            role="outer_pi_sp",
                            inner_pv_idx=pv_j,
                            kp=0.35,
                            ti=45.0,
                            sp_lo=sp_lo,
                            sp_hi=sp_hi,
                            write_offset=pv_off,
                            write_scale=pv_sc,
                            period_ticks=1,
                            delay_ticks=0,
                            readback_source="actuator_pos",
                            prior_direction_certified=True,
                            certified_gain_sign=1.0,
                        )
                    )
        elif wiring_mode == "native_sp":
            for c in caps_u:
                j = int(c.port_idx)
                if not c.active:
                    continue
                mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(b_raw, u, j, cap=c, pm=pm)
                specs_u.append(
                    ChannelWiringSpec(
                        mv_idx=j,
                        physical_device_id=f"XMAT_native_sp_DEV_{j}",
                        write_tag=f"XMAT_native_sp.{c.port_name}.SP",
                        write_unit=mv_unit,
                        role="built_in_sp",
                        write_offset=mv_off,
                        write_scale=mv_sc,
                        period_ticks=1,
                        delay_ticks=0,
                        readback_source="actuator_pos",
                    )
                )
        else:
            native_ports = [c for c in caps_u if c.has_builtin_regulator and c.has_write_auth]
            direct_ports = [c for c in caps_u if (not c.has_builtin_regulator) and c.has_write_auth and c.eligible_inner_pvs]
            assert native_ports and len(direct_ports) >= 2
            # mixed_1: direct_ports[0]=direct_actuator, direct_ports[1]=outer_pi_sp
            # mixed_2: direct_ports[0]=outer_pi_sp,     direct_ports[1]=direct_actuator
            outer_port_idx = int(direct_ports[1].port_idx) if wiring_mode == "mixed_1" else int(direct_ports[0].port_idx)
            for c in caps_u:
                j = int(c.port_idx)
                if c.has_builtin_regulator:
                    mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(b_raw, u, j, cap=c, pm=pm)
                    specs_u.append(
                        ChannelWiringSpec(
                            mv_idx=j,
                            physical_device_id=f"XMAT_{wiring_mode}_DEV_{j}",
                            write_tag=f"XMAT_{wiring_mode}.{c.port_name}.SP",
                            write_unit=mv_unit,
                            role="built_in_sp",
                            write_offset=mv_off,
                            write_scale=mv_sc,
                            period_ticks=1,
                            delay_ticks=0,
                            readback_source="actuator_pos",
                        )
                    )
                elif j == outer_port_idx:
                    pv_j = int(c.eligible_inner_pvs[0])
                    pv_unit, pv_off, pv_sc, sp_lo, sp_hi = resolve_pv_physical_write_point(
                        b_raw, u, pv_j, pm=pm, t0=t0, yt0_u=yt0_cpu[u]
                    )
                    specs_u.append(
                        ChannelWiringSpec(
                            mv_idx=j,
                            physical_device_id=f"XMAT_{wiring_mode}_DEV_{j}",
                            write_tag=f"XMAT_{wiring_mode}.{c.port_name}.SP",
                            write_unit=pv_unit,
                            role="outer_pi_sp",
                            inner_pv_idx=pv_j,
                            kp=0.35,
                            ti=40.0,
                            sp_lo=sp_lo,
                            sp_hi=sp_hi,
                            write_offset=pv_off,
                            write_scale=pv_sc,
                            period_ticks=1,
                            delay_ticks=0,
                            readback_source="actuator_pos",
                        )
                    )
                else:
                    mv_unit, mv_off, mv_sc = resolve_mv_physical_write_point(b_raw, u, j, cap=c, pm=pm)
                    specs_u.append(
                        ChannelWiringSpec(
                            mv_idx=j,
                            physical_device_id=f"XMAT_{wiring_mode}_DEV_{j}",
                            write_tag=f"XMAT_{wiring_mode}.{c.port_name}.CMD",
                            write_unit=mv_unit,
                            role="direct_actuator",
                            write_offset=mv_off,
                            write_scale=mv_sc,
                            period_ticks=1,
                            delay_ticks=0,
                            readback_source="actuator_pos",
                        )
                    )
        per_unit_specs.append(specs_u)

    recipe = WorkOrderRecipe(
        partition_family=mother_family,
        partition_topology=topology,
        split="admission_cross_matrix",
        wiring_modes=("all_direct",),
        plan_steps=int(horizon_steps),
        handover_tick=0,
        fixed_nseg=1,
        readback_modes=("normal",),
    )
    # Build an immutable work order preserving the exact compiled wiring above
    wo = compile_work_order(
        b_raw,
        recipe,
        seed=int(seed),
        unit_ids=[f"xmat:{wiring_mode}:u{u:02d}" for u in range(int(n_units))],
        device_id_keys=[f"xmat_dev:{wiring_mode}:u{u:02d}" for u in range(int(n_units))],
        unit_mother_families=[mother_family] * int(n_units),
        unit_topologies=[topology] * int(n_units),
        readback_spec=ReadbackSpec.normal(b_raw.n, b_raw.nmv, device=b_raw.device),
        calm_reset=True,
    )
    # Recompile exact split channels onto immutable work order cleanly
    wo_exact = clone_paired_work_order(
        wo,
        channels=per_unit_specs,
        readback_mode="normal",
        calm_reset=True,
    )
    return wo_exact, mother_family, topology


def _apply_fault_and_disturbance_to_batch(
    batch: ProcessBatch,
    *,
    fault_mode: Literal["no_fault", "constrained", "recovery"],
    add_disturbance: bool,
    horizon_steps: int,
) -> tuple[ProcessBatch, int, int]:
    """Clone `batch` applying orthogonal `CapSpec` curtailment (`expose_obs=False`) and optional real disturbance."""
    b = copy.copy(batch)
    b.c = {k: v.clone() for k, v in batch.c.items()}
    b.start = {k: v.clone() for k, v in batch.start.items()}
    b.P = batch.P.clone()
    b.T = batch.T.clone()
    b.meta = dict(batch.meta)
    n, nmv = b.n, b.nmv
    dev, dt_t = b.device, b.dtype
    mvm_b = b.c["mvm"].to(dev) > 0.5
    u0 = b.start["un"].to(dev, dt_t)

    ev_start = 1
    ev_end = max(2, min(int(horizon_steps) - 4, max(3, int(horizon_steps) // 2)))

    st0 = reset(b, calm=True)
    yt0 = st0.yt.to(dev, dt_t)
    if add_disturbance:
        trk_b = (b.c["trk"].to(dev) > 0.5) & (b.c["rowm"].to(dev) > 0.5)
        band = b.c["bandf"].to(dev, dt_t).clamp_min(1e-4)
        t0_v = b.task(b.seg_at(0), 0)
        plo = t0_v["plo"].to(dev, dt_t)
        phi = t0_v["phi"].to(dev, dt_t)
        # Step tracked CV targets by +2.5 * band (clamped within operating limits) -> genuine closed-loop demand
        cand_hi = yt0 + 2.5 * band
        cand_lo = yt0 - 2.5 * band
        new_tgt = torch.where(trk_b, torch.where(cand_hi <= phi - 0.3 * band, cand_hi, cand_lo), yt0)
    else:
        # Quiet bumpless handover: lock targets strictly at steady-state yt0 (zero initial error, zero ramp)
        new_tgt = yt0.clone()
    for tk in ("tgt", "rtgt"):
        if tk in b.tlay:
            a_i, b_i, shp = b.tlay[tk]
            t_sl = b.T[:, :, a_i:b_i].reshape(n, b.nseg, *shp).clone()
            t_sl[:] = new_tgt[:, None, :]
            b.T[:, :, a_i:b_i] = t_sl.reshape(n, b.nseg, b_i - a_i)
    b.start["tgt"] = new_tgt.clone()

    if fault_mode == "no_fault":
        b.cap = None
    else:
        # Tight asymmetric curtailment around handover u0 with expose_obs=False & narrow_lim=False
        # so ReadbackSpec is 100% orthogonal to CapSpec and windup occurs if readback is missing!
        k0_val = 0 if fault_mode == "constrained" else ev_start
        dur_val = (int(horizon_steps) + 4) if fault_mode == "constrained" else max(2, ev_end - ev_start)
        cap_lo = (u0 - 0.015).clamp(0.0, 1.0)
        cap_hi = (u0 + 0.015).clamp(0.0, 1.0)
        b.cap = CapSpec(
            active=mvm_b.clone(),
            k0=torch.full((n, nmv), int(k0_val), dtype=torch.long, device=dev),
            dur=torch.full((n, nmv), int(dur_val), dtype=torch.long, device=dev),
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            expose_obs=torch.zeros((n,), dtype=torch.bool, device=dev),
            narrow_lim=torch.zeros((n,), dtype=torch.bool, device=dev),
        )

    return b, ev_start, ev_end


@torch.no_grad()
def run_readback_fault_cross_matrix(
    controller: Optional[Any] = None,
    *,
    n_units: int = 1,
    horizon_steps: int = 16,
    seed: int = ADMISSION_DEV_SEED_DEFAULT + 777,
    substeps: int = 4,
    readback_delay_ticks: int = 2,
    readback_stale_period_ticks: int = 6,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = True,
) -> dict[str, Any]:
    """Run the crossed-matrix acceptance check fixing the EXACT same device & write-auth across:
      `{normal, none, stale, delayed} × {no_fault, constrained, recovery}`
    split across all 5 wiring modes:
      `{direct_actuator, native_sp, outer_pi_sp, mixed_1, mixed_2}`.

    For every cell, evaluates BOTH:
      (a) bumpless quiet handover (`first_tick_delta`, `full_horizon_in_spec`, `trips`, `mean_loss`);
      (b) real-disturbance closed-loop readback benefit (`mean_loss`, `decision_gap_vs_hold`,
          `recovery_status`, `recovery_time_s`, `readback_known_rate`, `readback_mean_age_ticks`).
    NEVER masks feedback, NEVER forces zero moves, and NEVER drops hard cases.
    """
    import hashlib
    import json

    ctl = controller if controller is not None else _DefaultReadbackAwarePublicController()
    T = int(horizon_steps)
    cells: list[dict[str, Any]] = []
    by_wiring: dict[str, dict[str, Any]] = {}

    for w_idx, w_mode in enumerate(WIRING_CROSS_MODES):
        wo_base, mother_family, topology = _build_cross_matrix_base_work_order(
            w_mode,
            n_units=int(n_units),
            horizon_steps=T,
            seed=int(seed) + w_idx * 101,
            substeps=int(substeps),
        )
        w_spec_base = wo_base.batch.wiring_spec
        assert w_spec_base is not None
        device_auth_payload = {
            "wiring_mode": w_mode,
            "roles": w_spec_base.role_id.detach().cpu().tolist(),
            "write_tags": list(w_spec_base.write_tags),
            "physical_device_ids": list(w_spec_base.physical_device_ids),
            "period_ticks": w_spec_base.period_ticks.detach().cpu().tolist(),
            "delay_ticks": w_spec_base.delay_ticks.detach().cpu().tolist(),
            "mvm": wo_base.batch.c["mvm"].detach().cpu().tolist(),
            "auth_schedule": (
                None
                if w_spec_base.auth_schedule is None
                else {
                    "active": w_spec_base.auth_schedule.active.detach().cpu().tolist(),
                    "kind": w_spec_base.auth_schedule.kind.detach().cpu().tolist(),
                    "k0": w_spec_base.auth_schedule.k0.detach().cpu().tolist(),
                    "dur": w_spec_base.auth_schedule.dur.detach().cpu().tolist(),
                }
            ),
        }
        expected_dev_auth_fp = hashlib.sha256(
            json.dumps(device_auth_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]

        w_cells: list[dict[str, Any]] = []
        hold_dist_cache: dict[str, float] = {}

        for f_mode in FAULT_CROSS_MODES:
            b_quiet_base, ev0_q, ev1_q = _apply_fault_and_disturbance_to_batch(
                wo_base.batch, fault_mode=f_mode, add_disturbance=False, horizon_steps=T
            )
            b_dist_base, ev0_d, ev1_d = _apply_fault_and_disturbance_to_batch(
                wo_base.batch, fault_mode=f_mode, add_disturbance=True, horizon_steps=T
            )

            for rb_mode in READBACK_CROSS_MODES:
                rb_delay = int(readback_delay_ticks) if rb_mode == "delayed" else 0
                rb_stale = int(readback_stale_period_ticks) if rb_mode == "stale" else 0
                rb_spec = ReadbackSpec.from_modes(
                    [[rb_mode] * wo_base.batch.nmv for _ in range(wo_base.n_units)],
                    delay_ticks=rb_delay,
                    stale_period_ticks=rb_stale,
                    device=wo_base.batch.device,
                )

                # Attach ONLY ReadbackSpec — exact same physical device, wiring roles, write tags & write-auth!
                def _make_cell_scenario(
                    b_src: ProcessBatch, tag: str, ev0: int, ev1: int
                ) -> AdmissionScenario:
                    b_cell = copy.copy(b_src)
                    assert b_src.wiring_spec is not None
                    b_cell.wiring_spec = b_src.wiring_spec.clone()
                    b_cell.wiring_spec.readback_spec = rb_spec.clone().to(b_cell.device)
                    st_cell = reset(b_cell, calm=True)
                    wo_cell = clone_paired_work_order(
                        replace(wo_base, batch=b_cell, initial_state=st_cell),
                        readback_spec=rb_spec,
                        calm_reset=True,
                    )
                    return AdmissionScenario(
                        scenario_id=f"xmat_{w_mode}_{f_mode}_{rb_mode}_{tag}",
                        tier="tier3_vapor_recomp_flash" if mother_family == "vapor_recomp_flash" else "tier2_in_domain_header3",
                        mother_family=mother_family,
                        topology=topology,
                        consequence_class="hold_ok" if tag == "quiet" else "should_switch",
                        stress=AdmissionStressPoint(name=f"{w_mode}_{f_mode}_{rb_mode}_{tag}"),
                        work_order=wo_cell,
                        horizon_steps=T,
                        event_start_step=ev0,
                        event_end_step=ev1,
                        blind_unpaired=False,
                        substeps=int(substeps),
                    )

                sc_quiet = _make_cell_scenario(b_quiet_base, "quiet", ev0_q, ev1_q)
                sc_dist = _make_cell_scenario(b_dist_base, "dist", ev0_d, ev1_d)

                # Verify device & write-auth fingerprint invariance live
                ws_cell = sc_dist.work_order.batch.wiring_spec
                assert ws_cell is not None
                cell_dev_auth_fp = hashlib.sha256(
                    json.dumps(
                        {
                            "wiring_mode": w_mode,
                            "roles": ws_cell.role_id.detach().cpu().tolist(),
                            "write_tags": list(ws_cell.write_tags),
                            "physical_device_ids": list(ws_cell.physical_device_ids),
                            "period_ticks": ws_cell.period_ticks.detach().cpu().tolist(),
                            "delay_ticks": ws_cell.delay_ticks.detach().cpu().tolist(),
                            "mvm": sc_dist.work_order.batch.c["mvm"].detach().cpu().tolist(),
                            "auth_schedule": (
                                None
                                if ws_cell.auth_schedule is None
                                else {
                                    "active": ws_cell.auth_schedule.active.detach().cpu().tolist(),
                                    "kind": ws_cell.auth_schedule.kind.detach().cpu().tolist(),
                                    "k0": ws_cell.auth_schedule.k0.detach().cpu().tolist(),
                                    "dur": ws_cell.auth_schedule.dur.detach().cpu().tolist(),
                                }
                            ),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()[:24]

                # (a) Bumpless quiet handover
                res_q = _rollout_scenario(sc_quiet, ctl, steps=T, units=units, calm=calm)
                first_tick_delta = float(res_q["actions"][0].abs().max().item()) if T > 0 else 0.0
                q_in_spec = (not bool(res_q["outside_any"].any().item())) and (not bool(res_q["tripped"].any().item())) and (not bool(res_q["failed"].any().item()))
                q_trips = int(res_q["tripped"].long().sum().item())
                q_act_trav = float(res_q["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())

                # (b) Real-disturbance closed-loop readback benefit
                if f_mode not in hold_dist_cache:
                    res_h = _rollout_scenario(sc_dist, controller=None, steps=T, units=units, calm=calm)
                    hold_dist_cache[f_mode] = float(res_h["losses"].mean().item())
                hold_loss = hold_dist_cache[f_mode]
                res_d = _rollout_scenario(sc_dist, ctl, steps=T, units=units, calm=calm)
                d_loss = float(res_d["losses"].mean().item())
                d_act_trav = float(res_d["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
                d_rec_t = res_d["recovery_time_s"]

                cell_rec = {
                    "wiring_mode": w_mode,
                    "fault_mode": f_mode,
                    "readback_mode": rb_mode,
                    "mother_family": mother_family,
                    "topology": topology,
                    "work_order_id": sc_dist.work_order.work_order_id,
                    "physical_task_id": sc_dist.work_order.physical_task_id,
                    "controller_view_id": sc_dist.work_order.controller_view_id,
                    "fixed_device_and_auth_fingerprint": cell_dev_auth_fp,
                    "device_and_auth_matches_split": bool(cell_dev_auth_fp == expected_dev_auth_fp),
                    "bumpless_quiet_handover": {
                        "first_tick_delta": _json_float(first_tick_delta),
                        "full_horizon_in_spec": bool(q_in_spec),
                        "trips": q_trips,
                        "mean_loss": _json_float(float(res_q["losses"].mean().item())),
                        "max_viol": _json_float(float(res_q["viols"].max().item())),
                        "actual_actuator_travel": _json_float(q_act_trav),
                    },
                    "disturbance_closed_loop": {
                        "mean_loss": _json_float(d_loss),
                        "hold_mean_loss": _json_float(hold_loss),
                        "decision_gap_vs_hold": _json_float(hold_loss - d_loss),
                        "max_viol": _json_float(float(res_d["viols"].max().item())),
                        "trips": int(res_d["tripped"].long().sum().item()),
                        "cmd_tv": _json_float(float(res_d["cmd_tv"])),
                        "actual_actuator_travel": _json_float(d_act_trav),
                        "recovery_status": str(res_d["recovery_status"]),
                        "recovery_time_s": _json_float(float(d_rec_t)) if d_rec_t is not None else None,
                        "sustained_in_band_recovery": res_d["sustained_in_band_recovery"],
                        "end_of_shift_stable": res_d["end_of_shift_stable"],
                        "readback_known_rate": (
                            _json_float(float(res_d["readback_known_rate"]))
                            if res_d["readback_known_rate"] is not None
                            else None
                        ),
                        "readback_mean_age_ticks": (
                            _json_float(float(res_d["readback_mean_age_ticks"]))
                            if res_d["readback_mean_age_ticks"] is not None
                            else None
                        ),
                    },
                }
                w_cells.append(cell_rec)
                cells.append(cell_rec)

        def _cell_loss(fm: str, rm: str) -> float:
            c_match = next(x for x in w_cells if x["fault_mode"] == fm and x["readback_mode"] == rm)
            return float(c_match["disturbance_closed_loop"]["mean_loss"] or 0.0)

        by_wiring[w_mode] = {
            "n_cells": len(w_cells),
            "fixed_device_and_auth_fingerprint": expected_dev_auth_fp,
            "fixed_device_and_auth_consistent": bool(all(x["device_and_auth_matches_split"] for x in w_cells)),
            "bumpless_all_in_spec": bool(all(x["bumpless_quiet_handover"]["full_horizon_in_spec"] for x in w_cells)),
            "bumpless_max_first_tick_delta": _json_float(
                max(float(x["bumpless_quiet_handover"]["first_tick_delta"] or 0.0) for x in w_cells)
            ),
            "bumpless_total_trips": int(sum(int(x["bumpless_quiet_handover"]["trips"]) for x in w_cells)),
            "disturbance_mean_loss_by_readback": {
                rm: _json_float(
                    sum(float(x["disturbance_closed_loop"]["mean_loss"] or 0.0) for x in w_cells if x["readback_mode"] == rm)
                    / float(len(FAULT_CROSS_MODES))
                )
                for rm in READBACK_CROSS_MODES
            },
            "readback_benefit_normal_vs_none_constrained": _json_float(
                _cell_loss("constrained", "none") - _cell_loss("constrained", "normal")
            ),
            "readback_benefit_normal_vs_none_recovery": _json_float(
                _cell_loss("recovery", "none") - _cell_loss("recovery", "normal")
            ),
        }

    def _agg_subset(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        k_n = float(max(len(sub), 1))
        known_vals = [float(x["disturbance_closed_loop"]["readback_known_rate"]) for x in sub if x["disturbance_closed_loop"]["readback_known_rate"] is not None]
        age_vals = [float(x["disturbance_closed_loop"]["readback_mean_age_ticks"]) for x in sub if x["disturbance_closed_loop"]["readback_mean_age_ticks"] is not None]
        return {
            "n_cells": len(sub),
            "bumpless_in_spec_rate": _json_float(
                sum(1.0 for x in sub if x["bumpless_quiet_handover"]["full_horizon_in_spec"]) / k_n
            ),
            "bumpless_total_trips": int(sum(int(x["bumpless_quiet_handover"]["trips"]) for x in sub)),
            "disturbance_mean_loss": _json_float(
                sum(float(x["disturbance_closed_loop"]["mean_loss"] or 0.0) for x in sub) / k_n
            ),
            "disturbance_decision_gap_vs_hold": _json_float(
                sum(float(x["disturbance_closed_loop"]["decision_gap_vs_hold"] or 0.0) for x in sub) / k_n
            ),
            "disturbance_total_trips": int(sum(int(x["disturbance_closed_loop"]["trips"]) for x in sub)),
            "readback_known_rate": _json_float(sum(known_vals) / float(len(known_vals))) if known_vals else None,
            "readback_mean_age_ticks": _json_float(sum(age_vals) / float(len(age_vals))) if age_vals else None,
        }

    by_readback = {rm: _agg_subset([x for x in cells if x["readback_mode"] == rm]) for rm in READBACK_CROSS_MODES}
    by_fault = {fm: _agg_subset([x for x in cells if x["fault_mode"] == fm]) for fm in FAULT_CROSS_MODES}

    return {
        "schema": ADMISSION_SCHEMA,
        "axes": {
            "readback_modes": list(READBACK_CROSS_MODES),
            "fault_modes": list(FAULT_CROSS_MODES),
            "wiring_modes": list(WIRING_CROSS_MODES),
        },
        "n_cells": len(cells),
        "cells": cells,
        "by_wiring_mode": by_wiring,
        "by_readback_mode": by_readback,
        "by_fault_mode": by_fault,
        "summary": {
            "all_wiring_modes_device_auth_consistent": bool(
                all(v["fixed_device_and_auth_consistent"] for v in by_wiring.values())
            ),
            "bumpless_all_in_spec": bool(all(x["bumpless_quiet_handover"]["full_horizon_in_spec"] for x in cells)),
            "bumpless_total_trips": int(sum(int(x["bumpless_quiet_handover"]["trips"]) for x in cells)),
            "disturbance_mean_loss_by_readback": {
                rm: by_readback[rm]["disturbance_mean_loss"] for rm in READBACK_CROSS_MODES
            },
            "mean_readback_benefit_normal_vs_none_constrained": _json_float(
                sum(float(v["readback_benefit_normal_vs_none_constrained"] or 0.0) for v in by_wiring.values())
                / float(len(by_wiring))
            ),
            "mean_readback_benefit_normal_vs_none_recovery": _json_float(
                sum(float(v["readback_benefit_normal_vs_none_recovery"] or 0.0) for v in by_wiring.values())
                / float(len(by_wiring))
            ),
        },
    }


# ---------------------------------------------------------------------------
# Long-Window Slicing (Zero Resampling) & Fine-Integrator Replay Audit
# ---------------------------------------------------------------------------
def _clone_batch_with_substeps(batch: ProcessBatch, target_substeps: int) -> ProcessBatch:
    """Clone `batch` preserving exact initial states/parameters/wiring while overriding fixed ROS2 `substeps`."""
    sub_n = max(1, int(target_substeps))
    out = copy.copy(batch)
    new_groups: list[MechGroupRuntime] = []
    for g in batch.mech_groups:
        m_clone = Mech(
            g.m.plants,
            pid=g.m.pid.clone(),
            device=g.m.device,
            dtype=g.m.dtype,
            _base=g.m._base,
            pace=g.m.pace.clone(),
            more=1,
            guard_mode="fixed",
        )
        m_clone.substeps = sub_n
        new_groups.append(
            MechGroupRuntime(
                idx=g.idx.clone(),
                ar=g.ar.clone(),
                m=m_clone,
                din=g.din.clone(),
                chan=g.chan.clone(),
                wbase=g.wbase.clone(),
                wscale=g.wscale.clone(),
                rlo=g.rlo.clone(),
                rspan=g.rspan.clone(),
                orow=g.orow.clone(),
                P=g.P.clone(),
                x0=g.x0.clone(),
            )
        )
    out.mech_groups = new_groups
    return out


@torch.no_grad()
def run_long_window_and_fine_integrator_audit(
    scenario: AdmissionScenario,
    controller: Any,
    *,
    short_steps: int = 16,
    long_steps: int = 32,
    base_substeps: int = 4,
    fine_substeps: int = 16,
    units: Literal["normalized", "physical"] = "normalized",
    calm: bool = True,
) -> dict[str, Any]:
    """Run BOTH:
      1. Short vs long window slicing on the EXACT same frozen `work_order` (ZERO resampling), verifying
         bit-exact prefix equality (`short == long[:short_steps]`).
      2. `base_substeps` vs `fine_substeps` fixed-step replay audit reporting `max_pv_diff`,
         `mean_pv_diff`, `max_loss_diff`, and `trip_agreement`.
    """
    s_steps = int(short_steps)
    l_steps = int(long_steps)
    if s_steps < 1 or l_steps < s_steps:
        raise ValueError(f"Expected 1 <= short_steps <= long_steps, got short={s_steps}, long={l_steps}")
    b_sub = int(base_substeps)
    f_sub = int(fine_substeps)
    if b_sub < 1 or f_sub < b_sub:
        raise ValueError(f"Expected 1 <= base_substeps <= fine_substeps, got base={b_sub}, fine={f_sub}")

    # 1. Zero-resampling short vs long window slicing on identical immutable work_order
    res_long = _rollout_scenario(scenario, controller, steps=l_steps, units=units, calm=calm, guard_mode="adaptive")
    res_short = _rollout_scenario(scenario, controller, steps=s_steps, units=units, calm=calm, guard_mode="adaptive")

    prefix_pv_diff = float((res_short["pvs"] - res_long["pvs"][:s_steps]).abs().max().item())
    prefix_loss_diff = float((res_short["losses"] - res_long["losses"][:s_steps]).abs().max().item())
    tail_losses = res_long["losses"][s_steps:]
    tail_mean = float(tail_losses.mean().item()) if l_steps > s_steps else float(res_long["losses"].mean().item())

    window_slicing = {
        "short_steps": s_steps,
        "long_steps": l_steps,
        "zero_resampling_prefix_exact": bool(prefix_pv_diff == 0.0 and prefix_loss_diff == 0.0),
        "prefix_max_pv_diff": _json_float(prefix_pv_diff),
        "prefix_max_loss_diff": _json_float(prefix_loss_diff),
        "short_mean_loss": _json_float(float(res_short["losses"].mean().item())),
        "long_mean_loss": _json_float(float(res_long["losses"].mean().item())),
        "tail_mean_loss": _json_float(tail_mean),
        "short_max_viol": _json_float(float(res_short["viols"].max().item())),
        "long_max_viol": _json_float(float(res_long["viols"].max().item())),
        "short_trips": int(res_short["tripped"].long().sum().item()),
        "long_trips": int(res_long["tripped"].long().sum().item()),
        "short_actual_actuator_travel": _json_float(
            float(res_short["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
        ),
        "long_actual_actuator_travel": _json_float(
            float(res_long["factual"]["cum_actuator_travel"].sum(dim=-1).mean().item())
        ),
    }

    # 2. Fixed-substep replay audit: base_substeps vs fine_substeps with identical action trajectory
    b_base = _clone_batch_with_substeps(scenario.work_order.batch, b_sub)
    b_fine = _clone_batch_with_substeps(scenario.work_order.batch, f_sub)
    res_base = _rollout_scenario(
        scenario,
        controller,
        steps=s_steps,
        units=units,
        calm=calm,
        batch_override=b_base,
        guard_mode="fixed",
    )
    res_fine = _rollout_scenario(
        scenario,
        controller=None,
        steps=s_steps,
        units=units,
        calm=calm,
        batch_override=b_fine,
        guard_mode="fixed",
        replay_actions=res_base["actions"],
    )

    rowm_b = (scenario.work_order.batch.c["rowm"] > 0).to(res_base["pvs"].device)
    pv_diff = (res_base["pvs"] - res_fine["pvs"]).abs()
    active_pv_vals = pv_diff[:, rowm_b] if bool(rowm_b.any().item()) else pv_diff
    max_pv_diff = float(active_pv_vals.max().item()) if active_pv_vals.numel() > 0 else 0.0
    mean_pv_diff = float(active_pv_vals.mean().item()) if active_pv_vals.numel() > 0 else 0.0
    loss_diff = (res_base["losses"] - res_fine["losses"]).abs()
    max_loss_diff = float(loss_diff.max().item()) if loss_diff.numel() > 0 else 0.0
    mean_loss_diff = float(loss_diff.mean().item()) if loss_diff.numel() > 0 else 0.0
    trip_eq = res_base["tripped"] == res_fine["tripped"]
    trip_agreement = bool(trip_eq.all().item())
    trip_agreement_rate = float(trip_eq.to(torch.float64).mean().item())

    integrator_audit = {
        "audit_steps": s_steps,
        "base_substeps": b_sub,
        "fine_substeps": f_sub,
        "max_pv_diff": _json_float(max_pv_diff),
        "mean_pv_diff": _json_float(mean_pv_diff),
        "max_loss_diff": _json_float(max_loss_diff),
        "mean_loss_diff": _json_float(mean_loss_diff),
        "trip_agreement": trip_agreement,
        "trip_agreement_rate": _json_float(trip_agreement_rate),
    }

    return {
        "schema": ADMISSION_SCHEMA,
        "scenario_id": scenario.scenario_id,
        "window_slicing": window_slicing,
        "integrator_audit": integrator_audit,
        "max_pv_diff": integrator_audit["max_pv_diff"],
        "mean_pv_diff": integrator_audit["mean_pv_diff"],
        "max_loss_diff": integrator_audit["max_loss_diff"],
        "trip_agreement": trip_agreement,
    }


# ---------------------------------------------------------------------------
# Dual-Axis Equal-Budget Comparison (effective_control_steps AND gpu_wall_s)
# ---------------------------------------------------------------------------
_COMPARE_METRIC_KEYS: tuple[str, ...] = (
    "mean_loss",
    "decision_gap",
    "actual_actuator_travel",
    "trips",
    "trip_rate",
    "infeasible_rate",
    "max_viol",
    "recovery_time_s",
)


def _extract_run_point(run: Mapping[str, Any]) -> tuple[float, float, dict[str, float]]:
    if "effective_control_steps" in run:
        steps_b = float(run["effective_control_steps"])
    elif "alive_writable_decision_steps" in run:
        steps_b = float(run["alive_writable_decision_steps"])
    else:
        raise KeyError("Each run dict must contain 'effective_control_steps' or 'alive_writable_decision_steps'")
    if "gpu_wall_s" not in run:
        raise KeyError("Each run dict must contain 'gpu_wall_s'")
    wall_b = float(run["gpu_wall_s"])
    src = run["summary"] if isinstance(run.get("summary"), Mapping) else run
    metrics: dict[str, float] = {}
    for k in _COMPARE_METRIC_KEYS:
        if k in src and src[k] is not None:
            v = float(src[k])
            if math.isfinite(v):
                metrics[k] = v
    # Also include any additional finite numeric metrics at top level of src
    for k, raw in src.items():
        if k in metrics or k in (
            "effective_control_steps",
            "planned_steps",
            "alive_writable_decision_steps",
            "settled_received_steps",
            "rl_updated_steps",
            "gpu_wall_s",
            "n_scenarios",
        ):
            continue
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            v = float(raw)
            if math.isfinite(v):
                metrics[str(k)] = v
    return steps_b, wall_b, metrics


def _interp_curve(
    pts: Sequence[tuple[float, dict[str, float]]],
    budget: float,
    keys: Sequence[str],
) -> dict[str, float]:
    ordered = sorted(pts, key=lambda x: x[0])
    if len(ordered) == 1 or budget <= ordered[0][0]:
        return {k: ordered[0][1][k] for k in keys if k in ordered[0][1]}
    if budget >= ordered[-1][0]:
        return {k: ordered[-1][1][k] for k in keys if k in ordered[-1][1]}
    for i in range(len(ordered) - 1):
        b0, m0 = ordered[i]
        b1, m1 = ordered[i + 1]
        if b0 <= budget <= b1:
            if abs(b1 - b0) <= 1e-12:
                return {k: m1[k] for k in keys if k in m1}
            alpha = (budget - b0) / (b1 - b0)
            out: dict[str, float] = {}
            for k in keys:
                if k in m0 and k in m1:
                    out[k] = m0[k] + alpha * (m1[k] - m0[k])
            return out
    return {k: ordered[-1][1][k] for k in keys if k in ordered[-1][1]}


def _compare_on_axis(
    axis_name: str,
    base_pts: Sequence[tuple[float, dict[str, float]]],
    cand_pts: Sequence[tuple[float, dict[str, float]]],
) -> dict[str, Any]:
    b_ord = sorted(base_pts, key=lambda x: x[0])
    c_ord = sorted(cand_pts, key=lambda x: x[0])
    shared_keys = sorted(
        set.intersection(*(set(m.keys()) for _, m in b_ord), *(set(m.keys()) for _, m in c_ord))
    )

    b_lo, b_hi = b_ord[0][0], b_ord[-1][0]
    c_lo, c_hi = c_ord[0][0], c_ord[-1][0]
    ov_lo = max(b_lo, c_lo)
    ov_hi = min(b_hi, c_hi)
    overlap_valid = ov_lo <= ov_hi + 1e-12

    if overlap_valid:
        anchors = sorted(
            {
                x
                for x in (
                    [ov_lo, ov_hi]
                    + [p[0] for p in b_ord if ov_lo - 1e-12 <= p[0] <= ov_hi + 1e-12]
                    + [p[0] for p in c_ord if ov_lo - 1e-12 <= p[0] <= ov_hi + 1e-12]
                )
            }
        )
        # Deduplicate near-identical anchors
        dedup: list[float] = []
        for a in anchors:
            if not dedup or abs(a - dedup[-1]) > 1e-9:
                dedup.append(a)
        points_out: list[dict[str, Any]] = []
        for b_val in dedup:
            bm = _interp_curve(b_ord, b_val, shared_keys)
            cm = _interp_curve(c_ord, b_val, shared_keys)
            deltas = {k: _json_float(cm[k] - bm[k]) for k in shared_keys if k in bm and k in cm}
            points_out.append(
                {
                    axis_name: _json_float(b_val),
                    "baseline": {k: _json_float(bm[k]) for k in bm},
                    "candidate": {k: _json_float(cm[k]) for k in cm},
                    "delta": deltas,
                }
            )
        final_pt = points_out[-1]
        return {
            "budget_axis": axis_name,
            "overlap_valid": True,
            "overlap_range": [_json_float(ov_lo), _json_float(ov_hi)],
            "common_budget": final_pt[axis_name],
            "baseline_at_common": final_pt["baseline"],
            "candidate_at_common": final_pt["candidate"],
            "final_delta": final_pt["delta"],
            "points": points_out,
        }

    # Disjoint budget curves: report truthfully without extrapolating across non-overlapping budgets
    return {
        "budget_axis": axis_name,
        "overlap_valid": False,
        "overlap_range": None,
        "baseline_range": [_json_float(b_lo), _json_float(b_hi)],
        "candidate_range": [_json_float(c_lo), _json_float(c_hi)],
        "common_budget": None,
        "baseline_at_common": {},
        "candidate_at_common": {},
        "final_delta": {},
        "points": [],
    }


def summarize_equal_budget_comparison(
    baseline_runs: Sequence[Mapping[str, Any]],
    candidate_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare baseline vs candidate trajectories at BOTH equal `effective_control_steps` AND equal `gpu_wall_s`."""
    if not baseline_runs or not candidate_runs:
        raise ValueError("summarize_equal_budget_comparison requires non-empty baseline_runs and candidate_runs")

    base_parsed = [_extract_run_point(r) for r in baseline_runs]
    cand_parsed = [_extract_run_point(r) for r in candidate_runs]

    base_steps = [(s, m) for s, _, m in base_parsed]
    cand_steps = [(s, m) for s, _, m in cand_parsed]
    base_wall = [(w, m) for _, w, m in base_parsed]
    cand_wall = [(w, m) for _, w, m in cand_parsed]

    cmp_steps = _compare_on_axis("effective_control_steps", base_steps, cand_steps)
    cmp_wall = _compare_on_axis("gpu_wall_s", base_wall, cand_wall)

    return {
        "schema": ADMISSION_SCHEMA,
        "n_baseline_points": len(base_parsed),
        "n_candidate_points": len(cand_parsed),
        "equal_effective_control_steps": cmp_steps,
        "equal_gpu_wall_s": cmp_wall,
    }


__all__ = [
    "ADMISSION_DEV_SEED_DEFAULT",
    "ADMISSION_HELDOUT_SEED_DEFAULT",
    "ADMISSION_SCHEMA",
    "CONSEQUENCE_CLASSES",
    "FAULT_CROSS_MODES",
    "READBACK_CROSS_MODES",
    "WIRING_CROSS_MODES",
    "AdmissionScenario",
    "AdmissionStressPoint",
    "ConsequenceClass",
    "build_admission_dev_pack",
    "build_admission_heldout_blind_pack",
    "evaluate_admission_pack",
    "run_long_window_and_fine_integrator_audit",
    "run_readback_fault_cross_matrix",
    "summarize_equal_budget_comparison",
]
