"""Pure Hflash Process Admission Suite, Joint Stress Matrix, Integrator Audit & Equal-Budget Comparison (#558).

Strictly pure Hflash (`torch` + stdlib + `hflash.*`, zero `aio` imports).
Provides:
  - `ADMISSION_SCHEMA = "hflash-process-admission/1.0"`
  - `ConsequenceClass = Literal["should_switch", "hold_ok", "insufficient_public_info"]`
  - `AdmissionStressPoint`: 6 physical-second stress axes (`write_period_s`, `comm_delay_s`,
    `inner_ti_s`, `auth_loss_dur_s`, `slow_sensor_period_s`, `bottleneck_scale`)
  - `AdmissionScenario`
  - `build_admission_dev_pack`: Tier 1 `single_loop`, Tier 2 in-domain `header` `3z line` (with hard
    assertion forbidding `z >= 6` / `header6`), Tier 3 `vapor_recomp_flash`, all 3 consequence
    classes, all 6 joint stress axes
  - `build_admission_heldout_blind_pack`: blind-heldout `split_range_absorber`, `blind_unpaired=True`,
    heldout seed band, all 3 consequence classes
  - `evaluate_admission_pack`: equal-action-budget decision gap (`first_response`, `during_event`,
    `recovery`, `full`), `actual_actuator_travel`, `trips`, `infeasible_rate`, `max_viol`,
    `recovery_time_s`, plus `hflash.wiring_acceptance.evaluate_acceptance_stability`
  - `run_long_window_and_fine_integrator_audit`: short vs long window slicing (zero resampling) AND
    `base_substeps` vs `fine_substeps` replay audit (`max_pv_diff`, `mean_pv_diff`, `max_loss_diff`,
    `trip_agreement`)
  - `summarize_equal_budget_comparison(baseline_runs, candidate_runs)`: deltas at BOTH equal
    `effective_control_steps` AND equal `gpu_wall_s`.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import torch

from hflash.core.step import observe, step
from hflash.core.types import MechGroupRuntime, ProcessBatch, SimState
from hflash.engine.solver import Mech
from hflash.plants.admission_plants import (
    build_admission_single_loop,
    build_split_range_absorber,
    build_vapor_recomp_flash,
)
from hflash.plants.compositional_mech import build_compositional_plant
from hflash.plants.mech_builder import build_mech
from hflash.wiring import InFlightPolicy
from hflash.wiring_acceptance import AcceptanceCellMetrics, evaluate_acceptance_stability
from hflash.work_order import HflashWorkOrder, WorkOrderRecipe, compile_work_order

ADMISSION_SCHEMA: str = "hflash-process-admission/1.0"
ConsequenceClass = Literal["should_switch", "hold_ok", "insufficient_public_info"]
CONSEQUENCE_CLASSES: tuple[ConsequenceClass, ...] = (
    "should_switch",
    "hold_ok",
    "insufficient_public_info",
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
            "horizon_steps": int(self.horizon_steps),
            "event_start_step": int(self.event_start_step),
            "event_end_step": int(self.event_end_step),
            "substeps": int(self.substeps),
            "stress": self.stress.to_dict(),
            "work_order_id": self.work_order.work_order_id,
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
            scenario_id=f"dev_t2_header_{hz}z_{header_topology}_insufficient_info",
            tier="tier2_in_domain_header3",
            mother_family="header",
            topology=f"{hz}z_{header_topology}",
            consequence_class="insufficient_public_info",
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
            scenario_id="dev_t3_vapor_recomp_flash_insufficient_info",
            tier="tier3_vapor_recomp_flash",
            mother_family="vapor_recomp_flash",
            topology="flash_mvr",
            consequence_class="insufficient_public_info",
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
            scenario_id="heldout_blind_absorber_insufficient_info",
            consequence_class="insufficient_public_info",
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

    rowm_b = batch.c["rowm"].to(dev) > 0
    trk_b = (batch.c["trk"].to(dev) > 0) & rowm_b

    for k in range(T):
        if replay_actions is not None:
            act = replay_actions[k].to(device=dev, dtype=dt_t)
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
        losses[k] = out.loss.to(torch.float64)
        viols[k] = (out.viol.to(torch.float64) * rowm_b.to(torch.float64)).amax(dim=-1)
        pvs[k] = st.yt.to(torch.float64) * rowm_b.to(torch.float64)
        outside_any[k] = (out.outside & trk_b).any(dim=-1)
        tripped = tripped | out.trip.to(torch.bool)
        failed = failed | out.fail.to(torch.bool)

    assert st.wiring_state is not None
    factual = st.wiring_state.channel_factual_summary(batch)

    # Recovery time [s] after event_end_step until all tracked CVs remain inside tolerance band
    ev1 = min(max(0, int(scenario.event_end_step)), T)
    dt_vec = batch.c["dt"].detach().cpu().to(torch.float64)
    rec_times: list[float] = []
    out_cpu = outside_any.detach().cpu()
    for u in range(n):
        dt_u = float(dt_vec[u].item())
        if ev1 >= T:
            rec_times.append(0.0)
            continue
        tail_out = out_cpu[ev1:, u]
        if not bool(tail_out.any().item()):
            rec_times.append(0.0)
        else:
            # Find last tick outside band in [ev1, T)
            last_out = -1
            for offset in range(int(tail_out.shape[0])):
                if bool(tail_out[offset].item()):
                    last_out = offset
            rec_times.append(float(last_out + 1) * dt_u)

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
        "recovery_time_s": sum(rec_times) / float(max(len(rec_times), 1)),
    }


def _window_slices(scenario: AdmissionScenario, T: int) -> dict[str, tuple[int, int]]:
    ev0 = min(max(0, int(scenario.event_start_step)), max(0, T - 1))
    ev1 = min(max(ev0 + 1, int(scenario.event_end_step)), T)
    fr_end = min(T, ev0 + max(2, min(4, (ev1 - ev0 + 1) // 2 + 1)))
    rec_start = min(max(0, T - 1), ev1)
    return {
        "first_response": (ev0, max(ev0 + 1, fr_end)),
        "during_event": (ev0, max(ev0 + 1, ev1)),
        "recovery": (rec_start, T),
        "full": (0, T),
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
    gpu_wall_s: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate `controller` vs equal-budget reference (default Hold) across an admission pack.

    Reports equal-action-budget decision gap (`first_response`, `during_event`, `recovery`, `full`),
    `actual_actuator_travel`, `trips`, `infeasible_rate`, `max_viol`, `recovery_time_s`, factual
    wiring summaries, and `hflash.wiring_acceptance.evaluate_acceptance_stability`.
    """
    if not scenarios:
        raise ValueError("evaluate_admission_pack requires at least one AdmissionScenario")

    t_start = time.perf_counter()
    per_sc: list[dict[str, Any]] = []
    acc_cells: list[AcceptanceCellMetrics] = []
    total_eff_steps = 0

    for sc in scenarios:
        T = int(horizon_steps) if horizon_steps is not None else int(sc.horizon_steps)
        cand = _rollout_scenario(sc, controller, steps=T, units=units, calm=calm)
        ref = _rollout_scenario(sc, reference_controller, steps=T, units=units, calm=calm)
        n = sc.work_order.n_units
        eff_steps = n * T
        total_eff_steps += eff_steps

        w_slices = _window_slices(sc, T)
        win_report: dict[str, dict[str, Any]] = {}
        for wname, (s0, s1) in w_slices.items():
            c_loss = float(cand["losses"][s0:s1].mean().item())
            r_loss = float(ref["losses"][s0:s1].mean().item())
            gap = r_loss - c_loss
            ratio = c_loss / max(r_loss, 1e-12) if r_loss > 1e-12 else (1.0 if c_loss <= 1e-12 else float("inf"))
            win_report[wname] = {
                "start_step": int(s0),
                "end_step": int(s1),
                "loss": _json_float(c_loss),
                "ref_loss": _json_float(r_loss),
                "decision_gap": _json_float(gap),
                "loss_ratio": _json_float(ratio),
            }

        c_full = float(cand["losses"].mean().item())
        r_full = float(ref["losses"].mean().item())
        max_viol = float(cand["viols"].max().item())
        mean_max_viol = float(cand["viols"].amax(dim=0).mean().item())
        trips_cnt = int(cand["tripped"].long().sum().item())
        ref_trips_cnt = int(ref["tripped"].long().sum().item())
        trip_rate = float(trips_cnt) / float(max(n, 1))
        infeas_mask = cand["failed"] | cand["tripped"] | (cand["viols"].amax(dim=0) > 1e-3)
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
        sc_rec = {
            "scenario_id": sc.scenario_id,
            "tier": sc.tier,
            "mother_family": sc.mother_family,
            "topology": sc.topology,
            "consequence_class": sc.consequence_class,
            "blind_unpaired": bool(sc.blind_unpaired),
            "steps": T,
            "n_units": n,
            "effective_control_steps": eff_steps,
            "dt_s": _json_float(dt_mean),
            "stress": sc.stress.to_dict(),
            "windows": win_report,
            "mean_loss": _json_float(c_full),
            "ref_mean_loss": _json_float(r_full),
            "decision_gap": _json_float(r_full - c_full),
            "actual_actuator_travel": _json_float(c_act_trav),
            "ref_actual_actuator_travel": _json_float(r_act_trav),
            "drive_cmd_travel": _json_float(c_drv_trav),
            "sp_travel": _json_float(c_sp_trav),
            "trips": trips_cnt,
            "ref_trips": ref_trips_cnt,
            "trip_rate": _json_float(trip_rate),
            "infeasible_rate": _json_float(infeas_rate),
            "max_viol": _json_float(max_viol),
            "mean_max_viol": _json_float(mean_max_viol),
            "recovery_time_s": _json_float(float(cand["recovery_time_s"])),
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

    elapsed_wall = float(gpu_wall_s) if gpu_wall_s is not None else float(time.perf_counter() - t_start)

    def _agg_group(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        k_cnt = float(max(len(items), 1))
        win_gaps = {
            wn: _json_float(sum(float(x["windows"][wn]["decision_gap"] or 0.0) for x in items) / k_cnt)
            for wn in ("first_response", "during_event", "recovery", "full")
        }
        return {
            "n_scenarios": len(items),
            "mean_loss": _json_float(sum(float(x["mean_loss"] or 0.0) for x in items) / k_cnt),
            "ref_mean_loss": _json_float(sum(float(x["ref_mean_loss"] or 0.0) for x in items) / k_cnt),
            "decision_gap": _json_float(sum(float(x["decision_gap"] or 0.0) for x in items) / k_cnt),
            "window_decision_gaps": win_gaps,
            "actual_actuator_travel": _json_float(sum(float(x["actual_actuator_travel"] or 0.0) for x in items) / k_cnt),
            "trips": int(sum(int(x["trips"]) for x in items)),
            "trip_rate": _json_float(sum(float(x["trip_rate"] or 0.0) for x in items) / k_cnt),
            "infeasible_rate": _json_float(sum(float(x["infeasible_rate"] or 0.0) for x in items) / k_cnt),
            "max_viol": _json_float(max(float(x["max_viol"] or 0.0) for x in items)),
            "recovery_time_s": _json_float(sum(float(x["recovery_time_s"] or 0.0) for x in items) / k_cnt),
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
        "effective_control_steps": int(total_eff_steps),
        "gpu_wall_s": _json_float(elapsed_wall),
        "n_scenarios": len(per_sc),
        "summary": summary,
        "scenarios": per_sc,
        "acceptance_stability": stability,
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
    if "effective_control_steps" not in run:
        raise KeyError("Each run dict must contain 'effective_control_steps'")
    if "gpu_wall_s" not in run:
        raise KeyError("Each run dict must contain 'gpu_wall_s'")
    steps_b = float(run["effective_control_steps"])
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
        if k in metrics or k in ("effective_control_steps", "gpu_wall_s", "n_scenarios"):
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
    "AdmissionScenario",
    "AdmissionStressPoint",
    "ConsequenceClass",
    "build_admission_dev_pack",
    "build_admission_heldout_blind_pack",
    "evaluate_admission_pack",
    "run_long_window_and_fine_integrator_audit",
    "summarize_equal_budget_comparison",
]
