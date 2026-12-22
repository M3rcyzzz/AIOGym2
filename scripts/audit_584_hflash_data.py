#!/usr/bin/env python3
"""Reproducible CLI for #584 Pillar 3A Factual 5-Metric Hflash Data-Value Audit.

Audits canonical Hflash linear families, mechanistic plants, AND the pure-Hflash
dimensional-port mother-graph topologies (train topology, unseen `recycle_header_branch`,
and held-out `extractive_recycle_utility`), reporting all 5 factual metrics and explicitly
rejecting template count / random seed count as data-sufficiency proofs.

Usage:
    PYTHONPATH=. python scripts/audit_584_hflash_data.py
    PYTHONPATH=. python scripts/audit_584_hflash_data.py --n-units 8 --horizon 256 --json-out /tmp/audit_584.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hflash.bench.data_audit import (
    SUFFICIENCY_POLICY,
    CrossConditionInversionReport,
    DataValueAuditReport,
    audit_batch_data_value,
    format_cross_condition_inversion_table,
    format_data_audit_table,
    run_cross_condition_inversion_benchmark_suite,
)
from hflash.plants.mech_builder import build_mech
from hflash.plants.mother_graph import (
    MotherEvent,
    UnifiedEventClock,
    audit_mother_graph_conservation,
    build_seven_feature_stacked_work_order,
    compile_mother_graph_batch,
    verify_mother_graph_isolation,
)
from hflash.plants.prior import build as build_prior


def run_584_data_audit(
    *,
    n_units: int = 4,
    horizon: int = 256,
    handover_tick: int = 0,
    n_action_probes: int = 4,
    seed: int = 584,
) -> tuple[list[DataValueAuditReport], dict[str, Any]]:
    """Run the complete #584 5-metric factual audit across linear, mech, and mother-graph benchmarks."""
    reports: list[DataValueAuditReport] = []

    # 1. Canonical Hflash linear families
    for fam_name, s_off in (
        ("standard_v2", 10),
        ("long_delay_rhp", 20),
        ("multi_fault_stress", 30),
    ):
        b_lin = build_prior(int(n_units), seed=int(seed) + s_off, dims=(12, 5, 2, 2), family=fam_name)
        reports.append(
            audit_batch_data_value(
                b_lin,
                handover_tick=handover_tick,
                horizon=horizon,
                n_action_probes=n_action_probes,
                seed=seed + s_off,
                label=f"linear:{fam_name}",
            )
        )

    # 2. Canonical mechanistic plants (clean & faulted)
    b_mech_train = build_mech(
        int(n_units),
        seed=int(seed) + 100,
        plants=("qtank", "excstr"),
        dims="compact",
        stratified=True,
        fast_train=True,
        faults_prob=0.50,
    )
    reports.append(
        audit_batch_data_value(
            b_mech_train,
            handover_tick=handover_tick,
            horizon=horizon,
            n_action_probes=n_action_probes,
            seed=seed + 100,
            label="mech:qtank+excstr(faults)",
        )
    )

    # 3. Mother-Graph train topology (`series_train`)
    train_clock = UnifiedEventClock(
        dt_s=10.0,
        events=(
            MotherEvent(kind="setpoint_step", t_start_s=60.0, target=2, magnitude=0.08),
            MotherEvent(kind="utility_dip", t_start_s=100.0, dur_s=80.0, target=0, magnitude=0.18),
            MotherEvent(kind="fault", t_start_s=120.0, dur_s=60.0, target=2, fault_kind="drift", magnitude=0.10),
        ),
    )
    b_mg_train = compile_mother_graph_batch("series_train", n=int(n_units), seed=int(seed) + 200, event_clock=train_clock)
    reports.append(
        audit_batch_data_value(
            b_mg_train,
            handover_tick=handover_tick,
            horizon=horizon,
            n_action_probes=n_action_probes,
            seed=seed + 200,
            label="mother_graph:series_train[train]",
        )
    )

    # 4. Mother-Graph unseen topology (`recycle_header_branch` — full 7-feature stacked work order!)
    wo_unseen = build_seven_feature_stacked_work_order("recycle_header_branch", n=int(n_units), seed=int(seed) + 300)
    reports.append(
        audit_batch_data_value(
            wo_unseen,
            handover_tick=handover_tick,
            horizon=horizon,
            n_action_probes=n_action_probes,
            seed=seed + 300,
            label="mother_graph:recycle_header_branch[unseen,7feat]",
        )
    )

    # 5. Mother-Graph independent whole-family held-out (`extractive_recycle_utility` — full 7-feature stacked WO!)
    wo_heldout = build_seven_feature_stacked_work_order("extractive_recycle_utility", n=int(n_units), seed=int(seed) + 400)
    reports.append(
        audit_batch_data_value(
            wo_heldout,
            handover_tick=handover_tick,
            horizon=horizon,
            n_action_probes=n_action_probes,
            seed=seed + 400,
            label="mother_graph:extractive_recycle_utility[heldout,7feat]",
        )
    )

    inversion_reports: list[CrossConditionInversionReport] = run_cross_condition_inversion_benchmark_suite(
        seed=int(seed),
    )

    meta = {
        "policy": SUFFICIENCY_POLICY,
        "isolation": verify_mother_graph_isolation(),
        "conservation": {
            name: audit_mother_graph_conservation(name, steps=40)
            for name in ("series_train", "parallel_header", "split_merge_train", "recycle_header_branch", "extractive_recycle_utility")
        },
        "cross_condition_inversion": [r.to_dict() for r in inversion_reports],
        "_inversion_reports": inversion_reports,
    }
    return reports, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Hflash #584 Pillar 3A Factual 5-Metric Data-Value Audit")
    parser.add_argument("--n-units", type=int, default=4, help="Units per audited dataset/family (default: 4)")
    parser.add_argument("--horizon", type=int, default=256, help="Audit horizon in ticks (default: 256)")
    parser.add_argument("--handover-tick", type=int, default=0, help="Handover tick (default: 0)")
    parser.add_argument("--n-action-probes", type=int, default=4, help="Local action probes per unit (default: 4)")
    parser.add_argument("--seed", type=int, default=584, help="Deterministic audit seed (default: 584)")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    reports, meta = run_584_data_audit(
        n_units=args.n_units,
        horizon=args.horizon,
        handover_tick=args.handover_tick,
        n_action_probes=args.n_action_probes,
        seed=args.seed,
    )
    print(f"# Hflash #584 Factual 5-Metric Data-Value Audit (policy={SUFFICIENCY_POLICY})")
    print()
    print("## 1. Single-Dataset Factual 5-Metric Audit (with Single-Plant Action Discriminability)")
    print()
    print(format_data_audit_table(reports))
    print()
    print("## 2. True Two-Condition Cross-Condition Strict Rank Inversion Audit (Positive & Negative Controls)")
    print()
    print(format_cross_condition_inversion_table(meta["_inversion_reports"]))
    print()
    print("Mother-Graph Isolation:", "PASS" if meta["isolation"]["passed"] else "FAIL")
    for gname, cres in meta["conservation"].items():
        print(
            f"  Conservation [{gname}]: passed={cres['passed']} "
            f"init_rhs={cres['init_rhs_scaled']:.2e} "
            f"inst(M/S/E/U)={cres['mass_inst_rel_err']:.2e}/{cres['species_inst_rel_err']:.2e}/{cres['energy_inst_rel_err']:.2e}/{cres['utility_split_rel_err']:.2e} "
            f"int(M/S/E)={cres['mass_int_rel_err']:.2e}/{cres['species_int_rel_err']:.2e}/{cres['energy_int_rel_err']:.2e}"
        )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        meta_json = {k: v for k, v in meta.items() if not k.startswith("_")}
        payload = {
            "policy": SUFFICIENCY_POLICY,
            "reports": [r.to_dict() for r in reports],
            "meta": meta_json,
        }
        out_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote JSON audit report to {out_p}")


if __name__ == "__main__":
    main()
