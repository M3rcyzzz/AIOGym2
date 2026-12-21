"""Pre-evaluation materialized plant/task identity & 4-tier novelty independence check (#517).

Compares ACTUAL constructed plant dynamics, task schedules, segment change times, and slot
permutations across training, dev/diagnostic, regression, model-selection, and candidate
release inventories BEFORE model scoring runs — never relying solely on integer seed bands
or suite aliases.

Hard zero-leakage reporting contract:
  - Public reports contain ONLY `check_version`, `independence_claim_status`, scope names/roles/
    unit counts, overlap counts, regression-only scope names, and 4-tier novelty counts.
  - Raw evaluation seeds, seed construction formulas, task tensors, and per-unit hashes are
    NEVER included in public output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import struct
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

from aio.m4.hflash_arena import (
    ABLATE_HOLDOUT_LINEAR_FAMILIES,
    HFLASH_LINEAR_FAMILIES,
    HFLASH_PRETRAIN_DIMS,
    HFLASH_PRETRAIN_ONLY_PLANTS,
    HFLASH_PRETRAIN_PLANTS,
)

INDEPENDENCE_CHECK_VERSION: str = "m4-independence-check-v1"

NOVELTY_TIERS: tuple[str, ...] = (
    "new_instance_seen_shape_and_family",
    "new_shape_seen_family",
    "new_family_same_simulator",
    "independent_simulator",
)

VALID_SCOPE_ROLES: frozenset[str] = frozenset(
    {"train", "dev", "model_selection", "regression", "release"}
)


def _hash_tensor_slice(h: "hashlib._Hash", name: str, val: Any, idx: int) -> None:
    """Deterministically feed one per-unit slice of a tensor/array into SHA-256 `h`."""
    h.update(name.encode("utf-8"))
    h.update(b"\x00")
    if val is None:
        h.update(b"NONE\x00")
        return
    if isinstance(val, torch.Tensor):
        t = val.detach().cpu()
        arr = np.ascontiguousarray(t[idx].numpy() if t.ndim >= 1 and t.shape[0] > idx else t.numpy())
    elif isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val[idx] if val.ndim >= 1 and val.shape[0] > idx else val)
    elif isinstance(val, (int, float, bool)):
        h.update(struct.pack("<d", float(val)))
        return
    else:
        h.update(str(val).encode("utf-8"))
        h.update(b"\x00")
        return
    # Canonicalize floating point to float64 and integers to int64 so float32/float64
    # materializations of identical physical parameters produce matching fingerprints.
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.ascontiguousarray(arr.astype(np.float64, copy=False))
        # Normalize -0.0 -> +0.0 so signed zero cannot mask an identical plant.
        arr = np.where(arr == 0.0, 0.0, arr)
    elif np.issubdtype(arr.dtype, np.bool_):
        arr = np.ascontiguousarray(arr.astype(np.uint8, copy=False))
    elif np.issubdtype(arr.dtype, np.integer):
        arr = np.ascontiguousarray(arr.astype(np.int64, copy=False))
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(arr.tobytes())


@dataclass(frozen=True)
class UnitFingerprint:
    """Internal materialized identity record for one unit (never dumped verbatim in public output)."""

    exact_sha256: str
    canonical_sha256: str
    task_schedule_sha256: str
    simulator: str
    family: str
    dims: tuple[int, int]


@dataclass(frozen=True)
class ScopeInventory:
    """Named collection of materialized unit fingerprints participating in independence checking."""

    name: str
    role: str  # "train" | "dev" | "model_selection" | "regression" | "release"
    units: tuple[UnitFingerprint, ...]
    simulator: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if self.role not in VALID_SCOPE_ROLES:
            raise ValueError(f"Unsupported scope role={self.role!r}; expected one of {sorted(VALID_SCOPE_ROLES)}")


@dataclass(frozen=True)
class TrainingCoverage:
    """Actual training-distribution coverage used to classify eval novelty tiers dynamically (#517)."""

    profile: str
    shapes_mode: str
    simulators: frozenset[str]
    families_by_simulator: Mapping[str, frozenset[str]] = field(default_factory=dict)
    shapes_by_simulator: Mapping[str, frozenset[tuple[int, int]]] = field(default_factory=dict)


def _mech_plant_names_per_unit(batch: Any) -> list[str]:
    n = int(batch.n)
    names = [""] * n
    groups = getattr(batch, "mech_groups", None) or ()
    for g in groups:
        g_name = str(getattr(g, "name", "") or getattr(getattr(g, "plant", None), "name", ""))
        g_idx = getattr(g, "idx", None)
        if g_idx is not None:
            idx_list = g_idx.detach().cpu().tolist() if isinstance(g_idx, torch.Tensor) else list(g_idx)
            for i in idx_list:
                if 0 <= int(i) < n:
                    names[int(i)] = g_name
    return names


def _linear_family_names_per_unit(batch: Any) -> list[str]:
    n = int(batch.n)
    fid = getattr(batch, "family_id", None)
    if fid is None:
        return ["hflash_linear"] * n
    fids = fid.detach().cpu().tolist() if isinstance(fid, torch.Tensor) else list(fid)
    out: list[str] = []
    for v in fids:
        iv = int(v)
        if 0 <= iv < len(HFLASH_LINEAR_FAMILIES):
            out.append(str(HFLASH_LINEAR_FAMILIES[iv]))
        else:
            out.append(f"linear_family_{iv}")
    return out


def fingerprint_hflash_batch(
    batch: Any,
    *,
    simulator: Optional[str] = None,
    family_override: Optional[str] = None,
) -> tuple[UnitFingerprint, ...]:
    """Compute exact, canonical (unpermuted), and task-schedule SHA-256 fingerprints per unit."""
    n = int(batch.n)
    ncv = int(batch.ncv)
    nmv = int(batch.nmv)
    nseg = int(batch.nseg)
    blind = bool(getattr(batch, "blind", False))
    mech_names = _mech_plant_names_per_unit(batch)
    has_mech = any(bool(x) for x in mech_names)
    lin_names = _linear_family_names_per_unit(batch)
    sim_tag = simulator if simulator is not None else "hflash"

    c_keys = sorted(batch.c.keys()) if isinstance(getattr(batch, "c", None), Mapping) else []
    s_keys = sorted(batch.start.keys()) if isinstance(getattr(batch, "start", None), Mapping) else []
    row_perm = getattr(batch, "row_perm", None)
    mv_perm = getattr(batch, "mv_perm", None)
    fid_t = getattr(batch, "family_id", None)

    out: list[UnitFingerprint] = []
    for i in range(n):
        if family_override is not None:
            fam = family_override
        elif mech_names[i]:
            fam = f"mech:{mech_names[i]}"
        else:
            fam = f"linear:{lin_names[i]}"

        # 1. Task schedule digest: T[i], seg_k[i], k_first[i]
        h_task = hashlib.sha256()
        h_task.update(struct.pack("<iii", ncv, nmv, nseg))
        _hash_tensor_slice(h_task, "T", getattr(batch, "T", None), i)
        _hash_tensor_slice(h_task, "seg_k", getattr(batch, "seg_k", None), i)
        _hash_tensor_slice(h_task, "k_first", getattr(batch, "k_first", None), i)
        task_hex = h_task.hexdigest()

        # 2. Canonical (unpermuted) plant + task + initial state digest
        h_can = hashlib.sha256()
        h_can.update(struct.pack("<iiii", ncv, nmv, nseg, int(blind)))
        h_can.update(mech_names[i].encode("utf-8") + b"\x00")
        _hash_tensor_slice(h_can, "family_id", fid_t, i)
        _hash_tensor_slice(h_can, "P", getattr(batch, "P", None), i)
        _hash_tensor_slice(h_can, "T", getattr(batch, "T", None), i)
        _hash_tensor_slice(h_can, "seg_k", getattr(batch, "seg_k", None), i)
        _hash_tensor_slice(h_can, "k_first", getattr(batch, "k_first", None), i)
        _hash_tensor_slice(h_can, "s0", getattr(batch, "s0", None), i)
        for ck in c_keys:
            _hash_tensor_slice(h_can, f"c.{ck}", batch.c[ck], i)
        for sk in s_keys:
            _hash_tensor_slice(h_can, f"start.{sk}", batch.start[sk], i)
        can_hex = h_can.hexdigest()

        # 3. Exact materialized unit digest (canonical + slot permutations)
        h_ex = hashlib.sha256()
        h_ex.update(can_hex.encode("ascii"))
        _hash_tensor_slice(h_ex, "row_perm", row_perm, i)
        _hash_tensor_slice(h_ex, "mv_perm", mv_perm, i)
        ex_hex = h_ex.hexdigest()

        out.append(
            UnitFingerprint(
                exact_sha256=ex_hex,
                canonical_sha256=can_hex,
                task_schedule_sha256=task_hex,
                simulator=sim_tag,
                family=fam,
                dims=(ncv, nmv),
            )
        )
    return tuple(out)


def fingerprint_arena_env(
    env: Any,
    *,
    simulator: Optional[str] = None,
    family_override: Optional[str] = None,
) -> tuple[UnitFingerprint, ...]:
    """Compute per-unit materialized fingerprints for any M.4 arena (`Hflash*Arena`, `PhysicalField`, etc.)."""
    if hasattr(env, "_batch") and getattr(env, "_batch") is not None:
        return fingerprint_hflash_batch(
            env._batch,
            simulator=simulator,
            family_override=family_override,
        )

    b = int(getattr(env, "b", 1))
    ncv = int(getattr(env, "c", 0))
    nmv = int(getattr(env, "m", 0))
    cls_name = type(env).__name__
    sim_tag = simulator or f"m4_{cls_name.lower()}"
    fam = family_override or str(getattr(env, "regime", getattr(env, "topology", cls_name.lower())))
    out: list[UnitFingerprint] = []
    tensor_attrs = sorted(
        k
        for k, v in vars(env).items()
        if not k.startswith("_")
        and isinstance(v, torch.Tensor)
        and v.ndim >= 1
        and v.shape[0] == b
    )
    for i in range(b):
        h_task = hashlib.sha256()
        h_task.update(struct.pack("<ii", ncv, nmv))
        for tk in ("spec", "target", "dt"):
            if hasattr(env, tk):
                _hash_tensor_slice(h_task, tk, getattr(env, tk), i)
        task_hex = h_task.hexdigest()

        h_can = hashlib.sha256()
        h_can.update(f"{cls_name}:{fam}".encode("utf-8") + b"\x00")
        h_can.update(struct.pack("<ii", ncv, nmv))
        for ak in tensor_attrs:
            _hash_tensor_slice(h_can, ak, getattr(env, ak), i)
        can_hex = h_can.hexdigest()

        out.append(
            UnitFingerprint(
                exact_sha256=can_hex,
                canonical_sha256=can_hex,
                task_schedule_sha256=task_hex,
                simulator=sim_tag,
                family=fam,
                dims=(ncv, nmv),
            )
        )
    return tuple(out)


def training_coverage_for_profile(
    mix_profile: str = "v43_ff",
    *,
    shapes_mode: str = "mixed",
) -> TrainingCoverage:
    """Return actual simulator / family / shape coverage for a training mix profile (#517).

    Reclassifies evaluation novelty dynamically whenever training coverage expands (e.g. `v45_universal`
    adding `hflash_linear` shapes `(4,2)..(48,20)` turns `synth-12x5/24x10/48x20` into
    `new_instance_seen_shape_and_family` instead of miscounting them as cross-scale generalization).
    """
    prof = str(mix_profile or "v43_ff").strip()
    sm = str(shapes_mode or "mixed").strip()

    phys_shapes = (
        frozenset({(1, 1), (2, 1), (1, 2), (2, 2), (4, 3)})
        if sm == "micro"
        else frozenset({(1, 1), (2, 1), (1, 2), (2, 2), (4, 3), (8, 5), (12, 5), (24, 10), (48, 20)})
    )
    mech_pool = (
        HFLASH_PRETRAIN_ONLY_PLANTS
        if prof in ("v45_control_base16", "v45_control_high16")
        else HFLASH_PRETRAIN_PLANTS
    )
    mech_fams = frozenset(f"mech:{p}" for p in mech_pool)
    mech_shapes = frozenset(HFLASH_PRETRAIN_DIMS[p] for p in mech_pool)

    sims = {"m4_physical_field", "m4_compositional", "hflash"}
    hflash_fams: set[str] = set(mech_fams)
    shapes_by_key: dict[str, frozenset[tuple[int, int]]] = {
        "m4_physical_field": phys_shapes,
        "m4_compositional": frozenset(),
        "hflash:mech": mech_shapes,
        "hflash:linear": frozenset(),
    }

    if prof in ("v45_control", "v45_control_high16"):
        hflash_fams.update(f"linear:{f}" for f in HFLASH_LINEAR_FAMILIES)
        shapes_by_key["hflash:linear"] = (
            frozenset({(1, 1), (2, 1), (2, 2), (4, 2), (6, 3), (8, 4)})
            if sm == "micro"
            else frozenset(
                {
                    (1, 1),
                    (2, 1),
                    (2, 2),
                    (4, 2),
                    (6, 3),
                    (8, 4),
                    (9, 4),
                    (12, 5),
                    (12, 6),
                    (16, 7),
                    (20, 8),
                    (24, 10),
                    (32, 14),
                    (48, 20),
                }
            )
        )
    elif prof in ("v45_universal", "v45_control_34only", "v45_control_base16"):
        hflash_fams.update(f"linear:{f}" for f in HFLASH_LINEAR_FAMILIES)
        shapes_by_key["hflash:linear"] = (
            frozenset({(4, 2), (6, 3), (8, 4)})
            if sm == "micro"
            else frozenset(
                {
                    (4, 2),
                    (6, 3),
                    (8, 4),
                    (9, 4),
                    (12, 5),
                    (12, 6),
                    (16, 7),
                    (20, 8),
                    (24, 10),
                    (32, 14),
                    (48, 20),
                }
            )
        )
    elif prof in ("v45_ablate_10", "v45_ablate_11"):
        kept_lin = frozenset(HFLASH_LINEAR_FAMILIES) - frozenset(ABLATE_HOLDOUT_LINEAR_FAMILIES)
        hflash_fams.update(f"linear:{f}" for f in kept_lin)
        shapes_by_key["hflash:linear"] = (
            frozenset({(2, 2), (4, 3)})
            if sm == "micro"
            else frozenset({(4, 3), (8, 5), (12, 5), (24, 10), (48, 20)})
        )

    fams: dict[str, frozenset[str]] = {
        "m4_physical_field": frozenset(
            {
                "ordinary",
                "slow",
                "long_deadtime",
                "inverse",
                "oscillatory",
                "nonlinear",
                "coupled",
                "correlated",
                "shift",
                "zone",
                "outage",
                "cascade",
                "stiction",
                "zoh_quant",
                "delayed_lab",
                "econ_dispatch",
                "inventory",
                "quiet",
                "boundary_quiet",
            }
        ),
        "m4_compositional": frozenset(
            {
                "thermal",
                "header",
                "hx_net",
                "parallel_utility",
                "quality_inv",
                "cross_loop_header",
            }
        ),
        "hflash": frozenset(hflash_fams),
    }

    return TrainingCoverage(
        profile=prof,
        shapes_mode=sm,
        simulators=frozenset(sims),
        families_by_simulator=fams,
        shapes_by_simulator=shapes_by_key,
    )


def classify_unit_novelty(unit: UnitFingerprint, coverage: TrainingCoverage) -> str:
    """Classify one materialized unit into the 4-tier novelty taxonomy against `coverage` (#517)."""
    if unit.simulator not in coverage.simulators:
        return "independent_simulator"
    seen_fams = coverage.families_by_simulator.get(unit.simulator, frozenset())
    if unit.family not in seen_fams:
        return "new_family_same_simulator"
    if unit.simulator == "hflash" and ":" in unit.family:
        sub_key = f"hflash:{unit.family.split(':', 1)[0]}"
        seen_shapes = coverage.shapes_by_simulator.get(sub_key, frozenset())
    else:
        seen_shapes = coverage.shapes_by_simulator.get(unit.simulator, frozenset())
    if unit.dims not in seen_shapes:
        return "new_shape_seen_family"
    return "new_instance_seen_shape_and_family"


def run_pre_eval_independence_check(
    reference_scopes: Sequence[ScopeInventory],
    candidate_scopes: Sequence[ScopeInventory],
    *,
    training_coverage: Optional[TrainingCoverage] = None,
    regression_scopes: Sequence[ScopeInventory] = (),
) -> dict[str, Any]:
    """Check materialized plant/task identity overlap BEFORE running formal release evaluation (#517).

    Returns a zero-leakage public summary containing ONLY `check_version`, `independence_claim_status`,
    compared scopes (name, role, count), overlap counts, regression-only scope names, and dynamic
    4-tier novelty counts. Raw seeds, formulas, and unit hashes are never emitted.
    """
    ref_list = list(reference_scopes)
    cand_list = list(candidate_scopes)
    reg_list = list(regression_scopes)

    # Index reference inventories by exact, canonical, and task-schedule digests
    pair_reports: list[dict[str, Any]] = []
    total_exact = 0
    total_canonical = 0
    total_task = 0

    for ref_s in ref_list:
        ref_exact = {u.exact_sha256 for u in ref_s.units}
        ref_can = {u.canonical_sha256 for u in ref_s.units}
        ref_task = {u.task_schedule_sha256 for u in ref_s.units}
        for eval_s in cand_list:
            ex_ov = sum(1 for u in eval_s.units if u.exact_sha256 in ref_exact)
            can_ov = sum(1 for u in eval_s.units if u.canonical_sha256 in ref_can)
            task_ov = sum(1 for u in eval_s.units if u.task_schedule_sha256 in ref_task)
            total_exact += ex_ov
            total_canonical += can_ov
            total_task += task_ov
            pair_reports.append(
                dict(
                    reference_scope=ref_s.name,
                    reference_role=ref_s.role,
                    candidate_scope=eval_s.name,
                    candidate_role=eval_s.role,
                    exact_overlaps=ex_ov,
                    canonical_overlaps=can_ov,
                    task_schedule_overlaps=task_ov,
                )
            )

    # Also check within candidate release scopes vs any explicit regression scopes (advisory count)
    reg_vs_cand: list[dict[str, Any]] = []
    reg_exact_total = 0
    reg_can_total = 0
    for reg_s in reg_list:
        reg_ex = {u.exact_sha256 for u in reg_s.units}
        reg_cn = {u.canonical_sha256 for u in reg_s.units}
        for eval_s in cand_list:
            ex_ov = sum(1 for u in eval_s.units if u.exact_sha256 in reg_ex)
            can_ov = sum(1 for u in eval_s.units if u.canonical_sha256 in reg_cn)
            reg_exact_total += ex_ov
            reg_can_total += can_ov
            reg_vs_cand.append(
                dict(
                    regression_scope=reg_s.name,
                    candidate_scope=eval_s.name,
                    exact_overlaps=ex_ov,
                    canonical_overlaps=can_ov,
                )
            )

    overlap_detected = (total_exact > 0) or (total_canonical > 0) or (reg_exact_total > 0) or (reg_can_total > 0)
    status = "SUSPENDED_OVERLAP_DETECTED" if overlap_detected else "VALID"

    # Dynamic 4-tier novelty breakdown over candidate release + regression scopes
    novelty_out: Optional[dict[str, Any]] = None
    if training_coverage is not None:
        totals = {tier: 0 for tier in NOVELTY_TIERS}
        by_scope: dict[str, dict[str, int]] = {}
        for sc in cand_list + reg_list:
            counts = {tier: 0 for tier in NOVELTY_TIERS}
            for u in sc.units:
                tier = classify_unit_novelty(u, training_coverage)
                counts[tier] += 1
                totals[tier] += 1
            by_scope[sc.name] = counts
        novelty_out = dict(
            training_profile=training_coverage.profile,
            shapes_mode=training_coverage.shapes_mode,
            total_units_by_tier=totals,
            by_scope=by_scope,
        )

    scopes_compared = [
        dict(name=s.name, role=s.role, unit_count=len(s.units))
        for s in (ref_list + reg_list + cand_list)
    ]

    return dict(
        check_version=INDEPENDENCE_CHECK_VERSION,
        independence_claim_status=status,
        independence_passed=(not overlap_detected),
        scopes_compared=scopes_compared,
        regression_only_scopes=[s.name for s in reg_list],
        overlap_summary=dict(
            reference_vs_candidate_exact_overlaps=total_exact,
            reference_vs_candidate_canonical_overlaps=total_canonical,
            reference_vs_candidate_task_schedule_overlaps=total_task,
            regression_vs_candidate_exact_overlaps=reg_exact_total,
            regression_vs_candidate_canonical_overlaps=reg_can_total,
            pairs=pair_reports,
            regression_pairs=reg_vs_cand,
        ),
        novelty_breakdown=novelty_out,
    )


def build_default_release_independence_inventories(
    *,
    audit_seed: Optional[int],
    blind_mimo_units: int = 12,
    dev_handover_dims: tuple[int, int] = (18, 8),
    dev_handover_b: int = 12,
    dev_handover_offsets: Sequence[int] = (1, 11, 21),
    hflash_regression_suites: Sequence[str] = (),
    hflash_regression_n: int = 4,
    include_scipy_metadata: bool = True,
) -> tuple[list[ScopeInventory], list[ScopeInventory], list[ScopeInventory]]:
    """Construct materialized dev-reference, public-regression, and release-candidate inventories (#517).

    Used by `release-audit` BEFORE scoring any weights so any materialized overlap between dev
    handover / public regression suites and the sealed release draw suspends the independence claim.
    """
    import hflash
    from aio.blind_audit import TRAIN_SEED_MAX, assert_fresh_audit_seed
    from aio.m2_env import UNIVERSAL_M2_MIXTURE
    from aio.m4.arena import M4_DEV_SEED_BASE
    from hflash.bench.suites import build_suite_batches
    from hflash.plants.prior import Menu

    harsh_menu = Menu(
        rate=(1.45, 0.80, 1.45, 1.85, 0.70),
        pace=1.25,
        move=1.65,
        step=1.65,
        proc=1.60,
        wander=1.80,
        exc=0.35,
        heavy=1.70,
        shift=1.70,
    )

    # 1. Dev reference inventory: DEV linear MIMO handover diagnostic batches
    dev_units: list[UnitFingerprint] = []
    for off in dev_handover_offsets:
        b_dev = hflash.build(
            int(dev_handover_b),
            seed=int(M4_DEV_SEED_BASE + 501_000 + int(off)),
            dims=(int(dev_handover_dims[0]), int(dev_handover_dims[1])),
            mixture=UNIVERSAL_M2_MIXTURE,
            device="cpu",
            dtype=torch.float32,
            permute_slots=True,
            faults=0.65,
            stock_p=0.55,
            iz_p=0.55,
            menu=harsh_menu,
        )
        dev_units.extend(fingerprint_hflash_batch(b_dev))
    ref_scopes = [
        ScopeInventory(
            name="dev_linear_mimo_handover",
            role="dev",
            units=tuple(dev_units),
            simulator="hflash",
        )
    ]

    # 2. Public regression inventories (kept strictly as regression, never counted as fresh blind)
    reg_scopes: list[ScopeInventory] = []
    for sname in hflash_regression_suites:
        s_clean = str(sname).strip()
        if not s_clean:
            continue
        batches = build_suite_batches(s_clean, n_units=int(hflash_regression_n), n_windows=1)
        u_reg: list[UnitFingerprint] = []
        for b_s in batches:
            u_reg.extend(fingerprint_hflash_batch(b_s))
        reg_scopes.append(
            ScopeInventory(
                name=f"public_regression:{s_clean}",
                role="regression",
                units=tuple(u_reg),
            )
        )

    # 3. Candidate release inventories (materialized BEFORE running model scoring)
    cand_scopes: list[ScopeInventory] = []
    if audit_seed is not None:
        seed_ok = assert_fresh_audit_seed(int(audit_seed))
        mimo_configs = (
            ("extreme-6x3-told", (6, 3), 0),
            ("extreme-18x8-told", (18, 8), 1),
            ("extreme-36x15-told", (36, 15), 2),
            ("extreme-18x8-blind", (18, 8), 3),
        )
        mimo_units: list[UnitFingerprint] = []
        for _name, dims, idx in mimo_configs:
            s_i = TRAIN_SEED_MAX + 1 + int(seed_ok) * len(mimo_configs) + idx
            assert_fresh_audit_seed(s_i)
            n_eff = max(2, int(blind_mimo_units) // 2) if dims[0] >= 36 else max(2, int(blind_mimo_units))
            b_rel = hflash.build(
                n_eff,
                seed=s_i,
                dims=dims,
                mixture=UNIVERSAL_M2_MIXTURE,
                device="cpu",
                dtype=torch.float32,
                permute_slots=True,
                faults=0.65,
                stock_p=0.55,
                iz_p=0.55,
                menu=harsh_menu,
            )
            mimo_units.extend(fingerprint_hflash_batch(b_rel))
        cand_scopes.append(
            ScopeInventory(
                name="release_blind_extreme_mimo",
                role="release",
                units=tuple(mimo_units),
                simulator="hflash",
            )
        )
        if include_scipy_metadata:
            scipy_specs = (
                ("ext_cascade_exothermic_cstr", (2, 2)),
                ("ext_coupled_steam_header", (3, 3)),
                ("ext_fouling_multi_evap", (3, 3)),
            )
            scipy_units = tuple(
                UnitFingerprint(
                    exact_sha256=hashlib.sha256(f"scipy:{pname}:{seed_ok}".encode("utf-8")).hexdigest(),
                    canonical_sha256=hashlib.sha256(f"scipy:{pname}:{seed_ok}".encode("utf-8")).hexdigest(),
                    task_schedule_sha256=hashlib.sha256(f"scipy_task:{pname}:{seed_ok}".encode("utf-8")).hexdigest(),
                    simulator="scipy_ode_external",
                    family=pname,
                    dims=pdims,
                )
                for pname, pdims in scipy_specs
            )
            cand_scopes.append(
                ScopeInventory(
                    name="release_external_scipy_ode",
                    role="release",
                    units=scipy_units,
                    simulator="scipy_ode_external",
                )
            )

    return ref_scopes, reg_scopes, cand_scopes


__all__ = [
    "INDEPENDENCE_CHECK_VERSION",
    "NOVELTY_TIERS",
    "ScopeInventory",
    "TrainingCoverage",
    "UnitFingerprint",
    "build_default_release_independence_inventories",
    "classify_unit_novelty",
    "fingerprint_arena_env",
    "fingerprint_hflash_batch",
    "run_pre_eval_independence_check",
    "training_coverage_for_profile",
]
