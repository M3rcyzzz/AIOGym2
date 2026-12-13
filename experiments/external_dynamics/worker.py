"""Single-simulator isolated worker for authoritative external dynamic regression.

ALWAYS run one simulator (NeqSim JVM OR DWSIM CoreCLR) per OS process to prevent
native runtime teardown conflicts (macOS arm64 JVM + CoreCLR SIGBUS on exit).
Called automatically by `experiments.external_dynamics.regress`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from experiments.external_dynamics.harness import (
    AIO1Wrapper,
    DEFAULT_ANCHORS,
    ExternalEnv,
    HflashBaselineWrapper,
    MANIFEST_SCHEMA_VERSION,
    REFERENCE_LABELS,
    audit_external_env,
    audit_reference_episodes,
    checkpoint_provenance,
    compute_external_oracle_anchor,
    evaluation_labels,
    identify_nominal_model_from_step_tests,
    manifest_sha256,
    plant_manifest,
    run_episode,
    strict_json_dumps,
    summarize_benchmark,
)
from hflash.control.baselines import Hold, StaticMPC


def _load_plant(plant_key: str) -> tuple[Callable[[], ExternalEnv], list, dict[str, Any]]:
    if plant_key == "neqsim":
        from experiments.external_dynamics.neqsim_plant import (
            NeqSimOilGasEnv,
            ensure_java_home,
            neqsim_episodes,
            plant_provenance,
        )

        ensure_java_home()
        make_env = lambda: NeqSimOilGasEnv(dt=5.0, substeps=2)
        eps = neqsim_episodes(steps=180)
        return make_env, eps, plant_provenance()
    if plant_key == "dwsim":
        from experiments.external_dynamics.dwsim_cstr_plant import (
            DwsimCstrEnv,
            dwsim_cstr_episodes,
            plant_provenance,
        )

        make_env = lambda: DwsimCstrEnv(dt=3.0, warmup_steps=260, q0_kw=4000.0)
        eps = dwsim_cstr_episodes(steps=150)
        return make_env, eps, plant_provenance()
    raise ValueError(f"Unsupported external plant key: {plant_key!r} (expected 'neqsim' or 'dwsim')")


def _verify_controller_isolation(ctl: Any) -> None:
    """Assert controller object holds no reference to any ExternalEnv or simulator runtime."""
    for attr, val in vars(ctl).items():
        if isinstance(val, ExternalEnv):
            raise AssertionError(f"Zero-leakage violation: controller.{attr} holds ExternalEnv reference")


def run_plant_worker(
    plant_key: str,
    *,
    ckpt_paths: list[str],
    labels: list[str],
    device: str = "mps",
    include_blind: bool = False,
    anchors_path: Path | None = None,
    save_anchors: bool = False,
    save_traces: bool = False,
) -> dict[str, Any]:
    if len(ckpt_paths) != len(labels):
        raise ValueError("--label count must match --ckpt count")
    evaluation_labels(labels, include_blind=include_blind)
    if anchors_path is None:
        anchors_path = DEFAULT_ANCHORS
    if not save_anchors and not anchors_path.is_file():
        raise ValueError(f"Missing frozen references: {anchors_path}. Run regress --refresh-anchors to create them.")
    t0 = time.time()
    make_env, eps, sim_prov = _load_plant(plant_key)
    env0 = make_env()
    cfg = env0.config
    manifest = plant_manifest(cfg, eps)
    m_sha = manifest_sha256(manifest)

    # The manifest covers the plant and setpoints. Validate the cached results separately.
    results_by_ctl: dict[str, list[dict[str, Any]]] = {}
    if not save_anchors:
        loaded = json.loads(anchors_path.read_text(encoding="utf-8"))
        anchor_blob = loaded["plants"].get(plant_key) if "plants" in loaded else loaded
        if not isinstance(anchor_blob, dict) or anchor_blob.get("plant_key") != plant_key:
            raise ValueError(f"[{plant_key}] Missing frozen plant in {anchors_path}. Use --refresh-anchors to rebuild.")
        cached_schema = (anchor_blob.get("manifest") or {}).get("schema_version")
        if cached_schema != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"[{plant_key}] Frozen anchor manifest schema_version={cached_schema!r} != {MANIFEST_SCHEMA_VERSION} "
                "(legacy anchors without disturbance-schedule binding cannot be auto-reused). "
                "Keep legacy anchors as history and run regress --refresh-anchors to write a new v4 anchor file."
            )
        if anchor_blob.get("manifest_sha256") != m_sha:
            raise ValueError(
                f"[{plant_key}] Frozen manifest mismatch (cached={anchor_blob.get('manifest_sha256')}, current={m_sha}). "
                "Check the simulator and initial state, or explicitly run regress --refresh-anchors with a new path."
            )
        if (
            anchor_blob.get("simulator_provenance") != sim_prov
            or manifest_sha256(anchor_blob.get("manifest", {})) != m_sha
            or anchor_blob.get("audit", {}).get("passed") is not True
            or anchor_blob.get("oracle_meta", {}).get("anchor_audit", {}).get("passed") is not True
        ):
            raise ValueError(f"[{plant_key}] Invalid frozen anchor provenance or audit. Use --refresh-anchors to rebuild.")
        refs = anchor_blob.get("reference_episodes", {})
        expected = [ep.name for ep in eps]
        for name in REFERENCE_LABELS:
            # The H5 score pairs by position, so order matters as well as membership.
            if [row.get("episode") for row in refs.get(name, [])] != expected:
                raise ValueError(f"[{plant_key}] Frozen {name} episodes do not match the manifest order")
            results_by_ctl[name] = refs[name]
        verified = audit_reference_episodes(refs["hold"], refs["static_mpc"], refs["oracle"])
        if not verified["passed"]:
            raise ValueError(f"[{plant_key}] Frozen anchor audit FAILED: {verified['detail']}")
        print(f"[{plant_key}] Loaded verified frozen H5 anchors (manifest {m_sha[:12]})", flush=True)
        diag = anchor_blob["step_test_diag"]
        audit = audit_external_env(make_env, diag)
        oracle_meta = anchor_blob["oracle_meta"]
    else:
        print(f"[{plant_key}] Running black-box t=0 commissioning step tests...", flush=True)
        nom, diag = identify_nominal_model_from_step_tests(make_env, horizon=60, step_slew_mult=1.0)
        audit = audit_external_env(make_env, diag)
        print(
            f"[{plant_key}] Referee audit passed={audit['passed']} | "
            + ", ".join(f"{c['name']}={'PASS' if c['passed'] else 'FAIL'}" for c in audit["checks"]),
            flush=True,
        )
        ref_ctls = {
            "hold": HflashBaselineWrapper(Hold(), paired=True),
            "static_mpc": HflashBaselineWrapper(StaticMPC(nom, horizon=60, move_suppression=1.0, use_dv_ff=False), paired=True),
        }
        for cname, ctl in ref_ctls.items():
            _verify_controller_isolation(ctl)
            print(f"[{plant_key}] Running anchor controller: {cname} ({len(eps)} eps)...", flush=True)
            ep_res = []
            for ep in eps:
                r = run_episode(make_env, ctl, ep)
                if not save_traces:
                    r.pop("trace", None)
                ep_res.append(r)
            results_by_ctl[cname] = ep_res

        print(f"[{plant_key}] Computing the per-episode Oracle reference (100-point H5 anchor)...", flush=True)
        oracle_eps, oracle_meta = compute_external_oracle_anchor(
            make_env,
            nom,
            eps,
            static_mpc_eps=results_by_ctl["static_mpc"],
            hold_eps=results_by_ctl["hold"],
            horizon=60,
            save_traces=save_traces,
        )
        results_by_ctl["oracle"] = oracle_eps
        oa = oracle_meta.get("anchor_audit", {})
        print(
            f"[{plant_key}] Oracle anchor_audit={'PASS' if oa.get('passed') else 'FAIL'} | {oa.get('detail', '')}",
            flush=True,
        )

    if not audit["passed"]:
        failed_checks = [c for c in audit["checks"] if not c["passed"]]
        raise RuntimeError(f"[{plant_key}] Referee physics/determinism audit FAILED: {failed_checks}")
    if oracle_meta.get("anchor_audit", {}).get("passed") is not True:
        raise RuntimeError(f"[{plant_key}] Oracle anchor audit FAILED: {oracle_meta.get('anchor_audit')}")

    ckpt_meta: dict[str, Any] = {}
    for ckpt_str, label in zip(ckpt_paths, labels):
        print(f"[{plant_key}] Evaluating checkpoint '{label}' ({ckpt_str}) on {device}...", flush=True)
        wrapper = AIO1Wrapper(ckpt_str, device=device, blind=False)
        _verify_controller_isolation(wrapper)
        ckpt_meta[label] = checkpoint_provenance(ckpt_str, wrapper.ck)
        ep_res = []
        for ep in eps:
            r = run_episode(make_env, wrapper, ep)
            if not save_traces:
                r.pop("trace", None)
            ep_res.append(r)
            print(
                f"  [{plant_key}:{label}] {ep.name:22s}: loss={r['mean_loss']:7.3f} | "
                f"in_spec={r['in_spec_pct']:5.1f}% | viol={r['zone_viol_pct']:4.1f}% | "
                f"safe={r['safe']} | {r['wall_s']:.1f}s"
                + (f" [{r['fail_msg']}]" if r["fail_msg"] else ""),
                flush=True,
            )
        results_by_ctl[label] = ep_res

        if include_blind:
            b_label = f"{label}_blind"
            wrapper_b = AIO1Wrapper(ckpt_str, device=device, blind=True)
            _verify_controller_isolation(wrapper_b)
            ep_res_b = []
            for ep in eps:
                r = run_episode(make_env, wrapper_b, ep)
                if not save_traces:
                    r.pop("trace", None)
                ep_res_b.append(r)
                print(
                    f"  [{plant_key}:{b_label}] {ep.name:22s}: loss={r['mean_loss']:7.3f} | "
                    f"in_spec={r['in_spec_pct']:5.1f}% | viol={r['zone_viol_pct']:4.1f}% | "
                    f"safe={r['safe']} | {r['wall_s']:.1f}s"
                    + (f" [{r['fail_msg']}]" if r["fail_msg"] else ""),
                    flush=True,
                )
            results_by_ctl[b_label] = ep_res_b

    summary = summarize_benchmark(results_by_ctl)
    payload: dict[str, Any] = {
        "plant_key": plant_key,
        "plant_name": cfg.name,
        "simulator_provenance": sim_prov,
        "manifest_sha256": m_sha,
        "manifest": manifest,
        "used_cached_anchors": not save_anchors,
        "step_test_diag": diag,
        "audit": audit,
        "oracle_meta": oracle_meta,
        "checkpoints": ckpt_meta,
        "summary": summary,
        "reference_episodes": {
            k: results_by_ctl[k] for k in REFERENCE_LABELS
        },
        "wall_s": round(time.time() - t0, 2),
    }
    if save_traces:
        payload["traces"] = {
            cname: {r["episode"]: r["trace"] for r in eps_r if "trace" in r}
            for cname, eps_r in results_by_ctl.items()
        }
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single-simulator worker for external dynamic regression.")
    ap.add_argument("--plant", required=True, choices=("neqsim", "dwsim"))
    ap.add_argument("--ckpt", action="append", default=[], help="Checkpoint path(s) to evaluate")
    ap.add_argument("--label", action="append", default=[], help="Label(s) matching --ckpt")
    ap.add_argument("--device", default="cpu", choices=("cuda", "mps", "cpu"))
    ap.add_argument("--include-blind", action="store_true")
    ap.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    ap.add_argument("--save-anchors", action="store_true", help="Compute fresh references for the parent CLI to validate")
    ap.add_argument("--save-traces", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.resolve() == args.anchors.resolve():
        ap.error("--out cannot overwrite --anchors")

    labels = list(args.label)
    if not labels and args.ckpt:
        labels = ["aio1"] if len(args.ckpt) == 1 else [f"aio1_{i}" for i in range(len(args.ckpt))]
    if len(labels) != len(args.ckpt):
        ap.error("--label count must match --ckpt count")
    try:
        evaluation_labels(labels, include_blind=args.include_blind)
    except ValueError as exc:
        ap.error(str(exc))

    payload = run_plant_worker(
        args.plant,
        ckpt_paths=args.ckpt,
        labels=labels,
        device=args.device,
        include_blind=args.include_blind,
        anchors_path=args.anchors,
        save_anchors=args.save_anchors,
        save_traces=args.save_traces,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(strict_json_dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
