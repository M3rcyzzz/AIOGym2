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
    ExternalEnv,
    HflashBaselineWrapper,
    audit_external_env,
    checkpoint_provenance,
    compute_external_oracle_anchor,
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
    t0 = time.time()
    make_env, eps, sim_prov = _load_plant(plant_key)
    env0 = make_env()
    cfg = env0.config
    manifest = plant_manifest(cfg, eps)
    m_sha = manifest_sha256(manifest)

    # Check frozen anchor cache validity (requires EXACT manifest SHA-256 match + causal oracle anchor!)
    anchor_blob: dict[str, Any] | None = None
    used_cached_anchors = False
    if anchors_path is not None and anchors_path.is_file() and not save_anchors:
        loaded = json.loads(anchors_path.read_text(encoding="utf-8"))
        cached_plant = loaded.get("plants", {}).get(plant_key) if "plants" in loaded else loaded
        ref_eps_cached = cached_plant.get("reference_episodes", {}) if isinstance(cached_plant, dict) else {}
        if (
            isinstance(cached_plant, dict)
            and cached_plant.get("manifest_sha256") == m_sha
            and all(k in ref_eps_cached for k in ("hold", "static_mpc", "oracle"))
        ):
            anchor_blob = cached_plant
            used_cached_anchors = True
            print(f"[{plant_key}] Loaded verified frozen H5 anchors (manifest {m_sha[:12]})", flush=True)
        else:
            print(f"[{plant_key}] Anchor manifest mismatch or missing causal oracle — recomputing fresh H5 anchors...", flush=True)

    results_by_ctl: dict[str, list[dict[str, Any]]] = {}
    oracle_meta: dict[str, Any] = {}
    if used_cached_anchors and anchor_blob is not None:
        diag = anchor_blob["step_test_diag"]
        audit = audit_external_env(make_env, diag)
        oracle_meta = anchor_blob.get("oracle_meta", {})
        for cname in ("hold", "static_mpc", "oracle"):
            if cname in anchor_blob.get("reference_episodes", {}):
                results_by_ctl[cname] = anchor_blob["reference_episodes"][cname]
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

        print(f"[{plant_key}] Computing causal privileged Oracle MPC (100-point H5 anchor)...", flush=True)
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
            f"[{plant_key}] Causal Oracle MPC anchor_audit={'PASS' if oa.get('passed') else 'FAIL'} | {oa.get('detail', '')}",
            flush=True,
        )

    if not audit["passed"]:
        failed_checks = [c for c in audit["checks"] if not c["passed"]]
        raise RuntimeError(f"[{plant_key}] Referee physics/determinism audit FAILED: {failed_checks}")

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
        "used_cached_anchors": used_cached_anchors,
        "step_test_diag": diag,
        "audit": audit,
        "oracle_meta": oracle_meta,
        "checkpoints": ckpt_meta,
        "summary": summary,
        "reference_episodes": {
            k: results_by_ctl[k] for k in ("hold", "static_mpc", "oracle") if k in results_by_ctl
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
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--save-anchors", action="store_true")
    ap.add_argument("--save-traces", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    labels = list(args.label)
    if not labels and args.ckpt:
        labels = ["aio1"] if len(args.ckpt) == 1 else [f"aio1_{i}" for i in range(len(args.ckpt))]
    if len(labels) != len(args.ckpt):
        raise SystemExit("--label count must match --ckpt count")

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
