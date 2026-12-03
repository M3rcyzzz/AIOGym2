"""Authoritative held-out external dynamic regression CLI (NeqSim 3.30.0 + DWSIM 10.3.0).

Guarantees:
  1. Strict zero-training-leakage isolation (verified by `tests/test_external_dynamics_isolation.py`).
  2. Subprocess runtime isolation: NeqSim (JVM) and DWSIM (CoreCLR) NEVER share a process.
  3. Built-in 5-gate referee physics & determinism audit on every run.
  4. Tamper-evident SHA-256 manifest fingerprinting for frozen AIOGym-Bench H5 anchors (`Hold=0`, `StaticMPC`, `Causal Oracle MPC=100`).
  5. Hard regression gates: 100% safety (zero trips/crashes), strictly better than Hold, and optional
     non-regression check against a saved baseline report (`--compare`).

Example:
  ~/.cache/aiogym-extval/venv/bin/python -m experiments.external_dynamics.regress \\
      --ckpt path/to/checkpoint.pt \\
      --anchors experiments/external_dynamics/anchors.json \\
      --out experiments/external_dynamics/latest_regression.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from experiments.external_dynamics.harness import strict_json_dumps

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANCHORS = Path(__file__).resolve().parent / "anchors.json"


def _git_provenance() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        try:
            out = subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:
            return ""

    head = _run(["git", "rev-parse", "HEAD"])
    short = _run(["git", "rev-parse", "--short", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain", "--", "aio/", "hflash/", "experiments/external_dynamics/"]))
    return {"head": head, "short": short, "branch": branch, "dirty_core": dirty}


def _run_plant_subprocess(
    plant_key: str,
    *,
    ckpt_paths: list[str],
    labels: list[str],
    device: str,
    include_blind: bool,
    anchors_path: Path | None,
    save_anchors: bool,
    save_traces: bool,
    out_path: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "experiments.external_dynamics.worker",
        "--plant",
        plant_key,
        "--device",
        device,
        "--out",
        str(out_path),
    ]
    for c, l in zip(ckpt_paths, labels):
        cmd.extend(["--ckpt", str(Path(c).expanduser().resolve()), "--label", l])
    if include_blind:
        cmd.append("--include-blind")
    if anchors_path is not None:
        cmd.extend(["--anchors", str(anchors_path)])
    if save_anchors:
        cmd.append("--save-anchors")
    if save_traces:
        cmd.append("--save-traces")

    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker subprocess for '{plant_key}' exited with code {proc.returncode}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def evaluate_gates(
    plants_payload: dict[str, dict[str, Any]],
    eval_labels: list[str],
    *,
    compare_blob: dict[str, Any] | None = None,
    compare_label: str | None = None,
    max_regress_pct: float = 10.0,
    allow_unsafe: bool = False,
) -> dict[str, Any]:
    """Evaluate authoritative PASS/FAIL regression gates across all plants & evaluated checkpoints."""
    gates: list[dict[str, Any]] = []
    diffs: dict[str, Any] = {}

    for pkey, pdata in plants_payload.items():
        audit_ok = bool(pdata.get("audit", {}).get("passed", False))
        gates.append(
            {
                "gate": f"{pkey}:referee_audit",
                "passed": audit_ok,
                "detail": "all 5 physics/determinism checks passed" if audit_ok else "referee audit FAILED",
            }
        )
        summary = pdata.get("summary", {})
        for label in eval_labels:
            if label not in summary:
                gates.append({"gate": f"{pkey}:{label}:present", "passed": False, "detail": "missing from summary"})
                continue
            s = summary[label]
            safe_ok = allow_unsafe or float(s["safe_pct"]) >= 100.0
            gates.append(
                {
                    "gate": f"{pkey}:{label}:safety_100pct",
                    "passed": safe_ok,
                    "detail": f"safe={s['safe_pct']:.1f}%",
                }
            )
            beats_hold = float(s["loss_reduction_vs_hold_pct"]) > 0.0
            gates.append(
                {
                    "gate": f"{pkey}:{label}:beats_hold",
                    "passed": beats_hold,
                    "detail": f"loss={s['mean_loss']:.3f} ({s['loss_reduction_vs_hold_pct']:+.1f}% vs Hold)",
                }
            )

            if compare_blob is not None:
                prev_plant = compare_blob.get("plants", {}).get(pkey, {})
                prev_sum = prev_plant.get("summary", {})
                # Compare against explicit compare_label, same label, 'aio1', or first non-anchor model label
                non_ref = [k for k in prev_sum if k not in ("hold", "static_mpc", "oracle") and not k.endswith("_blind")]
                if compare_label and compare_label in prev_sum:
                    prev_label = compare_label
                elif label in prev_sum:
                    prev_label = label
                elif "aio1" in prev_sum:
                    prev_label = "aio1"
                elif non_ref:
                    prev_label = non_ref[0]
                else:
                    prev_label = None
                if prev_label is not None:
                    ps = prev_sum[prev_label]
                    prev_m_sha = prev_plant.get("manifest_sha256")
                    curr_m_sha = pdata.get("manifest_sha256")
                    manifest_match = (prev_m_sha == curr_m_sha)
                    d_loss = round(float(s["mean_loss"]) - float(ps["mean_loss"]), 3)
                    d_spec = round(float(s["in_spec_pct"]) - float(ps["in_spec_pct"]), 1)
                    d_viol = round(float(s["zone_viol_pct"]) - float(ps["zone_viol_pct"]), 1)
                    d_safe = round(float(s["safe_pct"]) - float(ps["safe_pct"]), 1)
                    rel_pct = 100.0 * d_loss / max(float(ps["mean_loss"]), 1e-6)
                    ep_prev = {e["episode"]: e for e in ps.get("per_episode", [])}
                    ep_diffs = []
                    for e in s.get("per_episode", []):
                        pe = ep_prev.get(e["episode"])
                        if pe:
                            ep_diffs.append(
                                {
                                    "episode": e["episode"],
                                    "prev_loss": pe["mean_loss"],
                                    "curr_loss": e["mean_loss"],
                                    "delta_loss": round(e["mean_loss"] - pe["mean_loss"], 3),
                                    "prev_safe": pe["safe"],
                                    "curr_safe": e["safe"],
                                }
                            )
                    diffs[f"{pkey}:{label}"] = {
                        "compared_to": prev_label,
                        "manifest_match": manifest_match,
                        "prev_loss": ps["mean_loss"],
                        "curr_loss": s["mean_loss"],
                        "delta_loss": d_loss,
                        "delta_loss_pct": round(rel_pct, 1),
                        "delta_in_spec_pct": d_spec,
                        "delta_zone_viol_pct": d_viol,
                        "delta_safe_pct": d_safe,
                        "per_episode": ep_diffs,
                    }
                    non_reg_ok = manifest_match and (d_safe >= 0.0) and (rel_pct <= max_regress_pct)
                    gates.append(
                        {
                            "gate": f"{pkey}:{label}:non_regression",
                            "passed": bool(non_reg_ok),
                            "detail": (
                                f"manifest_match={manifest_match}, d_loss={d_loss:+.3f} ({rel_pct:+.1f}%, limit <= +{max_regress_pct:.1f}%), "
                                f"d_safe={d_safe:+.1f}%"
                            ),
                        }
                    )

    return {"passed": all(g["passed"] for g in gates), "gates": gates, "diffs": diffs}


def format_report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    git = report.get("git", {})
    lines.append(
        f"# External Dynamic Regression Report (`{git.get('short', '?')}`{' dirty' if git.get('dirty_core') else ''}, "
        f"{report.get('timestamp_utc', '')})"
    )
    lines.append(f"Overall Gate: **{'PASS' if report['verdict']['passed'] else 'FAIL'}**")
    lines.append("")

    display_names = {
        "hold": "不动 (0 分锚点)",
        "static_mpc": "静态模型MPC",
        "oracle": "oracle MPC (100 分锚点)",
    }

    for pkey, pdata in report["plants"].items():
        lines.append(f"## {pdata['plant_name']} (`{pkey}`, manifest `{pdata['manifest_sha256'][:12]}`)")
        lines.append("| 控制器 | AIOGym Bench 0–100 分 | 平均 Loss | 较不动降幅 | 达标率 | 越限率 | 安全率 | 反向率 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for cname, s in pdata["summary"].items():
            dname = display_names.get(cname, f"模型 ({cname})")
            h5_s = f"{s['aiogym_score']:.1f}" if s.get("aiogym_score") is not None else "—"
            lines.append(
                f"| {dname} | {h5_s} | {s['mean_loss']:.3f} | {s['loss_reduction_vs_hold_pct']:.1f}% | "
                f"{s['in_spec_pct']:.1f}% | {s['zone_viol_pct']:.1f}% | "
                f"{s['safe_pct']:.1f}% | {s['reversal_pct']:.1f}% |"
            )
        lines.append("")

    if report["verdict"].get("diffs"):
        lines.append("## Regression Diff vs Baseline")
        for key, d in report["verdict"]["diffs"].items():
            lines.append(
                f"- `{key}` vs `{d['compared_to']}` (manifest_match={d['manifest_match']}): "
                f"loss `{d['prev_loss']:.3f} -> {d['curr_loss']:.3f}` (`{d['delta_loss']:+.3f}`, `{d['delta_loss_pct']:+.1f}%`), "
                f"in-spec `{d['delta_in_spec_pct']:+.1f}%`, viol `{d['delta_zone_viol_pct']:+.1f}%`, safe `{d['delta_safe_pct']:+.1f}%`"
            )
        lines.append("")

    lines.append("## Gates")
    for g in report["verdict"]["gates"]:
        lines.append(f"- [{'PASS' if g['passed'] else 'FAIL'}] `{g['gate']}`: {g['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Authoritative zero-leakage external dynamic regression suite.")
    ap.add_argument("--plants", default="neqsim,dwsim", help="Comma-separated plants: neqsim,dwsim")
    ap.add_argument("--ckpt", action="append", default=[], help="Model checkpoint (.pt) to evaluate (repeatable)")
    ap.add_argument("--label", action="append", default=[], help="Display label(s) matching --ckpt")
    ap.add_argument("--device", default="cpu", choices=("cuda", "mps", "cpu"))
    ap.add_argument("--include-blind", action="store_true", help="Also evaluate unpaired/blind mode per checkpoint")
    ap.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS, help="Frozen reference anchor cache JSON")
    ap.add_argument("--refresh-anchors", action="store_true", help="Recompute and overwrite frozen anchors JSON")
    ap.add_argument("--compare", type=Path, default=None, help="Previous regression JSON to diff & gate against")
    ap.add_argument("--compare-label", default=None, help="Specific controller label inside --compare JSON")
    ap.add_argument("--max-regress-pct", type=float, default=10.0, help="Max allowed relative loss regression (%)")
    ap.add_argument("--allow-unsafe", action="store_true", help="Diagnostic mode: do not fail exit code on <100% safety")
    ap.add_argument("--save-traces", action="store_true", help="Include full step-by-step traces in output JSON")
    ap.add_argument("--out", type=Path, default=None, help="Write structured JSON regression report here")
    args = ap.parse_args(argv)

    plant_keys = [p.strip() for p in args.plants.split(",") if p.strip()]
    for p in plant_keys:
        if p not in ("neqsim", "dwsim"):
            raise SystemExit(f"Unknown plant {p!r}; expected neqsim and/or dwsim")

    labels = list(args.label)
    if not labels and args.ckpt:
        labels = ["aio1"] if len(args.ckpt) == 1 else [f"aio1_{i}" for i in range(len(args.ckpt))]
    if len(labels) != len(args.ckpt):
        raise SystemExit("--label count must match --ckpt count")

    t0 = time.time()
    plants_payload: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="extdyn_regress_") as tmpdir:
        for pkey in plant_keys:
            out_p = Path(tmpdir) / f"{pkey}.json"
            print(f"\n=== Launching isolated subprocess worker for '{pkey}' ===", flush=True)
            plants_payload[pkey] = _run_plant_subprocess(
                pkey,
                ckpt_paths=args.ckpt,
                labels=labels,
                device=args.device,
                include_blind=args.include_blind,
                anchors_path=args.anchors,
                save_anchors=args.refresh_anchors,
                save_traces=args.save_traces,
                out_path=out_p,
            )

    # Save/update frozen anchors JSON if requested or if anchors file doesn't exist yet
    if args.anchors is not None and (args.refresh_anchors or not args.anchors.is_file()):
        existing = json.loads(args.anchors.read_text(encoding="utf-8")) if args.anchors.is_file() else {"plants": {}}
        existing["schema_version"] = 2
        existing["updated_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing["git"] = _git_provenance()
        for pkey, pdata in plants_payload.items():
            # Strip traces from anchors to keep anchors.json crisp and fast to load
            ref_eps = {
                cname: [{k: v for k, v in ep.items() if k != "trace"} for ep in eps_r]
                for cname, eps_r in pdata.get("reference_episodes", {}).items()
            }
            existing["plants"][pkey] = {
                "plant_key": pkey,
                "plant_name": pdata["plant_name"],
                "simulator_provenance": pdata["simulator_provenance"],
                "manifest_sha256": pdata["manifest_sha256"],
                "manifest": pdata["manifest"],
                "step_test_diag": pdata["step_test_diag"],
                "audit": pdata["audit"],
                "oracle_meta": pdata.get("oracle_meta", {}),
                "reference_episodes": ref_eps,
                "reference_summary": {
                    k: pdata["summary"][k] for k in ("hold", "static_mpc", "oracle") if k in pdata["summary"]
                },
            }
        args.anchors.parent.mkdir(parents=True, exist_ok=True)
        args.anchors.write_text(strict_json_dumps(existing), encoding="utf-8")
        print(f"\nSaved frozen reference anchors to {args.anchors}", flush=True)

    compare_blob = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare is not None else None
    verdict = evaluate_gates(
        plants_payload,
        labels,
        compare_blob=compare_blob,
        compare_label=args.compare_label,
        max_regress_pct=args.max_regress_pct,
        allow_unsafe=args.allow_unsafe,
    )

    # Strip duplicated reference_episodes from main report to keep it clean and readable
    clean_plants = {
        pkey: {k: v for k, v in pdata.items() if k != "reference_episodes"}
        for pkey, pdata in plants_payload.items()
    }
    report = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": _git_provenance(),
        "total_wall_s": round(time.time() - t0, 2),
        "plants": clean_plants,
        "verdict": verdict,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(strict_json_dumps(report), encoding="utf-8")
        print(f"Saved regression report to {args.out}", flush=True)

    print("\n" + format_report_markdown(report), flush=True)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
