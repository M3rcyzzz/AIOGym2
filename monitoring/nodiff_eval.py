"""Authoritative 3-arena zero-leakage milestone evaluator for Stage 12 (`monitoring.nodiff_eval`).

Evaluates any checkpoint (and optional baseline comparison checkpoint, e.g. Stage 10 r510) on:
  1. Arena 1: H5 7D diagnostic slices (`build_val_slices_v2`) + `step_load_shock` slice
     (paired against `SIMCPI` and `StaticMPC` on the exact same batches & seeds) + optional
     internal 3-size unseen (`aio.train --score`).
  2. Arena 2: `mech-heldout` (all 14 MIT permanent held-out families) + `mech-industrial`
     (6 contrib industrial families incl. TEP, VAM, GasLib, Refrig, Badgwell) via official
     `hflash.PublicRunner` paired against `SIMCPI` and `StaticMPC`.
  3. Arena 3: Optional external black-box hook (`--external-cmd`) for NeqSim 3.30.0 (5x5) +
     DWSIM 10.3.0 (5x3) regression results.

Enforces Mercy's zero-Mac-compute rule by construction: refuses to run on macOS (`darwin`)
unless `--allow-cpu-smoke` is explicitly passed for tiny unit tests.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch

import hflash
from aio import net as N
from aio.hflash_adapter import HflashPolicyAdapter
from hflash.bench.runner import PublicRunner, RolloutResult
from hflash.control.baselines import Hold, SIMCPI, StaticMPC


def _clean_float(x: float) -> Optional[float]:
    v = float(x)
    return round(v, 5) if math.isfinite(v) else None


def _ratio(num: float, den: float) -> Optional[float]:
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 1e-12:
        return None
    return round(num / den, 4)


def _unit_fail_vec(res: RolloutResult) -> torch.Tensor:
    ft = (res.failed | res.tripped).detach().bool().cpu()
    return ft.any(dim=0) if ft.ndim >= 2 else ft


def _summarize_result(res: RolloutResult, *, ref_pid: Optional[RolloutResult] = None, ref_mpc: Optional[RolloutResult] = None) -> dict[str, Any]:
    ul = res.unit_losses.detach().float().cpu()
    mean_loss = float(ul.mean().item())
    med_loss = float(ul.median().item())
    fail_rate = float(_unit_fail_vec(res).float().mean().item())
    out: dict[str, Any] = dict(
        mean_loss=_clean_float(mean_loss),
        median_loss=_clean_float(med_loss),
        safe_pct=_clean_float(float(res.safe_pct)),
        in_spec_pct=_clean_float(float(res.in_spec_pct)),
        fail_rate=_clean_float(fail_rate),
        n_units=int(ul.numel()),
    )
    if ref_pid is not None:
        pid_ul = ref_pid.unit_losses.detach().float().cpu()
        pid_mean = float(pid_ul.mean().item())
        out["pid_mean_loss"] = _clean_float(pid_mean)
        out["vs_pid"] = _ratio(mean_loss, pid_mean)
        out["win_vs_pid"] = _clean_float(float((ul < pid_ul).float().mean().item()))
    if ref_mpc is not None:
        mpc_ul = ref_mpc.unit_losses.detach().float().cpu()
        mpc_mean = float(mpc_ul.mean().item())
        out["static_mpc_mean_loss"] = _clean_float(mpc_mean)
        out["vs_static_mpc"] = _ratio(mean_loss, mpc_mean)
        out["win_vs_static_mpc"] = _clean_float(float((ul < mpc_ul).float().mean().item()))
    return out


@torch.no_grad()
def eval_batch_paired(
    batches: list[hflash.ProcessBatch],
    net: torch.nn.Module,
    *,
    device: torch.device,
    steps: int,
    unpaired: bool = False,
    run_pid: bool = True,
    run_static_mpc: bool = True,
    mpc_horizon: int = 60,
) -> dict[str, Any]:
    """Run paired zero-leakage `PublicRunner` evaluation of `net`, `SIMCPI`, and `StaticMPC` on `batches`."""
    runner = PublicRunner(unpaired=unpaired)
    b0 = batches[0]
    is_mech = len(getattr(b0, "mech_groups", ())) > 0
    # Keep mech ODE batches on CPU if CPU requested, or target device for fast GPU batching
    sim_batches = [b.to(device) if (not is_mech and b.device != device) else b for b in batches]

    pol = HflashPolicyAdapter(net, device=device, stay=True, paired=(not unpaired))
    res_net = runner.run(sim_batches, pol, steps=steps)

    res_pid = None
    if run_pid and not unpaired:
        pid = SIMCPI.from_batch(sim_batches[0], horizon=mpc_horizon, auto_horizon=True)
        res_pid = runner.run(sim_batches, pid, steps=steps)

    res_mpc = None
    if run_static_mpc:
        mpc = StaticMPC.from_batch(sim_batches[0], horizon=mpc_horizon, auto_horizon=True)
        res_mpc = runner.run(sim_batches, mpc, steps=steps)

    summary = _summarize_result(res_net, ref_pid=res_pid, ref_mpc=res_mpc)

    # Per-plant breakdown when mechanistic plant_names exist
    plant_names = b0.meta.get("plant_names") if isinstance(b0.meta, dict) else None
    if plant_names is not None and len(plant_names) == int(res_net.unit_losses.numel()):
        by_fam: dict[str, dict[str, list[float]]] = {}
        ul_m = res_net.unit_losses.detach().float().cpu().tolist()
        fl_m = _unit_fail_vec(res_net).float().tolist()
        ul_p = res_pid.unit_losses.detach().float().cpu().tolist() if res_pid is not None else None
        ul_s = res_mpc.unit_losses.detach().float().cpu().tolist() if res_mpc is not None else None
        for idx, pname in enumerate(plant_names):
            rec = by_fam.setdefault(str(pname), dict(model=[], fail=[], pid=[], mpc=[]))
            rec["model"].append(float(ul_m[idx]))
            rec["fail"].append(float(fl_m[idx]))
            if ul_p is not None:
                rec["pid"].append(float(ul_p[idx]))
            if ul_s is not None:
                rec["mpc"].append(float(ul_s[idx]))
        fam_out: dict[str, Any] = {}
        for pname, rec in sorted(by_fam.items()):
            mm = sum(rec["model"]) / len(rec["model"])
            entry: dict[str, Any] = dict(
                mean_loss=_clean_float(mm),
                fail_rate=_clean_float(sum(rec["fail"]) / len(rec["fail"])),
                n=len(rec["model"]),
            )
            if rec["pid"]:
                pm = sum(rec["pid"]) / len(rec["pid"])
                entry["pid_mean_loss"] = _clean_float(pm)
                entry["vs_pid"] = _ratio(mm, pm)
            if rec["mpc"]:
                sm = sum(rec["mpc"]) / len(rec["mpc"])
                entry["static_mpc_mean_loss"] = _clean_float(sm)
                entry["vs_static_mpc"] = _ratio(mm, sm)
            fam_out[pname] = entry
        summary["by_family"] = fam_out

    return summary


def _merge_cached_baselines(summary: dict[str, Any], cached: dict[str, Any], *, label: str) -> dict[str, Any]:
    """Attach frozen PID / StaticMPC / reference-model metrics from a strictly matched baseline JSON."""
    if not isinstance(cached, dict):
        raise ValueError(f"cached baseline missing section {label!r}")
    if int(cached.get("n_units", -1)) != int(summary.get("n_units", -2)):
        raise ValueError(
            f"baseline n_units mismatch on {label!r}: cached={cached.get('n_units')} vs current={summary.get('n_units')}"
        )
    mm = summary.get("mean_loss")
    ref_m = cached.get("mean_loss")
    if ref_m is not None:
        summary["ref_model_mean_loss"] = _clean_float(float(ref_m))
        if mm is not None:
            summary["vs_ref_model"] = _ratio(float(mm), float(ref_m))
    if cached.get("pid_mean_loss") is not None:
        pm = float(cached["pid_mean_loss"])
        summary["pid_mean_loss"] = _clean_float(pm)
        if mm is not None:
            summary["vs_pid"] = _ratio(float(mm), pm)
    if cached.get("static_mpc_mean_loss") is not None:
        sm = float(cached["static_mpc_mean_loss"])
        summary["static_mpc_mean_loss"] = _clean_float(sm)
        if mm is not None:
            summary["vs_static_mpc"] = _ratio(float(mm), sm)
    if isinstance(summary.get("by_family"), dict) and isinstance(cached.get("by_family"), dict):
        for pname, entry in summary["by_family"].items():
            cf = cached["by_family"].get(pname)
            if not isinstance(cf, dict):
                continue
            if int(cf.get("n", -1)) != int(entry.get("n", -2)):
                raise ValueError(f"baseline family count mismatch on {label}.{pname}: cached={cf.get('n')} vs current={entry.get('n')}")
            em = entry.get("mean_loss")
            if cf.get("mean_loss") is not None:
                entry["ref_model_mean_loss"] = _clean_float(float(cf["mean_loss"]))
                if em is not None:
                    entry["vs_ref_model"] = _ratio(float(em), float(cf["mean_loss"]))
            if cf.get("pid_mean_loss") is not None:
                pm = float(cf["pid_mean_loss"])
                entry["pid_mean_loss"] = _clean_float(pm)
                if em is not None:
                    entry["vs_pid"] = _ratio(float(em), pm)
            if cf.get("static_mpc_mean_loss") is not None:
                sm = float(cf["static_mpc_mean_loss"])
                entry["static_mpc_mean_loss"] = _clean_float(sm)
                if em is not None:
                    entry["vs_static_mpc"] = _ratio(float(em), sm)
    return summary


def run_eval(argv: Optional[list[str]] = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Authoritative 3-arena zero-leakage milestone evaluator for Stage 12.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Checkpoint (.pt) or released directory to evaluate")
    ap.add_argument("--out", type=Path, required=True, help="Output strict JSON report path")
    ap.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'")
    ap.add_argument("--amp", action="store_true", help="Enable BF16 AMP on CUDA inside SeqAIO")
    ap.add_argument("--slices-n", type=int, default=24, help="Episodes per H5 7D + shock slice")
    ap.add_argument("--slices-steps", type=int, default=360, help="Steps per H5 slice window")
    ap.add_argument("--mech-heldout-n", type=int, default=28, help="Units for mech-heldout (14 families; multiple of 14 recommended)")
    ap.add_argument("--mech-industrial-n", type=int, default=12, help="Units for mech-industrial (6 contrib families incl. TEP)")
    ap.add_argument("--mech-windows", type=int, default=1, help="Windows per mechanistic suite")
    ap.add_argument("--mech-steps", type=int, default=360, help="Steps per mechanistic window")
    ap.add_argument("--baselines-from", type=Path, default=None, help="Reuse frozen SIMCPI/StaticMPC baselines from a matching prior nodiff_eval JSON (~8x faster)")
    ap.add_argument("--skip-slices", action="store_true")
    ap.add_argument("--skip-mech-heldout", action="store_true")
    ap.add_argument("--skip-mech-industrial", action="store_true")
    ap.add_argument("--internal-score", action="store_true", help="Also run internal 3-size `aio.train --score`")
    ap.add_argument("--external-cmd", type=str, default="", help="Optional shell command for external NeqSim+DWSIM regression")
    ap.add_argument("--allow-cpu-smoke", action="store_true", help="Allow tiny macOS CPU smoke in unit tests ONLY")
    a = ap.parse_args(argv)

    if sys.platform == "darwin" and not a.allow_cpu_smoke:
        raise RuntimeError(
            "Zero-Mac-compute policy: monitoring.nodiff_eval must run on a GPU host (baolong / Colab / daytime guomao), "
            "not macOS! Pass --allow-cpu-smoke ONLY for tiny pytest unit tests."
        )

    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
    t0 = time.time()

    cached_arenas: Optional[dict[str, Any]] = None
    if a.baselines_from is not None:
        raw_base = json.loads(a.baselines_from.read_text(encoding="utf-8"))
        if raw_base.get("schema") != "aiogym-nodiff-eval-v1" or not isinstance(raw_base.get("arenas"), dict):
            raise ValueError(f"invalid --baselines-from file: {a.baselines_from}")
        cached_arenas = raw_base["arenas"]

    if a.ckpt.is_dir():
        net = N.released(a.ckpt, device=str(device))
        ck_meta: dict[str, Any] = dict(path=str(a.ckpt), format="released")
    else:
        net, ck = N.load(a.ckpt, device=str(device))
        ck_meta = dict(
            path=str(a.ckpt),
            iter=ck.get("iter"),
            updates=ck.get("updates"),
            samples=ck.get("samples"),
            hours=ck.get("hours"),
            mode=(ck.get("config") or {}).get("mode"),
        )
    if hasattr(net, "amp"):
        net.amp = bool(a.amp and device.type == "cuda")

    report: dict[str, Any] = dict(
        schema="aiogym-nodiff-eval-v1",
        evaluated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        device=str(device),
        checkpoint=ck_meta,
        baselines_from=str(a.baselines_from) if a.baselines_from is not None else None,
        arenas={},
    )

    def _log(msg: str) -> None:
        print(f"[nodiff_eval +{time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)

    # Arena 1A: H5 7D diagnostic slices + step_load_shock slice (seed 2_000_000..2_009_000, disjoint from training >=10M)
    if not a.skip_slices:
        slices = hflash.build_val_slices_v2(
            seed=2_000_000,
            n_per_slice=a.slices_n,
            n_blind=a.slices_n,
            include_large=False,
        )
        slices["step_load_shock"] = hflash.build(
            a.slices_n,
            seed=2_009_000,
            dims="12x5",
            family="step_load_shock",
            permute_slots=True,
        )
        cached_slices = (cached_arenas or {}).get("h5_slices") if cached_arenas is not None else None
        slice_res: dict[str, Any] = {}
        for sname, sb in slices.items():
            unp = bool(sb.meta.get("unpaired", False))
            use_cache = isinstance(cached_slices, dict) and sname in cached_slices
            res = eval_batch_paired(
                [sb],
                net,
                device=device,
                steps=a.slices_steps,
                unpaired=unp,
                run_pid=(not unp and not use_cache),
                run_static_mpc=(not use_cache),
            )
            if use_cache:
                _merge_cached_baselines(res, cached_slices[sname], label=f"h5_slices.{sname}")
            slice_res[sname] = res
            _log(f"slice {sname}: loss={res['mean_loss']} safe={res['safe_pct']}% vs_pid={res.get('vs_pid')} vs_mpc={res.get('vs_static_mpc')}")
        report["arenas"]["h5_slices"] = slice_res

    # Arena 1B: Optional internal 3-size unseen (`aio.train --score`)
    if a.internal_score:
        proc = subprocess.run(
            [sys.executable, "-m", "aio.train", "--score", str(a.ckpt), "--sizes", "12x5,24x10,48x20", "--device", str(device)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            last_json = None
            for ln in reversed(proc.stdout.splitlines()):
                ln = ln.strip()
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        last_json = json.loads(ln)
                        break
                    except ValueError:
                        pass
            report["arenas"]["internal_3size"] = last_json or dict(raw_stdout=proc.stdout[-500:])
        else:
            report["arenas"]["internal_3size"] = dict(error=proc.stderr[-500:], returncode=proc.returncode)

    # Arena 2A: mech-heldout (14 MIT permanent held-out families)
    if not a.skip_mech_heldout:
        sp = hflash.get_suite("mech-heldout")
        batches_ho = hflash.build_suite_batches(
            "mech-heldout",
            n_units=a.mech_heldout_n,
            n_windows=a.mech_windows,
            seed=sp.seed,
        )
        use_cache = isinstance(cached_arenas, dict) and "mech_heldout" in cached_arenas
        res_ho = eval_batch_paired(
            batches_ho,
            net,
            device=device,
            steps=a.mech_steps,
            unpaired=False,
            run_pid=(not use_cache),
            run_static_mpc=(not use_cache),
        )
        if use_cache:
            _merge_cached_baselines(res_ho, cached_arenas["mech_heldout"], label="mech_heldout")
        report["arenas"]["mech_heldout"] = res_ho
        _log(f"mech_heldout: loss={res_ho['mean_loss']} safe={res_ho['safe_pct']}% vs_pid={res_ho.get('vs_pid')} vs_mpc={res_ho.get('vs_static_mpc')}")

    # Arena 2B: mech-industrial (6 contrib families: tep, tep9, vam, gaslib, refrig, badgwell)
    if not a.skip_mech_industrial:
        sp = hflash.get_suite("mech-industrial")
        batches_ind = hflash.build_suite_batches(
            "mech-industrial",
            n_units=a.mech_industrial_n,
            n_windows=a.mech_windows,
            seed=sp.seed,
        )
        use_cache = isinstance(cached_arenas, dict) and "mech_industrial" in cached_arenas
        res_ind = eval_batch_paired(
            batches_ind,
            net,
            device=device,
            steps=a.mech_steps,
            unpaired=False,
            run_pid=(not use_cache),
            run_static_mpc=(not use_cache),
        )
        if use_cache:
            _merge_cached_baselines(res_ind, cached_arenas["mech_industrial"], label="mech_industrial")
        report["arenas"]["mech_industrial"] = res_ind
        _log(f"mech_industrial: loss={res_ind['mean_loss']} safe={res_ind['safe_pct']}% vs_pid={res_ind.get('vs_pid')} vs_mpc={res_ind.get('vs_static_mpc')}")

    # Arena 3: Optional external NeqSim 3.30.0 (5x5) + DWSIM 10.3.0 (5x3) command hook
    if a.external_cmd.strip():
        proc_ext = subprocess.run(a.external_cmd, shell=True, capture_output=True, text=True, check=False)
        report["arenas"]["external_neqsim_dwsim"] = dict(
            returncode=proc_ext.returncode,
            stdout_tail=proc_ext.stdout[-2000:],
            stderr_tail=proc_ext.stderr[-1000:],
        )

    report["elapsed_s"] = round(time.time() - t0, 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON (rejects NaN/Infinity per AGENTS.md rule 12)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    a.out.write_text(payload, encoding="utf-8")
    print(payload, flush=True)
    return report


def main() -> None:
    run_eval()


if __name__ == "__main__":
    main()
