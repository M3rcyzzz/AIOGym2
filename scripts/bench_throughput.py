"""Fixed-ticket effective-decision throughput & reproducibility meter (#279, #281).

Standalone zero-checkpoint profiler combining:
  - Exact #279 43-column effective-decision CSV schema (`source,sim,teacher,policy,task,seed,shard,
    device,dtype,phase,shape,graph,drawn,dropped,active_mv,rank4,rank16,rank64,logical_active,
    installed,roots,valid_pairs,separated,failed,trip,missed_trip,fallback,grad_weight,cold_s,
    wait_s,build_s,move_s,hold_s,oracle_s,actor_s,tree_s,update_s,audit_s,publish_s,retry_s,
    wall_s,peak_bytes,compute_units,receipt`).
  - Reproducibility receipts (`batch_sha`, `trace_sha`, `mini_update_sha`) & action-deduplicated
    `valid_pairs` / `separated` tree-comparison counters.
  - Optional `--slot-audit` mode implementing #281's 4-regime orientation-slot expansion check
    (`known`, `one`, `all`, `change`) across 48x20 single-batch vs per-unit chunking.

Usage:
  PYTHONPATH=. python scripts/bench_throughput.py --out /tmp/synth.csv --mode tree --replay --repeat 2
  PYTHONPATH=. python scripts/bench_throughput.py --out /tmp/mech.csv --mode tree --mech --dims 48x20 --units 4
  PYTHONPATH=. python scripts/bench_throughput.py --slot-audit --device cuda --name 76
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

_T_IMPORT0 = time.perf_counter()
import torch

from aio import m2_train as train
from aio.m2_env import OmniPathologyEnvFactory as Factory
from aio.m3_net import AIOM3Controller, AIOM3Net
from hflash.control.oracle import compute_batch_sha256
from hflash.protocol.obs import PublicSpec, build_obs

_COLD_IMPORT_S = time.perf_counter() - _T_IMPORT0

# Canonical M.3 configurations from #281
MODEL_CONFIGS: dict[str, tuple[int, int, int, int]] = {
    "mini": (48, 2, 4, 16),
    "31": (384, 8, 8, 48),
    "50": (448, 10, 8, 64),
    "76": (512, 12, 8, 64),
    "118": (640, 12, 10, 80),
    "219": (768, 16, 12, 96),
}

# Exact #279 43-column CSV schema
CSV_COLUMNS: tuple[str, ...] = (
    "source", "sim", "teacher", "policy", "task", "seed", "shard", "device", "dtype", "phase",
    "shape", "graph", "drawn", "dropped", "active_mv", "rank4", "rank16", "rank64",
    "logical_active", "installed", "roots", "valid_pairs", "separated", "failed", "trip",
    "missed_trip", "fallback", "grad_weight", "cold_s", "wait_s", "build_s", "move_s",
    "hold_s", "oracle_s", "actor_s", "tree_s", "update_s", "audit_s", "publish_s",
    "retry_s", "wall_s", "peak_bytes", "compute_units", "receipt",
)


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _hash_tensors(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for x in tensors:
        v = x.detach().cpu().contiguous()
        h.update(str((v.dtype, list(v.shape))).encode("utf-8"))
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _dedup_tree_comparisons(
    tree_records: list[dict[str, Any]],
    score_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    action_eps: float = 1e-4,
    cost_eps: float = 1e-3,
) -> tuple[int, int, int, int]:
    """Return `(roots, valid_pairs, separated, fork_stops)` deduplicating identical executed actions (#279)."""
    roots = 0
    valid_pairs = 0
    separated = 0
    fork_stops = 0
    for rec, (J, dead, _won, _best) in zip(tree_records, score_calls):
        Bf = int(J.shape[0])
        K_pol = int(rec["K_pol"])
        a_exec = rec["a_exec"][:, :K_pol].float()  # (Bf, K_pol, H, nmv)
        good = (dead[:, :K_pol] < 0.5) & torch.isfinite(J[:, :K_pol])
        fork_stops += int((dead > 0.5).sum().item())
        roots += Bf
        for u in range(Bf):
            g_idx = good[u].nonzero(as_tuple=False).flatten().tolist()
            if len(g_idx) < 2:
                continue
            for ii in range(len(g_idx)):
                for jj in range(ii + 1, len(g_idx)):
                    bi, bj = g_idx[ii], g_idx[jj]
                    # Deduplicate physically identical realized action trajectories
                    a_diff = float((a_exec[u, bi] - a_exec[u, bj]).abs().max().item())
                    if a_diff <= action_eps:
                        continue
                    valid_pairs += 1
                    if abs(float(J[u, bi].item()) - float(J[u, bj].item())) > cost_eps:
                        separated += 1
    return roots, valid_pairs, separated, fork_stops


def run_slot_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run #281 orientation-slot expansion check (`known`, `one`, `all`, `change`) on 48x20."""
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    d, l, h, p = MODEL_CONFIGS[args.name]
    torch.manual_seed(args.seed)
    N, C, M = max(2, int(args.units)), 48, 20
    net = AIOM3Net(
        d=d, n_layers=l, n_heads=h, d_pair=p, n_plan_iters=3, use_belief=bool(args.use_belief)
    ).eval().to(dev)
    n_params = sum(par.numel() for par in net.parameters())
    spec = PublicSpec(ncv=C, nmv=M, dt=1.0, units="normalized")
    o = torch.ones(N, C, device=dev)
    z = o * 0.0
    m = torch.ones(N, M, device=dev)
    pm = m * 0.0

    def _clock() -> float:
        if cuda:
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    def _frame(q: str, t: int):
        g = m.clone()
        if q == "one":
            g[0, 0] = 0.0
        elif q == "all":
            g.zero_()
        return build_obs(
            y=0.01 * t * o, prev_y=0.01 * (t - 1) * o, target=o, prev_target=o,
            lo=-2.0 * o, hi=2.0 * o, scale=o, tol=o,
            cv_mask=o, cv_is_tracked=o, cv_is_zone=z, cv_is_dv=z,
            cv_known=o, cv_age=z, cv_priority=o,
            u=pm, prev_u=pm, u_lo=-m, u_hi=m, slew=0.05 * m,
            mv_mask=m, pairing=torch.eye(C, M, device=dev)[None] * g[:, None],
            gain_sign=g, dt=o[:, 0], units="normalized",
        )

    regimes = [
        ("known", ["known"] * 6),
        ("one", ["one"] * 6),
        ("all", ["all"] * 6),
        ("change", ["known"] * 2 + ["one"] * 2 + ["known"] * 2),
    ]
    out: dict[str, Any] = {
        "model": args.name,
        "params": int(n_params),
        "use_belief": bool(args.use_belief),
        "device": str(dev),
        "amp": bool(args.amp),
        "N": N,
        "dims": f"{C}x{M}",
        "regimes": {},
    }
    for title, seq in regimes:
        steps = [_frame(q, t) for t, q in enumerate(seq)]
        outs = []
        rec_r: dict[str, Any] = {}
        for part_b in (N, 1):
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            ctl = AIOM3Controller(net, device=dev, amp=bool(args.amp), max_batch=part_b, sync_every=0)
            ctl.reset(spec)
            seen = []
            track = []
            t0 = _clock()
            for x in steps:
                track.append(ctl.act(x))
                st_list = [ctl._state] if part_b == N else ctl._states
                seen.append([int(s.pipe.mv_ring.shape[1]) for s in st_list if s is not None and s.pipe is not None])
            wall = _clock() - t0
            outs.append(torch.stack(track))
            peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (2.0 ** 20) if cuda else 0.0
            rec_r[f"part_{part_b}"] = {"slots": seen, "wall_s": round(wall, 6), "peak_mib": round(peak_mib, 2)}
        rec_r["max_request_delta"] = float((outs[0] - outs[1]).abs().max().item())
        out["regimes"][title] = rec_r
        print(
            f"[slot-audit] {title:7s} params={n_params/1e6:.2f}M "
            f"batch{N}={rec_r[f'part_{N}']['wall_s']:.4f}s ({rec_r[f'part_{N}']['peak_mib']:.1f}MiB) "
            f"part1={rec_r['part_1']['wall_s']:.4f}s delta={rec_r['max_request_delta']:.2e}",
            flush=True,
        )
    return out


def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    torch.set_num_threads(max(1, int(args.threads)))
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    def _fence() -> float:
        if cuda:
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    d, l, h, p = MODEL_CONFIGS[args.name]
    dims = tuple(int(x) for x in args.dims.split("x"))
    if dims not in ((4, 2), (8, 4), (12, 5), (16, 7), (24, 10), (48, 20)):
        raise ValueError(f"Unsupported dims={args.dims!r}")
    do_tree = args.mode == "tree"
    src_sha = _git_head_short()
    dtype_tag = "bf16" if (args.amp and cuda) else "fp32"
    phase_tag = "P2" if do_tree else "P1"
    accel_name = torch.cuda.get_device_name(0) if cuda else "CPU"
    vram_total = int(torch.cuda.get_device_properties(0).total_memory) if cuda else 0
    cc = str(torch.cuda.get_device_capability(0)) if cuda else ""

    rows: list[dict[str, Any]] = []
    ref_score = train._score_and_select_tree_branches_m2

    for rep in range(int(args.repeat)):
        calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _tap_score(L, dead, *a, **kw):
            r = ref_score(L, dead, *a, **kw)
            calls.append((r["J_mean"].detach().cpu(), dead.detach().cpu(), r["won"].detach().cpu(), r["best_g"].detach().cpu()))
            return r

        sid = 0 if args.replay else rep
        ticket = int(args.ticket) + sid
        seed = int(args.seed) + 481 * sid
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)

        t_start = _fence()
        torch.manual_seed(int(args.seed))
        net = AIOM3Net(
            d=d, n_layers=l, n_heads=h, d_pair=p, n_plan_iters=3, use_belief=bool(args.use_belief)
        ).to(dev)
        n_params = sum(par.numel() for par in net.parameters())
        ema = copy.deepcopy(net).eval()
        aux = train.AuxWorldHeadsM2(d=d, d_pair_in=p).to(dev)
        optimizer = torch.optim.AdamW(itertools.chain(net.parameters(), aux.parameters()), lr=1e-5)
        net.eval()

        torch.manual_seed(seed)
        rng = torch.Generator(device="cpu").manual_seed(seed + 19)
        mb_map = {dims: int(args.units)} if args.mech else None
        fac = Factory(
            base_seed=ticket - 1,
            mech_batch=int(args.units),
            mech_batch_by_size=mb_map,
            batch_by_size={dims: int(args.units)},
            size_weights=[(*dims, 1.0)],
            mech_size_weights=[(*dims, 1.0)],
        )
        t_setup = _fence()
        ready = fac.build_one(force_mech=bool(args.mech), force_dims=dims)
        t_build = _fence()

        train._score_and_select_tree_branches_m2 = _tap_score
        try:
            ep = train.collect_base_and_tree_m2(
                ready,
                net,
                steps=int(args.steps),
                device=dev,
                amp=bool(args.amp),
                mode=("policy" if do_tree else args.mode),
                rng=rng,
                pair_sign_prob=0.35,
                do_tree=do_tree,
                n_forks=int(args.forks),
                fork_batch=int(args.fork_batch),
                fork_k=int(args.fork_k),
                tail_mask_steps=min(16, max(4, int(args.steps) // 8)),
                fork_horizon=int(args.horizon),
                fork_horizon_48=int(args.horizon),
                skip_easy_tree_thresh=1000.0,
                cuda_sync_every=0,
            )
        finally:
            train._score_and_select_tree_branches_m2 = ref_score
        t_collect = _fence()

        rr = ep["tree_records"]
        if do_tree and not rr:
            raise RuntimeError("Requested --mode tree but collected 0 tree records")
        if len(calls) != len(rr):
            raise RuntimeError(f"Tree evidence mismatch: {len(calls)} score calls vs {len(rr)} records")

        if not args.no_update:
            if rr:
                train.train_tree_rl_step_m2(
                    net, ema, optimizer, ep, rr, device=dev, amp=bool(args.amp), micro_units=int(args.micro)
                )
            train.train_base_step_m2(
                net,
                ema,
                aux,
                optimizer,
                ep,
                chunk_len=min(int(args.chunk_len), int(args.steps)),
                micro_batch=int(args.micro),
                device=dev,
                amp=bool(args.amp),
                world_coef=1.0,
                tr_coef=0.1,
                oracle_coef=1.0,
            )
        t_update = _fence()

        roots, valid_pairs, separated, fork_stops = _dedup_tree_comparisons(rr, calls)
        B_act = int(ep["B"])
        active_mv_mask = (ep["mm"] > 0.5).any(dim=-1)
        if active_mv_mask.ndim == 1:
            active_mv_mask = active_mv_mask[:, None]
        alive_b = ep["alive_before"].bool()
        logical_active = int((active_mv_mask & alive_b).sum().item())
        a_exec_nz = (ep["a_exec"].abs() > 1e-6).any(dim=-1)
        installed = int((a_exec_nz & active_mv_mask & alive_b).sum().item())
        n_active_mv = int((ep["mm"][:, 0] > 0.5).sum().item())
        term_c = ep["term_cause"]
        n_fail = int((term_c == 1).sum().item())
        n_trip = int((term_c == 2).sum().item())

        batch_sha = compute_batch_sha256([ready.batch])
        trace_sha = _hash_tensors(
            *(ep[k] for k in ("cv_obs", "mv_obs", "a_exec", "unit_score", "first_term_k", "term_cause", "keff", "sprof")),
            *(v for item in calls for v in item),
        )
        mini_update_sha = _hash_tensors(*(par for par in net.parameters())) if (args.name == "mini" and not args.no_update) else ""
        t_audit = _fence()

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if cuda else 0
        cold_s = (_COLD_IMPORT_S if rep == 0 else 0.0) + (t_setup - t_start)
        build_s = t_build - t_setup
        collect_s = t_collect - t_build
        base_s = float(ep.get("dt_base", 0.0))
        tree_s = float(ep.get("dt_tree", 0.0))
        other_s = max(0.0, collect_s - base_s - tree_s)
        update_s = t_update - t_collect
        audit_s = t_audit - t_update
        wall_s = t_update - t_setup  # full task wall clock excluding throwaway model init & audit

        graph_names = ",".join(sorted(set(ready.batch.meta.get("plant_names", ())))) if args.mech else str(ready.batch.meta.get("family", "synth"))
        receipt_obj = {
            "batch_sha": batch_sha[:16],
            "trace_sha": trace_sha[:16],
            "mini_update_sha": mini_update_sha[:16],
            "params": int(n_params),
            "use_belief": bool(args.use_belief),
            "accel": accel_name,
            "cc": cc,
            "vram_total": vram_total,
            "fork_stops": int(fork_stops),
            "logical_active_per_s": round(float(logical_active) / max(1e-9, wall_s), 3),
            "valid_pairs_per_s": round(float(valid_pairs) / max(1e-9, wall_s), 3),
        }
        row = {
            "source": src_sha,
            "sim": "mech" if args.mech else "synth",
            "teacher": "adaptive_causal_oracle_m2",
            "policy": f"m3_{args.name}_{'belief' if args.use_belief else 'nobelief'}",
            "task": f"{args.mode}_{args.dims}_T{args.steps}_H{args.horizon}",
            "seed": int(ready.seed),
            "shard": f"t{ticket}_r{rep}",
            "device": f"{args.device}:{accel_name}",
            "dtype": dtype_tag,
            "phase": phase_tag,
            "shape": f"{B_act}x{ep['ncv']}x{ep['nmv']}x{args.steps}",
            "graph": graph_names,
            "drawn": B_act,
            "dropped": 0,
            "active_mv": n_active_mv,
            "rank4": min(n_active_mv, 4),
            "rank16": min(n_active_mv, 16),
            "rank64": n_active_mv,
            "logical_active": logical_active,
            "installed": installed,
            "roots": roots,
            "valid_pairs": valid_pairs,
            "separated": separated,
            "failed": n_fail,
            "trip": n_trip,
            "missed_trip": 0,
            "fallback": 0,
            "grad_weight": float(logical_active),
            "cold_s": f"{cold_s:.6f}",
            "wait_s": "0.000000",
            "build_s": f"{build_s:.6f}",
            "move_s": "0.000000",
            "hold_s": f"{other_s:.6f}",
            "oracle_s": f"{base_s:.6f}",
            "actor_s": "0.000000",
            "tree_s": f"{tree_s:.6f}",
            "update_s": f"{update_s:.6f}",
            "audit_s": f"{audit_s:.6f}",
            "publish_s": "0.000000",
            "retry_s": "0.000000",
            "wall_s": f"{wall_s:.6f}",
            "peak_bytes": peak_bytes,
            "compute_units": "",
            "receipt": json.dumps(receipt_obj, sort_keys=True, separators=(",", ":")),
        }
        rows.append(row)
        print(
            f"[meter] rep={rep} {row['policy']} {row['sim']} {row['shape']} "
            f"wall={wall_s:.3f}s (build={build_s:.3f} base={base_s:.3f} tree={tree_s:.3f} upd={update_s:.3f}) "
            f"la={logical_active} inst={installed} pairs={valid_pairs} sep={separated} "
            f"la/s={receipt_obj['logical_active_per_s']:.1f} peak={peak_bytes/1048576:.1f}MiB "
            f"batch={batch_sha[:12]} trace={trace_sha[:12]} upd={mini_update_sha[:12]}",
            flush=True,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out_p.exists() or out_p.stat().st_size == 0
        with out_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow(r)
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed-ticket effective-decision throughput & reproducibility meter (#279, #281).")
    ap.add_argument("--out", type=str, default="", help="Optional CSV output path (exact #279 43-column schema)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--name", default="mini", choices=tuple(MODEL_CONFIGS))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--chunk-len", type=int, default=64)
    ap.add_argument("--units", type=int, default=2)
    ap.add_argument("--dims", default="12x5")
    ap.add_argument("--ticket", type=int, default=504123)
    ap.add_argument("--mode", choices=("prbs", "oracle_noisy", "policy", "tree"), default="tree")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--fork-batch", type=int, default=2)
    ap.add_argument("--forks", type=int, default=1)
    ap.add_argument("--fork-k", type=int, default=6)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--mech", action="store_true", default=False)
    ap.add_argument("--no-update", action="store_true", default=False)
    ap.add_argument("--amp", action="store_true", default=False)
    ap.add_argument("--use-belief", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--replay", action="store_true", default=False, help="Repeat identical ticket & seed for determinism check")
    ap.add_argument("--slot-audit", action="store_true", default=False, help="Run #281 4-regime orientation-slot audit on 48x20")
    args = ap.parse_args(argv)
    if args.slot_audit:
        res = run_slot_audit(args)
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
